"""Small deterministic tests for measurement definitions and failure accounting."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "network_emulation")]
from block import schedule
from energy.windows import integrate, summarize
from observations import client_result, observe_trace, record_counts, traffic
from outcomes import write_outcomes
from profiles import detect, parameters
from runner import EXPERIMENTAL_KEMS, client_command, options, perf_control, server_command


class Methods(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_mqttsn_client_selection(self):
        for stack, directory in [(None, "paho-mqttsn-pqc-clients"), ("wolfmqtt", "pq-mqtt-sn-clients")]:
            for role in ("pub", "sub"):
                args = ["runner", "mqttsn", "client", "-n", "2", "-role", role, "-sec-mode", "pki"]
                settings = {"BENCH_CERT_ML_DSA_65": "cert;key;ca", "BENCH_QOS": "1"}
                if stack:
                    settings["BENCH_MQTTSN_CLIENT"] = stack
                with self.subTest(stack=stack, role=role), patch.dict(os.environ, settings, clear=True), \
                        patch.object(sys, "argv", args):
                    a = options()
                    self.assertEqual(a.mqttsn_client, stack or "paho")
                    cmd = client_command(a)
                    self.assertEqual(cmd[0].parts[-4:], (directory, "build", "bin", "sn-" + role))
                    flags = ["-q", "1"] if role == "pub" else []
                    self.assertEqual(cmd[1:], ["-h", "127.0.0.1", "-p", "10000", *flags, "-t", "-A", "ca"])

    @patch("runner.socket.create_connection")
    def test_mqttsn_gateway_selection(self, connection):
        for mode, backend, wake, transport in [
            ("pki", "oqs-experimental", "eventfd", "dtls"),
            ("pki", "liboqs", "poll", "dtls"),
            ("nosec", "native", "eventfd", "udp"),
        ]:
            args = ["runner", "mqttsn", "server", "-sec-mode", mode,
                    "-backend", backend, "--gateway-wakeup", wake]
            settings = {"BENCH_CERT_ML_DSA_65": "cert;key;ca", "MQTTSN_DTLS_GROUPS": "stale"}
            with self.subTest(backend=backend), patch.dict(os.environ, settings, clear=True), \
                    patch.object(sys, "argv", args), patch("runner.check_groups_build"):
                command = server_command(options(), self.root)
                self.assertEqual(command[0].parts[-3:], ("MQTTSNGateway", "bin-" + transport, "MQTT-SNGateway"))
                self.assertEqual(os.environ["MQTTSN_BROKER_WAKEUP"], wake)
                self.assertEqual(os.environ["MQTTSN_DTLS_BIND"], "127.0.0.1")
                if mode == "pki":
                    self.assertEqual(os.environ["MQTTSN_DTLS_TRACE"], "1")
                if backend == "oqs-experimental":
                    self.assertEqual(os.environ["MQTTSN_DTLS_GROUPS"], ":".join(EXPERIMENTAL_KEMS))
                    self.assertNotIn("BENCH_KEM_BACKEND", os.environ)
                else:
                    self.assertNotIn("MQTTSN_DTLS_GROUPS", os.environ)
                    self.assertEqual(os.environ["BENCH_KEM_BACKEND"], backend)
        self.assertEqual(connection.call_count, 3)

    def test_perf_control(self):
        read, ctl = os.pipe()
        ack, write = os.pipe()
        for fd in (read, ctl, ack, write):
            self.addCleanup(os.close, fd)
        for command, reply in [("enable", b"ack\n\0"), ("disable", b"ack\n")]:
            os.write(write, reply)
            perf_control((ctl, ack), command)
            self.assertEqual(os.read(read, 64), (command + "\n").encode())
        os.write(write, b"failed\n")
        with self.assertRaises(RuntimeError):
            perf_control((ctl, ack), "enable")

    def test_scenario_round_trip(self):
        for name in ["smart-home", "smart-factory", "public-transport"]:
            line = "qdisc netem 8001: root limit 1000 " + parameters(name)
            self.assertEqual(detect(line), name)
            self.assertEqual(detect(line.replace("Mbit", "Kbit")), "unknown")
            self.assertEqual(detect(line + " duplicate 0.1%"), "unknown")
        self.assertEqual(detect("qdisc netem 1: root delay 5000us 1ms loss 0.1% rate 10000Kbit"),
                         "smart-home")
        self.assertEqual(detect("qdisc noqueue 0: root refcnt 2"), "fiducial")
        self.assertEqual(detect("qdisc tbf 1: root rate 1Mbit"), "unknown")
        self.assertEqual(detect(""), "unknown")

    def test_blocks_and_observe(self):
        rows = [str(i) for i in range(20)]
        plan = schedule(rows, 1, 2)
        self.assertCountEqual(rows, plan)
        self.assertEqual(schedule(reversed(rows), 1, 2), plan)
        self.assertNotEqual(schedule(rows, 1, 3), plan)
        self.assertEqual(observe_trace("1/1", 90), observe_trace("1/1", 90))
        self.assertNotEqual(observe_trace("1/1", 90), observe_trace("1/2", 90))

    def test_application_retries_are_one_operation(self):
        d = self.root / "1"
        d.mkdir()
        (d/"status").write_text("0")
        (d/"time_output.txt").write_text("0.008")
        (d/"client.log").write_text(
            "BENCH port 48099\nBENCH connect 1000000\nBENCH mqttsn_retry 2000000\n"
            "BENCH connack 3000000\nBENCH request 4000000\nBENCH mqttsn_retry 5000000\n"
            "BENCH operation 7000000\n")
        row = client_result(d, False, 1)
        self.assertEqual((row["mqttsn_retries"], row["operations"]), (2, 1))
        self.assertEqual((row["connect_ms"], row["first_operation_ms"]), (2, 3))

    def test_phases_and_timeout(self):
        d = self.root / "1"
        d.mkdir()
        (d/"status").write_text("124")
        (d/"client.log").write_text("BENCH port 48099\nBENCH dtls_start 1000000\n")
        row = client_result(d, True, 2)
        self.assertTrue(row["timeout"])
        self.assertFalse(row["handshake_ok"])
        self.assertNotIn("handshake_ms", row)
        with (d/"client.log").open("a") as f:
            f.write("BENCH request 2000000\nBENCH dtls_ready 4000000\nBENCH operation 5000000\n")
        self.assertTrue(client_result(d, True, 2)["handshake_ok"])
        (d/"status").write_text("0")
        (d/"time_output.txt").write_text("0.008")
        with self.assertRaises(ValueError):
            client_result(d, True, 2)
        with (d/"client.log").open("a") as f:
            f.write("BENCH request 5500000\nBENCH operation 7000000\n")
        row = client_result(d, True, 2)
        self.assertEqual((row["handshake_ms"], row["first_operation_ms"], row["warm_ms"],
                          row["amortized_ms"]), (3, 1, 2, 4))
        with (d/"client.log").open("a") as f:
            f.write("BENCH dtls_ready 8000000\n")
        with self.assertRaises(ValueError):
            client_result(d, True, 2)

    def test_record_trace_counts(self):
        log = "BENCH record initial 11\nBENCH record retransmit 11\nBENCH record initial 20\n"
        self.assertEqual(record_counts(log), dict(initial_records=2, retransmitted_records=1))

    def test_fragment_identity(self):
        def hello(seq, offset, message):
            return f"16fefd0000{seq:012x}000d01000002{message:04x}{offset:06x}000001ad"
        # Same fragment in a different record, distinct offset, HRR retry, ciphertext.
        datagrams = [hello(1, 0, 0), hello(2, 0, 0), hello(3, 1, 0), hello(4, 0, 1), "2e0100"]
        fields = "".join(f"1234\t5684\t80\t{d}\n" for d in datagrams)
        with patch("observations.sp.check_output", return_value=fields):
            flows, wire = traffic("capture", 5684, set())
        self.assertEqual(flows[1234], [5, 400, 0, 0])
        self.assertEqual(wire[1234], dict(hello_fragments=3, fragmented_hello_parts=3,
                                         repeated_hello_fragments=1))

    def test_equal_windows_exclude_warmup_and_keep_negative_delta(self):
        with (self.root/"energy_raw.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(["monotonic_s", "power_W"])
            for i in range(402):
                w.writerow([i/100, 8 if 100 <= i < 200 else 10 if i >= 300 else 100])
        (self.root/"energy.csv").write_text("acquisition")
        result = summarize(self.root, "fnirsi", dict(batch_s=1, start_s=1, idle_start_s=3))
        self.assertAlmostEqual(result["gross_j"], 8)
        self.assertAlmostEqual(result["incremental_j"], -2)
        self.assertEqual((self.root/"acquisition.csv").read_text(), "acquisition")
        self.assertAlmostEqual(float(pd.read_csv(self.root/"energy.csv", sep=";").iloc[-2]["Energy (Wh)"])*3600, 8)

    def test_coverage_and_cumulative_units(self):
        with self.assertRaises(ValueError):
            integrate([(i/100, 8) for i in range(101) if i not in range(20, 24)], 0, 1, "fnirsi")
        with self.assertRaises(ValueError):
            integrate([(0, 10), (.01, 10)], 0, .01, "fnirsi")
        samples = [(i/2, i*5/3600000) for i in range(25)]
        self.assertAlmostEqual(integrate(samples, .25, 10, "codecarbon")[0], 100)

    def test_failed_attempts_cost_energy_but_never_turn_into_successes(self):
        folder = self.root/"iter_1"
        folder.mkdir()
        attempts = []
        for attempt in (1, 2):
            name = f"outcome_1_{attempt}.json"
            ok = attempt == 2
            data = dict(name="example", group="HQC_1", backend="oqs-experimental", certificate="ML_DSA_65",
                        gateway_wakeup=None, messages=1, cycles=None, server_window_s=2, energy="fnirsi",
                        window=dict(gross_j=20, incremental_j=5), enable_roundtrip_s=0, disable_roundtrip_s=0,
                        clients=[dict(client=0, success=ok, timeout=not ok, handshake_started=True,
                                      handshake_ok=True, operations=int(ok), exit_status=0 if ok else 124)])
            (folder/name).write_text(json.dumps(data))
            attempts.append(dict(iteration=1, run=1, attempt=attempt, mode="pki", group="HQC_1",
                                 resource="time", confirm="con", cert="ML_DSA_65", outcome=name,
                                 exit_status=0 if ok else 2, backend="oqs-experimental"))
        def measure():
            return write_outcomes(self.root, pd.DataFrame(attempts), 1, self.root).iloc[0]
        row = measure()
        self.assertEqual((row.handshake_success_rate, row.first_success_rate, row.first_timeouts), (1,0,1))
        self.assertEqual((row.gross_j_per_operation, row.incremental_j_per_operation), (40,10))
        (folder/name).write_text(json.dumps(dict(data, mqttsn_retry_ms=2000)))
        with self.assertRaisesRegex(ValueError, "Mixed builds or workloads"):
            measure()
        data.update(mqttsn_client="paho", mqttsn_version="1.2")
        (folder/name).write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Mixed MQTT-SN"):
            measure()
        attempts.pop()
        self.assertTrue(pd.isna(measure().gross_j_per_operation))
        (folder/attempts[0]["outcome"]).unlink()
        self.assertEqual(measure().unobserved_attempts, 1)

    def test_cli_guards(self):
        for flags in [["-deadline", "0.00"], ["-attempts", "0"], ["-seed", "a"], ["-messages", "2", "-s", "4"],
                      ["-messages", "2", "-protocol", "mqttsn"], ["-qos", "1"],
                      ["-mqttsn-retry-ms", "1"], ["-protocol", "mqttsn", "-mqttsn-retry-ms", "60001"],
                      ["-protocol", "mqttsn", "-mqttsn-retry-ms", "-1"],
                      ["-gateway-wakeup", "busy"], ["-protocol", "mqttsn", "-mqttsn-client", "2.0"]]:
            p = subprocess.run([HERE/"run_benchmarks.sh", "-n", "1", "-y", *flags],
                               capture_output=True, timeout=4)
            self.assertNotEqual(p.returncode, 0)
            self.assertNotIn(b"Starting Benchmark Suite", p.stdout)
