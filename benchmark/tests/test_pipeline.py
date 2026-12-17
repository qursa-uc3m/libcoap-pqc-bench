"""Offline regression checks. Run with python -m unittest discover benchmark/tests."""
import csv
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from results import aggregate, parse_name, read_iteration
from runner import (EXPERIMENTAL_KEMS, GROUPS_REVISION, WOQS_REVISION,
                    check_groups_build, digest, network, verify)
from energy.base import MeasurementState, merge_energy_data, save_energy_summary
from energy.fnirsi_backend import decode_packet

manager = runpy.run_path(str(HERE / "bench-data-manager.py"))


class Pipeline(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_names(self):
        for prefix, group, cert, suffix in [
            ("conv", "SecP256r1MLKEM768", "ML_DSA_65", "scenarioA"),
            ("mqttsn", "P-256", "EC_ED25519", "sub"),
            ("conv", "P384_KYBER_LEVEL3", "DILITHIUM_LEVEL3", "scenarioC"),
        ]:
            fields = parse_name(f"udp_rasp_{prefix}_stats_{group}_{cert}_n7_parallel_pki_{suffix}.csv")
            self.assertEqual((fields["group"], fields["cert"], fields["n"]), (group, cert, 7))
        self.assertEqual(parse_name("udp_mqttsn_stats_n2_nosec_pub.csv")["scenario"], "pub")
        self.assertEqual(parse_name("udp_conv_stats_n2_s3_background_psk_example_data_scenarioB.csv")["seconds"], "3")

    def test_invalid_cli(self):
        for flags in [["-security", "psk", "-protocol", "mqttsn"],
                      ["-backend", "liboqs", "-groups", "X25519"],
                      ["-backend", "liboqs", "-groups", "HQC_1"],
                      ["-backend", "native", "-groups", "HQC_1"],
                      ["-backend", "oqs-experimental", "-groups", "ML_KEM_768"],
                      ["-groups", "ML_KEM_768,bad"], ["-n"]]:
            proc = subprocess.run([HERE / "run_benchmarks.sh", "-n", "1", "-y", *flags],
                                  capture_output=True, timeout=4)
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn(b"Starting Benchmark Suite", proc.stdout)

    def test_network_direction_and_exclusion(self):
        with patch("runner.sp.check_output", return_value="5683\t1234\t12345\n1234\t5683\t22\n9999\t5683\t22\n"):
            self.assertEqual(network("unused", 5683, {9999}), {1234: [1, 22, 1, 12345]})
        with patch("runner.sp.check_output", return_value="1234\t5683\t22\n"):
            with self.assertRaises(RuntimeError):
                network("unused", 5683, set())

    def test_no_silent_fallback(self):
        args = SimpleNamespace(protocol="coap", n=1, sec_mode="pki", pki=True, backend="liboqs")
        (self.root / "client.log").write_text("Negotiated DTLSv1.3 group ML_KEM_768\n")
        (self.root / "server.log").touch()
        for group in ["X25519", "ML_KEM_768"]:
            with self.assertRaises(RuntimeError):
                verify(args, self.root, group)

    def test_gateway_must_confirm_client_negotiations(self):
        args = SimpleNamespace(protocol="mqttsn", n=2, sec_mode="pki", pki=True, backend="native")
        group = "ML_KEM_768"
        (self.root / "client.log").write_text(f"Negotiated DTLSv1.3 group {group}\n" * 2)
        server = self.root / "server.log"
        marker = f"DTLS accepted version=DTLSv1.3 group={group} cipher=example\n"
        for second in ("", marker.replace(group, "X25519"), marker.replace("1.3", "1.2")):
            server.write_text(marker + second)
            with self.assertRaisesRegex(RuntimeError, "gateway negotiations"):
                verify(args, self.root, group)
        server.write_text(marker * 2)
        self.assertEqual(verify(args, self.root, group), group)

    def test_backend_and_kem_must_match_at_both_ends(self):
        args = SimpleNamespace(protocol="coap", n=1, sec_mode="pki", pki=True, backend="liboqs")
        client = self.root / "client.log"
        server = self.root / "server.log"
        for group, size in [("ML_KEM_768", 768), ("X25519MLKEM768", 768),
                            ("SecP384r1MLKEM1024", 1024)]:
            revision = f"wolfssl-oqs-callback {WOQS_REVISION}\n"
            negotiated = revision + f"Negotiated DTLSv1.3 group {group}\n"
            client.write_text(negotiated + f"liboqs keygen ML-KEM-{size}\nliboqs decaps ML-KEM-{size}\n")
            server.write_text(revision + f"liboqs encaps ML-KEM-{size}\n")
            self.assertEqual(verify(args, self.root, group), group)
            server.write_text(f"wolfssl-oqs-callback old\nliboqs encaps ML-KEM-{size}\n")
            with self.assertRaisesRegex(RuntimeError, "on server"):
                verify(args, self.root, group)
            server.write_text("liboqs encaps ML-KEM-512\n")
            with self.assertRaisesRegex(RuntimeError, "encaps"):
                verify(args, self.root, group)
            server.write_text(revision + f"liboqs encaps ML-KEM-{size}\n")
            client.write_text(negotiated + f"liboqs keygen ML-KEM-512\nliboqs decaps ML-KEM-{size}\n")
            with self.assertRaisesRegex(RuntimeError, "keygen"):
                verify(args, self.root, group)

    def test_experimental_build_is_pinned_to_revision_and_library(self):
        marker = self.root / "share/woqs-groups.rev"
        library = self.root / "lib/libwolfssl.so"
        marker.parent.mkdir()
        library.parent.mkdir()
        library.write_bytes(b"experimental")
        for revision in ["", "older"]:
            marker.write_text(f"{revision} {digest(library)}\n")
            with self.assertRaisesRegex(RuntimeError, "stale"):
                check_groups_build(self.root)
        marker.write_text(f"{GROUPS_REVISION} {digest(library)}\n")
        check_groups_build(self.root)
        library.write_bytes(b"stock")
        with self.assertRaisesRegex(RuntimeError, "stale"):
            check_groups_build(self.root)

    def test_experimental_group_needs_matching_liboqs_operations(self):
        args = SimpleNamespace(protocol="coap", n=1, sec_mode="pki", pki=True, backend="oqs-experimental")
        for group, kem in EXPERIMENTAL_KEMS.items():
            client = self.root / "client.log"
            server = self.root / "server.log"
            client.write_text(f"Negotiated DTLSv1.3 group {group}\n"
                              f"liboqs keygen {kem}\nliboqs decaps {kem}\n")
            server.write_text(f"liboqs encaps {kem}\n")
            self.assertEqual(verify(args, self.root, group), group)
            server.write_text(f"wolfssl-oqs-callback {WOQS_REVISION}\nliboqs encaps {kem}\n")
            with self.assertRaisesRegex(RuntimeError, "Unexpected ML-KEM callback"):
                verify(args, self.root, group)
            server.write_text("liboqs encaps ML-KEM-768\n")
            with self.assertRaisesRegex(RuntimeError, "encaps"):
                verify(args, self.root, group)

    def test_native_rejects_adapter_activity(self):
        args = SimpleNamespace(protocol="coap", n=1, sec_mode="pki", pki=True, backend="native")
        group = "ML_KEM_512"
        (self.root / "client.log").write_text(f"Negotiated DTLSv1.3 group {group}\n")
        server = self.root / "server.log"
        server.write_text("liboqs encaps ML-KEM-512\n")
        with self.assertRaisesRegex(RuntimeError, "Unexpected liboqs"):
            verify(args, self.root, group)
        server.write_text("")
        self.assertEqual(verify(args, self.root, group), group)

    def test_invalid_timing(self):
        bad = self.root / "times"
        out = self.root / "invalid.csv"
        for text in ["", "NaN", "-1", "1"]:
            bad.write_text(text)
            code = manager["process_command"](SimpleNamespace(
                command="process", time_file=bad, stats_file=None, cycles_file=None, energy_file=None,
                clients=2, scenario="A", security_mode="nosec", algorithm=None, observer_time=None,
                parallelization=None, rasp=False, client_auth=False, data_dir=None,
                input_dir=None, output_file=out, cert_type=None))
            self.assertEqual(code, 1)
            self.assertFalse(out.exists())

    def test_pooling_and_energy(self):
        paths = []
        for i, times in enumerate([[1., 3.], [8.]]):
            iteration = self.root / f"iter_{i+1}"
            iteration.mkdir()
            path = iteration / "udp_test.csv"
            paths.append(path)
            data = manager["BenchmarkData"]()
            data.raw_data.update(times=times, network_stats=np.array([[1, t, 2, 5, 3, 5+t] for t in times]))
            data.metrics.update(duration=np.mean(times), total_bytes=np.mean(times)+5, cpu_cycles=100*(i+1))
            data.calculate_statistics()
            self.assertTrue(data.save_csv(path))
            state = MeasurementState()
            state.start_time, state.duration, state.energy_kwh = 1, 1, .001*(i+1)
            energy = save_energy_summary(state, str(iteration / "energy.csv"), True)
            self.assertTrue(merge_energy_data(energy, path))
            self.assertEqual(read_iteration(path).stats.at[0, "Energy (Wh)"], i+1)
        aggregate(paths, self.root / "aggregate.csv")
        result = pd.read_csv(self.root / "aggregate.csv", sep=";")
        sep = result.index[result.duration == "------------"].item()
        means, std = result.iloc[sep+1].astype(float), result.iloc[sep+2].astype(float)
        self.assertAlmostEqual(means.duration, 4)
        self.assertAlmostEqual(means.total_bytes, 9)
        self.assertAlmostEqual(std.total_bytes, np.std([1, 3, 8]))
        self.assertAlmostEqual(std.duration, np.std([1, 3, 8]))
        self.assertAlmostEqual(means.cpu_cycles, 150)
        self.assertAlmostEqual(means["Energy (Wh)"], 1.5)
        self.assertAlmostEqual(std["Energy (Wh)"], np.std([1, 2], ddof=1))
        self.assertTrue(all(path.exists() for path in paths))

    def test_mixed_builds_and_incomplete_traffic(self):
        (self.root / "attempts.csv").touch()
        paths = []
        flow = [1, 100, 2, 200, 3, 300]
        for i in [1, 2]:
            folder = self.root / f"iter_{i}"
            folder.mkdir()
            path = folder / "udp_conv_stats_n1_nosec_scenarioA.csv"
            paths.append(path)
            stats = folder / "stats.txt"
            stats.write_text("client <-> server 1 100 bytes 2 200 bytes 3 300 bytes")
            times = folder / "time_output.txt"
            times.write_text("0.001")
            self.assertIsNotNone(manager["BenchmarkDataManager"]().process_benchmark(
                time_file=times, stats_file=stats, output_file=path))
            meta = dict(group="", certificate=None, flows=[flow], client_sha256=str(i))
            path.with_suffix(".json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "client_sha256"):
            aggregate(paths, self.root / "out.csv")
        meta["flows"] = [[1, 100, 2, 250, 3, 350]]
        path.with_suffix(".json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Summary"):
            read_iteration(path)
        path.with_suffix(".json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing metadata"):
            read_iteration(path)

    def test_meter_packet(self):
        state = MeasurementState()
        writer = csv.writer(io.StringIO())
        sample = (500000).to_bytes(4, "little") + (200000).to_bytes(4, "little") + bytes(7)
        packet = bytes([0, 4]) + sample*4 + bytes(2)
        self.assertFalse(decode_packet(packet[:20], state, None, .01, .9, writer))
        self.assertTrue(decode_packet(packet, state, None, .01, .9, writer))
        self.assertEqual(state.samples_count, 4)
        self.assertAlmostEqual(state.energy, .4)
