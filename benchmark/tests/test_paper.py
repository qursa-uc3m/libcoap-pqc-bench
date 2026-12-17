"""Regression cases for the separate paper figure set."""

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

import pandas as pd

BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH), str(BENCH.parent / "libcoap-plots")]
import paper  # noqa: E402
from runner import process_clock  # noqa: E402


class PaperTests(unittest.TestCase):
    def test_cpu_clock_is_process_time(self):
        clock = process_clock(os.getpid())
        if clock is None:
            self.skipTest("POSIX process clock unavailable")
        before = time.process_time_ns()
        value = time.clock_gettime_ns(clock)
        self.assertLessEqual(before, value)
        self.assertLessEqual(value, time.process_time_ns())

    def test_timeouts_stay_in_curve_and_readiness_denominators(self):
        rows = pd.DataFrame(dict(success=[True, False, False, True], ms=[500, None, None, 150]))
        x, y = paper.completion_curve(rows)
        self.assertEqual(list(x), [0, 0.15, 0.5])
        self.assertEqual(list(y), [0, 25, 50])
        self.assertEqual(paper.half_ready(rows.ms), 500)
        self.assertTrue(pd.isna(paper.half_ready(rows.ms[:3])))

    def test_phase_medians_use_same_clients(self):
        rows = pd.DataFrame(
            dict(
                success=[True, False],
                ms=[500, None],
                dtls_ms=[115, 7],
                network="fiducial",
                workload="CoAP A",
            )
        )
        point = paper.phase_summary(rows).iloc[0]
        self.assertEqual(point.dtls_ready, 2)
        self.assertEqual(point.completed, 1)
        self.assertEqual(point.handshake_ms, 115)
        self.assertEqual(point.residual_ms, 385)

    def test_matched_energy(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for i, ((stack, role), label) in enumerate(paper.CASES.items()):
                if label not in paper.SYMBOLS:
                    continue
                for j, (group, cert) in enumerate(paper.SUITES):
                    record = dict(
                        energy="codecarbon",
                        mqttsn_client=None if stack == "libcoap" else stack,
                        name="run_scenario" + role,
                        resource=role,
                        group=group,
                        certificate=cert,
                        clients=[dict(workflow_ms=1, operations=1, success=True)] * 2,
                        messages=1,
                        server_window_s=11,
                        server_cpu_ms=4,
                        cycles=None,
                        qos=1,
                        window=dict(batch_s=11, gross_j=120, idle_j=121, incremental_j=-1),
                        attempt="abc",
                        client_wolfssl_sha256="hash",
                    )
                    folder = directory / f"{i}-{j}"
                    folder.mkdir()
                    path = folder / "batch.outcome.json"
                    path.write_text(json.dumps(record))
            df = paper.energy_rows(directory)
            self.assertTrue(df.cpu_per_client.eq(2).all())
            self.assertTrue(df.incremental_j.eq(-1).all())
            self.assertTrue(df.cpu_unit.eq("ms").all())
            record["server_cpu_ms"] = None
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "CPU measure"):
                paper.energy_rows(directory)

    def test_grid_cannot_silently_drop_timeouts(self):
        rows = [
            dict(
                network=network,
                stack=stack,
                scenario=scenario,
                group="X25519",
                cert=cert,
                client=0,
                success=False,
                dtls_ms=None,
                ms=None,
                mode="pki",
            )
            for network in paper.NETWORKS
            for stack, scenario in paper.CASES
            for cert in paper.SIGNATURES
        ]
        frame = pd.DataFrame(rows)
        frame["batch"] = range(len(frame))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clients.csv"
            frame.to_csv(path, index=False)
            self.assertEqual(len(paper.read_ledger(path)), len(frame))
            frame.iloc[1:].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "balanced PKI grid"):
                paper.read_ledger(path)
