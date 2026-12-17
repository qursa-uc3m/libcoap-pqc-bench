"""Regression cases for raw-session analysis and cross-network comparisons."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

PLOTS = Path(__file__).resolve().parents[2] / "libcoap-plots"
sys.path.insert(0, str(PLOTS))
from study import contrasts, load_session, scenario


class Comprehensive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def session(self, network, binary="server", partial=False):
        root = self.root / network
        (root / "iter_1").mkdir(parents=True, exist_ok=True)
        (root / "session_metadata.txt").write_text(
            "Protocol: coap\nNumber of Clients: 2\nIterations: 1\nParallelization: background\n"
            f"Network Condition: {network}\nEnd Time: done\n"
        )
        ledger = "iteration;run;attempt;mode;group;cert;resource;confirm;exit_status;backend;outcome\n"
        for attempt in range(1, 3 if partial else 2):
            failed = partial and attempt == 1
            ledger += f"1;1;{attempt};nosec;;;async;;{int(failed)};native;{attempt}.json\n"
            batch = dict(
                binary_sha256=binary, client_sha256="client", group="", certificate=None,
                backend="native", resource="async?1", name="async", messages=1, cycles=None,
                energy="codecarbon", gateway_wakeup=None, server_window_s=2,
                enable_roundtrip_s=0, disable_roundtrip_s=0,
                window=dict(batch_s=2, gross_j=4, idle_j=5, incremental_j=-1), clients=[],
            )
            for client in range(2):
                timeout = failed and client == 1
                batch["clients"].append(dict(
                    client=client, operations=int(not timeout), success=not timeout,
                    handshake_started=False, timeout=timeout, workflow_ms=1000 * attempt + client,
                    sent_frames=2, received_frames=3, frame_bytes=120,
                ))
            (root / "iter_1" / f"{attempt}.json").write_text(json.dumps(batch))
        (root / "attempts.csv").write_text(ledger)
        return root

    def test_scenario_mapping(self):
        self.assertEqual(scenario("time", "con"), "A")
        self.assertEqual(scenario("time", "non"), "C")
        for role in ("pub", "sub"):
            self.assertEqual(scenario(role, ""), role)
        root = self.session("fiducial")
        self.assertFalse(load_session(root, ["A", "C"]))
        self.assertEqual(load_session(root, ["B"])[0]["case"], "B · async?1")

    def test_timeout_and_retry(self):
        row, = load_session(self.session("public-transport", partial=True))
        self.assertEqual(row["first_success_rate"], 0.5)
        self.assertEqual(row["first_timeouts"], 1)
        self.assertEqual(row["ms_samples"], 1)
        self.assertEqual(row["ms_mean"], 1000)
        self.assertEqual(row["frames_mean"], 5)
        self.assertEqual(row["gross_j_per_operation"], 8 / 3)
        self.assertEqual(row["incremental_j_per_operation"], -2 / 3)
        self.assertEqual(row["power_w"], 2)
        self.assertTrue(row["_means"].empty)

    def test_gallery_export(self):
        output = self.root / "plots"
        subprocess.run(
            [sys.executable, PLOTS / "comprehensive.py", self.session("fiducial"),
             "--scenarios", "B", "-o", output],
            check=True, stdout=subprocess.PIPE,
        )
        index = (output / "index.html").read_text()
        self.assertIn("2 of 2 observed clients", index)
        plots = list(output.glob("*.png"))
        self.assertTrue(any("barplot_coap_local_duration_ms" in f.name for f in plots))
        self.assertTrue(any("boxplot_coap_local_duration_ms" in f.name for f in plots))
        for path in plots:
            self.assertIn(path.name, index)
        # Matplotlib embeds the glyphs during finalization. Restoring its
        # default font settings too early leaves the PDF text unreadable.
        self.assertIn(b"/FontFile", (output / "figures.pdf").read_bytes())

    def test_missing_batch_is_unobserved(self):
        path = self.session("smart-home", partial=True)
        (path / "iter_1/1.json").unlink()
        row, = load_session(path)
        self.assertEqual(row["unobserved_attempts"], 1)
        self.assertFalse(row["first_clients"])
        self.assertIsNone(row["first_success_rate"])
        self.assertIsNone(row["gross_j_per_operation"])
        self.assertNotIn("ms_mean", row)

    def test_network_matching_and_independent_batches(self):
        base, = load_session(self.session("fiducial"))
        profile, = load_session(self.session("smart-home"))
        changed, = load_session(self.session("smart-factory", binary="other"))
        result = contrasts([base, profile, changed])
        self.assertEqual(result.network.tolist(), ["smart-home"])
        self.assertNotIn("p_value", result)
        base["_means"] = pd.Series([1., 2., 3.])
        profile["_means"] = pd.Series([4., 7., 8.])
        result = contrasts([base, profile])
        self.assertEqual(result.test.tolist(), ["Welch"])
        self.assertTrue(0 < result.p_value.iloc[0] < 1)
