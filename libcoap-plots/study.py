"""Measurements for the comprehensive report, keyed by session and workload."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
from outcomes import FINGERPRINT, collect_outcomes

NETWORKS = ["fiducial", "smart-home", "smart-factory", "public-transport"]
SCENARIOS = ["A", "B", "C", "pub", "sub"]
KEYS = ["mode", "group", "cert", "resource", "confirm", "backend"]
# Never attribute a changed build, schedule, or source of power data to the network.
SETTINGS = [
    "Protocol",
    "Number of Clients",
    "Parallelization",
    "Sequential client gap (s)",
    "RASP Server",
    "MQTT-SN client",
    "MQTT-SN version",
    "MQTT-SN retry interval (ms)",
    "Gateway wakeup",
    "Publish QoS",
    "Messages per session",
    "Client deadline",
    "Client authentication",
    "Observer seconds",
    "Energy Measurement",
    "Energy source",
    "Async delay",
    "Resources",
]


def scenario(resource, confirm):
    if resource in ("pub", "sub"):
        return resource
    if resource == "time":
        return "C" if confirm == "non" else "A"
    return "B"


def describe(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {}
    labels, counts = np.unique(values, return_counts=True)
    lo, q1, median, q3, hi = np.percentile(values, [0, 25, 50, 75, 100])
    return dict(
        mean=values.mean(),
        median=median,
        q1=q1,
        q3=q3,
        low=lo,
        high=hi,
        mode=labels[counts.argmax()],
        sd=values.std(),
        samples=len(values),
    )


def load_session(path, selected=SCENARIOS):
    path = Path(path).resolve()
    meta = dict(
        line.split(": ", 1)
        for line in (path / "session_metadata.txt").read_text().splitlines()
        if ": " in line
    )
    if "End Time" not in meta:
        raise ValueError(f"Incomplete session {path}")
    attempts = pd.read_csv(path / "attempts.csv", sep=";", keep_default_na=False)
    if "outcome" not in attempts:
        raise ValueError(f"Missing outcome ledger in {path}. Use the historical aggregate tools.")
    n = int(meta["Number of Clients"])
    batches, clients, reliability = collect_outcomes(path, attempts, n)
    context = dict(
        session=path.name,
        network=meta["Network Condition"],
        protocol=meta["Protocol"],
        stack=meta.get("MQTT-SN client", "libcoap" if meta["Protocol"] == "coap" else "wolfmqtt"),
        scheduling=meta["Parallelization"],
        clients=n,
        energy_source=meta.get("Energy source", ""),
        gap=meta.get("Sequential client gap (s)", ""),
        iterations=int(meta["Iterations"]),
    )
    table = []
    for summary in reliability.to_dict("records"):
        resource = summary["resource"]
        sc = scenario(resource, summary["confirm"])
        if sc not in selected:
            continue
        tests = batches[batches[KEYS].eq(pd.Series({k: summary[k] for k in KEYS})).all(axis=1)]
        first = tests[tests.attempt == 1]
        rows = clients[(clients.attempt == 1) & clients.run.isin(first.run)]
        ok = rows[rows.success] if len(rows) else rows
        details = tests.loc[tests.observed, "_fingerprint"].unique()
        if len(details) > 1:
            raise ValueError(f"Mixed binaries or workloads in {path}")
        fingerprint = details[0] if len(details) else None
        info = dict(zip(FINGERPRINT, fingerprint or ()))
        actual = info.get("resource") or resource
        if not (info.get("binary_sha256") and info.get("client_sha256")):
            fingerprint = None  # Cannot match binaries across networks.
        case = sc if sc != "B" else f"B · {actual}"
        label = {"nosec": "NoSec", "psk": "PSK"}.get(
            summary["mode"], f"{summary['group']} / {summary['cert']}"
        )
        result = dict(
            **context,
            **summary,
            scenario=sc,
            case=case,
            config=label,
            actual_resource=actual,
            _match=(tuple(meta.get(k) for k in SETTINGS), fingerprint),
        )

        def values(column):
            return ok[column].dropna().to_numpy(float) if column in ok else np.array([])

        for key, series in [
            ("ms", values("workflow_ms")),
            ("dtls", values("handshake_ms")),
            ("bytes", values("frame_bytes")),
            ("frames", values("sent_frames") + values("received_frames")),
            ("sent", values("sent_frames")),
            ("received", values("received_frames")),
            ("connect", values("connect_ms")),
            ("first", values("first_operation_ms")),
            ("warm", values("warm_ms")),
        ]:
            result["_" + key] = series
            result.update({key + "_" + stat: value for stat, value in describe(series).items()})
        # Client samples describe variability. Inference uses complete, independent batches only.
        complete = first.exit_status.eq(0).all() and len(first) == context["iterations"]
        means = ok.groupby("iteration").workflow_ms.mean() if complete and len(ok) else pd.Series(dtype=float)
        result["_means"] = means
        if len(means) >= 3:
            half = stats.t.ppf(0.975, len(means) - 1) * means.sem()
            result.update(ci95_low_ms=means.mean() - half, ci95_high_ms=means.mean() + half)
        for key in ("cycles", "gross_j", "idle_j", "incremental_j", "batch_s"):
            result[key] = first[key].mean() if key in first and first[key].notna().all() else np.nan
        for key in ("gross_j", "idle_j"):
            result[key + "_sum"] = tests[key].sum() if key in tests and tests[key].notna().all() else np.nan
        result["power_w"] = (first.gross_j / first.batch_s).mean() if pd.notna(result["gross_j"]) else np.nan
        table.append(result)
    return table


def contrasts(table):
    """Report unadjusted descriptive deltas. Only repeated complete batches support tests."""
    pairs = []
    for r in table:
        for base in table:
            if base is r or base["case"] != r["case"]:
                continue
            if (
                base["network"] == "fiducial"
                and r["network"] != "fiducial"
                and base["config"] == r["config"]
                and base["backend"] == r["backend"]
                and base["_match"] == r["_match"]
                and base["_match"][1] is not None
            ):
                factor = "network"
            elif base["session"] == r["session"] and base["mode"] == "nosec" and r["mode"] != "nosec":
                factor = "security"
            elif (
                base["session"] == r["session"]
                and base["group"] == "X25519"
                and r["group"] != "X25519"
                and base["cert"] == r["cert"]
            ):
                factor = "group"
            elif (
                base["session"] == r["session"]
                and base["cert"] == "EC_P256"
                and r["cert"] != "EC_P256"
                and base["group"] == r["group"]
            ):
                factor = "certificate"
            else:
                continue
            pair = dict(
                factor=factor,
                session=r["session"],
                baseline_session=base["session"],
                network=r["network"],
                case=r["case"],
                config=r["config"],
                baseline=base["config"],
            )
            for metric in (
                "ms_mean",
                "ms_median",
                "dtls_mean",
                "bytes_mean",
                "frames_mean",
                "first_success_rate",
                "gross_j_per_operation",
                "incremental_j_per_operation",
                "cycles",
            ):
                a, b = r.get(metric), base.get(metric)
                if pd.notna(a) and pd.notna(b):
                    pair["delta_" + metric] = a - b
            x, y = r["_means"], base["_means"]
            if min(len(x), len(y)) >= 3:
                if factor == "network" and x.var() + y.var() > 0:
                    test = stats.ttest_ind(x, y, equal_var=False)
                    pair.update(test="Welch", p_value=test.pvalue)
                elif factor != "network" and x.index.equals(y.index) and (x - y).var() > 0:
                    pair.update(test="paired", p_value=stats.ttest_rel(x, y).pvalue)
            pairs.append(pair)
    return pd.DataFrame(pairs) if pairs else pd.DataFrame(columns=["factor", "session", "baseline_session"])
