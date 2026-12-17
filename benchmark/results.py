"""Common filename and iteration CSV handling for aggregation and plots."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

NETWORK = ["frames_sent", "bytes_sent", "frames_received", "bytes_received",
           "total_frames", "total_bytes"]
ENERGY = ["Power (W)", "Max Power (W)", "Energy (Wh)"]


def parse_name(path):
    name = Path(path).stem.removesuffix("_filtered")
    match = re.fullmatch(
        r"udp(?P<rasp>_rasp)?_(?P<protocol>conv|mqttsn)_stats"
        r"(?:_(?P<params>[a-zA-Z0-9_-]+?))?_n(?P<n>\d+)"
        r"(?:_s(?P<seconds>\d+))?(?:_(?P<parallel>parallel|background))?"
        r"_(?P<mode>pki|psk|nosec)(?P<auth>_client-auth)?(?P<example>_example_data)?"
        r"_(?:scenario)?(?P<scenario>[ABC]|pub|sub)", name)
    if not match:
        raise ValueError(f"Unrecognized result name {path}")
    values = match.groupdict()
    params = values.pop("params") or ""
    values["group"], values["cert"] = params, None
    if values["mode"] == "pki":
        parts = re.fullmatch(r"(?:(.+)_)?((?:ML_DSA|DILITHIUM|RSA|EC|FALCON)_[A-Z0-9]+)", params)
        if not parts:
            raise ValueError(f"Unknown PKI parameters in {path}")
        values["group"], values["cert"] = parts.groups()
    values["protocol"] = "coap" if values["protocol"] == "conv" else "mqttsn"
    values["n"] = int(values["n"])
    return values


@dataclass
class Iteration:
    times: np.ndarray
    stats: pd.DataFrame
    metadata: dict


def read_iteration(path):
    path = Path(path)
    frame = pd.read_csv(path, sep=";", dtype=str)
    sep = frame.index[frame.duration.str.startswith("---", na=False)].item()
    times = pd.to_numeric(frame.duration.iloc[:sep]).to_numpy(dtype=float)
    if not len(times) or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError(f"Invalid durations in {path}")
    stats = frame.iloc[sep+1:].reset_index(drop=True).apply(pd.to_numeric, errors="coerce")
    if len(stats) < 2 or not np.isfinite(stats.at[0, "duration"]):
        raise ValueError(f"Missing summary in {path}")
    # Recover a missing energy summary only from this exact iteration.
    energy = "energy" + path.name[3:]
    if pd.isna(stats.loc[0].get("Energy (Wh)")):
        for folder in (path.parent / "energy-data", path.parent):
            if (folder / energy).is_file():
                data = pd.read_csv(folder / energy, sep=";")
                stats.loc[0, ENERGY] = data.iloc[-2][ENERGY].astype(float)
                break
    if stats.loc[0].get("cpu_cycles") == 0:
        stats.at[0, "cpu_cycles"] = np.nan
    sidecar = path.with_suffix(".json")
    meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    if (path.parent.parent / "attempts.csv").is_file():
        expected = parse_name(path)
        if not meta or len(times) != expected["n"] or len(meta.get("flows", [])) != len(times):
            raise ValueError(f"Missing metadata or incomplete client data in {path}")
        if meta["group"] != expected["group"] or meta["certificate"] != expected["cert"]:
            raise ValueError(f"Configuration does not match {path}")
        flows = np.asarray(meta["flows"], dtype=float)
        if (flows.shape != (len(times), len(NETWORK)) or not np.isfinite(flows).all()
                or not np.allclose(flows.mean(axis=0), stats.loc[0, NETWORK])
                or not np.isclose(times.mean(), stats.at[0, "duration"])):
            raise ValueError(f"Summary does not match the recorded samples in {path}")
    return Iteration(times, stats, meta)


def read_runs(paths):
    """Keep distinct builds, workloads and measurement sources separate."""
    runs = [read_iteration(path) for path in paths]
    for key in ("binary_sha256", "client_sha256", "wolfssl_sha256", "adapter_sha256",
                "client_wolfssl_sha256", "client_adapter_sha256", "backend",
                "mqttsn_client", "mqttsn_version", "mqttsn_library_sha256", "mqttsn_retry_ms",
                "negotiated", "resource", "energy", "machine", "messages", "gateway_wakeup", "host", "qos"):
        if len({r.metadata.get(key) for r in runs}) != 1:
            raise ValueError(f"Inconsistent {key} across iterations for {paths[0]}")
    return runs


def aggregate(paths, output, runs=None):
    """Preserve the iteration-block layout consumed by the historical tools."""
    if runs is None:
        runs = read_runs(paths)
    columns = runs[0].stats.columns
    rows = []
    for run in runs:
        rows.extend(run.stats.reindex(range(5)).values.tolist())
        rows.append([""] * len(columns))
    means = pd.DataFrame([run.stats.iloc[0] for run in runs]).reset_index(drop=True)
    stds = pd.DataFrame([run.stats.iloc[1] for run in runs]).reset_index(drop=True)
    # Energy and cycles are one observation per run. Client timings and
    # UDP conversations are populations of different sizes across runs.
    avg, sd = means.mean(skipna=False), means.std(ddof=1, skipna=False)
    times = np.concatenate([r.times for r in runs])
    avg.duration, sd.duration = times.mean(), times.std()
    counts = np.array([len(r.times) for r in runs])
    for key in NETWORK:
        if key not in means:
            continue
        mu = means[key].to_numpy()
        avg[key] = np.average(mu, weights=counts)
        variance = stds[key].to_numpy() ** 2 + (mu - avg[key]) ** 2
        sd[key] = np.sqrt(np.average(variance, weights=counts))
    rows += [["------------"] * len(columns), avg.tolist(), sd.tolist()]
    # The mode of iteration modes is not a pooled mode. Only report pooled
    # frequencies when the per-conversation counts are available.
    pooled = pd.DataFrame(index=range(3), columns=columns, dtype=float)
    if all(r.metadata.get("flows") for r in runs):
        raw = np.array([flow for r in runs for flow in r.metadata["flows"]])
        for key, values in zip(NETWORK, raw.T):
            labels, freq = np.unique(values, return_counts=True)
            mode = labels[freq.argmax()]
            pooled[key] = [mode, sum(values < mode), sum(values > mode)]
    rows.extend(pooled.values.tolist())
    if all(len(r.stats) >= 9 for r in runs):
        low = pd.DataFrame([r.stats.iloc[6] for r in runs]).min()
        high = pd.DataFrame([r.stats.iloc[7] for r in runs]).max()
        rows += [["======"] * len(columns), low.tolist(), high.tolist(), (high-low).tolist()]
    pd.DataFrame(rows, columns=columns).to_csv(output, sep=";", index=False)
