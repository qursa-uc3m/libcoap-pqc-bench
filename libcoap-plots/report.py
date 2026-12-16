#!/usr/bin/env python3
"""Build a self-contained, headless report from one raw benchmark session."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
from results import aggregate, parse_name, read_runs

INK, MUTED, TEAL, BLUE, ORANGE = "#162d42", "#526779", "#007f75", "#375aa5", "#c65624"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42})


def summarize(paths, runs):
    fields = parse_name(paths[0])
    if any(len(r.times) != fields["n"] for r in runs):
        raise ValueError(f"Unexpected client count in {paths}")
    times = np.concatenate([r.times for r in runs]) * 1000
    run_means = np.array([r.times.mean()*1000 for r in runs])
    means = pd.DataFrame([r.stats.iloc[0] for r in runs])
    meta = runs[0].metadata

    def complete(key):
        if key in means and means[key].notna().all():
            return means[key].mean()
        return np.nan

    mode = fields["mode"]
    group = fields["group"] or meta.get("negotiated") or ""
    label = f"{group}  /  {fields['cert']}" if mode == "pki" else (
        "NoSec" if mode == "nosec" else ("PSK  /  " + group).rstrip(" /"))
    # Clients in the same batch share the same server and network conditions.
    # Only use independent repetition means for the confidence interval.
    half = np.nan
    if len(runs) >= 3:
        half = t.ppf(.975, len(runs)-1) * run_means.std(ddof=1) / np.sqrt(len(runs))
    return dict(scenario=fields["scenario"], resource=meta.get("resource") or fields["scenario"],
                configuration=label, mode=mode, group=group, certificate=fields["cert"],
                negotiated=meta.get("negotiated"), backend=meta.get("backend") or "historical",
                energy_source=meta.get("energy"), clients=fields["n"], runs=len(runs),
                samples=len(times), median_ms=np.median(times), mean_ms=times.mean(),
                ci95_low_ms=times.mean()-half, ci95_high_ms=times.mean()+half,
                p95_ms=np.percentile(times, 95) if len(times) >= 20 else np.nan,
                bytes=complete("total_bytes"), frames=complete("total_frames"),
                sent_bytes=complete("bytes_sent"), received_bytes=complete("bytes_received"),
                cycles_run=complete("cpu_cycles"), energy_mWh_run=1000*complete("Energy (Wh)"),
                power_W=complete("Power (W)"), observer_s=fields["seconds"],
                scheduling=fields["parallel"] or "sequential", client_auth=bool(fields["auth"]))


def save(fig, out, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{suffix}", dpi=160, bbox_inches="tight", pad_inches=.28)
    plt.close(fig)


def profile(rows, out, stem, title, detail):
    metrics = [("median_ms", "Median time  ·  ms", TEAL), ("p95_ms", "95th percentile  ·  ms", TEAL),
               ("bytes", "Traffic  ·  bytes", BLUE),
               ("frames", "Frames", BLUE), ("energy_mWh_run", "Energy  ·  mWh / run", ORANGE),
               ("cycles_run", "Server cycles / run", ORANGE)]
    metrics = [item for item in metrics if rows[item[0]].notna().any()]
    rows = rows.sort_values("median_ms")
    for start in range(0, len(rows), 20):
        part = rows.iloc[start:start+20]
        y = np.arange(len(part))
        height = 1.65 + .40 * len(part)
        fig, axes = plt.subplots(1, len(metrics), figsize=(3.25*len(metrics), height), squeeze=False)
        fig.subplots_adjust(wspace=.2, top=1-.86/height, bottom=.32/height)
        for i, (metric, label, color) in enumerate(metrics):
            ax = axes[0, i]
            ax.set_title(label, fontsize=10, color=color, loc="left", fontweight="bold", pad=10)
            ax.set_yticks(y, part.configuration if i == 0 else [])
            ax.set_ylim(len(y)-.45, -.55)
            maximum = max(rows[metric].max(), .000001)
            ax.set_xlim(-maximum*.035, maximum * 1.46)
            for pos, value in enumerate(part[metric]):
                ax.axhline(pos, color="#e3ebef", linewidth=.7, zorder=-1)
                if pd.isna(value):
                    ax.text(0, pos, "unavailable", color=MUTED, va="center", fontsize=8)
                    continue
                ax.plot([0, value], [pos, pos], color=color, lw=2.7, alpha=.42)
                ax.scatter(value, pos, color=color, s=24)
                number = f"{value:,.0f}" if value >= 1000 else f"{value:,.4g}"
                ax.annotate(number, (value, pos), xytext=(7, 0), textcoords="offset points",
                            va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6))
            ax.tick_params(length=0, labelbottom=False)
            ax.spines[:].set_visible(False)
        fig.text(.125, 1-.08/height, title, fontsize=15, weight="bold")
        fig.text(.125, 1-.34/height, detail, fontsize=9, color=MUTED)
        save(fig, out, f"{stem}-profile-{start//20+1}")


def matrix(rows, out, stem, title):
    pki = rows[rows["mode"] == "pki"]
    if min(pki.group.nunique(), pki.certificate.nunique()) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(max(9, pki.certificate.nunique()*2.2),
                                         2.8 + .46*pki.group.nunique()), layout="constrained")
    fig.suptitle(title, fontsize=14, weight="bold")
    for ax, metric, label, cmap in zip(axes, ["median_ms", "bytes"],
                                       ["Median time (ms)", "Mean traffic (bytes)"], ["GnBu", "PuBu"]):
        grid = pki.pivot(index="group", columns="certificate", values=metric)
        image = ax.imshow(grid, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(grid.columns)), grid.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(grid)), grid.index)
        ax.tick_params(length=0, pad=6)
        ax.set_title(label, color=MUTED, fontsize=10)
        ax.spines[:].set_visible(False)
        for (i, j), value in np.ndenumerate(grid.values):
            text = "–" if pd.isna(value) else (f"{value:,.0f}" if metric == "bytes" else f"{value:.3g}")
            ax.text(j, i, text, ha="center", va="center",
                    color="white" if image.norm(value) > .62 else INK, fontsize=9)
    save(fig, out, stem + "-matrix")


def report(session, output=None):
    session = session.resolve()
    metadata = dict(line.split(": ", 1) for line in (session / "session_metadata.txt").read_text().splitlines()
                    if ": " in line)
    count = int(metadata["Iterations"])
    if "End Time" not in metadata or int(metadata.get("Failed runs", 0)):
        raise ValueError("Incomplete session. Inspect attempts.csv and the individual run logs.")
    protocol = metadata["Protocol"]
    data = session.parent.parent.parent if session.parent.name == protocol else session.parent.parent
    out = output or data / "plots" / protocol / session.name
    agg = data / "aggregated" / protocol / session.name
    folders = [session / f"iter_{i+1}" for i in range(count)]
    names = {p.name for p in folders[0].glob("udp*.csv")}
    if not names or any({p.name for p in folder.glob("udp*.csv")} != names for folder in folders):
        raise ValueError("Missing or inconsistent results across iterations")
    retries = None
    if (session / "attempts.csv").exists():
        attempts = pd.read_csv(session / "attempts.csv", sep=";")
        retries = int(attempts.exit_status.ne(0).sum())
        if len(attempts) - retries != len(names)*count:
            raise ValueError("Number of successful runs does not match the CSVs")
    out.mkdir(exist_ok=True, parents=True)
    agg.mkdir(exist_ok=True, parents=True)
    records = []
    for name in sorted(names):
        paths = [folder / name for folder in folders]
        runs = read_runs(paths)
        records.append(summarize(paths, runs))
        aggregate(paths, agg / name, runs)
    summary = pd.DataFrame(records)
    label = "CoAP" if protocol == "coap" else "MQTT-SN"
    target = "Raspberry Pi" if metadata["RASP Server"] == "true" else "Local"
    n = int(metadata["Number of Clients"])
    context = (f"{target}  ·  {metadata['Network Condition']}  ·  {n} client{'s' if n != 1 else ''}"
               f"  ·  {count} iteration{'s' if count != 1 else ''}  ·  {metadata['Parallelization']}")
    if metadata.get("Energy Measurement") == "true":
        context += "  ·  " + metadata.get("Energy source", "energy source unknown")
    status = "Retry history unavailable."
    if retries is not None:
        status = f"Retried {retries} failed attempt(s)." if retries else "Every run succeeded on the first attempt."
    text = [f"# {label} benchmark", "", context, "", status,
            "Only completed runs contribute to the metrics.", "",
            "Times cover the client workflow. Traffic is the mean captured frame volume per client.",
            "Energy and CPU cycles cover whole runs. Missing measurements are blank.",
            "The 95% t intervals use iteration means and require at least three independent runs.",
            "The 95th percentile requires at least 20 client durations.", ""]
    if metadata.get("Energy source") == "codecarbon" and metadata["Energy Measurement"] == "true":
        text += ["CodeCarbon estimates local machine energy. Short runs include sampling overhead.", ""]
    if protocol == "mqttsn":
        text += ["The publisher includes the 1 ms pause before socket close.", ""]
    if metadata.get("PKI KEM backend") == "liboqs":
        text += ["liboqs handles the ML-KEM operations. Times include key conversion. "
                 "Signatures and any hybrid elliptic-curve operations use wolfSSL.", ""]
    elif metadata.get("PKI KEM backend") == "oqs-experimental":
        text += ["Experimental private-use DTLS groups use liboqs directly for key exchange "
                 "and wolfSSL for authentication.", ""]
    sections = summary.groupby(["scenario", "resource"])
    for (scenario, resource), rows in sections:
        if rows.configuration.duplicated().any():
            raise ValueError("Ambiguous configurations in the same scenario")
        stem = f"{scenario}-{resource.replace('?', '-')}"
        title = f"{label}   /   {scenario}   ·   {resource}" if scenario != resource else f"{label}   /   {resource}"
        if "pki" in rows["mode"].values:
            title += "   ·   " + rows.loc[rows["mode"] == "pki", "backend"].iloc[0]
        profile(rows, out, stem, title, context)
        matrix(rows, out, stem, title)
        text += [f"## {title}", ""]
        base = rows[rows["mode"] == "nosec"]
        if len(base):
            for key in ["median_ms", "bytes", "frames", "energy_mWh_run", "cycles_run"]:
                summary.loc[rows.index, "delta_" + key + "_vs_nosec"] = rows[key] - base[key].iloc[0]
        pki = rows[rows["mode"] == "pki"]
        if len(base):
            for _, row in pki.iterrows():
                if len(pki) == 1 or (row.group == "ML_KEM_768" and row.certificate == "ML_DSA_65"):
                    diff = row.median_ms - base.median_ms.iloc[0]
                    extra = row.bytes - base.bytes.iloc[0]
                    text += [f"Compared with NoSec, {row.configuration} changed median time by "
                             f"{diff:+.3g} ms and mean traffic by {extra:+,.0f} bytes per client.", ""]
        if len(pki) > 1:
            for metric, what, unit in [("median_ms", "median time", "ms"), ("bytes", "mean traffic", "bytes")]:
                best = pki.loc[pki[metric].idxmin()]
                ties = int(pki[metric].eq(best[metric]).sum())
                who = best.configuration if ties == 1 else f"{ties} configurations tied"
                text.append(f"- Lowest observed PKI {what} was {best[metric]:,.4g} {unit} ({who}).")
            text.append("")
            # Hold one PKI parameter fixed when estimating the cost of the other.
            for fixed, varying, ref in [("group", "certificate", "EC_P256"),
                                         ("certificate", "group", "X25519")]:
                for _, matched in pki.groupby(fixed):
                    baseline = matched[matched[varying] == ref]
                    if len(baseline) == 1:
                        for metric in ("median_ms", "bytes", "frames", "energy_mWh_run", "cycles_run"):
                            summary.loc[matched.index, f"delta_{metric}_vs_{ref}"] = (
                                matched[metric] - baseline[metric].iloc[0])
            classical = pki[(pki.group == "X25519") & (pki.certificate == "EC_P256")]
            if len(classical) == 1:
                for group, cert, change in [
                    ("ML_KEM_768", "EC_P256", "Changing X25519 to ML-KEM-768 with EC P-256 authentication"),
                    ("X25519", "ML_DSA_65", "Changing EC P-256 to ML-DSA-65 with X25519 key exchange"),
                ]:
                    target_row = pki[(pki.group == group) & (pki.certificate == cert)]
                    if len(target_row):
                        change_ms = target_row.median_ms.iloc[0] - classical.median_ms.iloc[0]
                        change_bytes = target_row.bytes.iloc[0] - classical.bytes.iloc[0]
                        text += [f"{change} shifted median time by {change_ms:+.3g} ms and "
                                 f"mean traffic by {change_bytes:+,.0f} bytes per client.", ""]
        text += [f"![{title}]({path.name})" for path in sorted(out.glob(stem + "-*.png"))] + [""]
    summary.to_csv(out / "summary.csv", index=False, float_format="%.9g")
    (out / "README.md").write_text("\n".join(text))
    print(f"Report in {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Path to raw session directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report(args.session, args.output)
