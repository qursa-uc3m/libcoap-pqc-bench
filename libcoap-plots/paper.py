"""Generate standalone paper figures from a client ledger and paired energy runs."""

import argparse
import json
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as colors
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# Same stops, indices and symbols as tmp/example.py. Keep the plotter independent
# of the example's DNS analyzer and of the legacy benchmark renderer.
CMAP = colors.LinearSegmentedColormap.from_list("signature", ["#9fcf69", "#33acdc"])
PALETTE = CMAP(np.linspace(0, 1, 12))
SIGNATURES = {
    "FALCON_LEVEL1": ("FALCON-512", "o", 0),
    "FALCON_LEVEL5": ("FALCON-1024", "v", 1),
    "ML_DSA_44": ("ML-DSA-44", "s", 2),
    "ML_DSA_65": ("ML-DSA-65", "p", 3),
    "ML_DSA_87": ("ML-DSA-87", "h", 4),
    "EC_P256": ("ECDSA P-256", "X", 9),
    "EC_ED25519": ("Ed25519", "P", 10),
    "RSA_2048": ("RSA-2048", "d", 11),
}
NETWORKS = {
    "fiducial": "Loopback",
    "smart-home": "Smart Home",
    "smart-factory": "Smart Factory",
    "public-transport": "Public Transport",
}
CASES = {
    ("libcoap", "A"): "CoAP A",
    ("libcoap", "C"): "CoAP C",
    ("libcoap", "B"): "CoAP B",
    ("paho", "pub"): "Paho publish",
    ("paho", "sub"): "Paho subscribe",
    ("wolfmqtt", "pub"): "wolfMQTT publish",
    ("wolfmqtt", "sub"): "wolfMQTT subscribe",
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
    "axes.labelpad": 10,
    "legend.fontsize": 10,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.figsize": (11, 6),
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42,
}


def axes():
    fig, ax = plt.subplots()
    ax.grid(True, linestyle="--", which="both", color="grey", alpha=0.4)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, pdf, directory, name, caption):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{ext}")
    fig.text(0.02, -0.035, textwrap.fill(caption, 128), va="top", fontsize=10, linespacing=1.4)
    pdf.savefig(fig, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return f"[{name}]({name}.pdf)\n\n{caption}"


def read_ledger(path):
    d = pd.read_csv(path)
    if d.duplicated(["network", "batch", "client"]).any():
        raise ValueError("Duplicate attempt in client ledger")
    if not d["mode"].isin(["pki", "psk", "nosec"]).all():
        raise ValueError("Invalid security mode")
    if not d.success.isin([True, False]).all() or not (d.loc[d.success, "ms"] > 0).all():
        raise ValueError("Missing completion status or duration")
    d["workload"] = [CASES[k] for k in zip(d["stack"], d.scenario)]
    pki = d[d["mode"] == "pki"]
    counts = pki.groupby(["network", "workload", "group", "cert"]).size()
    expected = len(NETWORKS) * len(CASES) * pki.group.nunique() * len(SIGNATURES)
    if (
        pki.empty
        or len(counts) != expected
        or counts.nunique() != 1
        or set(pki.cert) != set(SIGNATURES)
        or set(pki.network) != set(NETWORKS)
        or counts.sum() != len(pki)
    ):
        raise ValueError("Expected a complete, balanced PKI grid across all networks and workloads")
    good = pki[pki.success]
    if not (good.dtls_ms.gt(0) & good.dtls_ms.le(good.ms)).all():
        raise ValueError("Incomplete or inconsistent handshake timings")
    return d


def local_transactions(d):
    local = d[(d.network == "fiducial") & d.scenario.isin(["A", "C"])].copy()
    if not local.success.all() or not local.total_bytes.gt(0).all():
        raise ValueError("Local comparison needs complete duration and traffic observations")
    if not (local.bytes_sent + local.bytes_received).eq(local.total_bytes).all():
        raise ValueError("Inconsistent byte totals")
    return local


def signature_summary(local):
    # First collapse clients and A/C within each pair, then give each group equal weight.
    pki = local[local["mode"] == "pki"]
    grouped = pki.groupby(["cert", "group"])[["ms", "total_bytes"]].median()
    rows = []
    for key in ["nosec", "psk", *SIGNATURES]:
        if key in SIGNATURES:
            values = grouped.loc[key]
        else:
            values = local.loc[local["mode"] == key, ["ms", "total_bytes"]]
            if values.empty:
                continue
        row = dict(key=key)
        for column, scale in (("ms", 1), ("total_bytes", 0.001)):
            for q in (25, 50, 75):
                row[f"{column}_{q}"] = values[column].quantile(q / 100) * scale
        rows.append(row)
    return pd.DataFrame(rows)


def label_point(ax, x, y, label, offset):
    ax.annotate(
        label,
        (x, y),
        xytext=offset,
        textcoords="offset points",
        va="center",
        ha="right" if offset[0] < 0 else "left",
        fontsize=10,
        arrowprops=dict(arrowstyle="-", color=".35", lw=0.8, shrinkB=8),
    )


def signature_plot(local, out):
    table = signature_summary(local)
    table.rename(columns=lambda s: s.replace("total_bytes", "kB")).to_csv(
        out / "signatures.csv", index=False
    )
    fig, ax = axes()
    offsets = {
        "nosec": (15, 0),
        "psk": (-15, 0),
        "EC_P256": (44, -15),
        "EC_ED25519": (-42, -7),
        "RSA_2048": (-45, 10),
        "ML_DSA_44": (-25, -44),
        "ML_DSA_65": (12, -42),
        "ML_DSA_87": (-35, 38),
        "FALCON_LEVEL1": (45, 0),
        "FALCON_LEVEL5": (45, 0),
    }
    for r in table.itertuples():
        if r.key in SIGNATURES:
            label, marker, idx = SIGNATURES[r.key]
            color = PALETTE[idx]
            ax.errorbar(
                r.total_bytes_50,
                r.ms_50,
                fmt="none",
                xerr=[[r.total_bytes_50 - r.total_bytes_25], [r.total_bytes_75 - r.total_bytes_50]],
                yerr=[[r.ms_50 - r.ms_25], [r.ms_75 - r.ms_50]],
                ecolor="#68747a",
                elinewidth=1.15,
                capsize=3,
            )
        else:
            label, marker, color = ("NoSec", "D", "white") if r.key == "nosec" else ("PSK", "^", "#aaa")
        ax.scatter(
            r.total_bytes_50,
            r.ms_50,
            color=color,
            marker=marker,
            edgecolor="black",
            linewidth=1.1,
            s=120,
            zorder=5,
            label=label,
        )
        label_point(ax, r.total_bytes_50, r.ms_50, label, offsets[r.key])
    ax.set_yscale("log")
    ticks = [2, 3, 5, 10, 15, 20, 30, 50, 70, 100, 150]
    ax.set_yticks(ticks, labels=ticks)
    ax.minorticks_off()
    ax.set_xlabel("Traffic per exchange (kB)")
    ax.set_ylabel("Client duration (ms)")
    return fig


def traffic_plot(local, out):
    # Keep one factor fixed. Actual totals retain both traffic directions.
    selections = [
        ("X25519", "EC_P256", "X25519 + ECDSA P-256"),
        ("ML_KEM_512", "EC_P256", "ML-KEM-512"),
        ("ML_KEM_768", "EC_P256", "ML-KEM-768"),
        ("X25519MLKEM768", "EC_P256", "X25519 + ML-KEM-768"),
        ("ML_KEM_1024", "EC_P256", "ML-KEM-1024"),
        ("HQC_3", "EC_P256", "HQC-3"),
        ("FRODOKEM_640_SHAKE", "EC_P256", "FrodoKEM-640-SHAKE"),
    ]
    divider = len(selections)
    selections += [
        ("X25519", c, SIGNATURES[c][0])
        for c in ("FALCON_LEVEL1", "FALCON_LEVEL5", "ML_DSA_44", "ML_DSA_65", "ML_DSA_87")
    ]
    t = local.groupby(["group", "cert"])[["bytes_sent", "bytes_received", "total_frames"]].mean()
    t = t.loc[[(g, c) for g, c, _ in selections]].reset_index()
    t.to_csv(out / "traffic.csv", index=False)
    fig, ax = axes()
    y = np.arange(len(t), dtype=float)
    y[1:] += 0.55
    y[divider:] += 0.55
    for field, offset, label, idx in [
        ("bytes_sent", 0, "Client to server", 0),
        ("bytes_received", t.bytes_sent, "Server to client", 11),
    ]:
        ax.barh(
            y,
            t[field] / 1000,
            left=offset / 1000,
            height=0.65,
            color=PALETTE[idx],
            edgecolor="black",
            linewidth=0.8,
            label=label,
        )
    ax.set_yticks(y, labels=[s[2] for s in selections])
    ax.set_ylim(y[-1] + 0.65, -0.7)
    ax.grid(False, axis="y")
    for pos in [y[1] - 0.775, y[divider] - 0.775]:
        ax.axhline(pos, color="grey", lw=0.65)
    ax.set_xlabel("Mean traffic per exchange (kB)")
    ax.legend(loc="upper right", framealpha=1)
    return fig


def phase_summary(pki):
    rows = []
    for (workload, network), block in pki.groupby(["workload", "network"]):
        ok = block[block.success]
        rows.append(
            dict(
                workload=workload,
                network=network,
                attempts=len(block),
                completed=len(ok),
                dtls_ready=block.dtls_ms.notna().sum(),
                handshake_ms=ok.dtls_ms.median(),
                workflow_ms=ok.ms.median(),
                residual_ms=(ok.ms - ok.dtls_ms).median(),
            )
        )
    return pd.DataFrame(rows)


def phases_plot(pki, out):
    t = phase_summary(pki)
    t.to_csv(out / "phases.csv", index=False)
    fig, ax = axes()
    cases = list(CASES.values())
    for i, (network, label) in enumerate(NETWORKS.items()):
        group = t[t.network == network].set_index("workload").loc[cases]
        y = np.arange(len(group)) + (i - 1.5) * 0.19
        color = PALETTE[[0, 4, 8, 11][i]]
        symbol = ["o", "s", "^", "D"][i]
        ax.hlines(y, group.handshake_ms, group.workflow_ms, colors=color, lw=2.3)
        for field in ("handshake_ms", "workflow_ms"):
            ax.scatter(
                group[field],
                y,
                marker=symbol,
                s=44,
                edgecolor="black",
                linewidth=0.8,
                facecolor=color if field == "workflow_ms" else "white",
                zorder=3,
                label=label if field == "workflow_ms" else None,
            )
    ax.set_yticks(range(len(cases)), labels=cases)
    ax.set_ylim(len(cases) - 0.45, -0.55)
    ax.grid(False, axis="y")
    for i in range(len(cases) - 1):
        ax.axhline(i + 0.5, lw=0.5, color=".75")
    ax.set_xscale("log")
    ax.minorticks_off()
    ticks = [10, 20, 50, 100, 200, 500, 1000, 1500]
    ax.set_xticks(ticks, labels=ticks)
    ax.set_xlabel("Median duration (ms)")
    handles, _ = ax.get_legend_handles_labels()
    for label, color in [("DTLS", "white"), ("Full exchange", "black")]:
        handles.append(
            Line2D(
                [],
                [],
                color="black",
                marker="o",
                markerfacecolor=color,
                ls="none",
                markersize=6,
                label=label,
            )
        )
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=6,
        columnspacing=1.25,
        handletextpad=0.4,
        frameon=False,
    )
    return fig


def completion_curve(block):
    times = np.sort(block.loc[block.success, "ms"].to_numpy() / 1000)
    return np.r_[0.0, times], np.arange(len(times) + 1) * 100.0 / len(block)


def completion_plot(pki, out):
    fig, ax = axes()
    table = []
    transport = pki[pki.network == "public-transport"]
    for i, label in enumerate(CASES.values()):
        rows = transport[transport.workload == label]
        x, y = completion_curve(rows)
        if x[-1] > 8:
            raise ValueError("Observed duration exceeds the specified deadline")
        x, y = np.r_[x, 8], np.r_[y, y[-1]]
        table.append(pd.DataFrame(dict(workload=label, seconds=x, completed_pct=y)))
        ax.step(
            x,
            y,
            where="post",
            label=f"{label}  ({int(rows.success.sum())}/{len(rows)})",
            color=PALETTE[[0, 2, 4, 7, 7, 11, 11][i]],
            linewidth=2.1,
            linestyle=["-", "--", ":", "-", "--", "-", "--"][i],
        )
    pd.concat(table).to_csv(out / "completion.csv", index=False)
    ax.set(xlim=(0, 8), ylim=(0, 103), xticks=range(9))
    ax.set_xlabel("Time since client start (s)")
    ax.set_ylabel("Completed exchanges (% of attempts)")
    ax.legend(loc="lower right", framealpha=1)
    return fig


def half_ready(series):
    """First time at which at least half the attempts reported a ready DTLS session."""
    times = series.dropna().sort_values()
    target = (len(series) + 1) // 2
    return times.iloc[target - 1] if len(times) >= target else np.nan


def handshake_plot(pki, out):
    t = (
        pki.groupby(["cert", "network"])
        .dtls_ms.agg(attempted="size", ready="count", half_ready_ms=half_ready)
        .reset_index()
    )
    t.to_csv(out / "handshake.csv", index=False)
    data = t.pivot(index="cert", columns="network", values="half_ready_ms")
    fig, ax = axes()
    offsets = {
        "EC_ED25519": (15, 35),
        "EC_P256": (55, -22),
        "RSA_2048": (42, 4),
        "ML_DSA_44": (-22, -32),
        "ML_DSA_65": (30, -5),
        "ML_DSA_87": (30, 0),
        "FALCON_LEVEL1": (0, 27),
        "FALCON_LEVEL5": (-22, 18),
    }
    for cert, (label, marker, idx) in SIGNATURES.items():
        x, y = data.loc[cert, ["fiducial", "public-transport"]]
        if not np.isfinite([x, y]).all():
            raise ValueError(f"DTLS did not reach 50% for {cert}")
        ax.scatter(
            x, y, marker=marker, color=PALETTE[idx], edgecolor="black", linewidth=1.2, s=120, zorder=5
        )
        label_point(ax, x, y, label, offsets[cert])
    ax.set_xscale("log")
    ax.margins(x=0.12, y=0.19)
    ax.minorticks_off()
    ticks = [8, 10, 15, 20, 30, 40, 60, 80, 100]
    ax.set_xticks(ticks, labels=ticks)
    ax.set_xlabel("Time to 50% DTLS readiness on loopback (ms)")
    ax.set_ylabel("Time to 50% on Public Transport (ms)")
    return fig


def main_figures(d, out):
    local = local_transactions(d)
    pki = d[d["mode"] == "pki"]
    count = local.group.nunique()
    attempts = len(pki[(pki.network == "fiducial") & (pki.cert == "EC_P256")])
    specs = [
        (
            signature_plot,
            local,
            "01-latency-traffic",
            f"CoAP A and C on loopback. For each certificate we pool both workloads within each of the {count} "
            "key exchanges. Symbols and bars show the median and interquartile range of the resulting group medians. "
            "NoSec and PSK are separate controls. Traffic includes captured frames in both directions.",
        ),
        (
            traffic_plot,
            local,
            "02-traffic-direction",
            "Traffic per CoAP A or C exchange on loopback. The first row uses X25519 and an ECDSA P-256 certificate. "
            "The middle rows vary key exchange at fixed ECDSA P-256. The lower rows vary certificate at fixed X25519. "
            "One kB is 1,000 bytes.",
        ),
        (
            handshake_plot,
            pki,
            "03-handshake",
            "Time from DTLS start until half of all clients have reported a completed handshake. Each certificate "
            f"covers {attempts} attempts across all seven workloads on each network. Clients with no ready event remain in "
            "the denominator. The loopback axis is logarithmic.",
        ),
        (
            phases_plot,
            pki,
            "04-network-timing",
            "Open and filled symbols show median handshake and full client durations for the same successful PKI clients. "
            "CoAP A and C use confirmable and non-confirmable requests. CoAP B includes a requested "
            "one-second delay. MQTT-SN publish uses QoS 1. The profiles vary delay, jitter, loss and rate together.",
        ),
        (
            completion_plot,
            pki,
            "05-completion",
            "Cumulative completion on the Public Transport profile. Each workload includes all key exchanges and "
            "certificates. Timeouts remain in the denominator through the eight-second deadline. Counts give "
            "completions over attempts. Each client starts a fresh session.",
        ),
    ]
    with PdfPages(out / "paper.pdf") as pdf:
        return [save(plot(data, out), pdf, out, stem, caption) for plot, data, stem, caption in specs]


SUITES = {
    ("X25519", "EC_P256"): "X25519 + ECDSA P-256",
    ("ML_KEM_768", "ML_DSA_65"): "ML-KEM-768 + ML-DSA-65",
}
SYMBOLS = {
    "CoAP A": "o",
    "CoAP C": "v",
    "Paho publish": "s",
    "Paho subscribe": "P",
    "wolfMQTT publish": "D",
    "wolfMQTT subscribe": "X",
}


def energy_rows(folder):
    """Only pair measurements obtained in the very same active window."""
    records = []
    for path in sorted(folder.glob("*/*.outcome.json")):
        r = json.loads(path.read_text())
        clients = r["clients"]
        w = r["window"]
        if (
            r["energy"] != "codecarbon"
            or w["batch_s"] < 10
            or r["messages"] != 1
            or abs(w["batch_s"] - r["server_window_s"]) > 0.1
            or not all(c["success"] and c["operations"] == 1 for c in clients)
            or not np.isclose(w["gross_j"] - w["idle_j"], w["incremental_j"])
        ):
            raise ValueError(f"Incomplete or mismatched batch in {path}")
        stack = r["mqttsn_client"] or "libcoap"
        role = r["resource"] if r["mqttsn_client"] else r["name"].split("_scenario")[-1]
        workload = CASES[stack, role]
        if role == "pub" and r["qos"] != 1:
            raise ValueError(f"Expected QoS 1 in {path}")
        suite = SUITES[r["group"], r["certificate"]]
        records.append(
            dict(
                workload=workload,
                suite=suite,
                clients=len(clients),
                batch_s=w["batch_s"],
                mean_ms=np.mean([c["workflow_ms"] for c in clients]),
                cpu_ms=r.get("server_cpu_ms"),
                cycles=r.get("cycles"),
                gross_j=w["gross_j"],
                idle_j=w["idle_j"],
                incremental_j=w["incremental_j"],
                attempt=r["attempt"],
                wolfssl=r["client_wolfssl_sha256"],
            )
        )
    t = pd.DataFrame(records)
    expected = {(case, suite) for case in SYMBOLS for suite in SUITES.values()}
    if (
        len(t) != len(expected)
        or set(zip(t.workload, t.suite)) != expected
        or t.clients.nunique() != 1
        or t.wolfssl.nunique() != 1
    ):
        raise ValueError("Expected one matched energy batch per workload and suite")
    if t.cycles.notna().all() and t.cycles.gt(0).all():
        t["cpu_per_client"] = t.cycles / t.clients / 1e6
        units = "million cycles"
    elif t.cpu_ms.notna().all() and t.cpu_ms.gt(0).all():
        t["cpu_per_client"] = t.cpu_ms / t.clients
        units = "ms"
    else:
        raise ValueError("No consistent, positive server CPU measure across energy runs")
    t["cpu_unit"] = units
    return t


def energy_figures(folder, out):
    t = energy_rows(folder)
    t.to_csv(out / "energy.csv", index=False)
    units = t.cpu_unit.iloc[0]
    labels = {
        "cpu_per_client": f"Server or gateway CPU per client ({units})",
        "mean_ms": "Mean client duration (ms)",
        "incremental_j": "Batch energy above idle (J)",
    }
    styles = dict(zip(SUITES.values(), [PALETTE[11], PALETTE[0]]))
    pages = []
    with PdfPages(out / "energy-and-cpu.pdf") as pdf:
        for x, y, name in [
            ("cpu_per_client", "incremental_j", "energy-cpu"),
            ("mean_ms", "incremental_j", "energy-time"),
            ("mean_ms", "cpu_per_client", "cpu-time"),
        ]:
            fig, ax = axes()
            if y == "incremental_j":
                ax.axhline(0, color=".3", lw=1.1, ls="--")
            for case, marker in SYMBOLS.items():
                pair = t[t.workload == case]
                ax.plot(pair[x], pair[y], color=".7", lw=1, zorder=1)
                for _, r in pair.iterrows():
                    ax.scatter(
                        r[x],
                        r[y],
                        s=125,
                        marker=marker,
                        edgecolor="black",
                        linewidth=1.15,
                        facecolor=styles[r.suite],
                        zorder=4,
                    )
            handles = [
                Line2D(
                    [],
                    [],
                    marker=m,
                    ls="none",
                    markersize=8,
                    markeredgecolor="black",
                    markerfacecolor="white",
                    label=k,
                )
                for k, m in SYMBOLS.items()
            ]
            ax.legend(
                handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.075), frameon=False
            )
            for i, (suite, color) in enumerate(styles.items()):
                ax.scatter(
                    0.16 + i * 0.44,
                    1.04,
                    color=color,
                    marker="o",
                    edgecolor="black",
                    s=95,
                    transform=ax.transAxes,
                    clip_on=False,
                )
                ax.text(0.18 + i * 0.44, 1.04, suite, va="center", transform=ax.transAxes, fontsize=10)
            ax.set_xlabel(labels[x])
            ax.set_ylabel(labels[y])
            ax.margins(0.08, 0.12)
            n = t.clients.iloc[0]
            caption = {
                "energy-cpu": f"Each line pairs two batches of {n} clients for the same workload. "
                "The horizontal axis measures CPU use by the server or gateway per client. "
                "The vertical axis gives CodeCarbon's host estimate for the entire batch after subtracting "
                "an equal interval of idle activity.",
                "energy-time": f"Mean client duration excludes the 90 ms gaps between the {n} sequential "
                "clients. Batch energy includes these gaps. Negative differences arise when CodeCarbon "
                "estimates higher host energy during the matched idle interval.",
                "cpu-time": f"Mean client duration and server or gateway CPU use on loopback. Lines connect "
                f"the two suites within a workload. Each mean covers {n} clients in one batch, with a "
                "fresh DTLS session for each client.",
            }[name]
            pages.append(save(fig, pdf, out, name, caption))
    return pages


def build(ledger, out, energy=None):
    d = read_ledger(ledger)
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        pages = main_figures(d, out)
        pki = d[d["mode"] == "pki"]
        n = len(pki) // (len(NETWORKS) * len(CASES))
        head = [
            "# Paper figures",
            "[Main figures](paper.pdf)",
            f"This local pilot used {n // (len(SIGNATURES) * pki.group.nunique())} clients per configuration. "
            f"The workers shared one host. The sweep covers {pki.group.nunique()} key exchanges, eight certificates "
            f"and seven workloads on four network profiles. Each workload has {n} PKI attempts per network. "
            "These observations cannot establish a performance ranking on constrained devices.",
            *pages,
        ]
        if energy:
            head += [
                "## Paired measurements",
                "[Energy and CPU](energy-and-cpu.pdf)",
                "The local CodeCarbon pilot covers CoAP A and C and both MQTT-SN implementations. "
                "CoAP B includes a one-second wait per operation and appears only in the full sweep. "
                "The CPU clock measures the server or gateway process across all threads. The energy "
                "estimate includes other host activity. Only one batch was measured per pair. "
                "[Batch values](energy.csv) include both active and idle energy.",
                *energy_figures(energy, out),
            ]
    (out / "README.md").write_text("\n\n".join(head) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clients", type=Path, help="Four-profile clients.csv from the full sweep")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--energy", type=Path, help="Directory of paired CodeCarbon batch ledgers")
    args = parser.parse_args()
    build(args.clients, args.output, args.energy)
