"""Use the original benchmark plotters for raw sessions and cross-network comparisons."""
import argparse
from html import escape
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from study import SCENARIOS, load_session, contrasts


def plotter(name):
    """Keep the original hyphenated filenames and their standalone command lines."""
    spec = spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plots = plotter("bench-data-plots")


def measurements(row):
    """The historical plotters expect seconds, Wh and one row per configuration."""
    values = {}
    for key, metric, scale in (("ms", "duration", .001), ("dtls", "handshake", 1),
                               ("bytes", "total_bytes", 1), ("frames", "total_frames", 1)):
        if pd.isna(row.get(key + "_mean")):
            continue
        values[metric] = (row[key + "_mean"] * scale, row.get(key + "_sd", np.nan) * scale)
        if key + "_mode" in row:
            values[metric + "_range"] = {
                "mode": row[key + "_mode"], "min": row[key + "_low"], "max": row[key + "_high"]
            }
    if "_ms" in row:
        values["duration_samples"] = row["_ms"] / 1000
    for key, metric, scale in (("first_success_rate", "success", 100), ("cycles", "cpu_cycles", 1),
                               ("gross_j", "Energy (Wh)", 1/3600), ("idle_j", "idle", 1/3.6),
                               ("power_w", "Power (W)", 1)):
        if pd.notna(row.get(key)):
            values[metric] = (row[key] * scale, np.nan)
    return values


def session_plots(rows, output, save, full=True):
    """Draw the same grouped bars, error bars, boxes and discrete plots as the CSV CLI."""
    # Different resources can both be scenario B in a single run.
    delayed = sorted({r["case"] for r in rows if r["scenario"] == "B" and "case" in r})
    if len(delayed) > 1:
        immediate = [r for r in rows if r["scenario"] != "B"]
        if immediate:
            session_plots(immediate, output, save, full)
        for case in delayed:
            def save_resource(filename, **kwargs):
                ax = plt.gcf().axes[0]
                ax.set_title(ax.get_title() + ", " + case.split()[-1])
                save(filename, **kwargs)
            session_plots([r for r in rows if r["case"] == case], output, save_resource, full)
        return
    first = rows[0]
    n = first["clients"]
    p = first["scheduling"] if first["scheduling"] != "sequential" else None
    source = plots.PlotSource(output)
    options = dict(data_dir=source, p=p, save=save)
    pki_groups = sorted({r["group"] for r in rows if r["mode"] == "pki"})
    groups = pki_groups.copy()
    if any(r["mode"] == "psk" for r in rows):
        groups.append("PSK")
    certs = sorted({r["cert"] for r in rows if r["mode"] == "pki"})
    cases = [c for c in SCENARIOS if any(r["scenario"] == c for r in rows)]
    available = {c: set() for c in cases}
    for r in rows:
        case = r["scenario"]
        group = "PSK" if r["mode"] == "psk" else r["group"]
        pattern = plots.get_file_patterns(group, r["cert"], n, None, p, case)[r["mode"]]
        if pattern in source.records:
            raise ValueError(f"Ambiguous workload for {case} and {group}")
        source.records[pattern] = measurements(r)
        available[case].update(source.records[pattern])

    def bars(metric, unit=None):
        active = [case for case in cases if metric in available[case]]
        # Do not let a delayed B request flatten the scale for A and C.
        for subset in ([c for c in active if c != "B"], [c for c in active if c == "B"]):
            if subset:
                plots.create_bar_plot(metric, groups, certs, n, subset, target_unit=unit, **options)

    bars("duration", "ms")
    bars("Energy (Wh)", "mWh")
    bars("cpu_cycles")
    if full:
        for metric in ("idle", "Power (W)", "success", "handshake"):
            bars(metric)
    bars("total_bytes")
    bars("total_frames")
    for case in cases:
        args = ("duration", groups, certs, n, case)
        if "duration" in available[case]:
            if groups and any(r["scenario"] == case and "ms_mean" in r and r["mode"] != "nosec" for r in rows):
                plots.create_scatter_plot(*args, target_unit="ms", **options)
            if len(pki_groups) * len(certs) > 1:
                plots.create_heat_map("duration", pki_groups, certs, n, case, target_unit="ms", **options)
            if full and any(len(r["_ms"]) > 1 for r in rows if r["scenario"] == case):
                plots.create_box_plot(*args, target_unit="ms", log_scale=False, **options)
        if full:
            for metric in ("total_bytes", "total_frames"):
                if metric in available[case]:
                    plots.create_discrete_candlestick_plot(metric, groups, certs, n, case, **options)


def gallery(out, pages, sources):
    rows = [r for session in sources.values() for r in session]
    counts = (f"{sum(r['first_successes'] for r in rows)} of {sum(r['first_clients'] for r in rows)} "
              f"observed clients succeeded on the first attempt. "
              f"First-attempt timeouts totaled {sum(r['first_timeouts'] for r in rows)}. "
              f"Unobserved batches totaled {sum(r['unobserved_attempts'] for r in rows)}.")
    if all(r["iterations"] == 1 for r in rows):
        counts += " Each condition has one block. Comparisons are descriptive."
    notes = ("Timing and traffic include successful first attempts, even in partially failed batches. "
             "Error bars show one client standard deviation. Boxes show individual client times. "
             "Traffic ranges mark the minimum, mode and maximum. Energy and power cover batch windows. "
             "Energy per operation includes retries. Differences subtract the baseline. "
             "Exploratory tests require three complete blocks per condition. P-values are unadjusted.")
    links = {"figures.pdf": "PDF", "statistics.csv": "Statistics", "contrasts.csv": "Differences"}
    md = ["# Benchmark plots", " · ".join(f"[{v}]({k})" for k,v in links.items()), counts, notes]
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Benchmark plots</title>',
            '<style>body{max-width:1100px;margin:auto;padding:1em}img{max-width:100%}select{font:inherit}</style>',
            '<h1>Benchmark plots</h1>', " · ".join(f'<a href="{k}">{v}</a>' for k,v in links.items()),
            f"<p>{counts}</p><p>{notes}</p>",
            """<label>Plot type <select onchange="document.querySelectorAll('figure').forEach(el=>el.hidden=this.value!='All' &amp;&amp; el.dataset.type!=this.value)">""",
            "<option>All</option>", *(f"<option>{c}</option>" for c in sorted({p[1] for p in pages})),
            "</select></label>"]
    labels = {sid: f"{rows[0]['stack']} · {rows[0]['network']} ({sid})" for sid, rows in sources.items()}
    starts = {}
    for number, (_, _, section) in enumerate(pages, 1):
        starts.setdefault(section, number)
    for section, number in starts.items():
        label = f"{number}. {labels.get(section, section)}"
        md.append(f"[{label}](figures.pdf#page={number})")
        html.append(f'<br><a href="#page-{number}">{escape(label)}</a>')
    for number, (path, kind, section) in enumerate(pages, 1):
        label = f"{number}. {labels.get(section, section)}"
        md.append(f"### {label}\n\n![{kind}]({path})")
        html.append(f'<figure id="page-{number}" data-type="{kind}"><figcaption>{escape(label)}</figcaption>'
                    f'<a href="{path}"><img loading="lazy" alt="{kind}" src="{path}"></a></figure>')
    (out / "README.md").write_text("\n\n".join(md) + "\n")
    (out / "index.html").write_text("\n".join(html) + "</html>")


def build(paths, output, scenarios=SCENARIOS, comparisons_only=False):
    sources = {}
    for path in paths:
        rows = load_session(path, scenarios)
        if rows:
            sid = rows[0]["session"]
            if sid in sources:
                raise ValueError(f"Duplicate session {sid}")
            sources[sid] = rows
    table = [r for rows in sources.values() for r in rows]
    if not table:
        raise ValueError("No matching scenarios in these sessions")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    diffs = contrasts(table)
    diffs.to_csv(output / "contrasts.csv", index=False)
    pd.DataFrame([{k:v for k,v in r.items() if not k.startswith("_")} for r in table]).to_csv(
        output / "statistics.csv", index=False)
    pages = []
    pending = output / ".figures.tmp.pdf"
    with plt.rc_context():
        plots.configure_style()
        with PdfPages(pending) as pdf:
            def save(filename, **kwargs):
                name = Path(filename).name
                kind = name.split("_")[0]
                path = f"{len(pages)+1:02d}-{name}"
                fig = plt.gcf()
                pdf.attach_note(section)
                pdf.savefig(fig, bbox_inches="tight")
                fig.savefig(output / path, **kwargs)
                pages.append((path, kind, section))

            if not comparisons_only:
                for section, rows in sources.items():
                    session_plots(rows, output, save)
            section = "Network comparisons"
            network_plots(table, diffs, output, save)
    if not pages:
        if comparisons_only:
            raise ValueError("No observed matching network sessions")
        print(f"No observations to plot. See {output / 'statistics.csv'} for missing attempts.")
        return
    pending.replace(output / "figures.pdf")
    gallery(output, pages, sources)
    print(f"{len(pages)} figures in {output}")


def network_plots(table, diffs, output, save):
    """Feed only measured, matched cases to dasobral's comparison plotters."""
    matched = diffs[diffs.factor == "network"]
    if matched.empty:
        return
    compare = plotter("bench-data-compare")
    lookup = {(r["session"], r["case"], r["config"]): r for r in table}
    for (base, case), frame in matched.groupby(["baseline_session", "case"]):
        scenario = case.split()[0]
        if frame.duplicated(["network", "config"]).any():
            raise ValueError(f"Choose one matching session per network for {case}")
        inputs = {}
        deltas = []
        for pair in frame.itertuples():
            for sid in (base, pair.session):
                r = lookup[sid, case, pair.config]
                inputs[sid, pair.config] = r
            if pd.notna(getattr(pair, "delta_ms_mean", None)):
                label = compare.create_config_label(r["group"], r["cert"], r["mode"])
                deltas.append(dict(mode=r["mode"], alg=r["group"], cert=r["cert"],
                                   config_label=f"{pair.network} - {label}",
                                   mean_diff=pair.delta_ms_mean / 1000))
        data = []
        for r in inputs.values():
            if not all(key in r for key in ("ms_mean", "bytes_mean", "frames_mean")):
                continue
            for metric, mean in (("duration", r["ms_mean"]/1000), ("total_bytes", r["bytes_mean"]),
                                 ("total_frames", r["frames_mean"])):
                data.append(dict(network=r["network"].replace("-", ""), mode=r["mode"], alg=r["group"],
                                 cert=r["cert"], scenario=scenario, metric=metric, mean=mean,
                                 actual_sample_size=r["planned_batches"]))
        if data:
            compare.plot_tradeoff(data, "duration", "total_bytes", scenario, include_nosec=True,
                                  output_dir=output, save=save)
            if len({r["network"] for r in data}) > 1:
                compare.create_spider_plot(data, ["duration", "total_bytes", "total_frames"], scenario,
                                           security_modes=sorted({r["mode"] for r in data}),
                                           apply_metric_inversion=False, output_dir=output, save=save)
        if deltas:
            compare.draw_network_differences(deltas, "duration", scenario, "fiducial",
                                             sorted(frame.network.unique()), output, save=save)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sessions", type=Path, nargs="+", help="Raw session directories with an attempt ledger"
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--scenarios", default=",".join(SCENARIOS), help="Comma-separated A,B,C,pub,sub")
    parser.add_argument("--comparisons-only", action="store_true", help="Only render matched network plots")
    args = parser.parse_args()
    selected = args.scenarios.split(",")
    if set(selected) - set(SCENARIOS):
        parser.error("Choose A,B,C,pub,sub")
    build(args.sessions, args.output, selected, args.comparisons_only)
