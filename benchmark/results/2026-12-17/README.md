# Local benchmark results · 17 December 2026

Start with the [MQTT-SN investigation](../../../MQTTSN-RETRANSMISSIONS.md) and [post-fix recovery pilot](recovery/README.md). The paper preview and legacy experiments below predate the fixes. Keep those data sets separate when comparing completion rates, latency or energy.

## Paper preview

[Five main figures](paper/paper.pdf) · [Energy and CPU scatterplots](paper/energy-and-cpu.pdf) · [Figure notes and individual plots](paper/README.md)

The [full client table](legacy/clients.csv) contains 9,040 launches across seven workloads and four network profiles. The [batch table](legacy/batches.csv) retains partial failures. The [historical MQTT-SN stage counts](paper/mqttsn-stages.csv) came from the original client event logs and are a separate diagnostic export.

The [paired measurements](paper/measurements/) include twelve CodeCarbon batch ledgers. Each batch launched 120 clients. CPU time covers the process hosting the server or gateway. Energy covers host activity. The matched idle interval occasionally exceeded the active estimate. Preserve negative differences and use independent repetitions before drawing conclusions.

### Recreate the paper preview without hardware

Run from the root of a fresh checkout. The plotting command reads committed data and writes a new directory.

```bash
python3 -m venv .bench-env
.bench-env/bin/python -m pip install -r benchmark/requirements.txt
R=benchmark/results/2026-12-17
.bench-env/bin/python libcoap-plots/paper.py "$R/legacy/clients.csv" \
    --energy "$R/paper/measurements" -o benchmark/data/plots/rebuilt-paper
.bench-env/bin/python "$R/recovery/capture/summarize.py" \
    --output benchmark/data/plots/rebuilt-recovery
```

The paper script regenerates the main figures, paired scatterplots and six analysis tables. The recovery command regenerates the [summary](recovery/summary.csv) and [per-exchange table](recovery/exchanges.csv) from the verified ledger.

## Earlier figures and pilots

| Experiment | Reports and data |
|---|---|
| Full sweep, two clients per batch | [Overview](legacy/START-HERE.pdf) · [Seven aggregate scatterplots](legacy/aggregate-scatter.pdf) · [Fourteen matrices](legacy/aggregate-matrices.pdf) · [Totals](legacy/validation.txt) |
| Original plotting style | [Archived originals](legacy/archived-originals.pdf) · [Earlier selection](legacy/previous-three.pdf) |
| Five-client scenario pilot | [Scenario gallery](legacy/figures.pdf) · [Network comparisons](legacy/network-comparisons.pdf) · [Statistics](legacy/statistics.csv) · [Contrasts](legacy/contrasts.csv) |
| First CodeCarbon pilot, 36 clients per batch | [Overview](codecarbon/overview.pdf) · [Figures](codecarbon/figures.pdf) · [Samples](codecarbon/energy_samples.csv) · [Summary](codecarbon/summary.csv) |

The first CodeCarbon pilot used 300 ms gaps and a 15 s deadline. The paired paper measurements used 90 ms gaps. Each had one batch per condition. CPU cycles were unavailable in the first pilot. Zeroes on an archived cycles page are unusable. The snapshots include analysis inputs, outcomes and reports. Raw packet captures, unfiltered runtime logs, local credentials and native builds remain outside Git.
