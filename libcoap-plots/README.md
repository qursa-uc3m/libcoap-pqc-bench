# CoAP and MQTT-SN reports

## Paper preview

The separate [paper renderer](paper.py) reads the combined four-profile client ledger from the local sweep. The example uses the 17 December pilot. Individual session reports have a different schema. Run from the repository root.

```bash
plots=benchmark/data/plots
.bench-env/bin/python libcoap-plots/paper.py "$plots/all-algorithms-20261217/clients.csv" \
    --energy "$plots/paper-preview/measurements" -o "$plots/paper-preview"
```

Open `paper.pdf` for the network and algorithm comparisons. Each page contains one plot and its caption. The individual vector PDFs omit the caption for use in LaTeX. The directory also contains 300 dpi PNGs and the plotted values in CSV format. The existing session and comparison commands remain independent.

Omit `--energy` to render only the main figures. To collect new paired data, use `bash benchmark/paper-energy.sh DESTINATION` with a fresh directory, then pass that directory to `--energy`. The script needs the local benchmark dependencies, Mosquitto and Linux user and network namespaces. It starts an isolated broker. Each configuration runs once, with 120 sequential clients and a 90 ms gap. The pilot covers CoAP A and C and MQTT-SN publication and subscription with Paho and wolfMQTT. Scenario B adds a one-second wait per operation and is excluded from this energy comparison.

`energy-and-cpu.pdf` uses only matched batch observations. Server or gateway CPU is divided by the number of clients. When perf counters are unavailable, the managed runner records the process CPU clock in `server_cpu_ms`. The renderer rejects mixed units. Energy is the CodeCarbon host estimate for the entire batch minus an equal idle interval. Keep negative differences in the analysis. One batch per condition cannot separate host noise from small energy effects.

## Session reports

Use `-report` with the benchmark suite, or regenerate a session report from the repository root.

```bash
.bench-env/bin/python libcoap-plots/report.py benchmark/data/raw/coap/SESSION_ID
.bench-env/bin/python libcoap-plots/report.py benchmark/data/raw/mqttsn/SESSION_ID
```

Replace `SESSION_ID` with the folder name. The report uses a headless Matplotlib backend. It writes `plots/<protocol>/<session>` and `aggregated/<protocol>/<session>` beside the raw data tree. Use `--output PATH` to change the report destination.

- Read [measurement boundaries](../benchmark/METHODOLOGY.md). New sessions include `reliability.csv` for first attempts and energy per completed operation, `clients.csv` for client outcomes and `batches.csv` for timing windows. The historical plots and summary use only complete batches.
- Start with `README.md` for the settings, retry count, observed differences and plots. Both reporting commands use dasobral's original drawing functions in `bench-data-plots.py`, with the protocol labels and 300 dpi output from the later CoAP and MQTT-SN revisions.
- Duration bars and scatter plots show the mean and one client standard deviation. Heatmaps use the same mean for each group and certificate combination. The traffic bars show means for the raw-session reports. Energy and cycle bars represent whole batches.
- The original Computer Modern typography uses LaTeX, dvipng and the type1cm, type1ec and siunitx packages. Reports use a serif fallback when these tools are missing.
- `summary.csv` includes directional traffic, mean and median workflow time, p95 with at least 20 clients across runs, and a 95% Student t interval on iteration means with at least three runs. Interpret that interval only when repetitions are independent.
- Differences are absolute changes within the same scenario and resource. `vs_nosec` uses plain UDP. `vs_EC_P256` holds the group fixed and `vs_X25519` holds the certificate fixed. A missing comparison or measurement stays blank.
- Frame lengths include captured headers and retransmissions. Energy is in mWh per batch and cycles bracket the client batch on the server or gateway. Older sessions counted the entire process lifetime. Neither is a per-client measurement. Keep CodeCarbon estimates separate from metered Pi runs.

## Comprehensive analysis

Use `-comprehensive` on a new benchmark run, or add `--comprehensive` to either report command above. Open `analysis/index.html` in the session report to filter by plot type. The same directory contains a multipage PDF, PNGs, `statistics.csv` and `contrasts.csv`.

To compare existing runs, pass the raw session directories together. Replace the uppercase names below with the actual directory names. Use a separate output directory for each selection.

```bash
./libcoap-plots/generate_all_plots.sh \
    benchmark/data/raw/coap/{FIDUCIAL,SMART_HOME,SMART_FACTORY,PUBLIC_TRANSPORT} \
    --scenarios A,B,C -o benchmark/data/plots/coap-networks

./libcoap-plots/generate_all_plots.sh benchmark/data/raw/mqttsn/{PAHO,WOLFMQTT} \
    --scenarios pub,sub -o benchmark/data/plots/mqttsn

# Render the original layouts from one directory of aggregated CSVs
./libcoap-plots/generate_all_plots.sh --classic benchmark/data/aggregated/coap/SESSION_ID \
    -o benchmark/data/plots/classic
```

- A and C are confirmable and non-confirmable GETs. B shows the recorded delayed response or observation resource. Delayed requests are plotted separately from A and C. MQTT-SN bars group publish and subscribe by algorithm. Omitting `--scenarios` selects every recorded scenario.
- Client distributions, time, DTLS and traffic use successful first attempts, including successes within partially failed batches. Success rates use all observed first attempts. Missing batches have a separate count. The standard summary and classic plots use complete batches.
- Each boxplot shows client samples. Traffic candlesticks mark minimum, mode and maximum. The smallest mode wins ties. Radar plots scale each metric from its observed minimum to its maximum across configurations and networks. Energy and power use batch windows. Energy per completed operation includes retries. Unavailable measurements stay blank.
- The original `bench-data-compare.py` draws trade-offs, radar plots and differences in mean duration from the matched `fiducial` run. Add `--comparisons-only` for just these figures. Use one session per profile with the same workloads, builds, scheduling and energy settings. Other contrasts measure changes from NoSec, X25519 or EC P-256 within a session. The difference plots show seconds and the CSV duration columns use milliseconds. A change in first-attempt success of 0.1 means ten percentage points.
- Exploratory timing tests use means of independent blocks. They require at least three complete first-attempt blocks per condition. Within-session tests pair by iteration. Network tests use Welch's t-test. P-values are unadjusted. No outliers are discarded.

The `--classic` option reads historical aggregates directly. It also accepts older `benchmark/data/aggregated/SESSION_ID` layouts. It infers the configuration from filenames and generates iteration boxplots when repetitions exist. The remaining reference describes the original plotting and comparison tools.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Scripts Overview](#scripts-overview)
- [Usage Guide](#usage-guide)
- [Data Format](#data-format)
- [Visualization Types](#visualization-types)
- [Network Comparison](#network-comparison)
- [Data Filtering](#data-filtering)
- [Examples](#examples)
- [Advanced Usage](#advanced-usage)
- [Output Files](#output-files)
- [Troubleshooting](#troubleshooting)

## 🎯 Overview

This toolkit analyzes performance metrics from CoAP benchmarks across:
- **Security Modes**: PKI, PSK, NoSec
- **Post-Quantum Algorithms**: KYBER, DILITHIUM, FALCON
- **Classical Algorithms**: RSA, ECDSA, Ed25519
- **Network Conditions**: Fiducial (baseline), Smart Home, Smart Factory, Public Transport
- **Metrics**: Duration, Energy consumption, CPU cycles, Power usage, Frame/byte counts

## ✨ Features

- **Multiple Visualization Types**: Scatter plots, bar charts, heat maps, box plots, candlestick plots, spider plots
- **Statistical Analysis**: Comprehensive significance testing for network and algorithm differences
- **Data Filtering**: Advanced outlier detection and removal with statistical recalculation
- **Publication-Ready Output**: LaTeX-formatted plots with customizable styling
- **Batch Processing**: Automated analysis across multiple networks and configurations
- **Comparative Analysis**: Cross-network performance impact assessment

## 📦 Installation

### Prerequisites

```bash
# Required Python packages
pip install pandas numpy matplotlib scipy adjustText

# Optional: LaTeX for publication-quality plots
# Ubuntu/Debian:
sudo apt-get install texlive-latex-base texlive-latex-recommended texlive-latex-extra

# macOS:
brew install --cask mactex
```

### Setup

```bash
git clone <repository-url>
cd libcoap-plots
chmod +x plots_wrapper.sh
```

### Directory Structure

**Benchmark data location:** `benchmark/data/`

```text
benchmark/data/
├── current/                      # Temporary working directory
├── raw/                          # Raw iteration data (organized by session)
│   └── local_1219_fiducial_x7/   # Session folder (local_MMDD_NETWORK_RANDOM)
│       ├── session_metadata.txt  # Session metadata
│       ├── iter_1/               # Iteration 1 data
│       ├── iter_2/               # Iteration 2 data
│       └── ...
├── aggregated/                   # Aggregated statistics (one folder per session)
│   └── local_1219_fiducial_x7/
│       └── *.csv
├── plots/                        # Generated plots
│   └── local_1219_fiducial_x7/
├── summaries/                    # Session summaries
│   └── summary_local_1219_fiducial_x7.txt
└── sessions.txt                  # Session tracking log
```

**Session ID Format:** `{prefix}_{MMDD}_{network}_{random}`

- Example: `local_1219_fiducial_x7` = Local server, December 19, fiducial network

## 📖 Usage Guide

### Basic Analysis

```bash
# From libcoap-plots directory
python bench-data-plots.py "duration" 1 --scatter --scenarios A \
    --data-dir ../benchmark/data --custom-suffix "local_1205_w7" --p "parallel"

# Bar plot comparing scenarios
python bench-data-plots.py "Energy (Wh)" 1 --barplot --scenarios A,C \
    --data-dir ../benchmark/data --custom-suffix "local_1205_w7" --p "parallel"
```

### Path Parameters

```bash
# WITH SESSION ID:
# Input:  {data-dir}/aggregated/{session}/*.csv  
# Output: {data-dir}/plots/{session}/*.pdf

# Example:
python bench-data-plots.py "duration" 1 --scatter --scenarios A \
    --data-dir ../benchmark/data --custom-suffix "local_1205_w7"
# Input:  ../benchmark/data/aggregated/local_1205_w7/*.csv
# Output: ../benchmark/data/plots/local_1205_w7/*.pdf
```

### Batch Processing

```bash
# Process multiple metrics with wrapper script
./plots_wrapper.sh "duration,Energy (Wh)" scatter A --session local_1205_w7
```

## 📊 Data Format

### Expected CSV Structure

The CSV files contain summary statistics for each iteration and aggregated statistics:

```
var_name_col1, var_name_col2, ...
# Iteration 1 data (5 rows)
mean_col1, mean_col2, ...
std_col1, std_col2, ...
mode_col1, mode_col2, ...
above_mode_col1, above_mode_col2, ...
below_mode_col1, below_mode_col2, ...
;;;;;;;;;;;;;;  # Iteration separator
# Iteration 2 data
...

------------;  # Main separator
aggregated_mean_row
aggregated_std_row
mode_row
below_mode_row
above_mode_row
======;  # Min/max separator (for discrete metrics, absolute values across all iterations)
min_row
max_row
range_row
```

### Supported Metrics

**Continuous Metrics**:
- `duration` - Test execution time (seconds/milliseconds)
- `cpu_cycles` - CPU cycles consumed
- `Energy (Wh)` - Energy consumption (Wh/mWh)
- `Power (W)` - Power consumption
- `Max Power (W)` - Peak power consumption

**Discrete Metrics**:
- `total_frames` - Total frame count
- `total_bytes` - Total byte count
- `frames_sent` - Frames transmitted
- `frames_received` - Frames received
- `bytes_sent` - Bytes transmitted
- `bytes_received` - Bytes received

### File Naming Convention

```
PKI mode:   udp_[rasp_]conv_stats_[ALGORITHM]_[CERTIFICATE]_n[N]_[parallel_]pki_scenario[SCENARIO][_filtered].csv
PSK mode:   udp_[rasp_]conv_stats_n[N]_[parallel_]psk_scenario[SCENARIO][_filtered].csv
nosec mode: udp_[rasp_]conv_stats_n[N]_[parallel_]nosec_scenario[SCENARIO][_filtered].csv

Examples:
- udp_rasp_conv_stats_KYBER_LEVEL1_RSA_2048_n25_pki_scenarioA.csv
- udp_rasp_conv_stats_n25_parallel_psk_scenarioC_filtered.csv
- udp_rasp_conv_stats_n25_nosec_scenarioA.csv
```

## 📈 Visualization Types

### 1. Scatter Plots (`--scatter`)
- **Purpose**: Algorithm comparison across security modes
- **Best for**: Continuous metrics, single scenario
- **Features**: Error bars, trend lines, security mode color coding

### 2. Bar Plots (`--barplot`)
- **Purpose**: Multi-scenario comparison
- **Best for**: Both continuous and discrete metrics
- **Features**: Pattern coding for certificate families, significance indicators

### 3. Heat Maps (`--heatmap`)
- **Purpose**: Algorithm vs certificate performance matrix
- **Best for**: Continuous metrics, pattern identification
- **Features**: Color intensity mapping, value annotations

### 4. Box Plots (`--boxplot`)
- **Purpose**: Variability analysis across iterations
- **Best for**: Identifying consistency and outliers
- **Features**: Raw data points with jitter, iteration statistics

### 5. Candlestick Plots (`--candlestick`)
- **Purpose**: Discrete metric range visualization
- **Best for**: Count data (frames, bytes)
- **Features**: Min/max ranges, mode indicators, line style coding

### 6. Spider Plots (Compare Script)
- **Purpose**: Multi-dimensional network impact assessment
- **Best for**: Overall performance comparison
- **Features**: Multiple normalization methods, configuration grouping

## 🌐 Network Comparison

### Supported Networks
- **Fiducial**: Baseline laboratory conditions
- **Smart Home**: Residential IoT environment
- **Smart Factory**: Industrial IoT conditions  
- **Public Transport**: Mobile/vehicular network

### Statistical Analysis Features

**Network Difference Analysis**:
- Welch's t-tests for continuous metrics
- Approximate z-tests for discrete metrics
- 95% confidence intervals
- Cohen's d effect sizes
- Sample size variation handling

**Algorithm Scaling Analysis**:
- Performance impact of algorithm complexity
- Resource cost quantification
- Configuration-specific recommendations

**Trade-off Visualizations**:
- Duration vs Energy efficiency
- CPU cycles vs Energy consumption
- Multi-dimensional performance mapping

## 🧹 Data Filtering

### Outlier Detection Methods

**Coefficient of Variation (CV) Analysis**:
- Duration CV > 3.0: Timeout iterations
- Duration CV > 1.5: Retransmission iterations
- Duration CV < 1.5: Normal iterations

**Absolute Bounds Checking**:
- Energy > 15 mWh: Automatic timeout classification
- Handles extreme outliers beyond statistical methods

### Statistical Recalculation

After filtering, the system recalculates:
- **Aggregated means**: Proper averaging across kept iterations
- **Pooled standard deviations**: Correct variance pooling
- **Mode statistics**: Updated discrete metric modes
- **Min/Max/Range**: Recalculated bounds for discrete metrics

## 💡 Examples

### Complete Analysis Workflow

```bash
# 1. Filter data to remove outliers
python bench-data-filter.py bench-data-smarthome/
python bench-data-filter.py bench-data-fiducial/

# 2. Generate individual network analysis
./plots_wrapper.sh "duration,Energy (Wh),cpu_cycles" scatter A "--filtered"
./plots_wrapper.sh "total_frames,total_bytes" candlestick A "--filtered"

# 3. Cross-network comparison analysis
python bench-data-compare.py

# 4. Examine specific configurations
python bench-data-plots.py "Energy (Wh)" 25 --boxplot \
    --algorithms "KYBER_LEVEL1,KYBER_LEVEL5" \
    --cert-types "RSA_2048,DILITHIUM_LEVEL2" \
    --scenarios A --rasp --filtered
```

### Custom Algorithm Analysis

```bash
# Focus on post-quantum algorithms only
python bench-data-plots.py "duration" 25 --heatmap \
    --algorithms "KYBER_LEVEL1,KYBER_LEVEL3,KYBER_LEVEL5" \
    --cert-types "DILITHIUM_LEVEL2,DILITHIUM_LEVEL3,DILITHIUM_LEVEL5,FALCON_LEVEL1,FALCON_LEVEL5" \
    --scenarios A --rasp
```

### Energy Efficiency Analysis

```bash
# Energy consumption across scenarios
python bench-data-plots.py "Energy (mWh)" 25 --barplot \
    --scenarios A,C --rasp --filtered

# Duration vs Energy trade-off
python bench-data-plots.py "duration ms" 25 --scatter \
    --scenarios A --rasp --filtered
```

## 🔧 Advanced Usage

### Custom Styling and LaTeX

The toolkit supports publication-quality output with:
- LaTeX text rendering
- Computer Modern fonts
- Customizable color palettes
- Professional plot styling
- PDF output with editable text

### Configuration Files

Modify default settings in script headers:
```python
# Algorithm lists
default_algorithms = "KYBER_LEVEL1,KYBER_LEVEL3,KYBER_LEVEL5"
default_cert_types = "RSA_2048,EC_P256,EC_ED25519,DILITHIUM_LEVEL2,..."

# Color schemes
security_mode_colors = {
    "pki": "#9fcf69",
    "psk": "#33acdc", 
    "nosec": "#ff6b35"
}
```

### Matplotlib Backend Control

```bash
# Prevent GUI display for server environments
MPLBACKEND=Agg python bench-data-plots.py ...

# Force interactive display
MPLBACKEND=Qt5Agg python bench-data-plots.py ...
```

## 📁 Output Files

### Plot Files
- **Location**: `./plots/` or `./plots-{custom-suffix}/`
- **Format**: PDF (publication-ready)
- **Naming**: `{plot_type}_{rasp_}_{metric}_n{n}_{params}_{scenario}.pdf`

### Statistical Reports
- **Network Differences**: `*_report.txt` files with statistical analysis
- **Outlier Analysis**: `outliers_*.csv` files with iteration-level details
- **Summary Data**: `summary_cts.csv` and `summary_dsc.csv`

### Filtered Data
- **Location**: Same directory as input
- **Format**: CSV with `_filtered` suffix
- **Content**: Cleaned data with recalculated statistics

## 🐛 Troubleshooting

### Common Issues

**LaTeX Errors**:
```bash
# Disable LaTeX if not available
# Edit script and set: setup_matplotlib_style(use_latex=False)
```

**Memory Issues with Large Datasets**:
```bash
# Process subsets of data
python bench-data-plots.py "duration" 25 --scatter \
    --algorithms "KYBER_LEVEL1" \
    --cert-types "RSA_2048,EC_P256" \
    --scenarios A
```

**File Not Found Errors**:
```bash
# Check data directory structure
ls bench-data/
ls bench-data-{network}/

# Verify file naming convention matches expected pattern
```

**Statistical Warnings**:
- Sample size warnings are normal with filtered data
- Different networks may have different outlier rates
- Statistical tests automatically handle unequal sample sizes

### Debug Mode

Enable detailed logging by adding print statements or using:
```bash
python -u bench-data-plots.py ... 2>&1 | tee analysis.log
```
