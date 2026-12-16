# MQTT-SN Clients Patches

This directory contains patched source files for the [pq-mqtt-sn-clients](https://github.com/qursa-uc3m/pq-mqtt-sn-clients) repository, adding benchmark timing measurement hooks for integration with the PQC benchmark pipeline.

## Patched Files

### [sn-pub.c](sn-pub.c)
Publisher client with timing measurement hooks:
- `get_current_time_ns()` - captures nanosecond-precision timestamps
- `append_time_to_file()` - writes timing data to `$BENCH_DATA_DIR/time_output.txt`
- Timing starts at `sn_test()` entry, stops at exit

### [sn-sub.c](sn-sub.c)
Subscriber client with identical timing hooks for consistent measurement across roles.

## Usage

Run `./scripts/install_mqttsn_clients.sh wolfmqtt` from the repository root. It installs the timing hooks and applies `wolfssl.patch` to the common DTLS setup. The patch sets the gateway MTU, uses wolfMQTT's certificate checks and rejects invalid group lists. The build disables stdin polling for unattended clients.

## Environment Variables

The timing hooks respect:
- `BENCH_DATA_DIR` - output directory for timing data (primary)
- `REPO_ROOT` - fallback path to `benchmark/data/current/`

## Comparison with CoAP Patches

These patches mirror the approach in `libcoap-patches/benchmark.patch`:
- Same output format (seconds with 9 decimal places)
- Compatible with `bench-data-manager.py` processing
