# Running the CoAP and MQTT-SN benchmarks

Run commands from the repository root after completing the [local build and certificate setup](../README.md#quick-start-on-linux). For a remote server, follow the [Raspberry Pi setup](../README.md#raspberry-pi) and add `-rasp`. The wrapper uses `.bench-env/bin/python` when available.

Read the [measurement definitions and paper design](METHODOLOGY.md) before comparing configurations. Rebuild the instrumented clients and libraries after upgrading.

## Select the workload

| Protocol | Scenario | Client workflow |
|---|---|---|
| CoAP | A | Confirmable GET of `time` |
| CoAP | B | Delayed GET of `async` or a request for `example_data`. Use `-s` for Observe. |
| CoAP | C | Non-confirmable GET of `time` |
| MQTT-SN | pub | Connect, register, publish and disconnect |
| MQTT-SN | sub | Connect, register, subscribe and disconnect |

A and C both start new sessions. Use these for short exchanges. Scenario B includes application delay or the observation window. For `example_data` Observe, auxiliary PUTs trigger updates and are excluded from client timing and conversation counts. The server still processes those requests.

Each MQTT-SN role includes setup and disconnect. The QoS 0 publisher retains the existing 1 ms pause before closing the socket. The runner starts and stops the gateway per run. Start the MQTT broker separately on the gateway host. Override `MQTTSN_BROKER_HOST` or `MQTTSN_BROKER_PORT` on that host if needed.

```bash
# Compare key exchanges and certificate types with NoSec as a control
./benchmark/run_benchmarks.sh -protocol coap -n 5 -security pki,nosec -scenarios A,C \
  -groups X25519,ML_KEM_768 -signatures EC_P256,ML_DSA_65 -iterations 3 -report -y

# After building both endpoints with --experimental-oqs
./benchmark/run_benchmarks.sh -protocol coap -n 1 -security pki -scenarios A \
  -backend oqs-experimental -groups HQC_1,FRODOKEM_640_SHAKE -report -y

# Retain the same scenarios and select the liboqs implementation of ML-KEM
./benchmark/run_benchmarks.sh -protocol coap -n 5 -security pki,nosec -scenarios A,C \
  -backend liboqs -iterations 3 -report -y

# Delayed responses with an explicit two-second delay
./benchmark/run_benchmarks.sh -protocol coap -n 5 -security pki -scenarios B -resources 'async?2' -report -y

# Observe the example resource for a minute with an active PSK
./benchmark/run_benchmarks.sh -protocol coap -n 25 -security psk -scenarios B -resources example_data -s 60 -report -y

# Compare MQTT-SN 1.2 clients with the same block order and QoS 1
for stack in paho wolfmqtt; do
  ./benchmark/run_benchmarks.sh -protocol mqttsn -mqttsn-client "$stack" -n 2 \
    -scenarios pub,sub -qos 1 -mqttsn-retry-ms 2000 -deadline 8 -seed 41 -security pki,nosec -iterations 1 -report -y
done

# Concurrent publisher and subscriber batches on the Raspberry Pi gateway
./benchmark/run_benchmarks.sh -protocol mqttsn -rasp -n 25 -security pki,nosec -scenarios pub,sub \
  -parallelization parallel -iterations 5 -report -y
```

## Configure a session

Use `./benchmark/run_benchmarks.sh --help` for the full list and [supported algorithms](../README.md#algorithms-and-backends) for spelling.

| Flag | Behavior |
|---|---|
| `-n N` | Required number of clients per run |
| `-protocol coap` or `-protocol mqttsn` | CoAP is the default |
| `-mqttsn-retry-ms MS` | MQTT-SN response timer in milliseconds. Use 1–60000 for up to three resends within the session deadline. Default 0 preserves single-send application requests. [Loss tests and interpretation](METHODOLOGY.md#mqtt-sn-retransmissions) |
| `-mqttsn-client paho` or `-mqttsn-client wolfmqtt` | MQTT-SN 1.2 client implementation. Defaults to Paho. |
| `-security` | Defaults to `pki,psk,nosec` for CoAP and `pki,nosec` for MQTT-SN. Specify `pki,nosec` to skip PSK setup. |
| `-scenarios` | Defaults to `A,B,C` or `pub,sub` |
| `-resources` | CoAP defaults to `time,async`. Select `example_data` explicitly. Use `async?N` or `-async-delay N` for delayed responses. |
| `-s N` | Observe for N seconds on `time` or `example_data` |
| `-backend` | Use `mixed` for native and experimental groups within the same randomized block. For PKI, use `native` for the wolfSSL baseline, [`oqs-experimental`](../README.md#experimental-dtls-groups) for HQC/FrodoKEM, or `liboqs` for the optional ML-KEM callback on both endpoints. |
| `-groups` and `-signatures` | Comma-separated lists or `all`. Defaults are `ML_KEM_768` (`HQC_1` for `oqs-experimental`) and `ML_DSA_65`. PKI runs every selected combination. |
| `-client-auth yes` | CoAP PKI client authentication with the test credential |
| `-parallelization` | Sequential by default. `background` starts concurrent processes. `parallel` uses GNU parallel. Observe defaults to background. |
| `-seed N` | Reproduce block order and Observe workload. Default 1. Network randomness is separate. |
| `-messages N` | GETs or MQTT-SN publications per session. Default 1. |
| `-qos 1` | Wait for an accepted MQTT-SN PUBACK. Default QoS 0 counts local submissions. |
| `-deadline SECONDS` | Set a client process timeout, including all messages in the session. |
| `-attempts N` | Maximum attempts per batch, including the first. Default 1. |
| `-gateway-wakeup MODE` | Linux eventfd by default. Use `poll` for the original scheduling control. |
| `-iterations N` | Repeat the complete selection N times. The default is one. |
| `-rasp` | Run the server or gateway over SSH |
| `-energy` | Enable CodeCarbon locally or the FNIRSI meter with `-rasp` |
| `-network NAME` | Check a named profile or supply a custom label. Without a label the suite attempts detection. |
| `-pause N` | Seconds between runs, with an extra pause for async or failed runs |
| `-report` | Report all attempts and plot complete batches |
| `-comprehensive` | Include `-report` plus the [scenario gallery, PDF and comparison tables](../libcoap-plots/README.md#comprehensive-analysis) |
| `-v` and `-y` | Print individual logs and skip the confirmation prompt, respectively |

To test [emulated networks](../network_emulation/README.md), configure the VM before launching the benchmark. Confirm the network settings with `./network_emulation/net_config.sh --remote show`. Keep the network constant within a session.

Local CodeCarbon runs need at least ten seconds of active batch time for a valid energy window. Use enough work to sustain that duration. For a paced workload, `TIMING_CLIENT_POLL` sets the gap in seconds between sequential clients. The session metadata records this gap. It contributes to batch time and energy and stays outside individual client timings. See the [energy guide](energy/README.md) for the matched idle window and sampling checks.

## Inspect results

The suite prints the raw session path. Within `benchmark/data` the output follows this layout. Set `BENCH_DATA_ROOT` to store new sessions elsewhere.

```text
raw/<protocol>/<session>/
  session_metadata.txt     configuration, dependency revisions and completion status
  attempts.csv             exit status of every attempt, including retries
  iter_1/
    order.csv              semicolon-separated run order for this block
    network-*.txt          qdisc and link snapshots
    outcome_*.json         batch windows and individual client records
    udp*.csv               client times and summary statistics
    udp*.json              negotiated group, backend, hashes and per-client traffic counts
    run_*.log              controller logs
    attempts/              separate client, server and capture logs for each attempt
    energy-data/           optional raw samples and energy summaries
aggregated/<protocol>/<session>/    iteration blocks and pooled statistics
plots/<protocol>/<session>/         README.md, summary.csv, PNG and PDF figures
sessions.txt                        session index
```

Session IDs combine the server location, protocol, month and day, network label and six random characters. The runner checks DTLS negotiations, successful client timings and bidirectional UDP conversations before accepting a result. The default is one attempt. A failed session still generates the requested report before returning nonzero. Read `reliability.csv`, `clients.csv` and `batches.csv` alongside the complete-batch plots.

To rebuild the [report](../libcoap-plots/README.md) or generate the aggregates alone, substitute the ID printed by the suite. Change `coap` to `mqttsn` for MQTT-SN.

```bash
SESSION_ID=local_coap_1216_development_ABC123
.bench-env/bin/python libcoap-plots/report.py "benchmark/data/raw/coap/$SESSION_ID"
.bench-env/bin/python benchmark/bench-data-manager.py aggregate --session-id "$SESSION_ID"
```

## Troubleshooting

- Start with `./scripts/test_pipeline.sh` on the controller. Check the first nonzero status in `attempts.csv` and the matching `run_*.log` for the exact attempt directory.
- Check `dumpcap -D` and confirm the interface captures traffic to the server. Set `BENCH_KEEP_PCAP=true` to retain successful captures. Captures can contain sensitive test data.
- Use `ss -lun` to check for conflicting UDP listeners. The suite manages its own server processes.
- To bound MQTT-SN client timeouts during debugging, set `MQTTSN_CLIENT_TIMEOUT=20s`. The default is 120 seconds.
- Use `BENCH_REQUIRE_PERF=true` to fail when counters are missing. See [energy monitoring](energy/README.md) to check the meter independently.
