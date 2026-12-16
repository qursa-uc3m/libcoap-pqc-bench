# Benchmarking post-quantum cryptography in IoT protocols

Measure the time, traffic, server CPU cycles and energy required for CoAP and MQTT-SN client workflows. Run locally for development or put the server or gateway on a Raspberry Pi. The controller runs the clients, packet capture, energy monitor and analysis.

| Protocol | Implementation | Security | Scenarios |
|---|---|---|---|
| CoAP | libcoap + wolfSSL | DTLS 1.3 PKI or PSK, plain UDP | A confirmable GET, B delayed response or Observe, C non-confirmable GET |
| MQTT-SN | wolfMQTT clients + Paho gateway + MQTT broker | DTLS 1.3 PKI, plain UDP | Publisher and subscriber sessions |

Both protocols share a local wolfSSL installation. PKI defaults to **ML-KEM-768 and ML-DSA-65**. Use `-backend liboqs` to change the ML-KEM implementation on both endpoints. Legacy Kyber is available for comparison with older experiments.

## Quick start on Linux

Run these commands from the repository root. The controller needs Python 3.10+ and permission to capture on the selected interface with `dumpcap`. Use the distribution's Wireshark setup for non-root capture and check `dumpcap -D` before running. GNU parallel is only needed for `-parallelization parallel` and the pipeline test.

```bash
sudo apt install build-essential git autoconf automake autoconf-archive libtool cmake pkg-config libcunit1-dev libssl-dev perl
sudo apt install python3-venv tshark iproute2 parallel rsync openssh-client mosquitto
python3 -m venv .bench-env
.bench-env/bin/python -m pip install -r benchmark/requirements.txt
```

### Build the local dependencies

Run the common build once, then the commands for the protocols you need. The certificate installer also builds the optional liboqs adapter when wolfSSL is installed. Set `JOBS=2` on memory-constrained machines. If a local dependency has conflicting changes, preserve that checkout before rebuilding.

```bash
./scripts/install_wolfssl.sh
./certs/oqs_prov_install/install_openssl3_and_oqs_provider.sh

# CoAP
./scripts/install_libcoap.sh wolfssl --custom-server

# MQTT-SN
./scripts/install_wolfmqtt.sh
./scripts/install_paho_mqttsn_gateway.sh both
./scripts/install_mqttsn_clients.sh
```

The CoAP installer puts the binaries in `libcoap/build/bin`. The optional `--custom-server` sets the initial example resource size to 500 bytes. The gateway installer builds separate UDP and DTLS binaries. MQTT-SN needs a running broker on the gateway host, by default `127.0.0.1:1883`.

### Prepare security material

For PKI, generate the [eight test certificate chains](certs/README.md) once. **Generation replaces keys and certificates at the configured paths.** Back up any material you want to keep. For a Raspberry Pi, configure its address first and use the deployment step below.

```bash
./certs/generate_certs.sh
./certs/test_certs.sh --test-all
```

For the optional CoAP PSK control, run `./pskeys/psk_manager.sh generate 256` and use the activation command it prints. Both endpoints must have the same active test key. See the [PSK guide](pskeys/README.md). NoSec uses plain UDP.

### Verify the installation

With both stacks and certificates installed, run the checks separately. The live checks start a private Mosquitto instance on TCP port 31883.

```bash
.bench-env/bin/python -m unittest discover benchmark/tests
./scripts/test_local_dependencies.sh
BENCH_KEM_BACKEND=liboqs ./scripts/test_local_dependencies.sh
./scripts/test_pipeline.sh
```

The dependency checks exercise CoAP and MQTT-SN without packet capture. They accept a certificate name as an argument. The pipeline test also exercises packet capture, concurrent clients, retries on failure, aggregation and plotting. Find its results under `.deps/pipeline-test/plots`.

### Run and analyze

Compare classical and post-quantum PKI with a matched plain UDP baseline. Each command creates a new session. `-report` generates a Markdown report, summary CSV and PNG/PDF plots in `benchmark/data/plots/<protocol>/<session>`.

```bash
./benchmark/run_benchmarks.sh -protocol coap -n 5 -security pki,nosec -scenarios A,C \
  -groups X25519,ML_KEM_768 -signatures EC_P256,ML_DSA_65 -iterations 3 -report -y

./benchmark/run_benchmarks.sh -protocol mqttsn -n 5 -security pki,nosec -scenarios pub,sub \
  -backend liboqs -iterations 3 -report -y
```

For an implementation comparison, run the **same** PKI workload twice with `-groups ML_KEM_768` and change only `-backend native` to `-backend liboqs`. Hold the client count, scheduling, network, certificate and hardware constant. See the [benchmark guide](benchmark/README.md) for all scenarios and [plot guide](libcoap-plots/README.md) for interpretation.

## Raspberry Pi

Use matching repository revisions on both hosts. Install the native build prerequisites, Python 3 and `iproute2` on the Pi. The server uses the Python standard library. Run the relevant builds on the Pi itself, including the adapter if testing liboqs. For MQTT-SN, start Mosquitto on the Pi.

```bash
export JOBS=2
./scripts/install_wolfssl.sh
./scripts/install_liboqs_for_wolfssl.sh
./scripts/install_libcoap.sh wolfssl --custom-server
./scripts/install_paho_mqttsn_gateway.sh both
```

Set `RASPBERRY_PI_IP`, `RASPBERRY_PI_USER`, `RASPBERRY_PI_PATH` and `BRIDGE_INTERFACE` in `config.local.env` on the controller. Use the actual capture interface facing the Pi. The path may be absolute or start with `~/`. Verify SSH works in batch mode. The controller uses SSH to launch and stop each server. The broker settings, if customized, belong on the gateway host.

For new test credentials, run `./certs/generate_certs.sh --rasp` on the controller. This replaces local test keys, includes the Pi IP in the subject alternative names and copies leaf credentials and trust anchors to the Pi using rsync. Then try a short remote run.

```bash
./benchmark/run_benchmarks.sh -rasp -protocol coap -n 5 -security pki,nosec \
  -scenarios A,C -backend liboqs -iterations 3 -report -y
```

- **Energy** is opt-in. `-energy` uses CodeCarbon locally for development. `-rasp -energy` uses the [FNIRSI meter](benchmark/energy/README.md) attached to the controller and measuring Pi power. Keep these sources separate.
- **Cycles** come from `perf stat` on the CoAP server or gateway process, including startup and shutdown. The separate broker is excluded. Configure `PERF_CMD` locally or `PERF_CMD_RPI` on the Pi. The latter defaults to `perf_5.10` with a fallback to `perf`. Missing counters are blank. Use `BENCH_REQUIRE_PERF=true` to require them.
- **Network** conditions can be configured through the [network emulation VM](network_emulation/README.md). `-network` only labels the run.

## Algorithms and backends

| PKI selection | Values |
|---|---|
| ML-KEM | `ML_KEM_512`, `ML_KEM_768`, `ML_KEM_1024` |
| Hybrid ML-KEM | `SecP256r1MLKEM768`, `SecP384r1MLKEM1024`, `X25519MLKEM768` |
| Legacy Kyber | `KYBER_LEVEL1`, `KYBER_LEVEL3`, `KYBER_LEVEL5` |
| Hybrid Kyber | `P256_KYBER_LEVEL1`, `P384_KYBER_LEVEL3`, `P521_KYBER_LEVEL5` |
| Classical groups | `P-256`, `P-384`, `P-521`, `X25519` |
| Classical certificates | `RSA_2048`, `EC_P256`, `EC_ED25519` |
| Post-quantum certificates | `ML_DSA_44`, `ML_DSA_65`, `ML_DSA_87`, `FALCON_LEVEL1`, `FALCON_LEVEL5` |

`-groups all` selects 16 groups with native wolfSSL or the six ML-KEM groups with liboqs. `-signatures all` selects all eight certificates. The sweep applies to PKI. NoSec and PSK controls run once per scenario and iteration. PSK uses the wolfSSL default group, which can be hybrid. Check the recorded negotiation before interpreting it as a baseline.

### How liboqs enters a DTLS handshake

Both backends use the same upstream wolfSSL build. The [libcoap integration](benchmark/libcoap-patches/benchmark.patch), [wolfMQTT clients](benchmark/mqttsn-clients-patches/wolfssl.patch) and [Paho gateway](benchmark/mqttsn-gateway-config/fragmented-hello.patch) call [`bench_kem_init`](benchmark/oqs/bench_oqs.h) when creating their DTLS contexts.

- `-backend native` leaves ML-KEM with wolfCrypt.
- `-backend liboqs` loads `.deps/local/lib/bench_oqs.so` on both endpoints. [`kem.c`](benchmark/oqs/kem.c) registers a wolfCrypt callback and converts keys between the two libraries. The client calls liboqs for key generation and decapsulation, and the server or gateway calls it for encapsulation. Rebuild the adapter after changing wolfSSL.

wolfSSL handles DTLS, certificate authentication, signatures and the elliptic-curve component of hybrids in both cases. Timings include callback, key conversion and logging overhead. Selecting an ML-DSA certificate does not exercise liboqs signing during DTLS.

For a quick integration check, start a local broker for MQTT-SN and run the same one-client workloads with each backend.

```bash
for backend in native liboqs; do
  ./benchmark/run_benchmarks.sh -protocol coap -scenarios A -n 1 -security pki -backend "$backend" -y
  ./benchmark/run_benchmarks.sh -protocol mqttsn -scenarios pub,sub -n 1 -security pki -backend "$backend" -y
done
```

In the [attempt directory](benchmark/README.md#inspect-results), check `client.log` for `Negotiated DTLSv1.3 group ML_KEM_768` in both runs. Only the liboqs run should show `liboqs keygen ML-KEM-768` and `liboqs decaps ML-KEM-768` there and `liboqs encaps ML-KEM-768` in `server.log`. The [runner](benchmark/runner.py) checks these operations against the requested group. The negotiated group alone cannot distinguish the two implementations.

### Other liboqs algorithms

Use the separate primitive tests to explore algorithms without a corresponding wolfSSL DTLS group. For example, the default tools include HQC. These measurements cover individual operations and stay out of protocol reports.

```bash
./scripts/install_oqs_tools.sh
.deps/oqs-tools/tests/test_kem HQC-1
.deps/oqs-tools/tests/speed_kem -d 1 HQC-1
.deps/oqs-tools/tests/test_sig ML-DSA-65
```

Set `OQS_ALGORITHMS` to a semicolon-separated liboqs CMake list to select other primitives, or set it to an empty string for a full build. A new protocol group needs compatible negotiation and encoding support at both endpoints.

## Pinned local builds

| Component | Revision | Purpose |
|---|---|---|
| wolfSSL | v5.9.4-stable | Shared DTLS and wolfCrypt implementation |
| libcoap | `0e4d7650` on develop | CoAP client and server |
| wolfMQTT | v2.2.0 | MQTT-SN client library |
| QURSA Paho gateway | `102f690` | MQTT-SN to MQTT gateway |
| QURSA clients | `8ab2a4b` | Publisher and subscriber with timing hooks |
| OpenSSL | 3.6.5 | Certificate generation |
| liboqs | 0.17.0 | Optional ML-KEM adapter, certificate provider and separate research tools |
| oqs-provider | `4e35abd` on main | Falcon support for OpenSSL |

The certificate installer uses a compatible oqs-provider revision because 0.12.0 references identifiers removed in liboqs 0.17.0. The libraries live under `.deps/local` and the certificate CLI under `.deps/openssl-local`. The installers leave system libraries and shell startup files alone.

### Comparing runs across dependency versions

Both timers are monotonic. CoAP starts just before `get_session` and ends after the response loop. Older clients started after `coap_send`. MQTT-SN measures the `sn_test` workflow through disconnect. These times include application work and any configured delays. Keep historical measurements separate when timing boundaries, credentials or builds differ.
