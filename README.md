# Benchmarking post-quantum cryptography in IoT protocols

Measure the time, traffic, server CPU cycles and energy required for CoAP and MQTT-SN client workflows. Run locally for development or put the server or gateway on a Raspberry Pi. The controller runs the clients, packet capture, energy monitor and analysis.

[MQTT-SN retransmission findings and handoff](MQTTSN-RETRANSMISSIONS.md) · [17 December pilot data and paper figures](benchmark/results/2026-12-17/README.md)

| Protocol | Implementation | Security | Scenarios |
|---|---|---|---|
| CoAP | libcoap + wolfSSL | DTLS 1.3 PKI or PSK, plain UDP | A confirmable GET, B delayed response or Observe, C non-confirmable GET |
| MQTT-SN 1.2 | Paho or wolfMQTT clients + Paho gateway + MQTT broker | DTLS 1.3 PKI, plain UDP | Publisher and subscriber sessions |

Both protocols share a local wolfSSL installation. PKI defaults to **native ML-KEM-768 and ML-DSA-65**. To compare KEM families, use the [experimental DTLS build](#experimental-dtls-groups) for HQC and FrodoKEM. The optional ML-KEM callback provides a separate implementation comparison.

See the [experimental design and measurement boundaries](benchmark/METHODOLOGY.md) for the four network profiles, gateway control, reproducible blocks, handshake instrumentation and energy per operation. When upgrading, rebuild libcoap, wolfMQTT, the gateway and the MQTT-SN clients together.

## Quick start on Linux

Run these commands from the repository root. The controller needs Python 3.10+ and permission to capture on the selected interface with `dumpcap`. Use the distribution's Wireshark setup for non-root capture and check `dumpcap -D` before running. GNU parallel is only needed for `-parallelization parallel` and the pipeline test.

```bash
sudo apt install build-essential git autoconf automake autoconf-archive libtool cmake pkg-config libcunit1-dev libssl-dev perl
sudo apt install python3-venv tshark iproute2 parallel rsync openssh-client mosquitto
python3 -m venv .bench-env
.bench-env/bin/python -m pip install -r benchmark/requirements.txt
```

### Build the local dependencies

Run the common build once, then the commands for the protocols you need. For HQC and FrodoKEM, add `--experimental-oqs` to the wolfSSL installation command on both endpoints. The certificate installer also builds the optional liboqs adapter when wolfSSL is installed. Set `JOBS=2` on memory-constrained machines. If a local dependency has conflicting changes, preserve that checkout before rebuilding.

```bash
./scripts/install_wolfssl.sh
./certs/oqs_prov_install/install_openssl3_and_oqs_provider.sh

# CoAP
./scripts/install_libcoap.sh wolfssl --custom-server

# MQTT-SN
./scripts/install_paho_mqttsn_gateway.sh both
./scripts/install_mqttsn_clients.sh both
```

The CoAP installer puts the binaries in `libcoap/build/bin`. The optional `--custom-server` sets the initial example resource size to 500 bytes.

The [gateway installer](scripts/install_paho_mqttsn_gateway.sh) builds separate UDP and DTLS binaries for MQTT-SN 1.2 and 2.0. Timed sessions use MQTT-SN 1.2. See the [gateway notes](benchmark/mqttsn-gateway-config/README.md) for upgrades and the separate 2.0 connectivity check. Start a broker on the gateway host, by default at `127.0.0.1:1883`.

The [Paho clients](https://github.com/qursa-uc3m/paho-mqttsn-pqc-clients) are the default. Use `-mqttsn-client wolfmqtt` for the wolfMQTT 2.2.0 control. The client installer accepts `paho` (default), `wolfmqtt` or `both`. When upgrading an existing wolfMQTT installation, rerun `./scripts/install_wolfmqtt.sh` before rebuilding the control.

For the loss experiments, rebuild both the gateway and clients. The [retransmission notes](benchmark/METHODOLOGY.md#mqtt-sn-retransmissions) cover the wolfMQTT DTLS fix, the optional application timer and the local packet-loss tests.

Building the gateway first lets the client installer reuse its `MQTTSNPacket/src` directory when the clean source tree matches the client's Eclipse Paho pin. Otherwise CMake fetches the pinned codec separately. Both builds produce their own shared libraries.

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

The dependency checks exercise CoAP and MQTT-SN without packet capture. They accept a certificate name as an argument. The pipeline test also exercises packet capture, concurrent clients, first-attempt outcomes, aggregation and plotting. Find its results under `.deps/pipeline-test/plots`.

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
- **Cycles** come from `perf stat` on the CoAP server or gateway process, during the client batch using acknowledged enable and disable commands. Startup, shutdown and the separate broker are excluded. Configure `PERF_CMD` locally or `PERF_CMD_RPI` on the Pi. The latter defaults to `perf_5.10` with a fallback to `perf`. Missing counters are blank. Use `BENCH_REQUIRE_PERF=true` to require them.
- **Network** conditions can be configured through the [network emulation VM](network_emulation/README.md). The suite checks the four named profiles before and after each block. Custom labels are descriptive.

## Algorithms and backends

| PKI selection | Values |
|---|---|
| Experimental liboqs groups | `HQC_1`, `HQC_3`, `HQC_5`, `FRODOKEM_640_SHAKE` |
| ML-KEM | `ML_KEM_512`, `ML_KEM_768`, `ML_KEM_1024` |
| Hybrid ML-KEM | `SecP256r1MLKEM768`, `SecP384r1MLKEM1024`, `X25519MLKEM768` |
| Legacy Kyber | `KYBER_LEVEL1`, `KYBER_LEVEL3`, `KYBER_LEVEL5` |
| Hybrid Kyber | `P256_KYBER_LEVEL1`, `P384_KYBER_LEVEL3`, `P521_KYBER_LEVEL5` |
| Classical groups | `P-256`, `P-384`, `P-521`, `X25519` |
| Classical certificates | `RSA_2048`, `EC_P256`, `EC_ED25519` |
| Post-quantum certificates | `ML_DSA_44`, `ML_DSA_65`, `ML_DSA_87`, `FALCON_LEVEL1`, `FALCON_LEVEL5` |

`-groups all` selects 16 groups with `native`, six ML-KEM groups with `liboqs`, or four private-use groups with `oqs-experimental`. `-signatures all` selects all eight certificates. Use `-backend mixed` to interleave native and private-use groups on the experimental build. The sweep applies to PKI. NoSec and PSK controls run once per scenario and iteration. PSK uses the wolfSSL default group, which can be hybrid. Check the recorded negotiation before interpreting it as a baseline.

### Experimental DTLS groups

The [earlier installer](https://github.com/qursa-uc3m/libcoap-pqc-bench/blob/8e5cc8709961ee02069a80bbd48837a89f955493/scripts/install_wolfssl.sh) used dasobral’s [wolfSSL 5.7.0 fork](https://github.com/dasobral/wolfssl-liboqs/tree/621f803d8c7bfd8ee39a7d8a683c7b68e28ff3fc). Its [liboqs KEM mapping](https://github.com/dasobral/wolfssl-liboqs/blob/621f803d8c7bfd8ee39a7d8a683c7b68e28ff3fc/wolfcrypt/src/ext_kyber.c#L41-L50) covered Kyber. The fork also supported liboqs signatures, including Falcon and Dilithium. Enabling liboqs alone does not register additional DTLS groups.

The opt-in [wolfssl-oqs-groups patch](https://github.com/qursa-uc3m/wolfssl-oqs-groups/blob/4a5075cd3b841f627f60f1d9d39c5f73089a795e/versions/5.9.4/groups.patch) adds four standalone groups to wolfSSL 5.9.4. The [key exchange code](https://github.com/qursa-uc3m/wolfssl-oqs-groups/blob/4a5075cd3b841f627f60f1d9d39c5f73089a795e/src/oqs_kem.h) calls liboqs 0.17.0 directly. The client sends the raw public key in ClientHello. The server encapsulates and sends the raw ciphertext in ServerHello. The client decapsulates. wolfSSL handles DTLS and certificate authentication. The ML-KEM callback stays unloaded.

**For controlled experiments only.** These IDs come from the [IANA private-use range](https://www.iana.org/assignments/tls-parameters/tls-parameters.xhtml#tls-parameters-8). Both endpoints must use the same mapping and library versions. The encoding is local to this benchmark and has not been independently reviewed.

| Group | Private ID | Client key bytes | Server ciphertext bytes |
|---|---|---:|---:|
| `HQC_1` | `0xfe30` | 2,241 | 4,433 |
| `HQC_3` | `0xfe31` | 4,514 | 8,978 |
| `HQC_5` | `0xfe32` | 7,237 | 14,421 |
| `FRODOKEM_640_SHAKE` | `0xfe33` | 9,616 | 9,752 |

For an existing installation, run the following on each applicable host. The installer fetches [wolfssl-oqs-groups v0.1.0](https://github.com/qursa-uc3m/wolfssl-oqs-groups/releases/tag/v0.1.0) at its [pinned commit](benchmark/oqs/groups.rev) under `.deps/wolfssl-oqs-groups`, patches a fresh snapshot of the verified upstream tag, and installs the library under `.deps/local`. The original wolfSSL checkout stays unpatched. Run `./scripts/install_wolfssl.sh` without flags to restore stock wolfSSL.

The installer enables operation tracing for the benchmark. Each endpoint verifies its installed library hash and patch revision before running. The controller checks that the revisions match and records `groups_revision` in the run JSON. After a repository transfer, set `WOQS_GROUPS_REPO=perlab-uc3m/wolfssl-oqs-groups` to change the download location.

```bash
./scripts/install_wolfssl.sh --experimental-oqs
./scripts/install_paho_mqttsn_gateway.sh dtls  # MQTT-SN gateway host only
```

With both stacks and test certificates installed, check the endpoints and then run a small sweep. The first command starts its own broker. The MQTT-SN benchmark needs the configured broker running.

```bash
BENCH_KEM_BACKEND=oqs-experimental ./scripts/test_local_dependencies.sh
./benchmark/run_benchmarks.sh -protocol coap -scenarios A -n 1 -security pki \
  -backend oqs-experimental -groups all -report -y
./benchmark/run_benchmarks.sh -protocol mqttsn -scenarios pub,sub -n 1 -security pki \
  -backend oqs-experimental -groups all -report -y
```

For a native control, keep this same build and repeat the workload with `-backend native -groups ML_KEM_512,ML_KEM_768,ML_KEM_1024`. Hold the certificate, client count, network and scheduling fixed. Compare frame counts and bytes alongside elapsed time because the larger key shares can fragment. One-client checks establish functionality only.

The runner requires the requested DTLS 1.3 group and the matching liboqs keygen, encapsulation and decapsulation logs. To inspect the wire independently, set `BENCH_KEEP_PCAP=true` before a run. In its attempt directory, replace the port below with the endpoint's UDP port if needed.

```bash
tshark -r traffic.pcapng -d udp.port==5684,dtls -Y dtls.handshake.extensions_key_share_group \
  -T fields -e dtls.handshake.type -e dtls.handshake.extensions_key_share_group \
  -e dtls.handshake.extensions_key_share_key_exchange_length
```

### ML-KEM implementation control

Both ML-KEM backends work with unmodified upstream wolfSSL and with the experimental build. The [libcoap integration](benchmark/libcoap-patches/benchmark.patch), [wolfMQTT clients](benchmark/mqttsn-clients-patches/wolfssl.patch) and [Paho context hook](benchmark/oqs/mqttsn-context.cpp) call [`bench_kem_init`](benchmark/oqs/bench_oqs.h) when creating their DTLS contexts.

- `-backend native` leaves ML-KEM with wolfCrypt.
- `-backend liboqs` loads `.deps/local/lib/bench_oqs.so` on both endpoints. The [benchmark wrapper](benchmark/oqs/adapter.c) registers [wolfssl-oqs-callback](https://github.com/qursa-uc3m/wolfssl-oqs-callback) and logs successful operations. The external callback converts keys and draws fresh randomness from wolfCrypt. The client calls liboqs for key generation and decapsulation, and the server or gateway calls it for encapsulation.

The [installer](scripts/install_liboqs_for_wolfssl.sh) checks out the [pinned commit](benchmark/oqs/woqs.rev) under `.deps/wolfssl-oqs-callback` and compiles it against this checkout's wolfSSL and liboqs. Run `./scripts/install_liboqs_for_wolfssl.sh` on both hosts after upgrading from the embedded adapter or changing either library. The runner verifies the callback revision in both endpoint logs and records it as `callback_revision` in the run JSON. For a repository transfer, set `WOQS_REPO=perlab-uc3m/wolfssl-oqs-callback` when running the installer to fetch from the new location without changing the commit.

wolfSSL handles DTLS, certificate authentication, signatures and the elliptic-curve component of hybrids in both cases. Timings include callback, key conversion and logging overhead. Selecting an ML-DSA certificate does not exercise liboqs signing during DTLS.

For a quick integration check, start a local broker for MQTT-SN and run the same one-client workloads with each backend.

```bash
for backend in native liboqs; do
  ./benchmark/run_benchmarks.sh -protocol coap -scenarios A -n 1 -security pki -backend "$backend" -y
  ./benchmark/run_benchmarks.sh -protocol mqttsn -scenarios pub,sub -n 1 -security pki -backend "$backend" -y
done
```

In the [attempt directory](benchmark/README.md#inspect-results), check `client.log` for `Negotiated DTLSv1.3 group ML_KEM_768` in both runs. Only the liboqs run should show `liboqs keygen ML-KEM-768` and `liboqs decaps ML-KEM-768` there and `liboqs encaps ML-KEM-768` in `server.log`. The [runner](benchmark/runner.py) checks these operations against the requested group. The negotiated group alone cannot distinguish the two implementations.

### Standalone liboqs primitive tests

Use these separate tests to measure primitive costs, including algorithms without a DTLS group. The default tools include HQC. These measurements cover individual operations and stay out of protocol reports.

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
| QURSA Paho gateway | [`8a7bb20`](https://github.com/qursa-uc3m/paho.mqtt-sn.embedded-c.wolfssl-pq/tree/8a7bb20674d48dec1838777bb410ddb86d46bc30) | MQTT-SN 1.2 workloads and 2.0 connectivity checks |
| [Paho clients](https://github.com/qursa-uc3m/paho-mqttsn-pqc-clients/tree/93eca24fbedbefa349fc9890ba1de9e08c71e3a2) | `93eca24` | MQTT-SN 1.2 publisher and subscriber using Eclipse Paho's packet codec |
| QURSA wolfMQTT clients | `8ab2a4b` | Publisher and subscriber with timing hooks |
| OpenSSL | 3.6.5 | Certificate generation |
| liboqs | 0.17.0 | Experimental DTLS groups, ML-KEM adapter, certificate provider and primitive tests |
| [wolfssl-oqs-groups](https://github.com/qursa-uc3m/wolfssl-oqs-groups) | [`4a5075c`](benchmark/oqs/groups.rev) | Versioned wolfSSL patch and liboqs implementation for HQC and FrodoKEM |
| [wolfssl-oqs-callback](https://github.com/qursa-uc3m/wolfssl-oqs-callback) | [`ff5a1b2`](benchmark/oqs/woqs.rev) | External wolfCrypt ML-KEM callback for liboqs |
| oqs-provider | `9b60faa` on main | Falcon support for OpenSSL |

The certificate installer uses a compatible oqs-provider revision because 0.12.0 references identifiers removed in liboqs 0.17.0. The libraries live under `.deps/local` and the certificate CLI under `.deps/openssl-local`. The installers leave system libraries and shell startup files alone.

### Comparing runs across dependency versions

Both timers are monotonic. CoAP starts just before `get_session` and ends after the response loop. Older clients started after `coap_send`. MQTT-SN measures the workflow from transport setup through disconnect. These times include application work and any configured delays. Keep historical measurements separate when timing boundaries, credentials or builds differ.
