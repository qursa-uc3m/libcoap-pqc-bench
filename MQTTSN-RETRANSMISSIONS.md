# MQTT-SN retransmissions and benchmark handoff

17 December 2026 · Branch `final_test`

**Use the rebuilt clients and gateway together.** The original full sweep measured different loss recovery behavior in Paho and wolfMQTT. A lost datagram could consume the entire eight-second deadline. That makes completion rate, conditional latency and energy per completed exchange sensitive to client integration as well as cryptographic cost.

The [paper figures and earlier aggregate plots](benchmark/results/2026-12-17/README.md) are preserved for analysis. The [recovery pilot](benchmark/results/2026-12-17/recovery/README.md) is the post-fix check. A full campaign with the corrected binaries and energy monitoring is still pending.

## What failed

A relay deliberately dropped one packet on otherwise clean loopback. Both publish and subscribe showed the same behavior.

| Controlled condition | Original Paho | Original wolfMQTT | Rebuilt clients |
|---|---|---|---|
| Clean path | Completed | Completed | Both completed |
| First DTLS ClientHello dropped | Retried after about 1 s | Timed out | Both completed with MQTT-SN retries disabled |
| MQTT-SN CONNECT dropped | Timed out | Timed out | Both completed with MQTT-SN retries enabled |

### 1. wolfMQTT hid the DTLS flight timeout

Paho used wolfSSL's native socket handling. The [wolfMQTT v2.2.0 callback](https://github.com/wolfSSL/wolfMQTT/blob/a95c8a4/src/mqtt_socket.c#L111-L131) asked its transport to wait for the MQTT command timeout, 30 seconds in this workload. It also mapped a network timeout to WANT_READ. wolfSSL needed to learn that its own DTLS timer had expired before it could retransmit the outstanding flight.

The [library fix](benchmark/mqttsn-clients-patches/dtls-timeout.patch) limits blocking handshake reads to the current wolfSSL timer, including the DTLS 1.3 quick timeout. A flight timeout reaches wolfSSL as TIMEOUT. Shorter caller waits retain WANT_READ. This fix is always active in the rebuilt blocking DTLS client.

The [standalone regression test](benchmark/mqttsn-clients-patches/dtls-timeout-test.patch) reproduced one ClientHello and a 30000 ms requested wait in a clean wolfMQTT tree. After the patch, a deliberately configured two-second flight timer produced two ClientHellos and a 2000 ms wait. A shorter 250 ms application wait still produced one ClientHello. The TLS host checks, 29 MQTT-SN state-machine tests and 277 unit tests passed with both stock and project wolfSSL builds. [Upstream reproduction instructions](benchmark/mqttsn-clients-patches/README.md#upstream-wolfmqtt-reproduction) are included. No upstream PR has been filed.

### 2. Both application wrappers sent requests once

The original single-send policy was deliberate. The gateway cannot answer a CONNECT that never arrives. Following [MQTT-SN 1.2 section 6.13](https://image.mqtt.cn/wp-content/uploads/2024/03/2024032209060883.pdf#page=26), the [Paho wrapper](benchmark/mqttsn-clients-patches/paho-retry.patch) and wolfMQTT [publisher](benchmark/mqttsn-clients-patches/sn-pub.c) and [subscriber](benchmark/mqttsn-clients-patches/sn-sub.c) now retry missing replies in the same session.

Set `-mqttsn-retry-ms 2000 -deadline 8` for the recovery policy. Both clients resend CONNECT, REGISTER, SUBSCRIBE or QoS 1 PUBLISH at most three times per request within the shared deadline. They preserve message IDs and set DUP when applicable. Explicit rejection ends the exchange. QoS 0 PUBLISH is sent once. A QoS 1 retry can deliver a duplicate payload. The default `-mqttsn-retry-ms 0` preserves the application control with the corrected DTLS layer.

### 3. A delayed CONNACK raced with a retried CONNECT

In [diagnostic batch 140](benchmark/results/2026-12-17/recovery/before-gateway-fix.jsonl), the gateway log showed the following sequence for one client. Times are local to the gateway.

| Time | Gateway event |
|---|---|
| 15:05:27.914 | Sent the first CONNACK |
| 15:05:27.993 | Received the repeated CONNECT and began reopening the broker session |
| 15:05:28.003 | Received REGISTER while disconnected and replied DISCONNECT |
| 15:05:28.107 | Sent a second CONNECT to the broker |

The [gateway fix](benchmark/mqttsn-clients-patches/gateway-connect.patch) recognizes consecutive identical CONNECT packets on one live DTLS association. It lets an outstanding broker connection finish or repeats CONNACK for an active session. A new DTLS association starts fresh, even if the address and client ID are reused. The check excludes plain UDP, forwarding and will negotiation. Paho also tolerates an exact late copy of a reply already accepted after a retry.

The [loss suite](scripts/test_mqttsn_loss.py) delays CONNACK until the second CONNECT is in flight and checks for one broker connection. All 36 DTLS cases and four wire-format suites passed, including retry exhaustion and explicit rejection.

## Recovery pilot

| Client | Application timer | DTLS ready | Exchanges completed | Clients that retried | Resends |
|---|---|---:|---:|---:|---:|
| Paho | Disabled | 96/96 | 86/96 | 0 | 0 |
| Paho | 2000 ms | 96/96 | 96/96 | 8 | 8 |
| wolfMQTT | Disabled | 96/96 | 84/96 | 0 | 0 |
| wolfMQTT | 2000 ms | 96/96 | 96/96 | 12 | 13 |

Both arms used the patched gateway and DTLS stack. The [384 exchange records](benchmark/results/2026-12-17/recovery/exchanges.csv) cover publish and subscribe with X25519 / ECDSA P-256, ML-KEM-768 / ML-DSA-65 and HQC_3 / ML-DSA-65. The Public Transport loopback profile applied 50 ms delay, 10 ms jitter, 2% random loss and 5 Mbit/s, including the broker link. Clients shared a host. Loss draws differed between conditions. Energy monitoring was disabled. The controlled drops isolate the mechanism. The pilot alone cannot rank implementations or establish a production success rate.

## Resume on another computer

1. Check out `final_test`. To inspect or regenerate figures without building native dependencies, follow the [results guide](benchmark/results/2026-12-17/README.md).
2. For live tests, follow the [build guide](README.md#build-the-local-dependencies). Use the experimental wolfSSL build for HQC, rebuild the gateway and both clients, and generate local test credentials. The installers apply the patches in this repository. Private keys and local build trees stay on the original host.
3. Run the [isolated packet tests](benchmark/mqttsn-clients-patches/README.md) and `.bench-env/bin/python -m unittest discover -s benchmark/tests`. The latter passed 36 tests before handoff.
4. For the paper, keep Paho on the full matrix and use wolfMQTT as a cross-check on a representative subset. Apply the same deadline, timer, workload and network to both. Keep the single-send condition separate. Collect independent blocks with energy monitoring and preserve timeouts in the denominator.

The session field `mqttsn_retry_ms` identifies the policy. Per-client `mqttsn_retries` counts application resends. The report sums first-attempt resends under `first_mqttsn_retries`. Whole-batch retries and retransmitted DTLS records have separate counters. See the [methodology](benchmark/METHODOLOGY.md#mqtt-sn-retransmissions).
