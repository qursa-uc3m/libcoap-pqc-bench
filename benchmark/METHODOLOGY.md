# Measuring DTLS 1.3 in CoAP and MQTT-SN

The primary question is how key-share size and implementation affect the probability, time and energy cost of completing an IoT transaction under a deadline. Use native ML-KEM-768 and liboqs HQC-3 as a first pair with ML-DSA-65 server authentication. These comparisons include serialization, implementation and transport effects. A separate native versus callback ML-KEM control estimates the influence of changing providers.

## Network scenarios and protocol workloads

Keep two independent factors. The [network profiles](../network_emulation/scenarios.md) were contributed by [dasobral in ce466c2](https://github.com/qursa-uc3m/libcoap-pqc-bench/commit/ce466c2fcb57d53f45ba256ff9f4d62197dfdf7d). The [protocol workloads](README.md#select-the-workload) are CoAP A, B and C, MQTT-SN publish and subscription setup. Cross each workload of interest with each profile.

| Network profile | Delay | Normal jitter | Loss | Rate |
|---|---:|---:|---:|---:|
| Fiducial | 0 ms | 0 ms | 0% | Unrestricted |
| Smart Home | 5 ms | 1 ms | 0.1% | 10 Mbit/s |
| Smart Factory | 20 ms | 5 ms | 1% | 50 Mbit/s |
| Public Transport | 50 ms | 10 ms | 2% | 5 Mbit/s |

These are synthetic, composite conditions. A profile changes several factors at once. Follow a profile comparison with single-factor loss, RTT and MTU sweeps to attribute effects. Delay is per configured egress. Loopback affects both directions and can also delay gateway-to-broker traffic. Specify the topology and impairment point in the paper. Keep the broker off the impaired leg when studying the sensor link alone.

The suite saves qdisc counters and interface MTU before and after each block. It checks the observable delay, jitter, loss and rate against named profiles. Custom labels are descriptive. A qdisc snapshot cannot prove routing, jitter distribution, realized RTT or per-flow loss. Measure those independently. For a Linux smoke test, `scripts/test_network_profiles.sh` uses private user and network namespaces and a fixed netem seed. It needs the experimental build, test credentials, user namespaces, dumpcap and a version of tc with seed support. It never configures the parent network namespace.

## MQTT-SN retransmissions

The wolfMQTT [receive callback fix](mqttsn-clients-patches/dtls-timeout.patch) is always active for blocking DTLS handshakes. It lets wolfSSL drive its own flight timer. A lost ClientHello can therefore be retransmitted even when the MQTT command timeout exceeds the client deadline. Compare the rebuilt binaries in both arms of a loss experiment.

The historical MQTT-SN workload sends each application request once. Keep `-mqttsn-retry-ms 0` for that control. Use `-mqttsn-retry-ms 2000 -deadline 8` on **both** clients for the recovery arm. The two-second timer and the maximum of three resends per request are experimental choices. The eight-second process budget includes DTLS, all request waits and teardown. It can expire before the retry budget is spent.

Following [MQTT-SN 1.2 §6.13](https://image.mqtt.cn/wp-content/uploads/2024/03/2024032209060883.pdf#page=26), the clients resend a timed-out CONNECT, REGISTER, SUBSCRIBE or QoS 1 PUBLISH in the same session. They keep each message ID and set DUP on repeated SUBSCRIBE and PUBLISH packets. QoS 0 PUBLISH is sent once. A missing PUBACK can cause duplicate delivery at QoS 1. The operation count measures acknowledged requests for QoS 1, with no claim about unique payload delivery.

The DTLS gateway recognizes consecutive identical CONNECT retries before the first subsequent request. A pending broker connection can finish and an active connection can replay CONNACK. This check is scoped to one live DTLS association. A new handshake creates a new association even if the client address and ID are reused. The check excludes plain UDP, forwarded packets and will negotiation.

`mqttsn_retry_ms` identifies the policy. `mqttsn_retries` counts application resends by client. `first_mqttsn_retries` sums those resends on the first attempt of each scheduled batch. DTLS retransmissions and whole-batch retries have separate counters. Keep policies and binary hashes separate in analysis. Use first-attempt completion as the denominator check before interpreting successful-session time or energy.

After building both clients and the gateway, run `scripts/test_mqttsn_loss.py` with Mosquitto and the EC P-256 test credentials installed. The [patch notes](mqttsn-clients-patches/README.md) include a Linux isolation command and the upstream regression test.

## Gateway scheduling control

The Paho and wolfMQTT 2.2.0 clients use the same MQTT-SN 1.2 gateway. The separate 2.0 probe is excluded from timed workloads. Both clients connect with a clean session, register the same topic and send the same four-byte publish payload or subscribe at QoS 0. The [wire tests](https://github.com/qursa-uc3m/paho-mqttsn-pqc-clients/blob/93eca24fbedbefa349fc9890ba1de9e08c71e3a2/tests/wire.py) check the same requests against independent replies. After installing both stacks, run `scripts/test_local_dependencies.sh` to check the wolfMQTT control against those fixtures and exercise Paho with a broker. Set `BENCH_MQTTSN_CLIENT=wolfmqtt` to exercise the control with the broker.

Keep the client fixed for a KEM comparison. To study implementation differences, pair sessions by seed, alternate which client runs first and use the same explicit deadline. The session records the client and protocol version. Each observed batch also identifies the executable and shared library by SHA-256. A session with mixed implementations is rejected during reporting.

In polling mode the 1.2 Paho receive thread builds a snapshot of broker sockets. When the snapshot is empty it sleeps for 500 ms. Otherwise it waits in select for up to 500 ms. The send thread can open a TCP connection and send MQTT CONNECT during either wait. A CONNACK can already be queued on the new socket while the receiver still waits on the previous set. The residual wait depends on the arrival phase. Subtracting a constant could reverse an apparent difference between two KEMs.

The [Linux change](https://github.com/qursa-uc3m/paho.mqtt-sn.embedded-c.wolfssl-pq/blob/8a7bb20674d48dec1838777bb410ddb86d46bc30/shared/BrokerWakeup.h) adds an eventfd to the existing read set, including when empty. After broker registration or removal the sender signals a membership change. A pending notification survives a signal before select and a burst of signals coalesces. The receiver drains the notification and rebuilds the set. Queued bytes remain readable. The 500 ms timeout still bounds the shutdown check. There is no faster polling, new broker message, changed DTLS timer or modified QoS exchange.

A [separate IPv4 fix](https://github.com/qursa-uc3m/paho.mqtt-sn.embedded-c.wolfssl-pq/blob/8a7bb20674d48dec1838777bb410ddb86d46bc30/shared/wolfssl/dtls/SensorNetwork.cpp) binds the DTLS listener to the selected local address. Between bind and connect a new wildcard UDP socket can otherwise receive a second peer's first ClientHello. An address-specific listener wins over the transient wildcard socket, then the connected socket receives its peer's flight. This assumes the route to that peer selects the configured gateway address. Both scheduling variants use this fix. The receive thread handles one handshake at a time, so concurrent connection times can include queueing at the gateway.

Run the same binary with `-gateway-wakeup poll` and `-gateway-wakeup eventfd`. Alternate the order, vary launch phase, and test with and without existing broker connections. Report both workflows, the CONNECT phase, CPU and idle energy. A cold gateway starts once per batch. For a deployment with an already running gateway, use a separate design with a long-lived service. The DTLS accept path can serialize concurrent handshakes.

## Measurement boundaries

| Metric | Start | End and interpretation |
|---|---|---|
| Client DTLS | First wolfSSL connect call | Client observes handshake completion. Includes HelloRetryRequest and recovery. NoSec stays blank. |
| Ready to first operation | Client DTLS ready | First accepted CoAP response, submitted QoS 0 publish, accepted PUBACK or SUBACK. Includes registration where applicable. |
| MQTT-SN connect | SN CONNECT call | Accepted CONNACK. This is a subset of ready-to-first. |
| Client workflow | CoAP session setup or MQTT-SN client initialization | CoAP response loop exits or MQTT-SN disconnect completes. Includes the QoS 0 drain interval. |
| Warm operation | First completed operation | Last completion minus first, divided by remaining operations. One session, no reconnect. |
| Active batch | Controller starts client launch after enable acknowledgement | Last job reaped. Includes launch, scheduling, configured gaps and auxiliary requests. |
| Server cycles | Acknowledged perf enable after server readiness | Disable requested immediately after the batch. Process and threads only. The broker and lifecycle are excluded. |
| Traffic | Controller batch start | Batch end, filtered by capture timestamps. Includes captured headers on the client UDP leg. Excludes auxiliary PUT ports and broker TCP. |
| Energy | Controller batch start | Same duration as active batch. Idle reference follows a settling gap with service and capture still running. |

Client phase timestamps use CLOCK_MONOTONIC. CoAP can queue the first request before DTLS completes, so its first-operation duration starts at the later of request and readiness. Phase durations overlap. Do not add them. Packet capture uses wall time with a clock-step check. Remote counter control brackets the work and includes some SSH latency. Report both control round trips and the measured server window. Compare long batches where this discrepancy is small. A missing counter stays blank.

The [meter guide](energy/README.md) describes the raw trace. For successful operations S across attempts, report sum(active joules) / S and sum(active joules − matched idle joules) / S. Include failures, retain negative differences, and leave the ratio undefined if S is zero or any attempt lacks valid energy. Inspect batch-to-batch variation, thermal drift and quiescence. Increase the settling gap after timeouts if there are residual retransmissions. Use QoS 1 for an acknowledged publish. Neither PUBACK nor SUBACK proves a subscriber received an application payload.

## Reproducible comparison

Rebuild libcoap, wolfMQTT, the gateway and the clients after upgrading the instrumentation. Follow the [build guide](../README.md#build-the-local-dependencies). Use the same binaries for every condition. The following examples assume the experimental groups build, matching credentials and an unimpaired path.

```bash
./benchmark/run_benchmarks.sh -protocol coap -security pki -scenarios A \
  -backend mixed -groups ML_KEM_768,HQC_3 -signatures ML_DSA_65 \
  -n 10 -messages 1 -iterations 3 -seed 142 -deadline 15 -network fiducial -report -y

./benchmark/run_benchmarks.sh -protocol mqttsn -security pki -scenarios pub -qos 1 \
  -backend mixed -groups ML_KEM_768,HQC_3 -signatures ML_DSA_65 \
  -n 10 -messages 10 -iterations 3 -seed 142 -deadline 15 -network fiducial -report -y
```

Each iteration shuffles the full selected configuration list by seed and block index. The recorded order is authoritative. Both protocol clients default to IPv4. For Observe the controller replays equal planned offsets and payloads across the block and records actual offsets. PUTs still cost server cycles and energy. Keep Observe and deliberately delayed resources separate from short exchanges.

For amortization, hold the total offered operations fixed. Compare 100 sequential sessions with one operation each, 10 sessions with 10 each and one with 100. Account for process creation in batch metrics. Use a sufficiently long session deadline and report it alongside any shorter library timeout. Analyze concurrency separately. Compare authentication schemes in a separate block with the KEM fixed.

Three repetitions are a pilot. Determine independent block count from desired precision. Pair configurations by block and estimate uncertainty across blocks. Do not treat clients sharing a gateway as independent repetitions. Retain all first attempts, including deadline failures. Report first-try success and latency conditional on observed completion. Distinguish tool failures from protocol observations. Whole-batch retries are additional batches and leave the first-attempt denominator unchanged.

## Fragmentation and retransmission

The default capture parser counts distinct visible epoch-zero ClientHello and ServerHello fragments. It keys duplicates by direction, handshake header and content, excluding the DTLS record sequence number. A new ClientHello after HelloRetryRequest has a different handshake sequence. A duplicate can be network duplication or retransmission. An upstream drop can hide the original packet from the capture.

For endpoint evidence, build both ends using the following optional diagnostic variant. It also supports native groups.

```bash
./scripts/install_wolfssl.sh --experimental-oqs --trace-dtls
python3 scripts/test_dtls_loss.py
```

The [5.9.4 patch](wolfssl-patches/5.9.4/records.patch) counts accepted initial and retransmitted handshake fragments at the sender, including protected records. It logs only the path and handshake type. A queued write can still fail downstream. Record submissions can differ from datagram counts and observed losses. Client records are per process. Server counts cover the service lifetime, including auxiliary sessions and post-handshake messages. Keep diagnostic timings separate from primary runs. Restore the standard build with `./scripts/install_wolfssl.sh --experimental-oqs`.

Use `reliability.csv` for first attempts and cost per operation, `clients.csv` for individual observations, and `batches.csv` for controls and energy. The legacy plots and `summary.csv` condition on complete batches. Inspect failed captures, raw logs and per-attempt JSON before attributing failures.
