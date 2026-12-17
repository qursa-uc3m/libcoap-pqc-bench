# MQTT-SN gateway integration

The [pinned research fork](https://github.com/qursa-uc3m/paho.mqtt-sn.embedded-c.wolfssl-pq/tree/8a7bb20674d48dec1838777bb410ddb86d46bc30) merges Paho develop at [4c9da82](https://github.com/eclipse-paho/paho.mqtt-sn.embedded-c/tree/4c9da82f6d5ae3abf55777d0fcc432aff1018217). Both versions compile the same wolfSSL transport. Each gateway has its own packet parser. Both benchmark clients target the 1.2 gateway. The [2.0 review](https://github.com/qursa-uc3m/paho-mqttsn-pqc-clients/blob/93eca24fbedbefa349fc9890ba1de9e08c71e3a2/docs/mqtt-sn-2.md) describes the outstanding CONNECT and CONNACK checks.

| Gateway | Installed binaries below `paho-mqttsn-gateway/` | Use |
|---|---|---|
| MQTT-SN 1.2 | `MQTTSNGateway/bin-{udp,dtls}/MQTT-SNGateway` | Publisher and subscriber scenarios |
| MQTT-SN 2.0 | `MQTTSN2Gateway/bin-{udp,dtls}/MQTT-SN2Gateway` | Experimental CONNECT probe only |

The [scheduling control](../METHODOLOGY.md#gateway-scheduling-control) uses `-gateway-wakeup eventfd` or `-gateway-wakeup poll`. The runner maps this to `MQTTSN_BROKER_WAKEUP` and sets `MQTTSN_DTLS_BIND` to the local IPv4 listener address.

## DTLS and concurrent clients

The benchmark clients send an initial ClientHello without key shares. The gateway consumes that datagram on the listener and supplies it to wolfSSL with `wolfSSL_inject`. A connected socket receives that client's retry and fragmented key shares. Cookie exchange stays enabled. The gateway looks up each peer again after other clients disconnect and the connection array is compacted.

The server wrapper renders `gateway.conf` in a private temporary directory. It sets `DtlsCertsKey` and `DtlsPrivKey` from `-cert-config`. Clients verify the gateway with the matching trust anchor. MQTT-SN uses server authentication only.

## Installation

Run `./scripts/install_paho_mqttsn_gateway.sh both` after installing wolfSSL. The installer accepts a clean pinned checkout or the exact [CONNECT retry patch](../mqttsn-clients-patches/gateway-connect.patch) and stops if other tracked edits are present. It applies the patch before building. Rebuild on the gateway host as well when running remotely.

The installer copies `gateway.conf` and `clients.conf`, sets the default groups from [groups.sh](../groups.sh) and passes the [application context hook](../oqs/mqttsn-context.cpp) to CMake. Native runs leave wolfCrypt in control. The ML-KEM comparison registers a liboqs callback. For [experimental groups](../../README.md#experimental-dtls-groups), the runner sets `MQTTSN_DTLS_GROUPS` on the gateway process. Both peers need the experimental wolfSSL build.

### Check both wire formats

Run on a Linux test host with Mosquitto and the OpenSSL command-line tools installed. The probe checks the group on both peers, verifies the gateway certificate and requires a successful CONNACK for each protocol version. It uses temporary ECDSA credentials and a separate test client. It does not generate benchmark results.

```bash
cd paho-mqttsn-gateway
cmake --build build.gateway.dtls --target dtls-connect
tests/dtls-smoke.sh build.gateway.dtls
# With experimental wolfSSL installed
tests/dtls-smoke.sh build.gateway.dtls HQC_1
```

## Usage

```bash
# Start gateway with specific certificate config
./benchmark/mqttsn_benchmark_server.sh -sec-mode pki -cert-config ML_DSA_65

# Start in nosec mode (no certificates)
./benchmark/mqttsn_benchmark_server.sh -sec-mode nosec
```
