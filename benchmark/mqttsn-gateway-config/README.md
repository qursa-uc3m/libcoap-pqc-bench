# MQTT-SN Gateway Configuration Templates

This directory contains configuration templates for the MQTT-SN gateway used in PQC benchmarking.

## Files

| File | Description |
|------|-------------|
| `gateway.conf` | Main gateway configuration with dynamic certificate placeholders |
| `clients.conf` | Client configuration template |
| `fragmented-hello.patch` | Route each peer's DTLS handshake on its own connected socket |
| `broker-wakeup.patch` | Signal broker socket changes to the Linux receiver with eventfd. Use `-gateway-wakeup poll` for the scheduling control. |
| `listener.patch` | Keep new IPv4 peers on the listener during per-client socket setup. |
| `experimental-groups.patch` | Allow the runner to select private-use groups for a single gateway process |

See the [gateway control rationale](../METHODOLOGY.md#gateway-scheduling-control) for scheduling and receive-path assumptions.

## DTLS and concurrent clients

The benchmark clients send an initial ClientHello without key shares. The gateway consumes that datagram on the listener and supplies it to wolfSSL with `wolfSSL_inject`. A connected socket receives that client's retry and fragmented key shares. Cookie exchange stays enabled. The gateway looks up each peer again after other clients disconnect and the connection array is compacted.

The server wrapper renders `gateway.conf` in a private temporary directory. It sets `DtlsCertsKey` and `DtlsPrivKey` from `-cert-config`. Clients verify the gateway with the matching trust anchor. MQTT-SN uses server authentication only.

## Installation

The installer copies the templates, applies the DTLS patches and configures the gateway with the default group list from `benchmark/groups.sh`. This includes classical groups for comparison runs. Rebuild the gateway after changing the default list. For [experimental DTLS groups](../../README.md#experimental-dtls-groups), the runner sets `BENCH_GATEWAY_GROUPS` only on the gateway process. Both peers need the experimental wolfSSL build.

## Usage

```bash
# Start gateway with specific certificate config
./benchmark/mqttsn_benchmark_server.sh -sec-mode pki -cert-config ML_DSA_65

# Start in nosec mode (no certificates)
./benchmark/mqttsn_benchmark_server.sh -sec-mode nosec
```
