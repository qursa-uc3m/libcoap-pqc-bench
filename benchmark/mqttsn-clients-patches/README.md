# MQTT-SN recovery and measurement patches

From the repository root, build the local wolfSSL and credentials as described in the [build guide](../../README.md), then run the following commands.

```bash
./scripts/install_paho_mqttsn_gateway.sh both
./scripts/install_mqttsn_clients.sh both
unshare --user --map-root-user --net --ipc bash -ec '
  ip link set lo up
  ip route add 224.0.0.0/4 dev lo
  .bench-env/bin/python scripts/test_mqttsn_loss.py'
```

The test uses Mosquitto, the installed ML-KEM-768 group and EC P-256 credentials. A UDP relay drops one datagram per case, selected by direction and the client's phase markers. It also delays CONNACK until the second CONNECT is in flight and checks the broker connection count. Separate plaintext fixtures inspect the exact retry bytes, message IDs, DUP flags, duplicate acknowledgements and retry limit. The short 250 ms test timer keeps the deterministic checks fast.

## Changes by project

| Target | Change |
|---|---|
| wolfMQTT v2.2.0 | [DTLS timer](dtls-timeout.patch) and [independent upstream test](dtls-timeout-test.patch). The installer applies the fix and separate [timing hooks](handshake.patch). |
| QURSA Paho clients at `93eca24` | [Application retries](paho-retry.patch) in the session wrapper. Only an exact copy of a reply already accepted on a retried exchange is ignored while waiting for the next reply. |
| QURSA wolfMQTT clients at `8ab2a4b` | [Publisher](sn-pub.c) and [subscriber](sn-sub.c) wrappers set the command timer after the handshake. The existing [wolfSSL setup](wolfssl.patch) and [socket integration](socket.patch) remain separate. |
| QURSA Paho gateway at `8a7bb20` | [Duplicate CONNECT handling](gateway-connect.patch) for MQTT-SN 1.2 on the wolfSSL DTLS transport. A second CONNECT arriving while CONNACK is in flight used to tear down the broker connection. The next REGISTER could then receive DISCONNECT. |

The Paho benchmark client's original [single-send policy](https://github.com/qursa-uc3m/paho-mqttsn-pqc-clients/blob/93eca24fbedbefa349fc9890ba1de9e08c71e3a2/README.md) is intentional. Both wrappers retain that default. The [methodology](../METHODOLOGY.md#mqtt-sn-retransmissions) defines the optional recovery policy. Direct client invocations use `BENCH_MQTTSN_RETRY_MS`. The suite exposes `-mqttsn-retry-ms`.

## Upstream wolfMQTT reproduction

**Blocking DTLS with custom I/O can miss the first flight retransmission.** With wolfMQTT v2.2.0 (`a95c8a4`), a 30 s command timeout and an 8 s client deadline, discarding the initial ClientHello leaves no time for another transmission. The [receive callback](https://github.com/wolfSSL/wolfMQTT/blob/a95c8a4/src/mqtt_socket.c#L111-L131) passes the command timeout to the transport and translates a read timeout to WANT_READ. wolfSSL needs an indication that its flight timer expired.

The fix caps the blocking handshake read at wolfSSL's current DTLS timeout, including the DTLS 1.3 quick timeout. It reports an actual flight expiry to wolfSSL as `WOLFSSL_CBIO_ERR_TIMEOUT`. A shorter application wait still returns WANT_READ. Established sessions, stream TLS and nonblocking builds keep their original path.

The two upstream patches apply independently of the benchmark hooks. In a clean wolfMQTT v2.2.0 tree, set `PATCHES` to this directory's absolute path and `PREFIX` to a wolfSSL installation built with DTLS and TLS 1.2 support.

```bash
git apply "$PATCHES/dtls-timeout-test.patch"
./autogen.sh
./configure --with-libwolfssl-prefix="$PREFIX" --enable-sn
make tests/test_mqtt_tls_host
./tests/test_mqtt_tls_host
# The new test reports a 30000 ms wait and one ClientHello on the original code.
git apply "$PATCHES/dtls-timeout.patch"
make tests/test_mqtt_tls_host tests/test_mqtt_sn_client tests/unit_tests
./tests/test_mqtt_tls_host
./tests/test_mqtt_sn_client
./tests/unit_tests
```

The test injects one timeout and stops the connection on the next read. With a two-second DTLS timer it expects a 2000 ms wait and two ClientHellos. A 250 ms command wait must return control with only one ClientHello. It needs no broker or external network. The live DTLS 1.3 relay separately verifies that the handshake and MQTT-SN operation finish.
