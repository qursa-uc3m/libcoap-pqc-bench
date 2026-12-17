#!/usr/bin/env python3
"""Offline packet-loss tests for the two installed MQTT-SN 1.2 clients."""
import os
from pathlib import Path
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
import runner  # noqa: E402
from observations import fragments  # noqa: E402

HOST = "127.0.0.1"
GW = (HOST, 32698)
CERT = ROOT / "certs/ec"
CLIENT_ID = "bench-12345-0"
TOPIC = b"wolfMQTT/example/testTopic"


def command(stack, role, port, secure=True):
    path = ROOT / runner.MQTTSN_CLIENTS[stack] / "build/bin"
    args = [path / f"sn-{role}", "-i", CLIENT_ID, "-h", HOST, "-p", str(port)]
    if secure:
        args += ["-t", "-A", CERT / "p256_root_cert.pem"]
    if role == "pub":
        args += ["-q", "1"]
    return args


def check(ok, *detail):
    if not ok:
        raise AssertionError(detail)


def wire(stack, role, work):
    # MQTT-SN 1.2 sections 5.3, 5.4 and 6.13. Fixed fixtures, same MsgId on
    # retry. Suppress the first response to every request in one session.
    requests = [
        (b"\x13\x04\x04\x01\x00<" + CLIENT_ID.encode(), "03 05 00"),
        (bytes.fromhex("20 0a 0000 0001") + TOPIC, "07 0b 0011 0001 00"),
    ]
    if role == "pub":
        requests.append((bytes.fromhex("0b 0c 20 0011 0002") + b"test", "07 0d 0011 0002 00"))
    else:
        requests.append((bytes.fromhex("1f 12 00 0002") + TOPIC, "08 13 00 0011 0002 00"))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((HOST, 0))
        sock.settimeout(2)
        args = command(stack, role, sock.getsockname()[1], False)
        proc = sp.Popen(args, cwd=work, stdout=sp.PIPE, stderr=sp.STDOUT)
        try:
            for i, (expected, ack) in enumerate(requests):
                data, peer = sock.recvfrom(1024)
                check(data == expected, stack, role, data, expected)
                resent, addr = sock.recvfrom(1024)
                if i == 2:
                    expected = expected[:2] + bytes([expected[2] | 0x80]) + expected[3:]
                check(resent == expected and addr == peer, stack, role, resent, expected)
                sock.sendto(bytes.fromhex(ack), peer)
                if i < 2:
                    sock.sendto(bytes.fromhex(ack), peer)  # late copy after retry
            log = proc.communicate(timeout=2)[0]
            check(proc.returncode == 0 and log.count(b"BENCH mqttsn_retry ") == 3, log)
            check(log.count(b"BENCH operation ") == 1 and log.count(b"BENCH request ") == 1, log)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        # Withhold every CONNACK. There must be a finite retry budget.
        check(sock.recvfrom(1024)[0] == bytes.fromhex("02 18"), "missing DISCONNECT")
        result = sp.run(args, cwd=work, capture_output=True, timeout=3)
        check(result.returncode != 0 and result.stderr.count(b"BENCH mqttsn_retry ") == 3, result)
        check(b"BENCH operation " not in result.stderr, result)
        for _ in range(4):
            check(sock.recvfrom(1024)[0] == requests[0][0], "unexpected CONNECT count")
        if stack == "wolfmqtt":
            # The wolfMQTT wrapper also tears down a failed connection.
            check(sock.recvfrom(1024)[0] == bytes.fromhex("02 18"), "missing teardown")
        # A negative reply is not a timeout. Do not retry an explicit rejection.
        proc = sp.Popen(args, cwd=work, stdout=sp.PIPE, stderr=sp.STDOUT)
        try:
            data, peer = sock.recvfrom(1024)
            check(data == requests[0][0], data)
            sock.sendto(bytes.fromhex("03 05 03"), peer)
            log = proc.communicate(timeout=2)[0]
            check(proc.returncode != 0 and b"BENCH mqttsn_retry " not in log, log)
            check(b"BENCH operation " not in log, log)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    print(stack, role, "wire format, retry limit and rejection passed", flush=True)


def relay_test(stack, role, work, loss):
    """Match application sends by the client's phase log, without decrypting DTLS."""
    name = f"{stack[:4]}-{role}-{loss}"
    response = loss.startswith("ack-") or loss == "late"
    # The connack event immediately precedes REGISTER. The request event
    # precedes PUBLISH or SUBSCRIBE. The next server packet is its reply.
    event = loss.removeprefix("ack-")
    phase = {"late": "connect", "register": "connack", "operation": "request"}.get(event, event)
    held = None
    armed = False
    path = work / name
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as relay, path.open("w") as log:
        relay.bind((HOST, 0))
        relay.settimeout(.03)
        args = command(stack, role, relay.getsockname()[1])
        args[2] = name
        env = os.environ.copy()
        if loss in ("clean", "hello"):
            env["BENCH_MQTTSN_RETRY_MS"] = "0"  # isolate DTLS recovery
        proc = sp.Popen(["timeout", "8s", *args], cwd=work, env=env, stdout=log, stderr=log)
        dropped = repeated = False
        hello = peer = None
        try:
            while proc.poll() is None:
                try:
                    data, src = relay.recvfrom(65535)
                except socket.timeout:
                    continue
                if src == GW:
                    if armed and not dropped:
                        dropped = True
                        if loss == "late":
                            held = data
                        continue
                    relay.sendto(data, peer)
                    continue
                peer = src
                if loss == "hello":
                    parts = list(fragments(data))
                    if not dropped:
                        check(parts and parts[0][0] == 1, "expected ClientHello")
                        hello, dropped = parts[0], True
                        continue
                    repeated |= hello in parts
                elif loss != "clean" and not dropped and f"BENCH {phase} " in path.read_text():
                    if response:
                        armed = True
                    else:
                        dropped = True
                        continue
                relay.sendto(data, GW)
                if held is not None:
                    # Release CONNACK only after the second CONNECT is in flight.
                    relay.sendto(held, peer)
                    held = None
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    text = path.read_text()
    check(proc.returncode == 0 and text.count("BENCH operation ") == 1, name, text)
    check("Negotiated DTLSv1.3 group ML_KEM_768" in text, name, text)
    check(dropped == (loss != "clean") and repeated == (loss == "hello"), name)
    check(text.count("BENCH mqttsn_retry ") == int(loss not in ("hello", "clean")), name, text)
    print(name, "passed", flush=True)


def run(work):
    os.environ.update(BENCH_CLIENT="0", BENCH_MESSAGES="1", BENCH_MQTTSN_RETRY_MS="250",
                      BENCH_DATA_DIR=str(work), MQTT_WOLFSSL_GROUPS="ML_KEM_768",
                      BENCH_KEM_BACKEND="native", MQTTSN_DTLS_BIND=HOST, MQTTSN_BROKER_WAKEUP="eventfd")
    for stack in runner.MQTTSN_CLIENTS:
        for role in ("pub", "sub"):
            wire(stack, role, work)
    user = "user root\n" if os.getuid() == 0 else ""
    (work / "broker.conf").write_text(user + f"listener 31883 {HOST}\nallow_anonymous true\n")
    gateway = ROOT / "paho-mqttsn-gateway/MQTTSNGateway/bin-dtls/MQTT-SNGateway"
    template = (ROOT / "benchmark/mqttsn-gateway-config/gateway.conf").read_text()
    values = dict(GatewayPortNo=GW[1], BrokerPortNo=31883, BrokerName=HOST,
                  DtlsCertsKey=CERT/"p256_entity_cert.pem", DtlsPrivKey=CERT/"p256_entity_key.pem",
                  ClientsList=ROOT/"benchmark/mqttsn-gateway-config/clients.conf")
    lines = []
    for line in template.splitlines():
        key = line.partition("=")[0]
        lines.append(f"{key}={values[key]}" if key in values else line)
    (work / "gateway.conf").write_text("\n".join(lines)+"\n")
    with (work / "server.log").open("w") as log:
        def spawn(*args):
            return sp.Popen(args, cwd=work, stdout=log, stderr=log, start_new_session=True)
        broker = spawn("mosquitto", "-v", "-c", work / "broker.conf")
        try:
            time.sleep(.25)
            check(broker.poll() is None, "broker startup failed")
            server = spawn(gateway, "-f", work / "gateway.conf")
            try:
                time.sleep(.5)
                check(server.poll() is None, "gateway startup failed")
                for stack in runner.MQTTSN_CLIENTS:
                    for role in ("pub", "sub"):
                        for loss in ("late", "clean", "hello", "connect", "register", "operation",
                                     "ack-connect", "ack-register", "ack-operation"):
                            relay_test(stack, role, work, loss)
            finally:
                runner.stop(server, signal.SIGINT, timeout=15)
        finally:
            runner.stop(broker)
    broker_log = (work / "server.log").read_text(errors="replace")
    for stack in runner.MQTTSN_CLIENTS:
        for role in ("pub", "sub"):
            for case in ("late", "ack-connect"):
                name = f"{stack[:4]}-{role}-{case}"
                count = broker_log.count(f" as {name} (")
                check(count == 1, name, "broker sessions", count)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        run(Path(work))
