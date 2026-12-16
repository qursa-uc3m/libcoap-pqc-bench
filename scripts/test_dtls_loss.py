#!/usr/bin/env python3
"""Drop exactly the first ClientHello on loopback. No privileges or qdisc changes."""
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
from observations import fragments

BIN = ROOT / "libcoap/build/bin"
CERT = ROOT / "certs/mldsa"
SERVER = ("127.0.0.1", 32694)


def test(work):
    env = dict(os.environ, BENCH_CLIENT="0", BENCH_DATA_DIR=str(work),
               COAP_WOLFSSL_GROUPS="ML_KEM_768", BENCH_MESSAGES="1", BENCH_KEM_BACKEND="native")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as relay:
        relay.bind(("127.0.0.1", 0))
        relay.settimeout(.1)
        client = sp.Popen([BIN/"coap-client", "-V", "6", "-w", "-B", "12",
                           "-C", CERT/"mldsa65_root_cert.pem",
                           f"coaps://127.0.0.1:{relay.getsockname()[1]}/time"], env=env)
        try:
            until = time.monotonic() + 16
            peer, dropped, repeated = None, None, False
            while client.poll() is None:
                if time.monotonic() >= until:
                    raise RuntimeError("Client failed to finish after one dropped ClientHello")
                try:
                    data, addr = relay.recvfrom(65535)
                except socket.timeout:
                    continue
                if addr == SERVER:
                    relay.sendto(data, peer)
                    continue
                peer = addr
                parts = list(fragments(data))
                if dropped is None:
                    if not parts or parts[0][0] != 1:
                        raise RuntimeError("Expected ClientHello")
                    dropped = parts[0]
                    continue
                repeated |= dropped in parts
                relay.sendto(data, SERVER)
            if client.returncode or not repeated or not (work/"time_output.txt").is_file():
                raise RuntimeError("Missing retransmission or completed GET")
            print("Observed repeated ClientHello and successful GET after one controlled loss")
        finally:
            if client.poll() is None:
                client.kill()
            client.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        server = sp.Popen([BIN/"coap-server", "-A", SERVER[0], "-p", str(SERVER[1]-1),
                           "-c", CERT/"mldsa65_entity_cert.pem", "-j", CERT/"mldsa65_entity_key.pem", "-n"])
        try:
            time.sleep(.25)
            if server.poll() is not None:
                raise RuntimeError("Server startup failed")
            test(Path(work))
        finally:
            server.terminate()
            server.wait(timeout=5)
