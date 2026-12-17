"""Client and packet observations. This module has no plotting dependencies."""
from collections import Counter, defaultdict
import hashlib
import math
import random
import re
import subprocess as sp


def observe_trace(seed, seconds):
    rng = random.Random(seed)
    n = rng.randint(max(1, seconds // 30), max(1, seconds // 10))
    return [dict(offset_s=(i + rng.uniform(-.25, .25)) * seconds / (n + 1),
                 payload=f"Sensor reading: Temperature {rng.uniform(20,30):.1f}°C, Update {i:06d}")
            for i in range(1, n + 1)]


def client_result(folder, secure, messages):
    status = int((folder / "status").read_text())
    log = (folder / "client.log").read_text(errors="replace")
    events = defaultdict(list)
    for key, value in re.findall(r"BENCH (\w+) (\d+)", log):
        events[key].append(int(value))
    ports = events.pop("port", [])
    if status in (125, 126, 127) or (not ports and not events["dtls_start"]):
        raise ValueError(f"No valid client start in {folder}, status {status}")
    if len(ports) > 1:
        raise ValueError(f"Multiple sockets in {folder}")
    started, ready = events["dtls_start"], events["dtls_ready"]
    if len(ready) > 1 or (ready and (not started or ready[0] < started[0])):
        raise ValueError(f"Inconsistent handshake in {folder}")
    ops = events["operation"]
    requests = events["request"]
    if len(ops) > messages or len(ops) > len(requests):
        raise ValueError(f"Invalid operation count in {folder}")
    row = dict(client=int(folder.name), port=ports[0] if ports else None,
               exit_status=status, timeout=status == 124, success=status == 0,
               handshake_started=bool(started) if secure else None,
               handshake_ok=bool(ready) if secure else None, operations=len(ops),
               mqttsn_retries=len(events.get("mqttsn_retry", ())), events_ns=dict(events))
    if ready:
        row["handshake_ms"] = (ready[0] - started[0]) / 1e6
    if events["connack"]:
        row["connect_ms"] = (events["connack"][0] - events["connect"][0]) / 1e6
    if ops:
        # A first CoAP send can trigger the handshake. Clip that overlap.
        begin = max(requests[0], ready[0]) if ready else requests[0]
        row["first_operation_ms"] = (ops[0] - begin) / 1e6
        if ready:
            row["ready_to_first_ms"] = (ops[0] - ready[0]) / 1e6
        if len(ops) > 1:
            row["warm_ms"] = (ops[-1] - ops[0]) / (len(ops) - 1) / 1e6
    if status == 0:
        seconds = float((folder / "time_output.txt").read_text())
        if (not math.isfinite(seconds) or seconds <= 0 or not row["port"]
                or bool(ready) != secure or len(ops) != messages):
            raise ValueError(f"Missing timing or operation markers in {folder}. Rebuild clients")
        row.update(workflow_ms=seconds * 1000, amortized_ms=seconds * 1000 / messages)
    return row


def fragments(payload):
    """DTLS epoch-zero records only. Ignore ciphertext and record sequence IDs."""
    while len(payload) >= 13 and payload[1:5] == b'\xfe\xfd\x00\x00':
        size = int.from_bytes(payload[11:13], 'big')
        body, kind = payload[13:13+size], payload[0]
        payload = payload[13+size:]
        if kind != 22 or len(body) != size:
            continue
        while len(body) >= 12:
            length = int.from_bytes(body[9:12], 'big')
            fragment, body = body[:12+length], body[12+length:]
            if len(fragment) != 12+length:
                break
            if fragment[0] in (1, 2):
                yield fragment


def record_counts(log):
    counts = Counter(re.findall(r"BENCH record (initial|retransmit) [0-9]+", log))
    return dict(initial_records=counts["initial"], retransmitted_records=counts["retransmit"])


def traffic(path, port, excluded, secure=True, window=None):
    display = []
    if window:
        display = ["-Y", f"frame.time_epoch >= {window['start_epoch']} && frame.time_epoch <= {window['stop_epoch']}"]
    fields = sp.check_output(["tshark", "-n", "-r", path, *display, "-T", "fields",
                              "-e", "udp.srcport", "-e", "udp.dstport", "-e", "frame.len",
                              "-e", "udp.payload", "-E", "occurrence=f"], text=True)
    flows, wire = {}, {}
    seen = defaultdict(set)
    for line in fields.splitlines():
        src, dst, size, *data = line.split("\t")
        src, dst, size = int(src), int(dst), int(size)
        if port not in (src, dst):
            raise ValueError(f"Unexpected packet {line}")
        client = src if dst == port else dst
        if client in excluded:
            continue
        row = flows.setdefault(client, [0, 0, 0, 0])
        offset = 0 if dst == port else 2
        row[offset] += 1
        row[offset + 1] += size
        if not secure:
            continue
        counts = wire.setdefault(client, dict(hello_fragments=0, fragmented_hello_parts=0,
                                              repeated_hello_fragments=0))
        for frag in fragments(bytes.fromhex(data[0]) if data else b""):
            key = (offset, hashlib.sha256(frag).digest())
            if key in seen[client]:
                counts["repeated_hello_fragments"] += 1
            else:
                seen[client].add(key)
                counts["hello_fragments"] += 1
                counts["fragmented_hello_parts"] += int(frag[1:4] != frag[9:12])
    return flows, wire
