"""One configuration of the existing CoAP and MQTT-SN scenarios.

The controller owns capture, clients and energy. The server (local or over
SSH) needs only stdlib Python. Its control pipe also closes on disconnect.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import select
import shlex
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time

from observations import client_result, observe_trace, record_counts, traffic

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
env = os.environ
WOQS_REVISION = (HERE / "oqs/woqs.rev").read_text().strip()
GROUPS_REVISION = (HERE / "oqs/groups.rev").read_text().strip()
EXPERIMENTAL_KEMS = dict(line.split() for line in
                         (HERE / "oqs/experimental-groups.txt").read_text().splitlines())
MQTTSN_CLIENTS = {"paho": "paho-mqttsn-pqc-clients", "wolfmqtt": "pq-mqtt-sn-clients"}


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", choices=["coap", "mqttsn"])
    p.add_argument("side", choices=["client", "server"])
    p.add_argument("-sec-mode", choices=["pki", "psk", "nosec"], required=True)
    p.add_argument("-cert-config", default="ML_DSA_65")
    p.add_argument("-client-auth", choices=["yes", "no"], default="no")
    p.add_argument("-rasp", action="store_true")
    p.add_argument("-n", type=int)
    p.add_argument("-role", choices=["pub", "sub"], default="pub")
    p.add_argument("-r", default="time")
    p.add_argument("-confirm", choices=["con", "non"], default="con")
    p.add_argument("-s", type=int)
    p.add_argument("-parallelization", choices=["background", "parallel"])
    p.add_argument("-backend", choices=["native", "liboqs", "oqs-experimental"],
                   default=env.get("BENCH_KEM_BACKEND", "native"))
    p.add_argument("--managed", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--listen-host", help=argparse.SUPPRESS)
    p.add_argument("--listen-port", type=int, help=argparse.SUPPRESS)
    p.add_argument("--require-perf", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--gateway-wakeup", choices=["poll", "eventfd"],
                   default=env.get("BENCH_GATEWAY_WAKEUP", "eventfd"))
    a = p.parse_args()
    a.qos = int(env.get("BENCH_QOS", "0")) if a.protocol == "mqttsn" and a.role == "pub" else None
    a.messages = int(env.get("BENCH_MESSAGES", "1"))
    a.mqttsn_retry_ms = int(env.get("BENCH_MQTTSN_RETRY_MS", "0"))
    if not 0 <= a.mqttsn_retry_ms <= 60000 or (a.mqttsn_retry_ms and a.protocol != "mqttsn"):
        p.error("BENCH_MQTTSN_RETRY_MS requires MQTT-SN and a value between 0 and 60000")
    if not 1 <= a.messages <= 100000 or (a.side == "client" and a.messages > 1 and
            (a.s or (a.protocol == "mqttsn" and a.role != "pub"))):
        p.error("Reuse requires GET without Observe or MQTT-SN publish")
    if a.qos not in (0, 1, None):
        p.error("Publish QoS must be 0 or 1")
    if a.gateway_wakeup not in ("poll", "eventfd"):
        p.error("Invalid gateway wakeup")
    a.require_perf |= env.get("BENCH_REQUIRE_PERF") == "true"
    a.coap = a.protocol == "coap"
    a.mqttsn_client = None if a.coap else env.get("BENCH_MQTTSN_CLIENT", "paho")
    if not a.coap and a.mqttsn_client not in MQTTSN_CLIENTS:
        p.error("Select paho or wolfmqtt for the MQTT-SN client")
    a.pki = a.sec_mode == "pki"
    if a.side == "client" and (not a.n or a.n < 1):
        p.error("Supply positive -n")
    if a.s is not None and (a.s < 1 or not a.coap or a.r.startswith("async")):
        p.error("Observe requires time or example_data and a positive duration")
    if not re.fullmatch(r"time|async(?:\?[1-9]\d*)?|example_data", a.r):
        p.error("Invalid resource")
    if not a.coap and (a.sec_mode == "psk" or a.client_auth == "yes"):
        p.error("MQTT-SN supports PKI (server authentication) or NoSec")
    if a.pki:
        paths = env.get("BENCH_CERT_" + a.cert_config)
        if not paths:
            p.error("Unknown certificate")
        a.cert, a.key, a.ca = paths.split(";")
    if a.sec_mode == "psk":
        a.psk = (ROOT / "pskeys/active_psk.txt").read_text().strip()
        if not a.psk:
            p.error("Missing PSK")
    if a.coap:
        a.host = env["RASPBERRY_PI_IP"] if a.rasp else env["LOCAL_SERVER_ADDRESS"]
        a.port = int(env["COAP_PORT" if a.sec_mode == "nosec" else "COAPS_PORT"])
    else:
        a.host = env["RASPBERRY_PI_IP"] if a.rasp else env.get("MQTTSN_GATEWAY_HOST", "127.0.0.1")
        a.port = int(env.get("MQTTSN_GATEWAY_PORT", "10000"))
    if a.managed:
        a.host = a.listen_host or a.host
        a.port = a.listen_port or a.port
    if not a.pki:
        a.backend = "native"
    # Only the ML-KEM control needs the dynamically loaded callback.
    if a.backend == "oqs-experimental":
        check_groups_build(ROOT / ".deps/local")
        env.pop("BENCH_KEM_BACKEND", None)
    else:
        env["BENCH_KEM_BACKEND"] = a.backend
    env["LC_ALL"] = "C"
    return a


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracing(sha256):
    marker = ROOT / ".deps/local/share/dtls-trace.sha256"
    return marker.is_file() and marker.read_text().strip() == sha256


def check_groups_build(prefix):
    marker = prefix / "share/woqs-groups.rev"
    library = prefix / "lib/libwolfssl.so"
    if not (marker.is_file() and library.is_file() and
            marker.read_text().split() == [GROUPS_REVISION, digest(library)]):
        raise RuntimeError("Missing or stale wolfssl-oqs-groups build. "
                           "Run scripts/install_wolfssl.sh --experimental-oqs")


def server_command(a, work):
    if a.coap:
        # libcoap binds DTLS on base port + 1.
        port = a.port - int(a.sec_mode != "nosec")
        cmd = [ROOT / "libcoap/build/bin/coap-server", "-A", a.host, "-p", str(port)]
        if a.pki:
            cmd += ["-c", a.cert, "-j", a.key]
            cmd += ["-C", a.ca] if a.client_auth == "yes" else ["-n"]
        elif a.sec_mode == "psk":
            cmd += ["-k", a.psk]
        return cmd

    # Select the 1.2 executable explicitly. The 2.0 gateway has a different wire format.
    env["MQTTSN_BROKER_WAKEUP"] = a.gateway_wakeup
    env["MQTTSN_DTLS_BIND"] = socket.gethostbyname(a.host)
    env.pop("MQTTSN_DTLS_GROUPS", None)
    if a.backend == "oqs-experimental":
        env["MQTTSN_DTLS_GROUPS"] = ":".join(EXPERIMENTAL_KEMS)
    gateway = ROOT / "paho-mqttsn-gateway/MQTTSNGateway"
    binary = gateway / ("bin-dtls" if a.pki else "bin-udp") / "MQTT-SNGateway"
    template = HERE / "mqttsn-gateway-config"
    settings = dict(BrokerName=env.get("MQTTSN_BROKER_HOST", "127.0.0.1"),
                    BrokerPortNo=env.get("MQTTSN_BROKER_PORT", "1883"),
                    BrokerSecurePortNo=env.get("MQTTSN_BROKER_SECURE_PORT", "8883"),
                    GatewayPortNo=a.port, ClientsList=template / "clients.conf")
    with socket.create_connection((settings["BrokerName"], int(settings["BrokerPortNo"])), timeout=3):
        pass
    if a.pki:
        env["MQTTSN_DTLS_TRACE"] = "1"
        settings.update(DtlsCertsKey=a.cert, DtlsPrivKey=a.key)
    config = (template / "gateway.conf").read_text()
    for key, value in settings.items():
        config = re.sub(f"^{key}=.*", lambda m: f"{key}={value}", config, flags=re.M)
    (work / "gateway.conf").write_text(config)
    return [binary, "-f", work / "gateway.conf"]


def listening(port):
    return bool(sp.check_output(["ss", "-Hlun", "sport", "=", str(port)]).strip())


def stop(proc, sig=signal.SIGTERM, timeout=5):
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout)
        except sp.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise RuntimeError("Child did not shut down cleanly")


def perf_control(controls, command):
    ctl, ack = controls
    os.write(ctl, (command + "\n").encode())
    # perf versions can include the C string terminator in the FIFO reply.
    if not select.select([ack], [], [], 5)[0] or os.read(ack, 64).rstrip(b"\r\n\0") != b"ack":
        raise RuntimeError("Missing perf control acknowledgement")


def process_clock(pid):
    """Return a POSIX CPU clock for the whole child process, including its threads."""
    import ctypes

    clock_id = ctypes.c_int()
    getclock = getattr(ctypes.CDLL(None), "clock_getcpuclockid", None)
    if getclock is None or getclock(pid, ctypes.byref(clock_id)):
        return None
    return clock_id.value


def serve(a, work):
    env.pop("COAP_WOLFSSL_GROUPS", None)
    if a.coap and a.backend == "oqs-experimental":
        env["COAP_WOLFSSL_GROUPS"] = ":".join(EXPERIMENTAL_KEMS)
    cmd = server_command(a, work)
    binary = Path(cmd[0])
    if listening(a.port):
        raise RuntimeError(f"UDP port {a.port} already in use")
    perf = env["PERF_CMD_RPI" if a.rasp else "PERF_CMD"]
    if a.rasp and perf == "perf_5.10" and not shutil.which(perf):
        perf = "perf"
    prefix = shlex.split(env.get("BENCH_SUDO_CMD", ""))
    cycles = work / "cycles.txt"
    controls = []
    available = shutil.which(perf) and sp.run(
        prefix + [perf, "stat", "-e", "cycles", "true"],
        stdin=sp.DEVNULL, stderr=sp.DEVNULL).returncode == 0
    if available and a.managed:
        usage = sp.run([perf, "stat", "-h"], capture_output=True, text=True)
        available = "--control" in usage.stderr + usage.stdout
    if available:
        flags = []
        if a.managed:
            # FIFOs also work when a configured privilege wrapper closes extra fds.
            for name in ("control", "ack"):
                os.mkfifo(work / name, 0o600)
                controls.append(os.open(work / name, os.O_RDWR | os.O_NONBLOCK))
            flags = ["--delay=-1", "--control=fifo:control,ack"]
        cmd = prefix + [perf, "stat", *flags, "-x", ";", "-o", cycles, "-e", "cycles", "--"] + cmd
    elif a.require_perf:
        raise RuntimeError(f"CPU counters unavailable via {perf}")
    else:
        print(f"CPU counters unavailable via {perf}", file=sys.stderr)
    proc = sp.Popen(cmd, cwd=work, stdin=sp.DEVNULL, stdout=sys.stderr, start_new_session=True)
    try:
        until = time.monotonic() + float(env["TIMING_SERVER_START_REMOTE" if a.rasp else "TIMING_SERVER_START_LOCAL"])
        while not listening(a.port):
            if proc.poll() is not None or time.monotonic() >= until:
                raise RuntimeError("Server failed to bind")
            time.sleep(.05)
        if not a.managed:
            proc.wait()
            return
        print("READY", flush=True)
        marks = []
        # With perf, proc is the wrapper and its clock would measure the wrong process.
        clock = None if available else process_clock(proc.pid)
        cpu_marks = []
        for command in ("enable", "disable", "stop"):
            while not select.select([sys.stdin], [], [], .5)[0]:
                if proc.poll() is not None:
                    raise RuntimeError("Server exited during the run")
            if proc.poll() is not None or sys.stdin.readline().strip() != command:
                raise RuntimeError("Controller disconnected or sent invalid phase")
            if command != "stop":
                if controls:
                    perf_control(controls, command)
                if clock is not None:
                    cpu_marks.append(time.clock_gettime_ns(clock))
                marks.append(time.monotonic())
                print(command, flush=True)
    finally:
        for fd in controls:
            os.close(fd)
        stop(proc, signal.SIGINT, timeout=15)
    value = None
    if cycles.exists():
        for line in cycles.read_text().splitlines():
            if ";cycles" in line and line.split(";")[0].isdigit():
                value = int(line.split(";")[0])
    if not value and a.require_perf:
        raise RuntimeError("Missing performance counter")
    sha256 = digest(ROOT / ".deps/local/lib/libwolfssl.so")
    print(json.dumps({"cycles": value, "server_window_s": marks[1]-marks[0], "machine": os.uname().machine,
                      "server_cpu_ms": (cpu_marks[1]-cpu_marks[0])/1e6 if cpu_marks else None,
                      "binary": binary.name, "binary_sha256": digest(binary),
                      "groups_revision": GROUPS_REVISION if a.backend == "oqs-experimental" else None,
                      "wolfssl_sha256": sha256, "dtls_trace": tracing(sha256),
                      "adapter_sha256": digest(ROOT / ".deps/local/lib/bench_oqs.so") if a.backend == "liboqs" else None}))


@contextlib.contextmanager
def server(a, work):
    args = [f"./benchmark/{a.protocol}_benchmark_server.sh", "-sec-mode", a.sec_mode,
            "-cert-config", a.cert_config, "-client-auth", a.client_auth, "-backend", a.backend, "--managed",
            "--gateway-wakeup", a.gateway_wakeup]
    if a.require_perf:
        args.append("--require-perf")
    if a.rasp:
        args.extend(["--listen-host", a.host, "--listen-port", str(a.port)])
        path = env["RASPBERRY_PI_PATH"]
        remote = '"$HOME"/' + shlex.quote(path[2:]) if path.startswith("~/") else shlex.quote(path)
        args = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=8",
                env["RASPBERRY_PI_USER"] + "@" + a.host,
                f"cd {remote} && exec " + shlex.join(args + ["-rasp"])]
    with (work / "server.log").open("w") as log:
        proc = sp.Popen(args, cwd=ROOT, stdin=sp.PIPE, stdout=sp.PIPE, stderr=log,
                        text=True, start_new_session=True)
        result = {}
        try:
            if not select.select([proc.stdout], [], [], 25)[0] or proc.stdout.readline().strip() != "READY":
                raise RuntimeError(f"Server startup failed. See {log.name}")
            def phase(command):
                before = time.monotonic()
                print(command, file=proc.stdin, flush=True)
                if not select.select([proc.stdout], [], [], 8)[0] or proc.stdout.readline().strip() != command:
                    raise RuntimeError(f"Server failed to {command} counters. See {log.name}")
                result[command + "_roundtrip_s"] = time.monotonic() - before
            yield result, phase
            output, _ = proc.communicate("stop\n", timeout=21)
            if proc.returncode:
                raise RuntimeError(f"Server failed. See {log.name}")
            result.update(json.loads(output))
            if a.backend == "oqs-experimental" and result.get("groups_revision") != GROUPS_REVISION:
                raise RuntimeError("Server and client wolfssl-oqs-groups revisions differ")
        finally:
            if proc.poll() is None:
                proc.stdin.close()
                with contextlib.suppress(sp.TimeoutExpired):
                    proc.wait(12)
                stop(proc)


@contextlib.contextmanager
def capture(a, work):
    interface = env["BRIDGE_INTERFACE" if a.rasp else "LOCAL_CAPTURE_INTERFACE"]
    path = work / "traffic.pcapng"
    capture_filter = f"udp port {a.port} and host {a.host}"
    if not a.coap:
        # Gateway discovery advertisements share the server port. They are
        # multicast, independent of the measured unicast client exchanges.
        capture_filter += " and not dst net 224.0.0.0/4"
    cmd = ["dumpcap", "-i", interface, "-f", capture_filter, "-w", path]
    with (work / "capture.log").open("w") as log:
        proc = sp.Popen(cmd, stderr=log, start_new_session=True)
        try:
            until = time.monotonic() + 10
            while "File:" not in Path(log.name).read_text():
                if proc.poll() is not None or time.monotonic() >= until:
                    raise RuntimeError(f"Capture failed. Check dumpcap permissions and {log.name}")
                time.sleep(.03)
            yield path
            # Allow the kernel capture ring to deliver the final packets.
            time.sleep(float(env["TIMING_TSHARK_FLUSH_REMOTE" if a.rasp else "TIMING_TSHARK_FLUSH_LOCAL"]))
            if proc.poll() is not None:
                raise RuntimeError("Capture stopped early")
        finally:
            stop(proc, signal.SIGINT, timeout=10)
        dropped = re.search(r"Packets received/dropped .*?: \d+/(\d+)", Path(log.name).read_text())
        if proc.returncode or (dropped and int(dropped[1])):
            raise RuntimeError(f"Capture failed or dropped packets. See {log.name}")


@contextlib.contextmanager
def energy(work, backend, window):
    if not backend:
        yield
        return
    ready = work / "ready"
    ready.touch()
    with (work / "energy.log").open("w") as log:
        proc = sp.Popen([sys.executable, HERE / "energy_monitor.py", "--backend", backend,
                         "--start-pipe", ready, "--output", work / "energy"],
                        stdout=log, stderr=log, start_new_session=True)
        try:
            until = time.monotonic() + 45
            while ready.read_text().strip() != "READY":
                if proc.poll() is not None or time.monotonic() >= until:
                    raise RuntimeError(f"Energy startup failed. See {log.name}")
                time.sleep(.025)
            # Bracket both integration windows, including samples on either side.
            guard = .15 if backend == "fnirsi" else 1.5
            time.sleep(guard)
            yield
            time.sleep(max(guard, float(env.get("BENCH_IDLE_SETTLE", "1"))))
            window["idle_start_s"] = time.monotonic()
            time.sleep(window["batch_s"] + guard)
            if proc.poll() is not None:
                raise RuntimeError("Energy monitor stopped early")
            proc.send_signal(signal.SIGUSR1)
            if proc.wait(timeout=20) or not (work / "energy.csv").is_file():
                raise RuntimeError(f"Energy measurement failed. See {log.name}")
        finally:
            stop(proc)


def mqttsn_library(stack):
    if stack == "wolfmqtt":
        return ROOT / ".deps/local/lib/libwolfmqtt.so"
    return ROOT / MQTTSN_CLIENTS[stack] / "build/lib/libMQTTSNPacket.so"


def client_command(a):
    if not a.coap:
        cmd = [ROOT / MQTTSN_CLIENTS[a.mqttsn_client] / "build/bin" / ("sn-" + a.role),
               "-h", a.host, "-p", str(a.port)]
        if a.role == "pub":
            cmd += ["-q", str(a.qos)]
        return cmd + (["-t", "-A", a.ca] if a.pki else [])
    cmd = [ROOT / "libcoap/build/bin/coap-client", "-V", "6", "-w"]
    if a.pki:
        cmd += ["-C", a.ca]
        if a.client_auth == "yes":
            cmd += ["-c", a.cert, "-j", a.key]
    elif a.sec_mode == "psk":
        cmd += ["-u", "uc3m", "-k", a.psk]
    return cmd


def clients(a, work):
    cmd = client_command(a)
    updates = []
    timeout = env.get("MQTTSN_CLIENT_TIMEOUT", "120s")
    if a.coap:
        timeout = str(120 + (a.s or 0) + int(a.r.partition("?")[2] or 0))
        host = f"[{a.host}]" if ":" in a.host else a.host
        scheme = "coap" if a.sec_mode == "nosec" else "coaps"
        url = f"{scheme}://{host}:{a.port}/{a.r}"
        if a.s and a.r == "example_data":
            updates = observe_trace(env.get("BENCH_TRACE_SEED", "0"), a.s)
            (work / "observe.json").write_text(json.dumps(updates, indent=2))
            put = cmd + ["-m", "put"]
        if a.confirm == "non":
            cmd.append("-N")
        cmd += ["-m", "get"] + (["-s", str(a.s)] if a.s else []) + [url]
    a.deadline = env.get("BENCH_DEADLINE") or timeout
    cmd = ["timeout", "-k", "5s", a.deadline] + cmd
    # Distinct client IDs prevent concurrent MQTT-SN sessions ejecting each other.
    def command(index):
        args = [HERE / "client.sh", str(index)] + cmd
        return args if a.coap else args + ["-i", f"bench-{os.getpid()}-{index}"]

    jobs = []
    excluded = set()
    with (work / "launcher.log").open("w") as log:
        def launch(args):
            proc = sp.Popen(args, stdout=log, stderr=log, start_new_session=True)
            jobs.append(proc)
            return proc

        try:
            start = time.monotonic()
            if a.parallelization == "parallel":
                template = command("{}")
                launch(["parallel", "--will-cite", "-q", "-j", str(a.n)] + template
                       + [":::"] + list(map(str, range(a.n))))
            else:
                for i in range(a.n):
                    proc = launch(command(i))
                    if not a.parallelization:
                        if proc.wait():
                            raise RuntimeError(f"Client {i} failed. See {log.name}")
                        if i + 1 < a.n:
                            gap = float(env["TIMING_CLIENT_POLL"])
                            if gap > 0:
                                time.sleep(gap)
            for update in updates:
                time.sleep(max(0, start + update["offset_s"] - time.monotonic()))
                update["actual_s"] = time.monotonic() - start
                # Auxiliary PUTs have their own timing and source port.
                family = socket.AF_INET6 if ":" in a.host else socket.AF_INET
                with socket.socket(family, socket.SOCK_DGRAM) as sock:
                    sock.bind(("", 0))
                    port = sock.getsockname()[1]
                excluded.add(port)
                payload = update["payload"]
                with (work / "put.log").open("a") as put_log:
                    if sp.run(put + ["-p", str(port), "-e", payload, url], timeout=30,
                              stdout=put_log, stderr=put_log, env=dict(env, BENCH_DATA_DIR=str(work / "put"), BENCH_MESSAGES="1")).returncode:
                        raise RuntimeError("Observer update failed")
            for job in jobs:
                if job.wait():
                    raise RuntimeError(f"Client exited with {job.returncode}. See {log.name}")
        finally:
            for job in jobs:
                stop(job)
    if updates:
        (work / "observe.json").write_text(json.dumps(updates, indent=2))
    return excluded


def network(path, port, excluded):
    flows, _ = traffic(path, port, excluded)
    if not flows or any(not row[0] or not row[2] for row in flows.values()):
        raise RuntimeError("Missing or one-way traffic")
    return flows


def result_name(a, group):
    stem = "udp" + ("_rasp" if a.rasp else "")
    stem += "_conv_stats" if a.coap else "_mqttsn_stats"
    if a.pki:
        stem += f"_{group}_{a.cert_config}"
    stem += f"_n{a.n}"
    if a.s:
        stem += f"_s{a.s}"
    if a.parallelization:
        stem += "_" + a.parallelization
    stem += "_" + a.sec_mode
    if a.pki and a.client_auth == "yes":
        stem += "_client-auth"
    if a.coap:
        scenario = ("A" if a.confirm == "con" else "C") if a.r == "time" else "B"
        if a.r == "example_data":
            stem += "_example_data"
        return stem + "_scenario" + scenario
    return stem + "_" + a.role


def verify(a, work, group, client=None, *, per_client=False):
    if client is None:
        client = (work / "client.log").read_text(errors="replace")
    n = 1 if per_client else a.n
    matches = re.findall(r"Negotiated (\S+) group (\S+)", client)
    expected = re.sub(r"^P-(\d+)$", r"SECP\1R1", group)
    if a.sec_mode == "nosec":
        return None
    if len(matches) != n or len(set(matches)) != 1 or matches[0][0] != "DTLSv1.3":
        raise RuntimeError(f"Expected {n} consistent DTLS 1.3 negotiations, got {matches}")
    if a.pki and matches[0][1] != expected:
        raise RuntimeError(f"Requested {group}, negotiated {matches[0][1]}")
    endpoints = [("client", client)]
    if not per_client:
        server_log = (work / "server.log").read_text(errors="replace")
        endpoints.append(("server", server_log))
        if a.protocol == "mqttsn":
            accepted = re.findall(r"DTLS accepted version=(\S+) group=(\S+)", server_log)
            # A failed workflow can still have completed its handshake.
            if len(accepted) < n or set(accepted) != set(matches):
                raise RuntimeError(f"Expected at least {n} gateway negotiations for {expected}, got {accepted}")
    if a.backend != "liboqs" and any("wolfssl-oqs-callback " in log for _, log in endpoints):
        raise RuntimeError(f"Unexpected ML-KEM callback in {a.backend} run")
    if a.backend == "native":
        if any(re.search(r"liboqs (keygen|encaps|decaps) ", log) for _, log in endpoints):
            raise RuntimeError("Unexpected liboqs operations in native run")
        return matches[0][1]

    if a.backend == "oqs-experimental":
        if group not in EXPERIMENTAL_KEMS:
            raise RuntimeError(f"No experimental group mapping for {group}")
        kem = EXPERIMENTAL_KEMS[group]
    else:
        # Hybrid group names include the classical component. The callback
        # logs only the KEM, e.g. X25519MLKEM768 uses ML-KEM-768.
        size = re.search(r"ML_?KEM_?(512|768|1024)$", group)
        if not size:
            raise RuntimeError(f"No liboqs ML-KEM mapping for {group}")
        kem = f"ML-KEM-{size[1]}"
    operations = [(client, "keygen"), (client, "decaps")]
    if not per_client:
        operations.append((server_log, "encaps"))
    for log, operation in operations:
        observed = re.findall(rf"liboqs {operation} (\S+)", log)
        if len(observed) < n or set(observed) != {kem}:
            raise RuntimeError(f"Expected at least {n} liboqs {operation} operations "
                               f"using {kem}, saw {len(observed)} with {set(observed)}")
    if a.backend == "liboqs":
        for side, log in endpoints:
            revisions = set(re.findall(r"wolfssl-oqs-callback (\S+)", log))
            if revisions != {WOQS_REVISION}:
                raise RuntimeError(f"Expected wolfssl-oqs-callback {WOQS_REVISION} on {side}. "
                                   "Rebuild with scripts/install_liboqs_for_wolfssl.sh")
    return matches[0][1]


def run(a):
    if a.s and not a.parallelization:
        a.parallelization = "background"
    group = env.get("BENCH_GROUP")
    if group is None and (ROOT / "algorithm.txt").exists():
        group = (ROOT / "algorithm.txt").read_text().partition("\n")[0].strip()
    default = "HQC_1" if a.backend == "oqs-experimental" else "ML_KEM_768"
    group = group if a.pki and group and group != "N/A" else (default if a.pki else "")
    if (group in EXPERIMENTAL_KEMS) != (a.backend == "oqs-experimental"):
        raise ValueError("Experimental groups require -backend oqs-experimental and vice versa")
    if (group and not re.fullmatch(r"[a-zA-Z0-9_-]+", group)) or (
            a.backend == "liboqs" and "MLKEM" not in group.replace("_", "")):
        raise ValueError("Invalid group for selected backend")
    env["COAP_WOLFSSL_GROUPS"] = env["MQTT_WOLFSSL_GROUPS"] = group
    dest = Path(env.get("BENCH_DATA_DIR", HERE / "data/current")).resolve()
    name = result_name(a, group)
    attempts = dest / "attempts" / name
    attempts.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=attempts))
    if a.s and a.r == "example_data":
        (work / "put").mkdir()
    for i in range(a.n):
        (work / "clients" / str(i)).mkdir(parents=True)
    env["BENCH_DATA_DIR"] = str(work)
    monitor = None
    if env.get("MEASURE_ENERGY") == "true":
        monitor = "fnirsi" if a.rasp else env["ENERGY_MONITOR_TYPE"]
        if monitor not in ("fnirsi", "codecarbon"):
            raise ValueError("Choose fnirsi or codecarbon for -energy")
    print(f"Attempt files in {work}", flush=True)
    window = {}
    with server(a, work) as (metadata, phase), capture(a, work) as path, energy(work, monitor, window):
        phase("enable")
        window["start_epoch"] = time.time()
        window["start_s"] = time.monotonic()
        excluded = clients(a, work)
        window["batch_s"] = time.monotonic() - window["start_s"]
        window["stop_epoch"] = time.time()
        phase("disable")
    if abs(window["stop_epoch"]-window["start_epoch"]-window["batch_s"]) > .01:
        raise RuntimeError("Capture clock changed during batch")
    if not a.coap and f"Broker wakeup {a.gateway_wakeup}" not in (work / "server.log").read_text(errors="replace"):
        raise RuntimeError("Missing gateway wakeup marker. Rebuild gateway")
    metadata.update(group=group, backend=a.backend, energy=monitor, window=window,
                    mqttsn_client=a.mqttsn_client, mqttsn_version=None if a.coap else "1.2",
                    mqttsn_retry_ms=None if a.coap else a.mqttsn_retry_ms,
                    mqttsn_library_sha256=None if a.coap else digest(mqttsn_library(a.mqttsn_client)),
                    gateway_wakeup=None if a.coap else a.gateway_wakeup,
                    host=a.host, messages=a.messages, qos=a.qos, deadline=a.deadline,
                    callback_revision=WOQS_REVISION if a.backend == "liboqs" else None,
                    client_sha256=digest(client_command(a)[0]),
                    client_wolfssl_sha256=digest(ROOT / ".deps/local/lib/libwolfssl.so"),
                    client_adapter_sha256=digest(ROOT / ".deps/local/lib/bench_oqs.so") if a.backend == "liboqs" else None,
                    resource=a.r if a.coap else a.role, certificate=a.cert_config if a.pki else None,
                    attempt=work.name, name=name)
    if monitor:
        from energy.windows import summarize
        try:
            window.update(summarize(work, monitor, window))
        except ValueError as exc:
            window["energy_error"] = str(exc)
            print(f"Warning: energy omitted. {exc}", file=sys.stderr)
    if metadata["dtls_trace"] != tracing(metadata["client_wolfssl_sha256"]):
        raise RuntimeError("Client and server DTLS tracing must match")
    trace = metadata["dtls_trace"] and a.sec_mode != "nosec"
    if trace:
        counts = record_counts((work / "server.log").read_text(errors="replace"))
        metadata.update({"server_" + k: v for k, v in counts.items()})
    raw, wire = traffic(path, a.port, excluded, a.sec_mode != "nosec", window)
    flows, rows, logs = {}, [], []
    negotiated = None
    for i in range(a.n):
        folder = work / "clients" / str(i)
        log = (folder / "client.log").read_text(errors="replace")
        logs.append(log)
        row = client_result(folder, a.sec_mode != "nosec", a.messages)
        if trace:
            row.update(record_counts(log))
            if row["success"] and not row["initial_records"]:
                raise RuntimeError("Missing client DTLS record trace")
        port = row["port"]
        if port in flows:
            raise ValueError(f"Reused port {port}, cannot attribute traffic")
        if port is not None:
            flows[port] = raw.get(port, [0]*4)
            tx, tb, rx, rb = flows[port]
            row.update(sent_frames=tx, received_frames=rx, frame_bytes=tb+rb, **wire.get(port, {}))
        if row["success"]:
            if not port or not tx or not rx:
                raise RuntimeError(f"Missing traffic for successful client {i}")
            negotiated = verify(a, work, group, log, per_client=True)
        rows.append(row)
    if raw.keys() - flows.keys():
        raise ValueError("Unattributed UDP traffic in capture")
    (work / "client.log").write_text("\n".join(logs))
    metadata.update(clients=rows, negotiated=negotiated,
                    flows=[v + [v[0]+v[2], v[1]+v[3]] for v in flows.values()])
    completed = [log for log, row in zip(logs, rows) if row["success"]]
    if completed:
        verify(argparse.Namespace(**dict(vars(a), n=len(completed))), work, group, "\n".join(completed))
    if trace:
        if any(r["success"] for r in rows) and not metadata["server_initial_records"]:
            raise RuntimeError("Missing server DTLS record trace")
        for key in ("initial_records", "retransmitted_records"):
            metadata["client_" + key] = sum(r[key] for r in rows)
    ledger = dest / env.get("BENCH_OUTCOME", name + ".outcome.json")
    ledger.write_text(json.dumps(metadata, indent=2) + "\n")
    if not all(r["success"] for r in rows):
        print(f"Partial or failed batch. Outcomes retained in {ledger}", file=sys.stderr)
        sys.exit(2)
    (work / "time_output.txt").write_text("".join(
        (work / "clients" / str(i) / "time_output.txt").read_text() for i in range(a.n)))
    stats = work / (name + ".txt")
    with stats.open("w") as out:
        for port, (tx, tb, rx, rb) in flows.items():
            print(f"client:{port} <-> server:{a.port} {tx} {tb} bytes {rx} {rb} bytes {tx+rx} {tb+rb} bytes", file=out)
    args = [sys.executable, HERE / "bench-data-manager.py", "process", "--time-file",
            work / "time_output.txt", "--stats-file", stats, "--clients", str(a.n),
            "--output-file", work / "result.csv"]
    if metadata["cycles"]:
        (work / "cycles.txt").write_text(str(metadata["cycles"]))
        args += ["--cycles-file", work / "cycles.txt"]
    else:
        print("Warning: server cycles unavailable", file=sys.stderr)
    if "gross_j" in window:
        args += ["--energy-file", work / "energy.csv"]
    sp.run(args, check=True)
    (dest / (name + ".json")).write_text(json.dumps(metadata, indent=2) + "\n")
    if "gross_j" in window:
        (dest / "energy-data").mkdir(exist_ok=True)
        for suffix in [".csv", "_raw.csv"]:
            shutil.copyfile(work / ("energy" + suffix), dest / "energy-data" / ("energy" + name[3:] + suffix))
    (work / "result.csv").replace(dest / (name + ".csv"))
    if env.get("BENCH_KEEP_PCAP") != "true":
        path.unlink()
    print(f"Saved {name}.csv")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    args = options()
    if args.side == "server":
        with tempfile.TemporaryDirectory() as tmp:
            serve(args, Path(tmp))
    else:
        run(args)
