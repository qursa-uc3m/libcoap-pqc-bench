"""Report every scheduled attempt, independently of the legacy all-success CSV."""
import json
from statistics import median

import pandas as pd

FINGERPRINT = (
    "binary_sha256", "client_sha256", "wolfssl_sha256", "client_wolfssl_sha256",
    "adapter_sha256", "client_adapter_sha256", "mqttsn_library_sha256", "gateway_wakeup", "messages",
    "resource", "host", "energy", "qos", "machine", "deadline", "dtls_trace", "mqttsn_retry_ms",
)


def collect_outcomes(session, attempts, n):
    """Validate attempt records once for both the CSV and graphical reports."""
    batches, clients = [], []
    keys = ["mode", "group", "cert", "resource", "confirm", "backend"]
    identity = {}
    stack = None
    for trial in attempts.fillna("").to_dict("records"):
        folder = session / f"iter_{trial['iteration']}"
        path = folder / trial["outcome"]
        batch = dict(trial, observed=False, _fingerprint=None)
        batches.append(batch)
        if not path.is_file():
            if trial["exit_status"] == 0:
                raise ValueError(f"Missing successful outcome {path}")
            continue  # infrastructure failure, no trustworthy client denominator
        data = json.loads(path.read_text())
        rows = data["clients"]
        if (sorted(r["client"] for r in rows) != list(range(n))
                or data["group"] != trial["group"] or data["backend"] != trial["backend"]
                or (data["certificate"] or "") != trial["cert"]):
            raise ValueError(f"Invalid client set or configuration in {path}")
        fingerprint = tuple(data.get(k) for k in FINGERPRINT)
        batch["_fingerprint"] = fingerprint
        if identity.setdefault(data["name"], fingerprint) != fingerprint:
            raise ValueError(f"Mixed builds or workloads in {path}")
        implementation = {k: data.get(k) for k in ("mqttsn_client", "mqttsn_version", "mqttsn_retry_ms")}
        if stack is not None and stack != implementation:
            raise ValueError(f"Mixed MQTT-SN implementations in {session}")
        stack = implementation
        batch.update(**stack, observed=True, name=data["name"], messages=data["messages"],
                     qos=data.get("qos"), deadline=data.get("deadline"), cycles=data["cycles"], energy=data["energy"],
                     gateway_wakeup=data["gateway_wakeup"], server_window_s=data["server_window_s"],
                     enable_roundtrip_s=data["enable_roundtrip_s"],
                     disable_roundtrip_s=data["disable_roundtrip_s"], **data["window"])
        batch["dtls_trace"] = data.get("dtls_trace", False)
        for side in ("client", "server"):
            for key in ("initial_records", "retransmitted_records"):
                field = side + "_" + key
                batch[field] = data.get(field)
        batch["operations"] = sum(r["operations"] for r in rows)
        batch["successes"] = sum(r["success"] for r in rows)
        if trial["exit_status"] == 0 and batch["successes"] != n:
            raise ValueError(f"Incomplete successful batch {path}")
        for row in rows:
            clients.append({**trial, **stack, "name": data["name"], "batch_status": trial["exit_status"],
                            **{k: v for k, v in row.items() if k != "events_ns"}})
    records = []
    for config, frame in pd.DataFrame(batches).groupby(keys, dropna=False):
        runs = set(frame.run)
        first = [c for c in clients if c["run"] in runs and c["attempt"] == 1]
        launched = [c for c in first if c["handshake_started"]]
        record = dict(zip(keys, config))
        if stack:
            record.update(stack)
        successes = sum(c["success"] for c in first)
        record.update(planned_batches=len(runs), retries=len(frame)-len(runs),
                      first_mqttsn_retries=sum(c.get("mqttsn_retries", 0) for c in first),
                      unobserved_attempts=int((~frame.observed).sum()),
                      completed_batches=int(frame.exit_status.eq(0).sum()),
                      first_clients=len(first), first_successes=successes,
                      first_success_rate=successes/len(first) if first else None,
                      first_timeouts=sum(c["timeout"] for c in first),
                      handshake_attempts=len(launched),
                      handshake_successes=sum(c["handshake_ok"] for c in launched),
                      handshake_success_rate=(sum(c["handshake_ok"] for c in launched)
                                              / len(launched) if launched else None))
        for key in ("handshake_ms", "ready_to_first_ms", "connect_ms", "workflow_ms",
                    "warm_ms", "amortized_ms", "hello_fragments", "fragmented_hello_parts",
                    "repeated_hello_fragments"):
            values = [c[key] for c in first if key in c]
            record["median_" + key] = median(values) if values else None
        # A retry is additional paid work. Include failed and zero-success
        # batches in the numerator, and never silently drop unavailable energy.
        complete = frame.observed.all()
        ops = int(frame.operations.sum()) if complete else None
        record["operations_all_attempts"] = ops
        initial = frame.loc[frame.attempt.eq(1)]
        for side in ("client", "server"):
            field = side + "_retransmitted_records"
            record["first_" + field] = (initial[field].sum()
                if field in initial and initial[field].notna().all() else None)
        for key in ("gross_j", "incremental_j"):
            record[key + "_per_operation"] = (frame[key].sum()/ops
                if ops and key in frame and frame[key].notna().all() else None)
        records.append(record)
    return (pd.DataFrame(batches),
            pd.DataFrame(clients, columns=None if clients else ["run", "attempt", "client"]),
            pd.DataFrame(records))


def write_outcomes(session, attempts, n, out):
    batches, clients, result = collect_outcomes(session, attempts, n)
    batches.drop(columns="_fingerprint").to_csv(out / "batches.csv", index=False)
    clients.to_csv(out / "clients.csv", index=False)
    result.to_csv(out / "reliability.csv", index=False)
    return result
