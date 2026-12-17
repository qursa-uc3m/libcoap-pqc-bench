# Local MQTT-SN recovery pilot

The [summary](summary.csv) counts 384 launches in 192 batches. [Exchange records](exchanges.csv) include timeouts. All four conditions use the patched DTLS stack and gateway. Only the MQTT-SN application timer changes within each client stack.

| Client | Application timer | DTLS ready | Completed | Clients with resends | Total resends |
|---|---:|---:|---:|---:|---:|
| Paho | Disabled | 96 | 86 | 0 | 0 |
| Paho | 2000 ms | 96 | 96 | 8 | 8 |
| wolfMQTT | Disabled | 96 | 84 | 0 | 0 |
| wolfMQTT | 2000 ms | 96 | 96 | 12 | 13 |

Each row covers eight batches of two concurrent clients per combination of publish or subscribe and three suites. The suites were X25519 with ECDSA P-256, ML-KEM-768 with ML-DSA-65 and HQC_3 with ML-DSA-65. Each client had an eight-second process budget. Publishers requested QoS 1. Subscribers requested QoS 0 and waited for SUBACK.

Eight private Linux network namespaces each ran a broker and gateway. The public-transport profile applied 50 ms delay with 10 ms jitter, 2% random loss and a 5 Mbit/s rate to loopback, including the broker link. Task order used seed 342. Packet losses were independently realized, so the two policies did not see identical losses. This was a recovery check with energy monitoring disabled. Use the deterministic one-packet tests to attribute mechanisms. These counts cannot establish equivalence between implementations or quantify energy overhead.

The [verified ledger](verified.jsonl) records all 192 batches with their client events and build hashes. [Earlier diagnostic run](before-gateway-fix.jsonl) includes the client timer fixes and predates the gateway and late acknowledgement corrections. Keep the two ledgers separate.

Run `python3 capture/summarize.py --output /tmp/recovery-check` here to regenerate the two CSV files from the verified ledger. Use `--input before-gateway-fix.jsonl` for the diagnostic run.

The Linux pilot harness in `capture/` requires the experimental build, credentials, Mosquitto, iproute2, dumpcap and permission to create private user, network and IPC namespaces. Run `bash capture/run.sh` from this directory in a fresh checkout. The harness writes a new `raw/` tree and uses eight simultaneous workers. Run `python3 capture/summarize.py --input raw --output /tmp/new-recovery` to summarize the new run.
