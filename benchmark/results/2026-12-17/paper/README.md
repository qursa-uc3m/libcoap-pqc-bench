# Paper figures

**Historical preview.** The MQTT-SN measurements predate the retransmission fixes. See the [recovery pilot](../recovery/README.md) before interpreting completion or energy.

[Main figures](paper.pdf)

This local pilot used 2 clients per configuration. The workers shared one host. The sweep covers 20 key exchanges, eight certificates and seven workloads on four network profiles. Each workload has 320 PKI attempts per network. These observations cannot establish a performance ranking on constrained devices.

[01-latency-traffic](01-latency-traffic.pdf)

CoAP A and C on loopback. For each certificate we pool both workloads within each of the 20 key exchanges. Symbols and bars show the median and interquartile range of the resulting group medians. NoSec and PSK are separate controls. Traffic includes captured frames in both directions.

[02-traffic-direction](02-traffic-direction.pdf)

Traffic per CoAP A or C exchange on loopback. The first row uses X25519 and an ECDSA P-256 certificate. The middle rows vary key exchange at fixed ECDSA P-256. The lower rows vary certificate at fixed X25519. One kB is 1,000 bytes.

[03-handshake](03-handshake.pdf)

Time from DTLS start until half of all clients have reported a completed handshake. Each certificate covers 280 attempts across all seven workloads on each network. Clients with no ready event remain in the denominator. The loopback axis is logarithmic.

[04-network-timing](04-network-timing.pdf)

Open and filled symbols show median handshake and full client durations for the same successful PKI clients. CoAP A and C use confirmable and non-confirmable requests. CoAP B includes a requested one-second delay. MQTT-SN publish uses QoS 1. The profiles vary delay, jitter, loss and rate together.

[05-completion](05-completion.pdf)

Cumulative completion on the Public Transport profile. Each workload includes all key exchanges and certificates. Timeouts remain in the denominator through the eight-second deadline. Counts give completions over attempts. Each client starts a fresh session.

## Paired measurements

[Energy and CPU](energy-and-cpu.pdf)

The local CodeCarbon pilot covers CoAP A and C and both MQTT-SN implementations. CoAP B includes a one-second wait per operation and appears only in the full sweep. The CPU clock measures the server or gateway process across all threads. The energy estimate includes other host activity. Only one batch was measured per pair. [Batch values](energy.csv) include both active and idle energy.

[energy-cpu](energy-cpu.pdf)

Each line pairs two batches of 120 clients for the same workload. The horizontal axis measures CPU use by the server or gateway per client. The vertical axis gives CodeCarbon's host estimate for the entire batch after subtracting an equal interval of idle activity.

[energy-time](energy-time.pdf)

Mean client duration excludes the 90 ms gaps between the 120 sequential clients. Batch energy includes these gaps. Negative differences arise when CodeCarbon estimates higher host energy during the matched idle interval.

[cpu-time](cpu-time.pdf)

Mean client duration and server or gateway CPU use on loopback. Lines connect the two suites within a workload. Each mean covers 120 clients in one batch, with a fresh DTLS session for each client.
