"""Network scenarios from dasobral, ce466c2. Delay and jitter apply per egress."""
import re
import sys

# milliseconds, jitter in milliseconds, loss percent, megabits per second
PROFILES = {"smart-factory": (20, 5, 1, 50),
            "smart-home": (5, 1, .1, 10),
            "public-transport": (50, 10, 2, 5)}


def parameters(name):
    delay, jitter, loss, rate = PROFILES[name]
    return f"delay {delay}ms {jitter}ms distribution normal loss {loss}% rate {rate}Mbit"


def detect(text):
    lines = [line for line in text.splitlines() if line.startswith("qdisc ")]
    netem = [line for line in lines if line.startswith("qdisc netem ")]
    if not netem:
        return "fiducial" if any(re.match(r"qdisc (noqueue|fq_codel) \S+ root\b", line)
                                  for line in lines) else "unknown"
    if len(netem) != 1 or " root " not in netem[0]:
        return "unknown"
    line = netem[0]
    delay = re.search(r"delay ([\d.]+)([um]?s)\s+([\d.]+)([um]?s)", line)
    loss = re.search(r"loss (?:random )?([\d.]+)%", line)
    rate = re.search(r"rate ([\d.]+)([KMG]?)bit", line, re.I)
    if not (delay and loss and rate) or re.search(r"duplicate|reorder|corrupt|slot", line):
        return "unknown"
    ms = {"us": .001, "ms": 1, "s": 1000}
    mbps = {"": 1e-6, "K": .001, "M": 1, "G": 1000}
    values = (float(delay[1])*ms[delay[2]], float(delay[3])*ms[delay[4]],
              float(loss[1]), float(rate[1])*mbps[rate[2].upper()])
    return next((k for k, v in PROFILES.items() if v == values), "unknown")


if __name__ == "__main__":
    print(parameters(sys.argv[1]) if len(sys.argv) > 1 else detect(sys.stdin.read()))
