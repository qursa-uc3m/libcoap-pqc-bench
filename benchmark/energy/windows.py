"""One continuous trace, two equal windows on the controller's monotonic clock."""
import csv
import math
from pathlib import Path


def integrate(samples, start, duration, backend):
    """Integrate observed sample intervals. Never fill gaps with zero power."""
    meter = backend == "fnirsi"
    cadence = .01 if meter else .5
    minimum = 1 if meter else 10
    if duration < minimum:
        raise ValueError(f"{backend} needs a sustained batch of at least {minimum}s")
    stop = start + duration
    joules = covered = peak = 0.
    count = 0
    for (t, v), (end, after) in zip(samples, samples[1:]):
        if end <= start or t >= stop:
            continue
        dt = end - t
        # The meter delivers four nominal samples at once. Allow USB jitter
        # at a packet boundary, but reject missing packets and clock reversals.
        if not 0 < dt <= 3 * cadence:
            raise ValueError("Nonmonotonic trace or missing meter interval")
        power = v if meter else (after - v) * 3_600_000 / dt
        if not math.isfinite(power) or power < 0:
            raise ValueError("Invalid power or cumulative counter reset")
        overlap = min(stop, end) - max(t, start)
        joules += power * overlap
        peak = max(peak, power)
        covered += overlap
        count += 1
    if abs(covered - duration) > 1e-5 or count < .95 * duration / cadence or joules <= 0:
        raise ValueError("Insufficient sample coverage")
    return joules, peak, count


def summarize(work, backend, window):
    path = Path(work) / "energy_raw.csv"
    field = "power_W" if backend == "fnirsi" else "energy_kwh_cumulative"
    with path.open() as f:
        samples = [(float(r["monotonic_s"]), float(r[field])) for r in csv.DictReader(f)]
    duration = window["batch_s"]
    gross, peak, active_n = integrate(samples, window["start_s"], duration, backend)
    idle, _, idle_n = integrate(samples, window["idle_start_s"], duration, backend)
    # The monitor's own summary covers acquisition, including warmup and idle.
    # Only the active window belongs in the historical batch CSV.
    path = Path(work) / "energy.csv"
    path.rename(path.with_name("acquisition.csv"))
    with path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Power (W)", "Max Power (W)", "Energy (Wh)"])
        writer.writerow([gross/duration, peak, gross/3600])
        writer.writerow(["", "", ""])
    return dict(gross_j=gross, idle_j=idle, incremental_j=gross-idle,
                active_samples=active_n, idle_samples=idle_n)
