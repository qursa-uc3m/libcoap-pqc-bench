# Measuring energy with an FNIRSI USB meter

For Raspberry Pi runs, put the meter **in the Pi's power path** and read it from the **controller** that runs the clients. The meter records the entire Pi's supply, including idle power, the OS and any broker on that Pi. One run produces one energy observation for the whole client batch.

| Run mode | Default source | What it covers |
|---|---|---|
| `-rasp -energy` | FNIRSI | Pi supply during the batch |
| Local `-energy` | CodeCarbon | Controller estimate, including local client and server processes |
| Neither energy flag nor environment override | Disabled | No energy samples |

Keep estimates and metered observations in separate datasets. Run all commands below from the repository root on the controller.

## 1. Connect the meter

1. Connect the Pi's power supply to the meter input and its output to the Pi. Check the input/output markings for your model. Keep the same supply and cables across runs.
2. Connect the meter's USB data interface to the controller with a data-capable cable. Ensure the Pi has no other power source bypassing the meter.
3. Connect only one supported meter. The [FNIRSI backend](fnirsi_backend.py) opens the first matching HID device.

| Model recognized by the backend | USB vendor ID | USB product ID |
|---|---|---|
| FNB58 | `2e3c` | `5558` |
| FNB48S | `2e3c` | `0049` |
| FNB48 | `0483` | `003a` |
| C1 | `0483` | `003b` |

## 2. Prepare the controller

Use Python 3.10 or later. Skip environment creation if you already completed the [project setup](../../README.md#quick-start-on-linux).

```bash
python3 -m venv .bench-env
source .bench-env/bin/activate
python -m pip install -r benchmark/requirements.txt
python -c 'import hid, crc, numpy, pandas'
python benchmark/energy_monitor.py --list-devices
```

The Python package `hidapi` provides the `hid` import. The standalone monitor defaults to FNIRSI. Look for your meter's vendor and product IDs. On Linux, `lsusb` (from `usbutils`) can also confirm that the USB device is present.

## 3. Configure Linux access once

If the five-second test below works as your normal user, skip this step. For a local desktop session, use a device-specific udev rule. The following example assumes you verified an FNB58 with `lsusb -d 2e3c:5558`.

```bash
sudoedit /etc/udev/rules.d/70-fnirsi.rules
```

Add the line below, substituting both IDs from the table for other models.

```text
SUBSYSTEM=="hidraw", ATTRS{idVendor}=="2e3c", ATTRS{idProduct}=="5558", TAG+="uaccess"
```

```bash
sudo udevadm control --reload-rules
```

Reconnect the meter's **data cable** to the controller. Leave the Pi's supply connected. For an SSH-only controller or a service account, arrange access to the matching device with a dedicated group and mode `0660` if the active-session rule does not apply. Avoid granting access to every HID device.

## 4. Verify live samples before benchmarking

```bash
python benchmark/energy_monitor.py --identify
out=$(mktemp -d)
echo "Writing meter test to $out"
python benchmark/energy_monitor.py --backend fnirsi --duration 5 --output "$out/meter"
head -n 5 "$out/meter_raw.csv"
cat "$out/meter.csv"
```

For an FNB58, identification prints `Found FNB58 USB power meter`. Identification checks enumeration only. The timed test must also open the device, collect samples and exit successfully. With the Pi powered, check for plausible voltage and current, increasing cumulative energy and readings consistent with the meter display.

- `meter_raw.csv` is comma-separated. It records sample number, timestamp, elapsed seconds, voltage (V), current (A), power (W), smoothed temperature (°C) and cumulative energy (W·s, equivalent to joules).
- `meter.csv` is semicolon-separated. The first row after the dashed separator contains peak voltage and current, mean power, final smoothed temperature, maximum power and total energy (Wh). Compare the last raw energy value divided by 3,600 with the total in Wh.
- The decoder assumes 100 samples/s and four samples per packet. Expect roughly 500 samples in five seconds. A large shortfall warrants investigation before collecting a dataset. The integration uses a fixed 10 ms per sample, so gaps can undercount energy.

## 5. Measure a benchmark

Complete the [Raspberry Pi setup](../../README.md#raspberry-pi) first. Stop any standalone monitor before starting the suite. This example runs three batches of 100 sequential CoAP clients. Adjust the batch size after a pilot.

```bash
./benchmark/run_benchmarks.sh -protocol coap -rasp -energy -n 100 \
  -security pki -scenarios A -groups ML_KEM_768 -signatures ML_DSA_65 \
  -iterations 3 -report -y
```

The same flags work with `-protocol mqttsn -scenarios pub -qos 1` and a running broker. The controller starts a continuous trace before launching clients. It records the active window on its monotonic clock, waits for settling and acquires an equally long idle reference with the server running. The default settling gap is at least one second. Increase `BENCH_IDLE_SETTLE` if residual traffic or thermal recovery warrants it.

The [window integrator](windows.py) clips observed intervals to each window. FNIRSI sample times are reconstructed from receipt time and the assumed 100 Hz cadence. CodeCarbon uses differences of cumulative estimates. The suite withholds energy for active windows below one second for FNIRSI or ten seconds for CodeCarbon, missing coverage, nonmonotonic samples or gaps exceeding three nominal intervals. These are quality gates. Use substantially longer batches and inspect traces before publication.

Raw traces and acquisition logs stay in `iter_<N>/attempts/<run>/<attempt>/`. The active summary and raw trace for valid complete runs also appear in `energy-data/`. In the report, `batches.csv` gives gross, idle and incremental joules. Inspect `energy_error` if present. `reliability.csv` divides summed gross and incremental energy by completed operations, including the cost of failed attempts. Zero successes or missing energy leave this ratio blank. Use repeated independent batches to assess uncertainty. Keep standalone acquisition totals separate from active batch energy.

## Standalone options and troubleshooting

| Option | Use |
|---|---|
| `--backend fnirsi` or `--backend codecarbon` | Select the source explicitly. Use `--backend codecarbon --identify` for local availability checks. |
| `--list-devices`, `--identify` | List HID devices or identify the first supported meter. |
| `--duration 30`, `--output PATH` | Measure for 30 seconds and supply a filename prefix without an extension. Omit duration to run until Ctrl+C. |
| `--verbose`, `--retry 5` | Enable diagnostics or increase device open attempts from three to five. |
| `--crc` | Enable packet checksum verification. Check the sample count again. |
| `--alpha 0.9` | Set temperature smoothing. This does not smooth power readings. |
| `--force-reset` | Attempt a USB reset before opening the meter. This can request elevated access. Use only outside a run. |
| `--merge ENERGY.csv --benchmark RESULT.csv` | Manually merge a matching summary into a single run CSV **in place**. Work on a copy. |

- **No device listed** — check the cable, data port and USB IDs. Verify the controller can see the meter outside any VM or container.
- **Identified but cannot open** — close other readers, check the permissions on the matching `/dev/hidraw*` node and reconnect the data cable after reloading the rule. Retry the timed test as the benchmark user.
- **Empty or intermittent readings** — verify the Pi is drawing power through the meter. Check for USB disconnects and repeat the standalone test with `--verbose`. The backend fails if it records no samples or reaches five consecutive read or decoding errors.

See `python benchmark/energy_monitor.py --help` for the full interface, including synchronization options used by the runner.
