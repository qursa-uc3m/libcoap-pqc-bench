# Energy monitoring

Enable energy monitoring with `-energy`. The controller starts the monitor before launching clients and requests a final reading after the last client exits. Energy is one observation per run. It includes scheduling and sampling overhead.

- Local development uses CodeCarbon for a whole-machine estimate. Hardware support and sampling intervals affect accuracy, particularly for very short sessions.
- With `-rasp -energy`, the controller reads an FNIRSI USB meter measuring the Pi's supply. Confirm that the meter is visible and reporting valid samples before collecting results.

Use the controller environment (Python 3.10+). Run the remaining examples from `benchmark/` after activating the environment.

```bash
source .bench-env/bin/activate
cd benchmark
python energy_monitor.py --backend codecarbon --duration 30 --output ./test
python energy_monitor.py --backend fnirsi --duration 30 --output ./meter
```

## FNIRSI USB power meter setup

Install `benchmark/requirements.txt` on the controller. Check access to the meter's HID device with your local administrator. On Linux a device-specific udev rule can grant access to the active user. For an FNB58, verify the USB identifiers before installing a rule such as the following in `/etc/udev/rules.d/70-fnirsi.rules`.

```text
SUBSYSTEM=="hidraw", ATTRS{idVendor}=="2e3c", ATTRS{idProduct}=="5558", TAG+="uaccess"
```

Reload udev rules and reconnect the meter.

## Verifying the Setup

### 1. Check Device Detection

First, verify that your power meter is properly detected:

```bash
python energy_monitor.py --list-devices
```

You should see your FNB58 meter listed with VID/PID `2e3c:5558` and possibly its manufacturer and product name.

For a simpler check:

```bash
python energy_monitor.py --identify
```

This should display "Found FNB58 USB power meter" if the device is connected properly.

## Using the Script

### Basic Usage

Here are some common usage scenarios:

#### 1. Short Measurement Test (5 seconds)

```bash
# Create directory for results
mkdir -p ./bench-tests

# Run a 5-second test
python energy_monitor.py --duration 5 --output ./bench-tests/TEST1
```

This will create:
- `./bench-tests/TEST1_raw.csv` (detailed measurements)
- `./bench-tests/TEST1.csv` (summary data)

#### 2. Run with Verbose Output

```bash
python energy_monitor.py --duration 10 --verbose --output ./bench-tests/TEST2
```

#### 3. Continuous Monitoring (until Ctrl+C)

```bash
python energy_monitor.py --verbose --output ./bench-tests/continuous_test
```

See `python energy_monitor.py --help` for options.

### Integrating with Benchmark Tests

To merge energy data with benchmark results:

```bash
python energy_monitor.py --merge ./bench-tests/TEST1.csv --benchmark ./bench-data/benchmark_results.csv
```

This will add energy-related columns (Power, Max Power, Energy) to the benchmark results file.

## Understanding the Output

The script generates two main files:

1. **Raw Data File** (`TEST1_raw.csv`):
   - Sample count
   - Timestamp
   - Elapsed time
   - Voltage (V)
   - Current (A)
   - Power (W)
   - Temperature (°C)
   - Energy (Ws)

2. **Summary File** (`TEST1.csv`):
   - Timestamp
   - Voltage
   - Current
   - Power
   - Temperature
   - Power (W)
   - Max Power (W)
   - Energy (Wh)
   - Standard deviations

The summary file is formatted with semicolon delimiters for compatibility with the benchmarking system.

## Troubleshooting

1. **Permission errors**: 
   - Ensure the udev rules are set up correctly
   - Reconnect the device after setting up the rules
   - Check that your user has proper permissions

2. **Device not found**:
   - Check if the meter appears in `--list-devices` output
   - Ensure the device is properly powered and connected
   - Try a different USB port

3. **Connection fails after multiple attempts**:
   - Try using the `--force-reset` option to reset the USB device
   - Increase the retry attempts using `--retry 5`
   - Physically disconnect and reconnect the device

4. **Inconsistent readings**:
   - Ensure nothing else is using the device
   - Check your USB cables for damage
   - Try enabling CRC checks with the `--crc` option