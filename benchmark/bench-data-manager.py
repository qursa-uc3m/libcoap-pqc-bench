#!/usr/bin/env python3
"""
Unified Benchmark Data Manager

This module provides a comprehensive solution for managing benchmark data:
- Processes timing, CPU cycles, and network statistics
- Standardizes data formats
- Handles merging of different data types
- Supports data aggregation across multiple iterations
- Manages consistent file naming and organization

Usage:
  python bench-data-manager.py process [options]
  python bench-data-manager.py merge [options]
  python bench-data-manager.py aggregate [options]
"""

import os
import sys
import re
import numpy as np
import pandas as pd
import argparse
import glob
from collections import Counter
from pathlib import Path
from results import aggregate, parse_name
from typing import List, Optional

class BenchmarkConfig:
    """Represents the configuration of a benchmark test"""
    
    def __init__(self, 
                 security_mode: str = None,
                 algorithm: str = None, 
                 cert_type: str = None,
                 clients: int = None,
                 observer_time: int = None,
                 parallelization: str = None,
                 scenario: str = None,
                 rasp: bool = False,
                 client_auth: bool = False):
        self.security_mode = security_mode  # pki, psk, nosec
        self.algorithm = algorithm          # KYBER_LEVEL5, etc.
        self.cert_type = cert_type          # ML_DSA_65, RSA_2048, etc.
        self.clients = clients              # Number of clients
        self.observer_time = observer_time  # Observer time in seconds
        self.parallelization = parallelization  # background, parallel
        self.scenario = scenario            # A, B, C
        self.rasp = rasp                    # True if using Raspberry Pi
        self.client_auth = client_auth      # True if client authentication enabled
    
    @classmethod
    def from_filename(cls, filename: str) -> 'BenchmarkConfig':
        """Parse a benchmark configuration from a filename"""
        config = cls()
        if "_stats_" in filename:
            fields = parse_name(filename)
            return cls(fields["mode"], fields["group"], fields["cert"], fields["n"],
                       int(fields["seconds"] or 0), fields["parallel"], fields["scenario"],
                       bool(fields["rasp"]), bool(fields["auth"]))
        
        # Extract basic properties
        config.rasp = "_rasp_" in filename
        
        # Extract security mode
        if "_pki" in filename:
            config.security_mode = "pki"
            config.client_auth = "_client-auth" in filename
        elif "_psk" in filename:
            config.security_mode = "psk"
        elif "_nosec" in filename:
            config.security_mode = "nosec"
            
        # Extract scenario
        scenario_match = re.search(r'_scenario([A-C])', filename)
        if scenario_match:
            config.scenario = scenario_match.group(1)
        
        # Extract clients count
        clients_match = re.search(r'_n(\d+)', filename)
        if clients_match:
            config.clients = int(clients_match.group(1))
            
        # Extract observer time
        observer_match = re.search(r'_s(\d+)', filename)
        if observer_match:
            config.observer_time = int(observer_match.group(1))
            
        # Extract parallelization
        if "_background" in filename:
            config.parallelization = "background"
        elif "_parallel" in filename:
            config.parallelization = "parallel"
            
        # Groups can contain underscores, mixed case and hyphens. Split
        # on the certificate family to preserve historical Kyber names too.
        if config.security_mode == "pki":
            match = re.search(
                r'(?:stats|udp(?:_rasp)?(?:_(?:conv|mqttsn)_stats)?)_([A-Za-z0-9_-]+?)_'
                r'((?:ML_DSA|DILITHIUM|RSA|EC|FALCON)_[A-Z0-9]+)_n\d+', filename)
            if match:
                config.algorithm, config.cert_type = match.groups()

        return config
    
    def to_filename(self) -> str:
        """Generate a standardized filename from this configuration"""
        parts = []
        
        # Base prefix
        prefix = "udp_rasp" if self.rasp else "udp"
        parts.append(prefix)
        
        # Add algorithm and cert type for pki only
        if self.security_mode == "pki" and self.algorithm:
            parts.append(self.algorithm)
            
            if self.cert_type:
                parts.append(self.cert_type)
        
        # Add clients
        if self.clients:
            parts.append(f"n{self.clients}")
        
        # Add observer time and parallelization if applicable
        if self.observer_time:
            parts.append(f"s{self.observer_time}")
            if self.parallelization:
                parts.append(self.parallelization)
        
        # Add security mode and client auth
        parts.append(self.security_mode)
        if self.security_mode == "pki" and self.client_auth:
            parts.append("client-auth")
            
        # Add scenario
        if self.scenario:
            parts.append(f"scenario{self.scenario}")
            
        return "_".join(parts)
    
    def __str__(self) -> str:
        """Return a human-readable representation of the configuration"""
        parts = []
        
        if self.security_mode:
            parts.append(f"Security: {self.security_mode}")
        
        if self.algorithm:
            parts.append(f"Algorithm: {self.algorithm}")
            
        if self.cert_type:
            parts.append(f"Certificate: {self.cert_type}")
            
        if self.clients:
            parts.append(f"Clients: {self.clients}")
            
        if self.observer_time:
            parts.append(f"Observer: {self.observer_time}s")
            
        if self.parallelization:
            parts.append(f"Parallelization: {self.parallelization}")
            
        if self.scenario:
            parts.append(f"Scenario: {self.scenario}")
            
        if self.rasp:
            parts.append("Raspberry Pi")
            
        if self.client_auth:
            parts.append("Client Auth")
            
        return ", ".join(parts)


class BenchmarkData:
    """Represents the data collected from a benchmark run"""
    
    def __init__(self, config: BenchmarkConfig = None):
        self.config = config or BenchmarkConfig()
        self.raw_data = {}  # Raw data from various sources
        self.metrics = {}   # Processed metrics
        
        # Standard metrics we'll always calculate
        self.metrics['duration'] = None
        self.metrics['cpu_cycles'] = None
        
        # Network metrics
        self.metrics['frames_sent'] = None
        self.metrics['bytes_sent'] = None
        self.metrics['frames_received'] = None
        self.metrics['bytes_received'] = None
        self.metrics['total_frames'] = None
        self.metrics['total_bytes'] = None
        
        # Energy metrics (if available)
        self.metrics['power'] = None
        self.metrics['max_power'] = None
        self.metrics['energy'] = None
        
        # Statistical calculations
        self.mean_values = {}
        self.std_values = {}
        
        # NEW: Add min/max values storage
        self.min_values = {}
        self.max_values = {}
        self.mode_values = {}
        self.below_mode = {}
        self.above_mode = {}
    
    def load_time_data(self, time_file: str, config_filename: str = "") -> bool:
        """
        Load timing data from time_output.txt file.
        Enhanced with observer mode filtering support.
        """
        try:
            with open(time_file, 'r') as file:
                times = [float(line.strip()) for line in file if line.strip()]
                
                # Check if this is an observer mode experiment (pattern _s#_)
                import re
                observer_match = re.search(r'_s(\d+)_', config_filename)
                
                if observer_match:
                    # Observer mode detected - filter durations
                    observer_time = int(observer_match.group(1))
                    min_duration = observer_time * 0.9  # 90% threshold
                    
                    original_count = len(times)
                    times = [t for t in times if t >= min_duration]
                    
                    # Log filtering results
                    if len(times) != original_count:
                        removed_count = original_count - len(times)
                        print(f"Observer mode filtering: {original_count} -> {len(times)} durations "
                              f"(removed {removed_count} update noise < {min_duration:.1f}s)")
                    
                    if not times:
                        print(f"Warning: No observer durations found after filtering")
                        return False
                
                if not times or not np.isfinite(times).all() or min(times) < 0:
                    return False
                self.raw_data['times'] = times
                self.metrics['duration'] = np.mean(times)
                return True
                
        except Exception as e:
            print(f"Error reading time file {time_file}: {e}")
            return False
    
    def load_cycles_data(self, cycles_file: str) -> bool:
        """Load CPU cycles data from cycles_output.txt file"""
        try:
            with open(cycles_file, 'r') as file:
                cycles = int(file.read().strip())
                self.raw_data['cycles'] = cycles
                self.metrics['cpu_cycles'] = cycles
                return True
        except Exception as e:
            print(f"Error reading cycles file {cycles_file}: {e}")
            return False
            
    def load_network_stats(self, stats_file: str) -> bool:
        """Load network statistics from Wireshark/tshark output"""
        try:
            with open(stats_file, 'r') as file:
                lines = file.readlines()
                
                # Parse the relevant lines to extract network metrics
                data = []
                for line in lines:
                    # Skip irrelevant lines
                    if not line.strip() or "<->" not in line:
                        continue
                    
                    try:
                        # Split the line into parts
                        parts = line.strip().split()
                        
                        # Check if there are enough parts to parse
                        if len(parts) < 12:
                            print(f"Warning: Not enough parts in line: {line.strip()}")
                            continue
                        
                        # Function to convert value with unit to bytes
                        def convert_to_bytes(value_str, unit):
                            # Handle thousand separators (e.g., "2.649 bytes" → 2649)
                            if unit == "bytes" and '.' in value_str:
                                value_str = value_str.replace('.', '')  # Remove thousand separator
                            
                            # Replace commas with dots for decimal parsing (e.g., "0,0143" → 0.0143)
                            value_str = value_str.replace(',', '.')
                            
                            value = float(value_str)
                            unit = unit.strip().lower()
                            if unit == 'kb':
                                return value * 1000
                            elif unit == 'kib':
                                return value * 1024
                            elif unit == 'mb':
                                return value * 1e6
                            elif unit == 'mib':
                                return value * 1024**2
                            elif unit == 'gb':
                                return value * 1e9
                            elif unit == 'gib':
                                return value * 1024**3
                            elif unit in ('bytes', 'b'):
                                return value
                            else:
                                print(f"Warning: Unknown unit '{unit}' in line: {line.strip()}")
                                return value  # Assume bytes if unknown
                        
                        # Parse out direction (A -> B)
                        frames_out = float(parts[3].replace(',', '.'))
                        bytes_out = convert_to_bytes(parts[4], parts[5])
                        
                        # Parse in direction (B -> A)
                        frames_in = float(parts[6].replace(',', '.'))
                        bytes_in = convert_to_bytes(parts[7], parts[8])
                        
                        # Parse total
                        total_frames = float(parts[9].replace(',', '.'))
                        total_bytes = convert_to_bytes(parts[10], parts[11])
                        
                        data.append([frames_out, bytes_out, frames_in, bytes_in, total_frames, total_bytes])
                        
                    except (IndexError, ValueError, KeyError) as e:
                        print(f"Warning: Could not parse line: {line.strip()}: {e}")
                        continue
        
                if not data:
                    print(f"Warning: No valid network statistics found in {stats_file}")
                    return False
                    
                # Convert to numpy array for easier calculations
                data = np.array(data)
                if not np.isfinite(data).all() or (data < 0).any():
                    return False
                
                # Define column names for clarity
                cols = ['frames_sent', 'bytes_sent', 'frames_received', 
                        'bytes_received', 'total_frames', 'total_bytes']
                
                # Store the extracted metrics (mean values)
                for idx, key in enumerate(cols):
                    values = data[:, idx]
                    self.metrics[key] = np.mean(values)
                    
                    # NEW: Also calculate min/max for discrete metrics
                    self.min_values[key] = np.min(values)
                    self.max_values[key] = np.max(values)
                
                # Store raw data for potential further analysis
                self.raw_data['network_stats'] = data
                
                return True
        except Exception as e:
            print(f"Error processing network stats file {stats_file}: {e}")
            return False
    
    def load_energy_data(self, energy_file: str) -> bool:
        """Load energy measurements if available"""
        try:
            # Check if the file exists
            if not os.path.exists(energy_file):
                print(f"Energy file {energy_file} not found")
                return False
            
            # Determine the delimiter (semicolon or comma)
            with open(energy_file, 'r') as f:
                first_line = f.readline().strip()
                delimiter = ';' if ';' in first_line else ','
            
            # Read the energy data
            df = pd.read_csv(energy_file, delimiter=delimiter)
            
            # Find the relevant rows (mean and std deviation)
            # This assumes the second-to-last row contains means and the last row contains std deviations
            try:
                # Try to identify the mean row (second to last)
                mean_row_idx = len(df) - 2
                
                # Extract the energy metrics
                for metric, column in [("power", "Power (W)"), ("max_power", "Max Power (W)"),
                                       ("energy", "Energy (Wh)")]:
                    value = float(df.iloc[mean_row_idx][column])
                    if not np.isfinite(value) or value < 0:
                        return False
                    self.metrics[metric] = value

                # Store raw data
                self.raw_data['energy'] = {
                    'power': self.metrics['power'],
                    'max_power': self.metrics['max_power'],
                    'energy': self.metrics['energy']
                }
                
                return True
            except Exception as e:
                print(f"Error parsing energy values from {energy_file}: {e}")
                return False
                
        except Exception as e:
            print(f"Error reading energy file {energy_file}: {e}")
            return False
    
    def calculate_statistics(self) -> None:
        """Calculate mean, std, mode, and deviation‐counts for all metrics."""
        # copy already‐computed means
        self.mean_values = {k: v for k, v in self.metrics.items() if v is not None}

        # std dev from raw_data
        self.std_values = {}
        if 'times' in self.raw_data:
            self.std_values['duration'] = np.std(self.raw_data['times'])

        if 'network_stats' in self.raw_data:
            data = self.raw_data['network_stats']
            # std dev for each column
            cols = ['frames_sent','bytes_sent',
                    'frames_received','bytes_received',
                    'total_frames','total_bytes']
            for idx, key in enumerate(cols):
                self.std_values[key] = np.std(data[:, idx])

            # now build integer array for mode / below / above
            ints = data.astype(int)
            self.mode_values = {}
            self.below_mode = {}
            self.above_mode = {}

            for idx, key in enumerate(cols):
                vals = ints[:, idx]
                # compute mode via Counter (will pick first max if tie)
                mode_val, _ = Counter(vals).most_common(1)[0]
                self.mode_values[key] = mode_val

                # count how many < and > mode
                self.below_mode[key] = int((vals < mode_val).sum())
                self.above_mode[key] = int((vals > mode_val).sum())

    
    def save_csv(self, output_file: str) -> bool:
        """Save the benchmark data to a CSV file, now with mode & deviation‐counts."""
        try:
            # Define column headers (all possible metrics)
            columns = [
                'duration', 'cpu_cycles', 
                'frames_sent', 'bytes_sent', 'frames_received', 'bytes_received', 
                'total_frames', 'total_bytes',
                'Power (W)', 'Max Power (W)', 'Energy (Wh)'
            ]
            
            # Prepare data rows
            rows = []
            
            # Add raw data if available
            if 'times' in self.raw_data:
                for t in self.raw_data['times']:
                    row = {'duration': t}
                    rows.append(row)
            
            # Add separator row
            rows.append({col: '------------' for col in columns})
            
            # Add mean values row
            mean_row = {}
            for k, v in self.mean_values.items():
                if k in columns:
                    mean_row[k] = v
                elif k == 'power':
                    mean_row['Power (W)'] = v
                elif k == 'max_power':
                    mean_row['Max Power (W)'] = v
                elif k == 'energy':
                    mean_row['Energy (Wh)'] = v
            rows.append(mean_row)
            
            # Add standard deviation row
            std_row = {}
            for k, v in self.std_values.items():
                if k in columns:
                    std_row[k] = v
                elif k == 'power':
                    std_row['Power (W)'] = v
                elif k == 'max_power':
                    std_row['Max Power (W)'] = v
                elif k == 'energy':
                    std_row['Energy (Wh)'] = v
            rows.append(std_row)
            
            # Add mode row
            mode_row  = {c: '--' for c in columns}
            for k, v in self.mode_values.items():
                mode_row[k] = v
            rows.append(mode_row)

            #  Add below mode counts row
            below_row = {c: '--' for c in columns}
            for k, v in self.below_mode.items():
                below_row[k] = v
            rows.append(below_row)

            # Add above mode counts row
            above_row = {c: '--' for c in columns}
            for k, v in self.above_mode.items():
                above_row[k] = v
            rows.append(above_row)
            
            # NEW: Add min/max rows only for discrete metrics
            # Discrete metrics we want to track
            discrete_metrics = ['frames_sent', 'bytes_sent', 'frames_received', 'bytes_received', 
                              'total_frames', 'total_bytes']
            
            # Check if we have min/max values for any discrete metrics
            has_discrete_stats = False
            for metric in discrete_metrics:
                if metric in self.min_values:
                    has_discrete_stats = True
                    break
            
            if has_discrete_stats:
                # Add separator for clarity
                rows.append({col: '======' for col in columns})
                
                # Add min values row
                min_row = {c: '--' for c in columns}
                for k, v in self.min_values.items():
                    if k in columns and k in discrete_metrics:
                        min_row[k] = v
                rows.append(min_row)
                
                # Add max values row
                max_row = {c: '--' for c in columns}
                for k, v in self.max_values.items():
                    if k in columns and k in discrete_metrics:
                        max_row[k] = v
                rows.append(max_row)
                
                # Add range row (max - min)
                range_row = {c: '--' for c in columns}
                for k in self.min_values:
                    if k in self.max_values and k in columns and k in discrete_metrics:
                        range_row[k] = self.max_values[k] - self.min_values[k]
                rows.append(range_row)
            
            # Write to CSV
            df = pd.DataFrame(rows, columns=columns)
            df.to_csv(output_file, sep=';', index=False)
            
            print(f"Data saved to {output_file}")
            return True
        
        except Exception as e:
            print(f"Error saving data to {output_file}: {e}")
            return False


class BenchmarkDataManager:
    """Manages the processing, merging, and aggregation of benchmark data"""
    
    def __init__(self, base_dir: str = None):
        self.base_dir = base_dir or os.path.join(os.getcwd(), "raw")

    @staticmethod
    def infer_protocol(session_id: str) -> Optional[str]:
        if "_mqttsn_" in session_id:
            return "mqttsn"
        if "_coap_" in session_id:
            return "coap"
        return None

    def session_raw_dir(self, raw_dir: str, session_id: str) -> str:
        protocol = self.infer_protocol(session_id)
        candidates = []
        if protocol:
            candidates.append(os.path.join(raw_dir, protocol, session_id))
        candidates.append(os.path.join(raw_dir, session_id))
        for candidate in candidates:
            if os.path.isdir(candidate):
                return candidate
        return candidates[0]

    def session_agg_dir(self, agg_base: str, session_id: str) -> str:
        protocol = self.infer_protocol(session_id)
        if protocol:
            return os.path.join(agg_base, protocol, session_id)
        return os.path.join(agg_base, session_id)
        
    def process_benchmark(self, time_file: str = None, cycles_file: str = None,
                         stats_file: str = None, energy_file: str = None,
                         config: BenchmarkConfig = None, output_file: str = None) -> Optional[BenchmarkData]:
        """Process a single benchmark run from various input files"""
        benchmark = BenchmarkData(config)
        
        config_filename = os.path.basename(stats_file) if stats_file else ""
        
        for name, load in [(time_file, lambda f: benchmark.load_time_data(f, config_filename)),
                           (cycles_file, benchmark.load_cycles_data),
                           (stats_file, benchmark.load_network_stats),
                           (energy_file, benchmark.load_energy_data)]:
            if name and not load(name):
                return None
        if config and config.clients:
            for field in ("times", "network_stats"):
                if field in benchmark.raw_data and len(benchmark.raw_data[field]) != config.clients:
                    print(f"Expected {config.clients} {field} records")
                    return None
        benchmark.calculate_statistics()
        if output_file and not benchmark.save_csv(output_file):
            return None
        return benchmark

    def process_from_directory(self, input_dir: str = None, 
                              output_dir: str = None) -> List[BenchmarkData]:
        """Process all benchmark data in a directory"""
        input_dir = input_dir or self.base_dir
        output_dir = output_dir or input_dir
        
        # Make sure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        # Find all the raw data files
        time_file = os.path.join(input_dir, "time_output.txt")
        cycles_file = next((str(path) for path in [
            Path(input_dir) / "cycles.txt", Path(input_dir) / "cycles_output.txt"
        ] if path.is_file()), None)
        
        # Find Wireshark stats files
        stats_files = glob.glob(os.path.join(input_dir, "*.txt"))
        stats_files = [f for f in stats_files if "udp" in os.path.basename(f) and 
                  ("conv_stats" in os.path.basename(f) or "mqttsn_stats" in os.path.basename(f))]
        
        if len(stats_files) > 1:
            print("Ambiguous time_output.txt. Process each attempt separately.")
            return []
        
        results = []
        
        # Process each stats file
        for stats_file in stats_files:
            base_name = os.path.basename(stats_file)
            base_name = os.path.splitext(base_name)[0]
            
            # Parse configuration from filename
            config = BenchmarkConfig.from_filename(base_name)
            
            matching_energy = next((str(path) for path in [
                Path(input_dir) / "energy.csv", Path(input_dir) / ("energy" + base_name[3:] + ".csv")
            ] if path.is_file()), None)

            # Generate output filename
            output_file = os.path.join(output_dir, f"{base_name}.csv")
            
            # Process the benchmark
            benchmark = self.process_benchmark(
                time_file=time_file,
                cycles_file=cycles_file,
                stats_file=stats_file,
                energy_file=matching_energy,
                config=config,
                output_file=output_file
            )
            
            if benchmark:
                results.append(benchmark)
                
        return results
    
    def merge_energy_data(self, energy_file: str, benchmark_file: str) -> bool:
        from energy.base import merge_energy_data
        return merge_energy_data(energy_file, benchmark_file)

    def detect_iterations(self, session_id: str, data_dir: str = None) -> int:
        """
        Auto-detect the number of iterations for a session.
        
        Searches for iteration directories in both new format (session_id/iter_N)
        and old format (session_id-N).
        
        Args:
            session_id: The session ID to search for
            data_dir: Base directory containing iteration data
            
        Returns:
            Number of iterations found, or 0 if none found
        """
        base_data_dir = data_dir or os.path.join(os.path.dirname(__file__), "data")
        raw_dir = os.path.join(base_data_dir, "raw") if os.path.isdir(os.path.join(base_data_dir, "raw")) else base_data_dir
        
        iterations = 0
        
        # Try protocol-scoped and flat formats: raw/{protocol}/{session_id}/iter_N/ or raw/{session_id}/iter_N/
        session_dir = self.session_raw_dir(raw_dir, session_id)
        if os.path.isdir(session_dir):
            iter_dirs = glob.glob(os.path.join(session_dir, "iter_*"))
            if iter_dirs:
                # Extract iteration numbers and find max
                for iter_dir in iter_dirs:
                    try:
                        iter_num = int(os.path.basename(iter_dir).replace("iter_", ""))
                        iterations = max(iterations, iter_num)
                    except ValueError:
                        pass
                print(f"Found {iterations} iterations in new format: {session_dir}/iter_N/")
                return iterations
        
        # Fall back to old format: raw/{session_id}-N/
        old_format_dirs = glob.glob(os.path.join(raw_dir, f"{session_id}-*"))
        if old_format_dirs:
            for dir_path in old_format_dirs:
                try:
                    iter_num = int(os.path.basename(dir_path).split("-")[-1])
                    iterations = max(iterations, iter_num)
                except ValueError:
                    pass
            print(f"Found {iterations} iterations in old format: {raw_dir}/{session_id}-N/")
        
        return iterations
    
    def aggregate_iterations(self, session_id: str, iterations: int = None, 
                        data_dir: str = None, output_dir: str = None) -> bool:
        """
        Aggregate metrics across multiple iterations of the same benchmark.
        
        This improved version focuses only on the statistical data (mean and std)
        from each iteration rather than preserving raw data points.
        
        Args:
            session_id: Unique identifier for the benchmark session
            iterations: Number of iterations to aggregate (auto-detected if None)
            data_dir: Base directory containing iteration data (default: current working directory)
            output_dir: Directory for output files (default: bench-data-agg-{session_id})
            
        Returns:
            Boolean indicating success or failure
        """
        base_data_dir = data_dir or os.path.join(os.path.dirname(__file__), "data")
        
        # Auto-detect iterations if not provided
        if iterations is None:
            iterations = self.detect_iterations(session_id, base_data_dir)
            if iterations == 0:
                print(f"Error: Could not find any iterations for session {session_id}")
                return False
            print(f"Auto-detected {iterations} iterations for session {session_id}")
        
        # Determine input (raw) and output (aggregated) directories
        raw_dir = os.path.join(base_data_dir, "raw") if os.path.isdir(os.path.join(base_data_dir, "raw")) else base_data_dir
        agg_base = os.path.join(base_data_dir, "aggregated") if os.path.isdir(os.path.join(base_data_dir, "raw")) else base_data_dir
        output_dir = output_dir or self.session_agg_dir(agg_base, session_id)
        
        session = Path(self.session_raw_dir(raw_dir, session_id))
        if (session / "attempts.csv").exists():
            metadata = dict(line.split(": ", 1) for line in (session / "session_metadata.txt").read_text().splitlines()
                            if ": " in line)
            if "End Time" not in metadata or int(metadata.get("Failed runs", 1)) or int(metadata["Iterations"]) != iterations:
                print("Incomplete session. Check attempts.csv and session_metadata.txt.")
                return False
        os.makedirs(output_dir, exist_ok=True)

        # Dictionary to store files grouped by name
        all_files = {}
        iterations_found = []
        
        # Find and group files from each iteration
        # Support both new format (session_id/iter_N/) and old format (session_id-N/)
        for i in range(1, iterations + 1):
            session_dir = self.session_raw_dir(raw_dir, session_id)
            iteration_dir = os.path.join(session_dir, f"iter_{i}")
            
            # Fall back to old format: raw/{session_id}-{N}/
            if not os.path.exists(iteration_dir):
                iteration_dir = os.path.join(raw_dir, f"{session_id}-{i}")
            
            if not os.path.exists(iteration_dir):
                print(f"Warning: Iteration directory not found for iteration {i}")
                print(f"  Tried: {os.path.join(session_dir, f'iter_{i}')}")
                print(f"  Tried: {os.path.join(raw_dir, f'{session_id}-{i}')}")
                continue
            
            iterations_found.append(i)
                
            # Find all CSV result files
            csv_files = glob.glob(os.path.join(iteration_dir, "udp*.csv"))
            
            for file_path in csv_files:
                file_name = os.path.basename(file_path)
                
                # Group by file name
                if file_name not in all_files:
                    all_files[file_name] = []
                    
                all_files[file_name].append(file_path)
        
        if not all_files or len(iterations_found) != iterations:
            print("No data or missing iterations")
            return False
        for file_name, paths in all_files.items():
            if len(paths) != iterations:
                print(f"Incomplete configuration: {file_name}")
                return False
            aggregate(paths, Path(output_dir) / file_name)
        print(f"Aggregated {len(all_files)} configurations into {output_dir}")
        return True


def process_command(args):
    """Process the command-line arguments and execute the appropriate action"""
    manager = BenchmarkDataManager(args.data_dir)
    
    if args.command == 'process':
        # Process a single benchmark or all benchmarks in a directory
        if args.input_dir:
            print(f"Processing all benchmarks in {args.input_dir}")
            if not manager.process_from_directory(args.input_dir, args.output_dir):
                return 1
        else:
            # Process a single benchmark from specified files
            if not (args.time_file or args.cycles_file or args.stats_file):
                print("Error: No input files specified")
                return 1
            
            config = BenchmarkConfig(
                security_mode=args.security_mode,
                algorithm=args.algorithm,
                cert_type=args.cert_type,
                clients=args.clients,
                observer_time=args.observer_time,
                parallelization=args.parallelization,
                scenario=args.scenario,
                rasp=args.rasp,
                client_auth=args.client_auth
            )
            
            output_file = args.output_file or os.path.join(
                args.output_dir or ".", 
                f"{config.to_filename()}.csv"
            )
            
            if not manager.process_benchmark(
                time_file=args.time_file,
                cycles_file=args.cycles_file,
                stats_file=args.stats_file,
                energy_file=args.energy_file,
                config=config,
                output_file=output_file
            ):
                return 1
    
    elif args.command == 'merge':
        # Merge energy data into benchmark results
        if not args.energy_file or not args.benchmark_file:
            print("Error: Both --energy-file and --benchmark-file are required for merge command")
            return 1
        
        print(f"Merging energy data from {args.energy_file} into {args.benchmark_file}")
        if not manager.merge_energy_data(args.energy_file, args.benchmark_file):
            return 1
    
    elif args.command == 'aggregate':
        # Aggregate metrics across iterations
        if not args.session_id:
            print("Error: --session-id is required for aggregate command")
            return 1
        
        iterations_msg = f" across {args.iterations} iterations" if args.iterations else " (auto-detecting iterations)"
        print(f"Aggregating metrics for session {args.session_id}{iterations_msg}")
        if not manager.aggregate_iterations(
            session_id=args.session_id,
            iterations=args.iterations,
            data_dir=args.data_dir,
            output_dir=args.output_dir
        ):
            return 1
    
    return 0


def main():
    """Main function to parse command-line arguments and execute the program"""
    parser = argparse.ArgumentParser(
        description="Unified Benchmark Data Manager",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")
    subparsers.required = True
    
    # Common arguments for all commands
    base_parser = argparse.ArgumentParser(add_help=False)
    base_parser.add_argument("--data-dir", help="Base directory for benchmark data")
    base_parser.add_argument("--output-dir", help="Directory for output files")
    base_parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose output")
    
    # Process command
    process_parser = subparsers.add_parser(
        "process", 
        help="Process benchmark data from raw files",
        parents=[base_parser]
    )
    
    # Input options for process command
    input_group = process_parser.add_mutually_exclusive_group()
    input_group.add_argument("--input-dir", help="Directory containing input files")
    input_group.add_argument("--time-file", help="File with timing data")
    
    process_parser.add_argument("--cycles-file", help="File with CPU cycles data")
    process_parser.add_argument("--stats-file", help="File with network statistics")
    process_parser.add_argument("--energy-file", help="File with energy measurements")
    process_parser.add_argument("--output-file", help="Output file for processed data")
    
    # Configuration options for process command
    process_parser.add_argument("--security-mode", choices=["pki", "psk", "nosec"], help="Security mode")
    process_parser.add_argument("--algorithm", help="Key exchange algorithm (e.g., KYBER_LEVEL5)")
    process_parser.add_argument("--cert-type", help="Certificate type (e.g., ML_DSA_65)")
    process_parser.add_argument("--clients", type=int, help="Number of clients")
    process_parser.add_argument("--observer-time", type=int, help="Observer time in seconds")
    process_parser.add_argument("--parallelization", choices=["background", "parallel"], help="Parallelization mode")
    process_parser.add_argument("--scenario", choices=["A", "B", "C"], help="Benchmark scenario")
    process_parser.add_argument("--rasp", action="store_true", help="Using Raspberry Pi")
    process_parser.add_argument("--client-auth", action="store_true", help="Client authentication enabled")
    
    # Merge command
    merge_parser = subparsers.add_parser(
        "merge", 
        help="Merge energy data into benchmark results",
        parents=[base_parser]
    )
    merge_parser.add_argument("--energy-file", required=True, help="Energy data file")
    merge_parser.add_argument("--benchmark-file", required=True, help="Benchmark results file")
    
    # Aggregate command
    aggregate_parser = subparsers.add_parser(
        "aggregate", 
        help="Aggregate metrics across iterations",
        parents=[base_parser]
    )
    aggregate_parser.add_argument("--session-id", required=True, help="Benchmark session ID")
    aggregate_parser.add_argument("--iterations", type=int, help="Number of iterations (auto-detected if not specified)")
    
    args = parser.parse_args()
    
    return process_command(args)


if __name__ == "__main__":
    sys.exit(main())