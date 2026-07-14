#!/usr/bin/env python3
import subprocess
import argparse
import sys
import time
from pathlib import Path

# Parameter Space
MESH_SIZES = [0.3, 0.2, 0.15, 0.1]
ORDERS = [1, 2]
THREADS = [8, 12, 16, 20, 25, 32]

def run_study(lengths, output_dir, runner_script):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Check if runner exists
    runner_path = Path(runner_script)
    if not runner_path.exists():
        # Try relative to project root
        runner_path = Path.cwd() / runner_script
        if not runner_path.exists():
             print(f"Error: Runner script not found: {runner_script}")
             return

    study_start = time.time()
    total_combinations = len(lengths) * len(ORDERS) * len(MESH_SIZES) * len(THREADS)
    current = 0
    
    print(f"=== Starting Benchmark Study ===")
    print(f"Runner:  {runner_script}")
    print(f"Lengths: {lengths}")
    print(f"Orders:  {ORDERS}")
    print(f"Meshes:  {MESH_SIZES}")
    print(f"Threads: {THREADS}")
    print(f"Total Runs: {total_combinations}")
    print(f"===============================\n")

    for l in lengths:
        for p in ORDERS:
            for h in MESH_SIZES:
                for t in THREADS:
                    current += 1
                    
                    # Construct filename for this specific run
                    out_file = output_path / f"bench_h{h}_p{p}_t{t}_l{l}.json"
                    
                    if out_file.exists():
                        print(f"[{current}/{total_combinations}] SKIPPING: L={l}, p={p}, h={h}, t={t} (File exists)")
                        continue

                    cmd = [
                        sys.executable, str(runner_path),
                        "--mesh_size", str(h),
                        "--order", str(p),
                        "--threads", str(t),
                        "--length", str(l),
                        "--output", str(out_file)
                    ]
                    
                    print(f"[{current}/{total_combinations}] RUNNING: L={l}, p={p}, h={h}, t={t}")
                    start_run = time.time()
                    
                    try:
                        # We use check=True to stop if a run crashes, 
                        # but you might want to continue instead.
                        subprocess.run(cmd, check=True)
                        duration = time.time() - start_run
                        print(f"   Done in {duration:.2f}s. Saved to {out_file.name}")
                    except subprocess.CalledProcessError as e:
                        print(f"   !!! FAILED: L={l}, p={p}, h={h}, t={t}")
                        print(f"   Error: {e}")
                    except KeyboardInterrupt:
                        print("\nStudy interrupted by user.")
                        return

    study_duration = time.time() - study_start
    print(f"\n=== Study Complete ===")
    print(f"Total Wall Time: {study_duration/60:.2f} minutes")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Study Orchestrator")
    parser.add_argument("--lengths", nargs="+", type=float, required=True, 
                        help="List of lengths to process (e.g. 1.0 2.0)")
    # Removed --threads argument since it's now a hardcoded list loop
    parser.add_argument("--output_dir", type=str, default="benchmarks/data", 
                        help="Directory to save JSON results")
    parser.add_argument("--runner", type=str, default="benchmarks/bench_runner.py",
                        help="Path to runner script")
    
    args = parser.parse_args()
    
    # Ensure we are in the project root
    script_dir = Path(__file__).parent.parent
    import os
    os.chdir(script_dir)
    
    run_study(args.lengths, args.output_dir, args.runner)
