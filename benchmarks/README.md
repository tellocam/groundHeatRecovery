# Ground Heat Recovery - Scaling Benchmarks

This directory contains the orchestration and measurement tools for a large-scale performance study of the coupled thermal-hydraulic Finite Element solver.

**Status:** The geometry generation has been successfully refactored to use native NGSolve/Netgen OCC (specifically `Glue()`), removing the legacy `gmsh` dependency. This resolves the symbol conflict issues on Linux clusters.

## Objective

To measure how the Newton-Pardiso solver scales in terms of **Execution Time** and **RAM Usage** as we increase:
1.  **Problem Size (DOFs):** By refining the mesh and increasing domain length.
2.  **Hardware Utilization:** By varying the number of threads.
3.  **Solver Stiffnes:** By increasing axial pipe length (more coupling).

## Architecture

### 1. The Elongated Geometry (`make_elongated_helix_mesh`)
Instead of scaling the whole box (which changes the vertical physics), we use an **axial elongation** approach:
*   The **cross-section** is fixed at 1m x 1m (preserving vertical gradients and gravity behavior).
*   The **length** ($L_{axial}$) is variable (1m, 2m, 3m).
*   The number of helix turns scales with length to maintain constant heat-exchanger density.
*   This approach ensures the physics remains stable while the number of DOFs grows linearly with length.

### 2. The Measurement Tool (`bench_runner.py`)
A standalone CLI tool that performs a single simulation run.
*   **Stationary Phase:** Calculates initial equilibrium (aligned with gravity).
*   **Transient Phase:** Runs 10 fixed time steps ($dt=0.1s$).
*   **Instrumentation:** Uses `resource.ru_maxrss` for Peak RAM and `time.time()` for granular timing (Jacobian assembly vs. Linear Solve).
*   **Output:** Generates a detailed JSON file.

### 3. The Orchestrator (`run_study.py`)
Automates the execution of the entire parameter matrix.
*   **Idempotency (Recovery):** Checks for existing JSON files. If a run is already finished, it skips it. This allows you to stop and resume the study safely.

---

## Experimental Design

### Parameter Matrix
*   **Lengths ($L$):** `[1.0, 2.0, 3.0]` meters.
*   **Mesh Sizes ($h$):** `[0.3, 0.2, 0.15, 0.1]`.
*   **FEM Orders ($p$):** `[1, 2]`.
*   **Thread Counts ($t$):** `[8, 12, 16, 20, 25, 32]`.

**Total combinations:** $3 \times 4 \times 2 \times 6 = 144$ runs.

---

## Usage Instructions

### Cluster Setup (with `uv` & `mise`)
After cloning the repository to the cluster, use `mise` and `uv` to set up the environment:

```bash
# 1. Install dependencies (creates .venv)
mise install
uv sync

# 2. Activate environment (optional, or use `uv run`)
source .venv/bin/activate

# 3. Install local utils package in editable mode
# (This ensures benchmarks can find 'local_ngsolve_utils')
uv pip install -e src/
```

### Running the Study
Distribute the work across nodes to finish faster. Use `uv run` to execute scripts within the environment.

**On Node 1 (`warp03`):** Processes Length 1 and 2 (96 runs).
```bash
uv run python3 benchmarks/run_study.py --lengths 1.0 2.0
```

**On Node 2 (`warp04`):** Processes Length 3 (48 runs).
```bash
uv run python3 benchmarks/run_study.py --lengths 3.0
```

### Output Files
Results are saved to `benchmarks/data/` with the naming convention:
`bench_h{mesh}_p{order}_t{threads}_l{length}.json`

### Resuming an Interrupted Study
If the script is stopped, simply run the same command again. It will detect existing files in the `data/` folder and only execute the missing runs.

---

## Metric Definitions

*   **`peak_rss_mb`**: Maximum physical RAM (Resident Set Size) used by the process.
*   **`jacobian_s`**: Time spent in C++ assembling and linearizing the system matrix.
*   **`linear_solve_s`**: Time spent inside Pardiso (Sparse LU Factorization + Backsubstitution).
*   **`total_wall_time_s`**: Total time from script start to finish.

## Base Physics
Derived from `NGSolveNotebooks/3D/transient_coupled_spiral_3D.ipynb`.
Uses `ConstitutiveSmooth` for robust Newton convergence across phase-change nonlinearities. Gravity is correctly aligned with the $+z$ upward coordinate.