# groundHeatRecovery

Open-source coupled finite-element model for ground heat recovery with ice formation.
We solve the Richards equation (variably saturated groundwater flow) coupled to an
enthalpy-based heat balance with van Genuchten--Clapeyron freezing, for soils containing
embedded pipe heat exchangers. The methodological signature is a conforming 1D--3D pipe
coupling whose discrete trace selects soil unknowns exactly. Applications include
ground-source heat pump sizing, seasonal latent-heat storage, and permafrost/frost dynamics.

The model is built on [NGSolve](https://ngsolve.org). It conserves mass (machine precision
in 1D via a dual-mixed formulation, a small bounded error in primal 2D/3D) and energy, and
is solved by a robust monolithic Newton method across the freezing front in 1D, 2D, and 3D.

## Associated publication

This code accompanies:

> C. Tello Fachin, F. Schranz, A. Witzig. *Coupled Finite Element Modeling of Ground Heat
> Recovery with Ice Formation.* BauSIM 2026.

If you use this code, please cite the paper.

## Installation

We use [mise](https://mise.jdx.dev) and [uv](https://docs.astral.sh/uv) for reproducible
environments (Python locked to 3.12):

```bash
mise install
uv sync --extra legacy_mesh
uv run jupyter notebook   # or run the scripts below
```

Without mise/uv:

```bash
pip install -e .
```

NGSolve is pulled from PyPI as a dependency; see the [NGSolve documentation](https://docu.ngsolve.org)
for platform notes.

## Package layout

- `src/local_ngsolve_utils/` (installed editable) is the core library:
  - `materials.py` soil parameter presets; `common.py` CoefficientFunction utilities.
  - `constitutive_law_{sharp,smooth,test}.py` phase-change constitutive laws
    (`smooth` is the production-recommended, C-infinity-regularised variant).
  - `adaptive_timestepping.py` LTE-based adaptive BDF1 controller.
  - `point_monitoring.py` transient point probes with CSV export.
  - `mesh_pipe_in_cube.py`, `mesh_horizontal_helix_in_box.py` conforming pure-`netgen.occ`
    meshes with a `Glue()`d 1D pipe/helix embedded along soil-tetrahedron edges.
- `debug/` runs the numerical experiments (the solvers that produce the paper figures):
  - `run_1d_seasonal.py` 1D seasonal column with a phase-change twin.
  - `run_2d_freezing.py` 2D freezing front across two soils.
  - `run_3d_helix_freezing.py` 3D embedded horizontal helix; `export_3d_helix_vtu*.py`
    export the solution history to VTU for rendering.
- `benchmarks/` performance scaling study (`bench_runner.py`, `run_study.py`).

## License

GNU Lesser General Public License v2.1 (LGPL-2.1). See [LICENSE](LICENSE). This allows use
in proprietary, academic, and commercial software without imposing copyleft on applications.
