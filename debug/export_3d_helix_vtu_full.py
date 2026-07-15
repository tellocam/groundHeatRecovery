# groundHeatRecoveryICP - Coupled thermal-hydraulic flow with phase change
# Copyright (C) 2025  Camilo Tello
#
# This library is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation; either
# version 2.1 of the License, or (at your option) any later version.
#
# This library is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this library; if not, see <https://www.gnu.org/licenses/>.

"""Export the 3D-helix run to a ParaView VTU time series at FULL temporal resolution.

The figure artifact fig_3d_helix_data_<label>.npz only sampled 8 snapshots into
snap_* arrays, but it ALSO stored the complete solution history: sol_dofs (one
product-space DOF vector per accepted step) and sol_t. We reload the exact stored
mesh, rebuild the same coupled FE space via helix3d_common.setup, replay each DOF
vector, and re-derive Ts_C / theta_i / Tp_C offline -- no re-simulation. This is the
path the runner's own comment points to ("reload the .vol mesh, rebuild fes, set
the vec, ...").

Output (under debug/vtk_3d_helix_<label>_full/):
  soil.pvd -> soil_<NN>.vtu : tet volume, point data Ts_C [degC], theta_i [-]
  pipe.pvd -> pipe_<NN>.vtu : ordered centerline polyline, point data Tp_C [degC]

Run: python debug/export_3d_helix_vtu_full.py [--label helix] [--stride N] [--max M]
     --stride N : keep every Nth step (default 1 = all 309). --max caps the count.
"""

import os
import sys
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from _paths import resolve_figdir                 # noqa: E402
FIGDIR = resolve_figdir(__file__)

import helix3d_common as S                         # noqa: E402
from ngsolve import Mesh, Parameter, GridFunction, L2, H1   # noqa: E402
from local_ngsolve_utils import SAND, SANDY_LOAM_SHARP      # noqa: E402
from export_3d_helix_vtu import write_vtu, write_pvd        # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", default="helix")
    ap.add_argument("--stride", type=int, default=1, help="keep every Nth accepted step")
    ap.add_argument("--max", type=int, default=0, help="cap number of exported frames (0=no cap)")
    a = ap.parse_args()

    npz = os.path.join(FIGDIR, f"fig_3d_helix_data_{a.label}.npz")
    if not os.path.exists(npz):
        raise SystemExit(f"Artifact not found: {npz}")
    d = np.load(npz)

    sol_dofs = d["sol_dofs"]            # (nstep, ndof) float32, full product-space vector
    sol_t = d["sol_t"]                 # (nstep,) [s]
    tets = d["tets"].astype(np.int64)
    pts = np.column_stack([d["vx"], d["vy"], d["vz"]]).astype(np.float64)
    nstep, ndof_npz = sol_dofs.shape

    # --- push the run's globals into the module so setup() rebuilds the SAME space ---
    soil_name = str(d["soil"]) if "soil" in d else "sandyloam"
    S.soil_preset = S.SOIL_PRESETS[soil_name]
    S.phi = float(d["phi"])
    if "eps_theta" in d:
        S.eps_theta = float(d["eps_theta"])
    # geometry (only the mesh topology matters for DOF ordering; we load the stored mesh)
    for key, attr in (("L", "L_box"), ("r_helix", "r_helix"), ("n_turns", "n_turns")):
        if key in d:
            setattr(S, attr, float(d[key]))
    if "h_conv" in d:
        S.h_conv = float(d["h_conv"])

    mesh_path = os.path.join(FIGDIR, str(d["mesh_file"]))
    if not os.path.exists(mesh_path):
        raise SystemExit(f"Mesh not found: {mesh_path}")
    mesh = Mesh(mesh_path)

    dt_param, C2_param = Parameter(1.0), Parameter(0.0)
    sim = S.setup(mesh, dt_param, C2_param)
    gfu = GridFunction(sim.fes)
    if gfu.vec.size != ndof_npz:
        raise SystemExit(
            f"DOF mismatch: rebuilt fes has {gfu.vec.size} dofs, npz stored "
            f"{ndof_npz}. Globals/geometry differ from the run.")
    print(f"Rebuilt fes: {gfu.vec.size} dofs (matches npz), soil={soil_name}, nstep={nstep}")

    # offline field expressions
    ti_cf = sim.cons.phase_fractions(gfu.components[0], gfu.components[1], sim.pcf)[1]
    # theta_i must be EXACT point-evaluated at vertices, not projected: projecting the
    # near-discontinuous phase fractions overshoots on coarse elements (negative/>phi),
    # exactly as the runner does for snap_thi. Ts is a nodal H1 field -> vverts is exact.
    mps = [mesh(x, y, z) for x, y, z in pts]

    # ordered pipe centerline (flow order) -> consistent coords + Tp sampling
    pipe_gvnrs, pipe_s, pipe_xyz = S.pipe_arclength(mesh, sim.pipe_mask, sim.inlet_vnr)
    order = np.argsort(pipe_s)
    pipe_gvnrs = np.asarray(pipe_gvnrs)[order]
    ppts = np.asarray(pipe_xyz)[order].astype(np.float64)
    npipe = ppts.shape[0]
    segs = np.column_stack([np.arange(npipe - 1), np.arange(1, npipe)]).astype(np.int64)

    idx = list(range(0, nstep, max(1, a.stride)))
    if idx[-1] != nstep - 1:
        idx.append(nstep - 1)                 # always include the final state
    if a.max and len(idx) > a.max:
        sel = np.linspace(0, len(idx) - 1, a.max).round().astype(int)
        idx = [idx[i] for i in sorted(set(sel))]

    outdir = os.path.join(HERE, f"vtk_3d_helix_{a.label}_full")
    os.makedirs(outdir, exist_ok=True)

    soil_files, pipe_files, times = [], [], []
    for n, i in enumerate(idx):
        gfu.vec.FV().NumPy()[:] = sol_dofs[i]
        Ts_C = S.vverts(gfu.components[1], mesh) - 273.15
        thi = np.array([float(ti_cf(mp)) for mp in mps])
        Tp_C = S.vverts(gfu.components[2], mesh)[pipe_gvnrs] - 273.15

        sf, pf = f"soil_{n:03d}.vtu", f"pipe_{n:03d}.vtu"
        write_vtu(os.path.join(outdir, sf), pts, tets, 10,
                  {"Ts_C": Ts_C, "theta_i": thi})
        write_vtu(os.path.join(outdir, pf), ppts, segs, 3, {"Tp_C": Tp_C})
        soil_files.append(sf); pipe_files.append(pf); times.append(sol_t[i] / 3600.0)

    write_pvd(os.path.join(outdir, "soil.pvd"), times, soil_files)
    write_pvd(os.path.join(outdir, "pipe.pvd"), times, pipe_files)
    print(f"Wrote {len(idx)} frames to {outdir}")
    print(f"  times [h]: {times[0]:.4f} .. {times[-1]:.4f}  (stride={a.stride}, of {nstep} steps)")


if __name__ == "__main__":
    main()
