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

"""Feasibility / cost probe for the 3D horizontal-helix freezing experiment.

Runs ONE candidate mesh per process (so resource.getrusage reports that
candidate's peak RAM, not a cumulative max across candidates). For the candidate:
  - builds the conforming helix mesh and reports DOF / element counts,
  - measures the actual element size ALONG the pipe (the freezing annulus must fit
    inside a few near-pipe elements),
  - assembles the stationary Jacobian once and times one stationary Newton solve
    (pardiso), reporting peak RAM,
  - optionally drives a few transient steps into early freezing to confirm the
    crossing-aware controller holds and ice starts to form.

Usage: NGS_THREADS=10 uv run python debug/probe_3d_helix.py <maxh_vol> <maxh_pipe> [steps]
  steps : number of transient freezing steps to attempt (default 0 = skip).

Sweep several candidates by invoking this once per (maxh_vol, maxh_pipe) pair.
"""

import os
import sys
import time
import resource
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helix3d_common as S

from ngsolve import GridFunction, Parameter, TaskManager, VOL, SetNumThreads
from ngsolve.solvers import Newton

MAXH_VOL = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
MAXH_PIPE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.03
N_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 0
# optional geometry overrides: L  r_helix  n_turns  x_margin
if len(sys.argv) > 4:
    S.L_box = float(sys.argv[4])
if len(sys.argv) > 5:
    S.r_helix = float(sys.argv[5])
if len(sys.argv) > 6:
    S.n_turns = float(sys.argv[6])
if len(sys.argv) > 7:
    S.x_margin = float(sys.argv[7])
if len(sys.argv) > 8:
    S.mesh_grading = float(sys.argv[8])


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 / 1024.0


def tet_volume(pts):
    a, b, c, d = pts
    return abs(np.dot(np.cross(b - a, c - a), d - a)) / 6.0


def tet_quality(pts):
    """Shape quality q = 6*sqrt(2)*V / (mean edge length)^3 (1 = regular, ->0 sliver)."""
    e = [pts[i] - pts[j] for i in range(4) for j in range(i + 1, 4)]
    mean_edge = np.mean([np.linalg.norm(v) for v in e])
    if mean_edge <= 0:
        return 0.0
    return 6.0 * np.sqrt(2.0) * tet_volume(pts) / mean_edge ** 3


def near_pipe_sizes(mesh, pipe_mask):
    """Per-VOL-tet characteristic size h ~ (6 V)^(1/3) and shape quality, split into
    near-pipe (incident to a pipe vertex) vs all, for context + sliver detection."""
    pts = np.array([mesh.vertices[i].point for i in range(mesh.nv)])
    pipe_set = {i for i in range(mesh.nv) if pipe_mask[i]}
    near, allh, nearq, allq = [], [], [], []
    for el in mesh.Elements(VOL):
        vnrs = [v.nr for v in el.vertices]
        P = pts[vnrs]
        h = (6.0 * tet_volume(P)) ** (1.0 / 3.0)
        q = tet_quality(P)
        allh.append(h); allq.append(q)
        if any(n in pipe_set for n in vnrs):
            near.append(h); nearq.append(q)
    return (np.array(near), np.array(allh), np.array(nearq), np.array(allq))


def main():
    nthr = int(os.environ.get("NGS_THREADS", "10"))
    SetNumThreads(nthr)
    S.maxh_vol, S.maxh_pipe = MAXH_VOL, MAXH_PIPE

    print("=" * 78)
    print(f"PROBE  maxh_vol={MAXH_VOL}  maxh_pipe={MAXH_PIPE}  grading={S.mesh_grading}  "
          f"threads={nthr}  steps={N_STEPS}")
    print(f"  geometry: L={S.L_box} r_helix={S.r_helix} n_turns={S.n_turns} "
          f"r_pipe={S.r_pipe}  (turn spacing ~{(S.L_box-2*S.x_margin)/S.n_turns*1000:.0f} mm)")
    print("=" * 78)

    t0 = time.time()
    mesh = S.build_mesh()
    t_mesh = time.time() - t0
    nvol = sum(1 for _ in mesh.Elements(VOL))
    print(f"Mesh: {mesh.nv} verts, {nvol} VOL tets  (built in {t_mesh:.1f}s)")

    dt_param, C2_param = Parameter(1.0), Parameter(0.0)
    sim = S.setup(mesh, dt_param, C2_param)
    print(f"DOF: V_h={sim.V_h.ndof} V_Ts={sim.V_Ts.ndof} V_Tp={sim.V_Tp.ndof}  "
          f"total={sim.fes.ndof}  free={sum(sim.fes.FreeDofs())}")

    near, allh, nearq, allq = near_pipe_sizes(mesh, sim.pipe_mask)
    print(f"Element size h [mm]: near-pipe min={near.min()*1e3:.1f} "
          f"mean={near.mean()*1e3:.1f}  | global mean={allh.mean()*1e3:.1f}  "
          f"(n_near={len(near)})")
    print(f"  -> ~{S.r_pipe/ max(near.min(),1e-9):.1f} near-pipe elems per r_pipe; "
          f"annulus ~10-20 mm wants near-pipe h < ~5 mm")
    print(f"Tet quality (1=regular, <0.05 sliver): near-pipe min={nearq.min():.4f} "
          f"med={np.median(nearq):.3f} | <0.05: {int((nearq<0.05).sum())}/{len(nearq)} near, "
          f"{int((allq<0.05).sum())}/{len(allq)} all")

    # --- stationary assemble + solve timing + RAM (line-search Newton) ---
    gfu = S.safe_init(sim)
    t0 = time.time()
    with TaskManager():
        sim.R_stat.AssembleLinearization(gfu.vec)
    t_asm = time.time() - t0
    t0 = time.time()
    with TaskManager():
        code, nit = S.robust_newton(sim.R_stat, gfu, sim.fes.FreeDofs(),
                                    maxerr=S.newton_tol_stat, maxit=30, inverse="pardiso")
    t_stat = time.time() - t0
    Ts = S.vverts(gfu.components[1], mesh, sim.vol_mask) - 273.15
    h = S.vverts(gfu.components[0], mesh, sim.vol_mask)
    Tp = S.vverts(gfu.components[2], mesh, sim.pipe_mask) - 273.15
    print(f"Stationary IC: code={code} nit={nit} in {t_stat:.1f}s "
          f"(assemble {t_asm:.1f}s)")
    print(f"  h:[{h.min():.3f},{h.max():.3f}]m  Ts:[{Ts.min():.3f},{Ts.max():.3f}]C "
          f"(expect h wetter at depth, Ts warmer at bottom)  Tp:[{Tp.min():.3f},{Tp.max():.3f}]C")
    print(f"PEAK RAM so far: {peak_rss_gb():.2f} GB")

    if N_STEPS <= 0:
        print(f"\nSUMMARY maxh_vol={MAXH_VOL} maxh_pipe={MAXH_PIPE}: "
              f"free_dof={sum(sim.fes.FreeDofs())} t_stat={t_stat:.1f}s "
              f"RAM={peak_rss_gb():.2f}GB nearpipe_h={near.min()*1e3:.1f}mm")
        return

    # --- short transient smoke into freezing (aggressive ramp) ---
    sim.h_n.vec.data = gfu.components[0].vec
    sim.Ts_n.vec.data = gfu.components[1].vec
    sim.Tp_n.vec.data = gfu.components[2].vec
    from ngsolve import L2
    gf_thi = GridFunction(L2(mesh, order=2))
    tl, ti, ta = sim.cons.phase_fractions(gfu.components[0], gfu.components[1], sim.pcf)

    t_ramp = 120.0
    dt, dt_min = 0.5, 1e-4
    gfu_bak = GridFunction(sim.fes)
    t, fails, thi_max = 0.0, 0, 0.0
    print(f"\n{'k':>3} {'t[s]':>8} {'Tin':>6} {'dt':>8} {'nit':>4} {'Tmin':>8} {'thi':>8} {'wall':>7}")
    tw = time.time()
    for k in range(1, N_STEPS + 1):
        ramp = min(t / t_ramp, 1.0)
        T_in = S.T_pipe_init + (S.T_pipe_final - S.T_pipe_init) * ramp
        u_now = ramp * S.u_flow
        T_min = S.vverts(gfu.components[1], mesh, sim.vol_mask).min() - 273.15
        # gentle near the 0 C crossing (latent-heat stiffness); the 1 m box needed
        # dt < ~0.6 s there, so cap conservatively in the smoke
        dt_max_cur = 1.0 if (thi_max > 0.02 or T_min <= 0.3) else (
            30.0 if T_min <= 0.5 else 120.0)
        dt_trial = min(dt, dt_max_cur)
        dt_param.Set(dt_trial)
        C2_param.Set(sim.C1 * u_now)
        gfu.components[2].vec[sim.inlet_vnr] = T_in
        gfu_bak.vec.data = gfu.vec
        with TaskManager():
            code, nit = S.robust_newton(sim.R, gfu, sim.fes.FreeDofs(),
                                        maxerr=S.newton_tol_trans, maxit=12, inverse="pardiso")
        if code != 0:
            gfu.vec.data = gfu_bak.vec
            fails += 1
            dt = max(dt_min, 0.5 * dt_trial)
            print(f"{k:>3} {t:>8.1f} {T_in-273.15:>6.2f} {dt_trial:>8.3f} {nit:>4} "
                  f"{'FAIL':>8}")
            if fails >= 6:
                print("  ABORT: 6 consecutive failures")
                break
            continue
        fails = 0
        t += dt_trial
        sim.h_n.vec.data = gfu.components[0].vec
        sim.Ts_n.vec.data = gfu.components[1].vec
        sim.Tp_n.vec.data = gfu.components[2].vec
        gf_thi.Set(ti)
        thi_max = float(gf_thi.vec.FV().NumPy()[:mesh.nv][sim.vol_mask].max())
        T_min = S.vverts(gfu.components[1], mesh, sim.vol_mask).min() - 273.15
        dt = min(dt * 1.5, dt_max_cur)
        print(f"{k:>3} {t:>8.1f} {T_in-273.15:>6.2f} {dt_trial:>8.3f} {nit:>4} "
              f"{T_min:>8.3f} {thi_max:>8.4f} {time.time()-tw:>7.1f}")

    print(f"\nSUMMARY maxh_vol={MAXH_VOL} maxh_pipe={MAXH_PIPE}: "
          f"free_dof={sum(sim.fes.FreeDofs())} t_stat={t_stat:.1f}s RAM={peak_rss_gb():.2f}GB "
          f"nearpipe_h={near.min()*1e3:.1f}mm reached_t={t:.1f}s thi_max={thi_max:.4f} fails_now={fails}")


if __name__ == "__main__":
    main()
