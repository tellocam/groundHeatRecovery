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

"""Monitored production runner for the 3D horizontal-helix freezing experiment.

Couples Richards + soil heat + ice phase change with an embedded 1D pipe on a
horizontal helix (entry/exit risered to the top). Mirrors the validated 2D
runner (debug/run_2d_freezing.py): stationary-first COUPLED init, then an
adaptive Backward-Euler transient with the crossing-aware dt controller
(T_min-keyed dt_max_ice cap, rollback-on-fail, retry/halving, abort budget).
The embedded-pipe weak form and conforming geometry come from the spiral
notebook; the gravity sign and freezing physics from the 2D run.

Produces, per run <label>:
  - VTK snapshots (soil Ts/theta_i/h on the volume, fluid Tp on the pipe) ->
    debug/vtk_3d_helix_<label>/  (for the ParaView fig:3d_pipe render),
  - diagnostics + fields .npz -> latex/paper/figures/fig_3d_helix_data_<label>.npz.

Usage (all flags optional; defaults keep the spiral geometry + 2D physics):
  NGS_THREADS=10 uv run python debug/run_3d_helix_freezing.py \
      --t_end_h 1.5 --soil sandyloam --inlet_C -4 --u_flow 0.5 --label sandyloam
Sweep situations by varying --soil / --inlet_C / --u_flow / --n_turns / --r_helix / --L.
"""

import os
import sys
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helix3d_common as S

from ngsolve import (
    GridFunction, Parameter, TaskManager, VOL, L2, VTKOutput, SetNumThreads,
    CoefficientFunction, InnerProduct, Integrate, BoundaryFromVolumeCF,
    specialcf, grad, dx, ds,
)
from ngsolve.solvers import Newton

from _paths import resolve_figdir
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIGDIR = resolve_figdir(__file__)


def parse_args():
    # Defaults target the homogeneous-IC freezing-propagation experiment: a small,
    # good-quality helix that freezes an inlet-first crust which travels down the
    # helix in the flow direction. n_turns=3.5 in the 0.4 m box gives ~3.05 m of
    # pipe arc (2x the old 1.5-turn helix) so the crust has more pipe to travel --
    # a longer, clearer ice-evolution animation -- while keeping the cheap, sliver-
    # free box (grading=0.5). Override any of these on the CLI.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--t_end_h", type=float, default=0.25, help="simulated time [h]")
    p.add_argument("--soil", default="sandyloam", choices=list(S.SOIL_PRESETS))
    p.add_argument("--T0_C", type=float, default=0.5,
                   help="uniform initial + top soil temperature [C] (homogeneous IC)")
    p.add_argument("--inlet_C", type=float, default=-6.0, help="pipe inlet target [C]")
    p.add_argument("--u_flow", type=float, default=0.05, help="pipe flow velocity [m/s]")
    p.add_argument("--n_turns", type=float, default=3.5)
    p.add_argument("--r_helix", type=float, default=0.12)
    p.add_argument("--L", type=float, default=0.4, help="cube edge [m]")
    p.add_argument("--maxh_vol", type=float, default=0.03)
    p.add_argument("--maxh_pipe", type=float, default=0.012)
    p.add_argument("--grading", type=float, default=0.5, help="netgen grading (quality)")
    p.add_argument("--h_conv", type=float, default=500.0)
    p.add_argument("--supg", action="store_true",
                   help="add SUPG streamline stabilization on the pipe advection (docs/25)")
    p.add_argument("--split_coupling", action="store_true",
                   help="equivalent-radius corrected wall coupling (singularity splitting, docs/25)")
    p.add_argument("--beta", type=float, default=0.7,
                   help="numerical equivalent-radius constant, r_num = beta * maxh_pipe")
    p.add_argument("--eps_latent", type=float, default=0.2,
                   help="latent-heat smoothing width [K]; larger -> far fewer Newton "
                        "iters per freezing step (smears the front over +-eps_latent)")
    p.add_argument("--q_geo", type=float, default=0.0,
                   help="geothermal bottom flux [W/m^2]; 0 keeps the IC homogeneous")
    p.add_argument("--dt_max_ice", type=float, default=1.5)
    p.add_argument("--t_ramp", type=float, default=30.0,
                   help="inlet+velocity ramp [s]; short -> freezing starts fast")
    p.add_argument("--n_snaps", type=int, default=6,
                   help="number of full-field snapshot VECTORS kept for the npz "
                        "(figure inputs / front diagnostic); independent of VTK output.")
    p.add_argument("--vtk_stride", type=int, default=1,
                   help="write soil/pipe VTK every this many accepted steps (default 1 = "
                        "EVERY step, for a smooth ParaView animation). Use a large value "
                        "on smoke/cost runs to avoid dumping GB of .vtu.")
    p.add_argument("--n_save", type=int, default=0,
                   help="conservation-closure (eps_E/eps_M) recording cadence: <=0 "
                        "(default) records EVERY accepted step -- the cleanest eps_E, "
                        "and cheap (the int_H volume integral is ~one residual assembly "
                        "vs Newton's many Jacobian solves, cf. the per-step 1D run). A "
                        "positive value uses a coarser save_dt = t_end / n_save instead.")
    p.add_argument("--max_wall_h", type=float, default=0.0,
                   help="abort + save if wall time exceeds this [h]; 0 = no cap")
    p.add_argument("--label", default=None)
    return p.parse_args()


def apply_config(a):
    """Push CLI config into the shared module globals read by build_mesh/setup."""
    S.L_box, S.r_helix, S.n_turns = a.L, a.r_helix, a.n_turns
    S.maxh_vol, S.maxh_pipe, S.mesh_grading = a.maxh_vol, a.maxh_pipe, a.grading
    S.h_conv, S.u_flow, S.q_geo = a.h_conv, a.u_flow, a.q_geo
    S.soil_preset = S.SOIL_PRESETS[a.soil]
    S.phi = S.soil_preset.phi
    S.eps_latent = a.eps_latent
    # Homogeneous initial condition: uniform soil temperature T0 everywhere. With
    # q_geo=0 and top=pipe=T0 the coupled stationary solve gives Ts == Tp == T0.
    S.T_top_C = S.T_pipe_init_C = S.T_bot_init_C = a.T0_C
    S.T_top = S.T_pipe_init = a.T0_C + 273.15
    S.T_pipe_final_C = a.inlet_C
    S.T_pipe_final = a.inlet_C + 273.15


def main():
    a = parse_args()
    label = a.label or a.soil
    apply_config(a)
    T_END = a.t_end_h * 3600.0
    nthr = int(os.environ.get("NGS_THREADS", "10"))
    SetNumThreads(nthr)

    t0 = time.time()
    mesh = S.build_mesh()
    nvol = sum(1 for _ in mesh.Elements(VOL))
    dt_param, C2_param = Parameter(0.1), Parameter(0.0)
    sim = S.setup(mesh, dt_param, C2_param, use_supg=a.supg,
                  use_split_coupling=a.split_coupling, beta=a.beta)
    ndof = sim.fes.ndof
    print(f"Mesh: {mesh.nv} verts, {nvol} VOL tets, ndof={ndof} "
          f"(free {sum(sim.fes.FreeDofs())}) | soil={a.soil} phi={S.phi} "
          f"L={a.L} r_helix={a.r_helix} n_turns={a.n_turns} maxh_vol={a.maxh_vol} "
          f"maxh_pipe={a.maxh_pipe}", flush=True)
    print(f"BCs: h_top={S.h_top} T_top={S.T_top_C}C q_geo={S.q_geo} h_conv={S.h_conv} "
          f"inlet {S.T_pipe_init_C}->{a.inlet_C}C u {0}->{a.u_flow} ramp={a.t_ramp}s "
          f"hZ={sim.h_Z:.1f} C1={sim.C1:.1f} | t_end={a.t_end_h}h dt_max_ice={a.dt_max_ice} "
          f"threads={nthr} label={label}", flush=True)
    print(f"Stabilization: SUPG={a.supg} split_coupling={a.split_coupling} beta={a.beta} "
          f"(maxh_pipe={a.maxh_pipe}, r_pipe={S.r_pipe}, beta*h_p/r_pipe="
          f"{a.beta*a.maxh_pipe/S.r_pipe:.3f})", flush=True)

    # ---- stationary-first COUPLED initial condition (u=0) ----
    gfu = S.safe_init(sim)
    with TaskManager():
        code, nit = S.robust_newton(sim.R_stat, gfu, sim.fes.FreeDofs(),
                                    maxerr=S.newton_tol_stat, maxit=30, inverse="pardiso")
    Ts0 = S.vverts(gfu.components[1], mesh, sim.vol_mask) - 273.15
    print(f"Stationary IC: code={code} nit={nit} Ts=[{Ts0.min():.4f},{Ts0.max():.4f}]C "
          f"(homogeneous IC expects both ~= T0={a.T0_C}) wall={time.time()-t0:.1f}s", flush=True)
    sim.h_n.vec.data = gfu.components[0].vec
    sim.Ts_n.vec.data = gfu.components[1].vec
    sim.Tp_n.vec.data = gfu.components[2].vec

    # ---- VTK + theta_i evaluator ----
    vtk_dir = os.path.join(os.path.dirname(__file__), f"vtk_3d_helix_{label}")
    os.makedirs(vtk_dir, exist_ok=True)
    Ts_C = gfu.components[1] - 273.15
    Tp_C = gfu.components[2] - 273.15
    tl_cf, ti_cf, ta_cf = sim.cons.phase_fractions(gfu.components[0], gfu.components[1], sim.pcf)
    vtk_soil = VTKOutput(mesh, coefs=[Ts_C, gfu.components[0], ti_cf],
                         names=["Ts_C", "h", "theta_i"],
                         filename=os.path.join(vtk_dir, "soil"),
                         subdivision=1, floatsize="single")
    vtk_pipe = VTKOutput(mesh, coefs=[Tp_C], names=["Tp_C"],
                         filename=os.path.join(vtk_dir, "pipe"),
                         subdivision=1, floatsize="single")
    gf_thi = GridFunction(L2(mesh, order=2))
    vtk_soil.Do(time=0.0)
    vtk_pipe.Do(time=0.0)

    # along-pipe arc-length ordering (inlet -> outlet) for LIVE propagation tracking
    pipe_gvnrs, pipe_s, pipe_xyz = S.pipe_arclength(mesh, sim.pipe_mask, sim.inlet_vnr)
    mps_pipe = [mesh(p[0], p[1], p[2]) for p in pipe_xyz]
    pipe_len = float(pipe_s[-1])

    def front_now():
        thi_p = np.array([float(ti_cf(mp)) for mp in mps_pipe])
        above = pipe_s[thi_p > 0.02]
        fs = float(above.max()) if above.size else 0.0
        return fs, 100.0 * fs / max(pipe_len, 1e-9)

    # ---- conservation diagnostics (post-hoc, primal H1): energy + water closure ----
    # Soil-only balance (Option A): the embedded pipe is an INTERNAL line sink, not a
    # boundary hole (the 2D analog was a pipe-hole boundary flux that rode the outer
    # boundary integral). Net OUTWARD energy = conduction over all 6 cube faces +
    # advection at the top (water crosses only the h-Dirichlet top) + the pipe
    # extraction Q_pipe = int_gamma h_Z (Ts|gamma - Tp) ds. Fluxes are reconstructed
    # from the INDEPENDENT solution fields (not the imposed BCs) so the closure is a
    # genuine test. Water carries NO pipe term (the pipe exchanges heat only) and the
    # solid cube has no hole, so -- unlike the 2D runner -- there is no inward-normal
    # pipe contribution to flip: the all-boundary integral is already outward.
    _hs, _Ts, _Tp = gfu.components
    _cw = sim.pcf.rho_c_l / sim.pcf.rho_w
    ez_c = CoefficientFunction((0, 0, 1))
    qD_vec = (-sim.cons.K(_hs, _Ts, sim.pcf) * (grad(_hs) + ez_c)).Compile()
    jcond_vec = (-sim.cons.keff(_hs, _Ts, sim.pcf) * grad(_Ts)).Compile()
    jadv_vec = (sim.pcf.rho_w * _cw * qD_vec * _Ts).Compile()
    nrm = specialcf.normal(3)
    qD_n = InnerProduct(BoundaryFromVolumeCF(qD_vec), nrm)        # q_D . n   [m/s]
    jcond_n = InnerProduct(BoundaryFromVolumeCF(jcond_vec), nrm)  # cond . n  [W/m^2]
    jadv_n = InnerProduct(BoundaryFromVolumeCF(jadv_vec), nrm)    # adv  . n  [W/m^2]
    H_cf = sim.cons.enthalpy(_hs, _Ts, sim.pcf).Compile()
    thw_cf = (tl_cf + ti_cf).Compile()                           # theta_w = theta_l+theta_i
    # Ts trace onto the 1D curve mirrors the weak-form pipe coupling (Ts.Trace().Trace()).
    # Uses hZ_c (= h_Z, or the equivalent-radius corrected h_Z_eff under --split_coupling) so
    # the reconstructed pipe extraction matches the weak form exactly (conservation stays a
    # genuine test).
    Qpipe_cf = sim.hZ_c * (_Ts.Trace().Trace() - _Tp)            # pipe extraction [W/m]
    dx_gamma = dx(sim.gamma)

    def diag_EWF():
        """Stored enthalpy E [J], total water W [m^3], net OUTWARD energy flux FE [W]
        (cube-face conduction + top advection + pipe line sink), and net outward water
        flux FM [m^3/s] of the current solution."""
        E = Integrate(H_cf, mesh)
        W = Integrate(thw_cf, mesh)
        FE = (Integrate(jcond_n * ds, mesh)
              + Integrate(jadv_n * ds("top"), mesh)
              + Integrate(Qpipe_cf * dx_gamma, mesh))
        FM = Integrate(qD_n * ds, mesh)
        return E, W, FE, FM

    rec_t, hist_E, hist_W, hist_FE, hist_FM = [], [], [], [], []

    def record(tc):
        E, W, FE, FM = diag_EWF()
        rec_t.append(tc); hist_E.append(E); hist_W.append(W)
        hist_FE.append(FE); hist_FM.append(FM)

    per_step_save = a.n_save <= 0
    save_dt = T_END / a.n_save if a.n_save > 0 else 0.0
    t_save_next = save_dt
    record(0.0)                 # initial (stationary warm-pipe) state
    print(f"Closure self-check: |FE0|={abs(hist_FE[0]):.3e} W at stationary IC "
          f"(near 0 if homogeneous IC / q_geo=0; else steady geothermal throughput)",
          flush=True)

    # full FEM solution (ALL DOFs: h, Ts, Tp) at EVERY accepted step + the IC. Lets us
    # re-derive ANY quantity offline (reload the .vol mesh, rebuild fes, set the vec,
    # evaluate any CF) -- a reviewer asking for a new field needs NO rerun. float32
    # bounds size (~ n_steps x ndof; 323 x 64k ~ 83 MB) and is ample for figures.
    sol_t = [0.0]
    sol_vecs = [gfu.vec.FV().NumPy().astype(np.float32).copy()]

    # ---- controller params (match 2D runner) ----
    dt, dt_min = 0.1, 1e-5
    dt_max_far, dt_max_ice = 300.0, a.dt_max_ice
    eh_tgt = eT_tgt = 0.05
    eh_rej = eT_rej = 0.50
    safety, alpha_ctl = 0.9, 0.5

    snap_times = [(i + 1) / a.n_snaps * T_END for i in range(a.n_snaps)]
    snap_vecs, snap_t_actual, snap_idx = [], [], 0
    gfu_backup = GridFunction(sim.fes)
    t, step, fails = 0.0, 0, 0
    n_reject = n_fail = 0
    t_log = T_END / 60.0
    wall_cap = a.max_wall_h * 3600.0

    print(f"{'step':>6} {'t[h]':>7} {'Tin':>6} {'u':>5} {'dt[s]':>9} {'nit':>4} "
          f"{'Tmin[C]':>9} {'thiMax':>7} {'wall[s]':>8}", flush=True)
    while t < T_END:
        step += 1
        ramp = min(t / a.t_ramp, 1.0)
        T_in = S.T_pipe_init + (S.T_pipe_final - S.T_pipe_init) * ramp
        u_now = ramp * a.u_flow
        T_min_C = S.vverts(gfu.components[1], mesh, sim.vol_mask).min() - 273.15
        if T_min_C > 0.5:
            dt_max_cur = dt_max_far
        elif T_min_C > 0.3:
            dt_max_cur = 10.0
        else:
            dt_max_cur = dt_max_ice
        dt_trial = min(dt, dt_max_cur, T_END - t)
        dt_param.Set(dt_trial)
        C2_param.Set(sim.C1 * u_now)
        gfu.components[2].vec[sim.inlet_vnr] = T_in
        gfu_backup.vec.data = gfu.vec
        with TaskManager():
            code, nit = S.robust_newton(sim.R, gfu, sim.fes.FreeDofs(), maxerr=1e-6,
                                        maxit=15, inverse="pardiso")
        if code != 0:
            gfu.vec.data = gfu_backup.vec
            fails += 1; n_fail += 1
            dt = max(dt_min, 0.5 * dt_trial)
            if fails >= 8:
                print(f"ABORT step={step} t={t:.1f} Tmin={T_min_C:.3f}", flush=True)
                break
            continue
        h_new = S.vverts(gfu.components[0], mesh, sim.vol_mask)
        T_new = S.vverts(gfu.components[1], mesh, sim.vol_mask)
        h_old = S.vverts(sim.h_n, mesh, sim.vol_mask)
        T_old = S.vverts(sim.Ts_n, mesh, sim.vol_mask)
        eh = np.abs(h_new - h_old).max() / (np.abs(h_old).max() + 1e-6)
        eT = np.abs(T_new - T_old).max() / (np.abs(T_old).max() + 1e-6)
        if eh > eh_rej or eT > eT_rej:
            gfu.vec.data = gfu_backup.vec
            fails += 1; n_reject += 1
            dt = max(dt_min, 0.5 * dt_trial)
            if fails >= 8:
                print(f"ABORT(reject) step={step} t={t:.1f}", flush=True)
                break
            continue
        fails = 0
        t += dt_trial
        sim.h_n.vec.data = gfu.components[0].vec
        sim.Ts_n.vec.data = gfu.components[1].vec
        sim.Tp_n.vec.data = gfu.components[2].vec
        fac_h = safety * (eh_tgt / eh) ** alpha_ctl if eh > 1e-12 else 2.0
        fac_T = safety * (eT_tgt / eT) ** alpha_ctl if eT > 1e-12 else 2.0
        # In the freezing regime (dt capped at dt_max_ice) grow dt gently: doubling
        # overshoots the stiff latent-heat step and triggers Newton failures that
        # waste a full line-search solve. Cap growth at 1.25x there.
        grow_cap = 1.25 if dt_max_cur <= dt_max_ice + 1e-9 else 2.0
        dt = float(np.clip(dt * min(fac_h, fac_T, grow_cap), dt_min, dt_max_cur))

        # full FEM solution at this accepted step (see init note) -- every step, always
        sol_t.append(t)
        sol_vecs.append(gfu.vec.FV().NumPy().astype(np.float32).copy())

        # conservation closure scalars: per accepted step by default (cleanest eps_E,
        # cheap -- cf. the 1D run), or on a coarser save_dt cadence if --n_save > 0
        if per_step_save:
            record(t)
        elif t >= t_save_next - 1e-9:
            record(t)
            while t_save_next <= t + 1e-9:
                t_save_next += save_dt

        # VTK every (strided) accepted step -> smooth ParaView animation of the whole
        # transient (NOT just the n_snaps figure times, which only feed the npz below)
        if step % a.vtk_stride == 0:
            vtk_soil.Do(time=t)
            vtk_pipe.Do(time=t)

        captured = False
        while snap_idx < len(snap_times) and t >= snap_times[snap_idx] - 1e-9:
            sv = GridFunction(sim.fes); sv.vec.data = gfu.vec
            snap_vecs.append(sv); snap_t_actual.append(t); snap_idx += 1
            captured = True
        if captured:
            fs, frac = front_now()
            print(f"  >> SNAP t={t/3600:.3f}h ({t:.0f}s): ice front at s={fs*1000:.0f}mm "
                  f"({frac:.1f}% down helix of {pipe_len*1000:.0f}mm)", flush=True)

        if step % 25 == 0 or t >= t_log or captured:
            gf_thi.Set(ti_cf)
            thi_max = float(gf_thi.vec.FV().NumPy()[:mesh.nv][sim.vol_mask].max())
            print(f"{step:6d} {t/3600:7.3f} {T_in-273.15:6.2f} {u_now:5.2f} "
                  f"{dt_trial:9.4f} {nit:4d} {T_min_C:9.3f} {thi_max:7.4f} "
                  f"{time.time()-t0:8.1f}", flush=True)
            if t >= t_log:
                t_log += T_END / 60.0
        if wall_cap and (time.time() - t0) > wall_cap:
            print(f"WALLCAP reached ({a.max_wall_h}h) at step={step} t={t/3600:.3f}h; "
                  f"saving what we have", flush=True)
            break

    if not rec_t or rec_t[-1] < t - 1e-9:
        record(t)               # ensure the final state is captured for the closure
    print(f"\nDONE t={t/3600:.3f}h steps={step} rejects={n_reject} fails={n_fail} "
          f"wall={time.time()-t0:.1f}s snapshots={len(snap_vecs)}", flush=True)

    # ---- conservation closure metrics (BE right-endpoint integral; 2D/1D convention) ----
    def _cumBE(y, x):
        """Cumulative backward-Euler (right-endpoint) integral out[k]=sum y[i]*dx[i];
        matches the implicit step so the flux integral lines up with the stored state
        (trapezoidal would mismatch BE during fast freeze/thaw -> spurious spikes)."""
        out = np.zeros_like(y, dtype=float)
        out[1:] = np.cumsum(y[1:] * np.diff(x))
        return out

    ct = np.asarray(rec_t)
    hE, hW = np.asarray(hist_E), np.asarray(hist_W)
    hFE, hFM = np.asarray(hist_FE), np.asarray(hist_FM)
    dE, dW = hE - hE[0], hW - hW[0]
    eps_E = float(np.max(np.abs(dE - _cumBE(-hFE, ct))) / (np.max(np.abs(dE)) + 1e-30))
    eps_M = float(np.max(np.abs(dW - _cumBE(-hFM, ct))) / (np.max(np.abs(hW)) + 1e-30))
    print(f"CLOSURE: eps_E={eps_E:.3e}  eps_M={eps_M:.3e}  (over {len(ct)} save points)",
          flush=True)

    # ---- artifact ----
    closure = dict(clo_t=ct, hist_E=hE, hist_W=hW, hist_FE=hFE, hist_FM=hFM,
                   eps_E=eps_E, eps_M=eps_M)
    full_sol = dict(sol_t=np.asarray(sol_t), sol_dofs=np.asarray(sol_vecs, dtype=np.float32))
    save_artifact(mesh, sim, gfu, snap_vecs, snap_t_actual, label, a, ndof, nvol,
                  time.time() - t0, closure, full_sol)


def save_artifact(mesh, sim, gfu, snap_vecs, snap_t, label, a, ndof, nvol, wall, closure,
                  full_sol):
    # Full-length vertex arrays so tet connectivity (global vertex numbers) indexes
    # consistently; vol_mask/pipe_mask select soil/pipe vertices for any slice plot.
    verts = np.array([mesh.vertices[i].point for i in range(mesh.nv)])
    pipe_idx = np.where(sim.pipe_mask)[0]
    vol_idx = np.where(sim.vol_mask)[0]
    tets = np.array([[v.nr for v in el.vertices] for el in mesh.Elements(VOL)], dtype=int)

    tl_cf, ti_cf, ta_cf = sim.cons.phase_fractions(gfu.components[0], gfu.components[1], sim.pcf)

    # Exact point evaluation at VOL vertices (NOT L2 projection): projecting the
    # near-discontinuous phase fractions overshoots on coarse elements and inflates
    # the phase-sum error by orders of magnitude. Point eval gives the true
    # constitutive values whose sum is phi up to the eps_theta regularization
    # (this is how the validated 2D runner measures eps_theta).
    mps = [mesh(verts[i, 0], verts[i, 1], verts[i, 2]) for i in vol_idx]

    def vp(cf):
        full = np.full(mesh.nv, np.nan)
        full[vol_idx] = [float(cf(mp)) for mp in mps]
        return full

    # Along-pipe arc-length ordering (inlet -> outlet) for the freezing-propagation
    # diagnostic: ice nucleates at the cold inlet and the crust should travel down
    # the helix in the flow direction.
    pipe_gvnrs, pipe_s, pipe_xyz = S.pipe_arclength(mesh, sim.pipe_mask, sim.inlet_vnr)
    mps_pipe = [mesh(p[0], p[1], p[2]) for p in pipe_xyz]
    THR = 0.02   # theta_i front threshold

    snap_Ts, snap_thi, snap_Tp, snap_thi_pipe, eps_theta = [], [], [], [], 0.0
    front_s = []
    for sv in snap_vecs:
        gfu.vec.data = sv.vec
        snap_Ts.append(gfu.components[1].vec.FV().NumPy()[:mesh.nv].copy() - 273.15)
        thi = vp(ti_cf)
        snap_thi.append(thi)
        snap_Tp.append(gfu.components[2].vec.FV().NumPy()[:mesh.nv][sim.pipe_mask] - 273.15)
        thsum = (thi + vp(tl_cf) + vp(ta_cf))[vol_idx]
        eps_theta = max(eps_theta, float(np.max(np.abs(thsum - S.phi))))
        thi_p = np.array([float(ti_cf(mp)) for mp in mps_pipe])  # theta_i along the pipe
        snap_thi_pipe.append(thi_p)
        above = pipe_s[thi_p > THR]
        front_s.append(float(above.max()) if above.size else 0.0)

    print("Ice-front propagation along the helix (arc-length from inlet):", flush=True)
    print(f"  pipe arc length = {pipe_s[-1]*1000:.0f} mm; theta_i front (>{THR}) per snapshot:",
          flush=True)
    for tt, fs in zip(snap_t, front_s):
        frac = 100.0 * fs / max(pipe_s[-1], 1e-9)
        print(f"    t={tt/3600:.3f}h ({tt:6.0f}s): front at s={fs*1000:6.0f} mm "
              f"({frac:5.1f}% down helix)", flush=True)

    os.makedirs(FIGDIR, exist_ok=True)
    # exact mesh sidecar: pairs with sol_dofs so any quantity is re-derivable offline
    # (Mesh(mesh_path) -> helix3d_common.setup -> GridFunction; set vec = sol_dofs[k];
    # evaluate any CF). netgen meshing is not bit-reproducible, so we must save THIS mesh.
    mesh_path = os.path.join(FIGDIR, f"fig_3d_helix_mesh_{label}.vol.gz")
    mesh.ngmesh.Save(mesh_path)
    out = os.path.join(FIGDIR, f"fig_3d_helix_data_{label}.npz")
    np.savez(
        out,
        # full-mesh soil vertices + connectivity + masks (Ts/thi full-length; mask soil)
        vx=verts[:, 0], vy=verts[:, 1], vz=verts[:, 2], tets=tets,
        vol_mask=sim.vol_mask, pipe_mask=sim.pipe_mask,
        snap_t=np.array(snap_t), snap_Ts=np.array(snap_Ts), snap_thi=np.array(snap_thi),
        # pipe vertices (px ~ flow direction) + fluid temperature
        px=verts[pipe_idx, 0], py=verts[pipe_idx, 1], pz=verts[pipe_idx, 2],
        snap_Tp=np.array(snap_Tp),
        # along-pipe arc-length ordering + theta_i for the propagation figure
        pipe_s=pipe_s, pipe_x=pipe_xyz[:, 0], pipe_y=pipe_xyz[:, 1], pipe_z=pipe_xyz[:, 2],
        snap_thi_pipe=np.array(snap_thi_pipe), front_s=np.array(front_s),
        # conservation closure (save-cadence histories + headline metrics)
        clo_t=closure["clo_t"], hist_E=closure["hist_E"], hist_W=closure["hist_W"],
        hist_FE=closure["hist_FE"], hist_FM=closure["hist_FM"],
        eps_E=closure["eps_E"], eps_M=closure["eps_M"],
        # FULL FEM solution: all DOFs (h|Ts|Tp product space) at EVERY step + the IC.
        # Re-derive any quantity offline with the .vol mesh sidecar (no rerun needed).
        sol_t=full_sol["sol_t"], sol_dofs=full_sol["sol_dofs"], fe_order=S.fe_order,
        mesh_file=os.path.basename(mesh_path),
        # metadata
        phi=S.phi, r_pipe=S.r_pipe, r_helix=a.r_helix, n_turns=a.n_turns, L=a.L,
        soil=a.soil, inlet_C=a.inlet_C, u_flow=a.u_flow, h_conv=a.h_conv,
        eps_theta=eps_theta, ndof=ndof, nvol=nvol, wall_s=wall,
    )
    maxthi = max((float(s[sim.vol_mask].max()) for s in snap_thi), default=0.0)
    sd = full_sol["sol_dofs"]
    print(f"Saved {out}", flush=True)
    print(f"Saved mesh sidecar {mesh_path}  | full sol_dofs shape={sd.shape} "
          f"({sd.nbytes/1e6:.0f} MB, float32, {len(full_sol['sol_t'])} steps incl IC)",
          flush=True)
    print(f"snap times[h]={[round(s/3600,3) for s in snap_t]}  maxThetaI={maxthi:.4f} "
          f"(phi={S.phi})  eps_theta={eps_theta:.3e}  eps_E={closure['eps_E']:.3e}  "
          f"eps_M={closure['eps_M']:.3e}", flush=True)


if __name__ == "__main__":
    main()
