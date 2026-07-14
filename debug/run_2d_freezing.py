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

"""Monitored production runner for the 2D freezing-front experiment.

Mirrors the notebook's solver + loop (validated config from the 3D spiral) but
logs every step live so we can watch dt / Newton behaviour and tune t_end / h_conv.

We store the FULL trajectory (T, theta_i, theta_l at a fixed sim-time cadence),
not a handful of baked-in snapshot times: the figure script selects whichever
instants it wants at plot time, so longer runs never need a rerun to re-pick
snapshots and a future moisture-migration panel (theta_l) needs no rerun either.
We ALSO log the ice-ring thickness (mean 0 C-isotherm radius minus pipe radius)
at EVERY accepted timestep (ring_t, ring_mm) -- the field cadence is too coarse
for a smooth growth curve, so the scalar metric is computed in-loop and stored.
Artifact: latex/paper/figures/fig_2d_freezing_front_data_<label>.npz

Usage: uv run python debug/run_2d_freezing.py [t_end_hours] [h_conv] [dt_max_ice] [soil] [h_top] [label]
  soil  : sandyloam | siltloam   (default sandyloam)
  h_top : top pressure head [m]  (default keeps the module value -2.0)
  label : output suffix; artifact -> fig_2d_freezing_front_data_<label>.npz (default = soil)
Thread cap via env NGS_THREADS (default 5); also set MKL_NUM_THREADS / OMP_NUM_THREADS to match.
Recording cadence via env SAVE_DT (default 30 s of simulated time).

Overnight production run (long t_end, both soils in parallel on a 20-core box):
  NGS_THREADS=8 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8 \
    uv run python debug/run_2d_freezing.py 4.0 500 3 sandyloam -2.0 sandyloam &
  NGS_THREADS=8 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8 \
    uv run python debug/run_2d_freezing.py 4.0 500 3 siltloam  -2.0 siltloam &
"""

import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.tri as mtri

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import debug_2d_freezing_smoke as S   # provides build_mesh, setup, safe_init, vverts, cf_verts

from ngsolve import (GridFunction, Parameter, TaskManager, VOL, SetNumThreads,
                     Integrate, InnerProduct, grad, ds, specialcf,
                     BoundaryFromVolumeCF, CoefficientFunction)
from ngsolve.solvers import Newton

T_END = float(sys.argv[1]) * 3600 if len(sys.argv) > 1 else 3.0 * 3600
if len(sys.argv) > 2:
    S.h_conv = float(sys.argv[2])      # override Robin coefficient used inside setup()
DT_MAX_ICE = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0

SOIL_PRESETS = {"sandyloam": S.SANDY_LOAM_SHARP, "siltloam": S.SILT_LOAM}
SOIL = sys.argv[4] if len(sys.argv) > 4 else "sandyloam"
S.soil_preset = SOIL_PRESETS[SOIL]     # read by S.setup() at call time
S.phi = S.soil_preset.phi              # used in artifact saving
if len(sys.argv) > 5:
    S.h_top = float(sys.argv[5])       # surface-suction BC (read by setup + safe_init)
LABEL = sys.argv[6] if len(sys.argv) > 6 else SOIL

T_RAMP = 300.0
FIGDIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                      "latex", "paper", "figures"))


def main():
    t0 = time.time()
    SetNumThreads(int(os.environ.get("NGS_THREADS", "5")))
    mesh = S.build_mesh()
    print(f"Mesh: {mesh.nv} vertices, {mesh.ne} elements; soil={SOIL} h_top={S.h_top} "
          f"phi={S.phi} h_conv={S.h_conv} dt_max_ice={DT_MAX_ICE} "
          f"t_end={T_END/3600:.2f} h label={LABEL}", flush=True)

    # mesh geometry + spatial index for the per-step ice-ring metric (built once)
    verts = np.array([mesh.vertices[i].point for i in range(mesh.nv)])
    vx, vy = verts[:, 0], verts[:, 1]
    tris = np.array([[v.nr for v in el.vertices] for el in mesh.Elements(VOL)], dtype=int)
    triang = mtri.Triangulation(vx, vy, tris)
    trifinder = triang.get_trifinder()
    ring_angles = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    ring_rr = np.linspace(S.r_pipe * 1.001, 0.45 * S.L_dom, 300)

    def ring_thickness_mm(T_C):
        """Mean 0 C-isotherm radius minus pipe radius [mm] from vertex T [deg C].
        Sampled on a 64-ray fan from the pipe centre; reuses the spatial index."""
        interp = mtri.LinearTriInterpolator(triang, T_C, trifinder=trifinder)
        radii = np.empty(ring_angles.size)
        for j, a in enumerate(ring_angles):
            Tr = np.asarray(interp(S.pipe_c[0] + ring_rr * np.cos(a),
                                   S.pipe_c[1] + ring_rr * np.sin(a)).filled(np.nan))
            below = np.where(Tr < 0.0)[0]
            radii[j] = ring_rr[below].max() if below.size else S.r_pipe
        return (float(np.mean(radii)) - S.r_pipe) * 1000.0
    dt_param = Parameter(0.1)
    T_pipe_param = Parameter(S.T_pipe_init)
    fes, fes_h, fes_T, R, R_stat, h_n, T_n, cons, pcf = S.setup(
        mesh, T_pipe_param, dt_param, with_pipe_robin=True)
    gfu = S.safe_init(fes, fes_h, fes_T)

    with TaskManager():
        code, nit = Newton(R_stat, gfu, freedofs=fes.FreeDofs(), maxerr=1e-8, maxit=20,
                           dampfactor=1.0, printing=False, inverse="pardiso")
    print(f"Stationary IC: code={code} nit={nit} "
          f"Tmin={S.vverts(gfu.components[1], mesh).min()-273.15:.3f}C", flush=True)
    h_n.vec.data = gfu.components[0].vec
    T_n.vec.data = gfu.components[1].vec

    # controller params (match notebook)
    dt, dt_min = 0.1, 1e-5
    dt_max_far, dt_max_ice = 300.0, DT_MAX_ICE
    eh_tgt = eT_tgt = 0.05
    eh_rej = eT_rej = 0.50
    safety, alpha_ctl = 0.9, 0.5

    # ---- full-trajectory recording (snapshot times chosen later, at plot time) ----
    save_dt = float(os.environ.get("SAVE_DT", "30.0"))
    tl_cf, ti_cf, ta_cf = cons.phase_fractions(gfu.components[0], gfu.components[1], pcf)
    ti_cf = ti_cf.Compile(); tl_cf = tl_cf.Compile(); ta_cf = ta_cf.Compile()
    mips = mesh(vx, vy)         # cached vertex eval points (geometry only)

    def _everts(cf):
        """EXACT vertex values of a CF (point-eval, no L2-projection overshoot at
        the sharp ice edge -- the projection inflates the phase-sum to ~0.35)."""
        return np.asarray(cf(mips)).ravel()

    # ---- conservation diagnostics (post-hoc, primal H1): energy + mass closure ----
    # Net outward boundary fluxes from the INDEPENDENT field reconstruction (not the
    # imposed BCs) so the closure is a genuine test, not exact-by-construction. The
    # material CFs (K, keff via pcf) are VOL-domainwise, so take their boundary trace.
    _hs, _Ts = gfu.components[0], gfu.components[1]
    _ez = CoefficientFunction((0, 1))
    qD_vec = (-cons.K(_hs, _Ts, pcf) * (grad(_hs) + _ez)).Compile()
    _cw = pcf.rho_c_l / pcf.rho_w
    jcond_vec = (-cons.keff(_hs, _Ts, pcf) * grad(_Ts)).Compile()   # conduction energy flux
    nrm = specialcf.normal(2)
    qD_n = InnerProduct(BoundaryFromVolumeCF(qD_vec), nrm)          # q_D . n  [m/s]
    jcond_n = InnerProduct(BoundaryFromVolumeCF(jcond_vec), nrm)    # conduction . n  [W/m]
    # Advective energy flux carries water-borne enthalpy; water crosses ONLY the top
    # (h Dirichlet). The other boundaries are no-flux for h, where the weakly-imposed
    # q.n is a small artifact -- times the ABSOLUTE temperature it would swamp the
    # closure, so advection is restricted to the top where the transport is physical.
    # Build it as a VOL vector (rho_w, c_w are domainwise CFs) and trace the whole
    # thing before dotting with the outward normal.
    jadv_vec = (pcf.rho_w * _cw * qD_vec * _Ts).Compile()          # advective flux [W/m^2]
    jadv_n = InnerProduct(BoundaryFromVolumeCF(jadv_vec), nrm)      # advection . n  [W/m]
    H_cf = cons.enthalpy(_hs, _Ts, pcf).Compile()
    thw_cf = tl_cf + ti_cf      # total water content theta_w = theta_l + theta_i

    # specialcf.normal points OUT of Omega on the rectangle edges but INTO the soil on
    # the pipe hole (netgen orients hole normals inward); the all-boundary integral
    # therefore carries the pipe term with the wrong sign, so subtract twice the pipe
    # contribution to flip it. Verified by the steady-state self-check (net flux ~0 at IC).
    def _outward(cf_n):
        return (Integrate(cf_n * ds, mesh)
                - 2.0 * Integrate(cf_n * ds("PipeBoundary"), mesh))

    def diag_EWF():
        """Stored enthalpy E [J/m], total water W [m^2], net OUTWARD energy flux
        FE [W/m] (conduction over the whole boundary + advection at the top), and
        net outward water flux FM [m^2/s] of the current solution."""
        return (Integrate(H_cf, mesh), Integrate(thw_cf, mesh),
                _outward(jcond_n) + Integrate(jadv_n * ds("top"), mesh),
                _outward(qD_n))

    # ---- recorded trajectory (fields + closure) at the SAVE cadence. The closure
    # integrals are the per-call cost, so they ride the save cadence, not every step;
    # the ice-ring curve below is the only true per-step quantity. ----
    rec_t, rec_T, rec_thi, rec_thl = [], [], [], []
    hist_E, hist_W, hist_FE, hist_FM = [], [], [], []
    eps_theta = 0.0

    def record(tc):
        nonlocal eps_theta
        thi, thl, tha = _everts(ti_cf), _everts(tl_cf), _everts(ta_cf)
        rec_t.append(tc)
        rec_T.append(S.vverts(gfu.components[1], mesh) - 273.15)
        rec_thi.append(thi.astype(np.float32)); rec_thl.append(thl.astype(np.float32))
        eps_theta = max(eps_theta, float(np.max(np.abs(thl + thi + tha - S.phi))))
        E, W, FE, FM = diag_EWF()
        hist_E.append(E); hist_W.append(W); hist_FE.append(FE); hist_FM.append(FM)

    record(0.0)                 # initial (stationary warm-pipe) state
    print(f"Closure self-check: |FE0|={abs(hist_FE[0]):.3e} W/m at stationary IC "
          f"(should be near 0: a steady state has zero net boundary flux)", flush=True)

    # ---- ice-ring growth curve: the ONE per-step quantity (cheap ray-fan interp on
    # the temperature field, one point at EVERY accepted step) + Newton iters/step. ----
    ring_t = [0.0]
    ring_mm = [ring_thickness_mm(S.vverts(gfu.components[1], mesh) - 273.15)]
    step_nit = [nit]            # stationary-solve iters as the t=0 entry

    t_save_next = save_dt

    gfu_backup = GridFunction(fes)
    t, step, fails, t_next = 0.0, 0, 0, T_END / 60.0
    n_reject = n_fail = 0

    print(f"{'step':>6} {'t[h]':>7} {'Tpipe':>7} {'dt[s]':>9} {'nit':>4} {'Tmin[C]':>9} "
          f"{'wall[s]':>8}", flush=True)
    while t < T_END:
        step += 1
        ramp = min(t / T_RAMP, 1.0)
        T_pipe_cur = S.T_pipe_init + (S.T_pipe_final - S.T_pipe_init) * ramp
        T_pipe_param.Set(T_pipe_cur)
        T_min_C = S.vverts(gfu.components[1], mesh).min() - 273.15
        if T_min_C > 0.5:
            dt_max_cur = dt_max_far
        elif T_min_C > 0.3:
            dt_max_cur = 10.0
        else:
            # From 0.3 C down through the 0 C crossing and into the frozen
            # regime, cap at dt_max_ice so the latent-heat crossing step stays
            # gentle (the fine mesh diverges on a ~10 s crossing step).
            dt_max_cur = dt_max_ice
        dt_trial = min(dt, dt_max_cur, T_END - t)
        dt_param.Set(dt_trial)
        gfu_backup.vec.data = gfu.vec
        with TaskManager():
            code, nit = Newton(R, gfu, freedofs=fes.FreeDofs(), maxerr=1e-6, maxit=20,
                               dampfactor=0.9, printing=False, inverse="pardiso")
        if code != 0:
            gfu.vec.data = gfu_backup.vec
            fails += 1; n_fail += 1
            dt = max(dt_min, 0.5 * dt_trial)
            if fails >= 8:
                print(f"ABORT step={step} t={t:.1f} Tmin={T_min_C:.3f}", flush=True)
                break
            continue
        h_new, T_new = S.vverts(gfu.components[0], mesh), S.vverts(gfu.components[1], mesh)
        h_old, T_old = S.vverts(h_n, mesh), S.vverts(T_n, mesh)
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
        h_n.vec.data = gfu.components[0].vec
        T_n.vec.data = gfu.components[1].vec
        fac_h = safety * (eh_tgt / eh) ** alpha_ctl if eh > 1e-12 else 2.0
        fac_T = safety * (eT_tgt / eT) ** alpha_ctl if eT > 1e-12 else 2.0
        dt = float(np.clip(dt * min(fac_h, fac_T, 2.0), dt_min, dt_max_cur))
        ring_t.append(t)
        ring_mm.append(ring_thickness_mm(T_new - 273.15))
        step_nit.append(nit)
        if t >= t_save_next - 1e-9:
            record(t)
            while t_save_next <= t + 1e-9:
                t_save_next += save_dt
        if step % 25 == 0 or t >= t_next:
            print(f"{step:6d} {t/3600:7.3f} {T_pipe_cur-273.15:7.2f} {dt_trial:9.4f} "
                  f"{nit:4d} {T_min_C:9.3f} {time.time()-t0:8.1f}", flush=True)
            if t >= t_next:
                t_next += T_END / 60.0

    if not rec_t or rec_t[-1] < t - 1e-9:
        record(t)               # ensure the final state is captured
    wall = time.time() - t0
    print(f"\nDONE t={t/3600:.3f}h steps={step} rejects={n_reject} fails={n_fail} "
          f"wall={wall:.1f}s frames={len(rec_t)}", flush=True)

    # ---- closure metrics (BE right-endpoint time-integral, 1D-runner convention) ----
    def _cumBE(y, x):
        """Cumulative backward-Euler (right-endpoint) integral: out[k]=sum y[i]*dx[i].
        Matches the implicit step so the flux integral lines up with the stored state
        (trapezoidal mismatches BE during fast freeze/thaw -> spurious closure spikes)."""
        out = np.zeros_like(y, dtype=float)
        out[1:] = np.cumsum(y[1:] * np.diff(x))
        return out

    ct = np.asarray(rec_t)                # closure/field save-time axis
    hE, hW = np.asarray(hist_E), np.asarray(hist_W)
    hFE, hFM = np.asarray(hist_FE), np.asarray(hist_FM)
    dE = hE - hE[0]                       # stored-enthalpy change [J/m]
    dW = hW - hW[0]                       # total-water change [m^2]
    eps_E = float(np.max(np.abs(dE - _cumBE(-hFE, ct))) / (np.max(np.abs(dE)) + 1e-30))
    eps_M = float(np.max(np.abs(dW - _cumBE(-hFM, ct))) / (np.max(np.abs(hW)) + 1e-30))
    n_it_mean = float(np.mean(step_nit[1:])) if len(step_nit) > 1 else float("nan")
    n_it_max = int(np.max(step_nit[1:])) if len(step_nit) > 1 else 0

    # ---- artifact (full trajectory; figure selects snapshot times at plot time) ----
    # geometry arrays (vx, vy, tris) were built once up front and are reused here.
    snap_t = np.array(rec_t)
    snap_T = np.array(rec_T, dtype=np.float32)
    snap_thi = np.array(rec_thi, dtype=np.float32)
    snap_thl = np.array(rec_thl, dtype=np.float32)
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, f"fig_2d_freezing_front_data_{LABEL}.npz")
    np.savez_compressed(
        out, vx=vx, vy=vy, tris=tris, snap_t=snap_t, snap_T=snap_T,
        snap_thi=snap_thi, snap_thl=snap_thl, phi=S.phi, r_pipe=S.r_pipe,
        pipe_cx=S.pipe_c[0], pipe_cy=S.pipe_c[1], L=S.L_dom, eps_theta=eps_theta,
        h_top=S.h_top, soil=SOIL, save_dt=save_dt,
        # per-step ice-ring curve + Newton iters (the only true per-step quantities)
        ring_t=np.asarray(ring_t), ring_mm=np.array(ring_mm, dtype=np.float32),
        step_nit=np.asarray(step_nit, dtype=int),
        # conservation histories at the SAVE cadence (time axis = snap_t) + headline metrics
        hist_E=hE, hist_W=hW, hist_FE=hFE, hist_FM=hFM,
        eps_E=eps_E, eps_M=eps_M, n_it_mean=n_it_mean, n_it_max=n_it_max,
        n_steps=step, n_reject=n_reject, n_fail=n_fail, wall_s=wall)
    print(f"Saved {out}  ({len(snap_t)} frames @ {save_dt:.0f}s cadence, "
          f"{len(ring_t)} per-step ring points; final ring {ring_mm[-1]:.1f} mm)", flush=True)
    print(f"t range[h]=[{snap_t.min()/3600:.3f}, {snap_t.max()/3600:.3f}]  "
          f"maxThetaI={float(snap_thi.max()):.4f}  eps_theta={eps_theta:.3e}", flush=True)
    print(f"CLOSURE: eps_E={eps_E:.3e}  eps_M={eps_M:.3e}  "
          f"n_it mean={n_it_mean:.2f} max={n_it_max}", flush=True)


if __name__ == "__main__":
    main()
