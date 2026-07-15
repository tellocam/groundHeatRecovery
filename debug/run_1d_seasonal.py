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

"""Seasonal-cycle 1D soil column for paper section 3.3 (no pipe).

A 1D vertical column (depth L, surface at the TOP x=L, bottom at x=0) under
sinusoidal annual surface temperature with a geothermal Neumann flux at depth.
We reuse the proven coupled Richards + soil-heat + ice config (ConstitutiveSmooth,
z-up gravity, crossing-aware adaptive Backward Euler, rollback-on-fail) from the
2D/3D runners, dropped to one dimension and with the pipe removed.

The surface forcing carries the whole narrative: the latent-heat plateau and the
frost-depth difference between the full model and the "without phase change" twin
(--no_pc, eq:nopc -> ConstitutiveSmooth(freezing=False)).

This script runs ONE column (with or without phase change) per invocation and
writes a diagnostics .npz. The figure script combines the two twins later.

Usage:
  uv run python debug/run_1d_seasonal.py --smoke            # ~150 d, no spin-up
  uv run python debug/run_1d_seasonal.py --no_pc --smoke    # the twin
  uv run python debug/run_1d_seasonal.py --days 1095 --spinup_days 365 --label pc
Thread cap via env NGS_THREADS (default 4).
"""

import argparse
import os
import time
import numpy as np

from ngsolve import (
    H1, Mesh, GridFunction, BilinearForm, CoefficientFunction, Parameter,
    InnerProduct, grad, dx, ds, TaskManager, L2, SetNumThreads, Integrate,
    exp, x as x_cf,
)
from ngsolve.solvers import Newton
from netgen.meshing import Mesh as NetgenMesh, MeshPoint, Pnt, Element1D, Element0D

from local_ngsolve_utils import (
    ConstitutiveSmooth, make_params_cf, material_indicators,
    SANDY_LOAM_SHARP, SILT_LOAM,
)

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import resolve_figdir   # noqa: E402

FIGDIR = resolve_figdir(__file__)
DAY = 86400.0
TAU = 365.25 * DAY                     # annual period [s]
SOILS = {"sandyloam": SANDY_LOAM_SHARP, "siltloam": SILT_LOAM}

# Solver knobs carried over unchanged from the validated 2D/3D config.
EPS_SMOOTH, EPS_THETA, EPS_LATENT = 0.05, 0.001, 0.2
FE_ORDER = 2
# Daily snapshots are evaluated on a depth grid this many segments fine -- well
# below the element size -- so the order-2 solution's sub-element shape is captured.
# The near-binary ice front then renders its true (smooth) profile instead of a
# per-element staircase. Graded like the mesh (see build below).
N_SNAP_Z = 300


# ---------------------------------------------------------------------------
# Mesh: 1D column graded fine near the surface (top), coarse at depth.
# ---------------------------------------------------------------------------
def build_mesh(L, n_elem, beta):
    """Graded 1D mesh on (0, L); element size shrinks toward the surface x=L.

    x = L*(1 - (1 - s)^beta), s = i/n in [0,1]; beta>1 clusters nodes near x=L.
    Returns (mesh, x_top_node) where the surface is the max-x boundary vertex.
    """
    ng = NetgenMesh(dim=1)
    pnts = []
    for i in range(n_elem + 1):
        s = i / n_elem
        xi = L * (1.0 - (1.0 - s) ** beta)
        pnts.append(ng.Add(MeshPoint(Pnt(xi, 0, 0))))
    for i in range(n_elem):
        ng.Add(Element1D([pnts[i], pnts[i + 1]], index=1))
    ng.Add(Element0D(pnts[0], index=1))    # bottom (x=0)
    ng.Add(Element0D(pnts[-1], index=2))   # top / surface (x=L)
    ng.SetBCName(0, "bottom")
    ng.SetBCName(1, "top")
    return Mesh(ng)


def vverts(gf, mesh):
    """Vertex DOF values (first mesh.nv DOFs are vertex DOFs for H1)."""
    return gf.vec.FV().NumPy()[:mesh.nv].copy()


# ---------------------------------------------------------------------------
# Weak forms (transient + stationary IC), mirroring the 2D runner sans pipe.
# ---------------------------------------------------------------------------
def setup(mesh, soil_preset, dt_param, q_geo, freezing, h_bot_mode,
          duty_xc=None, duty_sigma=0.15):
    presets = {"default": soil_preset}
    pcf = make_params_cf(mesh, presets, require_all=False, default=soil_preset)
    cons = ConstitutiveSmooth(
        closure="unsat_freezing", fast_per_material=True,
        presets=presets, indicators=material_indicators(mesh, presets),
        eps_smooth=EPS_SMOOTH, eps_theta=EPS_THETA, eps_latent=EPS_LATENT,
        freezing=freezing,
    )

    fes_h = H1(mesh, order=FE_ORDER, dirichlet="top")
    fes_T = H1(mesh, order=FE_ORDER, dirichlet="top")
    fes = fes_h * fes_T
    (u_h, u_T), (v_h, v_T) = fes.TnT()

    ez = CoefficientFunction((1,))            # vertical unit, points UP (x is up)
    K_cf = cons.K(u_h, u_T, pcf).Compile()
    q_D = -K_cf * (grad(u_h) + ez)
    k_eff = cons.keff(u_h, u_T, pcf).Compile()
    C_cf = cons.dtheta_l(u_h, u_T, pcf)[0].Compile()

    rho_w, Lf = pcf.rho_w, pcf.Lf
    c_w = pcf.rho_c_l / rho_w

    h_n = GridFunction(fes_h, name="h_n")
    T_n = GridFunction(fes_T, name="T_n")
    H_new = cons.enthalpy(u_h, u_T, pcf).Compile()
    H_old = cons.enthalpy(h_n, T_n, pcf)

    # bottom h BC: "sealed" -> natural zero-flux (nothing added); "drain" ->
    # unit-gradient free drainage q.n = K (gravity only, grad h = 0 at bottom).
    R = BilinearForm(fes, symmetric=False)
    R += C_cf * (u_h - h_n) / dt_param * v_h * dx
    R += InnerProduct(K_cf * grad(u_h), grad(v_h)) * dx
    R += K_cf * InnerProduct(ez, grad(v_h)) * dx
    R += (H_new - H_old) / dt_param * v_T * dx
    R += k_eff * InnerProduct(grad(u_T), grad(v_T)) * dx
    R += -rho_w * c_w * InnerProduct(q_D * u_T, grad(v_T)) * dx
    R += -q_geo * v_T * ds("bottom")

    # Active-duty heat exchange (1D heat-exchanger proxy): a volumetric source
    # over a narrow band at the collector depth, normalized so int(g)dx = 1 ->
    # duty_P [W/m^2] is the depth-integrated power. duty_P>0 injects (summer
    # charge), <0 extracts (winter discharge). Zero when no collector requested.
    duty_P = Parameter(0.0)
    g_bump = CoefficientFunction(0.0)
    if duty_xc is not None:
        raw = exp(-0.5 * ((x_cf - duty_xc) / duty_sigma) ** 2)
        g_bump = raw / Integrate(raw, mesh)
        R += -duty_P * g_bump * v_T * dx

    R_stat = BilinearForm(fes, symmetric=False)
    R_stat += InnerProduct(K_cf * grad(u_h), grad(v_h)) * dx
    R_stat += K_cf * InnerProduct(ez, grad(v_h)) * dx
    R_stat += k_eff * InnerProduct(grad(u_T), grad(v_T)) * dx
    R_stat += -rho_w * c_w * InnerProduct(q_D * u_T, grad(v_T)) * dx
    R_stat += -q_geo * v_T * ds("bottom")

    return fes, fes_h, fes_T, R, R_stat, h_n, T_n, cons, pcf, duty_P, g_bump


def setup_mixed(mesh, soil_preset, dt_param, q_geo, freezing, h_top,
                duty_xc=None, duty_sigma=0.15):
    """Dual-mixed water formulation (docs/21 sec 5A): the Darcy flux q is a
    PRIMARY unknown in H1 (= the 1D RT/continuous-Lagrange flux), the head h is
    DISCONTINUOUS in L2(order-1), and the water balance is imposed in
    conservation form d_t(theta_w) + dq/dx = 0 -> LOCAL (element-wise) mass
    conservation, so eps_M sits at machine precision. Heat keeps the enthalpy
    H1 form (advection now carried by the primary flux q).

    BC roles swap vs the primal scheme: the Dirichlet head at the surface enters
    NATURALLY through a boundary term (h is L2, no trace to constrain), while the
    sealed-bottom flux q=0 becomes an ESSENTIAL condition on the H1 flux space.
    """
    presets = {"default": soil_preset}
    pcf = make_params_cf(mesh, presets, require_all=False, default=soil_preset)
    cons = ConstitutiveSmooth(
        closure="unsat_freezing", fast_per_material=True,
        presets=presets, indicators=material_indicators(mesh, presets),
        eps_smooth=EPS_SMOOTH, eps_theta=EPS_THETA, eps_latent=EPS_LATENT,
        freezing=freezing,
    )

    fes_q = H1(mesh, order=FE_ORDER, dirichlet="bottom")   # flux; sealed q=0 essential
    fes_h = L2(mesh, order=FE_ORDER - 1)                   # head, discontinuous
    fes_T = H1(mesh, order=FE_ORDER, dirichlet="top")
    fes = fes_q * fes_h * fes_T
    (u_q, u_h, u_T), (v_q, v_h, v_T) = fes.TnT()

    def dxv(f):                          # 1D scalar x-derivative
        return grad(f)[0]

    K_cf = cons.K(u_h, u_T, pcf).Compile()
    Kinv = (1.0 / K_cf).Compile()
    k_eff = cons.keff(u_h, u_T, pcf).Compile()
    rho_w, Lf = pcf.rho_w, pcf.Lf
    c_w = pcf.rho_c_l / rho_w

    h_n = GridFunction(fes_h, name="h_n")
    T_n = GridFunction(fes_T, name="T_n")
    tl_new, ti_new, _ = cons.phase_fractions(u_h, u_T, pcf)
    tl_old, ti_old, _ = cons.phase_fractions(h_n, T_n, pcf)
    thw_new = (tl_new + ti_new).Compile()      # total water theta_w = theta_l+theta_i
    thw_old = (tl_old + ti_old)
    H_new = cons.enthalpy(u_h, u_T, pcf).Compile()
    H_old = cons.enthalpy(h_n, T_n, pcf)

    # (1) Darcy resistivity  K^{-1} q + dh/dx + e_z = 0, h in L2 -> integrate the
    #     dh/dx term by parts; the surface Dirichlet head reappears as +h_top*v_q
    #     on the top boundary (e_z = +1 since z points up, gravity acts down).
    R = BilinearForm(fes, symmetric=False)
    R += Kinv * u_q * v_q * dx
    R += -u_h * dxv(v_q) * dx
    R += 1.0 * v_q * dx
    R += h_top * v_q * ds("top")
    # (2) Water mass conservation d_t theta_w + dq/dx = 0, tested with L2 head test
    R += (thw_new - thw_old) / dt_param * v_h * dx
    R += dxv(u_q) * v_h * dx
    # (3) Heat (enthalpy), advection carried by the primary flux q
    R += (H_new - H_old) / dt_param * v_T * dx
    R += k_eff * dxv(u_T) * dxv(v_T) * dx
    R += -rho_w * c_w * u_q * u_T * dxv(v_T) * dx
    R += -q_geo * v_T * ds("bottom")

    duty_P = Parameter(0.0)
    g_bump = CoefficientFunction(0.0)
    if duty_xc is not None:
        raw = exp(-0.5 * ((x_cf - duty_xc) / duty_sigma) ** 2)
        g_bump = raw / Integrate(raw, mesh)
        R += -duty_P * g_bump * v_T * dx

    # stationary IC: drop the transient terms; steady mass balance dq/dx = 0.
    R_stat = BilinearForm(fes, symmetric=False)
    R_stat += Kinv * u_q * v_q * dx
    R_stat += -u_h * dxv(v_q) * dx
    R_stat += 1.0 * v_q * dx
    R_stat += h_top * v_q * ds("top")
    R_stat += dxv(u_q) * v_h * dx
    R_stat += k_eff * dxv(u_T) * dxv(v_T) * dx
    R_stat += -rho_w * c_w * u_q * u_T * dxv(v_T) * dx
    R_stat += -q_geo * v_T * ds("bottom")

    return fes, fes_q, fes_h, fes_T, R, R_stat, h_n, T_n, cons, pcf, duty_P, g_bump


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=1095.0)     # 3 yr default
    ap.add_argument("--spinup_days", type=float, default=365.0)
    ap.add_argument("--no_pc", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--L", type=float, default=10.0)
    ap.add_argument("--n_elem", type=int, default=80)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--h_top", type=float, default=-2.0)
    ap.add_argument("--h_bot_mode", choices=["sealed", "drain"], default="sealed")
    ap.add_argument("--soil", choices=list(SOILS), default="sandyloam")
    ap.add_argument("--scheme", choices=["primal", "mixed"], default="primal")
    ap.add_argument("--T_mean_C", type=float, default=4.0)
    ap.add_argument("--dT_pp", type=float, default=24.0)      # peak-to-peak [K]
    ap.add_argument("--min_day", type=float, default=31.0)    # surface min (Feb 1)
    ap.add_argument("--q_geo", type=float, default=0.075)
    ap.add_argument("--dt_max_h", type=float, default=6.0)    # far-field dt cap [h]
    ap.add_argument("--dt_max_ice_h", type=float, default=0.5)
    # active-duty heat-exchanger proxy (off when amplitude 0)
    ap.add_argument("--duty_Wm2", type=float, default=0.0)    # seasonal duty amplitude
    ap.add_argument("--duty_depth", type=float, default=1.5)  # collector depth [m]
    ap.add_argument("--duty_sigma", type=float, default=0.15) # band half-width [m]
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    if args.smoke:
        args.days, args.spinup_days = 150.0, 0.0
    label = args.label or ("nopc" if args.no_pc else "pc")
    freezing = not args.no_pc
    soil = SOILS[args.soil]
    phi = soil.phi

    SetNumThreads(int(os.environ.get("NGS_THREADS", "4")))
    t0 = time.time()

    T_mean = args.T_mean_C + 273.15
    amp = 0.5 * args.dT_pp
    phi0 = -np.pi / 2.0 - 2.0 * np.pi * args.min_day / 365.25

    def T_surf(t):                       # surface Dirichlet temperature [K]
        return T_mean + amp * np.sin(2.0 * np.pi * t / TAU + phi0)

    mesh = build_mesh(args.L, args.n_elem, args.beta)
    xv = np.array([mesh.vertices[i].point[0] for i in range(mesh.nv)])
    top_vnr = int(np.argmax(xv))
    order = np.argsort(xv)               # ascending x for profile output
    dxs = np.diff(np.sort(xv))
    depth = args.L - xv                  # depth below surface [m] (vertex-aligned)
    # Dense snapshot grid, graded like the mesh (clusters at the surface x=L) but
    # N_SNAP_Z >> n_elem segments, so daily profiles resolve the order-2 sub-element
    # shape of the sharp ice front rather than the bare per-element staircase.
    s_eval = np.arange(N_SNAP_Z + 1) / N_SNAP_Z
    x_eval = args.L * (1.0 - (1.0 - s_eval) ** args.beta)   # ascending x (bottom->surface)
    depth_snap = args.L - x_eval                            # snapshot depth axis [m]
    probe_depths = np.array([0.05, 0.10, 0.20, 0.40, 0.70, 1.0])
    probe_idx = np.array([int(np.argmin(np.abs(depth - pd))) for pd in probe_depths])
    probe_depths = depth[probe_idx]      # actual nearest-vertex depths
    print(f"Mesh: {mesh.nv} verts, {mesh.ne} elems; dx in "
          f"[{dxs.min()*1000:.2f}, {dxs.max()*1000:.1f}] mm (top->bottom); "
          f"soil={args.soil} freezing={freezing} h_top={args.h_top} "
          f"h_bot={args.h_bot_mode} label={label}", flush=True)
    print(f"Forcing: T_mean={args.T_mean_C}C amp={amp}K -> surface in "
          f"[{args.T_mean_C-amp:.1f}, {args.T_mean_C+amp:.1f}]C, min@day {args.min_day}; "
          f"days={args.days} spinup={args.spinup_days}", flush=True)

    dt_param = Parameter(1.0)
    duty_on = abs(args.duty_Wm2) > 0.0
    duty_xc = (args.L - args.duty_depth) if duty_on else None
    if args.scheme == "mixed":
        if args.h_bot_mode != "sealed":
            print("ABORT: mixed scheme supports only --h_bot_mode sealed", flush=True)
            return
        iq, ih, iT = 0, 1, 2             # component order: flux, head, temperature
        (fes, fes_q, fes_h, fes_T, R, R_stat, h_n, T_n, cons, pcf,
         duty_P, g_bump) = setup_mixed(
            mesh, soil, dt_param, args.q_geo, freezing, args.h_top,
            duty_xc=duty_xc, duty_sigma=args.duty_sigma)
    else:
        iq, ih, iT = None, 0, 1          # component order: head, temperature
        fes, fes_h, fes_T, R, R_stat, h_n, T_n, cons, pcf, duty_P, g_bump = setup(
            mesh, soil, dt_param, args.q_geo, freezing, args.h_bot_mode,
            duty_xc=duty_xc, duty_sigma=args.duty_sigma)
    # duty schedule: P(t) = A sin(2pi t/tau + phi0), same phase as surface T ->
    # injects in summer (charge), extracts in winter (discharge).
    def duty_power(t):
        return args.duty_Wm2 * np.sin(2.0 * np.pi * t / TAU + phi0) if duty_on else 0.0
    if duty_on:
        print(f"Duty: A={args.duty_Wm2} W/m2 @ depth={args.duty_depth}m "
              f"sigma={args.duty_sigma}m (inject summer / extract winter)", flush=True)

    # ---- stationary IC consistent with the surface forcing at t=0 ----
    # IC = stationary solve with the surface held at the annual MEAN (table 3.3):
    # the deep column must sit at ~T_mean (its long-term average), not at the cold
    # t=0 surface value -- 10 m of soil barely communicates with the surface within
    # the discarded spin-up year, so anchoring the IC at T_mean is what makes the
    # deep profile physical. The step-1 surface drop to T_surf(0) is absorbed by
    # the spin-up.
    h_bot_guess = args.h_top + args.L                 # hydrostatic guess
    h_lin = args.h_top + (h_bot_guess - args.h_top) * (args.L - x_cf) / args.L
    T_lin = T_mean + 0.5 * (args.L - x_cf) / args.L   # ~mean, slight geothermal tilt
    gf_h, gf_T = GridFunction(fes_h), GridFunction(fes_T)
    gf_h.Set(h_lin)
    gf_T.Set(T_lin)
    gfu = GridFunction(fes, name="sol")
    gfu.components[ih].vec.data = gf_h.vec             # flux (mixed) stays 0 initially
    gfu.components[iT].vec.data = gf_T.vec
    gfu.components[iT].vec[top_vnr] = T_mean           # safe direct-DOF Dirichlet

    with TaskManager():
        code, nit = Newton(R_stat, gfu, freedofs=fes.FreeDofs(), maxerr=1e-8,
                           maxit=30, dampfactor=1.0, printing=False, inverse="pardiso")
    # head is L2 (no vertex DOFs) in the mixed scheme -> point-evaluate it
    Tic = vverts(gfu.components[iT], mesh) - 273.15
    hic = (vverts(gfu.components[ih], mesh) if args.scheme == "primal"
           else np.array([float(gfu.components[ih](mesh(xv[i]))) for i in range(mesh.nv)]))
    print(f"Stationary IC: code={code} nit={nit} "
          f"T[{Tic.min():.2f},{Tic.max():.2f}]C h[{hic.min():.2f},{hic.max():.2f}]m "
          f"wall={time.time()-t0:.1f}s", flush=True)
    if code != 0:
        print("ABORT: stationary IC did not converge", flush=True)
        return
    h_n.vec.data = gfu.components[ih].vec
    T_n.vec.data = gfu.components[iT].vec

    # ---- transient loop (crossing-aware adaptive BE, rollback-on-fail) ----
    T_END = args.days * DAY
    dt, dt_min = 1.0, 1e-4
    dt_max_far = args.dt_max_h * 3600.0
    dt_max_ice = args.dt_max_ice_h * 3600.0
    eh_tgt = eT_tgt = 0.05
    eh_rej = eT_rej = 0.50
    safety, alpha_ctl = 0.9, 0.5

    _hs, _Ts = gfu.components[ih], gfu.components[iT]
    tl_cf, _, ta_cf = cons.phase_fractions(_hs, _Ts, pcf)
    ti_cf = cons.phase_fractions(_hs, _Ts, pcf)[1]
    # Energy-balance diagnostics: stored enthalpy E=int H dx [J/m^2], the consistent
    # surface heat flux read off as the reaction at the top (Dirichlet) T node
    # [W/m^2], and the depth-integrated liquid content [m] for the latent fraction.
    H_cf_diag = cons.enthalpy(_hs, _Ts, pcf)
    # global index of the top T DOF (T component is offset by the spaces before it)
    t_offset = (fes_q.ndof + fes_h.ndof) if args.scheme == "mixed" else fes_h.ndof
    top_T_global = t_offset + top_vnr
    res = gfu.vec.CreateVector()
    # Independent surface energy flux j_T.n at x=L (conduction + advection). In the
    # mixed scheme the Darcy flux is a primary unknown (q); in the primal scheme it
    # is reconstructed from the head. Both give a scalar vertical flux [m/s].
    _ez = CoefficientFunction((1,))
    if args.scheme == "mixed":
        qD_scalar = gfu.components[iq]
    else:
        qD_scalar = (-cons.K(_hs, _Ts, pcf) * (grad(_hs) + _ez))[0]
    _cw = pcf.rho_c_l / pcf.rho_w
    jT_top_cf = -cons.keff(_hs, _Ts, pcf) * grad(_Ts)[0] + pcf.rho_w * _cw * qD_scalar * _Ts
    x_top = float(xv[top_vnr])
    # Water-mass diagnostics for the mass-closure check eps_M (\cref{eq:mass_closure}):
    # total water content theta_w = theta_l + theta_i [-] (air carries no water) and
    # the outward Darcy water flux q.n at the surface [m/s] (bottom is sealed -> 0).
    theta_w_cf = tl_cf + ti_cf
    qw_top_cf = qD_scalar
    # full-field snapshot quantities: hydraulic + thermal conductivity (the rest
    # of the saved state -- h, T, q, theta_l/i/a, enthalpy -- is already to hand).
    K_diag = cons.K(_hs, _Ts, pcf)
    keff_diag = cons.keff(_hs, _Ts, pcf)

    def vp(cf):                          # exact point-eval at vertices
        return np.array([float(cf(mesh(xv[i]))) for i in range(mesh.nv)])

    def vpf(cf):                         # dense point-eval on the snapshot grid
        return np.array([float(cf(mesh(xi))) for xi in x_eval])

    def hverts(field):                   # head at vertices (L2 in mixed -> point-eval)
        return vverts(field, mesh) if args.scheme == "primal" else vp(field)

    # history (sampled at accepted steps; 1D is cheap so keep all)
    hist_t, hist_Tsurf, hist_Tmin, hist_frost, hist_ice, hist_thimax = (
        [], [], [], [], [], [])
    hist_E, hist_qsurf, hist_thl, hist_Tprobe, hist_jT = [], [], [], [], []
    # water-mass closure + active-duty energy histories
    hist_Wtot, hist_qw_top, hist_dutyP = [], [], []
    duty_E = 0.0                          # cumulative duty energy delivered [J/m^2]
    # daily profile snapshots -> smooth depth-time contours (1D is cheap). We store
    # the FULL depth-resolved state at each snapshot (not just the figure inputs) so
    # any other figure / surrogate-training target can be derived offline without a
    # re-run: head h [m], temperature T [C], Darcy flux q [m/s], phase fractions
    # theta_l/i/a [-], hydraulic K [m/s], thermal keff [W/mK], enthalpy H [J/m^3].
    # Sampled on the dense x_eval grid (see above) to expose the order-2 front shape.
    snap_every = DAY
    snap_next = 0.0
    snap_t, snap_prof_T, snap_prof_tl, snap_prof_ti = [], [], [], []
    snap_prof_h, snap_prof_q, snap_prof_ta = [], [], []
    snap_prof_K, snap_prof_keff, snap_prof_H = [], [], []
    # profile at the single deepest-frost instant of the measured window (the
    # monthly snapshots are too coarse to catch the few-day frost-depth peak)
    mf_frost, mf_t = 0.0, 0.0
    mf_T = np.zeros(len(x_eval)); mf_tl = np.zeros(len(x_eval)); mf_ti = np.zeros(len(x_eval))

    gfu_backup = GridFunction(fes)
    t, step, fails, n_reject, n_fail = 0.0, 0, 0, 0, 0
    eps_theta = 0.0
    t_log = T_END / 80.0

    print(f"{'step':>6} {'t[d]':>8} {'Tsurf':>7} {'dt[h]':>8} {'nit':>4} "
          f"{'Tmin[C]':>8} {'frost[m]':>8} {'thi_max':>7} {'wall[s]':>8}", flush=True)
    while t < T_END:
        step += 1
        T_top_cur = T_surf(t + dt)       # value at the END of the step (implicit)
        T_min_C = vverts(gfu.components[iT], mesh).min() - 273.15
        if T_min_C > 0.5:
            dt_max_cur = dt_max_far
        elif T_min_C > 0.3:
            dt_max_cur = min(dt_max_far, 3600.0)
        else:
            dt_max_cur = dt_max_ice
        dt_trial = min(dt, dt_max_cur, T_END - t)
        dt_param.Set(dt_trial)
        T_top_cur = T_surf(t + dt_trial)
        duty_P_cur = duty_power(t + dt_trial)          # implicit: end-of-step power
        duty_P.Set(duty_P_cur)
        gfu.components[iT].vec[top_vnr] = T_top_cur     # update Dirichlet (safe)
        gfu_backup.vec.data = gfu.vec
        with TaskManager():
            code, nit = Newton(R, gfu, freedofs=fes.FreeDofs(), maxerr=1e-6,
                               maxit=20, dampfactor=0.9, printing=False,
                               inverse="pardiso")
        if code != 0:
            gfu.vec.data = gfu_backup.vec
            fails += 1; n_fail += 1
            dt = max(dt_min, 0.5 * dt_trial)
            if fails >= 8:
                print(f"ABORT step={step} t={t/DAY:.2f}d Tmin={T_min_C:.3f}", flush=True)
                break
            continue
        h_new = hverts(gfu.components[ih])
        T_new = vverts(gfu.components[iT], mesh)
        h_old = hverts(h_n)
        T_old = vverts(T_n, mesh)
        eh = np.abs(h_new - h_old).max() / (np.abs(h_old).max() + 1e-6)
        eT = np.abs(T_new - T_old).max() / (np.abs(T_old).max() + 1e-6)
        if eh > eh_rej or eT > eT_rej:
            gfu.vec.data = gfu_backup.vec
            fails += 1; n_reject += 1
            dt = max(dt_min, 0.5 * dt_trial)
            if fails >= 8:
                print(f"ABORT(reject) step={step} t={t/DAY:.2f}d", flush=True)
                break
            continue
        fails = 0
        t += dt_trial
        # energy diagnostics use the OLD h_n/T_n still embedded in R, so evaluate
        # the surface-flux reaction and the integrals BEFORE rolling them forward.
        R.Apply(gfu.vec, res)
        qsurf = res[top_T_global]                 # consistent surface heat flux [W/m^2]
        E_now = Integrate(H_cf_diag, mesh)        # stored enthalpy [J/m^2]
        thl_now = Integrate(tl_cf, mesh)          # depth-integrated liquid [m]
        jT_now = float(jT_top_cf(mesh(x_top)))    # independent surface flux [W/m^2]
        Wtot_now = Integrate(theta_w_cf, mesh)    # total water content int theta_w [m]
        qw_top_now = float(qw_top_cf(mesh(x_top)))  # outward surface water flux [m/s]
        h_n.vec.data = gfu.components[ih].vec
        T_n.vec.data = gfu.components[iT].vec

        TC = T_new - 273.15
        frozen = TC < 0.0
        frost = float(depth[frozen].max()) if frozen.any() else 0.0
        thi = vp(ti_cf)
        ice_int = float(np.trapezoid(thi[order], xv[order]))   # depth-integrated ice
        thi_max = float(thi.max())
        hist_t.append(t); hist_Tsurf.append(T_top_cur - 273.15)
        hist_Tmin.append(TC.min()); hist_frost.append(frost)
        hist_ice.append(ice_int); hist_thimax.append(thi_max)
        hist_E.append(E_now); hist_qsurf.append(qsurf); hist_thl.append(thl_now)
        hist_jT.append(jT_now)
        hist_Wtot.append(Wtot_now); hist_qw_top.append(qw_top_now)
        hist_dutyP.append(duty_P_cur)
        duty_E += duty_P_cur * dt_trial           # cumulative duty energy [J/m^2]
        hist_Tprobe.append((T_new - 273.15)[probe_idx])
        if t >= args.spinup_days * DAY:
            tl, ta = vp(tl_cf), vp(ta_cf)
            eps_theta = max(eps_theta, float(np.max(np.abs(tl + thi + ta - phi))))
            if frost > mf_frost:
                mf_frost, mf_t = frost, t
                mf_T = vpf(_Ts) - 273.15; mf_tl = vpf(tl_cf); mf_ti = vpf(ti_cf)

        fac_h = safety * (eh_tgt / eh) ** alpha_ctl if eh > 1e-12 else 2.0
        fac_T = safety * (eT_tgt / eT) ** alpha_ctl if eT > 1e-12 else 2.0
        grow_cap = 1.25 if dt_max_cur <= dt_max_ice + 1e-9 else 2.0
        dt = float(np.clip(dt * min(fac_h, fac_T, grow_cap), dt_min, dt_max_cur))

        if t >= snap_next:
            snap_t.append(t)
            snap_prof_T.append(vpf(_Ts) - 273.15)
            snap_prof_tl.append(vpf(tl_cf))
            snap_prof_ti.append(vpf(ti_cf))
            # full depth-resolved state for offline re-figuring / surrogate targets
            snap_prof_h.append(vpf(_hs))         # point-eval: H1 (primal) or L2 (mixed)
            snap_prof_q.append(vpf(qD_scalar))
            snap_prof_ta.append(vpf(ta_cf))
            snap_prof_K.append(vpf(K_diag))
            snap_prof_keff.append(vpf(keff_diag))
            snap_prof_H.append(vpf(H_cf_diag))
            snap_next += snap_every
        if step % 200 == 0 or t >= t_log:
            print(f"{step:6d} {t/DAY:8.2f} {T_top_cur-273.15:7.2f} {dt_trial/3600:8.3f} "
                  f"{nit:4d} {TC.min():8.3f} {frost:8.3f} {thi_max:7.4f} "
                  f"{time.time()-t0:8.1f}", flush=True)
            if t >= t_log:
                t_log += T_END / 80.0

    wall = time.time() - t0
    print(f"\nDONE t={t/DAY:.2f}d steps={step} rejects={n_reject} fails={n_fail} "
          f"wall={wall:.1f}s ({wall/60:.1f}min) snaps={len(snap_t)}", flush=True)
    hist_frost = np.array(hist_frost)
    hist_ice = np.array(hist_ice)
    imax = int(np.argmax(hist_ice)) if len(hist_ice) else 0
    print(f"max frost depth={hist_frost.max() if len(hist_frost) else 0:.3f} m  "
          f"peak depth-int ice={hist_ice.max() if len(hist_ice) else 0:.4f} m  "
          f"max thi={max(hist_thimax) if hist_thimax else 0:.4f} (phi={phi})  "
          f"eps_theta={eps_theta:.3e}", flush=True)

    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, f"fig_seasonal_data_{label}.npz")
    np.savez(
        out, x=x_eval, depth=depth_snap, L=args.L, phi=phi,
        hist_t=np.array(hist_t), hist_Tsurf=np.array(hist_Tsurf),
        hist_Tmin=np.array(hist_Tmin), hist_frost=hist_frost,
        hist_ice=hist_ice, hist_thimax=np.array(hist_thimax),
        hist_E=np.array(hist_E), hist_qsurf=np.array(hist_qsurf),
        hist_thl=np.array(hist_thl), hist_jT=np.array(hist_jT),
        hist_Wtot=np.array(hist_Wtot), hist_qw_top=np.array(hist_qw_top),
        hist_dutyP=np.array(hist_dutyP), duty_E=duty_E,
        duty_Wm2=args.duty_Wm2, duty_depth=args.duty_depth, duty_sigma=args.duty_sigma,
        hist_Tprobe=np.array(hist_Tprobe),
        probe_depths=probe_depths, rho_w=float(soil.rho_w), Lf=float(soil.Lf),
        snap_t=np.array(snap_t),
        # full depth-resolved solution at daily snapshots (float32 to bound size).
        # columns ordered by ascending x (= descending depth, see `depth`/`x`).
        snap_prof_T=np.asarray(snap_prof_T, dtype=np.float32),
        snap_prof_tl=np.asarray(snap_prof_tl, dtype=np.float32),
        snap_prof_ti=np.asarray(snap_prof_ti, dtype=np.float32),
        snap_prof_h=np.asarray(snap_prof_h, dtype=np.float32),
        snap_prof_q=np.asarray(snap_prof_q, dtype=np.float32),
        snap_prof_ta=np.asarray(snap_prof_ta, dtype=np.float32),
        snap_prof_K=np.asarray(snap_prof_K, dtype=np.float32),
        snap_prof_keff=np.asarray(snap_prof_keff, dtype=np.float32),
        snap_prof_H=np.asarray(snap_prof_H, dtype=np.float32),
        mf_t=mf_t, mf_frost=mf_frost, mf_T=mf_T, mf_tl=mf_tl, mf_ti=mf_ti,
        eps_theta=eps_theta, freezing=freezing, soil=args.soil, scheme=args.scheme,
        T_mean_C=args.T_mean_C, dT_pp=args.dT_pp, min_day=args.min_day,
        h_top=args.h_top, q_geo=args.q_geo, spinup_days=args.spinup_days,
        wall_s=wall, n_steps=step, n_reject=n_reject, n_fail=n_fail,
    )
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
