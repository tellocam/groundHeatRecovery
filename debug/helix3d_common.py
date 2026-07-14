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

"""Shared setup for the 3D horizontal-helix embedded-pipe freezing experiment.

This module collects geometry/physics globals plus the mesh, FE-space, weak-form,
and safe-init builders for the coupled Richards + soil-heat + ice + embedded-1D-pipe
problem on a horizontal helix in a box. Both the cost probe (probe_3d_helix.py) and
the production runner (run_3d_helix_freezing.py) import it.

It combines three already-validated pieces:
  - geometry: make_horizontal_helix_in_box_mesh (conforming 1D-in-3D, OCC Glue),
  - embedded-pipe coupling weak form (from NGSolveNotebooks/3D/transient_coupled_spiral_3D.ipynb),
  - the freezing physics + correct gravity sign from the 2D production run
    (debug/debug_2d_freezing_smoke.py).

CRITICAL gravity note: we use ez = (0, 0, 1) (z points UP), so the Darcy flux
q = -K (grad(h) + ez) corresponds to grad(h + z) and gives a hydrostatic profile
that is wetter at depth -- matching CLAUDE.md and the validated 2D run. The spiral
notebook used ez = (0, 0, -1), which inverts the hydrostatic profile; we do NOT copy
that sign here.
"""

from types import SimpleNamespace

import numpy as np
from math import sqrt
from ngsolve import (
    H1, GridFunction, BilinearForm, CoefficientFunction, Parameter,
    InnerProduct, grad, dx, ds, L2, VOL, BBND, BBBND, z as z_cf,
    Projector, Norm, sqrt as ng_sqrt, log as ng_log,
)

from local_ngsolve_utils import (
    ConstitutiveSmooth, make_params_cf, material_indicators,
    SANDY_LOAM_SHARP, SILT_LOAM,
    make_horizontal_helix_in_box_mesh, horizontal_helix_tangent_cf,
)

SOIL_PRESETS = {"sandyloam": SANDY_LOAM_SHARP, "siltloam": SILT_LOAM}

# ---------------------------------------------------------------------------
# Geometry / mesh (helix kept at the validated spiral-notebook values; the mesh
# sizes maxh_vol / maxh_pipe are the knobs the probe sweeps).
# ---------------------------------------------------------------------------
L_box = 1.0                 # cube edge [m]
r_helix = 0.2               # helix radius [m] (must be < L_box/2)
n_turns = 6.5               # turns (half-integer for smooth risers)
x_margin = 0.1              # margin from x=0 and x=L_box [m]
maxh_vol = 0.10             # global element size in the 3D domain [m]
maxh_pipe = 0.03            # element size on the pipe edge [m]
mesh_grading = None         # netgen grading; larger (0.5-0.7) = smoother, better quality
fe_order = 2

# ---------------------------------------------------------------------------
# Pipe / fluid (embedded 1D model)
# ---------------------------------------------------------------------------
r_pipe = 0.01               # pipe inner radius [m]
rho_f = 1000.0              # fluid density [kg/m^3]
c_f = 4186.0                # fluid specific heat [J/(kg K)]
k_f = 0.6                   # fluid thermal conductivity [W/(m K)]
u_flow = 0.5                # target flow velocity [m/s]
h_conv = 500.0             # convective heat-transfer coeff [W/(m^2 K)] (matches 2D)

# ---------------------------------------------------------------------------
# Boundary / initial conditions (paper BCs, same as 2D run)
# ---------------------------------------------------------------------------
h_top = -2.0                # top Dirichlet pressure head [m]
T_top_C = 0.5               # top Dirichlet soil temperature [deg C]
q_geo = 0.075               # geothermal flux INTO domain at bottom [W/m^2]
T_pipe_init_C = 0.5         # warm inlet at stationary IC (= T_top -> equilibrium)
T_pipe_final_C = -4.0       # cold inlet target (same as 2D)
h_bot_init = -1.0           # initial pressure head at z=0 [m] (linear to h_top)
T_bot_init_C = 2.0          # initial soil temperature at z=0 [deg C] (linear to T_top)

# ---------------------------------------------------------------------------
# Constitutive smoothing + Newton knobs (validated config)
# ---------------------------------------------------------------------------
eps_smooth, eps_theta, eps_latent = 0.05, 0.001, 0.2
newton_tol_trans, newton_maxit_trans, newton_damp_trans = 1e-6, 20, 0.9
newton_tol_stat, newton_maxit_stat, newton_damp_stat = 1e-8, 20, 1.0

# Kelvin conversions / mutable soil selection (runner overrides soil_preset)
T_top = T_top_C + 273.15
T_pipe_init = T_pipe_init_C + 273.15
T_pipe_final = T_pipe_final_C + 273.15
soil_preset = SANDY_LOAM_SHARP
phi = soil_preset.phi


def build_mesh():
    """Conforming horizontal-helix-in-box mesh from the current module globals."""
    return make_horizontal_helix_in_box_mesh(
        length=L_box, cross_size=L_box, r_helix=r_helix, n_turns=n_turns,
        x_margin=x_margin, maxh_vol=maxh_vol, maxh_pipe=maxh_pipe,
        grading=mesh_grading,
    )


def pipe_topology(mesh):
    """Return (inlet_vnr, outlet_vnr, vol_mask, pipe_mask) for the embedded pipe.

    vol_mask / pipe_mask are boolean arrays over range(mesh.nv): VOL picks soil
    vertices (the embedded pipe vertices carry uninitialised DOFs and must be
    excluded from soil min/max), pipe picks the gamma (1D) vertices.
    """
    inlet_vnr = [v.nr for el in mesh.Elements(BBBND) if el.mat == "inlet"
                 for v in el.vertices][0]
    outlet_vnr = [v.nr for el in mesh.Elements(BBBND) if el.mat == "outlet"
                  for v in el.vertices][0]
    vol_verts = {v.nr for el in mesh.Elements(VOL) for v in el.vertices}
    pipe_verts = {v.nr for el in mesh.Elements(BBND) if el.mat == "gamma"
                  for v in el.vertices}
    vol_mask = np.array([i in vol_verts for i in range(mesh.nv)])
    pipe_mask = np.array([i in pipe_verts for i in range(mesh.nv)])
    return inlet_vnr, outlet_vnr, vol_mask, pipe_mask


def pipe_arclength(mesh, pipe_mask, inlet_vnr):
    """Order the pipe (gamma) vertices along the flow path from the inlet and return
    their arc-length. Nearest-neighbour walk from the inlet vertex: along the wire
    the next path vertex (~maxh_pipe away) is far closer than the adjacent helix turn
    (~turn-spacing away), so the walk recovers the true inlet->outlet ordering.

    Returns (gvnrs, s, coords): global vertex numbers in flow order, arc-length from
    the inlet [m], and their coordinates (n, 3).
    """
    idx = np.where(pipe_mask)[0]
    coords = np.array([mesh.vertices[int(i)].point for i in idx])
    start = int(np.where(idx == inlet_vnr)[0][0])
    n = len(idx)
    visited = np.zeros(n, bool)
    order = [start]
    visited[start] = True
    s = [0.0]
    cur = start
    for _ in range(n - 1):
        d = np.linalg.norm(coords - coords[cur], axis=1)
        d[visited] = np.inf
        nxt = int(np.argmin(d))
        s.append(s[-1] + d[nxt])
        order.append(nxt)
        visited[nxt] = True
        cur = nxt
    order = np.array(order)
    return idx[order], np.array(s), coords[order]


def vverts(gf, mesh, mask=None):
    """Vertex values (first mesh.nv H1 DOFs), optionally filtered by a vertex mask."""
    vals = gf.vec.FV().NumPy()[:mesh.nv]
    return vals[mask].copy() if mask is not None else vals.copy()


def cf_vol_verts(cf, gf_tmp, mesh, vol_mask):
    """Evaluate a CoefficientFunction at VOL vertices via L2 projection (reuse gf_tmp)."""
    gf_tmp.Set(cf)
    return gf_tmp.vec.FV().NumPy()[:mesh.nv][vol_mask].copy()


def setup(mesh, dt_param, C2_param, use_supg=False, use_split_coupling=False, beta=0.7,
          keff_ref=2.2):
    """Build the coupled product space + stationary and transient residuals.

    dt_param  : Parameter, current timestep [s] (transient only).
    C2_param  : Parameter, current pipe advection coeff C2 = C1 * u(t) [W/K].
    use_supg  : add SUPG streamline stabilization on the pipe advection (docs/25 sec 1).
    use_split_coupling : replace the constant wall exchange h_Z by an equivalent-radius
                corrected coefficient h_Z_eff (local singularity subtraction; docs/25 sec 2)
                so the pipe-soil coupling is mesh-independent as h_p is refined below r_pipe.
    beta      : numerical/equivalent-radius constant, r_num = beta * maxh_pipe (calibrated
                offline against a resolved-cylinder reference; Peaceman-type ~0.5-1).
    keff_ref  : representative near-wall effective soil conductivity [W/(m K)] used in the
                equivalent-radius correction. The correction is only log-sensitive to it, so
                a constant is adequate (piecewise material CFs cannot be evaluated on the
                codim-2 curve); refine from the calibration study if needed.

    Returns a SimpleNamespace with everything the probe/runner need (spaces,
    forms, old-step GridFunctions, constitutive objects, pipe coefficients,
    topology, masks).
    """
    presets = {"default": soil_preset}
    pcf = make_params_cf(mesh, presets, require_all=False, default=soil_preset)
    inds = material_indicators(mesh, presets)
    cons = ConstitutiveSmooth(
        closure="unsat_freezing", fast_per_material=True,
        presets=presets, indicators=inds,
        eps_smooth=eps_smooth, eps_theta=eps_theta, eps_latent=eps_latent,
    )

    # --- FE spaces: (h, Ts) on the 3D volume, Tp on the 1D pipe (gamma) ---
    V_h = H1(mesh, order=fe_order, dirichlet="top")
    V_Ts = H1(mesh, order=fe_order, dirichlet="top")
    V_Tp = H1(mesh, order=fe_order, dirichlet_bbbnd="inlet",
              definedon=mesh.BBoundaries("gamma"))
    fes = V_h * V_Ts * V_Tp
    (h, Ts, Tp), (wh, wTs, wTp) = fes.TnT()

    t_pipe = horizontal_helix_tangent_cf()       # unit tangent along the pipe
    gamma = mesh.BBoundaries("gamma")
    dx_pipe = dx(gamma)
    inlet_vnr, outlet_vnr, vol_mask, pipe_mask = pipe_topology(mesh)

    # --- gravity: z UP (correct hydrostatic; see module docstring) ---
    ez = CoefficientFunction((0, 0, 1))

    # --- pipe transport coefficients (per unit length) ---
    A_pipe = np.pi * r_pipe ** 2
    P_pipe = 2 * np.pi * r_pipe
    C1 = rho_f * c_f * A_pipe            # storage [J/(m K)]
    C3 = k_f * A_pipe                    # axial conduction [W m/K]
    h_Z = h_conv * P_pipe                # wall exchange [W/(m K)]

    # --- compiled constitutive expressions (trial-function based) ---
    K_cf = cons.K(h, Ts, pcf).Compile()
    keff_cf = cons.keff(h, Ts, pcf).Compile()
    q_D = -K_cf * (grad(h) + ez)
    rho_w = pcf.rho_w
    c_w = pcf.rho_c_l / rho_w

    h_n = GridFunction(V_h, name="h_n")
    Ts_n = GridFunction(V_Ts, name="Ts_n")
    Tp_n = GridFunction(V_Tp, name="Tp_n")
    H_new = cons.enthalpy(h, Ts, pcf).Compile()
    H_old = cons.enthalpy(h_n, Ts_n, pcf).Compile()
    C_h_cf = cons.dtheta_l(h, Ts, pcf)[0].Compile()

    dTp_ds = grad(Tp).Trace().Trace() * t_pipe
    dwTp_ds = grad(wTp).Trace().Trace() * t_pipe
    Ts_on_gamma = Ts.Trace().Trace()
    wTs_gamma = wTs.Trace().Trace()

    # --- wall exchange coefficient: constant h_Z, or equivalent-radius corrected -------
    # Local singularity subtraction (docs/25 sec 2): the discrete edge trace samples the
    # log funnel at r_num = beta*h_p; the physical wall is at r_pipe. The soil spreading
    # resistance between them adds in series with the convective wall resistance, giving
    #   h_Z_eff = h_Z / (1 + h_Z * Delta),  Delta = log(r_num/r_pipe)/(2 pi keff_ref).
    # keff_ref is a representative CONSTANT: the piecewise material CFs inside cons.keff are
    # domainwise-on-VOL and cannot be evaluated on the codim-2 curve, and Delta is only
    # log-sensitive to keff, so a constant is adequate. h_Z_eff is then a pure scalar
    # coefficient -> coupling stays bilinear, Jacobian tame. When beta*h_p <= r_pipe
    # (over-resolved) we floor Delta=0 -> no negative spreading resistance.
    if use_split_coupling:
        log_ratio = float(np.log(beta * maxh_pipe / r_pipe))
        Delta = max(log_ratio, 0.0) / (2.0 * np.pi * keff_ref)
        hZ_c = CoefficientFunction(h_Z / (1.0 + h_Z * Delta))
    else:
        hZ_c = CoefficientFunction(h_Z)

    # =====================================================================
    # Transient residual (Backward Euler)
    # =====================================================================
    R = BilinearForm(fes, symmetric=False, check_unused=False)
    # Richards (3D)
    R += C_h_cf * (h - h_n) / dt_param * wh * dx
    R += InnerProduct(K_cf * grad(h), grad(wh)) * dx
    R += K_cf * InnerProduct(ez, grad(wh)) * dx
    # Soil heat (3D, enthalpy storage + conduction + advection + geothermal)
    R += (H_new - H_old) / dt_param * wTs * dx
    R += keff_cf * InnerProduct(grad(Ts), grad(wTs)) * dx
    R += -rho_w * c_w * InnerProduct(q_D * Ts, grad(wTs)) * dx
    R += -q_geo * wTs * ds("bottom")
    # Pipe (1D): storage + advection + axial conduction
    R += C1 * (Tp - Tp_n) / dt_param * wTp * dx_pipe
    R += C2_param * dTp_ds * wTp * dx_pipe
    R += C3 * dTp_ds * dwTp_ds * dx_pipe
    # Pipe-soil coupling h_Z (Ts|_gamma - Tp), 4 terms (hZ_c = h_Z or h_Z_eff)
    R += hZ_c * Tp * wTp * dx_pipe
    R += -hZ_c * Ts_on_gamma * wTp * dx_pipe
    R += -hZ_c * Tp * wTs_gamma * dx_pipe
    R += hZ_c * Ts_on_gamma * wTs_gamma * dx_pipe
    # SUPG streamline stabilization on the pipe advection (docs/25 sec 1). tau_s -> 0 and
    # the whole term vanishes as u -> 0 (IC / ramp start), so no division-by-u anywhere.
    # C3 d^2/ds^2 dropped from the strong residual (negligible: C3/C2 layer ~ microns).
    if use_supg:
        # u = ramp*u_flow >= 0 in this model, so |u| = u_cf; do NOT write sqrt(u_cf**2):
        # AssembleLinearization autodiffs the whole tree, and d/dx sqrt(x)=1/(2 sqrt(x)) is
        # infinite at x=0 (u=0 at the IC/ramp start), giving inf*0=NaN in the Jacobian even
        # though the residual is correctly zero. The outer sqrt below is always >= (2/dt)^2>0.
        u_cf = C2_param / C1
        tau_s = 1.0 / ng_sqrt((2.0 / dt_param) ** 2 + (2.0 * u_cf / maxh_pipe) ** 2)
        Res_p = (C1 * (Tp - Tp_n) / dt_param + C2_param * dTp_ds
                 + hZ_c * (Tp - Ts_on_gamma))
        R += tau_s * u_cf * dwTp_ds * Res_p * dx_pipe

    # =====================================================================
    # Stationary residual (COUPLED, u = 0: no storage, no pipe advection)
    # =====================================================================
    R_stat = BilinearForm(fes, symmetric=False, check_unused=False)
    R_stat += InnerProduct(K_cf * grad(h), grad(wh)) * dx
    R_stat += K_cf * InnerProduct(ez, grad(wh)) * dx
    R_stat += keff_cf * InnerProduct(grad(Ts), grad(wTs)) * dx
    R_stat += -rho_w * c_w * InnerProduct(q_D * Ts, grad(wTs)) * dx
    R_stat += -q_geo * wTs * ds("bottom")
    R_stat += C3 * dTp_ds * dwTp_ds * dx_pipe
    R_stat += hZ_c * Tp * wTp * dx_pipe
    R_stat += -hZ_c * Ts_on_gamma * wTp * dx_pipe
    R_stat += -hZ_c * Tp * wTs_gamma * dx_pipe
    R_stat += hZ_c * Ts_on_gamma * wTs_gamma * dx_pipe

    return SimpleNamespace(
        fes=fes, V_h=V_h, V_Ts=V_Ts, V_Tp=V_Tp,
        R=R, R_stat=R_stat, h_n=h_n, Ts_n=Ts_n, Tp_n=Tp_n,
        cons=cons, pcf=pcf, t_pipe=t_pipe, gamma=gamma,
        inlet_vnr=inlet_vnr, outlet_vnr=outlet_vnr,
        vol_mask=vol_mask, pipe_mask=pipe_mask,
        A_pipe=A_pipe, P_pipe=P_pipe, C1=C1, C3=C3, h_Z=h_Z, hZ_c=hZ_c,
        use_supg=use_supg, use_split_coupling=use_split_coupling, beta=beta,
    )


def robust_newton(R, gfu, freedofs, maxit=12, maxerr=1e-6, inverse="pardiso",
                  damp_min=1.0 / 64, printing=False):
    """Damped Newton with backtracking line search on the residual norm.

    The plain damped Newton (fixed dampfactor) overflows on the fine embedded-pipe
    mesh: a single full step overshoots and the residual explodes to ~1e27. Here we
    accept only a step length that decreases the (free-dof) residual norm, which
    keeps the iteration bounded through both the stiff 0 C latent-heat crossing and
    the warm-phase fine-mesh stiffness.

    Returns (code, iters): code 0 = converged (energy increment < maxerr),
    1 = not converged within maxit.
    """
    u = gfu.vec
    res = u.CreateVector()
    du = u.CreateVector()
    utmp = u.CreateVector()
    proj = Projector(freedofs, True)   # keep free dofs, zero constrained ones

    for it in range(maxit):
        R.Apply(u, res)
        res.data = proj * res
        nrm0 = Norm(res)
        R.AssembleLinearization(u)
        du.data = R.mat.Inverse(freedofs, inverse=inverse) * res
        err = sqrt(abs(InnerProduct(du, res)))
        if printing:
            print(f"    rN it{it} res={nrm0:.3e} err={err:.3e}", flush=True)
        if err < maxerr:
            return 0, it
        damp = 1.0
        while damp > damp_min:
            utmp.data = u - damp * du
            R.Apply(utmp, res)
            res.data = proj * res
            if Norm(res) < nrm0:
                break
            damp *= 0.5
        u.data = utmp
    return 1, maxit


def safe_init(S):
    """Linear (z-up) h/Ts profiles + pipe inlet temperature, set ONCE per GF.

    Mirrors the validated product-space init: Set() each component GF once, copy
    via vec.data, set the inlet DOF directly. Dirichlet BCs are enforced by
    freedofs in Newton (never via Set(definedon=...) on product components).
    """
    h_lin = h_bot_init + (h_top - h_bot_init) * (z_cf / L_box)
    T_lin = (T_bot_init_C + 273.15) + (T_top - (T_bot_init_C + 273.15)) * (z_cf / L_box)

    gf_h = GridFunction(S.V_h)
    gf_Ts = GridFunction(S.V_Ts)
    gf_Tp = GridFunction(S.V_Tp)
    gf_h.Set(h_lin)
    gf_Ts.Set(T_lin)
    gf_Tp.Set(T_pipe_init)

    gfu = GridFunction(S.fes, name="sol")
    gfu.components[0].vec.data = gf_h.vec
    gfu.components[1].vec.data = gf_Ts.vec
    gfu.components[2].vec.data = gf_Tp.vec
    gfu.components[2].vec[S.inlet_vnr] = T_pipe_init
    return gfu
