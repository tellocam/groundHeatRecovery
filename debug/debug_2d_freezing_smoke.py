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

"""Smoke test for the 2D freezing-front experiment configuration.

We validate the solver configuration ported from the working 3D spiral notebook
into the 2D circular-cavity setup BEFORE editing the production notebook:

  V1 - sign sanity: a no-pipe stationary solve must give a hydrostatic h profile
       (wetter at depth) and, with geothermal inflow at the bottom, a conduction
       T profile that is warmer at the bottom than at the top.
  V2 - smoke: the safe stationary warm-pipe initial condition must converge with
       no spurious -273 C, and a handful of transient steps driven into the
       freezing regime must keep Newton converging.

Run: uv run python debug/debug_2d_freezing_smoke.py
"""

import numpy as np
from ngsolve import (
    H1, GridFunction, BilinearForm, CoefficientFunction, Parameter,
    InnerProduct, grad, dx, ds, TaskManager, L2, Mesh, y as y_cf,
)
from ngsolve.solvers import Newton
from netgen.occ import Rectangle, Circle, Pnt, X, Y, OCCGeometry

from local_ngsolve_utils import (
    ConstitutiveSmooth, make_params_cf, material_indicators,
    SANDY_LOAM_SHARP, SILT_LOAM,
)

# ---------------------------------------------------------------------------
# Physical configuration (paper BCs) + solver knobs (ported from spiral)
# ---------------------------------------------------------------------------
L_dom = 0.40                # square domain edge [m]
r_pipe = 0.045              # pipe cavity radius [m]
pipe_c = (L_dom / 2, L_dom / 2)
mesh_maxh = 0.008           # global element size [m]
pipe_maxh = 0.0025          # element size on the pipe edge [m]
fe_order = 2

h_top = -2.0                # top pressure head [m]
T_top_C = 2.0
q_geo = 0.075               # geothermal flux INTO domain at bottom [W/m^2]
h_conv = 100.0              # pipe Robin coefficient [W/(m^2 K)]
T_pipe_init_C = 0.5         # warm start (no ice at IC)
T_pipe_final_C = -4.0       # cold target

eps_smooth, eps_theta, eps_latent = 0.05, 0.001, 0.2
newton_tol_trans, newton_maxit_trans, newton_damp_trans = 1e-6, 20, 0.9
newton_tol_stat, newton_maxit_stat, newton_damp_stat = 1e-8, 20, 1.0

T_top = T_top_C + 273.15
T_pipe_init = T_pipe_init_C + 273.15
T_pipe_final = T_pipe_final_C + 273.15
soil_preset = SANDY_LOAM_SHARP   # overridable per run (mirrors h_conv / h_top override)
phi = soil_preset.phi


def build_mesh():
    rect = Rectangle(L_dom, L_dom).Face()
    rect.edges.Min(X).name = "left"
    rect.edges.Max(X).name = "right"
    rect.edges.Min(Y).name = "bottom"
    rect.edges.Max(Y).name = "top"
    circ = Circle(Pnt(*pipe_c), r_pipe).Face()
    circ.edges.maxh = pipe_maxh
    circ.edges.name = "PipeBoundary"
    geo = rect - circ
    mesh = Mesh(OCCGeometry(geo, dim=2).GenerateMesh(maxh=mesh_maxh))
    mesh.Curve(2)
    return mesh


def vverts(gf, mesh):
    """Vertex values, order-safe (first mesh.nv DOFs are vertex DOFs for H1)."""
    return gf.vec.FV().NumPy()[:mesh.nv].copy()


def cf_verts(cf, mesh):
    """Evaluate a CoefficientFunction at vertices via L2 projection."""
    g = GridFunction(L2(mesh, order=2))
    g.Set(cf)
    return g.vec.FV().NumPy()[:mesh.nv].copy()


def setup(mesh, T_pipe_param, dt_param, with_pipe_robin):
    """Build cons/pcf on this mesh, the product space, and both residuals."""
    presets = {"default": soil_preset}
    pcf = make_params_cf(mesh, presets, require_all=False, default=soil_preset)
    cons = ConstitutiveSmooth(
        closure="unsat_freezing", fast_per_material=True,
        presets=presets, indicators=material_indicators(mesh, presets),
        eps_smooth=eps_smooth, eps_theta=eps_theta, eps_latent=eps_latent,
    )

    fes_h = H1(mesh, order=fe_order, dirichlet="top")
    fes_T = H1(mesh, order=fe_order, dirichlet="top")
    fes = fes_h * fes_T
    (u_h, u_T), (v_h, v_T) = fes.TnT()

    ez = CoefficientFunction((0, 1))  # vertical unit, points UP (z-up convention)
    K_cf = cons.K(u_h, u_T, pcf).Compile()
    q_D = -K_cf * (grad(u_h) + ez)
    k_eff = cons.keff(u_h, u_T, pcf).Compile()
    C_cf = cons.dtheta_l(u_h, u_T, pcf)[0].Compile()

    rho_w = pcf.rho_w
    Lf = pcf.Lf
    c_w = pcf.rho_c_l / rho_w

    h_n = GridFunction(fes_h, name="h_n")
    T_n = GridFunction(fes_T, name="T_n")
    H_new = cons.enthalpy(u_h, u_T, pcf).Compile()
    H_old = cons.enthalpy(h_n, T_n, pcf)

    R = BilinearForm(fes, symmetric=False)
    R += C_cf * (u_h - h_n) / dt_param * v_h * dx
    R += InnerProduct(K_cf * grad(u_h), grad(v_h)) * dx
    R += K_cf * InnerProduct(ez, grad(v_h)) * dx
    R += (H_new - H_old) / dt_param * v_T * dx
    R += k_eff * InnerProduct(grad(u_T), grad(v_T)) * dx
    R += -rho_w * c_w * InnerProduct(q_D * u_T, grad(v_T)) * dx
    R += h_conv * (u_T - T_pipe_param) * v_T * ds("PipeBoundary")
    R += -q_geo * v_T * ds("bottom")

    R_stat = BilinearForm(fes, symmetric=False)
    R_stat += InnerProduct(K_cf * grad(u_h), grad(v_h)) * dx
    R_stat += K_cf * InnerProduct(ez, grad(v_h)) * dx
    R_stat += k_eff * InnerProduct(grad(u_T), grad(v_T)) * dx
    R_stat += -rho_w * c_w * InnerProduct(q_D * u_T, grad(v_T)) * dx
    if with_pipe_robin:
        R_stat += h_conv * (u_T - T_pipe_init) * v_T * ds("PipeBoundary")
    R_stat += -q_geo * v_T * ds("bottom")

    return fes, fes_h, fes_T, R, R_stat, h_n, T_n, cons, pcf


def safe_init(fes, fes_h, fes_T):
    """Set linear profiles ONCE that already satisfy the top Dirichlet value."""
    h_bot_init = -1.0
    T_bot_init = 5.0 + 273.15
    h_lin = h_top + (h_bot_init - h_top) * (L_dom - y_cf) / L_dom
    T_lin = T_top + (T_bot_init - T_top) * (L_dom - y_cf) / L_dom
    gf_h = GridFunction(fes_h)
    gf_T = GridFunction(fes_T)
    gf_h.Set(h_lin)
    gf_T.Set(T_lin)
    gfu = GridFunction(fes, name="sol")
    gfu.components[0].vec.data = gf_h.vec
    gfu.components[1].vec.data = gf_T.vec
    return gfu


def run_v1():
    print("\n" + "=" * 70)
    print("V1 - SIGN SANITY (no-pipe stationary)")
    print("=" * 70)
    mesh = build_mesh()
    fes, fes_h, fes_T, R, R_stat, h_n, T_n, cons, pcf = setup(
        mesh, Parameter(T_pipe_init), Parameter(1.0), with_pipe_robin=False)
    gfu = safe_init(fes, fes_h, fes_T)
    with TaskManager():
        code, nit = Newton(R_stat, gfu, freedofs=fes.FreeDofs(),
                           maxerr=newton_tol_stat, maxit=newton_maxit_stat,
                           dampfactor=newton_damp_stat, printing=False, inverse="pardiso")
    h_v = vverts(gfu.components[0], mesh)
    T_v = vverts(gfu.components[1], mesh) - 273.15
    pts = np.array([mesh.vertices[i].point for i in range(mesh.nv)])
    ys = pts[:, 1]
    top_mask, bot_mask = ys > (L_dom - 1e-3), ys < 1e-3
    h_tp, h_bt = h_v[top_mask].mean(), h_v[bot_mask].mean()
    T_tp, T_bt = T_v[top_mask].mean(), T_v[bot_mask].mean()
    print(f"Newton: code={code}, iters={nit}")
    print(f"  h  top={h_tp:+.3f} m   bottom={h_bt:+.3f} m   (expect bottom > top)")
    print(f"  T  top={T_tp:+.3f} C   bottom={T_bt:+.3f} C   (expect bottom > top)")
    ok = (code == 0) and (h_bt > h_tp) and (T_bt > T_tp) and (T_v.min() > -50)
    print(f"  -> {'PASS' if ok else 'FAIL'}  (h-sign={h_bt>h_tp}, T-sign={T_bt>T_tp})")
    return ok


def run_v2():
    print("\n" + "=" * 70)
    print("V2 - SMOKE (stationary IC + transient into freezing)")
    print("=" * 70)
    mesh = build_mesh()
    print(f"Mesh: {mesh.nv} vertices, {mesh.ne} elements")
    dt_param = Parameter(0.1)
    T_pipe_param = Parameter(T_pipe_init)
    fes, fes_h, fes_T, R, R_stat, h_n, T_n, cons, pcf = setup(
        mesh, T_pipe_param, dt_param, with_pipe_robin=True)
    gfu = safe_init(fes, fes_h, fes_T)

    with TaskManager():
        code, nit = Newton(R_stat, gfu, freedofs=fes.FreeDofs(),
                           maxerr=newton_tol_stat, maxit=newton_maxit_stat,
                           dampfactor=newton_damp_stat, printing=False, inverse="pardiso")
    T_v = vverts(gfu.components[1], mesh) - 273.15
    print(f"Stationary IC: code={code}, iters={nit}, T range [{T_v.min():.3f}, {T_v.max():.3f}] C")
    if code != 0 or T_v.min() < -50:
        print("  FAIL: stationary IC bad")
        return False
    h_n.vec.data = gfu.components[0].vec
    T_n.vec.data = gfu.components[1].vec

    t_ramp = 120.0          # aggressive ramp so the smoke reaches freezing fast
    max_steps = 80
    dt, dt_min = 0.1, 1e-5
    gfu_backup = GridFunction(fes)
    t, step, fails, theta_i_max = 0.0, 0, 0, 0.0
    print(f"{'step':>4} {'t[s]':>9} {'Tpipe':>7} {'dt[s]':>9} {'nit':>4} "
          f"{'stat':>6} {'Tmin':>8} {'thi_max':>8}")
    print("-" * 64)
    while step < max_steps:
        step += 1
        ramp = min(t / t_ramp, 1.0)
        T_pipe_cur = T_pipe_init + (T_pipe_final - T_pipe_init) * ramp
        T_pipe_param.Set(T_pipe_cur)
        T_min = vverts(gfu.components[1], mesh).min() - 273.15
        if theta_i_max > 0.10 or T_min <= 0.0:
            dt_max_cur = 3.0
        elif T_min <= 0.1:
            dt_max_cur = 10.0
        elif T_min <= 0.5:
            dt_max_cur = 60.0
        else:
            dt_max_cur = 300.0
        dt_trial = min(dt, dt_max_cur)
        dt_param.Set(dt_trial)
        gfu_backup.vec.data = gfu.vec
        with TaskManager():
            code, nit = Newton(R, gfu, freedofs=fes.FreeDofs(),
                               maxerr=newton_tol_trans, maxit=newton_maxit_trans,
                               dampfactor=newton_damp_trans, printing=False, inverse="pardiso")
        if code != 0:
            gfu.vec.data = gfu_backup.vec
            fails += 1
            dt = max(dt_min, 0.5 * dt_trial)
            print(f"{step:>4} {t:>9.2f} {T_pipe_cur-273.15:>7.2f} {dt_trial:>9.4f} "
                  f"{nit:>4} {'FAIL':>6}")
            if fails >= 6:
                print("  ABORT: 6 consecutive failures")
                return False
            continue
        fails = 0
        t += dt_trial
        h_n.vec.data = gfu.components[0].vec
        T_n.vec.data = gfu.components[1].vec
        theta_i_max = float(cf_verts(cons.phase_fractions(h_n, T_n, pcf)[1], mesh).max())
        T_min = vverts(gfu.components[1], mesh).min() - 273.15
        dt = min(dt * 1.5, dt_max_cur)
        if step % 5 == 0 or theta_i_max > 1e-4:
            print(f"{step:>4} {t:>9.2f} {T_pipe_cur-273.15:>7.2f} {dt_trial:>9.4f} "
                  f"{nit:>4} {'ok':>6} {T_min:>8.3f} {theta_i_max:>8.4f}")
        if t >= 600.0:
            break
    print(f"\nReached t={t:.1f} s in {step} steps; peak theta_i={theta_i_max:.4f} "
          f"(phi={phi}); fails={fails}")
    return True


if __name__ == "__main__":
    ok1 = run_v1()
    ok2 = run_v2()
    print("\n" + "=" * 70)
    print(f"V1 {'PASS' if ok1 else 'FAIL'} | V2 {'PASS' if ok2 else 'FAIL'}")
    print("=" * 70)
