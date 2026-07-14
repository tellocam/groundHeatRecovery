#!/usr/bin/env python3
import sys
import os
import time
import json
import argparse
import resource
import platform
import datetime
import math
import numpy as np
from pathlib import Path

# Add src to path
SRC_PATH = Path(__file__).parent.parent / "src"
sys.path.append(str(SRC_PATH))

import ngsolve as ngs
from ngsolve import *
# Import specific items to match notebook
from local_ngsolve_utils import (
    make_horizontal_helix_in_box_mesh as make_elongated_helix_mesh,
    horizontal_helix_tangent_cf,
    ConstitutiveSmooth,
    make_params_cf,
    material_indicators,
    SANDY_LOAM_SHARP,
    ez_cf
)

# =============================================================================
# PROFILER
# =============================================================================
class BenchmarkProfiler:
    def __init__(self):
        self.metrics = {
            "stationary": {
                "jacobian_s": 0.0, 
                "residual_s": 0.0, 
                "linear_solve_s": 0.0, 
                "total_s": 0.0, 
                "steps": 0, 
                "iterations": 0
            },
            "transient": {
                "jacobian_s": 0.0, 
                "residual_s": 0.0, 
                "linear_solve_s": 0.0, 
                "total_s": 0.0, 
                "steps": 0, 
                "iterations": 0
            }
        }
        self.peak_ram_mb = 0.0
        self.current_phase = "stationary" # or "transient"
        
    def measure_ram(self):
        # RUSAGE_SELF in KB on Linux
        usage_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        self.peak_ram_mb = max(self.peak_ram_mb, usage_kb / 1024.0)
        
    def add_time(self, category, duration):
        if self.current_phase in self.metrics:
            self.metrics[self.current_phase][category] += duration
            
    def add_iterations(self, n):
        if self.current_phase in self.metrics:
            self.metrics[self.current_phase]["iterations"] += n

    def set_phase(self, phase):
        self.current_phase = phase

# =============================================================================
# CUSTOM SOLVER
# =============================================================================
def solve_newton_instrumented(bf, gfu, freedofs, profiler, tol=1e-6, maxit=20, damp=1.0):
    """
    Manual Newton solver with instrumentation for Jacobian vs Residual vs Solve times.
    bf: BilinearForm (representing Residual)
    gfu: GridFunction (Solution)
    """
    
    # Initialize Residual vector
    res = gfu.vec.CreateVector()
    w = gfu.vec.CreateVector()
    
    for it in range(1, maxit + 1):
        # --- JACOBIAN PHASE ---
        t0 = time.time()
        bf.AssembleLinearization(gfu.vec)
        t_jac = time.time() - t0
        profiler.add_time("jacobian_s", t_jac)
        
        # --- RESIDUAL PHASE ---
        t0 = time.time()
        bf.Apply(gfu.vec, res)
        t_res = time.time() - t0
        profiler.add_time("residual_s", t_res)
        
        # --- LINEAR SOLVE PHASE ---
        t0 = time.time()
        # 1. Factorize (Inverse)
        inv = bf.mat.Inverse(freedofs, inverse="pardiso")
        
        # 2. Backsubstitution (Apply Inverse)
        w.data = inv * res
        t_solve = time.time() - t0
        profiler.add_time("linear_solve_s", t_solve)
        
        # Check convergence (norm of update)
        update_norm = Norm(w)
        
        # Update solution
        gfu.vec.data -= damp * w
        
        if update_norm < tol:
            profiler.add_iterations(it)
            return it, True
            
    profiler.add_iterations(maxit)
    return maxit, False

# =============================================================================
# MAIN BENCHMARK
# =============================================================================
def run_benchmark(mesh_size, order, threads, output_file, length=1.0):
    
    # 1. Setup Environment
    ngs.SetNumThreads(threads)
    profiler = BenchmarkProfiler()
    profiler.measure_ram()
    
    print(f"--- Benchmark Start: h={mesh_size}, p={order}, threads={threads}, length={length} ---")
    start_wall_time = time.time()
    
    # WRAP ENTIRE BENCHMARK IN TASKMANAGER
    with TaskManager():
        # 2. Geometry & Mesh
        cross_size = 1.0 # Fixed depth/width
        r_helix = 0.2
        x_margin = 0.1
        maxh_pipe = mesh_size * 0.5 
        
        # Calculate turns to maintain constant pitch (density)
        # Baseline: L=1.0, turns=6.5
        base_turns_per_meter = 6.5
        target_turns = length * base_turns_per_meter
        # Round to nearest half-integer for smooth connections
        n_turns = math.floor(target_turns) + 0.5
        if n_turns < 0.5: n_turns = 0.5
        
        print(f"Geometry: {length}x{cross_size}x{cross_size} m, turns={n_turns}")
        
        mesh = make_elongated_helix_mesh(
            length=length,
            cross_size=cross_size,
            r_helix=r_helix,
            n_turns=n_turns,
            x_margin=x_margin,
            maxh_vol=mesh_size,
            maxh_pipe=maxh_pipe
        )
        profiler.measure_ram()
        
        # 3. Physics Parameters
        soil_material = SANDY_LOAM_SHARP
        presets = {"default": soil_material}
        pcf = make_params_cf(mesh, presets, require_all=False, default=soil_material)
        inds = material_indicators(mesh, presets)
        
        # Constitutive Model
        cons = ConstitutiveSmooth(
            closure="unsat_freezing",
            fast_per_material=True,
            presets=presets,
            indicators=inds,
            eps_smooth=0.05, eps_theta=0.001, eps_latent=0.2
        )
        
        # Pipe Params
        r_pipe = 0.01
        rho_f, c_f, k_f = 1000.0, 4186.0, 0.6
        A_pipe = np.pi * r_pipe**2
        P_pipe = 2 * np.pi * r_pipe
        h_conv = 500.0
        hZ_val = h_conv * P_pipe
        
        C1 = rho_f * c_f * A_pipe
        C3 = k_f * A_pipe
        
        # BCs
        h_top = -2.0
        T_top_C = 0.5; T_top = T_top_C + 273.15
        j_bot = -0.5
        T_inlet_C = -2.0; T_inlet = T_inlet_C + 273.15
        T_inlet_init = T_top
        
        # 4. FE Spaces
        V_h = H1(mesh, order=order, dirichlet="top")
        V_Ts = H1(mesh, order=order, dirichlet="top")
        # Define pipe space explicitly on the 1D boundary
        V_Tp = H1(mesh, order=order, dirichlet_bbbnd="inlet", definedon=mesh.BBoundaries("gamma"))
        
        # Use the more explicit FESpace list constructor, which can be more robust for mixed dimensions
        fes = FESpace([V_h, V_Ts, V_Tp])

        gfu = GridFunction(fes)
        (h, Ts, Tp), (wh, wTs, wTp) = fes.TnT()
        
        # 5. Record DOFs
        # Access components directly from the final FESpace for robustness
        dofs = {
            "pressure": fes.components[0].ndof,
            "heat": fes.components[1].ndof,
            "pipe": fes.components[2].ndof,
            "total": fes.ndof
        }
        print(f"DOFs: {dofs}")
        
        # 6. Stationary Setup (u=0, hZ>0)
        # -------------------------------
        profiler.set_phase("stationary")
        t0_stat = time.time()
        
        # Use library function for vertical unit vector (0,0,1)
        # This ensures gravity term grad(h) + ez represents grad(h+z) correctly
        ez = ez_cf(mesh)
        t_pipe = horizontal_helix_tangent_cf()
        dx_pipe = dx(mesh.BBoundaries("gamma"))
        
        # Stationary Initial Guess (Linear profiles)
        # z is vertical coordinate (0 to cross_size=1.0)
        # This is invariant with length!
        h_bot_val = -1.0 
        h_init_cf = h_bot_val + (h_top - h_bot_val) * z
        T_bot_val = 2.0 + 273.15 
        Ts_init_cf = T_bot_val + (T_top - T_bot_val) * z
        
        gf_h = GridFunction(V_h); gf_h.Set(h_init_cf)
        gf_Ts = GridFunction(V_Ts); gf_Ts.Set(Ts_init_cf)
        gf_Tp = GridFunction(V_Tp); gf_Tp.Set(Ts_init_cf) 
        
        h_sol, Ts_sol, Tp_sol = gfu.components
        h_sol.vec.data = gf_h.vec
        Ts_sol.vec.data = gf_Ts.vec
        Tp_sol.vec.data = gf_Tp.vec
        
        # Stationary Form
        R_stat = BilinearForm(fes, symmetric=False, check_unused=False)
        K_stat = cons.K(h, Ts, pcf).Compile()
        keff_stat = cons.keff(h, Ts, pcf).Compile()
        q_D = -K_stat * (grad(h) + ez)
        rho_w = pcf.rho_w
        c_w = pcf.rho_c_l / rho_w
        
        dTp_ds = grad(Tp).Trace().Trace() * t_pipe
        dwTp_ds = grad(wTp).Trace().Trace() * t_pipe
        R_stat += C3 * dTp_ds * dwTp_ds * dx_pipe
        
        Ts_on_gamma = Ts.Trace().Trace()
        R_stat += hZ_val * (Tp - Ts_on_gamma) * wTp * dx_pipe
        R_stat += hZ_val * (Ts_on_gamma - Tp) * wTs.Trace().Trace() * dx_pipe
        R_stat += (K_stat * (grad(h) + ez)) * grad(wh) * dx
        R_stat += keff_stat * grad(Ts) * grad(wTs) * dx
        R_stat += -rho_w * c_w * (q_D * Ts) * grad(wTs) * dx
        R_stat += -j_bot * wTs * ds("bottom")
        
        print("Starting Stationary Solve...")
        nit, conv = solve_newton_instrumented(R_stat, gfu, fes.FreeDofs(), profiler)
        print(f"Stationary finished: {nit} iters, Converged={conv}")
        
        profiler.metrics["stationary"]["total_s"] = time.time() - t0_stat
        profiler.metrics["stationary"]["steps"] = 1
        profiler.measure_ram()
        
        # 7. Transient Setup (Fixed 10 steps, dt=0.1)
        # -------------------------------------------
        profiler.set_phase("transient")
        t0_trans = time.time()
        
        dt = 0.1
        t_end = 1.0 
        steps = int(t_end / dt)
        
        dt_param = Parameter(dt)
        C2_param = Parameter(0.0) 
        
        h_n = GridFunction(V_h); h_n.vec.data = h_sol.vec
        Ts_n = GridFunction(V_Ts); Ts_n.vec.data = Ts_sol.vec
        Tp_n = GridFunction(V_Tp); Tp_n.vec.data = Tp_sol.vec
        
        R_trans = BilinearForm(fes, symmetric=False, check_unused=False)
        K_cf = cons.K(h, Ts, pcf).Compile()
        keff_cf = cons.keff(h, Ts, pcf).Compile()
        H_new = cons.enthalpy(h, Ts, pcf).Compile()
        H_old = cons.enthalpy(h_n, Ts_n, pcf).Compile()
        C_h_cf, _ = cons.dtheta_l(h, Ts, pcf)
        C_h_cf = C_h_cf.Compile()
        q_cf = -K_cf * (grad(h) + ez)
        
        R_trans += C_h_cf * (h - h_n) / dt_param * wh * dx
        R_trans += (K_cf * (grad(h) + ez)) * grad(wh) * dx
        R_trans += (H_new - H_old) / dt_param * wTs * dx
        R_trans += keff_cf * grad(Ts) * grad(wTs) * dx
        R_trans += -rho_w * c_w * (q_cf * Ts) * grad(wTs) * dx
        R_trans += -j_bot * wTs * ds("bottom")
        
        dTp_ds = grad(Tp).Trace().Trace() * t_pipe
        dwTp_ds = grad(wTp).Trace().Trace() * t_pipe
        R_trans += C1 * (Tp - Tp_n) / dt_param * wTp * dx_pipe
        R_trans += C2_param * dTp_ds * wTp * dx_pipe
        R_trans += C3 * dTp_ds * dwTp_ds * dx_pipe
        
        Ts_on_gamma = Ts.Trace().Trace()
        R_trans += hZ_val * Tp * wTp * dx_pipe
        R_trans += -hZ_val * Ts_on_gamma * wTp * dx_pipe
        R_trans += -hZ_val * Tp * wTs.Trace().Trace() * dx_pipe
        R_trans += hZ_val * Ts_on_gamma * wTs.Trace().Trace() * dx_pipe
        
        print(f"Starting Transient Loop ({steps} steps)...")
        t, u_flow, t_ramp = 0.0, 1.0, 1.5
        
        inlet_vertex_nr = -1
        for el in mesh.Elements(BBBND):
            if el.mat == "inlet":
                 inlet_vertex_nr = el.vertices[0].nr
                 break
                 
        for step in range(steps):
            t += dt
            ramp = min(t / t_ramp, 1.0)
            u_now = ramp * u_flow
            T_inlet_now = T_inlet_init + ramp * (T_inlet - T_inlet_init)
            C2_param.Set(C1 * u_now)
            if inlet_vertex_nr >= 0:
                Tp_sol.vec[inlet_vertex_nr] = T_inlet_now
                
            solve_newton_instrumented(R_trans, gfu, fes.FreeDofs(), profiler)
            
            h_n.vec.data, Ts_n.vec.data, Tp_n.vec.data = h_sol.vec, Ts_sol.vec, Tp_sol.vec
            profiler.measure_ram()
            sys.stdout.write(".")
            sys.stdout.flush()
        
        print("\nTransient finished.")
        profiler.metrics["transient"]["total_s"] = time.time() - t0_trans
        profiler.metrics["transient"]["steps"] = steps
    
    total_wall_time = time.time() - start_wall_time
    
    # 8. Compile Results
    def get_avgs(phase_key):
        m = profiler.metrics[phase_key]
        n = m["iterations"]
        if n > 0:
            return {
                "jacobian_s": m["jacobian_s"] / n,
                "residual_s": m["residual_s"] / n,
                "linear_solve_s": m["linear_solve_s"] / n
            }
        return {"jacobian_s": 0, "residual_s": 0, "linear_solve_s": 0}

    result_data = {
        "config": {"mesh_size": mesh_size, "order": order, "threads": threads, "dt": dt, "steps": steps, "length": length},
        "dofs": dofs,
        "timings": {
            "stationary": profiler.metrics["stationary"],
            "transient_total": profiler.metrics["transient"],
            "transient_avg_per_iter": get_avgs("transient"),
            "total_wall_time_s": total_wall_time
        },
        "resources": {"peak_rss_mb": profiler.peak_ram_mb},
        "metadata": {
            "hostname": platform.node(),
            "timestamp": datetime.datetime.now().isoformat(),
            "ngsolve_version": ngs.__version__
        }
    }
    
    if not output_file:
        output_file = f"bench_h{mesh_size}_p{order}_t{threads}_l{length}_{int(time.time())}.json"
        
    with open(output_file, 'w') as f:
        json.dump(result_data, f, indent=2)
        
    print(f"--- Benchmark Complete. Results saved to {output_file} ---")
    print(f"Peak RAM: {profiler.peak_ram_mb:.1f} MB")
    print(f"Stat Total: {profiler.metrics['stationary']['total_s']:.2f}s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NGSolve Coupled Solver Benchmark Runner")
    parser.add_argument("--mesh_size", type=float, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--length", type=float, default=1.0, help="Axial domain length [m]")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    run_benchmark(args.mesh_size, args.order, args.threads, args.output, args.length)
