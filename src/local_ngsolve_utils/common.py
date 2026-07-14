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

"""
Shared helper utilities for constitutive-law implementations.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional

from ngsolve import (
    CoefficientFunction as CF,
    IfPos,
    exp,
    log,
    y,
    z,
)

from .materials import SoilParams

__all__ = [
    "SoilParamsCF",
    "make_params_cf",
    "material_indicators",
    "ez_cf",
    "vertical_coord_cf",
    "clamp_cf",
    "safe_div_cf",
    "pow_cf",
    "mu_water_cf",
]


# ========= CF-safe helpers =========

def clamp_cf(val, lo, hi):
    """min(max(val, lo), hi) with CoefficientFunction ops."""
    return IfPos(val - lo, IfPos(hi - val, val, hi), lo)


def safe_div_cf(num, den, eps):
    """num / max(den, eps) with CoefficientFunction ops."""
    den_safe = IfPos(den - eps, den, eps)
    return num / den_safe


def pow_cf(base, exponent, *, base_lo=1e-30, base_hi=1e30):
    """Power for CFs with CF exponents: base^exponent."""
    b = clamp_cf(base, base_lo, base_hi)
    return exp(exponent * log(b))


def mu_water_cf(T, mu_min=1e-6, mu_max=1e3):
    """Vogel–Andrade dynamic viscosity (Pa·s), temperature in Kelvin."""
    LN10 = 2.302585092994046
    T_C = T - 273.15
    mu = 2.414e-5 * exp(LN10 * (247.8 / (T_C + 133.15)))
    return clamp_cf(mu, mu_min, mu_max)


def ez_cf(mesh):
    """Vertical unit vector e_z as CF, matching mesh dimension."""
    if mesh.dim == 2:
        return CF((0, 1))
    if mesh.dim == 3:
        return CF((0, 0, 1))
    raise ValueError(f"Unsupported mesh dimension: {mesh.dim}")


def vertical_coord_cf(mesh):
    """Return vertical coordinate CF (y in 2D, z in 3D)."""
    return y if mesh.dim == 2 else z


def material_indicators(mesh, material_to_preset):
    """Dict {material: indicator CF} equal to 1 on that material, 0 elsewhere."""
    inds = {}
    mats = list(mesh.GetMaterials())
    for mat in mats:
        values = {mm: 1.0 if mm == mat else 0.0 for mm in mats}
        inds[mat] = mesh.MaterialCF(values)
    return {
        m: inds[m]
        for m in material_to_preset.keys()
        if m in inds
    }


# ========= Parameter schema =========

@dataclass
class SoilParamsCF:
    """Bundle of CoefficientFunctions (piecewise-by-material) + viscosity model."""

    phi: CF
    theta_r: CF
    alpha: CF
    n: CF
    ell: CF
    kint_thaw: CF
    ks: CF
    k_l: CF
    k_i: CF
    k_a: CF
    rho_c_s: CF
    rho_c_l: CF
    rho_c_i: CF
    rho_w: CF
    g: CF
    Lf: CF
    Tm: CF
    mu_model: Callable[[CF], CF]


def make_params_cf(
    mesh,
    material_to_preset: Dict[str, SoilParams],
    *,
    default: Optional[SoilParams] = None,
    require_all: bool = True,
    mu_model: Optional[Callable[[CF], CF]] = None,
) -> SoilParamsCF:
    """Build piecewise-by-material CFs for each parameter using mesh.MaterialCF."""
    mats = list(mesh.GetMaterials())
    missing = [m for m in mats if m not in material_to_preset]
    if missing and require_all and default is None:
        raise ValueError(f"Missing presets for materials: {missing}")

    def mk(field):
        table = {}
        for mat in mats:
            sp = material_to_preset.get(mat, default)
            if sp is None:
                raise ValueError(
                    f"No preset for material '{mat}' and no default provided."
                )
            table[mat] = getattr(sp, field)
        return mesh.MaterialCF(table)

    return SoilParamsCF(
        phi=mk("phi"),
        theta_r=mk("theta_r"),
        alpha=mk("alpha"),
        n=mk("n"),
        ell=mk("ell"),
        kint_thaw=mk("kint_thaw"),
        ks=mk("ks"),
        k_l=mk("k_l"),
        k_i=mk("k_i"),
        k_a=mk("k_a"),
        rho_c_s=mk("rho_c_s"),
        rho_c_l=mk("rho_c_l"),
        rho_c_i=mk("rho_c_i"),
        rho_w=mk("rho_w"),
        g=mk("g"),
        Lf=mk("Lf"),
        Tm=mk("Tm"),
        mu_model=mu_model if mu_model is not None else mu_water_cf,
    )
