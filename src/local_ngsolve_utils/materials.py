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
Physical material properties for soil constitutive models.

Single source of truth for measured/calibrated soil parameters.
Independent of numerical formulation (sharp, smooth, test variants).
"""

from dataclasses import dataclass

__all__ = [
    "SoilParams",
    "SANDY_LOAM_SHARP",
    "CLAY",
    "SILT_LOAM",
    "SAND",
    "GRAVEL_SAND",
]


@dataclass
class SoilParams:
    """
    Physical parameters for a single soil material.

    Hydraulic Parameters (van Genuchten + Mualem + Kozeny–Carman)
    -------------------------------------------------------------
    phi : float
        Porosity [-]
    theta_r : float
        Residual water content [-]
    alpha : float
        van Genuchten parameter [1/m]
    n : float
        van Genuchten parameter [-], must be > 1
    ell : float
        Mualem exponent [-], typically 0.5
    kint_thaw : float
        Intrinsic permeability in thawed state [m^2]

    Thermal Parameters (geometric mixing / Lichtenecker)
    ----------------------------------------------------
    ks : float
        Thermal conductivity of solid phase [W/(m·K)]
    k_l : float
        Thermal conductivity of liquid water [W/(m·K)]
    k_i : float
        Thermal conductivity of ice [W/(m·K)]
    k_a : float
        Thermal conductivity of air [W/(m·K)]
    rho_c_s : float
        Volumetric heat capacity of solid [J/(m^3·K)]
    rho_c_l : float
        Volumetric heat capacity of liquid [J/(m^3·K)]
    rho_c_i : float
        Volumetric heat capacity of ice [J/(m^3·K)]

    Global Constants
    ----------------
    rho_w : float
        Density of liquid water [kg/m^3]
    g : float
        Gravitational acceleration [m/s^2]
    Lf : float
        Latent heat of fusion [J/kg]
    Tm : float
        Melting temperature [K]
    """

    # Hydraulic (van Genuchten + Mualem + Kozeny–Carman)
    phi: float
    theta_r: float
    alpha: float  # [1/m]
    n: float  # n > 1
    ell: float  # Mualem ℓ
    kint_thaw: float  # intrinsic perm in thawed state [m^2]
    # Thermal (geometric/Lichtenecker mix)
    ks: float  # thermal k solid
    k_l: float  # thermal k liquid
    k_i: float  # thermal k ice
    k_a: float  # thermal k air
    rho_c_s: float  # volumetric heat capacity solid [J/(m^3 K)]
    rho_c_l: float  # volumetric heat capacity liquid
    rho_c_i: float  # volumetric heat capacity ice
    # Globals
    rho_w: float = 1000.0  # [kg/m^3]
    g: float = 9.80665  # [m/s^2]
    Lf: float = 3.34e5  # [J/kg]
    Tm: float = 273.15  # [K]


# =============================================================================
# STANDARD MATERIAL PRESETS
# =============================================================================

# Reference material (sandy loam, sharp formulation)
# Used as baseline for testing sharp vs smoothed constitutive relations
SANDY_LOAM_SHARP = SoilParams(
    # Hydraulic
    phi=0.35,
    theta_r=0.05,
    alpha=0.5,  # [1/m]
    n=1.6,
    ell=0.5,
    kint_thaw=1e-12,  # [m^2]
    # Thermal
    ks=2.0,  # [W/(m·K)]
    k_l=0.6,
    k_i=2.2,
    k_a=0.025,
    rho_c_s=2.0e6,  # [J/(m^3·K)]
    rho_c_l=4.2e6,
    rho_c_i=1.9e6,
)

# Clay (fine-grained, low permeability)
CLAY = SoilParams(
    phi=0.38,
    theta_r=0.068,
    alpha=0.8,
    n=1.09,
    ell=0.5,
    kint_thaw=1.02e-16,
    ks=2.5,
    k_l=0.6,
    k_i=2.2,
    k_a=0.025,
    rho_c_s=2.2e6,
    rho_c_l=4.2e6,
    rho_c_i=1.9e6,
)

# Fine soil (silt loam)
SILT_LOAM = SoilParams(
    phi=0.45,
    theta_r=0.067,
    alpha=2.0,
    n=1.41,
    ell=0.5,
    kint_thaw=1.02e-13,
    ks=2.0,
    k_l=0.6,
    k_i=2.2,
    k_a=0.025,
    rho_c_s=2.0e6,
    rho_c_l=4.2e6,
    rho_c_i=1.9e6,
)

# Sand (medium-grained)
SAND = SoilParams(
    phi=0.43,
    theta_r=0.045,
    alpha=14.5,
    n=2.68,
    ell=0.5,
    kint_thaw=1.02e-11,
    ks=2.0,
    k_l=0.6,
    k_i=2.2,
    k_a=0.025,
    rho_c_s=2.0e6,
    rho_c_l=4.2e6,
    rho_c_i=1.9e6,
)

# Coarse soil (gravelly sand, high permeability)
GRAVEL_SAND = SoilParams(
    phi=0.35,
    theta_r=0.020,
    alpha=30.0,
    n=3.50,
    ell=0.5,
    kint_thaw=1.02e-9,
    ks=2.5,
    k_l=0.6,
    k_i=2.2,
    k_a=0.025,
    rho_c_s=2.2e6,
    rho_c_l=4.2e6,
    rho_c_i=1.9e6,
)
