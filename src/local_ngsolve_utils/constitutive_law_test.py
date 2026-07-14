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
Test constitutive law for development and debugging.

This is a DUPLICATE of ConstitutiveSharp, intended for experimentation.
When developing new features or testing modifications, use this class
to avoid breaking the production Sharp and Smooth implementations.

For production use:
- ConstitutiveSharp: Truly sharp, no smoothing or regularization
- ConstitutiveSmooth: Regularized for phase transitions, handles large timesteps
"""

from typing import Dict, Optional, Tuple

from ngsolve import (
    CoefficientFunction as CF,
    IfPos,
    grad,
    exp,
    log,
)

from .common import (
    SoilParamsCF,
    clamp_cf,
    ez_cf,
    make_params_cf,
    material_indicators,
    mu_water_cf,
    pow_cf,
    safe_div_cf,
    vertical_coord_cf,
)
from .materials import (
    SoilParams,
    SANDY_LOAM_SHARP,
    CLAY,
    SILT_LOAM,
    SAND,
    GRAVEL_SAND,
)

__all__ = [
    "SoilParams",
    "SoilParamsCF",
    "make_params_cf",
    "material_indicators",
    "ConstitutiveTest",
    "ez_cf",
    "vertical_coord_cf",
    "clamp_cf",
    "safe_div_cf",
    "pow_cf",
    "mu_water_cf",
    "SANDY_LOAM_SHARP",
    "CLAY",
    "SILT_LOAM",
    "SAND",
    "GRAVEL_SAND",
]


class ConstitutiveTest:
    """
    Test constitutive law for development and debugging.

    This is a DUPLICATE of ConstitutiveSharp. Use this class for experimentation
    and testing new features without risk of breaking production code.

    Identical interface to ConstitutiveSharp and ConstitutiveSmooth.
    Uses additive suction model with sharp (IfPos) branching:
    psi_total = max(-h,0) + max(Hc*(Tm-T),0)
    """

    def __init__(
        self,
        *,
        closure: str = "unsat_freezing",
        eps_Se: float = 1e-12,
        eps_a: float = 1e-12,
        kc_guard: float = 1e-6,
        K_min: float = 1e-16,
        mu_min: float = 1e-6,
        mu_max: float = 1e3,
        k_geom_lo: float = 1e-12,
        fast_per_material: bool = True,
        presets: Optional[Dict[str, SoilParams]] = None,
        indicators: Optional[Dict[str, CF]] = None,
    ):
        assert closure in ("unsat_freezing", "saturated_freezing", "exponential_tracy")
        self.closure = closure
        self.eps_Se = eps_Se
        self.eps_a = eps_a
        self.kc_guard = kc_guard
        self.K_min = K_min
        self.mu_min = mu_min
        self.mu_max = mu_max
        self.k_geom_lo = k_geom_lo
        self.fast_per_material = fast_per_material
        self.presets = presets
        self.indicators = indicators

    def Hc(self, p: SoilParamsCF):
        """Clapeyron slope [m/K]."""
        return p.Lf / (p.g * p.Tm)

    def chi(self, h: CF, T: CF, p: SoilParamsCF):
        """Freezing suction chi = max(Hc*(Tm - T) - h, 0) [m]."""
        return self._max_cf(self.Hc(p) * (p.Tm - T) - h, 0.0)

    @staticmethod
    def _min_cf(A, B):
        """Sharp min(A, B) using IfPos."""
        return IfPos(B - A, A, B)

    @staticmethod
    def _max_cf(A, B):
        """Sharp max(A, B) using IfPos."""
        return IfPos(A - B, A, B)

    @staticmethod
    def _indicator_positive(x):
        """Sharp Heaviside indicator: 1 if x>0, 0 if x<0."""
        return IfPos(x, 1.0, 0.0)

    def Se_frz(self, chi: CF, p: SoilParamsCF):
        """van Genuchten effective saturation on chi (freezing branch)."""
        if self.fast_per_material and self.presets and self.indicators:
            acc = 0.0
            for mat, sp in self.presets.items():
                ind = self.indicators[mat]
                n = sp.n
                m = 1.0 - 1.0 / n
                Se = (1.0 + (sp.alpha * chi) ** n) ** (-m)
                Se = clamp_cf(Se, self.eps_Se, 1.0 - self.eps_Se)
                acc = acc + ind * Se
            return acc
        n = p.n
        m = 1.0 - 1.0 / n
        return clamp_cf(
            pow_cf(1.0 + pow_cf(p.alpha * chi, n), -m), self.eps_Se, 1.0 - self.eps_Se
        )

    def Se_cap(self, h: CF, p: SoilParamsCF):
        """van Genuchten effective saturation on suction psi=max(-h,0) (capillary branch)."""
        if self.fast_per_material and self.presets and self.indicators:
            acc = 0.0
            psi = IfPos(-h, -h, 0.0)
            for mat, sp in self.presets.items():
                ind = self.indicators[mat]
                n = sp.n
                m = 1.0 - 1.0 / n
                Se = (1.0 + (sp.alpha * psi) ** n) ** (-m)
                Se = clamp_cf(Se, self.eps_Se, 1.0 - self.eps_Se)
                acc = acc + ind * Se
            return acc
        n = p.n
        m = 1.0 - 1.0 / n
        psi = IfPos(-h, -h, 0.0)
        return clamp_cf(
            pow_cf(1.0 + pow_cf(p.alpha * psi, n), -m), self.eps_Se, 1.0 - self.eps_Se
        )

    def Se_total(self, h: CF, T: CF, p: SoilParamsCF):
        """van Genuchten with additive suction: psi_total = max(-h,0) + max(Hc*(Tm-T),0)."""
        psi_cap = self._max_cf(-h, 0.0)
        psi_frz = self._max_cf(self.Hc(p) * (p.Tm - T), 0.0)
        psi_total = psi_cap + psi_frz

        if self.fast_per_material and self.presets and self.indicators:
            acc = 0.0
            for mat, sp in self.presets.items():
                ind = self.indicators[mat]
                n = sp.n
                m = 1.0 - 1.0 / n
                base = sp.alpha * psi_total
                Se = (1.0 + base**n) ** (-m)
                Se = clamp_cf(Se, self.eps_Se, 1.0 - self.eps_Se)
                acc = acc + ind * Se
            return acc
        n = p.n
        m = 1.0 - 1.0 / n
        return clamp_cf(
            pow_cf(1.0 + pow_cf(p.alpha * psi_total, n), -m),
            self.eps_Se,
            1.0 - self.eps_Se,
        )

    def phase_fractions(self, h: CF, T: CF, p: SoilParamsCF) -> Tuple[CF, CF, CF]:
        """Returns (theta_l, theta_i, theta_a)."""
        if self.closure == "exponential_tracy":
            abs_h = IfPos(h, h, -h)
            theta_l = IfPos(
                h,
                p.phi,
                p.theta_r + (p.phi - p.theta_r) / (1.0 + p.alpha * abs_h),
            )
            theta_i = CF(0.0)
            theta_a = self._max_cf(p.phi - theta_l, 0.0)
            return theta_l, theta_i, theta_a
        if self.closure == "unsat_freezing":
            Se_total = self.Se_total(h, T, p)
            theta_l = p.theta_r + (p.phi - p.theta_r) * Se_total
            theta_w_cap = p.theta_r + (p.phi - p.theta_r) * self.Se_cap(h, p)
            theta_i = self._max_cf(theta_w_cap - theta_l, 0.0)
            theta_a = self._max_cf(p.phi - theta_w_cap, 0.0)
            return theta_l, theta_i, theta_a
        # saturated_freezing
        Se_ = self.Se_frz(self.chi(h, T, p), p)
        theta_l = p.theta_r + (p.phi - p.theta_r) * Se_
        theta_i = self._max_cf(p.phi - theta_l, 0.0)
        theta_a = self._max_cf(p.phi - theta_l - theta_i, 0.0)
        return theta_l, theta_i, theta_a

    def phi_eff(self, h: CF, T: CF, p: SoilParamsCF):
        """Transport porosity = phi - theta_i (clamped)."""
        _, theta_i, _ = self.phase_fractions(h, T, p)
        return clamp_cf(p.phi - theta_i, self.kc_guard, 1.0 - self.kc_guard)

    def S_eff(self, h: CF, T: CF, p: SoilParamsCF):
        """Effective liquid saturation S_eff = (theta_l - theta_r) / (phi_eff - theta_r)."""
        theta_l, _, _ = self.phase_fractions(h, T, p)
        denom = self.phi_eff(h, T, p) - p.theta_r
        return clamp_cf(
            safe_div_cf(theta_l - p.theta_r, denom, self.kc_guard),
            self.eps_Se,
            1.0 - self.eps_Se,
        )

    def mu(self, T: CF, p: SoilParamsCF):
        """Dynamic viscosity mu(T) [Pa*s]."""
        mu = p.mu_model(T)
        return clamp_cf(mu, self.mu_min, self.mu_max)

    def kint_eff(self, h: CF, T: CF, p: SoilParamsCF):
        """Intrinsic permeability via Kozeny-Carman scaling by phi_eff."""
        pe = self.phi_eff(h, T, p)
        num = (pe**3) / ((1.0 - pe) ** 2)
        den = (p.phi**3) / ((1.0 - p.phi) ** 2)
        return p.kint_thaw * (num / den)

    def Ksat(self, h: CF, T: CF, p: SoilParamsCF):
        """Saturated hydraulic conductivity K_sat = (rho_w g / mu) * k_int_eff [m/s]."""
        return p.rho_w * p.g / self.mu(T, p) * self.kint_eff(h, T, p)

    def kr(self, h: CF, T: CF, p: SoilParamsCF):
        """Mualem relative permeability k_r(S_eff)."""
        Seff = self.S_eff(h, T, p)
        n = p.n
        m = 1.0 - 1.0 / n
        t = exp((1.0 / m) * log(clamp_cf(Seff, self.eps_Se, 1.0 - self.eps_Se)))
        a = clamp_cf(1.0 - t, self.eps_a, 1.0)
        term = 1.0 - pow_cf(a, m)
        return pow_cf(Seff, p.ell) * (term * term)

    def K(self, h: CF, T: CF, p: SoilParamsCF):
        """Total hydraulic conductivity K = K_sat * k_r, floored at K_min [m/s]."""
        if self.closure == "exponential_tracy":
            Ks = p.kint_thaw
            K_raw = IfPos(h, Ks, Ks * exp(p.alpha * h))
            return IfPos(K_raw - self.K_min, K_raw, self.K_min)
        K_raw = self.Ksat(h, T, p) * self.kr(h, T, p)
        return IfPos(K_raw - self.K_min, K_raw, self.K_min)

    def keff(self, h: CF, T: CF, p: SoilParamsCF):
        """Effective thermal conductivity via geometric (Lichtenecker) mix [W/(m*K)]."""
        theta_l, theta_i, theta_a = self.phase_fractions(h, T, p)
        ks = clamp_cf(p.ks, self.k_geom_lo, 1e30)
        kl = clamp_cf(p.k_l, self.k_geom_lo, 1e30)
        ki = clamp_cf(p.k_i, self.k_geom_lo, 1e30)
        ka = clamp_cf(p.k_a, self.k_geom_lo, 1e30)
        return exp(
            (1.0 - p.phi) * log(ks)
            + theta_l * log(kl)
            + theta_i * log(ki)
            + theta_a * log(ka)
        )

    def rho_c_eff(self, h: CF, T: CF, p: SoilParamsCF):
        """Effective volumetric heat capacity [J/(m^3*K)]."""
        theta_l, theta_i, _ = self.phase_fractions(h, T, p)
        return p.rho_c_s * (1.0 - p.phi) + p.rho_c_l * theta_l + p.rho_c_i * theta_i

    def enthalpy(self, h: CF, T: CF, p: SoilParamsCF, *, latent_on: str = "liquid"):
        """Enthalpy H = (rho*c)_eff * T + rho_w L_f theta_latent [J/m^3]."""
        theta_l, theta_i, _ = self.phase_fractions(h, T, p)
        theta_lat = theta_l if latent_on == "liquid" else theta_i
        return self.rho_c_eff(h, T, p) * T + p.rho_w * p.Lf * theta_lat

    def dtheta_l(self, h: CF, T: CF, p: SoilParamsCF) -> Tuple[CF, CF]:
        """(C, ChT) = (dtheta_l/dh, dtheta_l/dT) under unsat-freezing closure."""
        n = p.n
        m = 1.0 - 1.0 / n
        chi = self.chi(h, T, p)
        baseF = p.alpha * chi
        uF = 1.0 + pow_cf(baseF, n)
        dSeF_dchi = -m * pow_cf(uF, -(m + 1.0)) * n * pow_cf(baseF, n - 1.0) * p.alpha
        a_freeze = IfPos(chi, 1.0, 0.0)
        dA_dh = (p.phi - p.theta_r) * dSeF_dchi * (-1.0) * a_freeze
        dA_dT = (p.phi - p.theta_r) * dSeF_dchi * (-self.Hc(p)) * a_freeze

        psi = IfPos(-h, -h, 0.0)
        baseC = p.alpha * psi
        uC = 1.0 + pow_cf(baseC, n)
        dSeC_dpsi = -m * pow_cf(uC, -(m + 1.0)) * n * pow_cf(baseC, n - 1.0) * p.alpha
        a_cap = IfPos(psi, 1.0, 0.0)
        dB_dh = (p.phi - p.theta_r) * dSeC_dpsi * (-1.0) * a_cap

        A = p.theta_r + (p.phi - p.theta_r) * self.Se_frz(chi, p)
        B = p.theta_r + (p.phi - p.theta_r) * self.Se_cap(h, p)
        active_frz = IfPos(B - A, 1.0, 0.0)

        C = active_frz * dA_dh + (1.0 - active_frz) * dB_dh
        ChT = active_frz * dA_dT
        return C, ChT

    def d_rho_c_eff(self, h: CF, T: CF, p: SoilParamsCF) -> Tuple[CF, CF]:
        """Derivatives of (rho*c)_eff wrt (T,h) via theta_l and theta_i."""
        C, ChT = self.dtheta_l(h, T, p)
        n = p.n
        m = 1.0 - 1.0 / n
        psi = IfPos(-h, -h, 0.0)
        baseC = p.alpha * psi
        uC = 1.0 + pow_cf(baseC, n)
        dSeC_dpsi = -m * pow_cf(uC, -(m + 1.0)) * n * pow_cf(baseC, n - 1.0) * p.alpha
        a_cap = IfPos(psi, 1.0, 0.0)
        dB_dh = (p.phi - p.theta_r) * dSeC_dpsi * (-1.0) * a_cap

        chi = self.chi(h, T, p)
        A = p.theta_r + (p.phi - p.theta_r) * self.Se_frz(chi, p)
        B = p.theta_r + (p.phi - p.theta_r) * self.Se_cap(h, p)
        active_frz = IfPos(B - A, 1.0, 0.0)

        dtheta_i_dT = active_frz * (0.0 - ChT)
        dtheta_i_dh = active_frz * (dB_dh - C)

        d_rce_dT = p.rho_c_l * ChT + p.rho_c_i * dtheta_i_dT
        d_rce_dh = p.rho_c_l * C + p.rho_c_i * dtheta_i_dh
        return d_rce_dT, d_rce_dh

    def dH(self, h: CF, T: CF, p: SoilParamsCF, *, latent_on: str = "liquid") -> Tuple[CF, CF]:
        """(dH/dT, dH/dh), H = (rho*c)_eff T + rho_w L_f theta_latent."""
        C, ChT = self.dtheta_l(h, T, p)
        d_rce_T, d_rce_h = self.d_rho_c_eff(h, T, p)
        rhoce = self.rho_c_eff(h, T, p)

        if latent_on == "ice":
            n = p.n
            m = 1.0 - 1.0 / n
            psi = IfPos(-h, -h, 0.0)
            baseC = p.alpha * psi
            uC = 1.0 + pow_cf(baseC, n)
            dSeC_dpsi = (
                -m * pow_cf(uC, -(m + 1.0)) * n * pow_cf(baseC, n - 1.0) * p.alpha
            )
            a_cap = IfPos(psi, 1.0, 0.0)
            dB_dh = (p.phi - p.theta_r) * dSeC_dpsi * (-1.0) * a_cap

            chi = self.chi(h, T, p)
            A = p.theta_r + (p.phi - p.theta_r) * self.Se_frz(chi, p)
            B = p.theta_r + (p.phi - p.theta_r) * self.Se_cap(h, p)
            active_frz = IfPos(B - A, 1.0, 0.0)

            dtheta_lat_T = -ChT
            dtheta_lat_h = active_frz * (dB_dh - C)
        else:
            dtheta_lat_T = ChT
            dtheta_lat_h = C

        dH_dT = rhoce + T * d_rce_T + p.rho_w * p.Lf * dtheta_lat_T
        dH_dh = T * d_rce_h + p.rho_w * p.Lf * dtheta_lat_h
        return dH_dT, dH_dh

    def qD(self, h: CF, T: CF, p: SoilParamsCF, ez: CF):
        """Darcy flux q = -K(h,T,p) * (grad(h) + e_z) [m/s]."""
        return -self.K(h, T, p) * (grad(h) + ez)
