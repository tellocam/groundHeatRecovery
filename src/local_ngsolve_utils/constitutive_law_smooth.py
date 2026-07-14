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
Smooth constitutive law for unsaturated/freezing Richards + thermal.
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
    "ConstitutiveSmooth",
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


class ConstitutiveSmooth:
    """
    Smooth constitutive law for unsaturated + freezing Richards + heat.

    Uses additive suction model with softplus smoothing:
    psi_total = smooth_max(-h, 0) + smooth_max(Hc*(Tm-T), 0)

    Key feature: Uses SEPARATE epsilon parameters for different units:
    - eps_smooth (0.05): For suction quantities [m]. Offset 0.035m negligible vs 100m.
    - eps_theta (0.001): For phase fractions [-]. Offset 0.0007 negligible vs 0.3.

    This eliminates the 14% spurious ice artifact seen with eps_forward=0.2 in
    ConstitutiveTest, while preserving mass conservation and smooth derivatives.

    Smoothing parameters:
        eps_smooth: Width of smooth max for suction [m]
        eps_theta: Width of smooth max for phase fractions [-] (MUST be small!)
        eps_chi_floor: Floor for chi/psi to prevent autodiff NaN
        eps_freeze, eps_cap, eps_branch, eps_latent: Sigmoid widths for derivatives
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
        # Smoothing parameters
        eps_smooth: float = 0.05,         # For suction quantities [m]
        eps_theta: float = 0.001,         # For phase fractions [-] (must be small!)
        eps_chi_floor: float = 1e-3,
        eps_freeze: float = 0.1,
        eps_cap: float = 0.05,
        eps_branch: float = 0.01,
        eps_latent: float = 0.1,
        clamp_range: float = 20.0,
        freezing: bool = True,
    ):
        assert closure in ("unsat_freezing", "saturated_freezing", "exponential_tracy")
        self.closure = closure
        # When False, ice physics is switched off everywhere: liquid follows the
        # capillary van Genuchten branch only (no cryosuction), theta_i := 0, and
        # the latent term is dropped from the enthalpy. This is the "without phase
        # change" twin baseline used for the seasonal comparison (paper eq:nopc).
        self.freezing = freezing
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
        # Smoothing parameters
        self.eps_smooth = eps_smooth
        self.eps_theta = eps_theta        # Separate small eps for phase fractions
        self.eps_chi_floor = eps_chi_floor
        self.eps_freeze = eps_freeze
        self.eps_cap = eps_cap
        self.eps_branch = eps_branch
        self.eps_latent = eps_latent
        self.clamp_range = clamp_range

    def Hc(self, p: SoilParamsCF):
        """Clapeyron slope [m/K]."""
        return p.Lf / (p.g * p.Tm)

    def chi(self, h: CF, T: CF, p: SoilParamsCF):
        """Freezing suction chi = smooth_max(Hc*(Tm - T) - h, 0) [m].

        Uses shifted softplus for smooth max. Output is floored to eps_chi_floor
        to prevent autodiff NaN in downstream pow_cf calls.
        """
        chi_raw = self.Hc(p) * (p.Tm - T) - h
        chi_smooth = self._smooth_max_with_zero(chi_raw, self.eps_smooth)
        return chi_smooth + self.eps_chi_floor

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

    @staticmethod
    def _smooth_max_with_zero(x, eps):
        """Smooth max(x, 0) using a numerically stable softplus.

        Stable form: max(x, 0) + eps*log(1 + exp(-|x|/eps)). The exponent is
        always <= 0, so this never overflows. The naive form eps*log(1+exp(x/eps))
        overflows to inf (then NaN downstream) once x/eps > ~709; that bites at
        deep freezing suction, where psi_frz = Hc*(Tm-T) reaches tens of metres,
        so with eps=0.05 the naive form blows up for soil colder than ~-0.28 C.
        Values and derivatives match the naive softplus exactly.

        Asymptotics:
        - x >> eps: returns x
        - x << -eps: returns 0
        - x = 0: returns eps * log(2) (small baseline offset)

        NOTE: Has baseline offset eps*log(2) at x=0. For phase fractions,
        use small eps_theta (0.001) so offset is negligible (0.0007).
        """
        ax = IfPos(x, x, -x)                       # |x|
        return IfPos(x, x, 0.0) + eps * log(1.0 + exp(-ax / eps))

    def _smooth_indicator(self, x, eps):
        """Smooth Heaviside sigmoid with clamping to prevent overflow.

        Returns ~1 if x > 0, ~0 if x < 0, with smooth transition.
        The argument x/eps is clamped to [-clamp_range, clamp_range] to prevent
        exp() overflow in NGSolve's autodiff.
        """
        z = x / eps
        z_clamped = IfPos(
            z + self.clamp_range,
            IfPos(self.clamp_range - z, z, self.clamp_range),
            -self.clamp_range
        )
        return 1.0 / (1.0 + exp(-z_clamped))

    def Se_frz(self, chi: CF, p: SoilParamsCF):
        """van Genuchten effective saturation on χ (freezing branch)."""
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
        """van Genuchten effective saturation on suction psi=smooth_max(-h,0) (capillary).

        Uses shifted softplus for smooth max. psi is floored to eps_chi_floor
        to prevent autodiff NaN.
        """
        psi = self._smooth_max_with_zero(-h, self.eps_smooth)
        psi_safe = psi + self.eps_chi_floor

        if self.fast_per_material and self.presets and self.indicators:
            acc = 0.0
            for mat, sp in self.presets.items():
                ind = self.indicators[mat]
                n = sp.n
                m = 1.0 - 1.0 / n
                Se = (1.0 + (sp.alpha * psi_safe) ** n) ** (-m)
                Se = clamp_cf(Se, self.eps_Se, 1.0 - self.eps_Se)
                acc = acc + ind * Se
            return acc
        n = p.n
        m = 1.0 - 1.0 / n
        return clamp_cf(
            pow_cf(1.0 + pow_cf(p.alpha * psi_safe, n), -m), self.eps_Se, 1.0 - self.eps_Se
        )

    def Se_total(self, h: CF, T: CF, p: SoilParamsCF):
        """van Genuchten with additive suction using smooth max.

        psi_total = smooth_max(-h, 0) + smooth_max(Hc*(Tm-T), 0)
        """
        psi_cap = self._smooth_max_with_zero(-h, self.eps_smooth)
        psi_frz = self._smooth_max_with_zero(self.Hc(p) * (p.Tm - T), self.eps_smooth)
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
        """Returns (theta_l, theta_i, theta_a).

        Uses softplus with SMALL eps_theta (0.001) for phase fraction smoothing.
        Baseline offset is eps_theta * log(2) = 0.0007 (negligible vs phi ~ 0.3).
        """
        if self.closure == "exponential_tracy":
            abs_h = IfPos(h, h, -h)
            theta_l = IfPos(
                h,
                p.phi,
                p.theta_r + (p.phi - p.theta_r) / (1.0 + p.alpha * abs_h),
            )
            theta_i = CF(0.0)
            theta_a = self._smooth_max_with_zero(p.phi - theta_l, self.eps_theta)
            return theta_l, theta_i, theta_a
        if self.closure == "unsat_freezing":
            theta_w_cap = p.theta_r + (p.phi - p.theta_r) * self.Se_cap(h, p)
            if not self.freezing:
                # No-phase-change twin (eq:nopc): capillary branch only, no ice.
                theta_a = self._smooth_max_with_zero(p.phi - theta_w_cap, self.eps_theta)
                return theta_w_cap, CF(0.0), theta_a
            Se_total = self.Se_total(h, T, p)
            theta_l = p.theta_r + (p.phi - p.theta_r) * Se_total
            # Use small eps_theta: offset 0.0007 is negligible
            theta_i = self._smooth_max_with_zero(theta_w_cap - theta_l, self.eps_theta)
            theta_a = self._smooth_max_with_zero(p.phi - theta_w_cap, self.eps_theta)
            return theta_l, theta_i, theta_a
        # saturated_freezing
        Se_ = self.Se_frz(self.chi(h, T, p), p)
        theta_l = p.theta_r + (p.phi - p.theta_r) * Se_
        theta_i = self._smooth_max_with_zero(p.phi - theta_l, self.eps_theta)
        theta_a = self._smooth_max_with_zero(p.phi - theta_l - theta_i, self.eps_theta)
        return theta_l, theta_i, theta_a

    def phi_eff(self, h: CF, T: CF, p: SoilParamsCF):
        """Transport porosity = φ - θ_i (clamped)."""
        _, theta_i, _ = self.phase_fractions(h, T, p)
        return clamp_cf(p.phi - theta_i, self.kc_guard, 1.0 - self.kc_guard)

    def S_eff(self, h: CF, T: CF, p: SoilParamsCF):
        """Effective liquid saturation S_eff = (θ_l - θ_r) / (φ_eff - θ_r)."""
        theta_l, _, _ = self.phase_fractions(h, T, p)
        denom = self.phi_eff(h, T, p) - p.theta_r
        return clamp_cf(
            safe_div_cf(theta_l - p.theta_r, denom, self.kc_guard),
            self.eps_Se,
            1.0 - self.eps_Se,
        )

    def mu(self, T: CF, p: SoilParamsCF):
        """Dynamic viscosity μ(T) [Pa·s]."""
        mu = p.mu_model(T)
        return clamp_cf(mu, self.mu_min, self.mu_max)

    def kint_eff(self, h: CF, T: CF, p: SoilParamsCF):
        """Intrinsic permeability via Kozeny–Carman scaling by φ_eff."""
        pe = self.phi_eff(h, T, p)
        num = (pe**3) / ((1.0 - pe) ** 2)
        den = (p.phi**3) / ((1.0 - p.phi) ** 2)
        return p.kint_thaw * (num / den)

    def Ksat(self, h: CF, T: CF, p: SoilParamsCF):
        """Saturated hydraulic conductivity K_sat = (ρ_w g / μ) * k_int_eff [m/s]."""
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
        """Effective thermal conductivity via geometric (Lichtenecker) mix [W/(m·K)]."""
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
        """Effective volumetric heat capacity [J/(m^3·K)]."""
        theta_l, theta_i, _ = self.phase_fractions(h, T, p)
        return p.rho_c_s * (1.0 - p.phi) + p.rho_c_l * theta_l + p.rho_c_i * theta_i

    def enthalpy(self, h: CF, T: CF, p: SoilParamsCF, *, latent_on: str = "liquid"):
        """Enthalpy H = (ρc)_eff * T + ρ_w L_f θ_latent [J/m^3]."""
        if not self.freezing:
            # No-phase-change twin (eq:nopc): L_f := 0, sensible heat only.
            return self.rho_c_eff(h, T, p) * T
        theta_l, theta_i, _ = self.phase_fractions(h, T, p)
        theta_lat = theta_l if latent_on == "liquid" else theta_i
        return self.rho_c_eff(h, T, p) * T + p.rho_w * p.Lf * theta_lat

    def dtheta_l(self, h: CF, T: CF, p: SoilParamsCF) -> Tuple[CF, CF]:
        """(C, ChT) = (dtheta_l/dh, dtheta_l/dT) under unsat-freezing closure.

        Uses smooth indicators for Newton convergence.
        """
        n = p.n
        m = 1.0 - 1.0 / n

        if not self.freezing:
            # No-phase-change twin (eq:nopc): only the capillary branch stores
            # mass, and theta_l is T-independent, so ChT = 0. Keep this consistent
            # with phase_fractions(freezing=False) above.
            psi = self._smooth_max_with_zero(-h, self.eps_smooth)
            psi_safe = psi + self.eps_chi_floor
            baseC = p.alpha * psi_safe
            uC = 1.0 + pow_cf(baseC, n)
            dSeC_dpsi = -m * pow_cf(uC, -(m + 1.0)) * n * pow_cf(baseC, n - 1.0) * p.alpha
            a_cap = self._smooth_indicator(-h, self.eps_cap)
            C = (p.phi - p.theta_r) * dSeC_dpsi * (-1.0) * a_cap
            return C, CF(0.0)

        # Compute raw arguments BEFORE flooring for smooth indicators
        chi_raw = self.Hc(p) * (p.Tm - T) - h
        psi_raw = -h

        # Floored chi for Se evaluation
        chi = self.chi(h, T, p)
        baseF = p.alpha * chi
        uF = 1.0 + pow_cf(baseF, n)
        dSeF_dchi = -m * pow_cf(uF, -(m + 1.0)) * n * pow_cf(baseF, n - 1.0) * p.alpha

        # Use RAW arguments for smooth indicators
        a_freeze_h = self._smooth_indicator(chi_raw, self.eps_freeze)
        a_freeze_T = self._smooth_indicator(chi_raw, self.eps_latent)
        dA_dh = (p.phi - p.theta_r) * dSeF_dchi * (-1.0) * a_freeze_h
        dA_dT = (p.phi - p.theta_r) * dSeF_dchi * (-self.Hc(p)) * a_freeze_T

        # Floored psi for Se evaluation
        psi = self._smooth_max_with_zero(-h, self.eps_smooth)
        psi_safe = psi + self.eps_chi_floor
        baseC = p.alpha * psi_safe
        uC = 1.0 + pow_cf(baseC, n)
        dSeC_dpsi = -m * pow_cf(uC, -(m + 1.0)) * n * pow_cf(baseC, n - 1.0) * p.alpha

        # Use RAW argument for smooth indicator
        a_cap = self._smooth_indicator(psi_raw, self.eps_cap)
        dB_dh = (p.phi - p.theta_r) * dSeC_dpsi * (-1.0) * a_cap

        A = p.theta_r + (p.phi - p.theta_r) * self.Se_frz(chi, p)
        B = p.theta_r + (p.phi - p.theta_r) * self.Se_cap(h, p)
        active_frz = self._smooth_indicator(B - A, self.eps_branch)

        # Product rule for active_frz derivatives
        d_active_frz_dh = active_frz * (1.0 - active_frz) * (dB_dh - dA_dh) / self.eps_branch
        d_active_frz_dT = -active_frz * (1.0 - active_frz) * dA_dT / self.eps_branch

        C = active_frz * dA_dh + (1.0 - active_frz) * dB_dh + d_active_frz_dh * (A - B)
        ChT = active_frz * dA_dT + d_active_frz_dT * (A - B)
        return C, ChT

    def d_rho_c_eff(self, h: CF, T: CF, p: SoilParamsCF) -> Tuple[CF, CF]:
        """Derivatives of (rho*c)_eff wrt (T,h) via theta_l and theta_i.

        Uses smooth indicators for Newton convergence.
        """
        C, ChT = self.dtheta_l(h, T, p)
        n = p.n
        m = 1.0 - 1.0 / n

        # Compute raw argument for smooth indicator
        psi_raw = -h
        psi = self._smooth_max_with_zero(-h, self.eps_smooth)
        psi_safe = psi + self.eps_chi_floor
        baseC = p.alpha * psi_safe
        uC = 1.0 + pow_cf(baseC, n)
        dSeC_dpsi = -m * pow_cf(uC, -(m + 1.0)) * n * pow_cf(baseC, n - 1.0) * p.alpha

        a_cap = self._smooth_indicator(psi_raw, self.eps_cap)
        dB_dh = (p.phi - p.theta_r) * dSeC_dpsi * (-1.0) * a_cap

        chi = self.chi(h, T, p)
        chi_raw = self.Hc(p) * (p.Tm - T) - h
        A = p.theta_r + (p.phi - p.theta_r) * self.Se_frz(chi, p)
        B = p.theta_r + (p.phi - p.theta_r) * self.Se_cap(h, p)
        active_frz = self._smooth_indicator(B - A, self.eps_branch)

        # Recompute dA_dh, dA_dT without product rule for theta_i calc
        baseF = p.alpha * chi
        uF = 1.0 + pow_cf(baseF, n)
        dSeF_dchi = -m * pow_cf(uF, -(m + 1.0)) * n * pow_cf(baseF, n - 1.0) * p.alpha
        a_freeze_h = self._smooth_indicator(chi_raw, self.eps_freeze)
        a_freeze_T = self._smooth_indicator(chi_raw, self.eps_latent)
        dA_dh = (p.phi - p.theta_r) * dSeF_dchi * (-1.0) * a_freeze_h
        dA_dT = (p.phi - p.theta_r) * dSeF_dchi * (-self.Hc(p)) * a_freeze_T

        # Product rule for active_frz
        d_active_frz_dh = active_frz * (1.0 - active_frz) * (dB_dh - dA_dh) / self.eps_branch
        d_active_frz_dT = -active_frz * (1.0 - active_frz) * dA_dT / self.eps_branch

        dtheta_i_dT = d_active_frz_dT * (B - A) + active_frz * (0.0 - dA_dT)
        dtheta_i_dh = d_active_frz_dh * (B - A) + active_frz * (dB_dh - dA_dh)

        d_rce_dT = p.rho_c_l * ChT + p.rho_c_i * dtheta_i_dT
        d_rce_dh = p.rho_c_l * C + p.rho_c_i * dtheta_i_dh
        return d_rce_dT, d_rce_dh

    def dH(self, h: CF, T: CF, p: SoilParamsCF, *, latent_on: str = "liquid") -> Tuple[CF, CF]:
        """(dH/dT, dH/dh), H = (rho*c)_eff T + rho_w L_f theta_latent.

        Uses smooth indicators for Newton convergence.
        """
        C, ChT = self.dtheta_l(h, T, p)
        d_rce_T, d_rce_h = self.d_rho_c_eff(h, T, p)
        rhoce = self.rho_c_eff(h, T, p)

        if latent_on == "ice":
            n = p.n
            m = 1.0 - 1.0 / n

            # Compute raw argument for smooth indicator
            psi_raw = -h
            psi = self._smooth_max_with_zero(-h, self.eps_smooth)
            psi_safe = psi + self.eps_chi_floor
            baseC = p.alpha * psi_safe
            uC = 1.0 + pow_cf(baseC, n)
            dSeC_dpsi = (
                -m * pow_cf(uC, -(m + 1.0)) * n * pow_cf(baseC, n - 1.0) * p.alpha
            )
            a_cap = self._smooth_indicator(psi_raw, self.eps_cap)
            dB_dh = (p.phi - p.theta_r) * dSeC_dpsi * (-1.0) * a_cap

            chi = self.chi(h, T, p)
            chi_raw = self.Hc(p) * (p.Tm - T) - h
            A = p.theta_r + (p.phi - p.theta_r) * self.Se_frz(chi, p)
            B = p.theta_r + (p.phi - p.theta_r) * self.Se_cap(h, p)
            active_frz = self._smooth_indicator(B - A, self.eps_branch)

            # Product rule for theta_i = active_frz * (B - A)
            baseF = p.alpha * chi
            uF = 1.0 + pow_cf(baseF, n)
            dSeF_dchi = -m * pow_cf(uF, -(m + 1.0)) * n * pow_cf(baseF, n - 1.0) * p.alpha
            a_freeze_h = self._smooth_indicator(chi_raw, self.eps_freeze)
            a_freeze_T = self._smooth_indicator(chi_raw, self.eps_latent)
            dA_dh = (p.phi - p.theta_r) * dSeF_dchi * (-1.0) * a_freeze_h
            dA_dT = (p.phi - p.theta_r) * dSeF_dchi * (-self.Hc(p)) * a_freeze_T

            # Product rule for active_frz
            d_active_frz_dh = active_frz * (1.0 - active_frz) * (dB_dh - dA_dh) / self.eps_branch
            d_active_frz_dT = -active_frz * (1.0 - active_frz) * dA_dT / self.eps_branch

            dtheta_lat_T = d_active_frz_dT * (B - A) + active_frz * (0.0 - dA_dT)
            dtheta_lat_h = d_active_frz_dh * (B - A) + active_frz * (dB_dh - dA_dh)
        else:
            dtheta_lat_T = ChT
            dtheta_lat_h = C

        dH_dT = rhoce + T * d_rce_T + p.rho_w * p.Lf * dtheta_lat_T
        dH_dh = T * d_rce_h + p.rho_w * p.Lf * dtheta_lat_h
        return dH_dT, dH_dh

    def qD(self, h: CF, T: CF, p: SoilParamsCF, ez: CF):
        """Darcy flux q = -K(h,T,p) * (∇h + e_z) [m/s]."""
        return -self.K(h, T, p) * (grad(h) + ez)
