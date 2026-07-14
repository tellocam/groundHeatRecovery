# groundHeatRecoveryICP - Coupled thermal-hydraulic flow with phase change
# Copyright (C) 2024  Camilo Tello
#
# This library is free software; you can redistribute it and/or modify it
# under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation; either version 2.1 of the License, or (at
# your option) any later version.
#
# This library is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
# or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU Lesser General Public
# License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this library; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA

"""
Adaptive time stepping for coupled thermo-hydraulic problems.

This module provides LTE-based (Local Truncation Error) adaptive time stepping
for BDF1 (Backward Euler) discretization of coupled 3-field problems (h, Ts, Tp).

The algorithm follows the approach used by COMSOL/SUNDIALS:
- Estimate local truncation error from solution change
- Compute weighted RMS norm with per-field tolerances
- Adjust time step using standard formula with safety factor

References:
    - COMSOL: "Automatic Time Step and Order Selection in Time-Dependent Problems"
    - SUNDIALS IDA solver documentation (LLNL)
    - Hindmarsh et al., "SUNDIALS: Suite of Nonlinear and Differential/Algebraic
      Equation Solvers", ACM TOMS, 2005

Example usage::

    from local_ngsolve_utils import AdaptiveBDF1Controller

    # Setup (once)
    controller = AdaptiveBDF1Controller(fes, dt_init=0.1, dt_min=1e-5, dt_max=1.0)

    # Time loop
    while t < t_end:
        dt = controller.prepare_step(gfu)
        dt_param.Set(dt)

        niter, converged = Newton(R, gfu, ...)

        result = controller.finalize_step(gfu, converged, niter)

        if result.accepted:
            t += result.dt_used
            h_n.vec.data = gfu.components[0].vec
            Ts_n.vec.data = gfu.components[1].vec
            Tp_n.vec.data = gfu.components[2].vec
        else:
            controller.restore(gfu)

        print(f"t={t:.3f}, dt={result.dt_next:.4f}, err={result.error_norm:.2e}")
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from ngsolve import GridFunction


# =============================================================================
# Default tolerances for 3-field coupled problem (h, Ts, Tp)
# =============================================================================

DEFAULT_TOLERANCES: Dict[str, Dict[str, float]] = {
    'h': {'atol': 0.01, 'rtol': 0.01},    # Pressure head [m], ~1cm accuracy
    'Ts': {'atol': 0.1, 'rtol': 0.005},   # Soil temperature [K], ~0.1K accuracy
    'Tp': {'atol': 0.1, 'rtol': 0.005},   # Pipe temperature [K], ~0.1K accuracy
}

# Field names and their indices in the product space
FIELD_NAMES: Tuple[str, str, str] = ('h', 'Ts', 'Tp')
FIELD_INDICES: Dict[str, int] = {'h': 0, 'Ts': 1, 'Tp': 2}


# =============================================================================
# StepResult dataclass
# =============================================================================

@dataclass
class StepResult:
    """
    Result of adaptive time step evaluation.

    Returned by :meth:`AdaptiveBDF1Controller.finalize_step` after each
    Newton solve. Contains acceptance status, error information, and
    suggested next time step.

    Attributes:
        accepted: Whether the step was accepted.
        dt_used: Time step size that was used for this step [s].
        dt_next: Suggested time step for the next step [s].
        error_norm: Combined weighted RMS error norm (dimensionless).
                    Step accepted if error_norm < reject_threshold.
        errors_per_field: Error norm for each field {'h': ..., 'Ts': ..., 'Tp': ...}.
        niter: Number of Newton iterations (passed through for diagnostics).
        reject_reason: Reason for rejection if not accepted:
                       'none' - step accepted
                       'newton_fail' - Newton solver did not converge
                       'error_too_large' - LTE estimate exceeded threshold
    """
    accepted: bool
    dt_used: float
    dt_next: float
    error_norm: float
    errors_per_field: Dict[str, float]
    niter: int
    reject_reason: str


@dataclass
class ControllerHistory:
    """
    Storage for diagnostic history.

    Stores time stepping history for post-simulation analysis and plotting.
    All lists have the same length (one entry per attempted step).

    Attributes:
        dt: Time step sizes used [s].
        error_norm: Combined WRMS error norms.
        errors_h: Error norms for pressure head field.
        errors_Ts: Error norms for soil temperature field.
        errors_Tp: Error norms for pipe temperature field.
        accepted: Whether each step was accepted.
        niter: Newton iterations per step.
        reject_reason: Rejection reason per step.
    """
    dt: List[float] = field(default_factory=list)
    error_norm: List[float] = field(default_factory=list)
    errors_h: List[float] = field(default_factory=list)
    errors_Ts: List[float] = field(default_factory=list)
    errors_Tp: List[float] = field(default_factory=list)
    accepted: List[bool] = field(default_factory=list)
    niter: List[int] = field(default_factory=list)
    reject_reason: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, np.ndarray]:
        """Convert history to dict of numpy arrays for plotting."""
        return {
            'dt': np.array(self.dt),
            'error_norm': np.array(self.error_norm),
            'errors_h': np.array(self.errors_h),
            'errors_Ts': np.array(self.errors_Ts),
            'errors_Tp': np.array(self.errors_Tp),
            'accepted': np.array(self.accepted),
            'niter': np.array(self.niter),
        }


# =============================================================================
# AdaptiveBDF1Controller
# =============================================================================

class AdaptiveBDF1Controller:
    """
    LTE-based adaptive time stepping controller for BDF1 (Backward Euler).

    This controller implements the standard adaptive time stepping algorithm
    used by production solvers like COMSOL and SUNDIALS:

    1. **Error estimation**: For BDF1, local truncation error is estimated
       from the solution change: ``e = y_{n+1} - y_n``.

    2. **Weighted RMS norm**: Errors are scaled per-field and combined::

           ||e||_WRMS = sqrt((1/M) * sum_j (1/N_j) * sum_i (e_{j,i} / s_{j,i})^2)

       where ``s_{j,i} = atol_j + rtol_j * |U_{j,i}|``.

    3. **Step acceptance**: Accept if ``||e||_WRMS < reject_threshold``.

    4. **Step size selection**::

           dt_new = dt * safety * (1 / ||e||_WRMS)^(1/(q+1))

       For BDF1 (q=1), exponent = 0.5.

    Parameters:
        fes: NGSolve product finite element space for (h, Ts, Tp).
        tolerances: Per-field tolerances as dict of {field: {atol, rtol}}.
                    If None, uses DEFAULT_TOLERANCES.
        dt_init: Initial time step size [s]. Default 0.1.
        dt_min: Minimum allowed time step [s]. Default 1e-5.
        dt_max: Maximum allowed time step [s]. Default 10.0.
        safety: Safety factor for step size selection (0 < safety <= 1).
                Default 0.9.
        reject_threshold: Reject step if error_norm > this value.
                          Default 10.0 (10x tolerance).
        max_growth: Maximum factor by which dt can increase per step.
                    Default 2.0.
        max_shrink: Minimum factor by which dt can decrease per step.
                    Default 0.2.
        store_history: Whether to store diagnostic history. Default True.

    Attributes:
        dt: Current time step size [s].
        history: ControllerHistory object (if store_history=True).

    Example::

        controller = AdaptiveBDF1Controller(
            fes,
            tolerances={'h': {'atol': 0.01, 'rtol': 0.01},
                        'Ts': {'atol': 0.1, 'rtol': 0.005},
                        'Tp': {'atol': 0.1, 'rtol': 0.005}},
            dt_init=0.1,
            dt_min=1e-5,
            dt_max=1.0,
        )

    Notes:
        - Field ordering is always (h, Ts, Tp) with indices (0, 1, 2).
        - The controller does NOT update weak form old-values (h_n, Ts_n, Tp_n).
          Caller must do this after accepted steps.
        - On rejection, caller must explicitly call restore(gfu).
    """

    def __init__(
        self,
        fes,
        tolerances: Optional[Dict[str, Dict[str, float]]] = None,
        dt_init: float = 0.1,
        dt_min: float = 1e-5,
        dt_max: float = 10.0,
        safety: float = 0.9,
        reject_threshold: float = 10.0,
        max_growth: float = 2.0,
        max_shrink: float = 0.2,
        store_history: bool = True,
    ):
        # Validate inputs
        if dt_init <= 0:
            raise ValueError(f"dt_init must be positive, got {dt_init}")
        if dt_min <= 0:
            raise ValueError(f"dt_min must be positive, got {dt_min}")
        if dt_max <= dt_min:
            raise ValueError(f"dt_max ({dt_max}) must be > dt_min ({dt_min})")
        if not 0 < safety <= 1:
            raise ValueError(f"safety must be in (0, 1], got {safety}")
        if reject_threshold <= 0:
            raise ValueError(f"reject_threshold must be positive, got {reject_threshold}")
        if max_growth <= 1:
            raise ValueError(f"max_growth must be > 1, got {max_growth}")
        if not 0 < max_shrink < 1:
            raise ValueError(f"max_shrink must be in (0, 1), got {max_shrink}")

        # Store parameters
        self._fes = fes
        self._tolerances = tolerances if tolerances is not None else DEFAULT_TOLERANCES.copy()
        self._dt_min = dt_min
        self._dt_max = dt_max
        self._safety = safety
        self._reject_threshold = reject_threshold
        self._max_growth = max_growth
        self._max_shrink = max_shrink
        self._store_history = store_history
        self._order = 1  # BDF1

        # Current time step
        self.dt = dt_init

        # Internal state: backup GridFunction
        self._gfu_backup = GridFunction(fes, name="gfu_backup")
        self._step_prepared = False
        self._dt_used = dt_init  # dt used for current step

        # History storage
        self.history = ControllerHistory() if store_history else None

        # Validate tolerances have required fields
        for fname in FIELD_NAMES:
            if fname not in self._tolerances:
                raise ValueError(f"Missing tolerance for field '{fname}'")
            tol = self._tolerances[fname]
            if 'atol' not in tol or 'rtol' not in tol:
                raise ValueError(f"Tolerance for '{fname}' must have 'atol' and 'rtol'")

    # =========================================================================
    # Public interface
    # =========================================================================

    def prepare_step(self, gfu: GridFunction) -> float:
        """
        Prepare for a time step. Call BEFORE Newton solve.

        Saves a backup of the current solution for potential rejection
        and returns the time step size to use.

        Parameters:
            gfu: Current solution GridFunction (product space).

        Returns:
            dt: Time step size to use for this step [s].

        Note:
            Must be called before each Newton solve. The returned dt
            should be set in the weak form's dt Parameter.
        """
        # Save backup
        self._gfu_backup.vec.data = gfu.vec
        self._step_prepared = True
        self._dt_used = self.dt
        return self.dt

    def finalize_step(
        self,
        gfu: GridFunction,
        converged: bool,
        niter: int = 0,
    ) -> StepResult:
        """
        Finalize a time step. Call AFTER Newton solve.

        Evaluates the step: computes error estimate, decides acceptance,
        and computes next time step size.

        Parameters:
            gfu: Solution GridFunction after Newton solve.
            converged: Whether Newton solver converged.
            niter: Number of Newton iterations (for diagnostics and safeguards).

        Returns:
            StepResult with acceptance status, errors, and next dt.

        Raises:
            RuntimeError: If prepare_step was not called first.

        Note:
            - If result.accepted is False, caller must call restore(gfu).
            - If result.accepted is True, caller should update h_n, Ts_n, Tp_n.
        """
        if not self._step_prepared:
            raise RuntimeError("Must call prepare_step() before finalize_step()")

        self._step_prepared = False
        dt_used = self._dt_used

        # Case 1: Newton failed
        if not converged:
            dt_next = self._compute_rejected_dt(dt_used, factor=0.5)
            self.dt = dt_next

            result = StepResult(
                accepted=False,
                dt_used=dt_used,
                dt_next=dt_next,
                error_norm=float('inf'),
                errors_per_field={'h': float('inf'), 'Ts': float('inf'), 'Tp': float('inf')},
                niter=niter,
                reject_reason='newton_fail',
            )
            self._record_history(result)
            return result

        # Case 2: Newton converged - compute error
        error_norm, errors_per_field = self._compute_error(gfu)

        # Check rejection threshold
        if error_norm > self._reject_threshold:
            dt_next = self._compute_rejected_dt(dt_used, error_norm=error_norm)
            self.dt = dt_next

            result = StepResult(
                accepted=False,
                dt_used=dt_used,
                dt_next=dt_next,
                error_norm=error_norm,
                errors_per_field=errors_per_field,
                niter=niter,
                reject_reason='error_too_large',
            )
            self._record_history(result)
            return result

        # Case 3: Step accepted
        dt_next = self._compute_accepted_dt(dt_used, error_norm, niter)
        self.dt = dt_next

        result = StepResult(
            accepted=True,
            dt_used=dt_used,
            dt_next=dt_next,
            error_norm=error_norm,
            errors_per_field=errors_per_field,
            niter=niter,
            reject_reason='none',
        )
        self._record_history(result)
        return result

    def restore(self, gfu: GridFunction) -> None:
        """
        Restore solution from backup after rejected step.

        Call this method when finalize_step returns accepted=False.

        Parameters:
            gfu: GridFunction to restore (will be overwritten with backup).
        """
        gfu.vec.data = self._gfu_backup.vec

    def get_history(self) -> Optional[Dict[str, np.ndarray]]:
        """
        Get diagnostic history as dict of numpy arrays.

        Returns:
            Dict with keys: 'dt', 'error_norm', 'errors_h', 'errors_Ts',
            'errors_Tp', 'accepted', 'niter'. Returns None if store_history=False.
        """
        if self.history is None:
            return None
        return self.history.to_dict()

    def reset_history(self) -> None:
        """Clear stored history."""
        if self.history is not None:
            self.history = ControllerHistory()

    # =========================================================================
    # Properties for read-only access
    # =========================================================================

    @property
    def dt_min(self) -> float:
        """Minimum allowed time step [s]."""
        return self._dt_min

    @property
    def dt_max(self) -> float:
        """Maximum allowed time step [s]."""
        return self._dt_max

    @property
    def tolerances(self) -> Dict[str, Dict[str, float]]:
        """Per-field tolerances (read-only copy)."""
        return {k: v.copy() for k, v in self._tolerances.items()}

    # =========================================================================
    # Internal methods
    # =========================================================================

    def _compute_error(
        self,
        gfu: GridFunction,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Compute weighted RMS error norm across all fields.

        For BDF1, error is estimated as solution change: e = y_{n+1} - y_n.

        The weighted RMS norm gives equal weight to each field (not each DOF):

            ||e||^2_WRMS = (1/M) * sum_j [ (1/N_j) * sum_i (e_{j,i} / s_{j,i})^2 ]

        where s_{j,i} = atol_j + rtol_j * |U_{j,i}|.

        Returns:
            (error_norm, errors_per_field): Combined norm and per-field breakdown.
        """
        errors_per_field = {}
        total_wrms_sq = 0.0

        for fname in FIELD_NAMES:
            idx = FIELD_INDICES[fname]
            tol = self._tolerances[fname]

            # Get DOF vectors
            u_new = gfu.components[idx].vec.FV().NumPy()
            u_old = self._gfu_backup.components[idx].vec.FV().NumPy()

            # Error estimate (BDF1: solution change)
            e = u_new - u_old

            # Scaling: s_i = atol + rtol * |u_i|
            scale = tol['atol'] + tol['rtol'] * np.abs(u_new)
            scale = np.maximum(scale, 1e-15)  # Avoid division by zero

            # Weighted squared error for this field
            n_dof = len(e)
            if n_dof > 0:
                field_wrms_sq = np.sum((e / scale) ** 2) / n_dof
                field_wrms = np.sqrt(field_wrms_sq)
            else:
                field_wrms_sq = 0.0
                field_wrms = 0.0

            errors_per_field[fname] = field_wrms
            total_wrms_sq += field_wrms_sq

        # Combined norm (equal weight per field)
        n_fields = len(FIELD_NAMES)
        error_norm = np.sqrt(total_wrms_sq / n_fields)

        return error_norm, errors_per_field

    def _compute_accepted_dt(
        self,
        dt_used: float,
        error_norm: float,
        niter: int,
    ) -> float:
        """
        Compute next time step after accepted step.

        Uses standard formula:
            dt_new = dt * safety * (1 / error_norm)^(1/(q+1))

        With BDF1 (q=1), exponent = 0.5.

        Includes Newton iteration safeguard: if niter > 15, cap growth.
        """
        if error_norm < 1e-10:
            # Error negligible - use max growth
            factor = self._max_growth
        else:
            # Standard formula
            exponent = 1.0 / (self._order + 1)  # 0.5 for BDF1
            factor = self._safety * (1.0 / error_norm) ** exponent

        # Newton iteration safeguard
        if niter > 15:
            factor = min(factor, 1.0)  # Don't grow dt if Newton struggling
        elif niter > 10:
            factor = min(factor, 1.2)  # Modest growth only

        # Apply limiters
        factor = np.clip(factor, self._max_shrink, self._max_growth)

        dt_new = dt_used * factor
        return np.clip(dt_new, self._dt_min, self._dt_max)

    def _compute_rejected_dt(
        self,
        dt_used: float,
        factor: float = 0.5,
        error_norm: Optional[float] = None,
    ) -> float:
        """
        Compute next time step after rejected step.

        If error_norm provided, uses formula-based reduction.
        Otherwise, uses fixed factor (default 0.5).
        """
        if error_norm is not None and error_norm > 1e-10:
            # Formula-based reduction
            exponent = 1.0 / (self._order + 1)
            factor = self._safety * (1.0 / error_norm) ** exponent
            factor = min(factor, 0.5)  # At least halve on rejection

        factor = max(factor, self._max_shrink)
        dt_new = dt_used * factor

        return np.clip(dt_new, self._dt_min, self._dt_max)

    def _record_history(self, result: StepResult) -> None:
        """Record step result to history."""
        if self.history is None:
            return

        self.history.dt.append(result.dt_used)
        self.history.error_norm.append(result.error_norm)
        self.history.errors_h.append(result.errors_per_field.get('h', float('inf')))
        self.history.errors_Ts.append(result.errors_per_field.get('Ts', float('inf')))
        self.history.errors_Tp.append(result.errors_per_field.get('Tp', float('inf')))
        self.history.accepted.append(result.accepted)
        self.history.niter.append(result.niter)
        self.history.reject_reason.append(result.reject_reason)


# =============================================================================
# Convenience function for quick setup
# =============================================================================

def create_adaptive_controller(
    fes,
    dt_init: float = 0.1,
    dt_min: float = 1e-5,
    dt_max: float = 10.0,
    h_atol: float = 0.01,
    h_rtol: float = 0.01,
    Ts_atol: float = 0.1,
    Ts_rtol: float = 0.005,
    Tp_atol: float = 0.1,
    Tp_rtol: float = 0.005,
    **kwargs,
) -> AdaptiveBDF1Controller:
    """
    Convenience function to create AdaptiveBDF1Controller with flat arguments.

    This is an alternative to constructing tolerances dict manually.

    Parameters:
        fes: Product finite element space for (h, Ts, Tp).
        dt_init: Initial time step [s].
        dt_min: Minimum time step [s].
        dt_max: Maximum time step [s].
        h_atol: Absolute tolerance for pressure head [m].
        h_rtol: Relative tolerance for pressure head.
        Ts_atol: Absolute tolerance for soil temperature [K].
        Ts_rtol: Relative tolerance for soil temperature.
        Tp_atol: Absolute tolerance for pipe temperature [K].
        Tp_rtol: Relative tolerance for pipe temperature.
        **kwargs: Additional arguments passed to AdaptiveBDF1Controller.

    Returns:
        Configured AdaptiveBDF1Controller instance.

    Example::

        controller = create_adaptive_controller(
            fes,
            dt_init=0.1,
            dt_max=1.0,
            h_atol=0.01,
            Ts_atol=0.1,
        )
    """
    tolerances = {
        'h': {'atol': h_atol, 'rtol': h_rtol},
        'Ts': {'atol': Ts_atol, 'rtol': Ts_rtol},
        'Tp': {'atol': Tp_atol, 'rtol': Tp_rtol},
    }

    return AdaptiveBDF1Controller(
        fes,
        tolerances=tolerances,
        dt_init=dt_init,
        dt_min=dt_min,
        dt_max=dt_max,
        **kwargs,
    )
