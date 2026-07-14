#!/usr/bin/env python3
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
Point monitoring infrastructure for transient simulations.

Provides:
- PointSet: Collection of monitoring point coordinates
- TransientMonitor: Records temperature time series at points
- add_monitoring_vertices: Embed points as mesh vertices (DOF-exact)
- find_vertex_dofs: Map points to DOF indices after meshing
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional
import numpy as np


@dataclass
class PointSet:
    """
    Collection of monitoring points with coordinates.

    Points can be:
    - DOF-exact: Embedded in geometry before meshing (zero interpolation error)
    - Interpolated: Evaluated via GridFunction point evaluation (some error)

    Attributes:
        coords: Dict mapping point index to (x, y) coordinates
        is_dof_exact: True if points will be embedded as mesh vertices
    """

    coords: Dict[int, Tuple[float, float]]
    is_dof_exact: bool = False

    @classmethod
    def from_explicit(
        cls, coords: Dict[int, Tuple[float, float]], is_dof_exact: bool = False
    ) -> "PointSet":
        """
        Create from user-specified coordinates.

        Args:
            coords: {0: (x0, y0), 1: (x1, y1), ...}
            is_dof_exact: True if points will be embedded as mesh vertices

        Returns:
            PointSet instance
        """
        return cls(coords=dict(coords), is_dof_exact=is_dof_exact)

    @classmethod
    def from_random_uniform(
        cls,
        n_points: int,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        seed: Optional[int] = None,
        is_dof_exact: bool = False,
    ) -> "PointSet":
        """
        Generate uniformly distributed points in rectangular domain.

        Args:
            n_points: Number of points to generate
            x_range: (x_min, x_max) bounds
            y_range: (y_min, y_max) bounds
            seed: Random seed for reproducibility
            is_dof_exact: True if points will be embedded as mesh vertices

        Returns:
            PointSet instance
        """
        rng = np.random.default_rng(seed)
        coords = {}
        for i in range(n_points):
            x = rng.uniform(*x_range)
            y = rng.uniform(*y_range)
            coords[i] = (float(x), float(y))
        return cls(coords=coords, is_dof_exact=is_dof_exact)

    @classmethod
    def from_random_normal(
        cls,
        n_points: int,
        mean: Tuple[float, float],
        cov: Optional[np.ndarray] = None,
        x_range: Tuple[float, float] = (-np.inf, np.inf),
        y_range: Tuple[float, float] = (-np.inf, np.inf),
        seed: Optional[int] = None,
        is_dof_exact: bool = False,
    ) -> "PointSet":
        """
        Generate normally distributed points (truncated to domain).

        Uses rejection sampling if points fall outside domain bounds.

        Args:
            n_points: Number of points to generate
            mean: (mu_x, mu_y) center of distribution
            cov: 2x2 covariance matrix, default = identity
            x_range: (x_min, x_max) bounds for truncation
            y_range: (y_min, y_max) bounds for truncation
            seed: Random seed for reproducibility
            is_dof_exact: True if points will be embedded as mesh vertices

        Returns:
            PointSet instance

        Raises:
            RuntimeError: If cannot generate enough points within bounds

        Note:
            Ensure mean/cov are chosen such that most samples fall within
            domain to avoid excessive rejections.
        """
        if cov is None:
            cov = np.eye(2)

        rng = np.random.default_rng(seed)
        coords = {}
        i = 0
        max_attempts = n_points * 100

        attempts = 0
        while i < n_points and attempts < max_attempts:
            pt = rng.multivariate_normal(mean, cov)
            x, y = pt[0], pt[1]
            if x_range[0] <= x <= x_range[1] and y_range[0] <= y <= y_range[1]:
                coords[i] = (float(x), float(y))
                i += 1
            attempts += 1

        if i < n_points:
            raise RuntimeError(
                f"Could not generate {n_points} points within domain "
                f"after {max_attempts} attempts. Consider adjusting mean/cov."
            )

        return cls(coords=coords, is_dof_exact=is_dof_exact)

    def __len__(self) -> int:
        return len(self.coords)

    def __repr__(self) -> str:
        return f"PointSet({len(self)} points, dof_exact={self.is_dof_exact})"


@dataclass
class TransientMonitor:
    """
    Collects temperature time series at monitoring points.

    Supports two recording modes:
    - DOF-exact: Direct DOF vector access (zero interpolation error)
    - Interpolated: GridFunction point evaluation (some interpolation error)

    Attributes:
        point_set: PointSet with coordinates
        dof_map: Dict mapping point_index to DOF_nr (for DOF-exact)
        times: List of recorded time values
        values: Dict mapping point_index to list of temperature values
    """

    point_set: PointSet
    dof_map: Optional[Dict[int, int]] = None
    times: list = field(default_factory=list)
    values: Dict[int, list] = field(default_factory=dict)

    def __post_init__(self):
        """Initialize value lists for each point."""
        if not self.values:
            self.values = {idx: [] for idx in self.point_set.coords}

    def record_dof_exact(self, t: float, gf_T) -> None:
        """
        Record values from GridFunction DOF vector (no interpolation).

        Args:
            t: Current simulation time
            gf_T: GridFunction for temperature

        Raises:
            ValueError: If dof_map is not set
        """
        if self.dof_map is None:
            raise ValueError("dof_map required for DOF-exact recording")

        self.times.append(float(t))
        dof_vec = gf_T.vec.FV().NumPy()
        for idx, dof_nr in self.dof_map.items():
            self.values[idx].append(float(dof_vec[dof_nr]))

    def record_interpolated(self, t: float, gf_T, mesh) -> None:
        """
        Record values via GridFunction point evaluation (with interpolation).

        Args:
            t: Current simulation time
            gf_T: GridFunction for temperature
            mesh: NGSolve mesh
        """
        self.times.append(float(t))
        for idx, (x, y) in self.point_set.coords.items():
            val = gf_T(mesh(x, y))
            self.values[idx].append(float(val))

    def to_dataframe(self):
        """
        Export as pandas DataFrame (requires pandas).

        Returns:
            DataFrame with columns: time_s, T_0, T_1, ...
        """
        import pandas as pd

        data = {"time_s": self.times}
        for idx in sorted(self.point_set.coords.keys()):
            col_name = f"T_{idx}"
            data[col_name] = self.values[idx]

        return pd.DataFrame(data)

    def save_csv(self, filepath: str, include_coords: bool = True) -> None:
        """
        Save to CSV file (no pandas required).

        Args:
            filepath: Output file path
            include_coords: If True, add header comment with point coordinates
        """
        sorted_indices = sorted(self.point_set.coords.keys())

        with open(filepath, "w") as f:
            # Write coordinate header comments
            if include_coords:
                f.write("# Point coordinates (x, y):\n")
                for idx in sorted_indices:
                    x, y = self.point_set.coords[idx]
                    f.write(f"# T_{idx}: ({x:.6f}, {y:.6f})\n")
                f.write(f"# is_dof_exact: {self.point_set.is_dof_exact}\n")

            # Write CSV header
            header = ["time_s"] + [f"T_{idx}" for idx in sorted_indices]
            f.write(",".join(header) + "\n")

            # Write data rows
            for i, t in enumerate(self.times):
                row = [f"{t:.6g}"]
                for idx in sorted_indices:
                    row.append(f"{self.values[idx][i]:.6g}")
                f.write(",".join(row) + "\n")

    def get_curve(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get time series for a specific point.

        Args:
            idx: Point index

        Returns:
            Tuple of (times, temperatures) as numpy arrays
        """
        return np.array(self.times), np.array(self.values[idx])


def add_monitoring_vertices(base_geom, point_set: PointSet):
    """
    Add point_set coordinates as OCC vertices to geometry.

    Embeds points as mesh vertices, making them exact DOF locations.
    Must be called before meshing.

    Args:
        base_geom: OCC geometry (Face for 2D)
        point_set: PointSet with is_dof_exact=True

    Returns:
        Modified geometry with embedded vertices

    Raises:
        ValueError: If point_set.is_dof_exact is False
    """
    from netgen.occ import Vertex, Glue, Pnt

    if not point_set.is_dof_exact:
        raise ValueError("PointSet must have is_dof_exact=True")

    vertices = []
    for idx, (x, y) in point_set.coords.items():
        vertices.append(Vertex(Pnt(x, y, 0)))

    return Glue([base_geom] + vertices)


def find_vertex_dofs(
    mesh, point_set: PointSet, tol: float = 1e-8
) -> Dict[int, int]:
    """
    Find vertex numbers corresponding to monitoring points.

    For H1 spaces, vertex DOFs are the first mesh.nv entries in the DOF vector.
    Thus vertex_nr equals the DOF index for vertex DOFs.

    Args:
        mesh: NGSolve mesh
        point_set: PointSet with coordinates
        tol: Tolerance for coordinate matching

    Returns:
        Dict mapping point_index to vertex_nr (= DOF index)

    Raises:
        ValueError: If any point is not found in mesh vertices
    """
    dof_map = {}

    for idx, (x_target, y_target) in point_set.coords.items():
        found = False
        for v in mesh.vertices:
            p = mesh[v].point
            if abs(p[0] - x_target) < tol and abs(p[1] - y_target) < tol:
                dof_map[idx] = v.nr
                found = True
                break

        if not found:
            raise ValueError(
                f"Vertex for point {idx} at ({x_target}, {y_target}) not found. "
                f"Ensure point was added to geometry before meshing."
            )

    return dof_map
