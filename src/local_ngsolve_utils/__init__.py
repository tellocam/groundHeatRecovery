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

# Convenience re-exports for notebooks/scripts.

# Mesh generation (Pure Netgen/NGSolve - No Gmsh dependency)
from .mesh_pipe_in_cube import make_pipe_in_cube_mesh

from .mesh_horizontal_helix_in_box import (
    make_horizontal_helix_in_box_mesh,
    horizontal_helix_arc_length,
    horizontal_helix_tangent_cf,
)

# Materials
from .materials import (
    SoilParams,
    SANDY_LOAM_SHARP,
    CLAY,
    SILT_LOAM,
    SAND,
    GRAVEL_SAND,
)

# Constitutive laws
from .constitutive_law_test import ConstitutiveTest
from .constitutive_law_sharp import ConstitutiveSharp
from .constitutive_law_smooth import ConstitutiveSmooth

# Utilities
from .common import (
    SoilParamsCF,
    make_params_cf,
    material_indicators,
    ez_cf,
    vertical_coord_cf,
    clamp_cf,
    safe_div_cf,
    pow_cf,
    mu_water_cf,
)

# Adaptive time stepping
from .adaptive_timestepping import (
    AdaptiveBDF1Controller,
    StepResult,
    ControllerHistory,
    create_adaptive_controller,
    DEFAULT_TOLERANCES,
)

# Point monitoring
from .point_monitoring import (
    PointSet,
    TransientMonitor,
    add_monitoring_vertices,
    find_vertex_dofs,
)

__all__ = [
    # Mesh generation
    "make_pipe_in_cube_mesh",
    "make_horizontal_helix_in_box_mesh",
    "horizontal_helix_arc_length",
    "horizontal_helix_tangent_cf",
    # Materials
    "SoilParams",
    "SoilParamsCF",
    "make_params_cf",
    "material_indicators",
    "SANDY_LOAM_SHARP",
    "CLAY",
    "SILT_LOAM",
    "SAND",
    "GRAVEL_SAND",
    # Constitutive laws
    "ConstitutiveTest",
    "ConstitutiveSharp",
    "ConstitutiveSmooth",
    # Utilities
    "ez_cf",
    "vertical_coord_cf",
    "clamp_cf",
    "safe_div_cf",
    "pow_cf",
    "mu_water_cf",
    # Adaptive time stepping
    "AdaptiveBDF1Controller",
    "StepResult",
    "ControllerHistory",
    "create_adaptive_controller",
    "DEFAULT_TOLERANCES",
    # Point monitoring
    "PointSet",
    "TransientMonitor",
    "add_monitoring_vertices",
    "find_vertex_dofs",
]
