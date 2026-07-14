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
Conforming 3D mesh with embedded horizontal helix and vertical risers.
Native NGSolve implementation using OCC Glue and SplineInterpolation.
"""

import numpy as np
from netgen.occ import Box, Pnt, Segment, Glue, OCCGeometry, Z, Wire, SplineInterpolation
from ngsolve import Mesh, specialcf

__all__ = [
    "make_horizontal_helix_in_box_mesh",
    "horizontal_helix_arc_length",
    "horizontal_helix_tangent_cf",
]

def horizontal_helix_arc_length(
    r_helix: float,
    x_span: float,
    n_turns: float,
    include_risers: bool = True,
    L: float = None,
    cross_size: float = None,
) -> float:
    """
    Compute total arc length of horizontal helix pipe.

    Parameters
    ----------
    r_helix : float
        Helix radius [m]
    x_span : float
        Horizontal span (x_end - x_start) [m]
    n_turns : float
        Number of turns (should be half-integer: 0.5, 1.5, 2.5, ...)
    include_risers : bool
        If True, add riser lengths (default True)
    L : float
        [Deprecated] Cube edge length [m]. Use cross_size instead.
    cross_size : float
        Cross-section size (width/height) [m]. Required if include_risers=True (and L not provided).

    Returns
    -------
    float
        Total pipe arc length [m]
    """
    pitch = x_span / n_turns
    circumference = 2 * np.pi * r_helix
    helix_length = n_turns * np.sqrt(circumference**2 + pitch**2)

    if include_risers:
        if cross_size is None:
            if L is not None:
                cross_size = L
            else:
                raise ValueError("cross_size (or L) required when include_risers=True")
                
        riser_length = 2 * (cross_size / 2)
        return helix_length + riser_length

    return helix_length


def horizontal_helix_tangent_cf():
    """
    Create CoefficientFunction for unit tangent vector along pipe.

    Returns
    -------
    CoefficientFunction
        Unit tangent vector (dimension 3)
    """
    return -specialcf.tangential(3)

def make_horizontal_helix_in_box_mesh(
    L: float = None,
    length: float = 1.0,
    cross_size: float = 1.0,
    r_helix: float = 0.15,
    n_turns: float = 2.5,
    x_margin: float = 0.1,
    n_points_per_turn: int = 36,
    n_riser_points: int = 10, # Kept for API compatibility
    maxh_vol: float = 0.1,
    maxh_pipe: float = 0.05,
    grading: float = None,
) -> Mesh:
    """
    Create conforming 3D mesh with horizontal helix pipe and vertical risers.
    
    Parameters
    ----------
    L : float
        [Deprecated] Cube edge length [m]. If provided, overrides length and cross_size.
    length : float
        Domain length in x-direction [m]. Default 1.0.
    cross_size : float
        Domain size in y and z directions [m]. Default 1.0.
    r_helix : float
        Helix radius [m]. Default 0.15.
    n_turns : float
        Number of helix turns. Must be half-integer (0.5, 1.5, 2.5, ...)
        for smooth riser connections. Default 2.5.
    x_margin : float
        Margin from x=0 and x=length [m]. Default 0.1.
    n_points_per_turn : int
        Points per turn for helix spline generation. Default 36.
    n_riser_points : int
        Unused in OCC implementation, kept for API compatibility.
    maxh_vol : float
        Max element size for 3D volume [m]. Default 0.1.
    maxh_pipe : float
        Max element size for 1D pipe [m]. Default 0.05.
    grading : float, optional
        Netgen mesh grading in (0, 1]: how fast element size may change between
        neighbours. Smaller = more aggressive size change (fewer elements but
        worse-quality slivers near a finely refined pipe); larger (e.g. 0.5-0.7)
        = smoother transition / better quality at the cost of more elements.
        Default None uses netgen's default (~0.3).

    Returns
    -------
    Mesh
        NGSolve Mesh with named regions:
        - VOL:   "domain"
        - BND:   "top", "bottom", "sides"
        - BBND:  "gamma" (pipe)
        - BBBND: "inlet", "outlet"
    """
    # Backward compatibility for L
    if L is not None:
        length = L
        cross_size = L

    # Validate
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    if cross_size <= 0:
        raise ValueError(f"cross_size must be positive, got {cross_size}")
    if r_helix <= 0:
        raise ValueError(f"r_helix must be positive, got {r_helix}")
    if n_turns <= 0:
        raise ValueError(f"n_turns must be positive, got {n_turns}")

    # Check half-integer
    remainder = n_turns - int(n_turns)
    if abs(remainder - 0.5) > 0.01:
        raise ValueError(
            f"n_turns must be half-integer (0.5, 1.5, 2.5, ...) for smooth connections, "
            f"got {n_turns}."
        )

    if x_margin <= 0 or x_margin >= length / 2:
        raise ValueError(f"x_margin must be in (0, length/2), got {x_margin}")
    if r_helix >= cross_size / 2:
        raise ValueError(f"r_helix must be < cross_size/2, got {r_helix} >= {cross_size/2}")
    if maxh_vol <= 0 or maxh_pipe <= 0:
        raise ValueError("Mesh sizes must be positive")

    # 1. Create Box
    box = Box(Pnt(0,0,0), Pnt(length, cross_size, cross_size))
    box.faces.name = "sides"
    box.faces.Min(Z).name = "bottom"
    box.faces.Max(Z).name = "top"

    # 2. Create Helix Geometry
    x_start = x_margin
    x_end = length - x_margin
    t_start = 0.5
    t_end = 0.5 + n_turns
    
    n_pts = int(n_turns * n_points_per_turn) + 1
    ts = np.linspace(t_start, t_end, n_pts)
    
    helix_pts = []
    for t in ts:
        angle = 2 * np.pi * t
        x = x_start + (x_end - x_start) * (t - t_start) / n_turns
        y = cross_size/2 + r_helix * np.cos(angle)
        z = cross_size/2 + r_helix * np.sin(angle)
        helix_pts.append(Pnt(x,y,z))
        
    # Create Spline
    helix_edge = SplineInterpolation(helix_pts)
    
    # 3. Create Risers
    p_helix_start = helix_pts[0]
    p_helix_end = helix_pts[-1]
    
    # Inlet/Outlet on top surface
    p_inlet = Pnt(p_helix_start.x, p_helix_start.y, cross_size)
    p_outlet = Pnt(p_helix_end.x, p_helix_end.y, cross_size)
    
    riser_in = Segment(p_inlet, p_helix_start)
    riser_out = Segment(p_helix_end, p_outlet)
    
    # Create Wire
    pipe_wire = Wire([riser_in, helix_edge, riser_out])
    pipe_wire.name = "gamma"

    # Local mesh size ALONG the whole pipe (not just its endpoints): netgen grades
    # the surrounding 3D mesh down to maxh_pipe near the edge, which is required to
    # resolve a thin freezing annulus around the pipe. Mirrors the 2D pattern
    # (circ.edges.maxh = pipe_maxh). Without this, maxh_pipe only refined the four
    # endpoint vertices tagged below and the pipe body stayed at maxh_vol.
    pipe_wire.edges.maxh = maxh_pipe

    # 4. Glue
    shape = Glue([box, pipe_wire])
    
    # 5. Name Vertices and Set Local Mesh Size
    tol = 1e-4
    for v in shape.vertices:
        # Inlet
        if (abs(v.p[0] - p_inlet.x) < tol and 
            abs(v.p[1] - p_inlet.y) < tol and 
            abs(v.p[2] - p_inlet.z) < tol):
            v.name = "inlet"
            v.maxh = maxh_pipe
            
        # Outlet
        elif (abs(v.p[0] - p_outlet.x) < tol and 
              abs(v.p[1] - p_outlet.y) < tol and 
              abs(v.p[2] - p_outlet.z) < tol):
            v.name = "outlet"
            v.maxh = maxh_pipe
            
        # Start/End of helix (internal points) - also refine to propagate mesh size
        elif (abs(v.p[0] - p_helix_start.x) < tol and 
              abs(v.p[1] - p_helix_start.y) < tol and 
              abs(v.p[2] - p_helix_start.z) < tol):
            v.maxh = maxh_pipe
        elif (abs(v.p[0] - p_helix_end.x) < tol and 
              abs(v.p[1] - p_helix_end.y) < tol and 
              abs(v.p[2] - p_helix_end.z) < tol):
            v.maxh = maxh_pipe

    # 6. Generate Mesh
    geo = OCCGeometry(shape)
    mp = {"maxh": maxh_vol}
    if grading is not None:
        mp["grading"] = grading
    mesh = Mesh(geo.GenerateMesh(**mp))

    return mesh
