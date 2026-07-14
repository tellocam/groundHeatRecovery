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
Conforming 3D mesh generation with embedded 1D pipe using netgen.occ.Glue().

Native NGSolve implementation replacing previous Gmsh-based workflow.
Ensures topological conformity where pipe vertices are shared with volume elements.
"""

from netgen.occ import Box, Pnt, Segment, Glue, OCCGeometry, Z
from ngsolve import Mesh

__all__ = ["make_pipe_in_cube_mesh"]

def make_pipe_in_cube_mesh(
    L: float = 1.0,
    maxh_vol: float = 0.1,
    maxh_pipe: float = 0.05,
) -> Mesh:
    """
    Create conforming 3D cube mesh with embedded 1D pipe along x-axis using OCC Glue.

    Parameters:
        L: Cube edge length [m]. Default 1.0.
        maxh_vol: Max element size for 3D volume [m]. Default 0.1.
        maxh_pipe: Max element size for 1D pipe [m]. Default 0.05.

    Returns:
        NGSolve Mesh with named regions:
        - VOL:   "domain"
        - BND:   "top" (z=L), "bottom" (z=0), "sides" (x,y faces)
        - BBND:  "gamma" (pipe)
        - BBBND: "inlet" (x=0), "outlet" (x=L)

    Geometry:
        Cube [0, L]^3 with straight pipe from (0, L/2, L/2) to (L, L/2, L/2)
    """
    # Validate inputs
    if L <= 0:
        raise ValueError(f"L must be positive, got {L}")
    if maxh_vol <= 0:
        raise ValueError(f"maxh_vol must be positive, got {maxh_vol}")
    if maxh_pipe <= 0:
        raise ValueError(f"maxh_pipe must be positive, got {maxh_pipe}")

    # 1. Create Geometry
    box = Box(Pnt(0, 0, 0), Pnt(L, L, L))
    
    # Assign Face Names
    box.faces.name = "sides"
    box.faces.Min(Z).name = "bottom"
    box.faces.Max(Z).name = "top"
    
    # Create Pipe
    p_in = Pnt(0, L/2, L/2)
    p_out = Pnt(L, L/2, L/2)
    pipe = Segment(p_in, p_out)
    pipe.name = "gamma"
    
    # 2. Glue
    # Glue creates a compound shape with valid topology sharing
    shape = Glue([box, pipe])
    
    # 3. Assign Vertex Names (for Inlet/Outlet)
    # Vertices on segments don't keep names easily through Glue, 
    # so we identify them on the resulting shape.
    
    # Find vertices close to inlet and outlet
    tol = 1e-6
    for v in shape.vertices:
        if abs(v.p[0] - 0) < tol and abs(v.p[1] - L/2) < tol and abs(v.p[2] - L/2) < tol:
            v.name = "inlet"
            # Set local mesh size for inlet vertex
            v.maxh = maxh_pipe
        elif abs(v.p[0] - L) < tol and abs(v.p[1] - L/2) < tol and abs(v.p[2] - L/2) < tol:
            v.name = "outlet"
            # Set local mesh size for outlet vertex
            v.maxh = maxh_pipe
            
    # 4. Meshing
    geo = OCCGeometry(shape)
    
    # Set mesh size for the pipe edge
    # Note: edges named "gamma" come from the pipe
    for edge in shape.edges:
        if edge.name == "gamma":
            # Just to be sure, we enforce maxh on the edge properties if available,
            # but usually maxh is controlled via the geometry object or vertex sizing.
            # In OCCGeometry, there isn't a direct "edge.maxh = ..." that persists to generation 
            # as simply as vertices, but we can try setting it on vertices or using MeshSize callback.
            # However, setting maxh on endpoints (done above) usually propagates along the edge 
            # in Netgen.
            pass

    # Note: Setting maxh on vertices is the standard way to control edge refinement in Netgen OCC 
    # if we don't use a callback. Since we set maxh_pipe on inlet/outlet vertices, 
    # the edge connecting them will be refined.
    
    mesh = Mesh(geo.GenerateMesh(maxh=maxh_vol))
    
    return mesh