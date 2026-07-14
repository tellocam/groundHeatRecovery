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

"""Geometry-only check: show the embedded helix is longer in the box.

We build the actual conforming mesh (make_horizontal_helix_in_box_mesh) for the
old (1.5-turn) and new (3.5-turn) helix in the same 0.4 m box, extract the real
pipe (gamma) vertices, and render both centrelines inside the domain side by side
with their pipe arc lengths. No physics solve -- this only confirms the geometry
the overnight simulation will use.

Run: python debug/visualize_helix_length.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helix3d_common as S
from local_ngsolve_utils import horizontal_helix_arc_length as arclen

OUTPDF = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "helix_length_comparison.pdf")

# Shared geometry (the runner's box; only n_turns changes).
L = 0.4
R_HELIX = 0.12
X_MARGIN = 0.1
CASES = [(1.5, "old: 1.5 turns"), (3.5, "new: 3.5 turns (default)")]


def box_edges(L):
    """The 12 edges of the [0,L]^3 box as (x, y, z) segment triples for plotting."""
    c = [(0, 0, 0), (L, 0, 0), (L, L, 0), (0, L, 0),
         (0, 0, L), (L, 0, L), (L, L, L), (0, L, L)]
    e = [(0, 1), (1, 2), (2, 3), (3, 0),
         (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]
    return [([c[a][0], c[b][0]], [c[a][1], c[b][1]], [c[a][2], c[b][2]]) for a, b in e]


def ordered_pipe_xyz(n_turns):
    """Build the real mesh and return its pipe vertices ordered inlet->outlet,
    plus the measured (walk) and analytic arc lengths [m]."""
    mesh = S.make_horizontal_helix_in_box_mesh(
        length=L, cross_size=L, r_helix=R_HELIX, n_turns=n_turns,
        x_margin=X_MARGIN, maxh_vol=0.03, maxh_pipe=0.012, grading=0.5,
    )
    inlet_vnr, _, _, pipe_mask = S.pipe_topology(mesh)
    _, s, xyz = S.pipe_arclength(mesh, pipe_mask, inlet_vnr)
    arc_an = arclen(r_helix=R_HELIX, x_span=L - 2 * X_MARGIN,
                    n_turns=n_turns, include_risers=True, cross_size=L)
    return xyz, float(s[-1]), arc_an


def main():
    fig = plt.figure(figsize=(11.0, 5.2))
    edges = box_edges(L)
    print("Helix geometry check (same 0.4 m box, r_helix=0.12 m):")
    for i, (n_turns, label) in enumerate(CASES):
        xyz, arc_mesh, arc_an = ordered_pipe_xyz(n_turns)
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        for ex, ey, ez in edges:
            ax.plot(ex, ey, ez, color="0.7", lw=0.8)
        ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color="crimson", lw=2.0)
        ax.scatter(xyz[0, 0], xyz[0, 1], xyz[0, 2], color="blue", s=30, label="inlet")
        ax.scatter(xyz[-1, 0], xyz[-1, 1], xyz[-1, 2], color="green", s=30, label="outlet")
        ax.set_title(f"{label}\narc length = {arc_mesh * 1000:.0f} mm")
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
        ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_zlim(0, L)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=18, azim=-72)
        ax.legend(loc="upper left", fontsize=8)
        print(f"  {label:28s}: arc(mesh walk)={arc_mesh * 1000:7.0f} mm  "
              f"arc(analytic)={arc_an * 1000:7.0f} mm")

    fig.suptitle("Embedded helix length in the 0.4 m domain", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUTPDF, bbox_inches="tight")
    print(f"Wrote {OUTPDF}")


if __name__ == "__main__":
    main()
