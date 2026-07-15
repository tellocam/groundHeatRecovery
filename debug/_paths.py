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

"""Resolve the output directory for experiment artifacts (npz, meshes, VTU).

The experiment runners historically wrote into ``latex/paper/figures`` (the paper
tree). A standalone clone has no ``latex/`` tree, so writing there silently creates
a stray directory. We resolve the target uniformly:

  1. ``GHR_OUTDIR`` (env), if set, wins.
  2. else ``latex/paper/figures`` when a ``latex/`` tree exists (paper checkout).
  3. else ``debug/output`` (standalone clone).

Callers pass their own ``__file__`` so the repo root is located relative to the
calling script.
"""

import os


def resolve_figdir(script_file):
    """Return the artifact output directory for a script at ``script_file``."""
    env = os.environ.get("GHR_OUTDIR")
    if env:
        return os.path.abspath(env)
    repo = os.path.abspath(os.path.join(os.path.dirname(script_file), ".."))
    if os.path.isdir(os.path.join(repo, "latex")):
        return os.path.join(repo, "latex", "paper", "figures")
    return os.path.join(repo, "debug", "output")
