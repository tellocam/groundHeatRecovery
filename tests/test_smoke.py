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

"""Import-and-assemble smoke test.

Guards the "clone and it will not even import / build a mesh" failure mode: builds a
coarse conforming pipe-in-cube mesh, assembles piecewise material CoefficientFunctions,
and evaluates the smooth constitutive law. No physics assertions, no time stepping;
this stays fast enough for CI (seconds).
"""

from local_ngsolve_utils import (
    make_pipe_in_cube_mesh,
    make_params_cf,
    ConstitutiveSmooth,
    SANDY_LOAM_SHARP,
)


def test_imports():
    import local_ngsolve_utils  # noqa: F401


def test_mesh_params_and_constitutive():
    from ngsolve import H1, GridFunction, Integrate, CoefficientFunction

    # Coarse mesh keeps this fast; both edge sizes well above the default.
    mesh = make_pipe_in_cube_mesh(L=1.0, maxh_vol=0.5, maxh_pipe=0.5)
    assert mesh.dim == 3

    # Key the preset dict on the mesh's actual material names (do not hardcode).
    presets = {m: SANDY_LOAM_SHARP for m in mesh.GetMaterials()}
    pcf = make_params_cf(mesh, presets)

    fes = H1(mesh, order=1)
    gf_h, gf_T = GridFunction(fes), GridFunction(fes)
    gf_h.Set(-1.0)        # unsaturated pressure head [m]
    gf_T.Set(275.15)      # above freezing [K]

    cons = ConstitutiveSmooth()
    theta_l, theta_i, theta_a = cons.phase_fractions(gf_h, gf_T, pcf)
    K = cons.K(gf_h, gf_T, pcf)
    keff = cons.keff(gf_h, gf_T, pcf)

    # Every field integrates to a finite value (assembly + evaluation succeeded).
    vol = Integrate(CoefficientFunction(1.0), mesh)
    assert vol > 0.0
    for cf in (theta_l, theta_i, theta_a, K, keff):
        val = Integrate(cf, mesh)
        assert val == val   # not NaN
