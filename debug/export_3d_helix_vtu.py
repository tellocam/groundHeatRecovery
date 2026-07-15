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

"""Export the 3D-helix paper artifact (.npz) to a ParaView VTU time series.

We rebuild ParaView-readable .vtu snapshots straight from the stored field data
in fig_3d_helix_data_<label>.npz, so the §3.2 render matches the paper run with no
re-simulation. Two collections are written under debug/vtk_3d_helix_<label>/:

  soil.pvd  -> soil_<NN>.vtu : tetrahedral volume, point data Ts_C [degC], theta_i [-]
  pipe.pvd  -> pipe_<NN>.vtu : embedded pipe centerline (polyline), point data Tp_C [degC]

Run: python debug/export_3d_helix_vtu.py [label]   (label defaults to "helix")
"""

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _paths import resolve_figdir                 # noqa: E402
FIGDIR = resolve_figdir(__file__)


def _fmt(a):
    """Flatten an array to a single ascii line."""
    return " ".join(np.asarray(a).ravel().astype(str))


def write_vtu(path, points, cells, cell_type, point_data):
    """Write an ascii XML UnstructuredGrid. cells: (ncell, k) int; point_data: dict."""
    n_pts = points.shape[0]
    n_cells = cells.shape[0]
    k = cells.shape[1]
    offsets = np.arange(k, k * n_cells + 1, k)
    types = np.full(n_cells, cell_type, dtype=np.uint8)
    pd = []
    names = list(point_data)
    for name in names:
        pd.append(
            f'        <DataArray type="Float64" Name="{name}" format="ascii">\n'
            f"          {_fmt(point_data[name])}\n        </DataArray>"
        )
    pd = "\n".join(pd)
    scal = names[0] if names else ""
    xml = f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="{n_pts}" NumberOfCells="{n_cells}">
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">
          {_fmt(points)}
        </DataArray>
      </Points>
      <Cells>
        <DataArray type="Int64" Name="connectivity" format="ascii">
          {_fmt(cells)}
        </DataArray>
        <DataArray type="Int64" Name="offsets" format="ascii">
          {_fmt(offsets)}
        </DataArray>
        <DataArray type="UInt8" Name="types" format="ascii">
          {_fmt(types)}
        </DataArray>
      </Cells>
      <PointData Scalars="{scal}">
{pd}
      </PointData>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
"""
    with open(path, "w") as f:
        f.write(xml)


def write_pvd(path, times, files):
    rows = "\n".join(
        f'    <DataSet timestep="{t:.6g}" group="" part="0" file="{f}"/>'
        for t, f in zip(times, files)
    )
    xml = f"""<?xml version="1.0"?>
<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">
  <Collection>
{rows}
  </Collection>
</VTKFile>
"""
    with open(path, "w") as f:
        f.write(xml)


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "helix"
    npz = os.path.join(FIGDIR, f"fig_3d_helix_data_{label}.npz")
    if not os.path.exists(npz):
        raise SystemExit(f"Artifact not found: {npz}")
    d = np.load(npz)

    pts = np.column_stack([d["vx"], d["vy"], d["vz"]]).astype(np.float64)
    tets = d["tets"].astype(np.int64)
    snap_t = d["snap_t"]
    snap_Ts = d["snap_Ts"]      # (nsnap, nv) degC
    snap_thi = d["snap_thi"]    # (nsnap, nv)
    nsnap = snap_t.shape[0]

    # pipe centerline ordered by arc-length -> a single polyline (segments)
    order = np.argsort(d["pipe_s"])
    ppts = np.column_stack([d["pipe_x"], d["pipe_y"], d["pipe_z"]])[order].astype(np.float64)
    snap_Tp = d["snap_Tp"][:, order]   # (nsnap, npipe) degC
    npipe = ppts.shape[0]
    segs = np.column_stack([np.arange(npipe - 1), np.arange(1, npipe)]).astype(np.int64)

    outdir = os.path.join(HERE, f"vtk_3d_helix_{label}")
    os.makedirs(outdir, exist_ok=True)

    soil_files, pipe_files = [], []
    for i in range(nsnap):
        sf = f"soil_{i:02d}.vtu"
        pf = f"pipe_{i:02d}.vtu"
        write_vtu(os.path.join(outdir, sf), pts, tets, 10,
                  {"Ts_C": snap_Ts[i], "theta_i": snap_thi[i]})
        write_vtu(os.path.join(outdir, pf), ppts, segs, 3,
                  {"Tp_C": snap_Tp[i]})
        soil_files.append(sf)
        pipe_files.append(pf)

    th = snap_t / 3600.0
    write_pvd(os.path.join(outdir, "soil.pvd"), th, soil_files)
    write_pvd(os.path.join(outdir, "pipe.pvd"), th, pipe_files)

    print(f"Wrote {nsnap} snapshots to {outdir}")
    print(f"  open soil.pvd + pipe.pvd in ParaView (time in hours)")
    print(f"  snapshot times [h]: {', '.join(f'{t:.4f}' for t in th)}")
    print(f"  Ts_C range [{snap_Ts.min():.2f}, {snap_Ts.max():.2f}]  "
          f"theta_i max {snap_thi.max():.3f}  Tp_C range [{snap_Tp.min():.2f}, {snap_Tp.max():.2f}]")


if __name__ == "__main__":
    main()
