
#!/usr/bin/env python3
"""
mesh_class.py — unified in‑memory mesh model for PhaseField → Abaqus/DREAM.3D pipeline.

This module defines `MicrostructureMesh`, a light wrapper around mesh geometry/topology. It supports:
  - reading from meshio
  - building RVE face point sets
  - assigning grain IDs to TETs from PhaseFields (vectorized, chunked)
  - writing fast Abaqus .inp for TET meshes (delegates *ELEMENT block to helper.write_element_block_fast)
  - simple HEX writer via meshio
  - conversion back to meshio meshes

Place this file alongside the existing scripts and import it in your CLIs:
    from micro_mesh import MicrostructureMesh
    from helper import write_element_block_fast  # optional, used internally by MicrostructureMesh

Minimal usage example:
    mesh = MicrostructureMesh.read("input.vtk")                 # or .vts/.vtk already handled by meshio
    mesh.build_point_sets_rve_faces()
    mesh.assign_grains_from_phasefield_tet()            # fills tet_cell_sets = {"Grain_<id>": ...}
    mesh.write_abaqus_inp_tet("output.inp", parallel=True, nprocs=8)
    # Optionally: m_tet = mesh.to_meshio_tet(); meshio.write("tet.vtk", m_tet)
"""
from __future__ import annotations

import sys
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
import meshio
from meshio.vtk import _vtk_51

_vtk_51.vtk_to_numpy_dtype_name.setdefault("long", "int64")               # issue with long int from VTK, which meshio and new numpy do not support; needed
_vtk_51.vtk_to_numpy_dtype_name.setdefault("unsigned_long", "uint64")     # for numpy version 1.26.4, older versions (for example 1.24.2) can work without

# Optional: tiny logger
def _log(msg: str) -> None:
    print(msg, flush=True)

@dataclass
class MicrostructureMesh:
    # ---- core geometry ----
    points: NDArray[np.float32]                               # (N, 3) float32
    point_fields: NDArray[np.float32]                         # (N, 3) float32

    # ---- topology ----
    hex_cells: Optional[np.ndarray] = None                    # (M_hex, 8) int
    tet_cells: Optional[np.ndarray] = None                    # (M_tet, 4) int

    # ---- sets ----
    point_sets: Dict[str, np.ndarray] = field(default_factory=dict)      # e.g., XMIN/XMAX/...
    hex_cell_sets: Dict[str, np.ndarray] = field(default_factory=dict)   # name -> (k,) 0-based cell ids
    tet_cell_sets: Dict[str, np.ndarray] = field(default_factory=dict)   # name -> (k,) 0-based cell ids

    # ---- cached meta ----
    rve_eps: float = 1e-8

    # ---- ready to write ----
    write_hex: bool = False
    write_tet: bool = False

    # ---------- constructors ----------
    @classmethod
    def from_meshio(cls, m: meshio.Mesh) -> "MicrostructureMesh":
        points = m.points.astype(np.float32)
        point_fields = m.point_data["PhaseFields"].astype(np.float32)
        
        # cell blocks
        hex_cells = m.cells_dict.get("hexahedron").astype(np.int32)

        # tetrahedra (optional)
        tet_cells = None
        if "tetra" in m.cells_dict:
            tet_cells = m.cells_dict.get("tetra").astype(np.int32)

        # try to ingest point sets if present (meshio sometimes stores as attribute)
        point_sets = getattr(m, "point_sets", {}) or {}
        point_sets = {k: np.asarray(v, dtype=np.int32) for k, v in point_sets.items()}
        # we will not try to reconstruct cell_sets per block from meshio here;
        # users can assign via class methods (e.g., from PhaseFields) or set directly.
        obj = cls(
            points=points,
            point_fields=point_fields,
            hex_cells=hex_cells if hex_cells is not None else None,
            tet_cells=tet_cells if tet_cells is not None else None,
            point_sets=point_sets,
        )

        return obj

    @classmethod
    def read(cls, path: str) -> "MicrostructureMesh":
        """Read any format supported by meshio (e.g., .vts, .vtk, .xdmf, …)."""
        m = meshio.read(path)

        if "hexahedron" not in m.cells_dict:
            raise ValueError("No hexahedral elements found in the VTK file.")
        if "PhaseFields" not in m.point_data:
            raise ValueError("Scalar field 'PhaseFields' not found in point attributes.")

        return cls.from_meshio(m)

    @classmethod
    def from_abaqus_inp(cls, path: str, *, prefer="tetra") -> "MicrostructureMesh":
        t_read_start = time.perf_counter()
        print("Reading Abaqus .inp via meshio…")
        m = meshio.read(path)
        print(f"   [TIMER] Read:   {time.perf_counter() - t_read_start:.3f} s")

        points = m.points.astype(np.float32)

        # PhaseFields absent in Abaqus: store empty
        point_fields = np.empty((0,), dtype=np.float32)

        # cells: try to pick tetra or hexa depending on your usage
        cells_dict = m.cells_dict
        tet_cells = None
        hex_cells = None

        def pick_first_by_prefix(dct, prefixes):
            for key in dct.keys():
                for p in prefixes:
                    if key.startswith(p) and getattr(dct[key], "size", 0) > 0:
                        return key, dct[key]
            return None, None

        # tet_key is a meshio cell name, like tetra10 for abaqus C3D10, so we check the prefix for being tetra or hexahedron
        tet_key, tet_cells = pick_first_by_prefix(cells_dict, prefixes=("tetra",))
        hex_key, hex_cells = pick_first_by_prefix(cells_dict, prefixes=("hexahedron",))
        
        # point_sets (nsets) if meshio preserves them
        point_sets = getattr(m, "point_sets", {}) or {}
        point_sets = {k: np.asarray(v, dtype=np.int32) for k, v in point_sets.items()}
        
        # cell_sets (elsets) if meshio preserves them
        # meshio convention: dict[name] -> list per cell block
        tet_cell_sets = {}
        hex_cell_sets = {}
        cell_sets = getattr(m, "cell_sets", {}) or {}

        for set_name, per_block in cell_sets.items():
            for b, block in enumerate(m.cells):
                if b >= len(per_block):
                    continue
                ids = per_block[b]
                if ids is None or len(ids) == 0:
                    continue
                if block.type.startswith("tetra"):
                    tet_cell_sets[set_name] = [np.asarray(ids, dtype=np.int32)]
                elif block.type.startswith("hexahedron"):
                    hex_cell_sets[set_name] = [np.asarray(ids, dtype=np.int32)]
                        
        obj = cls(points=points, point_fields=point_fields,
                  tet_cells=tet_cells, hex_cells=hex_cells,
                  point_sets=point_sets,
                  tet_cell_sets=tet_cell_sets, hex_cell_sets=hex_cell_sets)
        
        # For INP path, set write flags based on what exists already
        obj.write_tet = tet_cells is not None and tet_cells.size > 0 and bool(tet_cell_sets)
        obj.write_hex = hex_cells is not None and hex_cells.size > 0 and bool(hex_cell_sets)
        
        return obj

    # ---------- summaries & validation ----------
    def summary(self) -> str:
        n_hex = 0 if self.hex_cells is None else int(self.hex_cells.shape[0])
        n_tet = 0 if self.tet_cells is None else int(self.tet_cells.shape[0])
        n_pf = np.unique(np.rint(self.point_fields)).size
        sets = f"point={len(self.point_sets)} hex_elsets={len(self.hex_cell_sets)} tet_elsets={len(self.tet_cell_sets)}"
        return f"Points: {self.points.shape[0]} | Hex: {n_hex} | Tet: {n_tet} | Number of grains from point fields: {n_pf} | Sets: {sets}"

    def validate(self) -> None:
        assert self.points.ndim == 2 and self.points.shape[1] == 3, "points must be (N,3)"
        if self.tet_cells is not None:
            assert self.tet_cells.ndim == 2 and self.tet_cells.shape[1] in (4, 10), "tet_cells must be (M,4) or (M,10)"
        if self.hex_cells is not None:
            assert self.hex_cells.ndim == 2 and self.hex_cells.shape[1] == 8, "hex_cells must be (M,8)"
        print(f"No errors found during mesh validation")

    @property
    def has_phasefields(self) -> bool:
        """
        True if PhaseField data is present and usable.
        Required for assign_grains_from_phasefield().
        """
        return (
            self.point_fields is not None
            and hasattr(self.point_fields, "size")
            and self.point_fields.size > 0
        )

    @property
    def has_grain_elsets(self) -> bool:
        """
        True if grain information is already defined via element sets
        (e.g. read from Abaqus INP).
        """
        return bool(self.tet_cell_sets) or bool(self.hex_cell_sets)

    # ---------- RVE helpers ----------
    def build_point_sets_rve_faces(self, eps: Optional[float] = None) -> None:
        """Detect nodes on the 6 faces of the (axis-aligned) RVE box and populate point_sets.”"""
        print(f"Detecting nodes on the RVE facets...")
        start_time = time.time()
        eps = self.rve_eps if eps is None else float(eps)
        p = self.points
        xmin, ymin, zmin = p.min(axis=0)
        xmax, ymax, zmax = p.max(axis=0)
        X = p[:, 0]; Y = p[:, 1]; Z = p[:, 2]
        self.point_sets.update({
            "XMIN": np.where(np.abs(X - xmin) < eps)[0].astype(np.int32),
            "XMAX": np.where(np.abs(X - xmax) < eps)[0].astype(np.int32),
            "YMIN": np.where(np.abs(Y - ymin) < eps)[0].astype(np.int32),
            "YMAX": np.where(np.abs(Y - ymax) < eps)[0].astype(np.int32),
            "ZMIN": np.where(np.abs(Z - zmin) < eps)[0].astype(np.int32),
            "ZMAX": np.where(np.abs(Z - zmax) < eps)[0].astype(np.int32),
        })
        
        print(f"\033[96m   [TIMER] Node sets constructed in {time.time() - start_time:.3f} s\033[0m")

    # ---------- grain assignment (smeared → sharp) ----------
    def assign_grains_from_phasefield(self) -> None:
        """
        Assign each HEX and TET to a grain ID based on node PhaseFields using a vectorized rule:
          - if the 8 or 4 nodes round to the same integer → take that value
          - otherwise choose the node whose |phi - round(phi)| is minimal
        Populates self.hex_... or self.tet_cell_sets = {"Grain_<id>": np.ndarray[int]} with 0-based element ids.
        """
        if (self.hex_cells is None or self.hex_cells.size == 0) and \
           (self.tet_cells is None or self.tet_cells.size == 0):
            raise RuntimeError("No hexahedra or tetrahedra present.")

        if self.point_fields.size == 0:
            raise KeyError(f"Point field 'PhaseFields' not found.")

        start_time = time.time()
        
        # Process tet and hex the same way
        for block_name, cell_connectivity in (("hex", self.hex_cells), ("tet", self.tet_cells)):
            if cell_connectivity is None or cell_connectivity.size == 0:
                print(f"Warning: {block_name} elements are not available for assigning.")
                continue  # skip missing block

            # cell connectivity defines which points belong to which cells
            # cell_connectivity = self.hex_cells

            if block_name == "hex" and self.write_hex:
                continue

            if block_name == "tet" and self.write_tet:
                continue
            
            # optional: start clean
            if block_name == "hex":
                self.hex_cell_sets = {}

            if block_name == "tet":
                self.tet_cell_sets = {}

            # preallocate as NumPy array (no giant Python list)
            Nc = cell_connectivity.shape[0]
            cell_scalar_values = np.empty(Nc, dtype=np.int32)

            # Visualization / progress bar
            total_visualization = Nc
            milestone = max(1, total_visualization // 10)
            processed = 0

            # Choose a chunk size that balances memory and speed. Adjust if needed for the RAM.
            chunk = 2_000_000 if Nc >= 2_000_000 else max(100_000, Nc // 10)

            for i0 in range(0, Nc, chunk):
                i1 = min(i0 + chunk, Nc)
                # φ values at the 4 (tet) or 8 (hex) nodes of these cells (vectorized on the chunk)
                phi_cells = self.point_fields[cell_connectivity[i0:i1]]   # shape (M, 4) or (M, 8)
            
                # Each node’s nearest integer set and distance to it (vectorized on the chunk):
                s = np.rint(phi_cells).astype(np.int32, copy=False)       # rounded integer at each node

                if block_name == "tet":
                    # Count how often each vertex's grain label occurs in its tet.
                    counts = np.empty(s.shape, dtype=np.uint8)
                    for j in range(s.shape[1]):
                        counts[:, j] = np.count_nonzero(s == s[:, j:j+1], axis=1)

                    # On a tie, argmax selects the first vertex with the highest count.
                    winner = np.argmax(counts, axis=1)
                    cell_scalar_values[i0:i1] = s[np.arange(i1 - i0), winner]
                else:
                    # Original hex assignment, also used to determine the trim plane.
                    all_eq = np.all(s == s[:, :1], axis=1)
                    d = np.abs(phi_cells - s)
                    idxmin = np.argmin(d, axis=1)
                    choice = s[np.arange(i1 - i0), idxmin]
                    cell_scalar_values[i0:i1] = np.where(all_eq, s[:, 0], choice)

                # progress bar
                processed = i1
                if processed % milestone == 0 or processed == total_visualization:
                    pct = processed * 100 // total_visualization
                    bar = "=" * (pct // 5)                # one "=" per 5%
                    msg = f"{bar:<20} {pct:3d}%"          # pad bar to 20 chars
                    sys.stdout.write(f"{block_name.upper()} assigning \033[92m{msg}\033[0m\r")
                    time.sleep(0.15)
                    sys.stdout.flush()
                
            print()

            # Identify grain numbers
            grain_ids = np.unique(cell_scalar_values)

            # Create a dictionary to store grouped cells associated with a certain grain
            # Vectorized grouping of cell ids per grain (no per-grain Python loops)
            order = np.argsort(cell_scalar_values, kind="stable")
            vals_sorted = cell_scalar_values[order]
            keys, first_idx = np.unique(vals_sorted, return_index=True)
            splits = np.split(order, first_idx[1:])  # lists of cell ids per grain (already int64)
        
            cell_groups = {int(k): v.astype(np.int32, copy=False) for k, v in zip(keys, splits)}

            # Create a dictionary where the keys are the group names, and the values are the cell_ids
            cell_sets_dict = {}

            # Add the group names as cell data
            for key, cells in cell_groups.items():
                # Store the scalar field with the group name
                group_name = f"Grain_{key}"
                cell_sets_dict[group_name] = [cells] # {"Grain_{key}": cells}

            if block_name == "hex":
                self.hex_cell_sets = cell_sets_dict
                self.write_hex = True
            else:  # tet
                self.write_tet = True
                self.tet_cell_sets = cell_sets_dict

            print(f"\033[96m   [TIMER] Assigning {block_name} elements done in {time.time() - start_time:.3f} s\033[0m")

    # ---------- topology transforms ----------
    def tetrahedralize_from_hex(self) -> None:
        """Stub to construct a smeared TET mesh from the HEX mesh via own vectorized code (stays in memory).”"""
        raise NotImplementedError("tetrahedralize_from_hex() is not implemented yet.")


    # ---------- conversions ----------
    def to_meshio_tet(self) -> meshio.Mesh:
        if self.tet_cells is None:
            raise RuntimeError("No tetrahedra present (tet_cells is None).")
        cell_sets = {k: [np.asarray(v, dtype=np.int32)] for k, v in self.tet_cell_sets.items()} if self.tet_cell_sets else {}
        return meshio.Mesh(points=self.points,
                           cells=[("tetra", np.asarray(self.tet_cells, dtype=np.int64, order="C"))],
                           point_data=self.point_fields,
                           point_sets=self._meshio_point_sets(),
                           cell_sets=cell_sets)

    # ---------- hex2tet ----------
    def tetrahedralize_from_hex_inplace(self, *, verify_points=False) -> int:
        """
        Stub to construct a smeared TET mesh from the HEX mesh via VTK filter:
        - Rebuild a vtkStructuredGrid (dims inferred from points)
        - Run vtkDataSetTriangleFilter on that structured grid (5 tets/voxel with parity)
        - Map VTK point ids back to the original node ids
        Returns: number of tets, and sets self.tet_cells (np.int32, shape (Nt,4)).
        """
        import numpy as np
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

        print(f"Conversion of hex → tet mesh is running...")
        start_time =  time.perf_counter()

        if self.hex_cells is None or self.hex_cells.size == 0:
            raise RuntimeError("No hexahedra present.")
        P = np.asarray(self.points)  # keep  float32 storage
        N = P.shape[0]

        # 1) Infer grid along each axis (assumes axis-aligned rectilinear grid, as in .vts)
        #    Use unique sorted coordinates to get Nx,Ny,Nz; build index maps x->ix, y->iy, z->iz.
        #    Tolerance: use exact uniques (data is voxelized), but rounding can be added if needed.
        xs = np.unique(P[:,0]); ys = np.unique(P[:,1]); zs = np.unique(P[:,2])
        Nx, Ny, Nz = xs.size, ys.size, zs.size
        if Nx*Ny*Nz != N:
            raise RuntimeError(f"Points do not lie on a full rectilinear grid (Nx*Ny*Nz={Nx*Ny*Nz} != N={N}).")

        x2i = {float(x): i for i, x in enumerate(xs)}
        y2j = {float(y): j for j, y in enumerate(ys)}
        z2k = {float(z): k for k, z in enumerate(zs)}

        # 2) Build a mapping: structured point id -> original node id
        #    VTK structured grid uses i-fastest ordering: pid = i + Nx*(j + Ny*k)
        struct_to_old = np.empty(Nx*Ny*Nz, dtype=np.int64)
        # Also gather structured-ordered coordinates/fields
        pts_struct = np.empty((Nx*Ny*Nz, 3), dtype=np.float64)

        pf = self.point_fields
        if pf is not None and pf.size == N:
            pf_struct = np.empty(Nx*Ny*Nz, dtype=np.float64)
        else:
            pf_struct = None

        # Fill the structured arrays by scanning the original nodes
        for old_id in range(N):
            x, y, z = float(P[old_id,0]), float(P[old_id,1]), float(P[old_id,2])
            i = x2i[x]; j = y2j[y]; k = z2k[z]
            pid = i + Nx*(j + Ny*k)
            struct_to_old[pid] = old_id
            pts_struct[pid] = (x, y, z)
            if pf_struct is not None:
                pf_struct[pid] = float(pf[old_id])

        # 3) Build vtkStructuredGrid with the exact dims and point ordering
        sgrid = vtk.vtkStructuredGrid()
        sgrid.SetDimensions(Nx, Ny, Nz)
        vpts = vtk.vtkPoints()
        vpts.SetData(numpy_to_vtk(pts_struct, deep=False))
        sgrid.SetPoints(vpts)
        if pf_struct is not None:
            arr = numpy_to_vtk(pf_struct, deep=True); arr.SetName(str("PhaseFields"))
            sgrid.GetPointData().AddArray(arr)

        # 4) Tetrahedralize using the same filter the script uses on .vts
        #    (this is exactly what tetrahedralize_with_vtk() does for .vts inputs)
        tri = vtk.vtkDataSetTriangleFilter()
        tri.SetInputData(sgrid)
        tri.Update()
        out = tri.GetOutput()  # vtkUnstructuredGrid of tets, compatible and 5/voxel with parity. :contentReference[oaicite:1]{index=1}

        # 5) Extract TET connectivity in VTK (structured) point ids
        types = vtk_to_numpy(out.GetCellTypesArray())
        tet_mask = (types == vtk.VTK_TETRA)
        if not np.any(tet_mask):
            raise RuntimeError("VTK produced no tetra cells.")
        cell_array = out.GetCells()
        offs = vtk_to_numpy(cell_array.GetOffsetsArray())
        conn_all = vtk_to_numpy(cell_array.GetConnectivityArray())
        tet_ids = np.flatnonzero(tet_mask)
        
        tet_conn_struct = np.empty((tet_ids.size, 4), dtype=np.int64)
        for k, ci in enumerate(tet_ids):
            s = int(offs[ci]); e = int(offs[ci+1])
            tet_conn_struct[k] = conn_all[s:e]  # 4 structured point ids

        # 6) Map structured point ids back to the original node ids (EXACT remap)
        tet_conn_old = struct_to_old[tet_conn_struct].astype(np.int32, copy=False)

        # 7) Store results (and optional sanity check: expect 5 tets per voxel)
        self.tet_cells = tet_conn_old
        expected = 5 * (Nx-1) * (Ny-1) * (Nz-1)
        if tet_conn_old.shape[0] != expected:
            print(f"WARNING: produced {tet_conn_old.shape[0]} tets, expected {expected} (=5×voxels)")

        # Optional: verify VTK didn’t move points (it shouldn’t for linear voxel split)
        if verify_points:
            pts_out = vtk_to_numpy(out.GetPoints().GetData())
            if pts_out.shape != pts_struct.shape or not np.allclose(pts_out, pts_struct, rtol=0, atol=1e-12):
                print("NOTE: VTK changed point storage/order; leaving self.points as-is (original).")

        print(f"\033[96m   [TIMER] Conversion complete in {time.perf_counter() - start_time:.3f} s\033[0m")
        return self.tet_cells.shape[0]

    # ---------- Prepare data for DREAM.3D ----------
    def generate_dream3d(self,
                         out_folder: str = "dream3d_output",
                         *,
                         grain_prefix: str = "Grain_",   # ELSET names start with this
                         eps: float = 1e-5) -> None:
        """
        Convert the in-memory TET mesh + ELSETs to DREAM.3D ASCII files:
        nodes.txt, nodetype.txt, triangles.txt, facelabels.txt
        
        Notes:
        - Follows the same *vectorized* pipeline as the standalone generate_dream3d.py.
        - No reading/writing of intermediate meshes; everything stays in memory.
        - Uses only NumPy operations on big arrays (no Python loops on large data).
        """
        import helper  # for NodeType codes

        if self.tet_cells is None or self.tet_cells.size == 0:
            raise RuntimeError("No tetrahedra present; tetrahedralize first.")
        if not self.tet_cell_sets:
            raise RuntimeError("No TET grain element-sets; run grain assignment first.")

        print(f"Starting preparation for DREAM.3D formatting")
        t_total = time.perf_counter()

        # -----------------------------------------------------------------------------
        # STEP 0: Slim live memory before heavy sort
        # -----------------------------------------------------------------------------
        import gc
        
        self.hex_cells = None
        self.hex_cell_sets = {}
        self.point_fields = np.empty(0, dtype=np.float32)
        print("   [MEM] Dropped HEX connectivity/sets and released PhaseFields array to reduce peak RAM during extraction.")
        
        gc.collect()

        self.write_hex = False     # writing hex mesh no longer possible 
        
        # -----------------------------------------------------------------------------
        # STEP 1: Pull points and tetra connectivity (float64 for accurate bounds/print)
        # -----------------------------------------------------------------------------
        all_points = self.points.astype(np.float64, copy=False)          # (N,3)
        tetra_conn = np.asarray(self.tet_cells, dtype=np.int64, order="C")  # (Nt,4)
        N_tets = int(tetra_conn.shape[0])
        
        # print(f"   → Total nodes: {all_points.shape[0]}")
        # print(f"   → Total tetra: {N_tets}")
    
        # -----------------------------------------------------------------------------
        # STEP 2: Detect RVE boundary nodes from the bounding box via 'eps' tolerance
        #         (we need a flat format, therefore it is easier to redetect)
        # -----------------------------------------------------------------------------
        xmin, ymin, zmin = all_points.min(axis=0)
        xmax, ymax, zmax = all_points.max(axis=0)
        # print(f"  → RVE box extents: xmin={xmin}, xmax={xmax}; ymin={ymin}, ymax={ymax}; zmin={zmin}, zmax={zmax}")

        # Coordinate arrays for fast, vectorized comparisons
        x = all_points[:, 0]; y = all_points[:, 1]; z = all_points[:, 2]
        
        # Node is on the RVE boundary if it lies on *any* of the 6 planes (within eps)
        on_any = (
            (np.abs(x - xmin) < eps) | (np.abs(x - xmax) < eps) |
            (np.abs(y - ymin) < eps) | (np.abs(y - ymax) < eps) |
            (np.abs(z - zmin) < eps) | (np.abs(z - zmax) < eps)
        )
        rve_boundary_nodes = set(np.flatnonzero(on_any).tolist())
        print(f"   → Found {len(rve_boundary_nodes)} nodes on the RVE exterior (vectorized).")

        # -----------------------------------------------------------------------------
        # STEP 3: Map ELSETs → per-tet grain ids; also collect nodes per grain.
        #         (This pass also builds 'node_grain_counter' = #grains touching a node)
        # -----------------------------------------------------------------------------
        # tet_to_grain: for each tet (row), store its grain id (>=0); unknowns stay -1
        tet_to_grain = np.full(N_tets, -1, dtype=np.int32)
        
        grain_ids_seen = []          # all grain IDs discovered from ELSET names
        nodes_by_grain = {}          # grain id -> sorted unique node ids used by that grain
        
        # self.tet_cell_sets is meshio-style: {"Grain_17": [ndarray([...])], ...}
        # We accept any case variant of the prefix; parse suffix as integer grain id.
        for set_name, ids in self.tet_cell_sets.items():
            if str(set_name).upper().startswith(grain_prefix.upper()):
                arr = ids[0] if isinstance(ids, (list, tuple)) else ids  # unwrap meshio-style
                elem_list = np.asarray(arr, dtype=np.int64, order="C")
                # Extract numeric suffix: "Grain_123" -> 123; fallback to a running id if parsing fails.
                try:
                    gid = int(str(set_name).rsplit("_", 1)[1])
                except Exception:
                    gid = int(len(grain_ids_seen) + 1)
                grain_ids_seen.append(gid)
                tet_to_grain[elem_list] = gid

        grain_ids_seen = sorted(set(grain_ids_seen))
        print(f"   → Found {len(grain_ids_seen)} distinct grain IDs (from element-sets).")

        # For each grain id, mark which nodes belong to its tetra and increment per-node grain counts.
        t_step3_cnt = time.perf_counter()
        node_grain_counter = np.zeros(all_points.shape[0], dtype=np.int32)  # #grains touching node
        
        gid_arr = np.array(grain_ids_seen, dtype=np.int64)
        for gid in gid_arr:
            # elements that belong to grain 'gid'
            elems = np.flatnonzero(tet_to_grain == gid)
            if elems.size == 0:
                continue
            # nodes used by those elements
            nodes_g = np.unique(tetra_conn[elems].ravel())
            nodes_by_grain[int(gid)] = nodes_g.astype(np.int64, copy=False)
            # add 1 to the grain-count of each node in that grain
            np.add.at(node_grain_counter, nodes_g, 1)

        # For quick lookups later: dict old_node_id -> #grains_touching
        node_grain_count = {int(n): int(c)
                            for n, c in zip(np.flatnonzero(node_grain_counter),
                                            node_grain_counter[node_grain_counter > 0])}

        # Nodes that lie on internal grain boundaries have count ≥ 2
        grain_boundary_nodes = set(np.flatnonzero(node_grain_counter >= 2).tolist())
        print(f"   → Found {len(grain_boundary_nodes)} nodes on grain boundaries (≥2 distinct grains).")
        print(f"\033[96m   [TIMER] per-grain counts (vectorized): {time.perf_counter() - t_step3_cnt:.3f} s\033[0m")

        # -----------------------------------------------------------------------------
        # STEP 4: Restrict to "used" nodes = (RVE boundary) ∪ (grain boundary)
        #         Build mapping old->new (local) indices & extract their coordinates.
        # -----------------------------------------------------------------------------
        used_node_ids = sorted(rve_boundary_nodes.union(grain_boundary_nodes))     # old ids
        N_used_nodes = len(used_node_ids)
        print(f"   → Total \"used\" nodes (RVE ∪ GB): {N_used_nodes}")
        
        # Map old node ids -> new contiguous [0..N_used-1] for DREAM.3D outputs
        old2new_node = {old: new for new, old in enumerate(used_node_ids)}
        old2new_arr  = np.full(all_points.shape[0], -1, dtype=np.int64)
        if N_used_nodes:
            old2new_arr[used_node_ids] = np.arange(N_used_nodes, dtype=np.int64)
            
        # Coordinates of used nodes, in the new order
        surf_node_coords = all_points[used_node_ids]
        
        # -----------------------------------------------------------------------------
        # STEP 5: NodeType classification (vectorized)
        #         - Interior nodes (not on RVE) with k=2/3/4/5 grains → 2/3/4/5
        #         - RVE nodes with k=1/2/3/4 grains → 12/13/14/15
        # -----------------------------------------------------------------------------
        NT = helper.NodeType
        node_type_codes = np.full(N_used_nodes, int(NT.Unused), dtype=np.int8)
        
        # For each "used" node, how many grains touch it?
        grain_cnt_arr = np.array([node_grain_count.get(old, 0) for old in used_node_ids], dtype=np.int64)
        # Is the node on the RVE exterior?
        on_rve_mask = np.array([old in rve_boundary_nodes for old in used_node_ids], dtype=bool)
        
        if np.any(grain_cnt_arr == 0):
            bad_idx = int(np.flatnonzero(grain_cnt_arr == 0)[0])
            bad_node = used_node_ids[bad_idx]
            raise RuntimeError(f"*ERROR: node {bad_node} does not belong to any grain!")
        
        not_on_rve = ~on_rve_mask
        
        # Interior (no exterior plane): 2/3/4/5 grains
        node_type_codes[not_on_rve & (grain_cnt_arr == 2)] = int(NT.Default)
        node_type_codes[not_on_rve & (grain_cnt_arr == 3)] = int(NT.TriplePoint)
        node_type_codes[not_on_rve & (grain_cnt_arr == 4)] = int(NT.QuadPoint)
        node_type_codes[not_on_rve & (grain_cnt_arr == 5)] = int(NT.PentaPoint)
        
        # Exterior (on RVE planes): 1/2/3/4 grains
        node_type_codes[on_rve_mask & (grain_cnt_arr == 1)] = int(NT.SurfaceDefault)
        node_type_codes[on_rve_mask & (grain_cnt_arr == 2)] = int(NT.SurfaceTriplePoint)
        node_type_codes[on_rve_mask & (grain_cnt_arr == 3)] = int(NT.SurfaceQuadPoint)
        node_type_codes[on_rve_mask & (grain_cnt_arr == 4)] = int(NT.SurfacePentaPoint)
        
        # Rare corner cases (e.g., >5 grains): warn; codes remain as 'Unused' unless extended
        remaining = ~(
            (not_on_rve & ((grain_cnt_arr == 2) | (grain_cnt_arr == 3) | (grain_cnt_arr == 4) | (grain_cnt_arr == 5))) |
            (on_rve_mask & ((grain_cnt_arr == 1) | (grain_cnt_arr == 2) | (grain_cnt_arr == 3) | (grain_cnt_arr == 4)))
        )
        if np.any(remaining):
            for idx in np.flatnonzero(remaining):
                old_idx = used_node_ids[int(idx)]
                print(f"*WARNING: node {old_idx} lies on too many grains; extend NodeType if needed.")
                
        # -----------------------------------------------------------------------------
        # STEP 6: Extract surface triangles & face labels (vectorized; stable ordering)
        #         - Build every face of every tet (4 per tet), in local face order.
        #         - Prune faces with no used nodes.
        #         - Deduplicate by sorted node triplet (lexsort) to find:
        #              * internal GB faces (shared by 2 tets with different grains)
        #              * RVE faces (one-adjacent & on a box plane)
        #              * GB-at-RVE faces via bitmask trick
        # -----------------------------------------------------------------------------
        t_extract_start = time.perf_counter()

        # Local face patterns for a tet in node order (consistent with baseline)
        fc_patterns = np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]], dtype=np.int64)
        
        # For each face row we track: which tet it came from (tet_ids) and which local face (local_idx)
        tet_ids = np.repeat(np.arange(N_tets, dtype=np.int64), 4)
        local_idx = np.tile(np.arange(4, dtype=np.int8), N_tets)
        
        # Faces listed in original local order (M,3) where M=4*N_tets
        faces_orig = np.empty((tet_ids.size, 3), dtype=np.int64)
        for k in range(4):
            sel = (local_idx == k)
            if np.any(sel):
                faces_orig[sel] = tetra_conn[tet_ids[sel]][:, fc_patterns[k]]

        # Early prune: keep faces that have at least one "used" node
        used_mask = (old2new_arr >= 0)
        total_faces_candidates = 4 * N_tets
        keep_face = used_mask[faces_orig[:, 0]] | used_mask[faces_orig[:, 1]] | used_mask[faces_orig[:, 2]]

        orig_row_idx = np.arange(tet_ids.size, dtype=np.int64)
        faces_orig = faces_orig[keep_face]
        tet_ids    = tet_ids[keep_face]
        local_idx  = local_idx[keep_face]
        orig_row_idx = orig_row_idx[keep_face]
        print(f"   → [Prune] Kept {faces_orig.shape[0]} faces out of {total_faces_candidates} candidates (vectorized).")
        
        # Sort node ids within each face to build canonical keys; equal keys → same geometric face
        faces_key = np.sort(faces_orig, axis=1)

        # faces_orig no longer needed, free it before the lexsort
        del faces_orig
        gc.collect()
        
        # Group equal faces via lexsort on the triplets
        order = np.lexsort((faces_key[:,2], faces_key[:,1], faces_key[:,0]))
        key_sorted = faces_key[order]      # faces sorted lexicographically
        row_sorted = orig_row_idx[order]   # their original row indices (for stable ordering)
        
        # Find group starts/ends in the sorted array
        neq = np.any(np.diff(key_sorted, axis=0) != 0, axis=1)
        start_idx = np.concatenate(([0], np.nonzero(neq)[0] + 1))
        end_idx   = np.concatenate((start_idx[1:], [key_sorted.shape[0]]))
        
        # We want to enumerate groups in the order of first appearance in the original stream
        first_occurrence_in_original = row_sorted[start_idx]
        unique_keys = key_sorted[start_idx]                      # each unique geometric face (i,j,k)
        owner_slices = list(zip(start_idx.tolist(), end_idx.tolist()))  # [s,e) spans equal faces
        order_by_first = np.argsort(first_occurrence_in_original, kind='stable')
        unique_keys = unique_keys[order_by_first]
        owner_slices = [owner_slices[i] for i in order_by_first]

        # We won’t need these large arrays anymore
        del faces_key, key_sorted, row_sorted
        gc.collect()
        
        # Pairs (count==2): internal faces shared by exactly two tetra
        starts = np.fromiter((s for s,_ in owner_slices), dtype=np.int64, count=len(owner_slices))
        ends   = np.fromiter((e for _,e in owner_slices), dtype=np.int64, count=len(owner_slices))
        counts = ends - starts
        idx_two = np.nonzero(counts == 2)[0]
        
        # The two rows (in 'order') that form the pair
        rows0 = order[starts[idx_two]]
        rows1 = order[starts[idx_two] + 1]
        adj_t0 = tet_ids[rows0]
        adj_t1 = tet_ids[rows1]
        
        # Grain ids of the adjacent tets
        g0 = tet_to_grain[adj_t0]
        g1 = tet_to_grain[adj_t1]
        
        # Keep only faces where grains differ (strict interface)
        mask_gb = (g0 != g1) & (g0 >= 0) & (g1 >= 0)
        
        # Labels for two-adjacent internal GB faces [min, max] to keep order stable
        labels_two = np.stack([np.minimum(g0, g1), np.maximum(g0, g1)], axis=1)[mask_gb]
        tris_two   = unique_keys[idx_two][mask_gb]
        
        # Prepare output holders indexed by unique face id
        keep_two = np.zeros(unique_keys.shape[0], dtype=bool)
        lab_a = np.full(unique_keys.shape[0], -999999, dtype=np.int64)
        lab_b = np.full(unique_keys.shape[0], -999999, dtype=np.int64)
        keep_two[idx_two[mask_gb]] = True
        lab_a[idx_two[mask_gb]] = labels_two[:,0]
        lab_b[idx_two[mask_gb]] = labels_two[:,1]
        
        # Singles (count==1): boundary candidates (either pure RVE faces or GB faces touching RVE)
        idx_one = np.nonzero(counts == 1)[0]
        faces_one = unique_keys[idx_one]
        
        # Build per-plane boolean masks (node is on xmin plane, etc.) using the bbox+eps
        on_xmin = (np.abs(x - xmin) < eps)
        on_xmax = (np.abs(x - xmax) < eps)
        on_ymin = (np.abs(y - ymin) < eps)
        on_ymax = (np.abs(y - ymax) < eps)
        on_zmin = (np.abs(z - zmin) < eps)
        on_zmax = (np.abs(z - zmax) < eps)

        # A face is on an RVE plane if all three of its nodes belong to the same plane
        i0 = faces_one[:, 0]; i1 = faces_one[:, 1]; i2 = faces_one[:, 2]
        rve_face_mask = (
            (on_xmin[i0] & on_xmin[i1] & on_xmin[i2]) |
            (on_xmax[i0] & on_xmax[i1] & on_xmax[i2]) |
            (on_ymin[i0] & on_ymin[i1] & on_ymin[i2]) |
            (on_ymax[i0] & on_ymax[i1] & on_ymax[i2]) |
            (on_zmin[i0] & on_zmin[i1] & on_zmin[i2]) |
            (on_zmax[i0] & on_zmax[i1] & on_zmax[i2])
        )
        
        # For singles we also need the adjacent tet to get its grain id (for labeling)
        rows_one = order[starts[idx_one]]
        adj_tet_one = tet_ids[rows_one]
        g_one = tet_to_grain[adj_tet_one]

        del order
        gc.collect()
        
        # Keep true RVE faces (single-adjacent and on an RVE plane)
        keep_one_rve = rve_face_mask & (g_one >= 0)
        
        # Non-RVE single faces may still be GB triangles at the RVE (two different grains meet the box)
        non_rve_mask = ~rve_face_mask
        idx_one_non_rve = idx_one[non_rve_mask]
        faces_one_non_rve = faces_one[non_rve_mask]
        
        # ---- Bitmask trick: determine if all 3 nodes share ≥2 common grains ----
        # Build a compressed bitmap per node: which grains it belongs to (over all its tets)
        nodes_needed = np.unique(faces_one_non_rve.ravel())
        node_to_row = -np.ones(all_points.shape[0], dtype=np.int64)
        node_to_row[nodes_needed] = np.arange(nodes_needed.size, dtype=np.int64)
        
        grain_ids_sorted = np.array(sorted(grain_ids_seen), dtype=np.int64)
        gid_to_comp = {int(g): int(i) for i, g in enumerate(grain_ids_sorted)}
        comp_to_gid = grain_ids_sorted
        
        G = grain_ids_sorted.size
        nblocks = (G + 63) // 64  # 64 grains per uint64 block
        node_masks = np.zeros((nodes_needed.size, nblocks), dtype=np.uint64)
        
        # Fill bitmasks: for each grain, set the bit for nodes that belong to it
        for g in grain_ids_sorted:
            nodes_g = nodes_by_grain.get(int(g), None)
            if nodes_g is None or nodes_g.size == 0:
                continue
            rows = node_to_row[nodes_g]
            rows = rows[rows != -1]  # keep nodes that appear in faces_one_non_rve
            if rows.size == 0:
                continue
            cg = gid_to_comp[int(g)]     # compressed grain index
            b = cg // 64; bit = cg % 64  # block / bit offset
            node_masks[rows, b] |= (np.uint64(1) << np.uint64(bit))

        # For each candidate face, intersect masks of its 3 nodes; count #bits set
        rows_idx = node_to_row[faces_one_non_rve]
        mA = node_masks[rows_idx[:, 0]]
        mB = node_masks[rows_idx[:, 1]]
        mC = node_masks[rows_idx[:, 2]]
        mask_and = mA & mB & mC

        # Popcount if available (NumPy ≥1.22), fallback to LUT
        try:
            pop_total = np.bit_count(mask_and).sum(axis=1)
        except AttributeError:
            _lut8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
            _bytes = mask_and.view(np.uint8).reshape(mask_and.shape + (8,))  # uint64 → 8 bytes
            pop_total = _lut8[_bytes].sum(axis=(-1, -2))

        keep_one_gb = pop_total >= 2                  # need at least two common grains
        
        # Recover the *two smallest* grain ids for labeling (deterministic)
        ga_arr = np.full(idx_one_non_rve.shape[0], -1, dtype=np.int64)
        gb_arr = np.full(idx_one_non_rve.shape[0], -1, dtype=np.int64)
        keep_idx = np.nonzero(keep_one_gb)[0]
        for rr in keep_idx:
            row_blocks = mask_and[rr]
            first_bit = second_bit = None
            for b in range(nblocks):
                xblock = int(row_blocks[b])
                while xblock:
                    low = xblock & -xblock
                    bit_idx = (b * 64) + (int(low).bit_length() - 1)
                    if first_bit is None:
                        first_bit = bit_idx
                    else:
                        second_bit = bit_idx
                        break
                    xblock &= (xblock - 1)
                if second_bit is not None:
                    break
            if first_bit is not None and second_bit is not None:
                ga = comp_to_gid[first_bit]; gb = comp_to_gid[second_bit]
                ga_arr[rr] = min(int(ga), int(gb))
                gb_arr[rr] = max(int(ga), int(gb))

        # Mark singles to keep and record their labels:
        keep_one = np.zeros(unique_keys.shape[0], dtype=bool)
        lab1_a = np.full(unique_keys.shape[0], -999999, dtype=np.int64)
        lab1_b = np.full(unique_keys.shape[0], -999999, dtype=np.int64)
        
        # (a) RVE faces: label (-1, grain)
        keep_one[idx_one[keep_one_rve]] = True
        lab1_a[idx_one[keep_one_rve]] = -1
        lab1_b[idx_one[keep_one_rve]] = g_one[keep_one_rve]
        
        # (b) GB-at-RVE faces: label (grainA, grainB)
        keep_one[idx_one_non_rve[keep_one_gb]] = True
        lab1_a[idx_one_non_rve[keep_one_gb]] = ga_arr[keep_one_gb]
        lab1_b[idx_one_non_rve[keep_one_gb]] = gb_arr[keep_one_gb]

        # -----------------------------------------------------------------------------
        # Sweep unique faces in "first-seen" order and collect boundary triangles/labels
        # -----------------------------------------------------------------------------
        boundary_faces = []   # list of tuples (n0, n1, n2) in *global old* node ids (sorted triplet)
        boundary_labels = []  # list of tuples (labA, labB), where -1 denotes RVE
        
        rve_boundary = gb_inside1 = gb_inside2 = 0
        total_visualization = unique_keys.shape[0]
        milestone = max(1, total_visualization // 10)
        total_count = 0
        
        for u, (s0, s1) in enumerate(owner_slices):
            total_count += 1
            tri_nodes_sorted = tuple(unique_keys[u].tolist())
            
            if s1 - s0 == 2:
                # internal GB face (two-adjacent)
                if keep_two[u]:
                    boundary_faces.append(tri_nodes_sorted)
                    boundary_labels.append((int(lab_a[u]), int(lab_b[u])))
                    gb_inside2 += 1
            else:
                # single-adjacent: either pure RVE face or GB-at-RVE
                if keep_one[u]:
                    a = int(lab1_a[u]); b = int(lab1_b[u])
                    boundary_faces.append(tri_nodes_sorted)
                    boundary_labels.append((a, b))
                    if a == -1:
                        rve_boundary += 1
                    else:
                        gb_inside1 += 1
                        
            # progress bar
            if total_count % milestone == 0 or total_count == total_visualization:
                pct = total_count * 100 // total_visualization
                bar = "=" * (pct // 5)
                sys.stdout.write(f"              \033[92m{bar:<20} {pct:3d}%\033[0m\r")
                time.sleep(0.15)
                sys.stdout.flush()
     
        print()
        N_faces = len(boundary_faces)
        print(f"\033[96m   [TIMER] Extracted {N_faces} surface triangles (RVE + GB faces) in {time.perf_counter() - t_extract_start:.3f} s\033[0m")
        print(f"   → among them {rve_boundary} and {gb_inside1} and {gb_inside2}")

        # Arrays for potential cross-checks / remap
        labels_arr = (np.array(boundary_labels, dtype=np.int64)
                      if boundary_labels else np.empty((0,2), dtype=np.int64))
        faces_arr  = (np.array(boundary_faces, dtype=np.int64)
                      if boundary_faces else np.empty((0,3), dtype=np.int64))
        
        # Optional consistency: recompute "used nodes" from faces only and prefer that set
        if labels_arr.size > 0:
            mask_rve = (labels_arr[:,0] == -1) | (labels_arr[:,1] == -1)
            mask_gb  = (labels_arr[:,0] >= 0) & (labels_arr[:,1] >= 0)
            rve_nodes_from_faces = set(np.unique(faces_arr[mask_rve].ravel()).tolist())
            gb_nodes_from_faces  = set(np.unique(faces_arr[mask_gb].ravel()).tolist())
            
            used_node_ids_from_faces = sorted(rve_nodes_from_faces.union(gb_nodes_from_faces))
            N_used_nodes_from_faces = len(used_node_ids_from_faces)
            print(f"   → Total \"used\" nodes (RVE ∪ GB) from faces: {N_used_nodes_from_faces}")
            
            # Build remap from old to new for *face-derived* set
            old2new_node = {old: new for new, old in enumerate(used_node_ids_from_faces)}
            old2new_arr  = np.full(all_points.shape[0], -1, dtype=np.int64)
            old2new_arr[used_node_ids_from_faces] = np.arange(N_used_nodes_from_faces, dtype=np.int64)
            surf_node_coords = all_points[used_node_ids_from_faces]
            
            try:
                if len(used_node_ids) != N_used_nodes_from_faces:
                    print(f"Warning: used-node count differs (prev {len(used_node_ids)} vs faces {N_used_nodes_from_faces}). Using face-derived set.")
            except Exception:
                pass

            used_node_ids = used_node_ids_from_faces
            N_used_nodes = N_used_nodes_from_faces
            rve_boundary_nodes = rve_nodes_from_faces
            grain_boundary_nodes = gb_nodes_from_faces

        # Map boundary faces (global old ids) to local DREAM.3D node ids [0..N_used_nodes-1]
        boundary_tri_local = []
        for tri in boundary_faces:
            try:
                i0 = old2new_node[tri[0]]; i1 = old2new_node[tri[1]]; i2 = old2new_node[tri[2]]
                boundary_tri_local.append((i0, i1, i2))
            except KeyError:
                # extremely rare: face had a node outside used_node_ids set
                print(f"Warning: Skipping triangle with unmapped node(s): {tri}")

        # -----------------------------------------------------------------------------
        # STEP 7: Write the four DREAM.3D files (moved to a dedicated method)
        # -----------------------------------------------------------------------------
        self.write_dream3d_files(
            out_folder=out_folder,
            surf_node_coords=surf_node_coords,
            used_node_ids=used_node_ids,
            boundary_tri_local=boundary_tri_local,
            boundary_labels=boundary_labels,
            node_grain_count=node_grain_count,
            rve_boundary_nodes=rve_boundary_nodes
        )
        
        print(f"\033[96m   [TIMER] DREAM.3D formatting completed in {time.perf_counter() - t_total:.3f} s\033[0m")
    
    # ---------- Abaqus writers ----------
    def _meshio_point_sets(self) -> Dict[str, np.ndarray]:
        # meshio expects 0-based node ids in point_sets
        return {k: np.asarray(v, dtype=np.int32) for k, v in self.point_sets.items()}

    def write_abaqus_inp_sequential(self, path: str, which_cells: str = "hex", *,
                                    nprocs: int = 1) -> None:
        """
        Write in a common way by single cpu 
        """
        if which_cells == "hex" and not self.write_hex:
            print("No grains for hexahedra present (hex_cell_sets has not been written or deleted by generate_dream3d()).")
            return
        elif which_cells == "tet" and not self.write_tet:
            print("No grains for tetrahedra present (tet_cell_sets has not been written).")
            return
        
        if which_cells not in ("hex","tet"):
            raise RuntimeError("Wrong argument for which_cells, must be 'hex' or 'tet'.")
        
        if self.point_sets is None or not self.point_sets:
            self.build_point_sets_rve_faces()

        # no printing in parallel mode, - only check that the mesh is ready for a print
        if nprocs > 1:
            return
            
        print(f"Writing Abaqus .inp for {which_cells} mesh via meshio…")
        start_time = time.time()
        if which_cells == "hex":
            cells_dict = {"hexahedron": self.hex_cells}
            grain_sets = self.hex_cell_sets
        else:
            cells_dict ={"tetra": self.tet_cells}
            grain_sets = self.tet_cell_sets

        meshio.write(
            path,
            meshio.Mesh(
                points=self.points,
                cells=cells_dict,
                point_sets=self.point_sets,
                cell_sets=grain_sets
            )
        )
        print(f"\033[96m   [TIMER] Wrote Abaqus .inp {path} in {time.time() - start_time:.3f} s\033[0m")
         
    def write_abaqus_inp_parallel(self, path: str, which_cells: str = "hex", *,
                                  nprocs: int = 1, write_chunk: int = 2_000_000) -> None:
        """
        Write Abaqus .inp efficiently:
          1) use meshio to write *NODE + point sets (no cells)
          2) append a fast *ELEMENT,TYPE=C3D4 block using helper.write_element_block_fast
          3) append *ELSET blocks from self.*_cell_sets in deterministic order
          helper.write_element_block_fast is currently implement for TETs only
        """

        # check that the mesh is filled for writing
        # in addition perform writing in case of single CPU
        self.write_abaqus_inp_sequential(path, which_cells, nprocs = nprocs)
        if nprocs == 1:
            return

        if which_cells == "hex":
            print("Parallel writer supports TET only — falling back to sequential for HEX.")
            self.write_abaqus_inp_sequential(path, "hex", nprocs=1)
            return
        
        # write in parallel
        print(f"Writing (in parallel) Abaqus .inp for {which_cells} mesh via meshio… (nodes + point sets first)")
        start_time = time.time()

        # 1) write nodes + point sets only (no cells) to create the .inp skeleton
        empty_mesh = meshio.Mesh(
            points=self.points,
            cells=[],
            cell_sets={},
            point_sets=self.point_sets,
        )
        meshio.write(path, empty_mesh)

        # 2) append fast *ELEMENT block using helper for parallel writing
        import helper  # local import to avoid cycles

        if which_cells == "hex":    # place holder if hex will be implemeted in helper.write_element_block_fast
            cells = self.hex_cells
            grain_sets = self.hex_cell_sets
        else:
            cells = self.tet_cells
            grain_sets = self.tet_cell_sets
        
        cell_connectivity = np.asarray(cells, dtype=np.int32, order="C")
        helper.write_element_block_fast(
            path,
            cell_connectivity,
            write_chunk=int(write_chunk),
            parallel=True,
            nprocs=int(nprocs),
        )

        # 3) Append grain *ELSETs, deterministic numeric order
        def _elset_key(nm: str):
            # for sorting by trailing integer in Grain_* name if present, else by name
            try:
                return (nm.split("_", 1)[0], int(nm.rsplit("_", 1)[1]))
            except Exception:
                return (nm, 0)

        with open(path, "a", buffering=1024 * 1024) as f:
            for name in sorted(grain_sets.keys(), key=_elset_key):
                ids = grain_sets[name]
                # meshio-style dicts store a single block as [ndarray]; unwrap it
                if isinstance(ids, (list, tuple)):
                    ids = ids[0]
                # ensure 1-D, 0-based -> 1-based for Abaqus
                arr = np.asarray(ids, dtype=np.int64).ravel() + 1
                f.write(f"*ELSET, ELSET={name}\n")
            #    for i in range(0, arr.size, 8):
            #        f.write(",".join(map(str, arr[i:i+8])) + ",\n")
                for i in range(0, arr.size, 8):
                    chunk = arr[i:i+8]
                    line = ",".join(map(str, chunk))
                    # add a trailing comma only if more numbers follow
                    if i + 8 < arr.size:
                        f.write(line + ",\n")
                    else:
                        f.write(line + "\n")
                        
        print(f"\033[96m   [TIMER] Wrote (in parallel) Abaqus .inp for {which_cells} mesh in {time.time() - start_time:.3f} s\033[0m")

    # ---------- DREAM.3D writers ----------
    def write_dream3d_files(self,
                             *,
                             out_folder: str,
                             surf_node_coords,          # (N_used,3) float64; in local order
                             used_node_ids,             # list[int] of old node ids (local order)
                             boundary_tri_local,        # list[(i0,i1,i2)] with local node ids
                             boundary_labels,           # list[(g0,g1)] with -1 denoting RVE
                             node_grain_count,          # dict old_id -> #grains touching
                             rve_boundary_nodes         # set of old node ids on exterior
                             ) -> None:
        """
        Writer split out of generate_dream3d:
        - nodes.txt       : coordinates of used nodes (local order)
        - nodetype.txt    : DREAM.3D node types (recomputed for the local order)
        - triangles.txt   : local triangles
        - facelabels.txt  : face labels (-1 for RVE)
        """
        import helper

        os.makedirs(out_folder, exist_ok=True)

        N_used_nodes = int(len(used_node_ids))
        NT = helper.NodeType
        
        # -----------------------
        # nodes.txt (headers + XY Z with 5 decimals)
        # -----------------------
        fn_nodes = os.path.join(out_folder, "nodes.txt")
        t_write_start = time.perf_counter()
        with open(fn_nodes, "w") as f:
            f.write("# All lines starting with '#' are comments\n")
            f.write("# DREAM.3D Nodes file\n")
            f.write("# Created by generate_dream3d (in-class)\n")
            f.write("# Node Data is X Y Z space delimited.\n")
            f.write(f"Node Count: {N_used_nodes}\n")
            for x0, y0, z0 in surf_node_coords:
                f.write(f"{x0:.5f}  {y0:.5f}  {z0:.5f}\n")
        print(f"Wrote: {fn_nodes}")

        # -----------------------
        # nodetype.txt (recompute for *local* node order)
        # -----------------------
        grain_cnt_arr = np.array([node_grain_count.get(old, 0) for old in used_node_ids], dtype=np.int64)
        on_rve_mask = np.array([old in rve_boundary_nodes for old in used_node_ids], dtype=bool)
        
        node_type_codes = np.full(N_used_nodes, int(NT.Unused), dtype=np.int8)
        not_on_rve = ~on_rve_mask
        # Interior
        node_type_codes[not_on_rve & (grain_cnt_arr == 2)] = int(NT.Default)
        node_type_codes[not_on_rve & (grain_cnt_arr == 3)] = int(NT.TriplePoint)
        node_type_codes[not_on_rve & (grain_cnt_arr == 4)] = int(NT.QuadPoint)
        node_type_codes[not_on_rve & (grain_cnt_arr == 5)] = int(NT.PentaPoint)
        # Exterior
        node_type_codes[on_rve_mask & (grain_cnt_arr == 1)] = int(NT.SurfaceDefault)
        node_type_codes[on_rve_mask & (grain_cnt_arr == 2)] = int(NT.SurfaceTriplePoint)
        node_type_codes[on_rve_mask & (grain_cnt_arr == 3)] = int(NT.SurfaceQuadPoint)
        node_type_codes[on_rve_mask & (grain_cnt_arr == 4)] = int(NT.SurfacePentaPoint)
        
        fn_nodetype = os.path.join(out_folder, "nodetype.txt")
        with open(fn_nodetype, "w") as f:
            f.write("NodeType\n")
            for code in node_type_codes:
                f.write(f"{int(code)}\n")
        print(f"Wrote: {fn_nodetype}")

        # -----------------------
        # triangles.txt (local ids, same headers as original)
        # -----------------------
        fn_tri = os.path.join(out_folder, "triangles.txt")
        with open(fn_tri, "w") as f:
            f.write("# All lines starting with '#' are comments\n")
            f.write("# DREAM.3D Triangle file\n")
            f.write("# Created by generate_dream3d (in-class)\n")
            f.write("# Each Triangle consists of 3 Node Ids.\n")
            f.write("# NODE IDs START AT 0.\n")
            f.write("Geometry Type: TriangleGeometry\n")
            f.write(f"Node Count: {N_used_nodes}\n")
            f.write(f"Max Node Id: {N_used_nodes - 1}\n")
            f.write(f"Triangle Count: {len(boundary_tri_local)}\n")
            for i0, i1, i2 in boundary_tri_local:
                f.write(f"{i0} {i1} {i2}\n")
        print(f"Wrote: {fn_tri}")

        # -----------------------
        # facelabels.txt
        # -----------------------
        fn_face = os.path.join(out_folder, "facelabels.txt")
        with open(fn_face, "w") as f:
            f.write("FaceLabels_0,FaceLabels_1\n")
            for (g0, g1) in boundary_labels:
                f.write(f"{g0},{g1}\n")
        print(f"Wrote: {fn_face}")

        print(f"\033[96m   [TIMER] All four DREAM.3D files generated in: {out_folder} "
              f"in {time.perf_counter() - t_write_start:.3f} s\033[0m")

    # ---------- trim position ----------
    def get_trim_plane(self, grain_id: int = 0):
        """
        Determines the new boundary which is a flat cut surface at the deepest point Grain_0 reaches.
        
        - Grain must fully occupy one RVE face (e.g., all ZMAX nodes).
        - Elements are trimmed in the direction of that face.
        """

        start_time = time.time()

        # Assign hex if necessary
        if not self.write_hex:
            # do not assign tet, to save time
            if not self.write_tet:
                self.write_tet = True
                self.assign_grains_from_phasefield()
                self.write_tet = False
            else:
                self.assign_grains_from_phasefield()

        # Collect Grain_0 nodes from hex elements
        grain_key = f"Grain_{grain_id}"
        grain_nodes = []

        for cell_attr_name, cell_sets_attr_name in [('hex_cells', 'hex_cell_sets')]:
            cell_sets = getattr(self, cell_sets_attr_name)
            cells = getattr(self, cell_attr_name)
            
            if cells is None or not cell_sets:
                continue
            
            if grain_key not in cell_sets:
                continue
            
            ids = cell_sets[grain_key]
            grain_elems = ids[0] if isinstance(ids, (list, tuple)) else ids
            grain_nodes.append(np.unique(cells[grain_elems].ravel()))
            
        if not grain_nodes:
            print(f"trim_grain_aligned_boundary: grain {grain_key} not found in any element block — skipping trim.")
            return None

        grain_nodes = np.unique(np.concatenate(grain_nodes, axis=0))
        grain_node_set = set(grain_nodes)

        # Get current boundary faces
        self.build_point_sets_rve_faces()
        face_node_sets = self.point_sets  # {'ZMAX': [ids], 'XMIN': [ids], ...}
        
        trim_face = None
        for face_name, face_nodes in face_node_sets.items():
            if len(face_nodes) == 0:
                continue
            # Check if all nodes on this face belong to Grain_0
            if all(n in grain_node_set for n in face_nodes):
                trim_face = face_name
                break
            
        if trim_face is None:
            print("trim_grain_aligned_boundary: Grain_0 does not fully occupy any boundary face — skipping trim.")
            return None

        # Determine axis and cutoff value ---
        axis = {'XMIN': 0, 'XMAX': 0, 'YMIN': 1, 'YMAX': 1, 'ZMIN': 2, 'ZMAX': 2}[trim_face]
        is_max = 'MAX' in trim_face

        # Determine the cutoff coordinate for trimming
        grain_coords = self.points[grain_nodes]
        cutoff = grain_coords[:, axis].min() if is_max else grain_coords[:, axis].max()

        # cut direction, axis: 0=x, 1=y, 2=z
        normal = None
        if axis == 0:  # trimming along X face
            if is_max:
                normal = (1,0,0)
            else:
                normal = (-1,0,0)
        elif axis == 1:  # trimming along Y face
            if is_max:
                normal = (0,1,0)
            else:
                normal = (0,-1,0)
        elif axis == 2:  # trimming along Z face
            if is_max:
                normal = (0,0,1)
            else:
                normal = (0,0,-1)

        if normal is None:
            print("Trim normal undefined.")
            return None
                
        print(f"   → Trimming along {trim_face} (axis {axis}) at cutoff {cutoff:.6f}")

        # the trim plane contains the nodes of Grain_0, therefore a shift by 1
        if is_max:
            cutoff -=1
        else:
            cutoff +=1
            
        return normal, cutoff

    # ---------- clean small grains ----------
    @staticmethod
    def _sorted_grain_names_numeric(names):
        """
        Sort names like Grain_1, Grain_2, Grain_10 numerically.
        Non-numeric suffixes fall back to lexical ordering.
        """
        def key(nm):
            s = str(nm)
            digits = ""
            for ch in reversed(s):
                if ch.isdigit():
                    digits = ch + digits
                else:
                    break
            return (0, int(digits)) if digits else (1, s)
        return sorted(names, key=key)

    def _tet_face_corner_table(self) -> np.ndarray:
        """
        Return local corner-face table for tetra or tetra10.
        Only corner nodes matter for grain-neighbor detection.
        """
        if self.tet_cells is None:
            raise RuntimeError("No tetrahedra present.")
        if self.tet_cells.ndim != 2:
            raise RuntimeError(f"tet_cells must be 2D, got shape {self.tet_cells.shape}")

        nn = int(self.tet_cells.shape[1])
        if nn == 4 or nn == 10:
            return np.array([
                [0, 1, 2],  # face opposite corner 3
                [0, 1, 3],  # face opposite corner 2
                [1, 2, 3],  # face opposite corner 0
                [0, 2, 3],  # face opposite corner 1
            ], dtype=np.int8)

        raise RuntimeError(f"Unsupported tetra connectivity width {nn}; expected 4 or 10.")

    def _build_tet_elem_to_grain_name(self) -> np.ndarray:
        """
        Build element -> grain-name index map for tetrahedra.
        Returns an int32 array of shape (Ne,), where 0 means 'unassigned',
        and positive ids correspond to grain names in sorted order.
        """
        if self.tet_cells is None or self.tet_cells.size == 0:
            raise RuntimeError("No tetrahedral cells available.")
        if not self.tet_cell_sets:
            raise RuntimeError("No tetra grain sets available.")

        ne = int(self.tet_cells.shape[0])
        elem_to_gid = np.zeros(ne, dtype=np.int32)

        grain_names = [
            k for k in self.tet_cell_sets.keys()
            if str(k).strip().upper() != "ALLELEMENTS"
        ]
        grain_names = self._sorted_grain_names_numeric(grain_names)

        gid = 1
        for gname in grain_names:
            ids = self.tet_cell_sets[gname]
            if isinstance(ids, (list, tuple)):
                ids = ids[0]
            eidx = np.asarray(ids, dtype=np.int64).ravel()
            if eidx.size == 0:
                continue
            elem_to_gid[eidx] = gid
            gid += 1

        return elem_to_gid

    def _compute_tet_grain_adjacency_counts(self) -> tuple[dict, list]:
        """
        Compute how many shared tetra faces exist between grain pairs.

        Returns
        -------
        adjacency : dict[(int,int), int]
            Maps (gid_low, gid_high) -> number of shared faces.
        grain_names : list[str]
            Grain names in the gid order used in adjacency / elem_to_gid.
            grain_names[gid-1] gives the grain name for gid >= 1.
        """
        if self.tet_cells is None or self.tet_cells.size == 0:
            raise RuntimeError("No tetrahedral cells available.")
        if not self.tet_cell_sets:
            raise RuntimeError("No tetra grain sets available.")

        conn = np.asarray(self.tet_cells, dtype=np.int64, order="C")
        ne = int(conn.shape[0])

        grain_names = [
            k for k in self.tet_cell_sets.keys()
            if str(k).strip().upper() != "ALLELEMENTS"
        ]
        grain_names = self._sorted_grain_names_numeric(grain_names)

        elem_to_gid = np.zeros(ne, dtype=np.int32)
        gid = 1
        for gname in grain_names:
            ids = self.tet_cell_sets[gname]
            if isinstance(ids, (list, tuple)):
                ids = ids[0]
            eidx = np.asarray(ids, dtype=np.int64).ravel()
            if eidx.size:
                elem_to_gid[eidx] = gid
                gid += 1

        face_tbl = self._tet_face_corner_table()

        corners = conn[:, face_tbl]                         # (Ne,4,3)
        face_corners = corners.reshape(-1, 3)               # (4*Ne,3)
        face_elem = np.repeat(np.arange(ne, dtype=np.int32), 4)

        keys = np.sort(face_corners, axis=1)
        key_dtype = np.dtype([("a", keys.dtype), ("b", keys.dtype), ("c", keys.dtype)])
        kview = keys.view(key_dtype).reshape(-1)

        order = np.argsort(kview, kind="mergesort")
        k_sorted = kview[order]
        e_sorted = face_elem[order]

        run_starts = np.r_[0, np.where(k_sorted[1:] != k_sorted[:-1])[0] + 1]
        run_ends = np.r_[run_starts[1:], k_sorted.size]
        run_lens = run_ends - run_starts

        good = np.where(run_lens == 2)[0]
        adjacency = {}

        if good.size == 0:
            return adjacency, grain_names

        i1 = run_starts[good]
        i2 = i1 + 1

        e1 = e_sorted[i1]
        e2 = e_sorted[i2]

        g1 = elem_to_gid[e1]
        g2 = elem_to_gid[e2]

        mask = (g1 > 0) & (g2 > 0) & (g1 != g2)
        if not np.any(mask):
            return adjacency, grain_names

        g1 = g1[mask]
        g2 = g2[mask]

        lo = np.minimum(g1, g2)
        hi = np.maximum(g1, g2)

        pairs = np.stack([lo, hi], axis=1)
        uniq_pairs, counts = np.unique(pairs, axis=0, return_counts=True)

        for (a, b), c in zip(uniq_pairs.tolist(), counts.tolist()):
            adjacency[(int(a), int(b))] = int(c)

        return adjacency, grain_names

    def clean_small_grains(self, threshold: int = 0, *, verbose: bool = True):
        """
        Merge tetra grain ELSETs smaller than or equal to 'threshold' into the
        neighboring grain with the largest common interface (shared face count).

        The mesh geometry/connectivity is unchanged.
        Only tet_cell_sets are rewritten.

        Parameters
        ----------
        threshold : int
            If <= 0, do nothing.
            If > 0, grains with number of tetra elements <= threshold are merged away.
        verbose : bool
            Print progress messages.

        Returns
        -------
        int
            Number of grains removed.
        """
        threshold = int(threshold)
        if threshold <= 0:
            if verbose:
                print("Small-grain cleanup skipped (threshold <= 0).")
            return 0

        if self.tet_cells is None or self.tet_cells.size == 0:
            if verbose:
                print("Small-grain cleanup skipped (no tetra cells).")
            return 0

        if not self.tet_cell_sets:
            if verbose:
                print("Small-grain cleanup skipped (no tetra grain ELSETs).")
            return 0

        t0 = time.perf_counter()
        removed_total = 0
        removed_grains = []
        merge_map = {}

        # Preserve non-grain sets exactly as they are
        non_grain_sets = {}
        for k, v in self.tet_cell_sets.items():
            if not str(k).upper().startswith("GRAIN_"):
                non_grain_sets[k] = v

        # Normalize grain sets to 1D int32 arrays
        grain_sets = {}
        for k, v in self.tet_cell_sets.items():
            if not str(k).upper().startswith("GRAIN_"):
                continue
            arr = v[0] if isinstance(v, (list, tuple)) else v
            arr = np.asarray(arr, dtype=np.int32).ravel()
            if arr.size:
                grain_sets[k] = np.unique(arr)

        if not grain_sets:
            if verbose:
                print("Small-grain cleanup skipped (no Grain_* tetra ELSETs).")
            return 0

        iteration = 0
        while True:
            iteration += 1

            grain_names = self._sorted_grain_names_numeric(grain_sets.keys())
            sizes = {g: int(np.asarray(grain_sets[g]).size) for g in grain_names}

            small = [g for g in grain_names if sizes[g] <= threshold]
            if not small:
                break

            # Temporarily expose the current grain sets through self for adjacency build
            self.tet_cell_sets = {k: [np.asarray(v, dtype=np.int32)] for k, v in grain_sets.items()}
            adjacency, gid_to_name = self._compute_tet_grain_adjacency_counts()

            name_to_gid = {name: i + 1 for i, name in enumerate(gid_to_name)}

            merged_this_round = 0

            # smallest grains first, then numeric name order
            small = sorted(small, key=lambda g: (sizes[g], self._sorted_grain_names_numeric([g])[0]))

            for gsmall in small:
                if gsmall not in grain_sets:
                    continue  # may already have been merged earlier in this iteration

                gid_small = name_to_gid.get(gsmall, None)
                if gid_small is None:
                    continue

                # gather neighbors with shared-face counts
                candidates = []
                for (a, b), cnt in adjacency.items():
                    if a == gid_small:
                        gnb = gid_to_name[b - 1]
                        if gnb in grain_sets:
                            candidates.append((gnb, cnt))
                    elif b == gid_small:
                        gnb = gid_to_name[a - 1]
                        if gnb in grain_sets:
                            candidates.append((gnb, cnt))

                if not candidates:
                    if verbose:
                        print(f"WARNING: small grain '{gsmall}' has no neighboring grain; keeping it.")
                    continue

                # aggregate counts per neighbor
                neigh_count = {}
                for gnb, cnt in candidates:
                    neigh_count[gnb] = neigh_count.get(gnb, 0) + int(cnt)

                # choose target:
                # 1) largest common interface
                # 2) larger target grain size
                # 3) numeric grain-name order
                neigh_names_sorted = self._sorted_grain_names_numeric(neigh_count.keys())
                target = sorted(
                    neigh_names_sorted,
                    key=lambda g: (-neigh_count[g], -sizes.get(g, 0), g)
                )[0]

                if verbose:
                    print(
                        f"Merging small grain {gsmall} ({sizes[gsmall]} elems) "
                        f"-> {target} (shared faces: {neigh_count[target]})"
                    )

                merged = np.concatenate([
                    np.asarray(grain_sets[target], dtype=np.int32).ravel(),
                    np.asarray(grain_sets[gsmall], dtype=np.int32).ravel()
                ])
                grain_sets[target] = np.unique(merged)
                del grain_sets[gsmall]

                removed_total += 1
                merged_this_round += 1
                removed_grains.append(gsmall)
                merge_map[gsmall] = target

            if merged_this_round == 0:
                if verbose:
                    print("No further small-grain merges possible.")
                break

        # Rebuild tet_cell_sets in the original meshio-style shape
        final_sets = {}
        for g in self._sorted_grain_names_numeric(grain_sets.keys()):
            final_sets[g] = [np.asarray(grain_sets[g], dtype=np.int32)]

        # Re-attach non-grain sets unchanged
        final_sets.update(non_grain_sets)
        self.tet_cell_sets = final_sets

        if verbose:
            print(
                f"Small-grain cleanup removed {removed_total} grain(s) "
                f"in {time.perf_counter() - t0:.3f} s"
            )

        return removed_total, removed_grains, merge_map

    # ---------- triple junctions statistics ----------
    def _tet_segment_table(self) -> np.ndarray:
        """
        Return local line-segment table used for triple-junction length integration.
        
        tetra4:
            use the 6 linear tetra edges
        
        tetra10:
            use 12 linear sub-segments along the 6 quadratic edges:
              0-4-1, 1-5-2, 2-6-0, 0-7-3, 1-8-3, 2-9-3
        """
        if self.tet_cells is None:
            raise RuntimeError("No tetrahedra present.")
        if self.tet_cells.ndim != 2:
            raise RuntimeError(f"tet_cells must be 2D, got shape {self.tet_cells.shape}")

        nn = int(self.tet_cells.shape[1])

        if nn == 4:
            return np.array([
                [0, 1],
                [1, 2],
                [2, 0],
                [0, 3],
                [1, 3],
                [2, 3],
            ], dtype=np.int8)

        if nn == 10:
            return np.array([
                [0, 4], [4, 1],
                [1, 5], [5, 2],
                [2, 6], [6, 0],
                [0, 7], [7, 3],
                [1, 8], [8, 3],
                [2, 9], [9, 3],
            ], dtype=np.int8)

        raise RuntimeError(f"Unsupported tetra connectivity width {nn}; expected 4 or 10.")

    def compute_triple_junction_statistics(
            self,
            *,
            stats_path: str = "triple_lines_stats.dat",
            point_set_name: str = "TRIPLE_JUNCTION_NODES",
            eps: Optional[float] = None,
            verbose: bool = True):
        """
        Compute internal triple-junction statistics after optional grain cleanup.

        Definition used here:
        - only INTERNAL nodes are considered (nodes on the RVE boundary are excluded)
        - a triple-junction node is an internal node touched by >= 3 grains
        - a triple-junction segment is an internal tetra edge-segment whose
          two end nodes are triple-junction nodes and which is touched by >= 3 grains

        Faster version:
        - node grain multiplicity is built per grain (like in find_interface_faces_tet10_hybrid)
        - segment processing is filtered early to candidate triple-node segments only
        """
        if self.tet_cells is None or self.tet_cells.size == 0:
            raise RuntimeError("No tetrahedral cells available.")
        if not self.tet_cell_sets:
            raise RuntimeError("No tetra grain ELSETs available.")

        t0 = time.perf_counter()
        eps = self.rve_eps if eps is None else float(eps)

        conn = np.asarray(self.tet_cells, dtype=np.int64, order="C")
        points = np.asarray(self.points, dtype=np.float64, order="C")
        nnodes = int(points.shape[0])

        # ------------------------------------------------------------
        # 1) RVE boundary mask
        # ------------------------------------------------------------
        xmin, ymin, zmin = points.min(axis=0)
        xmax, ymax, zmax = points.max(axis=0)

        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]

        on_boundary = (
            (np.abs(x - xmin) < eps) | (np.abs(x - xmax) < eps) |
            (np.abs(y - ymin) < eps) | (np.abs(y - ymax) < eps) |
            (np.abs(z - zmin) < eps) | (np.abs(z - zmax) < eps)
        )
        internal_mask = ~on_boundary

        # ------------------------------------------------------------
        # 2) Build node_grain_count FAST:
        #    for each grain, mark its unique nodes once
        # ------------------------------------------------------------
        grain_names = [
            k for k in self.tet_cell_sets.keys()
            if str(k).strip().upper() != "ALLELEMENTS"
        ]
        grain_names = self._sorted_grain_names_numeric(grain_names)

        node_grain_count = np.zeros(nnodes, dtype=np.int16)

        for gname in grain_names:
            ids = self.tet_cell_sets[gname]
            if isinstance(ids, (list, tuple)):
                ids = ids[0]
            eidx = np.asarray(ids, dtype=np.int64).ravel()
            if eidx.size == 0:
                continue

            nodes_g = np.unique(conn[eidx].ravel())
            node_grain_count[nodes_g] += 1

        triple_node_mask = internal_mask & (node_grain_count >= 3)
        triple_nodes = np.flatnonzero(triple_node_mask).astype(np.int32)

        # export to point_sets so Set_Def.dat writes it automatically later
        self.point_sets[point_set_name] = triple_nodes

        # ------------------------------------------------------------
        # 3) Segment network:
        #    process only segments whose two endpoints are already triple nodes
        # ------------------------------------------------------------
        seg_tbl = self._tet_segment_table()   # (Ns,2)

        # local tetra segments -> global node ids
        seg_pairs = conn[:, seg_tbl].reshape(-1, 2)   # (Ne * Ns, 2)
        seg_pairs = np.sort(seg_pairs, axis=1)        # undirected segments

        # early candidate filter: both endpoints must already be internal triple nodes
        candidate_mask = triple_node_mask[seg_pairs[:, 0]] & triple_node_mask[seg_pairs[:, 1]]
        seg_pairs = seg_pairs[candidate_mask]

        if seg_pairs.size == 0:
            total_triple_length = 0.0
            num_triple_segments = 0
        else:
            nseg_loc = int(seg_tbl.shape[0])

            # gid per local segment, filtered with the same candidate mask
            elem_to_gid = self._build_tet_elem_to_grain_name()   # (Ne,), 0 means unassigned
            seg_gid = np.repeat(elem_to_gid.astype(np.int32, copy=False), nseg_loc)
            seg_gid = seg_gid[candidate_mask]

            valid = seg_gid > 0
            seg_pairs = seg_pairs[valid]
            seg_gid = seg_gid[valid]

            if seg_pairs.size == 0:
                total_triple_length = 0.0
                num_triple_segments = 0
            else:
                seg_gid_dtype = np.dtype([("n1", np.int64), ("n2", np.int64), ("g", np.int32)])
                seg_gid_triplets = np.empty(seg_pairs.shape[0], dtype=seg_gid_dtype)
                seg_gid_triplets["n1"] = seg_pairs[:, 0]
                seg_gid_triplets["n2"] = seg_pairs[:, 1]
                seg_gid_triplets["g"] = seg_gid

                # unique (segment, grain) so the same grain is counted only once per segment
                uniq_seg_gid = np.unique(seg_gid_triplets)

                seg_dtype = np.dtype([("n1", np.int64), ("n2", np.int64)])
                uniq_segments = np.empty(uniq_seg_gid.shape[0], dtype=seg_dtype)
                uniq_segments["n1"] = uniq_seg_gid["n1"]
                uniq_segments["n2"] = uniq_seg_gid["n2"]

                seg_keys, seg_grain_counts = np.unique(uniq_segments, return_counts=True)

                n1 = seg_keys["n1"]
                n2 = seg_keys["n2"]

                seg_mask = seg_grain_counts >= 3

                triple_seg_n1 = n1[seg_mask]
                triple_seg_n2 = n2[seg_mask]

                if triple_seg_n1.size:
                    dxyz = points[triple_seg_n1] - points[triple_seg_n2]
                    triple_segment_lengths = np.linalg.norm(dxyz, axis=1)
                    total_triple_length = float(triple_segment_lengths.sum())
                else:
                    total_triple_length = 0.0

                num_triple_segments = int(triple_seg_n1.size)

        # ------------------------------------------------------------
        # 4) internal-node histogram
        # ------------------------------------------------------------
        internal_counts = node_grain_count[internal_mask]

        stats = {
            "total_internal_nodes": int(internal_counts.size),
            "exact_1_grain_nodes": int(np.count_nonzero(internal_counts == 1)),
            "exact_2_grain_nodes": int(np.count_nonzero(internal_counts == 2)),
            "exact_3_grain_nodes": int(np.count_nonzero(internal_counts == 3)),
            "exact_4_grain_nodes": int(np.count_nonzero(internal_counts == 4)),
            "exact_5_grain_nodes": int(np.count_nonzero(internal_counts == 5)),
            "exact_ge_6_grain_nodes": int(np.count_nonzero(internal_counts >= 6)),
            "triple_junction_nodes_ge_3": int(triple_nodes.size),
            "triple_junction_segments": int(num_triple_segments),
            "total_triple_junction_length": float(total_triple_length),
        }

        # ------------------------------------------------------------
        # 5) RVE volume and density
        # ------------------------------------------------------------
        lx = float(xmax - xmin)
        ly = float(ymax - ymin)
        lz = float(zmax - zmin)
        rve_volume = lx * ly * lz

        stats["rve_volume"] = rve_volume
        stats["triple_junction_density"] = (
            total_triple_length / rve_volume if rve_volume > 0.0 else 0.0
        )

        # ------------------------------------------------------------
        # 6) write stats file
        # ------------------------------------------------------------
        with open(stats_path, "w", buffering=1024 * 1024) as f:
            f.write("Triple junction statistics\n")
            f.write("--------------------------\n")
            f.write("Definition:\n")
            f.write("- only internal nodes are considered (no RVE boundary)\n")
            f.write("- triple-junction nodes: internal nodes touched by >= 3 grains\n")
            f.write("- triple-junction segments: internal tetra edge-segments with >= 3 grains\n")
            f.write("\n")
            f.write(f"Total number of internal nodes (no RVE boundary): {stats['total_internal_nodes']}\n")
            f.write(f"Number of exact-1-grain internal nodes: {stats['exact_1_grain_nodes']}\n")
            f.write(f"Number of exact-2-grain internal nodes: {stats['exact_2_grain_nodes']}\n")
            f.write(f"Number of exact-3-grain internal nodes: {stats['exact_3_grain_nodes']}\n")
            f.write(f"Number of exact-4-grain internal nodes: {stats['exact_4_grain_nodes']}\n")
            f.write(f"Number of exact-5-grain internal nodes: {stats['exact_5_grain_nodes']}\n")
            f.write(f"Number of exact->=6-grain internal nodes: {stats['exact_ge_6_grain_nodes']}\n")
            f.write(f"Number of triple-junction nodes (>=3 grains): {stats['triple_junction_nodes_ge_3']}\n")
            f.write(f"Number of triple-junction segments: {stats['triple_junction_segments']}\n")
            f.write(f"Total triple-junction length: {stats['total_triple_junction_length']:.16e}\n")
            f.write(f"RVE volume: {stats['rve_volume']:.16e}\n")
            f.write(f"Triple-junction density (length/volume): {stats['triple_junction_density']:.16e}\n")

        if verbose:
            print(
                f"Triple-junction stats written to {stats_path} "
                f"({triple_nodes.size} nodes, {num_triple_segments} segments) "
                f"in {time.perf_counter() - t0:.3f} s"
            )

        return stats

    # ---------- flatten RVE boundaries ----------
    def flatten_rve_boundary_nsets(
            self,
            *,
            round_decimals: int = 0,
            use_mean: bool = True,
            repair_tet10_midsides: bool = True,
            delete_remaining_bad_tet10: bool = True,
            detJ_tol: float = 1e-12,
            moved_tol: float = 1e-14,
            verbose: bool = True) -> None:
        """
        Use imported Abaqus boundary node sets as membership information,
        projects those nodes onto axis-aligned RVE planes, then rebuild clean
        geometric face sets, and automatically repair/check tetra10 midside nodes..

        Workflow:
        - read imported point_sets (XMIN/XMAX/... or x0/x1/... or SPS names)
        - deduplicate node ids in each imported set
        - compute one target plane value per face from the current node coordinates
          (mean by default, median optional)
        - round that plane value to a cleaner value using np.round(..., round_decimals)
        - project only the corresponding coordinate component
        - discard imported point_sets
        - rebuild clean geometric point_sets with build_point_sets_rve_faces()
        - repair midside nodes of tetra10

        Parameters
        ----------
        round_decimals : int
            Number of decimals passed to np.round().
            Example:
              0  -> 123.456 -> 123.0
              1  -> 123.456 -> 123.5
              2  -> 123.456 -> 123.46
        use_mean : bool
            If True, use arithmetic mean of the face-node coordinates.
            If False, use median.
        repair_tet10_midsides : bool
            Automatically repair tetra10 / C3D10 midside nodes after flattening.
        detJ_tol : float
            Absolute tolerance for declaring detJ non-positive.
        moved_tol : float
            Tolerance for detecting whether a node was actually moved by flattening.
        verbose : bool
            Print what is being snapped.
        """
        if self.points is None or self.points.size == 0:
            raise RuntimeError("No points available.")

        if not self.point_sets:
            raise RuntimeError("No imported point_sets available to infer RVE boundary membership.")

        # Accept several naming variants from Abaqus / previous scripts
        face_aliases = {
            "XMIN": ("XMIN", "x0", "X0", "f_n-1"),
            "XMAX": ("XMAX", "x1", "X1", "f_n+1"),
            "YMIN": ("YMIN", "y0", "Y0", "f_n-2"),
            "YMAX": ("YMAX", "y1", "Y1", "f_n+2"),
            "ZMIN": ("ZMIN", "z0", "Z0", "f_n-3"),
            "ZMAX": ("ZMAX", "z1", "Z1", "f_n+3"),
        }

        axis_of_face = {
            "XMIN": 0, "XMAX": 0,
            "YMIN": 1, "YMAX": 1,
            "ZMIN": 2, "ZMAX": 2,
        }

        imported = self.point_sets or {}
        p = np.asarray(self.points, dtype=np.float64, order="C").copy()
        points_before = p.copy()

        # collect canonical face sets from imported aliases
        canonical_sets = {}
        for canon, aliases in face_aliases.items():
            found = None
            for name in aliases:
                if name in imported:
                    arr = np.asarray(imported[name], dtype=np.int64).ravel()
                    if arr.size:
                        found = np.unique(arr)
                        break
            if found is not None and found.size:
                canonical_sets[canon] = found

        if verbose:
            print("Snapping RVE boundary nodes from imported boundary node sets...")

        missing = [k for k in ("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX") if k not in canonical_sets]
        if missing:
            raise RuntimeError(
                "Imported point_sets do not contain all 6 RVE boundary sets. "
                f"Missing: {missing}"
            )

        # compute one target value per face
        face_targets = {}
        for face_name, nids in canonical_sets.items():
            ax = axis_of_face[face_name]
            vals = p[nids, ax]

            target = float(vals.mean()) if use_mean else float(np.median(vals))
            target = float(np.round(target, decimals=int(round_decimals)))
            face_targets[face_name] = target

            if verbose:
                print(
                    f"   {face_name}: {nids.size} imported nodes, "
                    f"target = {target:.8e}"
                )

        # snap coordinates
        for face_name, nids in canonical_sets.items():
            ax = axis_of_face[face_name]
            p[nids, ax] = face_targets[face_name]

        # store back in original dtype
        self.points = p.astype(self.points.dtype, copy=False)

        # discard imported point_sets and rebuild clean geometric face sets
        self.point_sets = {}
        self.build_point_sets_rve_faces()

        if repair_tet10_midsides:
            report = self.repair_tet10_midside_nodes_after_flatten(
                points_before=points_before,
                detJ_tol=detJ_tol,
                moved_tol=moved_tol,
                verbose=verbose,
            )

            if delete_remaining_bad_tet10:
                bad0 = report.get("remaining_bad_elements_0based", [])
                if bad0:
                    self.delete_tet_elements(
                        bad0,
                        reason="remaining non-positive detJ boundary sliver elements after flattening",
                        verbose=verbose,
                    )

                    # Keep only nodes referenced by the remaining solid elements
                    used = np.zeros(len(self.points), dtype=bool)
                    used[self.tet_cells] = True
                    if self.hex_cells is not None:
                        used[self.hex_cells] = True

                    if not used.all():
                        old_to_new = np.cumsum(used, dtype=np.int64) - 1
                        self.points = self.points[used]

                        if self.point_fields.size:
                            self.point_fields = self.point_fields[used]

                        self.tet_cells = old_to_new[self.tet_cells].astype(
                            self.tet_cells.dtype
                        )
                        if self.hex_cells is not None:
                            self.hex_cells = old_to_new[self.hex_cells].astype(
                                self.hex_cells.dtype
                            )

                        if verbose:
                            print(f"Removed {np.count_nonzero(~used)} unused mesh nodes.")
                    
            # final rebuild after possible midside movement
            self.point_sets = {}
            self.build_point_sets_rve_faces()

        if verbose:
            print("RVE boundary nodes snapped; Tet10 midsides repaired/check if needed.")

    @staticmethod
    def _tet10_ref_shape_gradients() -> np.ndarray:
        """
        dN/dr, dN/ds, dN/dt for tetra10 at 4 symmetric integration points.

        Coordinates:
            r = L2, s = L3, t = L4, L1 = 1-r-s-t
        Node order:
            0=L1, 1=L2, 2=L3, 3=L4,
            4=L1-L2, 5=L2-L3, 6=L3-L1,
            7=L1-L4, 8=L2-L4, 9=L3-L4
        """
        cache = getattr(MicrostructureMesh, "_TET10_DNDR_CACHE", None)
        if cache is not None:
            return cache

        a = 0.5854101966249685
        b = 0.1381966011250105
        gps = np.array([
            [b, b, b],
            [a, b, b],
            [b, a, b],
            [b, b, a],
        ], dtype=np.float64)

        dN = np.empty((4, 10, 3), dtype=np.float64)

        for ig, (r, s, t) in enumerate(gps):
            L1 = 1.0 - r - s - t
            L2 = r
            L3 = s
            L4 = t

            dN[ig, 0] = [-(4.0 * L1 - 1.0), -(4.0 * L1 - 1.0), -(4.0 * L1 - 1.0)]
            dN[ig, 1] = [ (4.0 * L2 - 1.0),  0.0,                0.0]
            dN[ig, 2] = [ 0.0,                 (4.0 * L3 - 1.0),  0.0]
            dN[ig, 3] = [ 0.0,                 0.0,                (4.0 * L4 - 1.0)]

            dN[ig, 4] = [ 4.0 * (L1 - L2), -4.0 * L2,          -4.0 * L2]
            dN[ig, 5] = [ 4.0 * L3,          4.0 * L2,           0.0]
            dN[ig, 6] = [-4.0 * L3,          4.0 * (L1 - L3),  -4.0 * L3]
            dN[ig, 7] = [-4.0 * L4,         -4.0 * L4,           4.0 * (L1 - L4)]
            dN[ig, 8] = [ 4.0 * L4,          0.0,                4.0 * L2]
            dN[ig, 9] = [ 0.0,               4.0 * L4,           4.0 * L3]

        MicrostructureMesh._TET10_DNDR_CACHE = dN
        return dN

    @classmethod
    def _tet10_min_detj(
            cls,
            points: np.ndarray,
            conn: np.ndarray,
            elem_ids: Optional[np.ndarray] = None,
            *,
            chunk_size: int = 200_000) -> np.ndarray:
        """
        Return min(detJ) over 4 integration points for each requested tetra10 element.
        """
        pts = np.asarray(points, dtype=np.float64, order="C")
        conn = np.asarray(conn, dtype=np.int64, order="C")

        if conn.ndim != 2 or conn.shape[1] != 10:
            raise ValueError(f"_tet10_min_detj expects tetra10 connectivity, got {conn.shape}")

        if elem_ids is None:
            elem_ids = np.arange(conn.shape[0], dtype=np.int64)
        else:
            elem_ids = np.asarray(elem_ids, dtype=np.int64).ravel()

        out = np.empty(elem_ids.size, dtype=np.float64)
        if elem_ids.size == 0:
            return out

        dN = cls._tet10_ref_shape_gradients()

        for i0 in range(0, elem_ids.size, int(max(1, chunk_size))):
            i1 = min(i0 + int(max(1, chunk_size)), elem_ids.size)
            ids = elem_ids[i0:i1]

            xyz = pts[conn[ids]]                                  # (E,10,3)
            J = np.einsum("gni,enj->egij", dN, xyz, optimize=True) # (E,4,3,3)
            detJ = np.linalg.det(J)                               # (E,4)

            out[i0:i1] = detJ.min(axis=1)

        return out

    def _rve_face_masks_from_point_sets(self, n_points: int) -> Dict[str, np.ndarray]:
        face_names = ("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX")
        masks = {}

        for name in face_names:
            mask = np.zeros(int(n_points), dtype=bool)
            ids = self.point_sets.get(name, None)
            if ids is not None and len(ids):
                mask[np.asarray(ids, dtype=np.int64).ravel()] = True
            masks[name] = mask

        return masks

    def _apply_tet10_midpoint_repair(
            self,
            *,
            elem_ids: np.ndarray,
            same_rve_plane_only: bool,
            moved_corner_only: bool,
            moved_mask: Optional[np.ndarray],
            verbose: bool = True) -> tuple[int, np.ndarray]:
        """
        Apply midpoint repair to selected tetra10 elements.

        If same_rve_plane_only=True:
            repair edge only if both corner nodes lie on the same RVE plane.

        If moved_corner_only=True:
            repair edge only if at least one corner node was actually moved by flattening.

        Returns:
            number of repaired midside nodes,
            boolean mask of repaired midside nodes.
        """
        conn = np.asarray(self.tet_cells, dtype=np.int64, order="C")
        p = np.asarray(self.points, dtype=np.float64, order="C").copy()

        elem_ids = np.asarray(elem_ids, dtype=np.int64).ravel()
        repaired_mid_mask = np.zeros(p.shape[0], dtype=bool)

        if elem_ids.size == 0:
            return 0, repaired_mid_mask

        edge_table = [
            (0, 1, 4),
            (1, 2, 5),
            (2, 0, 6),
            (0, 3, 7),
            (1, 3, 8),
            (2, 3, 9),
        ]

        face_masks = None
        if same_rve_plane_only:
            face_masks = self._rve_face_masks_from_point_sets(p.shape[0])

        proposals = {}

        for a_loc, b_loc, m_loc in edge_table:
            a_nodes = conn[elem_ids, a_loc]
            b_nodes = conn[elem_ids, b_loc]
            m_nodes = conn[elem_ids, m_loc]

            edge_mask = np.zeros(elem_ids.size, dtype=bool)

            if same_rve_plane_only:
                for fm in face_masks.values():
                    edge_mask |= fm[a_nodes] & fm[b_nodes]

            if moved_corner_only:
                if moved_mask is None:
                    raise RuntimeError("moved_corner_only=True requires moved_mask.")
                edge_mask |= moved_mask[a_nodes] | moved_mask[b_nodes]

            if not np.any(edge_mask):
                continue

            for a, b, m in zip(a_nodes[edge_mask], b_nodes[edge_mask], m_nodes[edge_mask]):
                a = int(a)
                b = int(b)
                m = int(m)

                new_pos = 0.5 * (p[a] + p[b])

                if m not in proposals:
                    proposals[m] = [new_pos]
                else:
                    proposals[m].append(new_pos)

        repaired = 0
        conflicts = 0

        for m, vals in proposals.items():
            vals = np.asarray(vals, dtype=np.float64)

            if vals.shape[0] == 1:
                new_pos = vals[0]
            else:
                mean_pos = vals.mean(axis=0)
                if np.max(np.abs(vals - mean_pos)) > 1e-10:
                    conflicts += 1
                    continue
                new_pos = mean_pos

            p[m] = new_pos
            repaired_mid_mask[m] = True
            repaired += 1

        self.points = p.astype(self.points.dtype, copy=False)

        if verbose and conflicts:
            print(f"WARNING: skipped {conflicts} conflicting midside midpoint proposals.")

        return repaired, repaired_mid_mask

    def repair_tet10_midside_nodes_after_flatten(
            self,
            *,
            points_before: np.ndarray,
            detJ_tol: float = 1e-12,
            moved_tol: float = 1e-14,
            chunk_size: int = 200_000,
            verbose: bool = True) -> dict:
        """
        Two-stage Tet10 repair after RVE boundary flattening.

        Stage 1:
            conservative midpoint repair only for edges whose two corner nodes
            lie on the same RVE boundary plane.

        Stage 2:
            compute det(J). If elements are still bad, apply broader midpoint
            repair only on those bad elements and only on edges where at least
            one corner node was actually moved by flattening.
        """
        report = {
            "skipped": False,
            "conservative_repaired_midnodes": 0,
            "bad_after_conservative": 0,
            "broader_repaired_midnodes": 0,
            "bad_after_broader": 0,
            "remaining_bad_elements_0based": [],
            "remaining_bad_elements_1based": [],
        }

        if self.tet_cells is None or self.tet_cells.size == 0:
            report["skipped"] = True
            report["reason"] = "no tetra elements"
            if verbose:
                print("Tet10 repair skipped: no tetra elements.")
            self._last_flatten_repair_report = report
            return report

        conn = np.asarray(self.tet_cells, dtype=np.int64, order="C")

        if conn.ndim != 2 or conn.shape[1] != 10:
            report["skipped"] = True
            report["reason"] = f"not tetra10, connectivity shape is {conn.shape}"
            if verbose:
                print(f"Tet10 repair skipped: connectivity is {conn.shape}, not tetra10.")
            self._last_flatten_repair_report = report
            return report

        p_now = np.asarray(self.points, dtype=np.float64, order="C")
        p_before = np.asarray(points_before, dtype=np.float64, order="C")

        if p_before.shape != p_now.shape:
            raise RuntimeError("points_before has incompatible shape.")

        moved_mask = np.any(np.abs(p_now - p_before) > float(moved_tol), axis=1)

        all_elem_ids = np.arange(conn.shape[0], dtype=np.int64)

        # Elements affected by flattening at corner level.
        touched_by_moved_corner = np.any(moved_mask[conn[:, :4]], axis=1)
        touched_elem_ids = np.flatnonzero(touched_by_moved_corner).astype(np.int64)

        # Stage 1: conservative same-RVE-plane midpoint repair.
        n_cons, cons_mid_mask = self._apply_tet10_midpoint_repair(
            elem_ids=all_elem_ids,
            same_rve_plane_only=True,
            moved_corner_only=False,
            moved_mask=None,
            verbose=verbose,
        )
        report["conservative_repaired_midnodes"] = int(n_cons)

        touched_by_cons_mid = np.any(cons_mid_mask[conn[:, 4:10]], axis=1)
        check_ids = np.flatnonzero(touched_by_moved_corner | touched_by_cons_mid).astype(np.int64)

        if check_ids.size == 0:
            if verbose:
                print("Tet10 repair: no affected elements to check.")
            self._last_flatten_repair_report = report
            return report

        p_check = np.asarray(self.points, dtype=np.float64, order="C")
        min_detj = self._tet10_min_detj(
            p_check,
            conn,
            check_ids,
            chunk_size=chunk_size,
        )

        bad_ids = check_ids[min_detj <= float(detJ_tol)]
        report["bad_after_conservative"] = int(bad_ids.size)

        # Stage 2: broader repair only for elements still failing detJ.
        if bad_ids.size:
            n_broad, broad_mid_mask = self._apply_tet10_midpoint_repair(
                elem_ids=bad_ids,
                same_rve_plane_only=False,
                moved_corner_only=True,
                moved_mask=moved_mask,
                verbose=verbose,
            )
            report["broader_repaired_midnodes"] = int(n_broad)

            touched_by_broad_mid = np.any(broad_mid_mask[conn[:, 4:10]], axis=1)
            recheck_ids = np.flatnonzero(
                touched_by_moved_corner | touched_by_cons_mid | touched_by_broad_mid
            ).astype(np.int64)

            p_recheck = np.asarray(self.points, dtype=np.float64, order="C")
            min_detj2 = self._tet10_min_detj(
                p_recheck,
                conn,
                recheck_ids,
                chunk_size=chunk_size,
            )

            bad_ids = recheck_ids[min_detj2 <= float(detJ_tol)]

        report["bad_after_broader"] = int(bad_ids.size)
        report["remaining_bad_elements_0based"] = [int(e) for e in bad_ids.tolist()]
        report["remaining_bad_elements_1based"] = [int(e) + 1 for e in bad_ids.tolist()]

        self._last_flatten_repair_report = report

        if verbose:
            print(
                "Tet10 repair summary: "
                f"conservative_midnodes={report['conservative_repaired_midnodes']}, "
                f"bad_after_conservative={report['bad_after_conservative']}, "
                f"broader_midnodes={report['broader_repaired_midnodes']}, "
                f"remaining_bad={report['bad_after_broader']}"
            )

            if report["remaining_bad_elements_1based"]:
                print(
                    "WARNING: Some Tet10 elements still have detJ <= tolerance. "
                    "First remaining 1-based element IDs: "
                    f"{report['remaining_bad_elements_1based'][:20]}"
                )

        return report

    def delete_tet_elements(
            self,
            elem_ids,
            *,
            reason: str = "",
            verbose: bool = True) -> np.ndarray:
        """
        Delete tetrahedral elements from self.tet_cells and remove them from
        all tetra element sets.

        Important:
        - Nodes are NOT deleted.
        - Element numbering is compacted because self.tet_cells is compacted.
        - tet_cell_sets are remapped so that element indices still refer to the
          new compacted self.tet_cells array.

        This is intended for rare collapsed boundary sliver elements after
        RVE boundary flattening.
        """
        if self.tet_cells is None or self.tet_cells.size == 0:
            if verbose:
                print("delete_tet_elements skipped: no tetra elements.")
            return np.empty((0,), dtype=np.int64)

        conn = np.asarray(self.tet_cells)
        ne = int(conn.shape[0])

        bad = np.asarray(elem_ids, dtype=np.int64).ravel()
        bad = bad[(bad >= 0) & (bad < ne)]
        bad = np.unique(bad)

        if bad.size == 0:
            if verbose:
                print("delete_tet_elements skipped: no valid element ids.")
            return bad

        keep_mask = np.ones(ne, dtype=bool)
        keep_mask[bad] = False

        old_to_new = np.full(ne, -1, dtype=np.int64)
        old_to_new[keep_mask] = np.arange(np.count_nonzero(keep_mask), dtype=np.int64)

        # Compact tetra connectivity.
        self.tet_cells = conn[keep_mask].astype(conn.dtype, copy=False)

        # Remap all tetra element sets.
        new_tet_sets = {}
        for name, ids in (self.tet_cell_sets or {}).items():
            is_list_style = isinstance(ids, (list, tuple))

            arr = ids[0] if is_list_style else ids
            arr = np.asarray(arr, dtype=np.int64).ravel()

            if arr.size == 0:
                remapped = arr.astype(np.int32)
            else:
                valid = (arr >= 0) & (arr < ne) & keep_mask[arr]
                remapped = old_to_new[arr[valid]].astype(np.int32, copy=False)

            if is_list_style:
                new_tet_sets[name] = [remapped]
            else:
                new_tet_sets[name] = remapped

        self.tet_cell_sets = new_tet_sets

        # Keep write flag consistent.
        self.write_tet = self.tet_cells is not None and self.tet_cells.size > 0 and bool(self.tet_cell_sets)

        if verbose:
            msg = f"Deleted {bad.size} tetra element(s)"
            if reason:
                msg += f" ({reason})"
            msg += "."
            print(msg)
            print(f"   Deleted old 1-based element IDs: {(bad + 1).tolist()}")
            print(f"   Tet count: {ne} -> {self.tet_cells.shape[0]}")

        return bad
