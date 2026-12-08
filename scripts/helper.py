#!/usr/bin/env python3
# helper.py — shared helpers for fast (optionally parallel) Abaqus ELEMENT/ELSET writing  # ....
from __future__ import annotations
import os
import time
import vtk
from concurrent.futures import ProcessPoolExecutor
from typing import List
from enum import IntEnum

import numpy as np

# ----------- vts to vtk -----------
def vts2vtk_hex(in_vts, out_vtk):
    print(f"Conversion of {in_vts} → {out_vtk} (hexahedral elements preserved) is running...")
    start_time =  time.perf_counter()
    # Read VTS file
    reader = vtk.vtkXMLStructuredGridReader()
    reader.SetFileName(in_vts)
    reader.Update()

    # Convert StructuredGrid to UnstructuredGrid (without converting to tetrahedra)
    structured_grid = reader.GetOutput()
    ugrid = vtk.vtkUnstructuredGrid()
    ugrid.DeepCopy(structured_grid)  # Preserve hexahedral elements

    # Write to VTK (Legacy) as UnstructuredGrid
    writer = vtk.vtkUnstructuredGridWriter()
    writer.SetFileName(out_vtk)
    writer.SetInputData(ugrid)
    writer.Write()

    print(f"\033[96m   [TIMER] Conversion complete in {time.perf_counter() - start_time:.3f} s\033[0m")

# ----------- trim vtk -----------
def trim_vtk(in_vtk, trim_vtk, normal, cutoff):
    # Read original .vtk file
    reader = vtk.vtkUnstructuredGridReader()
    reader.SetFileName(in_vtk)
    reader.Update()
    ug = reader.GetOutput()
    
    # Prepare clipper
    origin = [0.0, 0.0, 0.0]
    axis = np.argmax(np.abs(normal))
    origin[axis] = cutoff
    plane = vtk.vtkPlane()
    plane.SetOrigin(*origin)
    plane.SetNormal(*normal)

    # Produce tet mesh
    # plane.SetNormal(0, 0, -1.0)
    
    # clipper = vtk.vtkClipDataSet()
    # clipper.SetInputData(ug)
    # clipper.SetClipFunction(plane)
    # clipper.GenerateClippedOutputOff()
    # clipper.Update()
    
    # Replace original VTK dataset with clipped one
    # vtk_clipped = clipper.GetOutput()
    
    # ExtractGeometry keeps hex cells intact
    extractor = vtk.vtkExtractGeometry()
    extractor.SetInputData(ug)
    extractor.SetImplicitFunction(plane)
    extractor.ExtractInsideOn()
    extractor.ExtractBoundaryCellsOn()
    extractor.Update()    

    # Replace original VTK dataset with clipped one
    vtk_clipped = extractor.GetOutput()
    print("   →[Trim] VTK clipping complete.")

    # Write temporary clipped VTK
    writer = vtk.vtkUnstructuredGridWriter()
    writer.SetFileName(trim_vtk)
    writer.SetInputData(vtk_clipped)
    writer.Write()

# ----------- create tet mesh from hex mesh -----------
def tetrahedralize_with_vtk(in_hex):
    # Read in via VTK (handles .vts or .vtk)
    if in_hex.endswith(".vts"):
        reader = vtk.vtkXMLStructuredGridReader()
    else:  # assume VTK
        reader = vtk.vtkUnstructuredGridReader()

    reader.SetFileName(in_hex)
    reader.Update()
    sgrid = reader.GetOutput()
        
    # Tetrahedralize: exactly the same filter ParaView uses
    tet_filter = vtk.vtkDataSetTriangleFilter()
    tet_filter.SetInputData(sgrid)
    tet_filter.Update()
    tet_mesh = tet_filter.GetOutput()

    # Write out a .vtk
    base, ext = os.path.splitext(in_hex)
    out_tet_vtk = f"{base}_script_tet.vtk"
    
    vtk_writer = vtk.vtkUnstructuredGridWriter()
    vtk_writer.SetFileName(out_tet_vtk)
    vtk_writer.SetInputData(tet_mesh)
    vtk_writer.Write()
    print(f"Wrote tet .vtk: {out_tet_vtk}")

# ----------- NodeType -----------
# must match DREAM.3D’s enum
class NodeType(IntEnum):
    Unused              = -1
    Default             =  2   # on exactly two grain‐sets, not on RVE exterior
    TriplePoint         =  3   # on exactly three grain‐sets, not on RVE exterior
    QuadPoint           =  4   # on exactly four grain‐sets, not on RVE exterior
    PentaPoint          =  5   # on exactly five grain‐sets, not on RVE exterior
    SurfaceDefault      = 12   # on RVE exterior only
    SurfaceTriplePoint  = 13   # on RVE exterior + exactly two grain‐sets
    SurfaceQuadPoint    = 14   # on RVE exterior + exactly three grain‐sets
    SurfacePentaPoint   = 15   # on RVE exterior + exactly four grain‐sets

# ----------- functions for parallel writing abaqus .inp -----------
def format_tet_lines(eid_start: int, tet_conn: np.ndarray) -> np.ndarray:
    tet = np.asarray(tet_conn, dtype=np.int64, order="C")
    n = tet.shape[0]
    if n == 0:
        return np.empty((0,), dtype=str)
    eids = (np.arange(eid_start, eid_start + n, dtype=np.int64)).astype(str)
    nodes = tet + 1  # Abaqus is 1-based
    c0 = nodes[:, 0].astype(str)
    c1 = nodes[:, 1].astype(str)
    c2 = nodes[:, 2].astype(str)
    c3 = nodes[:, 3].astype(str)
    add = np.core.defchararray.add
    sep = ", "
    lines = add(eids, sep)
    lines = add(lines, c0)
    lines = add(lines, sep)
    lines = add(lines, c1)
    lines = add(lines, sep)
    lines = add(lines, c2)
    lines = add(lines, sep)
    lines = add(lines, c3)
    lines = add(lines, "\n")
    return lines

def _write_part_file(path: str, eid_start: int, tet_conn: np.ndarray) -> None:
    lines = format_tet_lines(eid_start, tet_conn)
    with open(path, "w", buffering=1024*1024) as f:
        f.write("".join(lines.tolist()))

def write_element_block_fast(outfile: str, tet_conn: np.ndarray, *,
                             write_chunk: int = 2_000_000,
                             parallel: bool = False, nprocs: int = 1) -> None:
    tet = np.asarray(tet_conn, dtype=np.int64, order="C")
    n_tet = tet.shape[0]
    header = "*ELEMENT, TYPE=C3D4\n"

    if not parallel or nprocs <= 1 or n_tet <= 0:
        with open(outfile, "a", buffering=1024*1024) as f:
            f.write(header)
            eid = 1
            for start in range(0, n_tet, write_chunk):
                stop = min(start + write_chunk, n_tet)
                lines = format_tet_lines(eid, tet[start:stop])
                f.write("".join(lines.tolist()))
                eid += (stop - start)
        return

    parts: List[str] = []
    with ProcessPoolExecutor(max_workers=int(max(1, nprocs))) as pool:
        futures = []
        eid = 1
        for part_id, start in enumerate(range(0, n_tet, write_chunk)):
            stop = min(start + write_chunk, n_tet)
            part_path = f"{outfile}.part_{part_id:05d}"
            parts.append(part_path)
            tet_slice = tet[start:stop]
            futures.append(pool.submit(_write_part_file, part_path, eid, tet_slice))
            eid += (stop - start)
        for fut in futures:
            fut.result()

    with open(outfile, "a", buffering=1024*1024) as f:
        f.write(header)
    with open(outfile, "a", buffering=1024*1024) as f:
        for part in parts:
            with open(part, "r") as pin:
                for chunk in iter(lambda: pin.read(16*1024*1024), ""):
                    if not chunk:
                        break
                    f.write(chunk)
            try:
                os.remove(part)
            except OSError:
                pass

# ----------- functions for writing ansys -----------
ELEMENT_TYPE_MAP = {
    # quadratic tet (Abaqus C3D10) -> ANSYS SOLID187
    "tetra10": {"ansys": "SOLID187", "topology": "tet_quadratic", "abaqus": "C3D10"},
    # linear tet (Abaqus C3D4) -> choose a linear tet element in ANSYS (commonly SOLID285)
    "tetra":   {"ansys": "SOLID285", "topology": "tet_linear",    "abaqus": "C3D4"},
    # linear hex (Abaqus C3D8) -> SOLID185 is typical 8-node hex
    "hexahedron": {"ansys": "SOLID185", "topology": "hex_linear", "abaqus": "C3D8"},
    # quadratic hex (Abaqus C3D20) -> SOLID186 is 20-node hex
    "hexahedron20": {"ansys": "SOLID186", "topology": "hex_quadratic", "abaqus": "C3D20"},
}

# define interface types depending on cell type
INTERFACE_ET_MAP = {
    # tetra10 faces are quadratic triangles: 6+6 nodes
    "tetra10": "INTER204",
    
    # hex faces are quads; INTER205 is typically used for quad interfaces
    # (works for both 4-node and 8-node quad faces; connectivity length must match)
    "hexahedron": "INTER205",
    "hexahedron20": "INTER205"
}

def get_ansys_element_type(meshio_cell_type: str) -> str:
    """
    Convert meshio cell type (e.g. 'tetra10') into ANSYS element type name.
    """
    if meshio_cell_type not in ELEMENT_TYPE_MAP:
        raise ValueError(f"Unsupported cell type '{meshio_cell_type}' for ANSYS export.")
    return ELEMENT_TYPE_MAP[meshio_cell_type]["ansys"]

class AnsysConfig:
    """
    Centralized ANSYS export configuration.
    This avoids passing offsets/scales repeatedly and keeps numbering consistent.
    """

    def __init__(
        self,
        coord_scale: float = 1.0,     # e.g. 0.001 for um -> mm
        node_id_offset: int = 0,      # added to written node IDs
        elem_id_offset: int = 0,      # added to written element IDs
        use_sps_face_names: bool = True,
        float_fmt: str = "{:.16e}",    # coordinate formatting
        chunk_size: int = 200_000      # for vectorized/chunk writers
    ):
        self.coord_scale = float(coord_scale)
        self.node_id_offset = int(node_id_offset)
        self.elem_id_offset = int(elem_id_offset)
        self.use_sps_face_names = bool(use_sps_face_names)
        self.float_fmt = str(float_fmt)
        self.chunk_size = int(chunk_size)

    # ---- convenience helpers ----
    def node_ids(self, n_points: int):
        """Return 1-based ANSYS node IDs for n_points."""
        return np.arange(n_points, dtype=np.int64) + 1 + self.node_id_offset

    def elem_id(self, elem_index: int):
        """Return ANSYS element ID for a mesh element index."""
        return int(elem_index) + 1 + self.elem_id_offset

    def float_fmt_printf(self) -> str:
        # convert "{:.16e}" -> "%.16e"
        s = self.float_fmt.strip()
        if s.startswith("{:") and s.endswith("}"):
            inner = s[2:-1]  # ".16e"
            if inner.startswith(".") and inner.endswith("e"):
                return "%" + inner  # "%.16e"
        # fallback: if user already gave printf format, pass through
        if s.startswith("%"):
            return s
        raise ValueError(f"float_fmt '{self.float_fmt}' is not convertible to printf format")

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

@dataclass
class AnsysExportContext:
    """
    Build once from (mesh, cfg), then write Node_Def / Elem_Def / Set_Def consistently.

    Key guarantees:
      - node IDs written as (node_index + 1 + cfg.node_id_offset)
      - element IDs written as (elem_index + 1 + cfg.elem_id_offset)
      - sets use the same IDs as element/node writers
      - element type is inferred automatically from topology (no voxel/voronoi flag)
    """
    cfg: AnsysConfig

    # pointers to mesh data
    points: np.ndarray                 # (N,3) float
    point_sets: Dict[str, np.ndarray]  # name -> 0-based node indices
    cells: np.ndarray                  # (Ne,k) int, 0-based node indices
    grain_sets: Dict[str, List[np.ndarray]]  # name -> [0-based elem indices]

    # inferred
    cell_type: str                     # e.g. "tetra10"
    ansys_element_type: str            # e.g. "SOLID187"

    # precomputed for fast writing
    points_scaled: np.ndarray          # (N,3) float64
    node_ids: np.ndarray               # (N,) int64
    conn_out: np.ndarray               # (Ne,k) int64
    elem_ids: np.ndarray               # (Ne,) int64

    @staticmethod
    def _pick_export_block(mesh) -> Tuple[np.ndarray, Dict[str, List[np.ndarray]], str]:
        """
        Decide once: export tets if available else hexes.
        Derive meshio-ish cell_type from connectivity size.
        """
        # Prefer tets if they exist with grain sets
        if getattr(mesh, "tet_cells", None) is not None and mesh.tet_cells.size and bool(getattr(mesh, "tet_cell_sets", {})):
            cells = mesh.tet_cells
            grain_sets = mesh.tet_cell_sets
            cell_type = "tetra10" if cells.shape[1] == 10 else "tetra"
            return cells, grain_sets, cell_type

        # Else hexes
        if getattr(mesh, "hex_cells", None) is not None and mesh.hex_cells.size and bool(getattr(mesh, "hex_cell_sets", {})):
            cells = mesh.hex_cells
            grain_sets = mesh.hex_cell_sets
            if cells.shape[1] == 20:
                cell_type = "hexahedron20"
            elif cells.shape[1] == 27:
                cell_type = "hexahedron27"
            else:
                cell_type = "hexahedron"
            return cells, grain_sets, cell_type

        raise RuntimeError("No supported cells+grain sets found (need tet/hex + corresponding *_cell_sets).")

    @classmethod
    def from_mesh(cls, mesh, cfg: Optional[AnsysConfig] = None) -> "AnsysExportContext":
        """
        Initialize context from your MicrostructureMesh.
        """
        t_class_start = time.perf_counter()
        print(f"Initializing Ansys context class…")
        if cfg is None:
            cfg = AnsysConfig()

        # Decide which block to export once
        cells, grain_sets, cell_type = cls._pick_export_block(mesh)
        if cell_type not in ELEMENT_TYPE_MAP:
            raise RuntimeError(
                f"Unsupported topology '{cell_type}'. "
                "This workflow currently supports tetra10 and hexahedron20/27 only."
            )

        ansys_element_type = get_ansys_element_type(cell_type)

        # Pull mesh arrays
        points = np.asarray(mesh.points, dtype=np.float64, order="C")
        point_sets = getattr(mesh, "point_sets", {}) or {}
        point_sets = {k: np.asarray(v, dtype=np.int64) for k, v in point_sets.items()}

        # Precompute output arrays once
        points_scaled = points * cfg.coord_scale
        node_ids = np.arange(points.shape[0], dtype=np.int64) + 1 + cfg.node_id_offset

        conn = np.asarray(cells, dtype=np.int64, order="C")
        conn_out = conn + 1 + cfg.node_id_offset

        elem_ids = np.arange(conn.shape[0], dtype=np.int64) + 1 + cfg.elem_id_offset

        print(f"   [TIMER] Initializing done:   {time.perf_counter() - t_class_start:.3f} s")
        # Keep original dtype for points if you prefer, but float64 is safer for formatting
        return cls(
            cfg=cfg,
            points=points,
            point_sets=point_sets,
            cells=conn,
            grain_sets=grain_sets,
            cell_type=cell_type,
            ansys_element_type=ansys_element_type,
            points_scaled=points_scaled,
            node_ids=node_ids,
            conn_out=conn_out,
            elem_ids=elem_ids,
        )

    @classmethod
    def from_sep_arrays(
            cls,
            points_scaled: np.ndarray,
            conn_out: np.ndarray,
            grain_sets: dict,
            point_sets: dict,
            cfg,
            ansys_element_type: str,
            cell_type: str):
        """
        Build an export context from already-prepared arrays (sep mesh).
        Reuses existing writers without modifying them.
        """
        obj = cls.__new__(cls)
        obj.cfg = cfg
        obj.ansys_element_type = ansys_element_type
        obj.cell_type = cell_type
        
        obj.points_scaled = np.asarray(points_scaled)
        obj.conn_out = np.asarray(conn_out, dtype=np.int64)
        obj.grain_sets = grain_sets
        obj.point_sets = point_sets
        
        # node ids always match points_scaled length
        obj.node_ids = (np.arange(obj.points_scaled.shape[0], dtype=np.int64) + 1 + cfg.node_id_offset)
        return obj

    # ----------------------------
    # Writers (correct-first, chunk-ready)
    # ----------------------------

    def write_node_def_slow(self, path: str) -> None:
        """
        Write Node_Def.dat: SPS-style "N,id,x,y,z"
        """
        fmt = self.cfg.float_fmt
        t_write_start = time.perf_counter()
        with open(path, "w", buffering=1024 * 1024) as f:
            for nid, (x, y, z) in zip(self.node_ids, self.points_scaled):
                f.write(f"N,{int(nid)},{fmt.format(x)},{fmt.format(y)},{fmt.format(z)}\n")

        print(f"   [TIMER] Wrote: {path}: {time.perf_counter() - t_write_start:.3f} s")

    def write_node_def(self, path: str) -> None:
        """
        Faster node writer for millions of nodes.
        Uses numpy.savetxt in chunks.
        """
        P = self.points_scaled
        ids = self.node_ids.astype(np.int64, copy=False)
        chunk = int(self.cfg.chunk_size)

        t_write_start = time.perf_counter()
        with open(path, "w", buffering=16 * 1024 * 1024) as f:
            for i0 in range(0, P.shape[0], chunk):
                i1 = min(i0 + chunk, P.shape[0])
                ids_chunk = ids[i0:i1]
                P_chunk = P[i0:i1]
                
                # build object array so we can keep integer id + float coords
                out = np.empty((i1 - i0, 4), dtype=object)
                out[:, 0] = ids_chunk
                out[:, 1:] = P_chunk

                printf_e = self.cfg.float_fmt_printf()
                
                np.savetxt(
                    f,
                    out,
                    fmt=["N,%d",  printf_e,  printf_e,  printf_e],
                    delimiter=","
                )
        print(f"   [TIMER] Wrote: {path}: {time.perf_counter() - t_write_start:.3f} s")
                
    def write_elem_def_slow(self, path: str) -> None:
        """
        Write Elem_Def.dat: style ET/MAT/TYPE per grain, then EN/EMORE.
        Element IDs are stable: eid = elem_index+1+elem_id_offset
        """
        def _sorted_grains(names):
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

        t_write_start = time.perf_counter()
        with open(path, "w", buffering=1024 * 1024) as f:
            et_id = 1
            for gname in _sorted_grains(self.grain_sets.keys()):
                if str(gname).strip().upper() == "ALLELEMENTS":
                    continue
                ids = self.grain_sets[gname]
                if isinstance(ids, (list, tuple)):
                    ids = ids[0]
                eidx = np.asarray(ids, dtype=np.int64).ravel()
                if eidx.size == 0:
                    continue

                f.write(f"ET,{et_id},{self.ansys_element_type}\n")
                f.write(f"MAT,{et_id}\n")
                f.write(f"TYPE,{et_id}\n")

                for loc in eidx:
                    eid = int(loc) + 1 + self.cfg.elem_id_offset
                    nodes = self.conn_out[loc]

                    f.write("EN," + str(eid) + "," + ",".join(map(str, nodes[:8].tolist())) + "\n")
                    rem = nodes[8:]
                    for j in range(0, rem.size, 8):
                        f.write("EMORE," + ",".join(map(str, rem[j:j+8].tolist())) + "\n")

                et_id += 1
                
            print(f"   [TIMER] Wrote: {path}: {time.perf_counter() - t_write_start:.3f} s")

    def write_elem_def(self, path: str) -> None:
        """
        Fast, general EN/EMORE writer.
        Works for any nodes-per-element k >= 1.
        Uses chunking and np.char.add (no numpy unicode '+').
        """

        def _sorted_grains(names):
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

        def _join_int_cols_with_commas(cols: np.ndarray) -> np.ndarray:
            """
            cols: (m, p) int array
            returns: (m,) array of strings "c0,c1,...,c(p-1)" using np.char.add
            """
            cols = np.asarray(cols)
            if cols.ndim != 2 or cols.shape[1] == 0:
                return np.full((cols.shape[0],), "", dtype=str)

            s = cols[:, 0].astype(str)
            for j in range(1, cols.shape[1]):
                s = np.char.add(s, ",")
                s = np.char.add(s, cols[:, j].astype(str))
            return s

        k = int(self.conn_out.shape[1])  # nodes per element
        chunk = int(self.cfg.chunk_size) if getattr(self.cfg, "chunk_size", None) else 200_000

        t_write_start = time.perf_counter()
        with open(path, "w", buffering=16 * 1024 * 1024) as f:
            et_id = 1

            for gname in _sorted_grains(self.grain_sets.keys()):
                if str(gname).strip().upper() == "ALLELEMENTS":
                    continue
                ids = self.grain_sets[gname]
                if isinstance(ids, (list, tuple)):
                    ids = ids[0]
                eidx = np.asarray(ids, dtype=np.int64).ravel()
                if eidx.size == 0:
                    continue

                # SPS-style: one ET/MAT/TYPE per grain
                f.write(f"ET,{et_id},{self.ansys_element_type}\n")
                f.write(f"MAT,{et_id}\n")
                f.write(f"TYPE,{et_id}\n")

                # Chunk through element indices for this grain
                for i0 in range(0, eidx.size, chunk):
                    i1 = min(i0 + chunk, eidx.size)
                    loc = eidx[i0:i1]                      # (m,)
                    conn = self.conn_out[loc]              # (m,k), already 1-based+node_offset
                    eids = (loc + 1 + self.cfg.elem_id_offset).astype(np.int64)  # (m,)

                    # EN lines: first 8 nodes or fewer if k<8 
                    p = 8 if k >= 8 else k
                    en_nodes = conn[:, :p]

                    head = np.char.add("EN,", eids.astype(str))
                    head = np.char.add(head, ",")
                    
                    en_list = _join_int_cols_with_commas(en_nodes) if p > 0 else np.full((conn.shape[0],), "", dtype=str)
                    en_line = np.char.add(head, en_list)
                    en_line = np.char.add(en_line, "\n")  # (m,)

                    # Collect per-element lines as columns, then interleave by flattening rows.
                    line_cols = [en_line]
                    
                    # EMORE blocks for remaining nodes, but keep per-element order 
                    for start in range(8, k, 8):
                        block = conn[:, start:start+8]  # (m, b<=8)
                        if block.shape[1] == 0:
                            continue

                        em_list = _join_int_cols_with_commas(block)
                        em_line = np.char.add("EMORE,", em_list)
                        em_line = np.char.add(em_line, "\n")
                        line_cols.append(em_line)

                    # write interleaved: EN1, EMORE1_1, EMORE2_1, EN2, EMORE1_2, .
                    if len(line_cols) == 1:
                        f.write("".join(line_cols[0].tolist()))
                    else:
                        mat_lines = np.column_stack(line_cols)          # (m, L)
                        f.write("".join(mat_lines.ravel(order="C").tolist()))

                et_id += 1

        print(f"   [TIMER] Wrote: {path}: {time.perf_counter() - t_write_start:.3f} s")

    def write_set_def(self, path: str) -> None:
        """
        Write Set_Def.dat: SPS-style CMBLOCK sets.
        Includes ALL_NODES, grain element sets, and node point_sets.
        """
        FACE_MAP = {
            #
            "XMIN": "BACK",
            "XMAX": "FRONT",
            "YMIN": "BOTTOM",
            "YMAX": "TOP",
            "ZMIN": "LEFT",
            "ZMAX": "RIGHT",

            #
            "x0": "BACK",
            "x1": "FRONT",
            "y0": "BOTTOM",
            "y1": "TOP",
            "z0": "LEFT",
            "z1": "RIGHT",
            
            #
            "X0": "BACK",
            "X1": "FRONT",
            "Y0": "BOTTOM",
            "Y1": "TOP",
            "Z0": "LEFT",
            "Z1": "RIGHT",
        }

        def cmblock_slow(f, name: str, kind: str, ids):
            ids = np.asarray(ids, dtype=np.int64).ravel()
            f.write(f"CMBLOCK,{name},{kind},{ids.size:>10d}\n")
            f.write("(8i10)\n")
            for i in range(0, ids.size, 8):
                chunk = ids[i:i+8]
                line = "".join(f"{int(v):>10d}" for v in chunk)
                # pad if last line has <8 entries (SPS does this)
                if chunk.size < 8:
                    line += " " * (10 * (8 - chunk.size))
                f.write(line + "\n")

        def cmblock(f, name: str, kind: str, ids):
            ids = np.asarray(ids, dtype=np.int64).ravel()
            f.write(f"CMBLOCK,{name},{kind},{ids.size:>10d}\n")
            f.write("(8i10)\n")
            if ids.size == 0:
                return
            
            n = ids.size
            pad = (-n) % 8
            if pad:
                ids2 = np.concatenate([ids, np.zeros(pad, dtype=np.int64)])
            else:
                ids2 = ids
                
            mat = ids2.reshape(-1, 8)  # (R,8)
            row_str = np.char.mod("%10d", mat)  # (R,8)

            # concatenate 8 columns without np.char.add.reduce (not available in your numpy)
            lines = row_str[:, 0]
            for j in range(1, 8):
                lines = np.char.add(lines, row_str[:, j])
                
            if pad:
                last = lines[-1]
                lines[-1] = last[:-pad*10] + (" " * (pad*10))
                
            f.write("".join(np.char.add(lines, "\n").tolist()))

        t_write_start = time.perf_counter()
        with open(path, "w", buffering=1024 * 1024) as f:
            # ALL_NODES
            cmblock(f, "ALL_NODES", "NODE", self.node_ids)

            # Grain element sets (must match element IDs in write_elem_def)
            for gname, ids in self.grain_sets.items():
                if isinstance(ids, (list, tuple)):
                    ids = ids[0]
                eidx = np.asarray(ids, dtype=np.int64).ravel()
                if eidx.size:
                    eids = eidx + 1 + self.cfg.elem_id_offset
                    cmblock(f, str(gname), "ELEM", eids)

            # Node sets
            skip_node_set_names = {"ALLNODES"}
            for k, v in (self.point_sets or {}).items():
                raw_name = str(k).strip()
                if raw_name.upper() in skip_node_set_names:
                    continue

                name = FACE_MAP.get(raw_name, raw_name) if self.cfg.use_sps_face_names else raw_name
                nidx = np.asarray(v, dtype=np.int64).ravel()
                if nidx.size:
                    nids = nidx + 1 + self.cfg.node_id_offset
                    cmblock(f, str(name), "NODE", nids)

        print(f"   [TIMER] Wrote: {path}: {time.perf_counter() - t_write_start:.3f} s")

    # ----------------------------
    # Non-periodic RVE boundary conditions
    # ----------------------------
    def _append_bc_reference_nodes(self, node_path: str) -> None:
        """Create actual control nodes 1 and 2 in the ANSYS node file.

        In --make-bc mode the mesh is numbered from 3 (node_id_offset=2),
        so 1 and 2 are guaranteed not to collide with solid/cohesive nodes.
        Coordinates are deliberately outside the RVE to distinguish these
        reference nodes from mesh corners.  The notebook gives no coordinates
        for nodes 1 and 2; these are a documented new choice.
        """
        if self.cfg.node_id_offset != 2:
            raise ValueError("RVE BC reference nodes require node_id_offset=2")
        p = np.asarray(self.points_scaled, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0:
            raise ValueError("No mesh coordinates for reference node placement")
        mn = p.min(axis=0)
        mx = p.max(axis=0)
        d = mx - mn
        if np.any(d <= 0):
            raise ValueError("Expected positive RVE extents in all 3 directions")
        # Offset each control node outside the domain along the diagonal.
        ctrl1 = mn - 0.05 * d
        ctrl2 = mx + 0.05 * d
        if int(self.node_ids.min()) <= 2:
            raise ValueError("Node IDs 1 and 2 collide with mesh IDs")
        fmt = self.cfg.float_fmt
        with open(node_path, "a", encoding="utf-8") as f:
            for num, pos in ((1, ctrl1), (2, ctrl2)):
                f.write(
                    f"N,{num},{fmt.format(float(pos[0]))},"
                    f"{fmt.format(float(pos[1]))},{fmt.format(float(pos[2]))}\n"
                )
        print(f"RVE BC: added control nodes 1 and 2 to {node_path}")

    @staticmethod
    def _bc_cmblock(f, name: str, ids: np.ndarray) -> None:
        """Use Mathematica's CMBLOCK convention: 8 IDs, width 10."""
        ids = np.asarray(ids, dtype=np.int64).ravel()
        f.write(f"CMBLOCK, {name} ,NODE, {len(ids)} \n")
        f.write("(8i10)\n")
        for start in range(0, len(ids), 8):
            f.write("".join(f"{int(nid):10d}" for nid in ids[start:start + 8]) + "\n")

    def write_rve_bc_definitions(self, out_dir: str) -> dict:
        """Reproduce CE_CP_Gen_1.nb for this ANSYS (shared or split) mesh.

        Uses all geometric nodes, including duplicated cohesive-side nodes,
        exactly like the notebook's scan of Node_Sep_Def.dat. The notebook
        explicitly selects near-plane nodes with these axis tolerances:
            X and Y: (xmax - xmin)/1e6
            Z:       (xmax - xmin)/1e7

        The BCs constrain only the normal displacement of each face relative
        to control node 1 (min face) or 2 (max face). They do not prescribe
        the reference displacements or loading.
        """
        from datetime import datetime
        if self.cfg.node_id_offset != 2:
            raise ValueError("BC generation requires two reserved node IDs: node_id_offset=2")
        pts = np.asarray(self.points_scaled, dtype=np.float64)
        nids = np.asarray(self.node_ids, dtype=np.int64).ravel()
        if pts.ndim != 2 or pts.shape[1] != 3 or len(nids) != len(pts):
            raise ValueError("BC input: expected N x 3 coordinates and matching node IDs")
        if len(pts) == 0 or not np.array_equal(nids, np.arange(len(nids)) + 3):
            raise ValueError("BC input: expected consecutively numbered mesh nodes from ID 3")

        low = pts.min(axis=0)
        high = pts.max(axis=0)
        lx = float(high[0] - low[0])
        if lx <= 0 or np.any(high <= low):
            raise ValueError("BC input: degenerate RVE box")
        tols = np.array([lx / 1_000_000, lx / 1_000_000, lx / 10_000_000])

        faces = {}
        for axis, letter in enumerate("XYZ"):
            faces[f"{letter}_m"] = nids[np.abs(pts[:, axis] - low[axis]) <= tols[axis]]
            faces[f"{letter}_p"] = nids[np.abs(pts[:, axis] - high[axis]) <= tols[axis]]
            if len(faces[f"{letter}_m"]) == 0 or len(faces[f"{letter}_p"]) == 0:
                raise ValueError(f"BC input: missing face nodes along {letter}")
            if np.intersect1d(faces[f"{letter}_m"], faces[f"{letter}_p"]).size:
                raise ValueError(f"BC input: overlapping {letter} faces")

        # Select nearest actual mesh node to each of the 8 ideal box corners,
        # using nodes on Z_m / Z_p as Mathematica does (not virtual controls).
        corners = {}
        for zside, zword in (("m", "Zm"), ("p", "Zp")):
            candidates = faces[f"Z_{zside}"]
            candidate_points = pts[candidates - 3]
            for yside, yword in (("m", "Ym"), ("p", "Yp")):
                for xside, xword in (("m", "Xm"), ("p", "Xp")):
                    target = np.array([
                        low[0] if xside == "m" else high[0],
                        low[1] if yside == "m" else high[1],
                        low[2] if zside == "m" else high[2],
                    ])
                    idx = int(np.argmin(np.linalg.norm(candidate_points - target, axis=1)))
                    corners[xword + yword + zword] = int(candidates[idx])

        os.makedirs(out_dir, exist_ok=True)
        timestamp = datetime.now().isoformat(timespec="seconds")

        with open(os.path.join(out_dir, "Node_Set_Def.dat"), "w", encoding="utf-8") as f:
            f.write("/com ***************************************\n")
            f.write("/com Node Set Definition\n")
            f.write(f"/com Generated on {timestamp} with python\n")
            f.write("/com *************************************** \n")
            for axis in "XYZ":
                for side in ("m", "p"):
                    name = f"{axis}_{side}"
                    f.write(f"/com **************** {name} Face **************** \n")
                    self._bc_cmblock(f, name, faces[name])
            f.write("/com **************** End Node Set **************** \n")

        counts = {}
        for axis, dof in (("X", "UX"), ("Y", "UY"), ("Z", "UZ")):
            with open(os.path.join(out_dir, f"CE_Def_{axis}.dat"), "w", encoding="utf-8") as f:
                f.write("/com ***************************************\n")
                f.write("/com CE Equation for non. periodic RVE \n")
                f.write(f"/com Generated on {timestamp} with python\n")
                f.write("/com *************************************** \n")
                counts[axis] = 0
                for side, control in (("m", 1), ("p", 2)):
                    f.write(f"/com **************** {axis}_{side} Face **************** \n")
                    for nid in faces[f"{axis}_{side}"]:
                        # Same two-command construction as CE_CP_Gen_1.nb:
                        # NEXT creates equation, HIGH adds second term to it.
                        f.write(f"CE, next, 0, {int(nid)}, {dof}, 1 \n")
                        f.write(f"CE, high, 0, {control}, {dof}, -1 \n")
                        counts[axis] += 1
                f.write("/com **************** End CE Equiation **************** \n")

        with open(os.path.join(out_dir, "Set_Def_fixity.dat"), "w", encoding="utf-8") as f:
            f.write("/com *************** Set Def ****************\n")
            f.write("/com Corner node Definition for Phase-Field RVEs\n")
            f.write(f"/com Generated on {timestamp} with python\n")
            f.write("/com *********************************\n")
            for name, nid in corners.items():
                self._bc_cmblock(f, name, np.array([nid], dtype=np.int64))

        # Preserve source behavior (all plane nodes, even unused mesh nodes)
        # but warn about any node not referenced by solid connectivity.
        if getattr(self, "conn_out", None) is not None:
            connected = np.unique(np.asarray(self.conn_out, dtype=np.int64).ravel())
            face_nodes = np.unique(np.concatenate(list(faces.values())))
            orphans = np.setdiff1d(face_nodes, connected, assume_unique=True)
            if orphans.size:
                print(f"WARNING: {orphans.size} BC face node(s) are unused by solid elements; "
                      f"IDs: {orphans[:12].tolist()}")

        print("RVE BC: " + ", ".join(f"CE_{axis}={n}" for axis, n in counts.items())
              + f"; total={sum(counts.values())}; files at {out_dir}")
        return {"face_node_ids": faces, "corner_node_ids": corners, "ce_counts": counts}

    def write_all(self, out_dir: str, *, make_bc: bool = False) -> Tuple[str, str, str]:
        """
        Convenience: write Node_Def.dat, Elem_Def.dat, Set_Def.dat in one shot.
        Returns the three file paths.
        """
        os.makedirs(out_dir, exist_ok=True)
        print("Writing Ansys .dat files…")
        node_path = os.path.join(out_dir, "Node_Def.dat")
        elem_path = os.path.join(out_dir, "Elem_Def.dat")
        set_path  = os.path.join(out_dir, "Set_Def.dat")

        self.write_node_def(node_path)
        self.write_elem_def(elem_path)
        self.write_set_def(set_path)

        if make_bc:
            # self._append_bc_reference_nodes(node_path)   # reference first two nodes in case of BC 
            self.write_rve_bc_definitions(os.path.join(out_dir, "BC_Shared"))

        return node_path, elem_path, set_path

    # ----------------------------
    # Cohesive
    # ----------------------------
    # tetra10 face tables (local indices)
    # meshio tetra10 (Abaqus C3D10) convention:
    # corners: 0,1,2,3
    # mids: 4(0-1),5(1-2),6(2-0),7(0-3),8(1-3),9(2-3)
    _TET10_FACE_CORNERS = np.array([
        [0, 1, 2],  # opposite corner 3
        [0, 1, 3],  # opposite 2
        [1, 2, 3],  # opposite 0
        [0, 2, 3],  # opposite 1
    ], dtype=np.int8)

    # mids ordered as edges (c0-c1), (c1-c2), (c2-c0)
    _TET10_FACE_MIDS = np.array([
        [4, 5, 6],
        [4, 8, 7],
        [5, 9, 8],
        [6, 9, 7],
    ], dtype=np.int8)

    @staticmethod
    def _sorted_grains_numeric(names):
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

    def _build_elem_to_grain(self, nelems: int) -> np.ndarray:
        """
        Map element index -> grain_id (int32).
        Grain ids are assigned in sorted grain-name order.
        """
        elem_to_grain = np.zeros(nelems, dtype=np.int32)
        gid = 1
        for gname in self._sorted_grains_numeric([k for k in self.grain_sets.keys() if str(k).lower() != "allelements"]):
            ids = self.grain_sets[gname]
            if isinstance(ids, (list, tuple)):
                ids = ids[0]
            eidx = np.asarray(ids, dtype=np.int64).ravel()
            if eidx.size:
                elem_to_grain[eidx] = gid
                gid += 1
        return elem_to_grain

    def find_interface_faces_tet10_hybrid(self):
        """
        Hybrid (fast) interface-face detection for tetra10:
        - originale filter: interface nodes = nodes touched by >=2 grains
        - Candidate faces: all 3 corner nodes are interface nodes
        - Exact match: sort 3 corner ids, sort keys, pair equal keys with different grains
        Returns arrays describing paired faces:
        e1,f1,g1,e2,f2,g2, faceA6, faceB6   (all 0-based element ids; face nodes in 1-based node ids)
        """
        if self.cell_type != "tetra10":
            raise RuntimeError("find_interface_faces_tet10_hybrid is implemented for tetra10 only (for now).")

        t_start = time.perf_counter()

        conn0 = np.asarray(self.cells, dtype=np.int64, order="C")      # 0-based (Ne,10)
        Ne = int(conn0.shape[0])
        
        elem_to_grain = self._build_elem_to_grain(Ne)                 # (Ne,)
        if not np.any(elem_to_grain):
            raise RuntimeError("elem_to_grain is empty; do you have tet grain sets?")
        
        # Original filter: node touched by >=2 grains
        # node_count[g] computed by marking nodes per grain (vectorized per grain)
        Nn = int(self.points.shape[0])
        node_grain_count = np.zeros(Nn, dtype=np.int16)
        
        # for each grain: unique nodes used -> add 1 to node_grain_count
        # (loop over grains is OK: grains << elements)
        for gname in self._sorted_grains_numeric([k for k in self.grain_sets.keys() if str(k).lower() != "allelements"]):
            ids = self.grain_sets[gname]
            if isinstance(ids, (list, tuple)):
                ids = ids[0]
            eidx = np.asarray(ids, dtype=np.int64).ravel()
            if eidx.size == 0:
                continue
            nodes_g = np.unique(conn0[eidx].ravel())
            node_grain_count[nodes_g] += 1

        is_iface_node = (node_grain_count >= 2)                       # boolean mask (Nn,)

        # build candidate faces
        # corners per face: (Ne,4,3)
        corners = conn0[:, self._TET10_FACE_CORNERS]                  # advanced indexing
        # candidate if all 3 corners are interface nodes
        cand = np.all(is_iface_node[corners], axis=2)                 # (Ne,4)

        # flatten candidates
        flat_face_mask = cand.reshape(-1)
        if not np.any(flat_face_mask):
            return None

        face_elem = np.repeat(np.arange(Ne, dtype=np.int32), 4)[flat_face_mask]
        face_id   = np.tile(np.arange(4, dtype=np.int8), Ne)[flat_face_mask]
        face_corners = corners.reshape(-1, 3)[flat_face_mask]         # (F,3) 0-based corner ids

        # exact pairing by sorted corner keys
        keys = np.sort(face_corners, axis=1)                          # (F,3)
        key_dtype = np.dtype([("a", keys.dtype), ("b", keys.dtype), ("c", keys.dtype)])
        kview = keys.view(key_dtype).reshape(-1)

        order = np.argsort(kview, kind="mergesort")
        k_sorted = kview[order]
        e_sorted = face_elem[order]
        f_sorted = face_id[order]

        # ====== D E B U G ======

        # DEBUG: detect runs of identical keys longer than 2 (non-manifold / duplicates)
        # count run lengths in k_sorted
        run_starts = np.r_[0, np.where(k_sorted[1:] != k_sorted[:-1])[0] + 1]
        run_ends   = np.r_[run_starts[1:], k_sorted.size]
        run_lens   = run_ends - run_starts

        good = np.where(run_lens == 2)[0]
        if good.size == 0:
            return None

        # ====== D E B U G ======
        mx = int(run_lens.max())
        if mx > 2:
            print("WARNING: found key run longer than 2. max run =", mx)
            # show one example run
            j = int(np.argmax(run_lens))
            a = int(run_starts[j]); b = int(run_ends[j])
            print("Example run len", run_lens[j], "elements:", e_sorted[a:b], "faces:", f_sorted[a:b])

        # ====== D E B U G ======
        a = run_starts[good]
        # first and second entry of each run
        i1 = a
        i2 = a + 1

        e1 = e_sorted[i1]
        f1 = f_sorted[i1]
        e2 = e_sorted[i2]
        f2 = f_sorted[i2]
        
        g1 = elem_to_grain[e1]
        g2 = elem_to_grain[e2]
        
        mask = (g1 != 0) & (g2 != 0) & (g1 != g2)
        e1, f1, g1, e2, f2, g2 = e1[mask], f1[mask], g1[mask], e2[mask], f2[mask], g2[mask]
        if e1.size == 0:
            return None

        # ====== D E B U G ======
        
#        same = (k_sorted[1:] == k_sorted[:-1])
#        idx = np.nonzero(same)[0]
#        if idx.size == 0:
#            return None
#
#        e1 = e_sorted[idx]
#        f1 = f_sorted[idx]
#        e2 = e_sorted[idx + 1]
#        f2 = f_sorted[idx + 1]
#        g1 = elem_to_grain[e1]
#        g2 = elem_to_grain[e2]
#
#        mask = (g1 != 0) & (g2 != 0) & (g1 != g2)
#        e1, f1, g1, e2, f2, g2 = e1[mask], f1[mask], g1[mask], e2[mask], f2[mask], g2[mask]
#        if e1.size == 0:
#            return None

        # canonicalize face 6-nodes for each side (1-based node ids, already includes node_id_offset later if you want)
        faceA6 = self._canonical_face6_tet10(conn0, e1, f1)
        faceB6 = self._canonical_face6_tet10(conn0, e2, f2)
#        faceA6 = self._face6_local_tet10(conn0, e1, f1)
#        faceB6 = self._face6_local_tet10(conn0, e2, f2)
        
        # convert to 1-based ids including cfg.node_id_offset (ANSYS-writing convention)
        faceA6 = faceA6 + 1 + self.cfg.node_id_offset
        faceB6 = faceB6 + 1 + self.cfg.node_id_offset

        print(f"Found", None if e1 is None else e1.size, "shared tetra10 interface faces in", time.perf_counter() - t_start, " s")
        
        return e1, f1, g1, e2, f2, g2, faceA6, faceB6

    def _canonical_face6_tet10(self, conn0: np.ndarray, e: np.ndarray, fid: np.ndarray) -> np.ndarray:
        """
        Return canonical face node list for tetra10:
        [c0,c1,c2, m(c0-c1), m(c1-c2), m(c2-c0)]
        where c0<c1<c2 are sorted global corner ids.
        Output is 0-based node ids.
        """
        corners_local = self._TET10_FACE_CORNERS[fid]   # (m,3)
        mids_local    = self._TET10_FACE_MIDS[fid]      # (m,3)
        
        corners = conn0[e[:, None], corners_local]      # (m,3)
        mids    = conn0[e[:, None], mids_local]         # (m,3)
        
        perm = np.argsort(corners, axis=1)
        c_sorted = np.take_along_axis(corners, perm, axis=1)  # (m,3)
        
        def sortpair(a, b):
            lo = np.minimum(a, b)
            hi = np.maximum(a, b)
            return np.stack([lo, hi], axis=1)  # (m,2)
        
        # original edges correspond to mids columns
        e01 = sortpair(corners[:, 0], corners[:, 1])
        e12 = sortpair(corners[:, 1], corners[:, 2])
        e20 = sortpair(corners[:, 2], corners[:, 0])
        edges = np.stack([e01, e12, e20], axis=1)  # (m,3,2)
        
        # canonical edges
        ec01 = sortpair(c_sorted[:, 0], c_sorted[:, 1])
        ec12 = sortpair(c_sorted[:, 1], c_sorted[:, 2])
        ec20 = sortpair(c_sorted[:, 2], c_sorted[:, 0])
        edges_c = np.stack([ec01, ec12, ec20], axis=1)  # (m,3,2)
        
        match = np.all(edges[:, :, None, :] == edges_c[:, None, :, :], axis=-1)
        idx_orig = np.argmax(match, axis=1)  # (m,3)
        
        mids_c = mids[np.arange(mids.shape[0])[:, None], idx_orig]  # (m,3)
        
        return np.concatenate([c_sorted, mids_c], axis=1)           # (m,6)

    def _face6_local_tet10(self, conn0: np.ndarray, e: np.ndarray, fid: np.ndarray) -> np.ndarray:
        """
        Element-lokale TRI6 Face-Knoten:
        [c0,c1,c2, m(c0-c1), m(c1-c2), m(c2-c0)]
        ohne globales Sortieren.
        Output 0-based node ids.
        """
        corners_local = self._TET10_FACE_CORNERS[fid]
        mids_local    = self._TET10_FACE_MIDS[fid]
        corners = conn0[e[:, None], corners_local]
        mids    = conn0[e[:, None], mids_local]
        return np.concatenate([corners, mids], axis=1)

    def build_interface_split_tet10(self):
        """
        Build separated mesh + interface element connectivities for tetra10.
        
        Returns:
        points_sep_scaled: (Nnew,3) float
        conn_sep_out:      (Ne,10) int64  (ANSYS-ready: 1-based + node_id_offset)
        grain_sets_sep:    dict (unchanged element indices)
        point_sets_sep:    dict (initially same as original; we can extend later)
        interface_conn:    (Niface,16) int64 (ANSYS-ready node ids: 1-based + node_id_offset)
        """
        print("Making cohesive zone elements…")
        if self.cell_type != "tetra10":
            raise RuntimeError(f"build_interface_split_tet10 supports only tetra10, got '{self.cell_type}'.")

        res = self.find_interface_faces_tet10_hybrid()
        if res is None:
            # No interface faces: return original as "sep"
            return (self.points_scaled.copy(),
                    self.conn_out.copy(),
                    self.grain_sets,
                    self.point_sets,
                    np.zeros((0, 16), dtype=np.int64))
        
        e1, f1, g1, e2, f2, g2, faceA6, faceB6 = res
        # faceA6/faceB6 are ANSYS-ready node ids (1-based + cfg.node_id_offset)
        
        t_start = time.perf_counter()

        faceA0 = faceA6 - 1 - self.cfg.node_id_offset
        faceB0 = faceB6 - 1 - self.cfg.node_id_offset
        if not np.array_equal(faceA0, faceB0):
            raise ValueError("Paired Tet10 faces have different original nodes.")

        nold = len(self.points_scaled)
        seen = np.zeros(nold, dtype=bool)
        remap = np.arange(nold, dtype=np.int64)
        conn_sep = self.conn_out.copy()
        copies = []
        next_id = nold
        names = [k for k in self.grain_sets if k.lower() != "allelements"]
        offset = 1 + self.cfg.node_id_offset

        # Give each grain its own copy of every node shared with another grain.
        for name in self._sorted_grains_numeric(names):
            elems = self.grain_sets[name]
            if isinstance(elems, (list, tuple)):
                elems = elems[0]

            cells = self.cells[elems]
            nodes = np.unique(cells)
            shared = nodes[seen[nodes]]

            remap[nodes] = nodes
            remap[shared] = np.arange(next_id, next_id + shared.size)
            conn_sep[elems] = remap[cells] + offset

            seen[nodes] = True
            copies.append(shared)
            next_id += shared.size

        orig_nodes_for_dup = np.concatenate(copies)
        new_ids0 = np.arange(nold, next_id, dtype=np.int64)
        points_sep = np.vstack((
            self.points_scaled,
            self.points_scaled[orig_nodes_for_dup],
        ))

        # Preserve the original face ordering and take each new node ID
        # directly from the final connectivity of its owning solid tet.
        def remapped_face(elements, original_face):
            original_tets = self.conn_out[elements]
            local = (
                original_face[:, :, None] == original_tets[:, None, :]
            ).argmax(axis=2)
            return np.take_along_axis(conn_sep[elements], local, axis=1)

        faceA6_sep = remapped_face(e1, faceA6)
        faceB6_sep = remapped_face(e2, faceB6)

        # Bottom (A-side)
        I = faceA6_sep[:, 0]
        J = faceA6_sep[:, 1]
        K = faceA6_sep[:, 2]
        L = faceA6_sep[:, 2]

        Q = faceA6_sep[:, 3]
        R = faceA6_sep[:, 4]
        S = faceA6_sep[:, 5]
        T = faceA6_sep[:, 5]

        # Top (B-side)
        M = faceB6_sep[:, 0]
        N = faceB6_sep[:, 1]
        O = faceB6_sep[:, 2]
        P = faceB6_sep[:, 2]    
        
        U = faceB6_sep[:, 3]
        V = faceB6_sep[:, 4]
        W = faceB6_sep[:, 5]
        X = faceB6_sep[:, 5]

        interface_conn = np.column_stack([I,J,K,L, M,N,O,P, Q,R,S,T, U,V,W,X]).astype(np.int64)

        # sanity check for first few
        if interface_conn.shape[0] > 0:
            n = interface_conn[:10]
            assert np.all(n[:,2] == n[:,3])  # K=L
            assert np.all(n[:,10] == n[:,11]) # K=S
            assert np.all(n[:,6] == n[:,7])  # O=P
            assert np.all(n[:,14] == n[:,15]) # O=W
            assert np.all(np.sort(faceA0[:,:3],axis=1) == np.sort(faceB0[:,:3],axis=1))
        
        # Build point_sets for sep mesh: if an original node is in a set and got duplicated,
        # add its duplicate to the same set. point_sets are 0-based indices.
        point_sets_sep = {}
        if self.point_sets:
            # orig_nodes_for_dup: (Ndup,) original 0-based node ids
            # new_ids0:           (Ndup,) new 0-based node ids (Nold..)
            orig_to_new = dict(zip(orig_nodes_for_dup.tolist(), new_ids0.tolist()))
            for name, nidx in self.point_sets.items():
                base0 = np.asarray(nidx, dtype=np.int64).ravel()
                if base0.size == 0:
                    point_sets_sep[name] = base0.astype(np.int64, copy=False)
                    continue
                # duplicates belonging to nodes in this set
                mask = np.isin(orig_nodes_for_dup, base0)
                add0 = new_ids0[mask]
                if add0.size:
                    point_sets_sep[name] = np.unique(np.concatenate([base0, add0.astype(np.int64, copy=False)]))
                else:
                    point_sets_sep[name] = base0.astype(np.int64, copy=False)
        else:
            point_sets_sep = self.point_sets

        print(f"   [TIMER] Cohesive zone elements created in {time.perf_counter() - t_start:.3f} s")
        
        return points_sep, conn_sep, self.grain_sets, point_sets_sep, interface_conn


    def _write_interface_sep_def_eblock(self, path: str, interface_conn: np.ndarray, interface_et_id: int, interface_et: str, base_eid: int) -> None:
        """
        Write Interface_Sep_Def.dat in SPS-like APDL EBLOCK format.
        
        Parameters
        ----------
        path : str
           Output filename
        interface_conn : (Niface,16) int64
           ANSYS-ready node ids (1-based + node_id_offset) in INTER204 order:
           I J K L  M N O P  Q R S T  U V W X
        interface_et_id : int
           ET/MAT/TYPE id to use for interface elements
        interface_et : str
           Usually "INTER204" for tetra10
        base_eid : int
           First interface element id
        """ 
        if interface_et != "INTER204":
            raise RuntimeError(f"EBLOCK writer currently implemented for INTER204 only, got '{interface_et}'.")
        
        if interface_conn.ndim != 2 or interface_conn.shape[1] != 16:
            raise RuntimeError(f"INTER204 requires interface_conn shape (N,16), got {interface_conn.shape}")

        def _blank9(fh, val: int) -> None:
            s = str(int(val))
            fh.write(" " * (9 - len(s)))
            fh.write(s)

        t_write_start = time.perf_counter()
        with open(path, "w", buffering=16 * 1024 * 1024) as f:
            # header
            f.write(f"ET,{interface_et_id},{interface_et}\n")
            f.write(f"Mat,{interface_et_id}\n")
            f.write(f"Type,{interface_et_id}\n")
            f.write(f"KEYO,{interface_et_id},2,0\n")
            f.write("Eblock,10,,,1\n")
            f.write("(19i9)\n")

            for i in range(interface_conn.shape[0]):
                eid = base_eid + i
                nodes = interface_conn[i]  # 16 node ids already ANSYS-ready
                
                # first EBLOCK line:
                # eid, sec, real, mat, esys, then first 10 node ids
                _blank9(f, eid)
                _blank9(f, interface_et_id)  # sec
                _blank9(f, interface_et_id)  # real
                _blank9(f, interface_et_id)  # mat
                _blank9(f, 0)                # esys

                for j in range(10):
                    _blank9(f, int(nodes[j]))
                f.write("\n")

                # second EBLOCK line:
                # five zeros, then remaining 6 node ids
                for _ in range(5):
                    _blank9(f, 0)
                for j in range(10, 16):
                    _blank9(f, int(nodes[j]))
                f.write("\n")
                
            f.write("-1\n")
        
    def write_interface_sep_files(self, out_dir: str, *, make_bc: bool = False) -> None:
        """
        Writes:
        Node_Sep_Def.dat, Elem_Sep_Def.dat, Set_Sep_Def.dat, Interface_Sep_Def.dat
        Reuses existing writers for sep nodes/solids via from_sep_arrays.
        """
        os.makedirs(out_dir, exist_ok=True)

        # generic writer, here add cell type
        if self.cell_type == "tetra10":
            points_sep, conn_sep, grain_sets_sep, point_sets_sep, interface_conn = \
                self.build_interface_split_tet10()
        elif self.cell_type == "tetra":
            raise RuntimeError(
                "Interface/cohesive generation is not supported for linear tetra "
                "(Abaqus C3D4 / ANSYS SOLID285). "
                "Please use tetra10 (C3D10 / SOLID187) instead.")
        else:
            raise RuntimeError(
                f"Interface generation not implemented for cell_type='{self.cell_type}'.")

        ctx_sep = AnsysExportContext.from_sep_arrays(
            points_scaled=points_sep,
            conn_out=conn_sep,
            grain_sets=grain_sets_sep,
            point_sets=point_sets_sep,
            cfg=self.cfg,
            ansys_element_type=self.ansys_element_type,
            cell_type=self.cell_type,
        )

        print("Writing Ansys .dat files…")
        ctx_sep.write_node_def(os.path.join(out_dir, "Node_Sep_Def.dat"))
        ctx_sep.write_elem_def(os.path.join(out_dir, "Elem_Sep_Def.dat"))
        ctx_sep.write_set_def(os.path.join(out_dir, "Set_Sep_Def.dat"))
        
        # Interface elements, nodes already ANSYS-ready
        int_path = os.path.join(out_dir, "Interface_Sep_Def.dat")
        
        try:
            interface_et = INTERFACE_ET_MAP[self.cell_type]
        except KeyError:
            raise RuntimeError(f"No interface element type mapping for cell_type='{self.cell_type}'")

        # assign interface mat id
        n_grains = sum(1 for k in self.grain_sets.keys() if str(k).strip().upper() != "ALLELEMENTS")
        interface_et_id = n_grains + 1

        t_write_start = time.perf_counter()
        if interface_et == "INTER204" and interface_conn.shape[1] != 16:
            raise RuntimeError(f"INTER204 requires 16 nodes per element (including repeats for degenerate wedge), "
                               f"but interface_conn has shape {interface_conn.shape}.")

        # Interface elements: write EN/EMORE style
        # with open(int_path, "w", buffering=16 * 1024 * 1024) as f:
        #    f.write(f"ET,{interface_et_id},{interface_et}\n")
        #    f.write(f"MAT,{interface_et_id}\n")
        #    f.write(f"TYPE,{interface_et_id}\n")
        #
        #    base_eid = int(ctx_sep.conn_out.shape[0]) + 1 + self.cfg.elem_id_offset
        #    for i in range(interface_conn.shape[0]):
        #        eid = base_eid + i
        #        nodes = interface_conn[i]
        #        f.write("EN," + str(int(eid)) + "," + ",".join(map(str, nodes[:8].tolist())) + "\n")
        #        rem = nodes[8:]
        #        if rem.size:
        #            f.write("EMORE," + ",".join(map(str, rem.tolist())) + "\n")

        # Interface elements: write EBLOCK style
        base_eid = int(ctx_sep.conn_out.shape[0]) + 1 + self.cfg.elem_id_offset

        self._write_interface_sep_def_eblock(
            path=int_path,
            interface_conn=interface_conn,
            interface_et_id=interface_et_id,
            interface_et=interface_et,
            base_eid=base_eid,
        )

        print(f"   [TIMER] Wrote: {int_path}: {time.perf_counter() - t_write_start:.3f} s")

        if make_bc:
            # ctx_sep._append_bc_reference_nodes(os.path.join(out_dir, "Node_Sep_Def.dat"))
            ctx_sep.write_rve_bc_definitions(os.path.join(out_dir, "BC_Shared"))
