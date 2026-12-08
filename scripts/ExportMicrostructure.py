#!/usr/bin/env python3
import sys
import os
import argparse
import time

import numpy as np
import meshio
import vtk
import helper
from mesh_class import MicrostructureMesh

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Converts OpenPhase as .vts or .vtk → dream3d format")
    ap.add_argument("input", help="Input file (.vts or .vtk)")
    ap.add_argument(
        "--trim",
        action="store_true",
        help="Trim the mesh by removing the Grain_0-aligned boundary surface (both HEX and TET)."
    )
    ap.add_argument(
        "--nprocs", type=int, default=1,
        help=("Worker processes for parallel writing tet mesh. Default is single core. Is active only in combination with --write-tet option")
    )
    ap.add_argument(
        "--write-chunk", type=int, default=3_000_000,
        help=("Tets per formatted write part for the fast, parallel writer. "
              "Use 1–2M on slow disks; 3–5M on NVMe; 6–8M if RAM is abundant.")
    )
    ap.add_argument("--write-tet", action="store_true", help="Enable writing tet mesh (can be time consuming)")
    ap.add_argument("--validate-mesh", action="store_true", help="Validates mesh (can be time consuming, use for debugging only)")
    args = ap.parse_args()

    infile = args.input
    base, ext = os.path.splitext(infile)

    t1 = time.time()

    if ext.lower() == ".vts":
        vtk_file = f"{base}.vtk"
        helper.vts2vtk_hex(infile, vtk_file)
    elif ext.lower() == ".vtk":
        vtk_file = infile
    else:
        print("Error: input must end in .vts or .vtk", file=sys.stderr)
        sys.exit(1)

    # trim grain 0
    if args.trim:
        print("[Trim] Clipping mesh using VTK clip filter...")

        # Read mesh and determine the trim position
        mesh_full = MicrostructureMesh.read(vtk_file)
        result = mesh_full.get_trim_plane()

        if result is None:
            raise RuntimeError(f"[ERROR] The trim position or direction was not determined.")

        normal, cutoff = result

        # Free memory
        del mesh_full

        import gc
        gc.collect()
        
        # Write temporary clipped VTK
        tmpfile = base + "_clipped.vtk"
        helper.trim_vtk(vtk_file, tmpfile, normal, cutoff)

    # read .vtk file and create the mesh class
    if args.trim:
        mesh = MicrostructureMesh.read(tmpfile)
        os.remove(tmpfile)
    else:
        mesh = MicrostructureMesh.read(vtk_file)

    # validate mesh
    if args.validate_mesh:
        mesh.validate() # validate mesh for test runs only, - it is slowly for big meshes
    print(mesh.summary())
    
    # create tet mesh using the vtk filter
    mesh.tetrahedralize_from_hex_inplace()

    # identify grains for tet and hex meshes
    mesh.assign_grains_from_phasefield()
    print(mesh.summary())

    # node sets for RVE facets
    mesh.build_point_sets_rve_faces()
    
    # writing abaqus .inp for hex mesh
    mesh.write_abaqus_inp_sequential(f"{base}_hex.inp")          # write hex file

    # generate dream.3d, it drops hex mesh to reduce RAM
    # do not write hex mesh after generate_dream3d()
    mesh.generate_dream3d()

    # write tet file
    if args.write_tet:
        # tet mesh has 5x more elements, therefore it is reasonable to write it in parallel
        mesh.write_abaqus_inp_parallel(f"{base}_tet.inp", "tet", nprocs=args.nprocs, write_chunk=args.write_chunk)

    print(f"\033[92m[TIMER] The script ran successfully! Total time taken: {time.time() - t1:.3f} s\033[0m")
