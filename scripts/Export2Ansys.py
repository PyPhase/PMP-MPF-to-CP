#!/usr/bin/env python3
import sys
import os
import argparse
import time

import numpy as np
import meshio
import helper
from mesh_class import MicrostructureMesh

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Converts Abaqus .inp → Ansys format")
    ap.add_argument("input", help="Input file .inp")
    ap.add_argument("--make-interface", action="store_true",
                    help="Generate cohesive zone elements (duplicate interface nodes and modify connectivity)")
    ap.add_argument("--make-bc", action="store_true",
                    help="Write non-periodic RVE constraints, reserve node IDs 1 and 2")
    ap.add_argument("--validate-mesh", action="store_true", help="Validates mesh (can be time consuming, use for debugging only)")
    ap.add_argument("--min-grain-elems", type=int, default=0,
                    help="Merge grains with <= this many tetra elements into the neighboring grain with the largest shared interface. 0 disables cleanup.")
    
    args = ap.parse_args()
    
    infile = args.input
    base, ext = os.path.splitext(infile)

    t_start = time.perf_counter()

    if ext.lower() != ".inp":
        print("Error: input must end in .inp", file=sys.stderr)
        sys.exit(1)

    # read abaqus .inp file in the mesh class
    mesh = MicrostructureMesh.from_abaqus_inp(infile)

    # validate mesh
    if args.validate_mesh:
        mesh.validate()

    # Ignore imported Abaqus node sets and rebuild RVE boundary node sets from geometry
    # mesh.point_sets = {}
    # mesh.build_point_sets_rve_faces()

    # Use imported Abaqus RVE boundary node sets as membership information,
    # flatten those nodes onto clean axis-aligned planes, then rebuild geometric face sets.
    mesh.flatten_rve_boundary_nsets(round_decimals=2)
    print(mesh.summary())

    if not mesh.has_grain_elsets:
        raise RuntimeError(
            "INP has no grain ELSETs (mesh.has_grain_elsets=False). "
            "Cannot write ANSYS grain-based Elem_Def/Set_Def like SPS."
        )

    # optionally merge very small grains before ANSYS export / cohesive generation
    if args.min_grain_elems > 0:
        removed, removed_grains, merge_map = mesh.clean_small_grains(args.min_grain_elems)
        print(f"Removed {removed} small grain(s).")
        if merge_map:
            for g, target in merge_map.items():
                print(f"   {g}  ->  {target}")

    # compute internal triple-junction statistics on the cleaned mesh
    mesh.compute_triple_junction_statistics(
            stats_path="triple_lines_stats.dat",
            point_set_name="TRIPLE_JUNCTION_NODES")
        
    # print("tet elset names:", list(mesh.tet_cell_sets.keys()))

    # write ansys
    from helper import AnsysConfig, AnsysExportContext

    # config file
    cfg = AnsysConfig(
        coord_scale=0.001,
        node_id_offset=2 if args.make_bc else 0,
        elem_id_offset=0,
        use_sps_face_names=True
    )

    # create ansys context
    ctx = AnsysExportContext.from_mesh(mesh, cfg)
    assert ctx.elem_ids[0] == 1 + cfg.elem_id_offset, "Element ID scheme unexpected (should start at 1+offset)"
    assert int(ctx.node_ids[0]) == 1 + cfg.node_id_offset, "Node ID scheme unexpected (should start at 1+offset)"

    # direct write to ansys
    out_dir = "."
    ctx.write_all(out_dir, make_bc=args.make_bc and not args.make_interface)

    if args.make_interface:
        if ctx.cell_type != "tetra10":
            raise RuntimeError("Cohesive interface generation currently implemented only for tetra10 meshes."
        )
        # res = ctx.find_interface_faces_tet10_hybrid()
        # print(None if res is None else res[0].size, "interface faces (paired)")

        # build sep mesh and interface connectivity
        # points_sep, conn_sep, grain_sets_sep, point_sets_sep, interface_conn = ctx.build_interface_split_tet10()
        
        # reuse your existing writers on the sep mesh
        # ctx_sep = AnsysExportContext.from_sep_arrays(
        #    points_scaled=points_sep,
        #    conn_out=conn_sep,
        #    grain_sets=grain_sets_sep,
        #    point_sets=point_sets_sep,
        #    cfg=ctx.cfg,
        #    ansys_element_type=ctx.ansys_element_type,
        #    cell_type=ctx.cell_type,
        #)

        # create and write cohezive zone elements
        ctx.write_interface_sep_files(".", make_bc=args.make_bc)

    print(f"[TIMER] Total time: {time.perf_counter() - t_start:.3f} s")
