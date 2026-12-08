# PyPhase-workflow

Automated conversion of OpenPhase microstructures into grain-resolved finite-element meshes for Abaqus and Ansys, with optional cohesive elements along grain boundaries.

**Establishing process-microstructure-property relationships digitally, with application to additively-manufactured materials**

This repository is part of **PyPhase**, a Python-based environment for integrated computational microstructure modelling. 
It develops an automated, modular workflow that connects **multi-phase-field (MPF)** simulations with **crystal-plasticity finite-element 
modelling (CPFEM)** and optional **cohesive-zone modelling (CZM)**.

Microstructure is the link between how a material is processed and how it performs. 
Yet this link is often represented by simplified descriptors or disconnected simulation tools. 
Our aim is to retain the morphology, topology, and grain-boundary structure of **process-generated microstructures** 
when transferring them into mechanical analysis, enabling more physically informed process–microstructure–property studies.


## Overview

PyPhase-workflow provides the transfer between multi-phase-field microstructure simulations and subsequent mechanical analysis. Starting from an OpenPhase `.vts` or `.vtk` file, it extracts grain boundaries, uses XtalMesh to smooth the surfaces and generate a boundary-conforming tetrahedral mesh, and exports Ansys-compatible mesh definitions.

**Processing conditions → MPF simulation → RVE reconstruction and meshing → CPFEM/CZM → Mechanical response**

The workflow brings together:

- **OpenPhase** for multiphase-field microstructure evolution.
- **Python-based data transfer** for grain identification, geometry processing, and preparation of representative volume elements (RVEs).
- **DREAM.3D-compatible representations and XtalMesh** for grain-boundary smoothing and conformal tetrahedral meshing.
- **Ansys** for crystal-plasticity analysis, with optional cohesive-zone interfaces for grain-boundary-sensitive mechanics.

The central idea is to make the transfer between physical models reproducible and extensible, without replacing the underlying simulation engines.

![Overview of the microstructure-to-finite-element workflow](scheme.png)

The automated workflow has three preprocessing stages and an optional mechanical analysis:

| Stage | Program | Main result |
|---|---|---|
| Microstructure conversion | `scripts/ExportMicrostructure.py` | Grain-resolved hexahedral reference mesh and four DREAM.3D-compatible surface files |
| Surface smoothing and remeshing | XtalMesh, called by `run_xtalmesh.sh` | Boundary-conforming Abaqus tetrahedral mesh |
| Ansys export | `scripts/Export2Ansys.py` | Solid mesh definitions, grain and boundary sets, triple-junction statistics, and optional cohesive-interface and RVE BC definitions |
| Mechanical analysis (optional) | Ansys MAPDL, called by `demo/ANSYS/Run_Ansys.sh` | X- and Z-tension displacement and reaction-force histories |

`run_voxel.sh` runs the preprocessing stages and launches MAPDL when available, reports workflow progress and elapsed times in the terminal, and saves detailed processing output in stage-specific nohup-files. The Python drivers share the `MicrostructureMesh` class and helper routines to avoid unnecessary intermediate mesh files.

The supplied tension examples include material properties, grain orientations, loading and solver settings. OpenPhase supplies the initial microstructure.



## Requirements and setup

Preprocessing requires Linux, Bash, Python 3 with NumPy, meshio and VTK, and Podman with the `jonathanhestroffer/xtalmesh` image. Only the optional tension analyses require a licensed Ansys Mechanical APDL installation.

## Quick start

From the project root, create a working directory, copy one example into it, and launch the workflow:

```bash
mkdir -p TEST
cp demo/PhaseField_110x110.vts TEST/
./run_voxel.sh
```

Alternatively, use `demo/PhaseField_150x150.vts`. Run each example in a fresh `TEST/` directory. Note **demo/PhaseField_150x150.vts input requires Git LFS.** If you have already cloned the repository, install Git LFS and run `git lfs pull` from the repository root.

The input should represent an axis-aligned rectangular voxel/hexahedral RVE and contain the nodal scalar array `PhaseFields` used for grain identification. The automated launcher searches `TEST/` for `PhaseField_*.vts` or `PhaseField_*.vtk`, accepts one file or a same-base-name pair (preferring `.vtk`), and stops if neither is found, if more than one of either format is found, or if the two base names differ.

The launcher reports the elapsed time for each stage and the total runtime. It locates the project root from its own path.

The example names `110x110` and `150x150` denote the cross-section sizes of the directional grain growth (DGG) domains. Their reference results are provided in [demo/references/TEST_110x110/](demo/references/TEST_110x110/) and [demo/references/TEST_150x150/](demo/references/TEST_150x150/), respectively. The resulting remeshed quadratic tetrahedral meshes contain approximately 120 k and 194 k nodes (k = thousand), respectively. These counts refer to the meshes imported from XtalMesh, before additional grain-boundary nodes are duplicated for cohesive interfaces.

Compare generated meshes and grain sets with the corresponding example in `demo/references/`. After a solve, compare the four displacement and reaction-force histories at matching load factors with `demo/ANSYS/Reference/TEST_110x110/` or `demo/ANSYS/Reference/TEST_150x150/`.

## Repository layout

| Path | Purpose |
|---|---|
| `run_voxel.sh`, `run_xtalmesh.sh` | Host launcher and container wrapper |
| `scheme.png` | Workflow overview figure in the repository root |
| `demo/PhaseField_110x110.vts`, `demo/PhaseField_150x150.vts` | Example OpenPhase inputs |
| `scripts/` | Python drivers, mesh class and export helpers |
| `demo/ANSYS/Ansys_Input_Files/` | X- and Z-tension input decks and fibre-texture generator |
| `demo/ANSYS/Run_Ansys.sh` | MAPDL launcher |
| `demo/ANSYS/Reference/` | Reference displacement and reaction-force histories |
| `demo/references/TEST_110x110/`, `demo/references/TEST_150x150/` | Preprocessing reference outputs for the two examples |
| `TEST/` | User-created working directory for one run |

## Optional Ansys tension analyses

Step 4 runs two independent static analyses with Ansys Mechanical APDL. Each ramps the nominal tensile stress to 400 MPa along X or Z using cubic-elastic grains, cohesive grain boundaries and planar face constraints. The supplied decks require the exported cohesive mesh and its matching boundary conditions.

The synthetic orientations represent an axially symmetric ⟨001⟩ fibre texture with the fibre axis parallel to the build direction (global Z) and a half-width at half maximum of 14°. The APDL texture generator uses a fixed random seed and assigns one local coordinate system per grain. All grains share the cubic elastic constants, evaluated in their respective local axes.

The launcher searches for `ansys241` on `PATH` and then checks `/ansys_inc/v241/ansys/bin/ansys241`.

After step 4, the workflow prints `Ansys completed`, `Ansys skipped` or `Ansys failed`, followed by the timing summary. If MAPDL is unavailable, the prepared inputs remain available for a later run.

The run directory is `TEST/dream3d_output/Ansys/Ansys_RUN/`.

| File in `Ansys_RUN/` | Contents |
|---|---|
| `RVE_X_output.txt`, `RVE_Z_output.txt` | MAPDL output for each load direction |
| `D_X.test`, `D_Z.test` | Reference-node displacement histories (mm) |
| `FR_X.test`, `FR_Z.test` | Reference-node reaction-force histories (N) |

## Output files

### Conversion and XtalMesh

| Location relative to `TEST/` | Contents |
|---|---|
| `PhaseField_*.vtk` | Converted legacy VTK input when starting from `.vts` |
| `PhaseField_*_hex.inp` | Grain-resolved hexahedral Abaqus reference mesh |
| `dream3d_output/nodes.txt` | Surface-node coordinates |
| `dream3d_output/nodetype.txt` | Surface-node classifications |
| `dream3d_output/triangles.txt` | Surface-triangle connectivity |
| `dream3d_output/facelabels.txt` | Grain labels associated with surface triangles |
| `dream3d_output/XtalMesh.inp` | Remeshed Abaqus input used by the Ansys exporter |
| `dream3d_output/XtalMesh.vtk` | Mesh for visualization |
| `dream3d_output/Whole.stl` | Surface geometry produced by XtalMesh |

The temporary tetrahedralization used for surface extraction is not the final mechanics mesh. XtalMesh generates a new volume mesh after smoothing. An additional unsmoothed tetrahedral Abaqus mesh can be written with `--write-tet`. The default launcher does not request it.

### Ansys

Ansys files are written into `TEST/dream3d_output/Ansys/`.

| File | Purpose |
|---|---|
| `Node_Def.dat` | Nodes of the shared-node solid mesh |
| `Elem_Def.dat` | Solid-element definitions |
| `Set_Def.dat` | Grain and node-set definitions |
| `Node_Sep_Def.dat` | Nodes of the mesh with split grain interfaces |
| `Elem_Sep_Def.dat` | Updated solid-element definitions for the split mesh |
| `Set_Sep_Def.dat` | Sets corresponding to the split mesh |
| `Interface_Sep_Def.dat` | Cohesive-interface element definitions |
| `triple_lines_stats.dat` | Internal triple-junction statistics |

Use the ordinary `Node_Def`/`Elem_Def`/`Set_Def` family for a shared-node solid mesh. For cohesive modelling, use the corresponding `_Sep_Def` family together with `Interface_Sep_Def.dat`. Do not mix the ordinary and separated solid-mesh definitions.

The cohesive branch currently supports quadratic tetrahedral meshes (`tetra10`, Abaqus `C3D10`), exported as Ansys `SOLID187` solids with `INTER204` interfaces. The supplied tension decks add the material definitions, loading and solver settings.

### Boundary-condition definitions (optional)

When `--make-bc` is supplied, the exporter also writes non-periodic RVE constraint-equation files for the **selected mesh variant only**  into `BC_Shared/`. 

| File in the selected BC directory | Purpose |
|---|---|
| `CE_Def_X.dat` | Normal-displacement constraints for XMIN and XMAX (`UX`) |
| `CE_Def_Y.dat` | Normal-displacement constraints for YMIN and YMAX (`UY`) |
| `CE_Def_Z.dat` | Normal-displacement constraints for ZMIN and ZMAX (`UZ`) |
| `Node_Set_Def.dat` | Six geometric face components (`X_m`, `X_p`, `Y_m`, `Y_p`, `Z_m`, `Z_p`) |
| `Set_Def_fixity.dat` | Eight named RVE corner-node components |

With `--make-bc`, mesh numbering starts at 3. The supplied tension decks create reference nodes 1 and 2 for the negative and positive faces, respectively. Each constraint ties a face node to its reference node in the face-normal displacement component. These are planar, non-periodic face constraints.

**Coordinate units:** `Export2Ansys.py` currently multiplies coordinates by `0.001`. For example, this converts micrometres to millimetres when the input coordinates are in micrometres. Check and, if necessary, change `coord_scale` in the driver to match your model's consistent unit system. Triple-junction statistics are computed before this export scaling and refer to the input mesh units.

## Workflow settings

| Setting | Supplied value | Where to change it |
|---|---|---|
| Working directory | `TEST/` | `run_voxel.sh` and the container working path in `run_xtalmesh.sh` |
| Grain-0 trimming | Enabled: `--trim` | `run_voxel.sh` |
| Container CPU limit | `--cpus=16` | `run_voxel.sh` |
| Smoothing parameter | `--lamda 0.5` | `run_xtalmesh.sh` |
| Small-grain cleanup | `--min-grain-elems 10` | `run_voxel.sh` |
| Cohesive interfaces | Enabled: `--make-interface` | `run_voxel.sh` |
| RVE BC files | Enabled: `--make-bc` | `scripts/Export2Ansys.py` invocation in `run_voxel.sh` |
| Ansys coordinate scaling | `coord_scale=0.001` | `scripts/Export2Ansys.py` |

Small-grain cleanup merges grains with 10 or fewer tetrahedra into a neighbouring grain selected by the largest shared interface. It changes grain assignments without remeshing. Use `--min-grain-elems 0` to disable this step.

## Grain assignment and mesh export

Each temporary tetrahedron is assigned to the grain represented at the largest number of its vertices. The resulting labels define the grain-boundary surfaces for XtalMesh. After smoothing, XtalMesh generates the quadratic tetrahedral volume mesh. For cohesive export, tetrahedra within each grain share their interface nodes, and cohesive elements connect the two sides of each grain boundary.

To repeat the export from an existing mesh, run the following from the repository root:

```bash
project_dir="$PWD"
cd TEST/dream3d_output/Ansys
python3 "$project_dir/scripts/Export2Ansys.py" ../XtalMesh.inp --make-interface --make-bc --min-grain-elems 10
```

For a shared-node mesh, omit `--make-interface`. The supplied tension decks require cohesive elements. In either mode, use boundary conditions and mesh files from the same export. Use a fresh output directory when changing modes.

The conversion driver supports `--write-tet` for inspecting the unsmoothed tetrahedra. Use `--help` on either Python driver for the full option list. For inputs without the Grain-0 boundary used by the examples, remove `--trim` from the launcher.

## Troubleshooting

An automated run produces a separate log file for each processing step. These files contain the detailed program output and help identify the stage responsible if the workflow stops:

| Stage | Log relative to `TEST/` |
|---|---|
| OpenPhase conversion | `nohup.out.ExportMicrostructure` |
| Smoothing | `dream3d_output/nohup.out.SMOOTHER` |
| Meshing | `dream3d_output/nohup.out.MESHER` |
| Ansys export | `dream3d_output/Ansys/nohup.out.ANSYS` |

A preprocessing failure stops the workflow at the affected stage. For step 4, inspect `RVE_X_output.txt` and `RVE_Z_output.txt` in `Ansys_RUN/` for the attempted cases. Rerunning can overwrite previous outputs and logs.

## Research application

The accompanying study demonstrates the workflow for **IN718**, using directionally grown microstructures 
to examine creep response and a moving-heat-source example to investigate anisotropic tensile behaviour. 
These examples show why the details of microstructural evolution matter when predicting material properties.

This repository focuses on the **MPF-to-mechanics connection** within the broader PyPhase effort. 
It is intended as a foundation for further process-aware, microstructure-resolved materials modelling and design.

## Reference

The methodology is described in the accompanying manuscript:

V. Kindrachuk, K. Kianinejad, C. Haftaoglu, and R. Darvishi Kamachali, 
*A Process–Microstructure–Property Workflow Combining Phase-Field Simulation and Crystal Plasticity Modelling with Demonstration for Creep Prediction.*

Publication details and the corresponding repository release identifier will be added when available. This README documents practical use of the transfer workflow. The manuscript describes the scientific models and applications.

The workflow uses or interfaces with:

- [OpenPhase](https://git.bam.de/NumericalTools52/openphase)
- [XtalMesh](https://github.com/jonathanhestroffer/XtalMesh), including its smoothing and tetrahedral-meshing workflow
- [DREAM.3D surface-file conventions](https://dream3d.bluequartz.net/Help/2_Tutorials/SurfaceMeshing/)
- [VTK](https://vtk.org/), [meshio](https://github.com/nschloe/meshio), and [NumPy](https://numpy.org/)

Please acknowledge the relevant upstream software and publications when using the workflow in research.

## License

A license for this repository has not yet been specified. Upstream tools remain subject to their respective licenses.
