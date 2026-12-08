#!/bin/bash

set -e

SECONDS=0
TOTAL_START=$SECONDS

echo "========================================"
echo "Voxel workflow started"
echo "Start: $(date)"
echo "========================================"

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$PROJECT_DIR/TEST"

cd "$WORK_DIR" || exit 1

# Find files matching PhaseField_*.vts and PhaseField_*.vtk
shopt -s nullglob
vts_files=()
vtk_files=()

for file in PhaseField_*.vts; do
    [[ -f "$file" ]] && vts_files+=("$file")
done

for file in PhaseField_*.vtk; do
    [[ -f "$file" ]] && vtk_files+=("$file")
done
shopt -u nullglob

n_vts=${#vts_files[@]}
n_vtk=${#vtk_files[@]}

if (( n_vts > 1 || n_vtk > 1 || n_vts + n_vtk == 0 )); then
    echo "Error: Invalid file count: $n_vts VTS and $n_vtk VTK files found." >&2
    if (( n_vts + n_vtk > 0 )); then
        printf '  %s\n' "${vts_files[@]}" "${vtk_files[@]}" >&2
    fi
    exit 1
fi

if (( n_vts == 1 && n_vtk == 1 )); then
    if [[ "${vts_files[0]%.vts}" != "${vtk_files[0]%.vtk}" ]]; then
        echo "Error: VTS and VTK files have different base names:" >&2
        printf '  %s\n' "${vts_files[0]}" "${vtk_files[0]}" >&2
        exit 1
    fi

    INPUT_FILE="${vtk_files[0]}"
    echo "Both formats found; using VTK: $INPUT_FILE"
elif (( n_vtk == 1 )); then
    INPUT_FILE="${vtk_files[0]}"
    echo "VTK file found: $INPUT_FILE"
else
    INPUT_FILE="${vts_files[0]}"
    echo "VTS file found: $INPUT_FILE"
fi

echo
echo "[1/4] Starting ExportMicrostructure..."

OP_START=$SECONDS

if ! python3 "$PROJECT_DIR/scripts/ExportMicrostructure.py" \
    --trim "$INPUT_FILE" > nohup.out.ExportMicrostructure 2>&1; then
    echo "Error: ExportMicrostructure failed. See nohup.out.ExportMicrostructure." >&2
    exit 1
fi

OP_TIME=$((SECONDS - OP_START))

echo
echo "ExportMicrostructure completed."
echo

echo "[2/4] Starting XtalMesh container..."

XTAL_START=$SECONDS

podman run \
--rm \
--pids-limit=-1 \
--cpus=16 \
-v "$PROJECT_DIR:/Voxel" \
jonathanhestroffer/xtalmesh \
/bin/bash /Voxel/run_xtalmesh.sh

XTAL_TIME=$((SECONDS - XTAL_START))

echo "[3/4] Starting Export2Ansys..."

mkdir -p "$WORK_DIR/dream3d_output/Ansys"
mkdir -p "$WORK_DIR/dream3d_output/Ansys/Ansys_RUN"
cd "$WORK_DIR/dream3d_output/Ansys" || exit 1

EXPORT_START=$SECONDS

python3 "$PROJECT_DIR/scripts/Export2Ansys.py" \
    ../XtalMesh.inp --make-interface --min-grain-elems 10 --make-bc \
    > nohup.out.ANSYS 2>&1

EXPORT_TIME=$((SECONDS - EXPORT_START))

echo
echo "Export2Ansys completed."
echo

echo "[4/4] Starting Ansys..."

cd "$WORK_DIR/dream3d_output/Ansys/Ansys_RUN" || exit 1

cp -a "$PROJECT_DIR/demo/ANSYS/Ansys_Input_Files/" .
cp  "$PROJECT_DIR/demo/ANSYS/Run_Ansys.sh" .

ANSYS_START=$SECONDS

ANSYS_RC=0
bash ./Run_Ansys.sh || ANSYS_RC=$?
case $ANSYS_RC in
    0) ANSYS_STATUS=completed ;;
    77) ANSYS_STATUS=skipped; ANSYS_RC=0 ;;
    *) ANSYS_STATUS=failed ;;
esac

ANSYS_TIME=$((SECONDS - ANSYS_START))

echo
echo "Ansys $ANSYS_STATUS."
echo

TOTAL_TIME=$((SECONDS - TOTAL_START))

echo
echo "========================================"
echo "ELAPSED TIMES"
echo "========================================"

printf "ExportMicrostructure : %02d:%02d:%02d\n" \
$((OP_TIME / 3600)) \
$(((OP_TIME % 3600) / 60)) \
$((OP_TIME % 60))

printf "XtalMesh : %02d:%02d:%02d\n" \
$((XTAL_TIME / 3600)) \
$(((XTAL_TIME % 3600) / 60)) \
$((XTAL_TIME % 60))

printf "Export2Ansys : %02d:%02d:%02d\n" \
$((EXPORT_TIME / 3600)) \
$(((EXPORT_TIME % 3600) / 60)) \
$((EXPORT_TIME % 60))

printf "Ansys : %02d:%02d:%02d\n" \
$((ANSYS_TIME / 3600)) \
$(((ANSYS_TIME % 3600) / 60)) \
$((ANSYS_TIME % 60))

echo "----------------------------------------"

printf "TOTAL : %02d:%02d:%02d\n" \
$((TOTAL_TIME / 3600)) \
$(((TOTAL_TIME % 3600) / 60)) \
$((TOTAL_TIME % 60))

echo "========================================"
echo "End: $(date)"
echo "========================================"

