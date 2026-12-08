#!/bin/bash

# ANSYS_BIN may be an executable on PATH or an absolute path.
solver=$(type -P -- "${ANSYS_BIN-ansys241}") || solver=
if [[ -z $solver && ! -v ANSYS_BIN ]]; then
    solver=/ansys_inc/v241/ansys/bin/ansys241
fi
if [[ ! -f $solver || ! -x $solver ]]; then
    if [[ -v ANSYS_BIN ]]; then
        echo "Invalid ANSYS_BIN='$ANSYS_BIN'. Set it to the MAPDL executable." >&2
        exit 1
    fi
    echo "ANSYS skipped (executable not found). Set ANSYS_BIN to enable the solves."
    exit 77
fi

for axis in X Z; do
    log="RVE_${axis}_output.txt"
    if ! "$solver" -mpi openmpi -b -np 16 -i "Ansys_Input_Files/RVE_${axis}_Tension.inp" > "$log" 2>&1 ||
        grep -Eq '^[[:space:]]*\*\*\* (ERROR|FATAL) \*\*\*' "$log"; then
        echo "ANSYS ${axis}-tension failed. See $PWD/$log" >&2
        exit 1
    fi
done
