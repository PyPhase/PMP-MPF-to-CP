#!/bin/bash
set -e

TOTAL_START=$SECONDS

echo "========================================"
echo "XtalMesh started"
echo "Start: $(date)"
echo "========================================"

cd /Voxel/TEST/dream3d_output

echo
echo "[1/2] Starting xtal_smoother.py..."

SMOOTHER_START=$SECONDS

python3 /XtalMesh/xtal_smoother.py --lamda 0.5 \
> nohup.out.SMOOTHER 2>&1

SMOOTHER_TIME=$((SECONDS - SMOOTHER_START))

echo
echo "[2/2] Starting xtal_mesher.py..."

MESHER_START=$SECONDS

python3 /XtalMesh/xtal_mesher.py \
> nohup.out.MESHER 2>&1

MESHER_TIME=$((SECONDS - MESHER_START))

TOTAL_TIME=$((SECONDS - TOTAL_START))

echo
echo "========================================"
echo "XTALMESH ELAPSED TIMES"
echo "========================================"

printf "Smoother : %02d:%02d:%02d\n" \
$((SMOOTHER_TIME / 3600)) \
$(((SMOOTHER_TIME % 3600) / 60)) \
$((SMOOTHER_TIME % 60))

printf "Mesher : %02d:%02d:%02d\n" \
$((MESHER_TIME / 3600)) \
$(((MESHER_TIME % 3600) / 60)) \
$((MESHER_TIME % 60))

echo "----------------------------------------"

printf "XtalMesh : %02d:%02d:%02d\n" \
$((TOTAL_TIME / 3600)) \
$(((TOTAL_TIME % 3600) / 60)) \
$((TOTAL_TIME % 60))

echo "========================================"
echo "End: $(date)"
echo "========================================"

