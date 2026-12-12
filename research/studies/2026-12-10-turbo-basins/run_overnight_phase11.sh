#!/usr/bin/env bash
# Overnight Phase 11 GPU 1 Marathon Runner (STRICTLY GPU 1 ONLY — NEVER GPU 0!)
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${DETANGLE_PYTHON:?Set DETANGLE_PYTHON to your ComfyUI Python executable}"
OUT="${DETANGLE_TURBO_OUT:?Set DETANGLE_TURBO_OUT to the output directory}"
LOG="$OUT/overnight_phase11.log"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1

mkdir -p "$OUT"
exec > >(tee -a "$LOG") 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] ========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Overnight Phase 11 GPU 1 Marathon Started (CUDA_VISIBLE_DEVICES=1)"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ========================================================================"

run_stage() {
  local name="$1"
  local script="$2"
  local marker="$3"
  if [ -f "$OUT/$marker" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] === SKIP $name: $marker already exists ==="
    return 0
  fi
  local mem_avail out_free
  mem_avail=$(awk '/MemAvailable:/ {printf "%dG", $2/1024/1024}' /proc/meminfo)
  out_free=$(df -BG "$OUT" | awk 'NR==2 {print $4}')
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] === START $name ($script) | MemAvail=$mem_avail | OutFree=$out_free ==="
  nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader
  local t0=$(date +%s)
  "$PY" "$SCRIPT_DIR/$script"
  local rc=$?
  local dt=$(( $(date +%s) - t0 ))
  if [ $rc -eq 0 ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] === PASS $name in ${dt}s ==="
  else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] === FAIL $name (rc=$rc, dt=${dt}s) ==="
  fi
}

run_stage "Q53/Exp54 (8th LIVE DiT Family FLUX.2-Klein-9B Hybrid Double+Single Atlas, 2D Grids & 7th 0-Hook DeTangle Family)" \
  "exp54_flux2_klein_8th_live_family_basins.py" \
  "exp54_flux2_klein_8th_family/exp54_summary.json"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] ========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Overnight Phase 11 GPU 1 Marathon Finished"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ========================================================================"
