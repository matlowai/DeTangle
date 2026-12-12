#!/usr/bin/env bash
# Overnight Phase 11B GPU 1 Marathon Runner (STRICTLY GPU 1 ONLY — NEVER GPU 0!)
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${DETANGLE_PYTHON:?Set DETANGLE_PYTHON to your ComfyUI Python executable}"
OUT="${DETANGLE_TURBO_OUT:?Set DETANGLE_TURBO_OUT to the output directory}"
LOG="$OUT/overnight_phase11b.log"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1

mkdir -p "$OUT"
exec > >(tee -a "$LOG") 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] ========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Overnight Phase 11B GPU 1 Marathon Started (CUDA_VISIBLE_DEVICES=1)"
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

run_stage "Q54/Exp55 (Workflow #10 10/10 Live Proof + FLUX.2-Klein 20-Prompt Unseen OOD20 + 16:9/2K Scaling + Flagship 3x3 9-Panel 2,864-Item Master Super-Pareto)" \
  "exp55_flux2_klein_ood20_9panel_and_workflow10.py" \
  "exp55_flux2_klein_ood20_9panel/exp55_summary.json"

run_stage "Q55/Exp56 (First Unseen OOD-6 Joint 2x HD 1280x768 LTX-2.5 22B DeRoPE x Pre-Cliff Basins Benchmark — 24 HD AV MP4s)" \
  "exp56_ltx25_ood6_2x_hd_derope_benchmark.py" \
  "exp56_ltx25_ood6_2x_hd_derope/exp56_summary.json"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] ========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Overnight Phase 11B GPU 1 Marathon Finished"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ========================================================================"
