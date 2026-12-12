#!/usr/bin/env bash
# Overnight Phase 10 GPU 1 Marathon Runner (STRICTLY GPU 1 ONLY — NEVER GPU 0!)
# Resume-safe: skips any stage whose *_summary.json already exists.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${DETANGLE_PYTHON:?Set DETANGLE_PYTHON to your ComfyUI Python executable}"
OUT="${DETANGLE_TURBO_OUT:?Set DETANGLE_TURBO_OUT to the output directory}"
LOG="$OUT/overnight_phase10.log"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1

mkdir -p "$OUT"
exec > >(tee -a "$LOG") 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] ========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Overnight Phase 10 GPU 1 Marathon Started (CUDA_VISIBLE_DEVICES=1)"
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

run_stage "Q50/Exp51 (9th Variant Wan 2.2 MoE Dual-Expert MI + 2nd-Family Z-Image Anti-Distill MI)" \
  "exp51_wan22_moe_and_zimage_antidistill_mi.py" \
  "exp51_wan22_moe_and_zimage_antidistill/exp51_summary.json"

run_stage "Q51/Exp52 (LTX-2.5 22B Joint 2x Spatial-Upscaled HD 1280x768 DeRoPE x Pre-Cliff Basins)" \
  "exp52_ltx25_2x_hd_derope_basins.py" \
  "exp52_ltx25_2x_hd_derope_basins/exp52_summary.json"

run_stage "Q52/Exp53 (Qwen-Image 2.1 Zero-Shot 16:9 + 2K Scaling & 1:1 Crop Audit)" \
  "exp53_qwen21_16x9_2k_scaling_1to1.py" \
  "exp53_qwen21_16x9_2k_scaling/exp53_summary.json"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] ========================================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Overnight Phase 10 GPU 1 Marathon Finished"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ========================================================================"
