#!/usr/bin/env bash
# Phase 8 Overnight GPU 1 Marathon Runner (Resume-Safe, Zero GPU 0 Touch, EPYC Thread-Capped)
# Runs Q43/Exp44 -> Q44/Exp45 -> Q45/Exp46 -> Q46/Exp47 sequentially on GPU 1!
set -uo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

: "${DETANGLE_COMFYUI:?Set DETANGLE_COMFYUI before running}"
: "${DETANGLE_MODELS_ROOT:?Set DETANGLE_MODELS_ROOT before running}"
: "${DETANGLE_TURBO_OUT:?Set DETANGLE_TURBO_OUT before running}"
: "${DETANGLE_PYTHON:?Set DETANGLE_PYTHON before running}"
export DETANGLE_COMFYUI DETANGLE_MODELS_ROOT DETANGLE_TURBO_OUT DETANGLE_PYTHON

PY="${DETANGLE_PYTHON}"
STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_ROOT="${DETANGLE_TURBO_OUT}"
LOG_FILE="${OUT_ROOT}/overnight_phase8.log"
mkdir -p "${OUT_ROOT}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"
}

run_stage() {
  local name="$1"
  local script="$2"
  local sentinel="$3"
  if [[ -f "${OUT_ROOT}/${sentinel}" ]]; then
    log "=== SKIP ${name}: ${sentinel} already exists ==="
    return 0
  fi
  local mem_avail out_free
  mem_avail=$(free -g | awk '/^Mem:/ {print $7}')
  out_free=$(df -BG "${OUT_ROOT}" | awk 'NR==2 {gsub("G",""); print $4}')
  log "=== START ${name} (${script}) | MemAvail=${mem_avail}G | OutFree=${out_free}G ==="
  nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader | tee -a "${LOG_FILE}"
  if (( mem_avail < 12 )); then
    log "ABORT ${name}: MemAvailable=${mem_avail}G < 12G safety floor!"
    return 1
  fi
  if (( out_free < 30 )); then
    log "ABORT ${name}: OutFree=${out_free}G < 30G safety floor!"
    return 1
  fi
  local t0
  t0=$(date +%s)
  "${PY}" "${STUDY_DIR}/${script}" 2>&1 | tee -a "${LOG_FILE}"
  local rc=${PIPESTATUS[0]}
  local dt=$(( $(date +%s) - t0 ))
  if [[ ${rc} -eq 0 && -f "${OUT_ROOT}/${sentinel}" ]]; then
    log "=== PASS ${name} in ${dt}s ==="
  else
    log "=== FAIL ${name} (rc=${rc}, dt=${dt}s) ==="
  fi
}

log "========================================================================"
log "Overnight Phase 8 GPU 1 Marathon Started (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
log "========================================================================"

run_stage "Q43/Exp44 (LTX-2.5 22B Pre-Cliff 2D Depth + Joint AV Steering + 12-Prompt OOD Pareto)" \
  "exp44_ltx25_2d_audio_and_ood12.py" "exp44_ltx25_2d_audio_ood12/exp44_summary.json"

run_stage "Q44/Exp45 (Z-Image Early B04/06/08 0-Hook DeTangle + Style Inversion & Triple-Stack + 2K)" \
  "exp45_zimage_early_detangle_style_2k.py" "exp45_zimage_early_detangle_style_2k/exp45_summary.json"

run_stage "Q45/Exp46 (Native HD 1280x704 768p Basins x DeRoPE + 9.44 MP SPATIAL s=1.20/1.40 Sweep)" \
  "exp46_hd768p_derope_basins_and_9mp_s125.py" "exp46_hd768p_basins_and_9mp_s125/exp46_summary.json"

run_stage "Q46/Exp47 (7th LIVE Family Qwen-Image 2.1 32-Blk Empirical PR Atlas + 2D Depth Basins)" \
  "exp47_qwen21_live_atlas_and_basins.py" "exp47_qwen21_live_basins/exp47_summary.json"

log "========================================================================"
log "Overnight Phase 8 GPU 1 Marathon Finished"
log "========================================================================"
