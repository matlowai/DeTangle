#!/usr/bin/env bash
# Phase 9 Overnight GPU 1 Marathon Runner (Resume-Safe, Zero GPU 0 Touch, EPYC Thread-Capped)
# Runs: Fixed Exp 45B (2.5m) -> Exp 48 (Workflows #7-#9 + 7-Panel Pareto) ->
#       Exp 49 (Qwen-Image 2.1 6th-Family 0-Hook DeTangle + OOD20 + 8-Panel Master Pareto) ->
#       Exp 50 (LTX-2.5 22B Oracle Temporal DeRoPE x Pre-Cliff Spatial Basins)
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
LOG_FILE="${OUT_ROOT}/overnight_phase9.log"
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
  if (( out_free < 25 )); then
    log "ABORT ${name}: OutFree=${out_free}G < 25G safety floor!"
    return 1
  fi
  local t0 rc t1
  t0=$(date +%s)
  "${PY}" -u "${STUDY_DIR}/${script}" 2>&1 | tee -a "${LOG_FILE}"
  rc=${PIPESTATUS[0]}
  t1=$(date +%s)
  if (( rc == 0 )); then
    log "=== PASS ${name} in $((t1 - t0))s ==="
  else
    log "=== FAIL ${name} (rc=${rc}, dt=$((t1 - t0))s) ==="
  fi
  return "${rc}"
}

log "========================================================================"
log "Overnight Phase 9 GPU 1 Marathon Started (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
log "========================================================================"

run_stage "Q44-Fix/Exp45 (Z-Image Fixed Native Graft Style Coexistence & Triple-Stack)" \
  "exp45_zimage_early_detangle_style_2k.py" \
  "exp45_zimage_early_detangle_style_2k/exp45_summary.json" || true

run_stage "Q47/Exp48 (Live Shipped Workflows #7-#9 + 9/9 Card + 7-Panel 2,384-Item Master Pareto)" \
  "exp48_phase9_workflows_and_7panel_pareto.py" \
  "exp48_phase9_workflows_and_pareto/exp48_summary.json" || true

run_stage "Q48/Exp49 (Qwen-Image 2.1 6th-Family 0-Hook DeTangle + OOD20 + 8-Panel 2,624-Item Pareto)" \
  "exp49_qwen21_ood20_and_6th_family_detangle.py" \
  "exp49_qwen21_ood20_detangle/exp49_summary.json" || true

run_stage "Q49/Exp50 (LTX-2.5 22B Oracle Temporal DeRoPE x Pre-Cliff Spatial Basins)" \
  "exp50_ltx25_derope_x_precliff_basins.py" \
  "exp50_ltx25_derope_x_basins/exp50_summary.json" || true

log "========================================================================"
log "Overnight Phase 9 GPU 1 Marathon Finished"
log "========================================================================"
