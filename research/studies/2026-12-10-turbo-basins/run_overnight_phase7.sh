#!/usr/bin/env bash
# Overnight Phase 7 GPU 1 Marathon Runner (Exp 40 -> Exp 41 -> Exp 42 -> Exp 43)
# - Pinned strictly to GPU 1 (never touches GPU 0!)
# - Thread-capped CPU BLAS (OMP_NUM_THREADS=8) per stability rules
# - Resume-safe: skips any stage whose summary JSON already exists
# - Crash-isolated: logs errors cleanly and advances to the next stage so GPU 1 never stalls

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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${DETANGLE_TURBO_OUT}/overnight_phase7.log"
mkdir -p "${DETANGLE_TURBO_OUT}"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "${LOG_FILE}"
}

run_stage() {
  local name="$1"
  local script="$2"
  local done_json="$3"

  if [[ -f "${DETANGLE_TURBO_OUT}/${done_json}" ]]; then
    log "SKIP ${name}: ${done_json} already exists."
    return 0
  fi

  local avail_gb free_out_gb
  avail_gb="$(awk '/MemAvailable:/ {printf "%.0f", $2/1048576}' /proc/meminfo)"
  free_out_gb="$(df -BG --output=avail "${DETANGLE_TURBO_OUT}" | tail -n 1 | tr -dc '0-9')"
  if (( avail_gb < 14 )); then
    log "HOLD ${name}: MemAvailable=${avail_gb}G < 14G; stopping safely."
    exit 1
  fi
  if (( free_out_gb < 30 )); then
    log "HOLD ${name}: Free output disk=${free_out_gb}G < 30G; stopping safely."
    exit 1
  fi

  log "=== START ${name} (${script}) | MemAvail=${avail_gb}G | OutFree=${free_out_gb}G ==="
  nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader | tee -a "${LOG_FILE}"
  local t0
  t0="$(date +%s)"
  if "${DETANGLE_PYTHON}" -u "${SCRIPT_DIR}/${script}" 2>&1 | tee -a "${LOG_FILE}"; then
    local dt=$(( $(date +%s) - t0 ))
    log "=== PASS ${name} in ${dt}s ==="
  else
    local rc=$?
    local dt=$(( $(date +%s) - t0 ))
    log "=== FAIL ${name} (rc=${rc}) after ${dt}s -- continuing to next stage ==="
  fi
}

log "========================================================================"
log "Overnight Phase 7 GPU 1 Marathon Started (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
log "========================================================================"

run_stage "Q39/Exp40 (8th Family Z-Image 6.15B Factorial: Exact MI + Extraction + Graft + 30-Blk Atlas + 2D + 0-Hook DeTangle)" \
  "exp40_zimage_8th_family_factorial.py" \
  "exp40_zimage_8th_family/exp40_summary.json"

run_stage "Q40/Exp41 (HyperFlow 14B Calibrated s=0.8/1.1 DeRoPE + H3-Image 9.44MP Unseen 6-Prompt Ultra-HD Gallery)" \
  "exp41_hyperflow_calibrated_and_h3img_9mp_unseen6.py" \
  "exp41_hyperflow_cal_and_9mp_unseen6/exp41_summary.json"

run_stage "Q41/Exp42 (6B Z-Image 20-Prompt Unseen OOD Pareto, 400 Renders + 6-Panel 2,192-Item Master Super-Pareto)" \
  "exp42_zimage_ood20_clip_pareto.py" \
  "exp42_zimage_ood20_pareto/exp42_summary.json"

run_stage "Q42/Exp43 (Live 7th-Family LTX-2.5 22B 48-Block AV DiT Empirical PR Atlas + Multi-Basin Video Steering)" \
  "exp43_ltx25_22b_live_basins.py" \
  "exp43_ltx25_22b_live_basins/exp43_summary.json"

log "========================================================================"
log "Overnight Phase 7 GPU 1 Marathon Finished"
log "========================================================================"
