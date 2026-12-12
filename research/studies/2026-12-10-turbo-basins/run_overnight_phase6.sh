#!/usr/bin/env bash
# Overnight Phase 6 GPU 1 Marathon Runner (Exp 34 -> Exp 39)
# - Strictly pinned to a single GPU (default CUDA_VISIBLE_DEVICES=1)
# - Thread-capped to 8 threads for host CPU stability
# - Resume-safe (skips stages whose summary JSON already exists)
# - Crash-isolated (if any stage errors, logs cleanly and advances so GPU stays 100% productive!)
set -u

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${DETANGLE_PYTHON:-python3}"
: "${DETANGLE_COMFYUI:?Set DETANGLE_COMFYUI to your ComfyUI checkout}"
: "${DETANGLE_MODELS_ROOT:?Set DETANGLE_MODELS_ROOT to your ComfyUI models root}"
: "${DETANGLE_TURBO_OUT:?Set DETANGLE_TURBO_OUT to your outputs directory}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}"

LOG_FILE="${DETANGLE_TURBO_OUT}/overnight_phase6.log"
mkdir -p "${DETANGLE_TURBO_OUT}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"
}

run_stage() {
  local name="$1"
  local script="$2"
  local done_json="$3"

  if [[ -f "${DETANGLE_TURBO_OUT}/${done_json}" ]]; then
    log "SKIP ${name}: ${done_json} already exists."
    return 0
  fi

  local mem_avail_gb out_avail_gb
  mem_avail_gb=$(awk '/MemAvailable:/ {printf "%d", $2/1024/1024}' /proc/meminfo)
  out_avail_gb=$(df -BG --output=avail "${DETANGLE_TURBO_OUT}" | tail -n 1 | tr -dc '0-9')
  log "=== START ${name} (${script}) | MemAvail=${mem_avail_gb}G | OutFree=${out_avail_gb}G ==="
  nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader | tee -a "${LOG_FILE}"

  if (( mem_avail_gb < 14 )); then
    log "WARN ${name}: MemAvailable=${mem_avail_gb}G < 14G, pausing 30s for reclaim..."
    sleep 30
  fi
  if (( out_avail_gb < 30 )); then
    log "ABORT ${name}: output volume free=${out_avail_gb}G < 30G!"
    return 1
  fi

  local t0
  t0=$(date +%s)
  "${PYTHON_BIN}" -u "${STUDY_DIR}/${script}" >> "${LOG_FILE}" 2>&1
  local rc=$?
  local dt=$(( $(date +%s) - t0 ))

  if (( rc == 0 )); then
    log "=== PASS ${name} in ${dt}s ==="
  else
    log "=== FAIL ${name} (rc=${rc}) after ${dt}s — continuing to next stage! ==="
  fi
  return 0
}

log "================================================================"
log "STARTING OVERNIGHT PHASE 6 GPU MARATHON (Exp 34 -> Exp 39)"
log "================================================================"

run_stage "Q33/Exp34 (DeRoPE v2: 0-Hook P2 + HyperFlow 14B + HD 768p)" \
  "exp34_h3_derope_v2_zerohook_hyperflow_hd768p.py" \
  "exp34_h3_derope_v2/exp34_summary.json"

run_stage "Q34/Exp35 (Ideogram 4.6 20-Prompt Unseen OOD Pareto, 440 renders)" \
  "exp35_ig46_ood20_clip_pareto.py" \
  "exp35_ig46_ood20_pareto/exp35_summary.json"

run_stage "Q35/Exp36 (MiniMax-H3-Image Native 4MP 20-Prompt OOD Pareto, 320 renders)" \
  "exp36_h3img_4mp_ood20_clip_pareto.py" \
  "exp36_h3img_4mp_ood20_pareto/exp36_summary.json"

run_stage "Q36/Exp37 (7th-Family LTX-2.5 22B MI + H3 Style Coexistence)" \
  "exp37_ltx25_7fam_mi_and_h3_style_coexistence.py" \
  "exp37_ltx25_mi_and_h3_style/exp37_summary.json"

run_stage "Q37/Exp38 (MiniMax-H3 Video 12-Prompt Unseen OOD Pareto, 192 clips)" \
  "exp38_h3_video_ood12_pareto.py" \
  "exp38_h3_video_ood12_pareto/exp38_summary.json"

run_stage "Q38/Exp39 (13B Krea 2 20-Prompt OOD Pareto + 4-Family Super-Pareto)" \
  "exp39_krea2_ood20_clip_pareto_and_superplot.py" \
  "exp39_krea2_ood20_pareto/exp39_summary.json"

log "================================================================"
log "ALL OVERNIGHT PHASE 6 STAGES FINISHED!"
log "================================================================"
