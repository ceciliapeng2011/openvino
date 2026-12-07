#!/usr/bin/env bash
# Small-workset, OOR-safe MiniMax-H3 end-to-end GPU smoke runner (upstream OpenVINO only).
# Supports t2va, fl2va, ref2va, or all 3 sequentially.
# Uses 64x64 output, 24 requested frames at 4 fps (aligned=39 frames -> 12 video latent frames,
# 65 audio latents, 9.75s within [5, 15]s window), 2 inference steps, and --vision-max-pixels 65536
# (256x256 -> 64 visual tokens per image) to prevent GPU Out-Of-Resources (OOR).
set -euo pipefail

SAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OV_UPSTREAM_ROOT="$(cd "$SAMPLE_DIR/../.." && pwd)"
if [[ -z "${OV_BIN_DIR:-}" ]]; then
  for _cand_bdir in "$OV_UPSTREAM_ROOT/build_RelWithDebInfo" "$OV_UPSTREAM_ROOT/build_Debug" "$OV_UPSTREAM_ROOT/build"; do
    if [[ -f "$_cand_bdir/CMakeCache.txt" ]]; then
      _ov_cfg="$(sed -n "s/^CMAKE_BUILD_TYPE:STRING=//p" "$_cand_bdir/CMakeCache.txt" | head -n1)"
      OV_BIN_DIR="$OV_UPSTREAM_ROOT/bin/intel64/${_ov_cfg:-Release}"
      break
    fi
  done
  OV_BIN_DIR="${OV_BIN_DIR:-$OV_UPSTREAM_ROOT/bin/intel64/Release}"
fi
BIN="${BIN:-$SAMPLE_DIR/build/minimax_h3_fl2va_sample}"
BUNDLE_ASSETS_DIR="${BUNDLE_ASSETS_DIR:-/home/ceciliapeng/repos/pack_minimax_h3_bundle}"

DEVICE="GPU"
SPLIT_ADALN=0
LEGACY_ADALN_GATHER=0
TASK="${TASK:-all}"  # t2va | fl2va | ref2va | all
WIDTH="${WIDTH:-64}"
HEIGHT="${HEIGHT:-64}"
NUM_FRAMES="${NUM_FRAMES:-24}"
FPS="${FPS:-4}"
STEPS="${STEPS:-2}"
SEED="${SEED:-42}"
VISION_MAX_PIXELS="${VISION_MAX_PIXELS:-65536}"
AUDIO_VAE_PREC="${AUDIO_VAE_PREC:-f32}"
IMAGE_PATH="${IMAGE_PATH:-$BUNDLE_ASSETS_DIR/transparent_rgb_gaming_mouse.png}"
REF_IMAGE_1="${REF_IMAGE_1:-$BUNDLE_ASSETS_DIR/red_superboy_on_city_roof.png}"
REF_IMAGE_2="${REF_IMAGE_2:-$BUNDLE_ASSETS_DIR/mecha_dragon_lightning.png}"

usage() {
  echo "Usage: $0 [--task all|t2va|fl2va|ref2va] [-d GPU|CPU] [--split-adaln] [--legacy-adaln-gather]" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task)
      TASK="$2"
      shift 2
      ;;
    -d|--device)
      DEVICE="$2"
      shift 2
      ;;
    --split-adaln)
      SPLIT_ADALN=1
      shift
      ;;
    --legacy-adaln-gather)
      LEGACY_ADALN_GATHER=1
      shift
      ;;
    --image)
      IMAGE_PATH="$2"
      shift 2
      ;;
    --reference-image-1)
      REF_IMAGE_1="$2"
      shift 2
      ;;
    --reference-image-2)
      REF_IMAGE_2="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      ;;
  esac
done

if [[ ! -x "$BIN" ]]; then
  echo "Sample binary not found at $BIN. Run '$SAMPLE_DIR/build.sh' first." >&2
  exit 1
fi

resolve_ir_dir() {
  local want_split="$1"
  if [[ -n "${IR_DIR:-}" ]]; then
    echo "$IR_DIR"
    return
  fi
  IR_BUNDLE="${IR_BUNDLE:-turbo4step}"  # turbo4step | turbo4step-split-adaln | legacy
  case "${IR_BUNDLE,,}" in
    legacy)
      echo "/mnt/llm_irs/ceciliapeng/minimax_h3_cpp_ir_dump/unified/int8_asym"
      ;;
    turbo4step-split-adaln|split-adaln)
      echo "/mnt/llm_irs/ceciliapeng/minimax_h3_cpp_ir_dump/unified/int8_asym_turbo_4step_768p"
      ;;
    turbo4step|turbo4step-normal)
      if [[ "$want_split" -eq 1 ]]; then
        echo "/mnt/llm_irs/ceciliapeng/minimax_h3_cpp_ir_dump/unified/int8_asym_turbo_4step_768p"
      else
        echo "/mnt/llm_irs/ceciliapeng/minimax_h3_cpp_ir_dump/unified/int8_asym_turbo_4step_768p"
      fi
      ;;
    *)
      echo "Invalid IR_BUNDLE: $IR_BUNDLE (must be turbo4step, turbo4step-split-adaln, or legacy)" >&2
      return 1
      ;;
  esac
}

# Strictly use upstream OpenVINO shared libraries only (no downstream repo paths)
export LD_LIBRARY_PATH="$OV_BIN_DIR"
if [[ "${DEVICE^^}" == "GPU" ]]; then
  if [[ "${KEEP_RUNTIME_BUFFER_FUSING:-0}" == "1" ]]; then
    unset OV_GPU_DISABLE_RUNTIME_BUFFER_FUSING  # fusing enabled (needed on the unified_pool branch)
  else
    export OV_GPU_DISABLE_RUNTIME_BUFFER_FUSING=1
  fi
fi

run_single_task() {
  local cur_task="$1"
  local task_split="$SPLIT_ADALN"
  local task_fallback=0
  local cur_ir_dir
  cur_ir_dir="$(resolve_ir_dir "$task_split")"

  local tr_stem="transformer"
  [[ "$LEGACY_ADALN_GATHER" -eq 1 ]] && tr_stem="transformer_legacygather"

  if [[ "$cur_task" == "ref2va" ]]; then
    # Auto-probe whether ref2va transformer IRs exist in cur_ir_dir, or if split-adaln bundle has ref2va_transformer_body.
    if [[ "$task_split" -eq 0 ]] && ! compgen -G "$cur_ir_dir/diffusion_models/minimax_h3_ref2va_${tr_stem}_q*.xml" > /dev/null; then
      local split_candidate="/mnt/llm_irs/ceciliapeng/minimax_h3_cpp_ir_dump/unified/int8_asym_turbo_4step_768p"
      if [[ -z "${IR_DIR:-}" && -d "$split_candidate/diffusion_models" ]]; then
        cur_ir_dir="$split_candidate"
        task_split=1
        echo "[run_small_gpu.sh] Auto-selecting split-adaln bundle for ref2va: $cur_ir_dir"
      fi
    fi
    if [[ "$task_split" -eq 1 ]] && ! compgen -G "$cur_ir_dir/diffusion_models/minimax_h3_ref2va_${tr_stem}_adaln_*.xml" > /dev/null; then
      task_fallback=1
    elif [[ "$task_split" -eq 0 ]] && ! compgen -G "$cur_ir_dir/diffusion_models/minimax_h3_ref2va_${tr_stem}_q*.xml" > /dev/null; then
      task_fallback=1
    fi
  fi

  local split_tag="no-split-adaln"
  if [[ "$task_split" -eq 1 ]]; then
    split_tag="split-adaln"
  fi
  if [[ "$LEGACY_ADALN_GATHER" -eq 1 ]]; then
    split_tag="${split_tag}.legacy-gather"
  fi
  local dev_tag="${DEVICE,,}"
  local out_dir="${ARTIFACT_DIR:-$SAMPLE_DIR/artifacts/small_${cur_task}_${WIDTH}x${HEIGHT}.${dev_tag}.${split_tag}}"
  mkdir -p "$out_dir"

  local cmd=(
    "$BIN"
    --model-dir "$cur_ir_dir"
    --device "${DEVICE^^}"
    --artifact-dir "$out_dir"
    --task "$cur_task"
    --width "$WIDTH" --height "$HEIGHT"
    --num-frames "$NUM_FRAMES" --fps "$FPS"
    --num-inference-steps "$STEPS" --seed "$SEED"
    --vision-max-pixels "$VISION_MAX_PIXELS"
    --text-encoder-quant-mode int8_asym --text-encoder-backup-mode none
    --vision-quant-mode none
    --transformer-quant-mode int8_asym --transformer-backup-mode none
    --video-vae-quant-mode none --audio-vae-quant-mode none
  )

  if [[ -n "$AUDIO_VAE_PREC" ]]; then
    cmd+=(--audio-vae-inference-precision "$AUDIO_VAE_PREC")
  fi

  case "$cur_task" in
    t2va)
      cmd+=(--prompt "Cinematic dusk city rooftop chase in rain and neon fog, rapid footsteps and wind.")
      ;;
    fl2va)
      if [[ -f "$IMAGE_PATH" ]]; then
        cmd+=(--image "$IMAGE_PATH")
      else
        echo "[run_small_gpu.sh] Image not found at $IMAGE_PATH; using --synthetic-image 128x128"
        cmd+=(--synthetic-image 128x128)
      fi
      cmd+=(--prompt "Editorial tech product clip of the glowing transparent RGB gaming mouse from <Picture 1>.")
      ;;
    ref2va)
      if [[ -f "$REF_IMAGE_1" && -f "$REF_IMAGE_2" ]]; then
        cmd+=(--reference-image "$REF_IMAGE_1" --reference-image "$REF_IMAGE_2")
      else
        echo "[run_small_gpu.sh] Reference images not found; using two 128x128 synthetic reference images"
        cmd+=(--synthetic-image 128x128 --synthetic-image 128x128)
      fi
      cmd+=(--prompt "Bold comic-book style night city scene using <Picture 1> and <Picture 2> as character references.")
      ;;
    *)
      echo "Unsupported task: $cur_task" >&2
      return 1
      ;;
  esac

  if [[ "$task_split" -eq 1 ]]; then
    cmd+=(--split-adaln)
  fi
  if [[ "$LEGACY_ADALN_GATHER" -eq 1 ]]; then
    cmd+=(--legacy-adaln-gather)
  fi

  echo "=== [run_small_gpu.sh] task=$cur_task out=$out_dir ==="
  "${cmd[@]}" 2>&1 | tee "$out_dir/run.log"
}

if [[ "$TASK" == "all" ]]; then
  run_single_task t2va
  run_single_task fl2va
  run_single_task ref2va
else
  run_single_task "$TASK"
fi
