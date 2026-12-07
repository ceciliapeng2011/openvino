#!/usr/bin/env bash
# Upstream counterpart of workflow_t2va_int8_asym_gpu.sh using ONLY openvino-upstream binaries.
# Pass --small (or -r small) to run with OOR-safe 64x64 / 24 frames / 2 steps.
# Note: --audio-vae-inference-precision f32 is supported if GPU fp16 overflows in Audio VAE Snake activations.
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

DEVICE="GPU"
SPLIT_ADALN=0
LEGACY_ADALN_GATHER=0
RESOLUTION="${RESOLUTION:-480p}"
AUDIO_VAE_PREC="${AUDIO_VAE_PREC:-f32}"

DEFAULT_PROMPT="Realistic live-action cinematic look, action movie trailer: practical film photography style, a post-rain dusk metropolis, anamorphic lens, shallow depth of field, film grain, city volumetric fog, flying-car traffic between the towers, restrained grading for a premium feel, powerful natural movement.

Scene overview: at dusk on a cluster of skyscrapers, the protagonist is being chased, sprinting and leaping across rooftops, jumping from one building's roof to the next with pursuers closing in behind. This is the escape sequence of an action movie trailer: every leap is life-or-death, thrilling and fluid.

Storyboard (each shot a separate scene, rapid cuts, all landing on the musical beats):
[0s-1.5s] Shot 1: high side angle: the protagonist sprinting at the roof edge, pursuers appearing in the rooftop doorway behind him, wind catching his coat.
[1s-2.5s] Shot 2: the protagonist leaps across the gap between buildings, body stretching mid-air, towers and flying-car light trails behind him, a slight slow-motion feel.
[2.5s-4s] Shot 3: he lands, rolls and rises, low-angle shot, tower shadows and fog behind him, he keeps running.
[4s-5s] Shot 4: freeze: the instant he hits the edge of the next roof and launches into the jump, silhouette, holding.

Camera: each shot its own angle, cuts clean and hard, no dissolves, a slight frame jitter on the jumps.

Audio: wind, rapid footsteps, city ambience, low score underneath, an accent hit on each leap, the score bursting at 4s, closing the last 1s.

No text, subtitles, logos or watermarks of any kind, no animation or cartoon rendering, no overly-CG look, keep the live-action texture."
PROMPT="${PROMPT:-$DEFAULT_PROMPT}"

usage() {
  echo "Usage: $0 [-d GPU|CPU] [--split-adaln] [--legacy-adaln-gather] [-r 480p|768p|small] [--small] [--audio-vae-f32]" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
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
    -r|--resolution)
      RESOLUTION="$2"
      shift 2
      ;;
    --small)
      RESOLUTION="small"
      shift
      ;;
    --audio-vae-f32)
      AUDIO_VAE_PREC="f32"
      shift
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

case "$RESOLUTION" in
  768p)
    WIDTH="${WIDTH:-1344}"
    HEIGHT="${HEIGHT:-768}"
    NUM_FRAMES="${NUM_FRAMES:-120}"
    FPS="${FPS:-24}"
    STEPS="${STEPS:-5}"
    SEED="${SEED:-757358688}"
    ;;
  480p)
    WIDTH="${WIDTH:-864}"
    HEIGHT="${HEIGHT:-480}"
    NUM_FRAMES="${NUM_FRAMES:-120}"
    FPS="${FPS:-24}"
    STEPS="${STEPS:-5}"
    SEED="${SEED:-757358688}"
    ;;
  small)
    WIDTH="${WIDTH:-64}"
    HEIGHT="${HEIGHT:-64}"
    NUM_FRAMES="${NUM_FRAMES:-24}"
    FPS="${FPS:-4}"
    STEPS="${STEPS:-2}"
    SEED="${SEED:-757358688}"
    ;;
  *)
    echo "Invalid resolution: $RESOLUTION (must be 480p, 768p, or small)" >&2
    exit 1
    ;;
esac

if [[ -z "${IR_DIR:-}" ]]; then
  IR_BUNDLE="${IR_BUNDLE:-turbo4step}"  # turbo4step | turbo4step-split-adaln | legacy
  case "${IR_BUNDLE,,}" in
    legacy)
      IR_DIR="/mnt/llm_irs/ceciliapeng/minimax_h3_cpp_ir_dump/unified/int8_asym"
      ;;
    turbo4step-split-adaln|split-adaln)
      IR_DIR="/mnt/llm_irs/ceciliapeng/minimax_h3_cpp_ir_dump/unified/int8_asym_turbo_4step_768p"
      ;;
    turbo4step|turbo4step-normal)
      if [[ "$SPLIT_ADALN" -eq 1 ]]; then
        IR_DIR="/mnt/llm_irs/ceciliapeng/minimax_h3_cpp_ir_dump/unified/int8_asym_turbo_4step_768p"
      else
        IR_DIR="/mnt/llm_irs/ceciliapeng/minimax_h3_cpp_ir_dump/unified/int8_asym_turbo_4step_768p"
      fi
      ;;
    *)
      echo "Invalid IR_BUNDLE: $IR_BUNDLE (must be turbo4step, turbo4step-split-adaln, or legacy)" >&2
      exit 1
      ;;
  esac
fi

SPLIT_TAG="no-split-adaln"
if [[ "$SPLIT_ADALN" -eq 1 ]]; then
  SPLIT_TAG="split-adaln"
fi
if [[ "$LEGACY_ADALN_GATHER" -eq 1 ]]; then
  SPLIT_TAG="${SPLIT_TAG}.legacy-gather"
fi

DEVICE_TAG="${DEVICE,,}"
ARTIFACT_DIR="${ARTIFACT_DIR:-$SAMPLE_DIR/artifacts/t2va_${RESOLUTION}_int8_asym.${DEVICE_TAG}.${SPLIT_TAG}}"
LOG="${LOG:-$ARTIFACT_DIR/t2va_${RESOLUTION}_int8_asym.${DEVICE_TAG}.${SPLIT_TAG}.log}"
mkdir -p "$ARTIFACT_DIR"

export LD_LIBRARY_PATH="$OV_BIN_DIR"
if [[ "${DEVICE^^}" == "GPU" ]]; then
  if [[ "${KEEP_RUNTIME_BUFFER_FUSING:-0}" == "1" ]]; then
    unset OV_GPU_DISABLE_RUNTIME_BUFFER_FUSING  # fusing enabled (needed on the unified_pool branch)
  else
    export OV_GPU_DISABLE_RUNTIME_BUFFER_FUSING=1
  fi
fi

CMD=(
  "$BIN"
  --model-dir "$IR_DIR"
  --device "${DEVICE^^}"
  --artifact-dir "$ARTIFACT_DIR"
  --task t2va
  --width "$WIDTH" --height "$HEIGHT"
  --num-frames "$NUM_FRAMES"
  --num-inference-steps "$STEPS" --fps "$FPS" --seed "$SEED"
  --text-encoder-quant-mode int8_asym --text-encoder-backup-mode none
  --transformer-quant-mode int8_asym --transformer-backup-mode none
  --video-vae-quant-mode none --audio-vae-quant-mode none
  --prompt "$PROMPT"
)

if [[ -n "$AUDIO_VAE_PREC" ]]; then
  CMD+=(--audio-vae-inference-precision "$AUDIO_VAE_PREC")
fi
if [[ "$SPLIT_ADALN" -eq 1 ]]; then
  CMD+=(--split-adaln)
fi
if [[ "$LEGACY_ADALN_GATHER" -eq 1 ]]; then
  CMD+=(--legacy-adaln-gather)
fi

"${CMD[@]}" > "$LOG" 2>&1
echo "t2va ($RESOLUTION) finished successfully, log: $LOG, artifacts: $ARTIFACT_DIR"
