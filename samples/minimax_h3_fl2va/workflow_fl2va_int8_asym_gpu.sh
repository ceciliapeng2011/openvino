#!/usr/bin/env bash
# Upstream counterpart of workflow_fl2va_int8_asym_gpu.sh using ONLY openvino-upstream binaries.
# Pass --small (or -r small) to run with OOR-safe 64x64 / 24 frames / 2 steps / 65536 vision pixels.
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
IMAGE_PATH="${IMAGE_PATH:-/home/ceciliapeng/repos/pack_minimax_h3_bundle/transparent_rgb_gaming_mouse.png}"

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

EXTRA_FLAGS=()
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
    EXTRA_FLAGS+=(--vision-max-pixels "${VISION_MAX_PIXELS:-65536}")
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
ARTIFACT_DIR="${ARTIFACT_DIR:-$SAMPLE_DIR/artifacts/fl2va_${RESOLUTION}_int8_asym.${DEVICE_TAG}.${SPLIT_TAG}}"
LOG="${LOG:-$ARTIFACT_DIR/fl2va_${RESOLUTION}_int8_asym.${DEVICE_TAG}.${SPLIT_TAG}.log}"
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
  --task fl2va
  --image "$IMAGE_PATH"
  --width "$WIDTH" --height "$HEIGHT"
  --num-frames "$NUM_FRAMES"
  --num-inference-steps "$STEPS" --fps "$FPS" --seed "$SEED"
  --text-encoder-quant-mode int8_asym --text-encoder-backup-mode none
  --vision-quant-mode none
  --transformer-quant-mode int8_asym --transformer-backup-mode none
  --video-vae-quant-mode none --audio-vae-quant-mode none
  "${EXTRA_FLAGS[@]}"
  --prompt "Editorial tech product film. The transparent gaming mouse from <Picture 1> in its original scene: a pitch-black studio void with a dark, subtle reflective surface, lit by dramatic duotone vibrant blue and warm neon orange rim lighting, deep soft shadow falloff into pure black. Monochromatic dark palette with electric blue and amber accents. Material motif: glowing internal metallic micro-components and glossy acrylic refractions. The environment is constant throughout.
SHOT 1: The scene opens exactly on image 1, the mouse resting confidently on the dark surface; the blue and orange lights slowly pulse brighter, refracting deeply through the transparent acrylic shell as the camera executes a slow, deliberate push-in to reveal the intricate circuitry.
SHOT 2: Cut to an extreme macro profile of the ridged scroll wheel and layered internal micro-components; the camera glides slowly along the side as a sharp beam of warm orange light sweeps across the metallic textures, contrasting perfectly against the deep blue ambient glow.
SHOT 3: Cut to a low-angle beauty shot: the mouse levitates weightlessly a few centimeters above the dark reflective surface, rotating in a slow, precise orbit; the duotone lighting flares gently along the glassy transparent edges before fading slowly into a sleek silhouette.
Audio: deep pulsing sub-bass room tone, sharp tactile mechanical clicks, a sweeping glassy whoosh on cuts, and a rising electronic swell that resolves to near-silence on the final fade."
)

if [[ "$SPLIT_ADALN" -eq 1 ]]; then
  CMD+=(--split-adaln)
fi
if [[ "$LEGACY_ADALN_GATHER" -eq 1 ]]; then
  CMD+=(--legacy-adaln-gather)
fi
if [[ -n "$AUDIO_VAE_PREC" ]]; then
  CMD+=(--audio-vae-inference-precision "$AUDIO_VAE_PREC")
fi

"${CMD[@]}" > "$LOG" 2>&1
echo "fl2va ($RESOLUTION) finished successfully, log: $LOG, artifacts: $ARTIFACT_DIR"
