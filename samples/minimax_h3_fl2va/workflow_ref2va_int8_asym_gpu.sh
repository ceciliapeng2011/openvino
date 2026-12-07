#!/usr/bin/env bash
# Upstream counterpart of workflow_ref2va_int8_asym_gpu.sh using ONLY openvino-upstream binaries.
# Two reference images (<Picture 1>, <Picture 2>) + comic-book storyboard prompt.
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
BUNDLE_ASSETS_DIR="${BUNDLE_ASSETS_DIR:-/home/ceciliapeng/repos/pack_minimax_h3_bundle}"

REF_IMAGE_1="${REF_IMAGE_1:-$BUNDLE_ASSETS_DIR/red_superboy_on_city_roof.png}"
REF_IMAGE_2="${REF_IMAGE_2:-$BUNDLE_ASSETS_DIR/mecha_dragon_lightning.png}"
DEFAULT_PROMPT="Bold comic-book ink style, heavy linework, red and blue-black palette, night city. Use <Picture 1> and <Picture 2> as reference frames and maintain the character identity.
CUT 1: top-down view of the little boy superhero on the rooftop — red cape fluttering in the wind, hands planted on his hips, freckles and a cocky grin as he looks straight up into the camera. The camera slowly descends toward him as he delivers his line — as he speaks, comic-book graphic overlay text word by word in sync with his voice: \"GET READY TO\" - \"MEET\" — \"YOUR\" — \"MAKER\" — huge jagged comic lettering, white with heavy black outlines and red drop shadows, tilted at scrappy angles, until the three words hang stacked in the air above him between his face and the lens.
TRANSITION: a violent WHIP PAN off the rooftop that SMEARS the floating words away with it, motion-streaked —
CUT 2: low hero angle on the colossal black mech-kaiju towering over the skyline as it rears back and unleashes a GIANT terrifying ROAR — jaws wide with fangs, red eyes and chest-core flaring blinding bright, blue lightning arcing off its head, the roar's shockwave rippling dust and rattling windows down the buildings, comic-style speed-lines and ink splatter bursting from the impact of the sound. It leans INTO the camera as the roar peaks. Hold on the roar."
PROMPT="${PROMPT:-$DEFAULT_PROMPT}"

DEVICE="GPU"
SPLIT_ADALN=0
LEGACY_ADALN_GATHER=0
ALLOW_FL2VA_FALLBACK=0
RESOLUTION="${RESOLUTION:-768p}"
AUDIO_VAE_PREC="${AUDIO_VAE_PREC:-f32}"

usage() {
  echo "Usage: $0 [-d GPU|CPU] [--split-adaln] [--legacy-adaln-gather] [-r 768p|480p|small] [--small] [--allow-fl2va-transformer-fallback] [--audio-vae-f32]" >&2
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
    --allow-fl2va-transformer-fallback)
      ALLOW_FL2VA_FALLBACK=1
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
    NUM_FRAMES="${NUM_FRAMES:-124}"
    FPS="${FPS:-24}"
    STEPS="${STEPS:-5}"
    SEED="${SEED:-757358688}"
    ;;
  480p)
    WIDTH="${WIDTH:-864}"
    HEIGHT="${HEIGHT:-480}"
    NUM_FRAMES="${NUM_FRAMES:-124}"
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
    echo "Invalid resolution: $RESOLUTION (must be 768p, 480p, or small)" >&2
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
ARTIFACT_DIR="${ARTIFACT_DIR:-$SAMPLE_DIR/artifacts/ref2va_${RESOLUTION}_int8_asym.${DEVICE_TAG}.${SPLIT_TAG}}"
LOG="${LOG:-$ARTIFACT_DIR/ref2va_${RESOLUTION}_int8_asym.${DEVICE_TAG}.${SPLIT_TAG}.log}"
mkdir -p "$ARTIFACT_DIR"

if [[ ! -f "$REF_IMAGE_1" ]]; then
  echo "Reference image 1 not found: $REF_IMAGE_1" >&2
  exit 1
fi
if [[ ! -f "$REF_IMAGE_2" ]]; then
  echo "Reference image 2 not found: $REF_IMAGE_2" >&2
  exit 1
fi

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
  --task ref2va
  --reference-image "$REF_IMAGE_1"
  --reference-image "$REF_IMAGE_2"
  --width "$WIDTH" --height "$HEIGHT"
  --num-frames "$NUM_FRAMES"
  --num-inference-steps "$STEPS" --fps "$FPS" --seed "$SEED"
  --text-encoder-quant-mode int8_asym --text-encoder-backup-mode none
  --vision-quant-mode none
  --transformer-quant-mode int8_asym --transformer-backup-mode none
  --video-vae-quant-mode none --audio-vae-quant-mode none
  "${EXTRA_FLAGS[@]}"
  --prompt "$PROMPT"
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
if [[ "$ALLOW_FL2VA_FALLBACK" -eq 1 ]]; then
  CMD+=(--allow-fl2va-transformer-fallback)
fi

"${CMD[@]}" > "$LOG" 2>&1
echo "ref2va ($RESOLUTION) finished successfully, log: $LOG, artifacts: $ARTIFACT_DIR"
