#!/usr/bin/env bash
# Standalone out-of-tree build script for minimax_h3_fl2va_sample using ONLY openvino-upstream.
# Automatically matches build.ov.sh's build_RelWithDebInfo / build_Debug (or build/) directory.
set -euo pipefail

SAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OV_UPSTREAM_ROOT="$(cd "$SAMPLE_DIR/../.." && pwd)"
SAMPLE_BUILD_DIR="${SAMPLE_BUILD_DIR:-$SAMPLE_DIR/build}"

if [[ -z "${OV_BUILD_DIR:-}" ]]; then
  if [[ -f "$OV_UPSTREAM_ROOT/build_RelWithDebInfo/OpenVINOConfig.cmake" ]]; then
    OV_BUILD_DIR="$OV_UPSTREAM_ROOT/build_RelWithDebInfo"
  elif [[ -f "$OV_UPSTREAM_ROOT/build_Debug/OpenVINOConfig.cmake" ]]; then
    OV_BUILD_DIR="$OV_UPSTREAM_ROOT/build_Debug"
  else
    OV_BUILD_DIR="$OV_UPSTREAM_ROOT/build"
  fi
fi

if [[ ! -f "$OV_BUILD_DIR/OpenVINOConfig.cmake" ]]; then
  echo "ERROR: OpenVINOConfig.cmake not found in $OV_BUILD_DIR." >&2
  echo "Run '$OV_UPSTREAM_ROOT/build.ov.sh' first (or set OV_BUILD_DIR=/path/to/openvino-upstream/build_...)." >&2
  exit 1
fi

OV_CMAKE_TYPE="$(sed -n 's/^CMAKE_BUILD_TYPE:STRING=//p' "$OV_BUILD_DIR/CMakeCache.txt" | head -n1)"
OV_CMAKE_TYPE="${OV_CMAKE_TYPE:-Release}"
OV_BIN_DIR="${OV_BIN_DIR:-$OV_UPSTREAM_ROOT/bin/intel64/$OV_CMAKE_TYPE}"

echo "[build.sh] Using OpenVINO_DIR=$OV_BUILD_DIR (OV_BIN_DIR=$OV_BIN_DIR)"

# Ensure IR frontend and GPU plugin exist in the selected upstream build
NEED_OV_TARGETS=()
if [[ ! -f "$OV_BIN_DIR/libopenvino_ir_frontend.so" && ! -f "$OV_BIN_DIR/libopenvino_ir_frontendd.so" ]]; then
  NEED_OV_TARGETS+=(openvino_ir_frontend)
fi
if [[ ! -f "$OV_BIN_DIR/libopenvino_intel_gpu_plugin.so" && ! -f "$OV_BIN_DIR/libopenvino_intel_gpu_plugind.so" ]]; then
  NEED_OV_TARGETS+=(openvino_intel_gpu_plugin)
fi
if [[ ${#NEED_OV_TARGETS[@]} -gt 0 ]]; then
  echo "[build.sh] Building missing upstream targets in $OV_BUILD_DIR: ${NEED_OV_TARGETS[*]}"
  cmake --build "$OV_BUILD_DIR" --target "${NEED_OV_TARGETS[@]}" --parallel "$(nproc)"
fi

echo "[build.sh] Configuring standalone sample in $SAMPLE_BUILD_DIR"
cmake -S "$SAMPLE_DIR" -B "$SAMPLE_BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DOpenVINO_DIR="$OV_BUILD_DIR"

echo "[build.sh] Compiling minimax_h3_fl2va_sample"
cmake --build "$SAMPLE_BUILD_DIR" --config Release --parallel "$(nproc)"

echo "[build.sh] Built binary: $SAMPLE_BUILD_DIR/minimax_h3_fl2va_sample"
