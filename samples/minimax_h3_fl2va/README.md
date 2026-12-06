# MiniMax-H3 Multi-Model Upstream Sample (`t2va` / `fl2va` / `ref2va`)

Standalone C++20 multi-model pipeline sample that chains **all** MiniMax-H3 submodels end-to-end (`t2va` text-to-video+audio, `fl2va` first-frame-to-video+audio, `ref2va` multi-reference-image-to-video+audio, plus stage-isolated `--replay-transformer-only` / `--replay-audio-latent` modes) on Intel GPU (or CPU), built and executed **exclusively** against `openvino-upstream`.

- **Zero downstream dependencies**: does **not** link or invoke anything from `openvino.pipeline.mx`, `openvino.genai`, or `openvino_tokenizers`.
- **Out-of-tree standalone CMake project**: placed at `samples/minimax_h3_fl2va/` (`samples/CMakeLists.txt` only adds `cpp` and `c`), so OpenVINO's own CMake build is untouched.
- **Direct `ie_internal_opset` registration**: explicitly registers `ov::op::internal::RMS` and `ov::op::internal::RoPE` on `ov::Core`, avoiding loading `libopenvino_intel_cpu_plugin.so` on `--device GPU` runs just to deserialize internal ops (and also supporting `--gpu-only` builds).

## Submodels Chained (Staged Load -> Compile -> Infer -> Release)

1. **Stage 1a (`vision`)**: Qwen3-VL Vision Tower (`minimax_h3_shared_vision_*.xml`) with 2D `pos_embed` extracted from `__pos_embed_cache__`, bilinear `smart_resize`, and 2D rotary embeddings (0 images for `t2va`, 1 image for `fl2va`, 1..9 reference images for `ref2va`).
2. **Stage 1b (`tokenizer` + `text_encoder`)**: Pure C++ Qwen byte-level BPE tokenizer (parses `openvino_tokenizer.xml/.bin` or `tokenizer.json` directly) + truncated Qwen3-VL Text Encoder (`minimax_h3_shared_text_encoder_*.xml`) with `<Picture 1..K>: ` splicing, multi-block visual scatter, and multi-image 3D interleaved mRoPE.
3. **Stage 2 (`video_vae_encoder`)**: Encodes 0 (`t2va`), 1 (`fl2va`), or `K` (`ref2va`) condition images, samples latent posteriors (`TorchMt19937(42)` re-seeded fresh per image) + rectified-flow noise augmentation (`noise_engine(seed)`), and 2x2 patchifies into `condition_video_rows`.
4. **Stage 3 (`transformer`)**: 50-layer joint video+audio DiT (`fl2va` or `ref2va` family; unified `transformer` or `--split-adaln` `transformer_adaln` + `transformer_body`) with 3D RoPE, AdaLN/timestep gather indices, and shifted-sigma Euler scheduler.

   AdaLN structure is selectable with `--legacy-adaln-gather` (legacy per-block Gather IRs `transformer_legacygather[_adaln|_body]`; default is the segment-slice graph). It composes with `--split-adaln`, giving four transformer IR variants that can coexist in one unified IR dir; all `workflow_*.sh` scripts accept the flag. At startup the sample logs `transformer_adaln_graph=` and warns if the loaded IR disagrees with the flag.
5. **Stage 4 (`video_vae_decoder`)**: ViT3D temporal chunking + spatial tiling + linear cross-fade blending -> RGB frames.
6. **Stage 5 (`audio_vae_decoder`)**: Stereo waveform decoding -> PCM16 WAV + optional `ffmpeg` MP4 muxing.

## Build (After `openvino-upstream` Build Completes)

```bash
cd /home/ceciliapeng/openvino-upstream/samples/minimax_h3_fl2va
./build.sh
```

Produces `build/minimax_h3_fl2va_sample` (and convenience symlink `build/minimax_h3_sample`) with RPATH pointing only to `openvino-upstream/bin/intel64/Release`.

## 1. Small OOR-Safe GPU Runs (Recommended First)

Defaults to `64x64`, `24` frames @ `4` fps (`12` video latent frames, `65` audio latents), `2` steps, and `--vision-max-pixels 65536` (`256x256` -> `64` visual tokens/image) to avoid `CL_OUT_OF_RESOURCES`:

```bash
# Run all 3 tasks (t2va, fl2va, ref2va) sequentially at small OOR-safe shapes:
./run_small_gpu.sh

# Or run a single task:
./run_small_gpu.sh --task t2va
./run_small_gpu.sh --task fl2va
./run_small_gpu.sh --task ref2va --split-adaln
```

Every workflow script below also accepts `--small` (or `-r small`) to run its exact task/prompt with OOR-safe small dimensions!

### Audio VAE precision

The end-to-end `t2va`, `fl2va`, `ref2va`, and `run_small_gpu.sh` workflows default to `AUDIO_VAE_PREC=f32` and pass `--audio-vae-inference-precision f32` to the sample. This explicitly forces the Audio VAE decoder to use F32 inference precision on GPU instead of relying on the runtime's FP16 default. It is intended as a numerical-stability safeguard for FP16-overflow-sensitive operations in the Audio VAE, notably its Snake activations.

`--audio-vae-f32` is a convenience flag for the workflow scripts that expose it; the environment variable `AUDIO_VAE_PREC` can alternatively override or clear the setting. An empty value disables the submodel precision override:

```bash
AUDIO_VAE_PREC=f32 ./workflow_fl2va_int8_asym_gpu.sh
AUDIO_VAE_PREC= ./workflow_fl2va_int8_asym_gpu.sh
```

The precision override only affects Audio VAE decoding. It is unrelated to the Transformer memory-resident compilation and does not address the current Transformer `compile_transformer_body` failure. Transformer-only replay workflows use `--exit-after-transformer`, so they do not run or configure the Audio VAE decoder.

## 2. Upstream Counterparts of `workflow_{fl2va,ref2va,t2va}_int8_asym_gpu.sh*`

| Upstream Script | Downstream Counterpart | Notes |
| --- | --- | --- |
| `./workflow_fl2va_int8_asym_gpu.sh` | `workflow_fl2va_int8_asym_gpu.sh` | Single keyframe + prompt (`480p` default; supports `-r 768p\|480p\|small`, `--split-adaln`, `--audio-vae-f32`) |
| `./workflow_fl2va_int8_asym_gpu_replay_transformer_only.sh` | `fl2va_replay_transformer_only.sh` | Skips Vision + Text Encoder (`--replay-transformer-only` / `--dummy-tokens`) and exits after Stage 3 (`--exit-after-transformer`) |
| `./workflow_ref2va_int8_asym_gpu.sh` | `workflow_ref2va_int8_asym_gpu.sh` | Two reference images (`<Picture 1>`, `<Picture 2>`) + prompt (`768p` default; supports `-r 768p\|480p\|small`, `--split-adaln`, `--audio-vae-f32`) |
| `./workflow_ref2va_int8_asym_gpu_replay_transformer_only.sh` | `ref2va_replay_tranformer_only.sh` | Isolates 2-image Video VAE Encode + REF2VA Transformer (`--dump-memory-pool` sets `OV_GPU_DUMP_MEMORY_POOL=2`) |
| `./workflow_t2va_int8_asym_gpu.sh` | `workflow_t2va_int8_asym_gpu.sh` | Text-to-video+audio (`480p` default; supports `--audio-vae-f32` -> `--audio-vae-inference-precision f32`, `--split-adaln`, `--small`) |
| `./workflow_t2va_int8_asym_gpu_replay_transformer_only.sh` | `workflow_t2va_int8_asym_gpu_replay_transformer_only.sh` | Pure Transformer-only residency on GPU (`--dump-memory-pool` sets `OV_GPU_DUMP_MEMORY_POOL=2` + `OV_GPU_CONST_PROP_CHUNK_MB=2048`) |
