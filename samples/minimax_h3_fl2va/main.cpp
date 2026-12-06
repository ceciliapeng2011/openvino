// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Standalone MiniMax-H3 multi-model pipeline sample built solely against upstream OpenVINO.
// Supports all 3 MiniMax-H3 tasks (fl2va, t2va, ref2va) + transformer/audio isolation replay modes,
// chaining submodels end-to-end on GPU (or CPU) with staged memory release:
//   Stage 1a: Qwen3-VL Vision Tower          (0 images for t2va, 1 for fl2va, N for ref2va)
//   Stage 1b: Truncated Qwen3-VL Text Encoder(minimax_h3_shared_text_encoder_*.xml)
//   Stage 2:  Video VAE Encoder              (0 frames for t2va, 1 for fl2va, N for ref2va)
//   Stage 3:  50-Layer DiT Transformer       (fl2va/ref2va unified or split adaln+body, Euler loop)
//   Stage 4:  Video VAE ViT3D Decoder        (temporal chunk + spatial tile + cross-fade)
//   Stage 5:  Audio VAE Decoder              (minimax_h3_shared_audio_vae_decoder_*.xml)

#include "bpe_tokenizer.hpp"
#include "media_io.hpp"
#include "minimax_h3_config.hpp"
#include "minimax_h3_math.hpp"

#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

#include <openvino/openvino.hpp>
#include <openvino/runtime/properties.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace minimax_h3_sample;

namespace {

double get_process_rss_mb() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
    return 0.0;
}

void log_rss(const std::string& label) {
    std::cout << "[MiniMax-H3 Upstream] rss_mb=" << std::fixed << std::setprecision(1) << get_process_rss_mb()
              << " at=" << label << std::endl;
}

std::string format_ms(double ms) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << ms;
    return oss.str();
}

std::string shape_str(const ov::Shape& s) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < s.size(); ++i) {
        if (i > 0)
            oss << ", ";
        oss << s[i];
    }
    oss << "]";
    return oss.str();
}

template <typename Fn>
auto run_stage(const std::string& stage_name, Fn&& fn) -> std::invoke_result_t<Fn> {
    const auto start = std::chrono::steady_clock::now();
    std::cout << "[MiniMax-H3 Upstream] stage=" << stage_name << " status=start" << std::endl;

    std::atomic<bool> done{false};
    std::mutex mtx;
    std::condition_variable cv;
    std::thread hb([&]() {
        std::unique_lock<std::mutex> lock(mtx);
        while (!done.load(std::memory_order_relaxed)) {
            if (cv.wait_for(lock, std::chrono::seconds(10), [&]() { return done.load(std::memory_order_relaxed); })) {
                break;
            }
            const auto now = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(now - start).count();
            std::cout << "[MiniMax-H3 Upstream] stage=" << stage_name << " status=running elapsed_ms=" << format_ms(ms)
                      << " rss_mb=" << std::fixed << std::setprecision(1) << get_process_rss_mb() << std::endl;
        }
    });

    auto finish = [&](const char* status) {
        done.store(true, std::memory_order_relaxed);
        cv.notify_one();
        hb.join();
        const auto end = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(end - start).count();
        std::cout << "[MiniMax-H3 Upstream] stage=" << stage_name << " status=" << status
                  << " elapsed_ms=" << format_ms(ms) << std::endl;
    };

    try {
        if constexpr (std::is_void_v<std::invoke_result_t<Fn>>) {
            std::forward<Fn>(fn)();
            finish("done");
        } else {
            auto res = std::forward<Fn>(fn)();
            finish("done");
            return res;
        }
    } catch (...) {
        finish("error");
        throw;
    }
}

struct CliOptions {
    fs::path model_dir;
    fs::path image_path;                      // single keyframe image for fl2va
    std::vector<fs::path> reference_images;   // 1..9 reference images for ref2va (CLI order = <Picture 1..K>)
    std::vector<std::string> synthetic_images;  // optional WxH (repeatable for ref2va) when running without PNGs
    fs::path artifact_dir = "./minimax_h3_upstream_artifact";
    std::string task = "fl2va";  // fl2va | t2va | ref2va
    bool task_explicit = false;
    std::string device = "GPU";
    std::string audio_vae_device;
    std::string prompt = "A sleek transparent gaming mouse glowing with blue and neon orange light on a dark desk.";
    int32_t width = 64;   // Small OOR-safe default (rounded to multiple of 32; pass 0 to derive from image[0])
    int32_t height = 64;  // Small OOR-safe default (rounded to multiple of 32; pass 0 to derive from image[0])
    int32_t num_frames = 24;
    bool num_frames_explicit = false;
    int32_t num_latent_frames = 5;   // Used when --num-frames is not explicitly set (>=3 required for token_drop=3)
    int32_t num_audio_latents = 32;  // Used when --num-frames is not explicitly set
    bool num_latent_frames_explicit = false;
    bool num_audio_latents_explicit = false;
    int32_t num_inference_steps = 2;  // Small OOR/smoke-friendly default
    int32_t fps = 4;
    uint32_t seed = 42;
    float keyframe_noise_aug = 0.999f;
    int64_t vision_min_pixels = 0;  // 0 = use preprocessor_config.json (or clamp to vision_max_pixels)
    int64_t vision_max_pixels = 0;  // 0 = use preprocessor_config.json; e.g. 65536 caps at 256x256 (64 visual tokens)
    bool split_adaln = false;
    bool legacy_adaln_gather = false;
    bool allow_fl2va_transformer_fallback = false;
    bool allow_any_duration = false;
    bool keep_video_frames = false;
    bool no_debug_dumps = false;
    std::string mux_mode = "auto";  // auto | off | required

    // Debug / stage-isolation replay options (matching *_replay_transformer_only.sh workflows)
    fs::path replay_transformer_only;
    int32_t dummy_text_tokens = 0;
    bool exit_after_transformer = false;
    fs::path replay_audio_latent;
    fs::path load_video_noise;
    fs::path load_audio_noise;

    std::string inference_precision;
    std::string text_encoder_inference_precision;
    std::string transformer_inference_precision;
    std::string video_vae_inference_precision;
    std::string audio_vae_inference_precision;

    // Optional IR stem quant-tag hints (accepted for workflow_*_int8_asym_gpu.sh CLI compatibility)
    std::string text_encoder_quant_mode = "int8_asym";
    std::string text_encoder_backup_mode = "none";
    int text_encoder_group_size = 128;
    std::string vision_quant_mode = "none";
    std::string vision_backup_mode = "none";
    int vision_group_size = 128;
    std::string transformer_quant_mode = "int8_asym";
    std::string transformer_backup_mode = "none";
    int transformer_group_size = 128;
    std::string video_vae_quant_mode = "none";
    std::string audio_vae_quant_mode = "none";
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " --model-dir <unified_ir_bundle> [options]\n\n"
        << "Core options:\n"
        << "  --model-dir <dir>             Path to MiniMax-H3 unified OpenVINO IR bundle\n"
        << "  --task <fl2va|t2va|ref2va>    Pipeline task (default: fl2va, or ref2va if --reference-image set)\n"
        << "  --image <path>                Conditioning keyframe image for fl2va (PNG/JPG/PPM)\n"
        << "  --reference-image <path>      Reference image for ref2va (repeatable 1..9, order = <Picture 1..K>)\n"
        << "  --synthetic-image <WxH>       Generate an in-memory WxH RGB image (repeatable for ref2va)\n"
        << "  --prompt <text>               Text prompt\n"
        << "  --device <GPU|CPU>            Target OpenVINO device (default: GPU)\n"
        << "  --audio-vae-device <dev>      Optional device override for Audio VAE decoder\n"
        << "  --artifact-dir <dir>          Output directory for WAV/PPM/MP4/JSON/BIN artifacts\n\n"
        << "Resolution / workset options (small defaults to avoid GPU OOR):\n"
        << "  --width <n>                   Output width, aligned to multiple of 32 (default: 64; 0 = image[0])\n"
        << "  --height <n>                  Output height, aligned to multiple of 32 (default: 64; 0 = image[0])\n"
        << "  --num-frames <n>              Requested pixel frame count (aligns to VAE chunk schedule)\n"
        << "  --num-latent-frames <n>       Direct target video VAE latent frame count (>=3, default: 5)\n"
        << "  --num-audio-latents <n>       Direct mono audio VAE latent count (default: 32)\n"
        << "  --vision-max-pixels <n>       Cap Qwen3-VL vision resize pixels to avoid OOR (e.g. 65536)\n"
        << "  --vision-min-pixels <n>       Override Qwen3-VL vision min_pixels\n"
        << "  --num-inference-steps <n>     Sigma grid size (>1, actual steps = n-1; default: 2)\n"
        << "  --fps <n>                     Output video FPS (default: 4)\n"
        << "  --seed <n>                    PRNG seed (default: 42)\n"
        << "  --legacy-adaln-gather         Use the legacy per-block AdaLN Gather transformer IRs\n"
        << "                                (transformer_legacygather[_adaln|_body]); composes with --split-adaln\n"
        << "  --split-adaln                 Run split transformer_adaln (precompute all steps & release) -> body\n"
        << "  --allow-fl2va-transformer-fallback  Allow ref2va smoke runs to fall back to fl2va transformer IRs\n"
        << "  --inference-precision <type>  Optional ov::hint::inference_precision (e.g. f16, bf16, f32)\n"
        << "  --<submodel>-inference-precision <type>  Per-submodel override (text-encoder, transformer,\n"
        << "                                           video-vae, audio-vae)\n"
        << "  --mux <auto|off|required>     ffmpeg MP4 mux mode (default: auto)\n"
        << "  --keep-video-frames           Keep per-frame PPM files after MP4 muxing\n\n"
        << "Isolation / replay options:\n"
        << "  --replay-transformer-only <f> Skip vision + text encoder and load <task>_debug_text_hidden_states.bin\n"
        << "  --dummy-text-tokens <n>       Skip vision + text encoder and synthesize (1, n, 5120) text_embeds\n"
        << "  --exit-after-transformer      Exit right after Stage 3 transformer releases memory\n"
        << "  --replay-audio-latent <f>     Skip Stages 1..4 and decode <task>_debug_target_audio_latent.bin\n"
        << "  --load-video-noise <f>        Load initial target video noise (num_target_video_rows, 96) f32 .bin\n"
        << "  --load-audio-noise <f>        Load initial target audio noise (num_audio_rows, 32) f32 .bin\n"
        << "  --no-debug-dumps              Skip writing <task>_debug_*.bin tensors under --artifact-dir\n";
}

std::string quant_suffix_hint(const std::string& mode, const std::string& backup, int group_size) {
    if (mode.empty() || mode == "none") {
        return "";
    }
    const std::string eff_backup = backup.empty() ? mode : backup;
    return "_q" + mode + "_b" + eff_backup + "_g" + std::to_string(group_size);
}

CliOptions parse_cli(int argc, char** argv) {
    CliOptions opts;
    auto take = [&](int& i, const std::string& flag) -> std::string {
        if (i + 1 >= argc) {
            throw std::runtime_error("Missing value for " + flag);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--model-dir" || arg == "--checkpoint") {
            opts.model_dir = take(i, arg);
        } else if (arg == "--dump-ir-dir" || arg == "--video-codec" || arg == "--audio-codec") {
            (void)take(i, arg);  // accepted for workflow CLI compatibility
        } else if (arg == "--image") {
            opts.image_path = take(i, arg);
        } else if (arg == "--reference-image") {
            opts.reference_images.emplace_back(take(i, arg));
        } else if (arg == "--synthetic-image") {
            opts.synthetic_images.push_back(take(i, arg));
        } else if (arg == "--artifact-dir") {
            opts.artifact_dir = take(i, arg);
        } else if (arg == "--task") {
            opts.task = take(i, arg);
            opts.task_explicit = true;
        } else if (arg == "--device" || arg == "-d") {
            opts.device = take(i, arg);
        } else if (arg == "--audio-vae-device") {
            opts.audio_vae_device = take(i, arg);
        } else if (arg == "--prompt") {
            opts.prompt = take(i, arg);
        } else if (arg == "--width") {
            opts.width = std::stoi(take(i, arg));
        } else if (arg == "--height") {
            opts.height = std::stoi(take(i, arg));
        } else if (arg == "--num-frames") {
            opts.num_frames = std::stoi(take(i, arg));
            opts.num_frames_explicit = true;
        } else if (arg == "--num-latent-frames") {
            opts.num_latent_frames = std::stoi(take(i, arg));
            opts.num_latent_frames_explicit = true;
        } else if (arg == "--num-audio-latents") {
            opts.num_audio_latents = std::stoi(take(i, arg));
            opts.num_audio_latents_explicit = true;
        } else if (arg == "--num-inference-steps") {
            opts.num_inference_steps = std::stoi(take(i, arg));
        } else if (arg == "--fps") {
            opts.fps = std::stoi(take(i, arg));
        } else if (arg == "--seed") {
            opts.seed = static_cast<uint32_t>(std::stoul(take(i, arg)));
        } else if (arg == "--keyframe-noise-aug") {
            opts.keyframe_noise_aug = std::stof(take(i, arg));
        } else if (arg == "--vision-min-pixels") {
            opts.vision_min_pixels = std::stoll(take(i, arg));
        } else if (arg == "--vision-max-pixels") {
            opts.vision_max_pixels = std::stoll(take(i, arg));
        } else if (arg == "--legacy-adaln-gather") {
            opts.legacy_adaln_gather = true;
        } else if (arg == "--split-adaln") {
            opts.split_adaln = true;
        } else if (arg == "--allow-fl2va-transformer-fallback") {
            opts.allow_fl2va_transformer_fallback = true;
        } else if (arg == "--allow-any-duration") {
            opts.allow_any_duration = true;
        } else if (arg == "--keep-video-frames") {
            opts.keep_video_frames = true;
        } else if (arg == "--no-debug-dumps") {
            opts.no_debug_dumps = true;
        } else if (arg == "--mux") {
            opts.mux_mode = take(i, arg);
        } else if (arg == "--replay-transformer-only") {
            opts.replay_transformer_only = take(i, arg);
        } else if (arg == "--dummy-text-tokens") {
            opts.dummy_text_tokens = std::stoi(take(i, arg));
        } else if (arg == "--exit-after-transformer") {
            opts.exit_after_transformer = true;
        } else if (arg == "--replay-audio-latent") {
            opts.replay_audio_latent = take(i, arg);
        } else if (arg == "--load-video-noise") {
            opts.load_video_noise = take(i, arg);
        } else if (arg == "--load-audio-noise") {
            opts.load_audio_noise = take(i, arg);
        } else if (arg == "--inference-precision") {
            opts.inference_precision = take(i, arg);
        } else if (arg == "--text-encoder-inference-precision") {
            opts.text_encoder_inference_precision = take(i, arg);
        } else if (arg == "--transformer-inference-precision") {
            opts.transformer_inference_precision = take(i, arg);
        } else if (arg == "--video-vae-inference-precision") {
            opts.video_vae_inference_precision = take(i, arg);
        } else if (arg == "--audio-vae-inference-precision") {
            opts.audio_vae_inference_precision = take(i, arg);
        } else if (arg == "--text-encoder-quant-mode") {
            opts.text_encoder_quant_mode = take(i, arg);
        } else if (arg == "--text-encoder-backup-mode") {
            opts.text_encoder_backup_mode = take(i, arg);
        } else if (arg == "--text-encoder-group-size") {
            opts.text_encoder_group_size = std::stoi(take(i, arg));
        } else if (arg == "--vision-quant-mode") {
            opts.vision_quant_mode = take(i, arg);
        } else if (arg == "--vision-backup-mode") {
            opts.vision_backup_mode = take(i, arg);
        } else if (arg == "--vision-group-size") {
            opts.vision_group_size = std::stoi(take(i, arg));
        } else if (arg == "--transformer-quant-mode") {
            opts.transformer_quant_mode = take(i, arg);
        } else if (arg == "--transformer-backup-mode") {
            opts.transformer_backup_mode = take(i, arg);
        } else if (arg == "--transformer-group-size") {
            opts.transformer_group_size = std::stoi(take(i, arg));
        } else if (arg == "--video-vae-quant-mode") {
            opts.video_vae_quant_mode = take(i, arg);
        } else if (arg == "--audio-vae-quant-mode") {
            opts.audio_vae_quant_mode = take(i, arg);
        } else if (arg == "--no-ir-cache-dump" || arg == "--require-ir-cache") {
            // No-op flags accepted for drop-in CLI compatibility with workflow_*_int8_asym_gpu.sh
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }

    if (!opts.task_explicit && !opts.reference_images.empty()) {
        opts.task = "ref2va";
    }

    if (opts.model_dir.empty()) {
        print_usage(argv[0]);
        throw std::runtime_error("--model-dir is required");
    }
    if (opts.task != "fl2va" && opts.task != "t2va" && opts.task != "ref2va") {
        throw std::runtime_error("--task must be fl2va, t2va, or ref2va");
    }
    if (opts.replay_audio_latent.empty()) {
        if (opts.task == "fl2va" && opts.image_path.empty() && opts.synthetic_images.empty()) {
            throw std::runtime_error("fl2va requires --image <path> or --synthetic-image <WxH>");
        }
        if (opts.task == "ref2va" && opts.reference_images.empty() && opts.synthetic_images.empty()) {
            throw std::runtime_error("ref2va requires at least one --reference-image <path> or --synthetic-image <WxH>");
        }
        if (opts.task == "ref2va" && (opts.reference_images.size() + opts.synthetic_images.size() > 9)) {
            throw std::runtime_error("ref2va supports at most 9 reference images");
        }
        if (opts.task == "t2va" && (opts.width <= 0 || opts.height <= 0)) {
            throw std::runtime_error("t2va requires positive --width and --height");
        }
    }
    if (opts.num_inference_steps <= 1) {
        throw std::runtime_error("--num-inference-steps must be > 1");
    }
    if (!opts.replay_transformer_only.empty() && opts.dummy_text_tokens > 0) {
        throw std::runtime_error("--replay-transformer-only and --dummy-text-tokens are mutually exclusive");
    }
    return opts;
}

void write_tensor_bin(const fs::path& path, const ov::Tensor& tensor) {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open debug tensor output file: " + path.string());
    }
    out.write(static_cast<const char*>(tensor.data()), static_cast<std::streamsize>(tensor.get_byte_size()));
    if (!out.good()) {
        throw std::runtime_error("Failed while writing debug tensor file: " + path.string());
    }
}

ov::Tensor load_raw_f32_tensor(const fs::path& path, const ov::Shape& shape, const std::string& flag_name) {
    ov::Tensor t(ov::element::f32, shape);
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open " + flag_name + " file: " + path.string());
    }
    const auto fsize = static_cast<size_t>(in.tellg());
    if (fsize != t.get_byte_size()) {
        throw std::runtime_error(flag_name + " byte size mismatch for " + path.string() + ": expected " +
                                 std::to_string(t.get_byte_size()) + " bytes for shape " + shape_str(shape) +
                                 ", got " + std::to_string(fsize));
    }
    in.seekg(0, std::ios::beg);
    in.read(static_cast<char*>(t.data()), static_cast<std::streamsize>(t.get_byte_size()));
    if (!in.good()) {
        throw std::runtime_error("Failed reading " + flag_name + " file: " + path.string());
    }
    return t;
}

ov::Tensor load_replayed_text_hidden_states(const fs::path& path, int32_t hidden_size) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open --replay-transformer-only file: " + path.string());
    }
    const auto fsize = static_cast<size_t>(in.tellg());
    const size_t row_bytes = static_cast<size_t>(hidden_size) * sizeof(float);
    if (fsize == 0 || row_bytes == 0 || (fsize % row_bytes) != 0) {
        throw std::runtime_error("Invalid --replay-transformer-only file size (" + std::to_string(fsize) +
                                 " bytes) for hidden_size=" + std::to_string(hidden_size) + ": " + path.string());
    }
    const size_t num_tokens = fsize / row_bytes;
    ov::Tensor t(ov::element::f32, ov::Shape{1, num_tokens, static_cast<size_t>(hidden_size)});
    in.seekg(0, std::ios::beg);
    in.read(static_cast<char*>(t.data()), static_cast<std::streamsize>(fsize));
    if (!in.good()) {
        throw std::runtime_error("Failed reading --replay-transformer-only file: " + path.string());
    }
    return t;
}

ov::Tensor make_dummy_text_hidden_states(uint32_t seed, int32_t num_tokens, int32_t hidden_size) {
    if (num_tokens <= 0 || hidden_size <= 0) {
        throw std::runtime_error("--dummy-text-tokens requires positive token count and hidden_size");
    }
    const size_t count = static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size);
    const size_t aligned = ((count + 15u) / 16u) * 16u;
    std::vector<float> buf(aligned, 0.0f);
    TorchMt19937 rng(static_cast<uint64_t>(seed));
    torch_randn_fill(rng, buf.data(), aligned);
    ov::Tensor t(ov::element::f32, ov::Shape{1, static_cast<size_t>(num_tokens), static_cast<size_t>(hidden_size)});
    float* dst = t.data<float>();
    for (size_t i = 0; i < count; ++i) {
        dst[i] = buf[i] * 0.02f;
    }
    return t;
}

ov::Tensor parse_and_make_synthetic_image(const std::string& spec, size_t variant_idx = 0) {
    const auto xpos = spec.find('x');
    if (xpos == std::string::npos) {
        throw std::runtime_error("--synthetic-image expects WxH (e.g. 128x128), got: " + spec);
    }
    const size_t sw = static_cast<size_t>(std::stoul(spec.substr(0, xpos)));
    const size_t sh = static_cast<size_t>(std::stoul(spec.substr(xpos + 1)));
    auto img = make_synthetic_image_rgb_u8(sw, sh);
    if (variant_idx > 0) {
        // Rotate RGB channels on subsequent synthetic reference images so Picture 1 and Picture 2 differ.
        uint8_t* p = img.data<uint8_t>();
        const size_t pixels = sw * sh;
        const size_t shift = variant_idx % 3;
        for (size_t i = 0; i < pixels; ++i) {
            const uint8_t c0 = p[i * 3 + 0];
            const uint8_t c1 = p[i * 3 + 1];
            const uint8_t c2 = p[i * 3 + 2];
            if (shift == 1) {
                p[i * 3 + 0] = c1;
                p[i * 3 + 1] = c2;
                p[i * 3 + 2] = c0;
            } else if (shift == 2) {
                p[i * 3 + 0] = c2;
                p[i * 3 + 1] = c0;
                p[i * 3 + 2] = c1;
            }
        }
    }
    return img;
}

ov::AnyMap make_compile_props(const std::string& submodel_prec, const std::string& global_prec) {
    ov::AnyMap props;
    const std::string eff = submodel_prec.empty() ? global_prec : submodel_prec;
    if (!eff.empty()) {
        props.emplace(ov::hint::inference_precision.name(), ov::element::Type(eff));
    }
    return props;
}

std::shared_ptr<ov::Model> read_ir_model(
    ov::Core& core, const fs::path& xml_path, const std::string& label, const std::string& extra_hint = "") {
    if (xml_path.empty() || !fs::exists(xml_path)) {
        std::string msg = "Missing IR XML for " + label + ": " +
                          (xml_path.empty() ? std::string("<not found in bundle>") : xml_path.string());
        if (!extra_hint.empty()) {
            msg += " (" + extra_hint + ")";
        }
        throw std::runtime_error(msg);
    }
    fs::path bin_path = xml_path;
    bin_path.replace_extension(".bin");
    if (!fs::exists(bin_path)) {
        throw std::runtime_error("Missing IR BIN for " + label + ": " + bin_path.string());
    }
    return run_stage("read_ir_" + xml_path.stem().string(), [&]() {
        std::cout << "[IR] " << label << ": " << xml_path << "\n";
        return core.read_model(xml_path.string(), bin_path.string());
    });
}

// Reports which AdaLN structure a loaded unified/body transformer IR has: the legacy per-block
// Gather graph consumes adaln_gather_indices; the segment-slice graph leaves it unused.
void log_transformer_adaln_graph_shape(const std::shared_ptr<ov::Model>& model, bool expect_legacy_gather) {
    bool found = false;
    size_t consumers = 0;
    for (const auto& param : model->get_parameters()) {
        if (param->get_friendly_name() == "adaln_gather_indices") {
            found = true;
            consumers = param->get_output_target_inputs(0).size();
            break;
        }
    }
    const bool is_legacy = found && consumers > 0;
    std::cout << "[MiniMax-H3 Upstream] transformer_adaln_graph="
              << (is_legacy ? "legacy_per_block_gather" : "segment_slice_fix_active")
              << " adaln_gather_indices_consumers=" << (found ? std::to_string(consumers) : "param_not_found") << "\n";
    if (is_legacy != expect_legacy_gather) {
        std::cout << "[MiniMax-H3 Upstream] WARNING: loaded transformer graph is "
                  << (is_legacy ? "legacy_per_block_gather" : "segment_slice") << " but --legacy-adaln-gather was "
                  << (expect_legacy_gather ? "set" : "not set") << " -- check the IR bundle\n";
    }
}

}  // namespace

int main(int argc, char** argv) try {
    {
        const ov::Version v = ov::get_openvino_version();
        std::cout << "[MiniMax-H3 Upstream] ov::get_openvino_version(): " << (v.buildNumber ? v.buildNumber : "unknown")
                  << " (" << (v.description ? v.description : "") << ")\n";
    }

    const CliOptions opts = parse_cli(argc, argv);

    // Initialize upstream OpenVINO Core and explicitly register ie_internal_opset ops (RMS, RoPE).
    // Why needed even when ENABLE_INTEL_CPU=ON (as in build.ov.sh):
    //   1) ov::get_available_opsets() (src/core/src/opsets/opset.cpp) only registers opset1..opset17,
    //      NOT "ie_internal_opset".
    //   2) libopenvino_intel_gpu_plugin.so does NOT export OPENVINO_CREATE_EXTENSIONS; only
    //      libopenvino_intel_cpu_plugin.so (src/plugins/intel_cpu/src/extension.cpp) exports RMS/RoPE.
    //   3) Downstream singleton_core() implicitly relied on calling core.get_versions("CPU") even on
    //      --device GPU runs just to trigger CPU plugin's extension registration. Registering RMS/RoPE
    //      directly from libopenvino.so avoids loading the entire CPU plugin on GPU runs and also works
    //      with `./build.ov.sh ... --gpu-only` or ENABLE_INTEL_CPU=OFF builds.
    ov::Core core;
    core.add_extension<ov::op::internal::RMS>();
    core.add_extension<ov::op::internal::RoPE>();

    const std::string audio_device = opts.audio_vae_device.empty() ? opts.device : opts.audio_vae_device;
    if (!opts.replay_audio_latent.empty()) {
        (void)core.get_versions(audio_device);
    } else {
        (void)core.get_versions(opts.device);
        if (audio_device != opts.device) {
            (void)core.get_versions(audio_device);
        }
    }

    const auto paths = UnifiedIrBundlePaths::resolve(
        opts.model_dir,
        opts.task,
        opts.split_adaln,
        opts.legacy_adaln_gather,
        opts.allow_fl2va_transformer_fallback,
        quant_suffix_hint(
            opts.text_encoder_quant_mode, opts.text_encoder_backup_mode, opts.text_encoder_group_size),
        quant_suffix_hint(opts.vision_quant_mode, opts.vision_backup_mode, opts.vision_group_size),
        quant_suffix_hint(
            opts.transformer_quant_mode, opts.transformer_backup_mode, opts.transformer_group_size),
        quant_suffix_hint(opts.video_vae_quant_mode, "none", 128),
        quant_suffix_hint(opts.audio_vae_quant_mode, "none", 128));

    if (paths.used_fl2va_transformer_fallback) {
        std::cout << "[MiniMax-H3 Upstream] WARNING: ref2va transformer IR was partially/fully missing under "
                  << (paths.root / "diffusion_models")
                  << "; fell back to fl2va transformer IR because --allow-fl2va-transformer-fallback was set\n";
    }

    const auto text_cfg = MiniMaxH3TextEncoderConfig::from_json_file(paths.text_encoder_cfg);
    auto text_prep_cfg = VisionPreprocessConfig::from_json_file(paths.text_preprocess_cfg);
    if (opts.vision_min_pixels > 0) {
        text_prep_cfg.min_pixels = opts.vision_min_pixels;
    }
    if (opts.vision_max_pixels > 0) {
        text_prep_cfg.max_pixels = opts.vision_max_pixels;
        text_prep_cfg.min_pixels = std::min(text_prep_cfg.min_pixels, text_prep_cfg.max_pixels);
    }
    const auto transformer_cfg = MiniMaxH3TransformerConfig::from_json_file(paths.transformer_cfg);
    const auto video_vae_cfg =
        MiniMaxH3VideoVaeConfig::from_json_files(paths.video_vae_wrapper_cfg, paths.video_vae_source_cfg);
    const auto audio_vae_cfg = MiniMaxH3AudioVaeConfig::from_json_file(paths.audio_vae_cfg);

    // Resolve latent frame counts
    int32_t num_target_latent_frames = opts.num_latent_frames;
    int32_t num_audio_latents = opts.num_audio_latents;
    if (opts.num_frames_explicit) {
        const int32_t tokens_chunk_size =
            (video_vae_cfg.clip_length + video_vae_cfg.patch_size_t - 1) / video_vae_cfg.patch_size_t;
        const int32_t aligned_frames =
            align_num_frames(opts.num_frames, video_vae_cfg.clip_length, tokens_chunk_size);
        num_target_latent_frames =
            video_latent_num_frames(aligned_frames, video_vae_cfg.clip_length, tokens_chunk_size);
        num_audio_latents = audio_latent_num_frames(aligned_frames);
        std::cout << "[MiniMax-H3 Upstream] --num-frames " << opts.num_frames
                  << " -> aligned_num_frames=" << aligned_frames
                  << ", num_latent_frames=" << num_target_latent_frames
                  << ", num_audio_latents=" << num_audio_latents << "\n";
        const float duration_s = static_cast<float>(aligned_frames) / static_cast<float>(std::max(1, opts.fps));
        if (!opts.allow_any_duration && (duration_s < 5.0f || duration_s > 15.0f)) {
            throw std::runtime_error("Aligned duration " + std::to_string(duration_s) +
                                     "s is outside [5, 15]s window (adjust --fps/--num-frames or pass "
                                     "--allow-any-duration)");
        }
    }

    fs::create_directories(opts.artifact_dir);
    log_rss("start");

    const auto text_props = make_compile_props(opts.text_encoder_inference_precision, opts.inference_precision);
    auto transformer_props = make_compile_props(opts.transformer_inference_precision, opts.inference_precision);
    if (opts.device.rfind("GPU", 0) == 0) {
        // The text tokens contain "massive activations" (|x| up to ~2e4, and the condition_proj output reaches
        // ~1e5) that overflow FP16 into +/-Inf; the following RMS turns them into NaN and the whole latent
        // becomes NaN (black video, silent audio). Keep RMS and the subgraphs feeding it in FP32.
        transformer_props["GPU_KEEP_RMS_IN_FP32"] = true;
    }
    const auto video_vae_props = make_compile_props(opts.video_vae_inference_precision, opts.inference_precision);
    const auto audio_vae_props = make_compile_props(opts.audio_vae_inference_precision, opts.inference_precision);

    // Isolated Stage 5 replay path (--replay-audio-latent)
    if (!opts.replay_audio_latent.empty()) {
        const ov::Tensor loaded_audio_rows = load_raw_f32_tensor(
            opts.replay_audio_latent,
            ov::Shape{static_cast<size_t>(num_audio_latents) * 2, static_cast<size_t>(audio_vae_cfg.latent_channels)},
            "--replay-audio-latent");
        ov::Tensor audio_latents_batched(
            ov::element::f32,
            ov::Shape{2, static_cast<size_t>(audio_vae_cfg.latent_channels), static_cast<size_t>(num_audio_latents)});
        const float* rsrc = loaded_audio_rows.data<const float>();
        float* bdst = audio_latents_batched.data<float>();
        for (int32_t ch = 0; ch < 2; ++ch) {
            for (int32_t t = 0; t < num_audio_latents; ++t) {
                const size_t row = static_cast<size_t>(ch) * num_audio_latents + t;
                for (int32_t c = 0; c < audio_vae_cfg.latent_channels; ++c) {
                    bdst[(static_cast<size_t>(ch) * audio_vae_cfg.latent_channels + c) * num_audio_latents + t] =
                        rsrc[row * audio_vae_cfg.latent_channels + c];
                }
            }
        }
        auto adec_model = read_ir_model(core, paths.audio_vae_decoder_xml, "audio_vae_decoder");
        auto adec_compiled = run_stage("compile_audio_vae_decoder", [&]() {
            return core.compile_model(adec_model, audio_device, audio_vae_props);
        });
        adec_model.reset();
        auto adec_req = adec_compiled.create_infer_request();
        adec_req.set_tensor("audio_latents", audio_latents_batched);
        run_stage("infer_audio_vae_decoder", [&]() { adec_req.infer(); });
        const auto wf = adec_req.get_tensor("audio_waveform");
        const size_t num_samples = wf.get_shape().back();
        ov::Tensor audio_channels_out(ov::element::f32, ov::Shape{2, num_samples});
        std::memcpy(audio_channels_out.data(), wf.data(), audio_channels_out.get_byte_size());
        const fs::path audio_wav = opts.artifact_dir / (opts.task + "_audio.wav");
        write_wav_from_tensor(audio_wav, audio_channels_out, audio_vae_cfg.sampling_rate);
        std::cout << "[MiniMax-H3 Upstream] --replay-audio-latent wrote " << audio_wav << " shape="
                  << shape_str(audio_channels_out.get_shape()) << "\n";
        return 0;
    }

    // Load or synthesize condition/reference image(s): 0 for t2va, 1 for fl2va, 1..9 for ref2va
    std::vector<ov::Tensor> image_tensors;
    if (opts.task == "fl2va") {
        if (!opts.synthetic_images.empty()) {
            image_tensors.push_back(parse_and_make_synthetic_image(opts.synthetic_images.front(), 0));
        } else {
            image_tensors.push_back(load_image_rgb_u8(opts.image_path));
        }
    } else if (opts.task == "ref2va") {
        for (const auto& ref_path : opts.reference_images) {
            image_tensors.push_back(load_image_rgb_u8(ref_path));
        }
        for (size_t si = 0; si < opts.synthetic_images.size(); ++si) {
            image_tensors.push_back(parse_and_make_synthetic_image(opts.synthetic_images[si], si));
        }
    }
    const int32_t num_images = static_cast<int32_t>(image_tensors.size());
    for (int32_t i = 0; i < num_images; ++i) {
        std::cout << "[MiniMax-H3 Upstream] image[" << i
                  << "]_shape=" << shape_str(image_tensors[static_cast<size_t>(i)].get_shape()) << "\n";
    }

    const int32_t video_patch_spatial = transformer_cfg.patch_size.size() > 1 ? transformer_cfg.patch_size[1] : 2;
    const int32_t align = 16 * std::max(1, video_patch_spatial);
    const int32_t raw_h =
        (opts.height > 0) ? opts.height : static_cast<int32_t>(image_tensors.front().get_shape()[1]);
    const int32_t raw_w =
        (opts.width > 0) ? opts.width : static_cast<int32_t>(image_tensors.front().get_shape()[2]);
    const int32_t pixel_height = std::max(align, (raw_h / align) * align);
    const int32_t pixel_width = std::max(align, (raw_w / align) * align);
    const int32_t latent_height = pixel_height / 16;
    const int32_t latent_width = pixel_width / 16;
    const int32_t target_grid_h = latent_height / video_patch_spatial;
    const int32_t target_grid_w = latent_width / video_patch_spatial;
    const int32_t num_condition_video_rows = num_images * target_grid_h * target_grid_w;
    const int32_t num_target_video_rows = target_grid_h * target_grid_w * num_target_latent_frames;
    const int32_t num_audio_rows = num_audio_latents * 2;

    std::cout << "[MiniMax-H3 Upstream] split_adaln=" << (opts.split_adaln ? "true" : "false")
              << " legacy_adaln_gather=" << (opts.legacy_adaln_gather ? "true" : "false") << "\n";
    std::cout << "[MiniMax-H3 Upstream] task=" << opts.task << ", device=" << opts.device
              << ", num_images=" << num_images << ", pixel_grid=" << pixel_height << "x" << pixel_width
              << ", vae_latent_grid=" << latent_height << "x" << latent_width << ", target_grid=" << target_grid_h
              << "x" << target_grid_w << ", cond_video_rows=" << num_condition_video_rows
              << ", target_video_rows=" << num_target_video_rows << ", audio_rows=" << num_audio_rows << "\n";

    // =========================================================================
    // Stage 1a + 1b: Vision Tower (per image) + Tokenizer + Text Encoder
    //                (or skipped completely under --replay-transformer-only / --dummy-text-tokens)
    // =========================================================================
    ov::Tensor text_hidden_states;
    int32_t num_tokens = 0;
    int32_t image_token_start = 0;
    if (!opts.replay_transformer_only.empty()) {
        text_hidden_states = load_replayed_text_hidden_states(opts.replay_transformer_only, text_cfg.text.hidden_size);
        num_tokens = static_cast<int32_t>(text_hidden_states.get_shape()[1]);
        image_token_start = num_tokens;
        std::cout << "[MiniMax-H3 Upstream] --replay-transformer-only: loaded text_hidden_states from "
                  << opts.replay_transformer_only << " (num_tokens=" << num_tokens
                  << "), vision + text encoder skipped\n";
    } else if (opts.dummy_text_tokens > 0) {
        text_hidden_states =
            make_dummy_text_hidden_states(opts.seed, opts.dummy_text_tokens, text_cfg.text.hidden_size);
        num_tokens = opts.dummy_text_tokens;
        image_token_start = num_tokens;
        std::cout << "[MiniMax-H3 Upstream] --dummy-text-tokens: synthesized text_hidden_states shape="
                  << shape_str(text_hidden_states.get_shape()) << ", vision + text encoder skipped\n";
    } else {
        std::vector<int32_t> vision_grid_h_per_image(static_cast<size_t>(num_images), 0);
        std::vector<int32_t> vision_grid_w_per_image(static_cast<size_t>(num_images), 0);
        std::vector<int64_t> num_visual_tokens_per_image(static_cast<size_t>(num_images), 0);
        std::vector<ov::Tensor> visual_embeds_compact_per_image(static_cast<size_t>(num_images));

        if (num_images > 0) {
            auto vision_model = read_ir_model(core, paths.vision_xml, "vision");
            auto pos_embed_opt = extract_pos_embed_from_vision_model(vision_model);
            if (!pos_embed_opt) {
                throw std::runtime_error("Cached vision IR does not contain __pos_embed_cache__ constant");
            }
            auto vision_compiled = run_stage("compile_vision", [&]() {
                return core.compile_model(vision_model, opts.device, text_props);
            });
            vision_model.reset();

            for (int32_t i = 0; i < num_images; ++i) {
                const std::string tag = (num_images == 1) ? "" : ("_image_" + std::to_string(i));
                auto vision_in = run_stage("vision_preprocess" + tag, [&]() {
                    return preprocess_qwen3vl_vision(
                        image_tensors[static_cast<size_t>(i)], *pos_embed_opt, text_cfg.vision, text_prep_cfg);
                });
                vision_grid_h_per_image[static_cast<size_t>(i)] = vision_in.vision_grid_h;
                vision_grid_w_per_image[static_cast<size_t>(i)] = vision_in.vision_grid_w;
                num_visual_tokens_per_image[static_cast<size_t>(i)] = vision_in.num_visual_tokens;
                std::cout << "[MiniMax-H3 Upstream] vision_grid[" << i << "]=" << vision_in.vision_grid_h << "x"
                          << vision_in.vision_grid_w << ", num_visual_tokens=" << vision_in.num_visual_tokens << "\n";

                auto vision_req = vision_compiled.create_infer_request();
                vision_req.set_tensor("pixel_values", vision_in.pixel_values);
                vision_req.set_tensor("grid_thw", vision_in.grid_thw);
                vision_req.set_tensor("pos_embeds", vision_in.pos_embeds);
                vision_req.set_tensor("rotary_cos", vision_in.rotary_cos);
                vision_req.set_tensor("rotary_sin", vision_in.rotary_sin);
                run_stage("infer_vision" + tag, [&]() { vision_req.infer(); });

                const auto raw_vis = vision_req.get_tensor("visual_embeds");
                ov::Tensor compact(ov::element::f32, raw_vis.get_shape());
                std::memcpy(compact.data(), raw_vis.data(), raw_vis.get_byte_size());
                visual_embeds_compact_per_image[static_cast<size_t>(i)] = std::move(compact);
            }
        }
        log_rss("after_vision_release");

        {
            auto tokenizer = run_stage("tokenizer_load", [&]() {
                return StandaloneQwenBpeTokenizer::from_directory(paths.tokenizer_dir);
            });

            std::vector<std::vector<int64_t>> marker_ids_per_image(static_cast<size_t>(num_images));
            for (int32_t i = 0; i < num_images; ++i) {
                marker_ids_per_image[static_cast<size_t>(i)] =
                    tokenizer.encode("<Picture " + std::to_string(i + 1) + ">: ");
            }
            // fl2va prepends the integrated_multimodal_description header before user prompt;
            // ref2va and t2va tokenize the user prompt verbatim.
            const std::string prompt_suffix =
                (opts.task == "fl2va")
                    ? ("\n\nintegrated_multimodal_description: Continue naturally from the provided reference image, "
                       "maintaining strong visual continuity and coherent motion across the full clip.\n\n" +
                       opts.prompt)
                    : opts.prompt;
            const auto suffix_ids = tokenizer.encode(prompt_suffix);

            std::vector<VisionBlock> vision_blocks(static_cast<size_t>(num_images));
            num_tokens = 0;
            for (int32_t i = 0; i < num_images; ++i) {
                num_tokens += static_cast<int32_t>(marker_ids_per_image[static_cast<size_t>(i)].size());
                vision_blocks[static_cast<size_t>(i)].token_start = num_tokens + 1;  // +1 for <vision_start>
                vision_blocks[static_cast<size_t>(i)].grid_h = vision_grid_h_per_image[static_cast<size_t>(i)];
                vision_blocks[static_cast<size_t>(i)].grid_w = vision_grid_w_per_image[static_cast<size_t>(i)];
                num_tokens += static_cast<int32_t>(1 + num_visual_tokens_per_image[static_cast<size_t>(i)] + 1);
            }
            image_token_start = (num_images > 0) ? vision_blocks.front().token_start : (num_tokens + static_cast<int32_t>(suffix_ids.size()));
            num_tokens += static_cast<int32_t>(suffix_ids.size());

            ov::Tensor input_ids(ov::element::i64, ov::Shape{1, static_cast<size_t>(num_tokens)});
            int64_t* ids_dst = input_ids.data<int64_t>();
            size_t p = 0;
            for (int32_t i = 0; i < num_images; ++i) {
                for (int64_t id : marker_ids_per_image[static_cast<size_t>(i)])
                    ids_dst[p++] = id;
                ids_dst[p++] = text_cfg.vision_start_token_id;
                for (int64_t v = 0; v < num_visual_tokens_per_image[static_cast<size_t>(i)]; ++v)
                    ids_dst[p++] = text_cfg.image_token_id;
                ids_dst[p++] = text_cfg.vision_end_token_id;
            }
            for (int64_t id : suffix_ids)
                ids_dst[p++] = id;

            const size_t hidden = static_cast<size_t>(text_cfg.text.hidden_size);
            ov::Tensor visual_embeds_full(ov::element::f32, ov::Shape{1, static_cast<size_t>(num_tokens), hidden});
            ov::Tensor visual_pos_mask(ov::element::boolean, ov::Shape{1, static_cast<size_t>(num_tokens), hidden});
            std::memset(visual_embeds_full.data(), 0, visual_embeds_full.get_byte_size());
            std::memset(visual_pos_mask.data(), 0, visual_pos_mask.get_byte_size());
            float* dst = visual_embeds_full.data<float>();
            uint8_t* mask = visual_pos_mask.data<uint8_t>();
            for (int32_t i = 0; i < num_images; ++i) {
                const int64_t n_vis = num_visual_tokens_per_image[static_cast<size_t>(i)];
                if (n_vis <= 0) {
                    continue;
                }
                const float* src = visual_embeds_compact_per_image[static_cast<size_t>(i)].data<const float>();
                const size_t start = static_cast<size_t>(vision_blocks[static_cast<size_t>(i)].token_start);
                for (int64_t v = 0; v < n_vis; ++v) {
                    const size_t row = start + static_cast<size_t>(v);
                    std::memcpy(dst + row * hidden, src + static_cast<size_t>(v) * hidden, hidden * sizeof(float));
                    std::memset(mask + row * hidden, 1, hidden);
                }
                visual_embeds_compact_per_image[static_cast<size_t>(i)] = ov::Tensor();
            }

            const auto [rope_cos, rope_sin] = compute_text_encoder_rope_tables(num_tokens,
                                                                               vision_blocks,
                                                                               text_cfg.text.head_dim,
                                                                               text_cfg.text.rope_theta,
                                                                               text_cfg.text.mrope_section);

            auto text_model = read_ir_model(core, paths.text_encoder_xml, "text_encoder");
            auto text_compiled = run_stage("compile_text_encoder", [&]() {
                return core.compile_model(text_model, opts.device, text_props);
            });
            text_model.reset();

            auto text_req = text_compiled.create_infer_request();
            text_req.set_tensor("input_ids", input_ids);
            text_req.set_tensor("visual_embeds", visual_embeds_full);
            text_req.set_tensor("visual_pos_mask", visual_pos_mask);
            text_req.set_tensor("rope_cos", rope_cos);
            text_req.set_tensor("rope_sin", rope_sin);
            run_stage("infer_text_encoder", [&]() { text_req.infer(); });

            const auto raw_out = text_req.get_tensor("text_hidden_states");
            text_hidden_states = ov::Tensor(ov::element::f32, raw_out.get_shape());
            std::memcpy(text_hidden_states.data(), raw_out.data(), raw_out.get_byte_size());
        }
        log_rss("after_text_encoder_release");
        if (!opts.no_debug_dumps) {
            write_tensor_bin(opts.artifact_dir / (opts.task + "_debug_text_hidden_states.bin"), text_hidden_states);
        }
    }
    std::cout << "[MiniMax-H3 Upstream] text_hidden_states=" << shape_str(text_hidden_states.get_shape())
              << ", num_tokens=" << num_tokens << ", image_token_start=" << image_token_start << "\n";

    // =========================================================================
    // Stage 2: Video VAE Encoder (0 frames for t2va, 1 for fl2va, N for ref2va)
    // =========================================================================
    TorchMt19937 noise_engine(static_cast<uint64_t>(opts.seed));
    ov::Tensor condition_video_rows;
    if (num_images > 0) {
        auto enc_model = read_ir_model(core, paths.video_vae_encoder_xml, "video_vae_encoder");
        auto enc_compiled = run_stage("compile_video_vae_encoder", [&]() {
            return core.compile_model(enc_model, opts.device, video_vae_props);
        });
        enc_model.reset();

        const size_t rows_per_image = static_cast<size_t>(target_grid_h) * static_cast<size_t>(target_grid_w);
        const size_t patch_dim = static_cast<size_t>(transformer_cfg.video_patch_dim());
        condition_video_rows =
            ov::Tensor(ov::element::f32, ov::Shape{1, rows_per_image * static_cast<size_t>(num_images), patch_dim});
        float* cond_rows_dst = condition_video_rows.data<float>();

        for (int32_t i = 0; i < num_images; ++i) {
            ov::Tensor pixel_chw(
                ov::element::f32,
                ov::Shape{1, 3, 1, static_cast<size_t>(pixel_height), static_cast<size_t>(pixel_width)});
            {
                const auto& img_t = image_tensors[static_cast<size_t>(i)];
                const auto ishape = img_t.get_shape();
                const size_t src_h = ishape[1];
                const size_t src_w = ishape[2];
                const uint8_t* src = img_t.data<const uint8_t>();
                float* dst = pixel_chw.data<float>();
                const size_t ph = static_cast<size_t>(pixel_height);
                const size_t pw = static_cast<size_t>(pixel_width);
                for (size_t c = 0; c < 3; ++c) {
                    for (size_t y = 0; y < ph; ++y) {
                        const size_t sy = std::min(src_h - 1, (y * src_h) / ph);
                        for (size_t x = 0; x < pw; ++x) {
                            const size_t sx = std::min(src_w - 1, (x * src_w) / pw);
                            dst[(c * ph + y) * pw + x] = static_cast<float>(src[(sy * src_w + sx) * 3 + c]) / 255.0f;
                        }
                    }
                }
                image_tensors[static_cast<size_t>(i)] = ov::Tensor();  // free raw image bytes
            }

            const std::string tag = (num_images == 1) ? "" : ("_image_" + std::to_string(i));
            auto enc_req = enc_compiled.create_infer_request();
            enc_req.set_tensor("pixel_values", pixel_chw);
            run_stage("infer_video_vae_encoder" + tag, [&]() { enc_req.infer(); });

            const auto cond_lat = enc_req.get_tensor("condition_latent");
            const auto cond_std = enc_req.get_tensor("condition_latent_std");
            ov::Tensor cond_grid(ov::element::f32,
                                 ov::Shape{static_cast<size_t>(video_vae_cfg.latent_channels),
                                           static_cast<size_t>(latent_height),
                                           static_cast<size_t>(latent_width)});
            {
                // Reference pipeline re-seeds posterior RNG to fixed 42 independently for EVERY reference image.
                TorchMt19937 posterior_rng(42);
                std::vector<float> post_noise(cond_grid.get_size());
                torch_randn_fill(posterior_rng, post_noise.data(), post_noise.size());
                const float* mean = cond_lat.data<const float>();
                const float* std_dev = cond_std.data<const float>();
                float* dst = cond_grid.data<float>();
                for (size_t j = 0; j < post_noise.size(); ++j) {
                    dst[j] = static_cast<float>(ov::float16(mean[j] + std_dev[j] * post_noise[j]));
                }
            }

            const float cond_t = std::clamp(opts.keyframe_noise_aug, 0.0f, 1.0f);
            std::vector<float> cond_noise(cond_grid.get_size());
            torch_randn_fill(noise_engine, cond_noise.data(), cond_noise.size());
            ov::Tensor cond_grid_noised(ov::element::f32, cond_grid.get_shape());
            {
                const float* clean = cond_grid.data<const float>();
                float* dst = cond_grid_noised.data<float>();
                for (size_t j = 0; j < cond_noise.size(); ++j) {
                    dst[j] = cond_t * clean[j] + (1.0f - cond_t) * cond_noise[j];
                }
            }
            auto patched =
                patchify_2x2(cond_grid_noised, video_vae_cfg.latent_channels, latent_height, latent_width, 2, 2);
            std::memcpy(cond_rows_dst + static_cast<size_t>(i) * rows_per_image * patch_dim,
                        patched.data(),
                        rows_per_image * patch_dim * sizeof(float));
        }
    } else {
        condition_video_rows =
            ov::Tensor(ov::element::f32, ov::Shape{1, 0, static_cast<size_t>(transformer_cfg.video_patch_dim())});
    }
    log_rss("after_video_vae_encode_release");
    std::cout << "[MiniMax-H3 Upstream] condition_video_rows=" << shape_str(condition_video_rows.get_shape()) << "\n";

    // =========================================================================
    // Stage 3: 50-Layer DiT Transformer Denoising Loop (unified or split-adaln)
    // =========================================================================
    ov::Tensor final_target_video_rows;
    ov::Tensor final_target_audio_rows;
    {
        const auto rt_inputs = compute_transformer_runtime_inputs(transformer_cfg,
                                                                  num_tokens,
                                                                  num_condition_video_rows,
                                                                  num_target_video_rows,
                                                                  num_audio_rows,
                                                                  target_grid_h,
                                                                  target_grid_w);

        const ov::Shape target_video_rows_shape{static_cast<size_t>(num_target_video_rows),
                                                static_cast<size_t>(transformer_cfg.video_patch_dim())};
        const ov::Shape target_audio_rows_shape{static_cast<size_t>(num_audio_rows),
                                                static_cast<size_t>(transformer_cfg.audio_in_channels)};
        ov::Tensor target_video_rows =
            opts.load_video_noise.empty()
                ? make_torch_video_noise_rows(noise_engine,
                                              video_vae_cfg.latent_channels,
                                              num_target_latent_frames,
                                              latent_height,
                                              latent_width,
                                              2,
                                              2)
                : load_raw_f32_tensor(opts.load_video_noise, target_video_rows_shape, "--load-video-noise");
        ov::Tensor target_audio_rows =
            opts.load_audio_noise.empty()
                ? make_torch_audio_noise_rows(noise_engine, num_audio_rows, transformer_cfg.audio_in_channels)
                : load_raw_f32_tensor(opts.load_audio_noise, target_audio_rows_shape, "--load-audio-noise");

        const std::string ref2va_hint =
            (opts.task == "ref2va")
                ? "expected minimax_h3_ref2va_transformer*.xml under diffusion_models/; use --split-adaln if only "
                  "split IRs are dumped, or --allow-fl2va-transformer-fallback for smoke-only runs"
                : "";

        const auto schedule =
            build_denoise_schedule(opts.num_inference_steps, paths.sigma_shift_video, paths.sigma_shift_audio);
        const size_t num_steps = schedule.video_timesteps.size();

        // Precompute time_proj_features [3, freq_dim] for every Euler step upfront (pure schedule math).
        std::vector<ov::Tensor> time_proj_per_step(num_steps);
        for (size_t step = 0; step < num_steps; ++step) {
            const float video_ts = schedule.video_timesteps[step];
            const float audio_ts = schedule.audio_timesteps[step];
            const float cond_ts = std::max(video_ts, std::clamp(opts.keyframe_noise_aug, 0.0f, 1.0f));
            const auto v_proj = compute_time_proj(video_ts, transformer_cfg.freq_dim);
            const auto c_proj = compute_time_proj(cond_ts, transformer_cfg.freq_dim);
            const auto a_proj = compute_time_proj(audio_ts, transformer_cfg.freq_dim);
            ov::Tensor tpf_tensor(ov::element::f32, ov::Shape{3, static_cast<size_t>(transformer_cfg.freq_dim)});
            float* tpf = tpf_tensor.data<float>();
            std::memcpy(tpf, v_proj.data(), v_proj.size() * sizeof(float));
            std::memcpy(tpf + transformer_cfg.freq_dim, c_proj.data(), c_proj.size() * sizeof(float));
            std::memcpy(tpf + 2 * transformer_cfg.freq_dim, a_proj.data(), a_proj.size() * sizeof(float));
            time_proj_per_step[step] = std::move(tpf_tensor);
        }

        // Under --split-adaln, transformer_adaln depends ONLY on time_proj_features: compile it once,
        // precompute all steps' 6 modulation tensors (~24.6 MB/step), and immediately release its ~13.4 GB
        // weights BEFORE transformer_body (~21.9 GB) is read or compiled.
        struct StepAdalnModulations {
            ov::Tensor shift_msa;
            ov::Tensor scale_msa;
            ov::Tensor gate_msa;
            ov::Tensor shift_mlp;
            ov::Tensor scale_mlp;
            ov::Tensor gate_mlp;
        };
        std::vector<StepAdalnModulations> adaln_mods_per_step;
        if (opts.split_adaln) {
            adaln_mods_per_step.resize(num_steps);
            {
                auto adaln_model = read_ir_model(core, paths.transformer_adaln_xml, "transformer_adaln", ref2va_hint);
                auto adaln_compiled = run_stage("compile_transformer_adaln", [&]() {
                    return core.compile_model(adaln_model, opts.device, transformer_props);
                });
                adaln_model.reset();
                auto adaln_req = adaln_compiled.create_infer_request();

                auto dup_tensor = [](const ov::Tensor& src) {
                    ov::Tensor dst(src.get_element_type(), src.get_shape());
                    src.copy_to(dst);
                    return dst;
                };
                run_stage("infer_transformer_adaln_all_steps", [&]() {
                    for (size_t step = 0; step < num_steps; ++step) {
                        adaln_req.set_tensor("time_proj_features", time_proj_per_step[step]);
                        adaln_req.infer();
                        adaln_mods_per_step[step].shift_msa = dup_tensor(adaln_req.get_tensor("shift_msa"));
                        adaln_mods_per_step[step].scale_msa = dup_tensor(adaln_req.get_tensor("scale_msa"));
                        adaln_mods_per_step[step].gate_msa = dup_tensor(adaln_req.get_tensor("gate_msa"));
                        adaln_mods_per_step[step].shift_mlp = dup_tensor(adaln_req.get_tensor("shift_mlp"));
                        adaln_mods_per_step[step].scale_mlp = dup_tensor(adaln_req.get_tensor("scale_mlp"));
                        adaln_mods_per_step[step].gate_mlp = dup_tensor(adaln_req.get_tensor("gate_mlp"));
                    }
                });
            }
            log_rss("after_transformer_adaln_release");
        }

        ov::CompiledModel tr_compiled;
        ov::InferRequest tr_req;
        if (!opts.split_adaln) {
            auto tr_model = read_ir_model(core, paths.transformer_unified_xml, "transformer", ref2va_hint);
            log_transformer_adaln_graph_shape(tr_model, opts.legacy_adaln_gather);
            tr_compiled = run_stage("compile_transformer", [&]() {
                return core.compile_model(tr_model, opts.device, transformer_props);
            });
            tr_model.reset();
            tr_req = tr_compiled.create_infer_request();
        } else {
            auto body_model = read_ir_model(core, paths.transformer_body_xml, "transformer_body", ref2va_hint);
            log_transformer_adaln_graph_shape(body_model, opts.legacy_adaln_gather);
            tr_compiled = run_stage("compile_transformer_body", [&]() {
                return core.compile_model(body_model, opts.device, transformer_props);
            });
            body_model.reset();
            tr_req = tr_compiled.create_infer_request();
        }

        tr_req.set_tensor("rope_cos", rt_inputs.rope_cos);
        tr_req.set_tensor("rope_sin", rt_inputs.rope_sin);
        tr_req.set_tensor("adaln_gather_indices", rt_inputs.adaln_gather_indices);
        tr_req.set_tensor("timestep_gather_indices", rt_inputs.timestep_gather_indices);
        tr_req.set_tensor("condition_video_patches", condition_video_rows);
        tr_req.set_tensor("text_embeds", text_hidden_states);

        ov::Tensor target_video_batched(ov::element::f32,
                                        ov::Shape{1,
                                                  static_cast<size_t>(num_target_video_rows),
                                                  static_cast<size_t>(transformer_cfg.video_patch_dim())});
        ov::Tensor audio_batched(ov::element::f32,
                                 ov::Shape{1,
                                           static_cast<size_t>(num_audio_rows),
                                           static_cast<size_t>(transformer_cfg.audio_in_channels)});

        for (size_t step = 0; step < num_steps; ++step) {
            const float video_ts = schedule.video_timesteps[step];
            const float audio_ts = schedule.audio_timesteps[step];

            std::memcpy(target_video_batched.data(), target_video_rows.data(), target_video_rows.get_byte_size());
            std::memcpy(audio_batched.data(), target_audio_rows.data(), target_audio_rows.get_byte_size());

            tr_req.set_tensor("target_video_patches", target_video_batched);
            tr_req.set_tensor("audio_patches", audio_batched);
            tr_req.set_tensor("time_proj_features", time_proj_per_step[step]);

            if (!opts.split_adaln) {
                run_stage("infer_transformer_step_" + std::to_string(step), [&]() { tr_req.infer(); });
            } else {
                auto& mods = adaln_mods_per_step[step];
                tr_req.set_tensor("shift_msa", mods.shift_msa);
                tr_req.set_tensor("scale_msa", mods.scale_msa);
                tr_req.set_tensor("gate_msa", mods.gate_msa);
                tr_req.set_tensor("shift_mlp", mods.shift_mlp);
                tr_req.set_tensor("scale_mlp", mods.scale_mlp);
                tr_req.set_tensor("gate_mlp", mods.gate_mlp);
                run_stage("infer_transformer_body_step_" + std::to_string(step), [&]() { tr_req.infer(); });
                mods = StepAdalnModulations{};  // free this step's 24.6 MB host buffer immediately
            }
            const ov::Tensor video_output = tr_req.get_tensor("video_output");
            const ov::Tensor audio_output = tr_req.get_tensor("audio_output");

            const float v_sigma_curr = schedule.video_sigmas[step];
            const float v_sigma_next = schedule.video_sigmas[step + 1];
            const float a_sigma_curr = schedule.audio_sigmas[step];
            const float a_sigma_next = schedule.audio_sigmas[step + 1];
            const float v_ratio = v_sigma_next / std::max(1e-8f, v_sigma_curr);
            const float a_ratio = a_sigma_next / std::max(1e-8f, a_sigma_curr);

            const float* v_out =
                video_output.data<const float>() +
                static_cast<size_t>(num_condition_video_rows) * static_cast<size_t>(transformer_cfg.video_patch_dim());
            float* v_cur = target_video_rows.data<float>();
            const size_t v_elems =
                static_cast<size_t>(num_target_video_rows) * static_cast<size_t>(transformer_cfg.video_patch_dim());
            for (size_t i = 0; i < v_elems; ++i) {
                const float denoised = v_cur[i] + (1.0f - video_ts) * v_out[i];
                v_cur[i] = v_ratio * v_cur[i] + (1.0f - v_ratio) * denoised;
            }

            const float* a_out = audio_output.data<const float>();
            float* a_cur = target_audio_rows.data<float>();
            const size_t a_elems =
                static_cast<size_t>(num_audio_rows) * static_cast<size_t>(transformer_cfg.audio_in_channels);
            for (size_t i = 0; i < a_elems; ++i) {
                const float denoised = a_cur[i] + (1.0f - audio_ts) * a_out[i];
                a_cur[i] = a_ratio * a_cur[i] + (1.0f - a_ratio) * denoised;
            }
        }

        final_target_video_rows = std::move(target_video_rows);
        final_target_audio_rows = std::move(target_audio_rows);
        if (!opts.no_debug_dumps) {
            write_tensor_bin(opts.artifact_dir / (opts.task + "_debug_target_video_latent.bin"),
                             final_target_video_rows);
            write_tensor_bin(opts.artifact_dir / (opts.task + "_debug_target_audio_latent.bin"),
                             final_target_audio_rows);
        }
    }
    text_hidden_states = ov::Tensor();
    condition_video_rows = ov::Tensor();
    log_rss("after_transformer_release");

    if (opts.exit_after_transformer) {
        std::cout << "[MiniMax-H3 Upstream] --exit-after-transformer: returning now, video/audio VAE decode skipped\n";
        return 0;
    }

    // =========================================================================
    // Stage 4: Video VAE ViT3D Decoder (temporal chunk + spatial tile + blend)
    // =========================================================================
    ov::Tensor video_frames_out;
    {
        auto vdec_model = read_ir_model(core, paths.video_vae_decoder_xml, "video_vae_decoder");
        auto vdec_compiled = run_stage("compile_video_vae_decoder", [&]() {
            return core.compile_model(vdec_model, opts.device, video_vae_props);
        });
        vdec_model.reset();
        auto vdec_req = vdec_compiled.create_infer_request();

        const int32_t total_t = num_target_latent_frames;
        const int32_t lat_h = latent_height;
        const int32_t lat_w = latent_width;
        const int32_t lat_c = video_vae_cfg.latent_channels;
        const int32_t vae_ratio = video_vae_cfg.patch_size;
        const int32_t vae_ratio_t = video_vae_cfg.patch_size_t;

        const int32_t frame_rows = (lat_h / 2) * (lat_w / 2);
        std::vector<float> latent_grid(static_cast<size_t>(total_t) * lat_c * lat_h * lat_w);
        for (int32_t f = 0; f < total_t; ++f) {
            ov::Tensor frame_rows_t(
                ov::element::f32,
                ov::Shape{static_cast<size_t>(frame_rows), static_cast<size_t>(transformer_cfg.video_patch_dim())});
            std::memcpy(frame_rows_t.data(),
                        static_cast<const char*>(final_target_video_rows.data()) +
                            static_cast<size_t>(f) * frame_rows * transformer_cfg.video_patch_dim() * sizeof(float),
                        frame_rows_t.get_byte_size());
            auto fgrid = unpatchify_2x2(frame_rows_t, lat_c, lat_h, lat_w, 2, 2);
            std::memcpy(latent_grid.data() + static_cast<size_t>(f) * lat_c * lat_h * lat_w,
                        fgrid.data<const float>(),
                        static_cast<size_t>(lat_c) * lat_h * lat_w * sizeof(float));
        }
        final_target_video_rows = ov::Tensor();

        const int32_t tokens_chunk_size = (video_vae_cfg.clip_length + vae_ratio_t - 1) / vae_ratio_t;
        const int32_t token_overlap = floor_mod(-video_vae_cfg.token_drop, tokens_chunk_size);
        const int32_t frame_pre_padding = floor_mod(-video_vae_cfg.clip_length, vae_ratio_t);
        const int32_t frame_overlap = std::max(token_overlap * vae_ratio_t - frame_pre_padding, 0);
        const int32_t chunk_dec = tokens_chunk_size * vae_ratio_t;
        const int32_t split_count = video_vae_cfg.token_drop > 0 ? 2 : 1;
        const int32_t chunk_t = tokens_chunk_size + token_overlap;
        const int32_t chunk_pixel_t = chunk_t * vae_ratio_t;

        const int32_t pseudo_total = total_t + video_vae_cfg.token_drop;
        const int32_t rem = pseudo_total % tokens_chunk_size;
        const int32_t pad_tokens = rem == 0 ? 0 : (tokens_chunk_size - rem);
        const int32_t pseudo_chunks = (pseudo_total + pad_tokens) / tokens_chunk_size;
        const int32_t num_chunks = pseudo_chunks - (video_vae_cfg.token_drop > 0 ? 1 : 0);
        if (num_chunks <= 0) {
            throw std::runtime_error("Video VAE decode requires num_latent_frames >= 3 (got " +
                                     std::to_string(total_t) + ")");
        }
        const int32_t t_padded = total_t + pad_tokens;

        std::vector<float> latent_padded(static_cast<size_t>(t_padded) * lat_c * lat_h * lat_w);
        std::memcpy(latent_padded.data(), latent_grid.data(), latent_grid.size() * sizeof(float));
        for (int32_t p = 0; p < pad_tokens; ++p) {
            std::memcpy(latent_padded.data() + static_cast<size_t>(total_t + p) * lat_c * lat_h * lat_w,
                        latent_grid.data() + static_cast<size_t>(total_t - 1) * lat_c * lat_h * lat_w,
                        static_cast<size_t>(lat_c) * lat_h * lat_w * sizeof(float));
        }

        const int32_t pixel_h = lat_h * vae_ratio;
        const int32_t pixel_w = lat_w * vae_ratio;
        const TileSchedule1D y_tiles =
            video_vae_cfg.decoder_tiling
                ? compute_tile_schedule(pixel_h, video_vae_cfg.tile_size, video_vae_cfg.tile_overlap_min, vae_ratio)
                : TileSchedule1D{{0}, {pixel_h}, {}};
        const TileSchedule1D x_tiles =
            video_vae_cfg.decoder_tiling
                ? compute_tile_schedule(pixel_w, video_vae_cfg.tile_size, video_vae_cfg.tile_overlap_min, vae_ratio)
                : TileSchedule1D{{0}, {pixel_w}, {}};
        const size_t i_max = y_tiles.start.size();
        const size_t j_max = x_tiles.start.size();

        auto decode_tile = [&](const float* chunk_base,
                               int32_t lh0,
                               int32_t lw0,
                               int32_t th_lat,
                               int32_t tw_lat) -> std::vector<float> {
            ov::Tensor latent_tokens(
                ov::element::f32,
                ov::Shape{1, static_cast<size_t>(chunk_t) * th_lat * tw_lat, static_cast<size_t>(lat_c)});
            float* tok_dst = latent_tokens.data<float>();
            for (int32_t f = 0; f < chunk_t; ++f) {
                const float* fbase = chunk_base + static_cast<size_t>(f) * lat_c * lat_h * lat_w;
                for (int32_t h = 0; h < th_lat; ++h) {
                    for (int32_t w = 0; w < tw_lat; ++w) {
                        const size_t dst_row = (static_cast<size_t>(f) * th_lat + h) * tw_lat + w;
                        for (int32_t c = 0; c < lat_c; ++c) {
                            tok_dst[dst_row * lat_c + c] = fbase[(static_cast<size_t>(c) * lat_h + (lh0 + h)) * lat_w +
                                                                 (lw0 + w)];
                        }
                    }
                }
            }
            const auto [rcos, rsin] =
                compute_video_vae_decoder_rope_tables(video_vae_cfg, chunk_t, th_lat, tw_lat);
            vdec_req.set_tensor("latents", latent_tokens);
            vdec_req.set_tensor("rope_cos", rcos);
            vdec_req.set_tensor("rope_sin", rsin);
            vdec_req.infer();

            const auto patches = vdec_req.get_tensor("video_pixel_patches");
            const float* psrc = patches.data<const float>();
            const int32_t out_h = th_lat * vae_ratio;
            const int32_t out_w = tw_lat * vae_ratio;
            const int32_t patch_dim = 3 * vae_ratio_t * vae_ratio * vae_ratio;
            std::vector<float> out(static_cast<size_t>(chunk_pixel_t) * out_h * out_w * 3);
            for (int32_t f = 0; f < chunk_t; ++f) {
                for (int32_t h = 0; h < th_lat; ++h) {
                    for (int32_t w = 0; w < tw_lat; ++w) {
                        const float* tsrc = psrc + ((static_cast<size_t>(f) * th_lat + h) * tw_lat + w) * patch_dim;
                        for (int32_t pt = 0; pt < vae_ratio_t; ++pt) {
                            for (int32_t ph = 0; ph < vae_ratio; ++ph) {
                                for (int32_t pw = 0; pw < vae_ratio; ++pw) {
                                    const int32_t of = f * vae_ratio_t + pt;
                                    const int32_t oy = h * vae_ratio + ph;
                                    const int32_t ox = w * vae_ratio + pw;
                                    for (int32_t c = 0; c < 3; ++c) {
                                        const int32_t sidx = c * (vae_ratio_t * vae_ratio * vae_ratio) +
                                                             pt * (vae_ratio * vae_ratio) + ph * vae_ratio + pw;
                                        const size_t didx =
                                            ((static_cast<size_t>(of) * out_h + oy) * out_w + ox) * 3 + c;
                                        const float denorm =
                                            tsrc[sidx] * video_vae_cfg.pixel_std[static_cast<size_t>(c)] +
                                            video_vae_cfg.pixel_mean[static_cast<size_t>(c)];
                                        out[didx] = std::clamp(denorm, 0.0f, 1.0f);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return out;
        };

        std::vector<float> stitched;
        run_stage("infer_video_vae_decoder", [&]() {
            std::vector<float> dec_overlap;
            int32_t dec_overlap_frames = 0;
            auto append_frames = [&](const float* src, int32_t frames) {
                const size_t old_sz = stitched.size();
                stitched.resize(old_sz + static_cast<size_t>(frames) * pixel_h * pixel_w * 3);
                std::memcpy(
                    stitched.data() + old_sz, src, static_cast<size_t>(frames) * pixel_h * pixel_w * 3 * sizeof(float));
            };

            for (int32_t ci = 0; ci < num_chunks; ++ci) {
                const int32_t t_start = ci * tokens_chunk_size;
                std::vector<std::vector<float>> raw_tiles(i_max * j_max);
                for (size_t i = 0; i < i_max; ++i) {
                    for (size_t j = 0; j < j_max; ++j) {
                        raw_tiles[i * j_max + j] =
                            decode_tile(latent_padded.data() + static_cast<size_t>(t_start) * lat_c * lat_h * lat_w,
                                        y_tiles.start[i] / vae_ratio,
                                        x_tiles.start[j] / vae_ratio,
                                        y_tiles.length[i] / vae_ratio,
                                        x_tiles.length[j] / vae_ratio);
                    }
                }

                std::vector<float> clip_dec(static_cast<size_t>(chunk_pixel_t) * pixel_h * pixel_w * 3);
                for (size_t i = 0; i < i_max; ++i) {
                    const int32_t out_h = y_tiles.length[i];
                    for (size_t j = 0; j < j_max; ++j) {
                        const int32_t out_w = x_tiles.length[j];
                        std::vector<float> tile = raw_tiles[i * j_max + j];
                        if (i > 0) {
                            blend_along_height(tile.data(),
                                               chunk_pixel_t,
                                               out_h,
                                               out_w,
                                               raw_tiles[(i - 1) * j_max + j].data(),
                                               y_tiles.length[i - 1],
                                               y_tiles.overlap[i - 1]);
                        }
                        if (j > 0) {
                            blend_along_width(tile.data(),
                                              chunk_pixel_t,
                                              out_h,
                                              out_w,
                                              raw_tiles[i * j_max + (j - 1)].data(),
                                              x_tiles.length[j - 1],
                                              x_tiles.overlap[j - 1]);
                        }
                        const int32_t write_h = out_h - ((i + 1 < i_max) ? y_tiles.overlap[i] : 0);
                        const int32_t write_w = out_w - ((j + 1 < j_max) ? x_tiles.overlap[j] : 0);
                        for (int32_t f = 0; f < chunk_pixel_t; ++f) {
                            for (int32_t h = 0; h < write_h; ++h) {
                                const float* srow = tile.data() + (static_cast<size_t>(f) * out_h + h) * out_w * 3;
                                float* drow =
                                    clip_dec.data() +
                                    (static_cast<size_t>(f) * pixel_h + (y_tiles.start[i] + h)) * pixel_w * 3 +
                                    static_cast<size_t>(x_tiles.start[j]) * 3;
                                std::memcpy(drow, srow, static_cast<size_t>(write_w) * 3 * sizeof(float));
                            }
                        }
                    }
                }

                for (int32_t s = 0; s < split_count; ++s) {
                    const int32_t f_start = s * chunk_dec;
                    const int32_t f_end = std::min(f_start + chunk_dec, chunk_pixel_t);
                    const int32_t part_frames = (f_end - f_start) - frame_pre_padding;
                    std::vector<float> part(static_cast<size_t>(part_frames) * pixel_h * pixel_w * 3);
                    std::memcpy(part.data(),
                                clip_dec.data() + static_cast<size_t>(f_start + frame_pre_padding) * pixel_h * pixel_w * 3,
                                part.size() * sizeof(float));
                    if (s == 0) {
                        if (!dec_overlap.empty()) {
                            blend_along_frame(part.data(),
                                              part_frames,
                                              pixel_h,
                                              pixel_w,
                                              dec_overlap.data(),
                                              dec_overlap_frames,
                                              frame_overlap);
                        }
                        append_frames(part.data(), part_frames);
                    } else {
                        dec_overlap = std::move(part);
                        dec_overlap_frames = part_frames;
                    }
                }
            }
            if (!dec_overlap.empty()) {
                append_frames(dec_overlap.data(), dec_overlap_frames);
            }
        });

        const int32_t pad_frames = decode_temporal_pad_frames(
            total_t, pad_tokens, video_vae_cfg.clip_length, vae_ratio_t, tokens_chunk_size);
        const int32_t raw_frames =
            static_cast<int32_t>(stitched.size() / (static_cast<size_t>(pixel_h) * pixel_w * 3));
        const int32_t final_frames = raw_frames - pad_frames;
        video_frames_out = ov::Tensor(
            ov::element::f32,
            ov::Shape{static_cast<size_t>(final_frames), static_cast<size_t>(pixel_h), static_cast<size_t>(pixel_w), 3});
        std::memcpy(video_frames_out.data(), stitched.data(), video_frames_out.get_byte_size());
    }
    log_rss("after_video_vae_decode_release");
    std::cout << "[MiniMax-H3 Upstream] video_frames=" << shape_str(video_frames_out.get_shape()) << "\n";

    // =========================================================================
    // Stage 5: Audio VAE Decoder
    // =========================================================================
    ov::Tensor audio_channels_out;
    {
        ov::Tensor audio_latents_batched(
            ov::element::f32,
            ov::Shape{2, static_cast<size_t>(audio_vae_cfg.latent_channels), static_cast<size_t>(num_audio_latents)});
        const float* rsrc = final_target_audio_rows.data<const float>();
        float* bdst = audio_latents_batched.data<float>();
        for (int32_t ch = 0; ch < 2; ++ch) {
            for (int32_t t = 0; t < num_audio_latents; ++t) {
                const size_t row = static_cast<size_t>(ch) * num_audio_latents + t;
                for (int32_t c = 0; c < audio_vae_cfg.latent_channels; ++c) {
                    bdst[(static_cast<size_t>(ch) * audio_vae_cfg.latent_channels + c) * num_audio_latents + t] =
                        rsrc[row * audio_vae_cfg.latent_channels + c];
                }
            }
        }
        final_target_audio_rows = ov::Tensor();

        auto adec_model = read_ir_model(core, paths.audio_vae_decoder_xml, "audio_vae_decoder");
        auto adec_compiled = run_stage("compile_audio_vae_decoder", [&]() {
            return core.compile_model(adec_model, audio_device, audio_vae_props);
        });
        adec_model.reset();

        auto adec_req = adec_compiled.create_infer_request();
        adec_req.set_tensor("audio_latents", audio_latents_batched);
        run_stage("infer_audio_vae_decoder", [&]() { adec_req.infer(); });

        const auto wf = adec_req.get_tensor("audio_waveform");
        const size_t num_samples = wf.get_shape().back();
        audio_channels_out = ov::Tensor(ov::element::f32, ov::Shape{2, num_samples});
        std::memcpy(audio_channels_out.data(), wf.data(), audio_channels_out.get_byte_size());
    }
    log_rss("after_audio_vae_decode_release");
    std::cout << "[MiniMax-H3 Upstream] audio_channels=" << shape_str(audio_channels_out.get_shape()) << "\n";

    // =========================================================================
    // Emit Artifacts (PPM frames + PCM16 WAV + optional MP4 mux + JSON manifest)
    // =========================================================================
    const fs::path audio_wav = opts.artifact_dir / (opts.task + "_audio.wav");
    const fs::path muxed_mp4 = opts.artifact_dir / (opts.task + "_video.mp4");
    const fs::path manifest_path = opts.artifact_dir / (opts.task + "_artifacts.json");

    write_video_frames_ppm(opts.artifact_dir, opts.task + "_video", video_frames_out);
    write_wav_from_tensor(audio_wav, audio_channels_out, audio_vae_cfg.sampling_rate);

    MuxOutcome mux_outcome;
    if (opts.mux_mode != "off") {
        mux_outcome = try_mux_mp4_with_ffmpeg(
            opts.artifact_dir / (opts.task + "_video_frame%d.ppm"), audio_wav, muxed_mp4, opts.fps);
        if (mux_outcome.muxed) {
            std::cout << "[MiniMax-H3 Upstream] muxed_video=" << muxed_mp4 << " (fps=" << opts.fps
                      << ", video_codec=" << mux_outcome.video_codec << ", audio_codec=" << mux_outcome.audio_codec
                      << ")\n";
            if (!opts.keep_video_frames) {
                const size_t nf = video_frames_out.get_shape()[0];
                for (size_t f = 0; f < nf; ++f) {
                    std::error_code ec;
                    fs::remove(opts.artifact_dir / (opts.task + "_video_frame" + std::to_string(f) + ".ppm"), ec);
                }
            }
        } else if (opts.mux_mode == "required") {
            throw std::runtime_error("--mux required, but ffmpeg muxing failed");
        } else {
            std::cout << "[MiniMax-H3 Upstream] WARNING: ffmpeg muxing skipped/failed; PPM frames + WAV preserved in "
                      << opts.artifact_dir << "\n";
        }
    }

    const nlohmann::json manifest = {
        {"task", opts.task},
        {"device", opts.device},
        {"split_adaln", opts.split_adaln},
        {"video_frames_shape", shape_str(video_frames_out.get_shape())},
        {"audio_shape", shape_str(audio_channels_out.get_shape())},
        {"audio_wav", audio_wav.string()},
        {"muxed", mux_outcome.muxed},
        {"video_mp4", mux_outcome.muxed ? muxed_mp4.string() : std::string()},
        {"video_codec", mux_outcome.video_codec},
        {"audio_codec", mux_outcome.audio_codec},
    };
    {
        std::ofstream out(manifest_path);
        out << manifest.dump(2) << "\n";
    }
    std::cout << "[MiniMax-H3 Upstream] artifact_manifest=" << manifest_path << "\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "[MiniMax-H3 Upstream] ERROR: " << e.what() << "\n";
    return 1;
}
