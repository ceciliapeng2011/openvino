// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace minimax_h3_sample {

namespace fs = std::filesystem;

inline nlohmann::json read_json_file(const fs::path& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open JSON config: " + path.string());
    }
    nlohmann::json j;
    in >> j;
    return j;
}

struct Qwen3VLVisionConfig {
    int32_t depth = 27;
    int32_t hidden_size = 1152;
    int32_t num_heads = 16;
    int32_t in_channels = 3;
    int32_t patch_size = 16;
    int32_t spatial_merge_size = 2;
    int32_t temporal_patch_size = 2;
    int32_t out_hidden_size = 5120;
    int32_t num_position_embeddings = 2304;

    int32_t head_dim() const { return num_heads > 0 ? (hidden_size / num_heads) : 0; }
};

struct Qwen3VLTextConfig {
    int32_t hidden_size = 5120;
    int32_t num_hidden_layers = 64;
    int32_t num_attention_heads = 64;
    int32_t num_key_value_heads = 8;
    int32_t head_dim = 128;
    float rope_theta = 5000000.0f;
    std::vector<int32_t> mrope_section = {24, 20, 20};
};

struct MiniMaxH3TextEncoderConfig {
    Qwen3VLTextConfig text;
    Qwen3VLVisionConfig vision;
    int32_t image_token_id = 151655;
    int32_t vision_start_token_id = 151652;
    int32_t vision_end_token_id = 151653;

    static MiniMaxH3TextEncoderConfig from_json_file(const fs::path& path) {
        const auto j = read_json_file(path);
        MiniMaxH3TextEncoderConfig cfg;
        if (j.contains("image_token_id"))
            cfg.image_token_id = j.at("image_token_id").get<int32_t>();
        if (j.contains("vision_start_token_id"))
            cfg.vision_start_token_id = j.at("vision_start_token_id").get<int32_t>();
        if (j.contains("vision_end_token_id"))
            cfg.vision_end_token_id = j.at("vision_end_token_id").get<int32_t>();

        if (j.contains("text_config")) {
            const auto& tc = j.at("text_config");
            if (tc.contains("hidden_size"))
                cfg.text.hidden_size = tc.at("hidden_size").get<int32_t>();
            if (tc.contains("num_hidden_layers"))
                cfg.text.num_hidden_layers = tc.at("num_hidden_layers").get<int32_t>();
            if (tc.contains("num_attention_heads"))
                cfg.text.num_attention_heads = tc.at("num_attention_heads").get<int32_t>();
            if (tc.contains("num_key_value_heads"))
                cfg.text.num_key_value_heads = tc.at("num_key_value_heads").get<int32_t>();
            if (tc.contains("head_dim"))
                cfg.text.head_dim = tc.at("head_dim").get<int32_t>();
            else if (cfg.text.num_attention_heads > 0)
                cfg.text.head_dim = cfg.text.hidden_size / cfg.text.num_attention_heads;
            if (tc.contains("rope_theta"))
                cfg.text.rope_theta = tc.at("rope_theta").get<float>();
            for (const char* rk : {"rope_scaling", "rope_parameters"}) {
                if (tc.contains(rk) && tc.at(rk).contains("mrope_section")) {
                    cfg.text.mrope_section = tc.at(rk).at("mrope_section").get<std::vector<int32_t>>();
                }
            }
        }

        if (j.contains("vision_config")) {
            const auto& vc = j.at("vision_config");
            if (vc.contains("depth"))
                cfg.vision.depth = vc.at("depth").get<int32_t>();
            if (vc.contains("hidden_size"))
                cfg.vision.hidden_size = vc.at("hidden_size").get<int32_t>();
            if (vc.contains("num_heads"))
                cfg.vision.num_heads = vc.at("num_heads").get<int32_t>();
            if (vc.contains("in_channels"))
                cfg.vision.in_channels = vc.at("in_channels").get<int32_t>();
            if (vc.contains("patch_size"))
                cfg.vision.patch_size = vc.at("patch_size").get<int32_t>();
            if (vc.contains("spatial_merge_size"))
                cfg.vision.spatial_merge_size = vc.at("spatial_merge_size").get<int32_t>();
            if (vc.contains("temporal_patch_size"))
                cfg.vision.temporal_patch_size = vc.at("temporal_patch_size").get<int32_t>();
            if (vc.contains("out_hidden_size"))
                cfg.vision.out_hidden_size = vc.at("out_hidden_size").get<int32_t>();
            if (vc.contains("num_position_embeddings"))
                cfg.vision.num_position_embeddings = vc.at("num_position_embeddings").get<int32_t>();
        }
        return cfg;
    }
};

struct VisionPreprocessConfig {
    int64_t min_pixels = 65536;
    int64_t max_pixels = 16777216;
    int32_t patch_size = 16;
    int32_t temporal_patch_size = 2;
    int32_t merge_size = 2;
    std::array<float, 3> image_mean = {0.5f, 0.5f, 0.5f};
    std::array<float, 3> image_std = {0.5f, 0.5f, 0.5f};

    static VisionPreprocessConfig from_json_file(const fs::path& path) {
        const auto j = read_json_file(path);
        VisionPreprocessConfig cfg;
        if (j.contains("size")) {
            const auto& sz = j.at("size");
            if (sz.contains("shortest_edge"))
                cfg.min_pixels = sz.at("shortest_edge").get<int64_t>();
            if (sz.contains("longest_edge"))
                cfg.max_pixels = sz.at("longest_edge").get<int64_t>();
        }
        if (j.contains("patch_size"))
            cfg.patch_size = j.at("patch_size").get<int32_t>();
        if (j.contains("temporal_patch_size"))
            cfg.temporal_patch_size = j.at("temporal_patch_size").get<int32_t>();
        if (j.contains("merge_size"))
            cfg.merge_size = j.at("merge_size").get<int32_t>();
        if (j.contains("image_mean"))
            cfg.image_mean = j.at("image_mean").get<std::array<float, 3>>();
        if (j.contains("image_std"))
            cfg.image_std = j.at("image_std").get<std::array<float, 3>>();
        return cfg;
    }
};

struct MiniMaxH3TransformerConfig {
    int32_t num_attention_heads = 56;
    int32_t attention_head_dim = 128;
    int32_t hidden_size = 5376;
    int32_t num_layers = 50;
    int32_t in_channels = 24;
    int32_t audio_in_channels = 32;
    std::vector<int32_t> patch_size = {1, 2, 2};
    int32_t text_dim = 5120;
    int32_t freq_dim = 256;
    int32_t rope_freq_dim = 16;
    float rope_theta = 10000.0f;

    int32_t video_patch_dim() const {
        int32_t p = in_channels;
        for (int32_t d : patch_size)
            p *= d;
        return p;
    }

    static MiniMaxH3TransformerConfig from_json_file(const fs::path& path) {
        const auto j = read_json_file(path);
        MiniMaxH3TransformerConfig cfg;
        if (j.contains("num_attention_heads"))
            cfg.num_attention_heads = j.at("num_attention_heads").get<int32_t>();
        if (j.contains("attention_head_dim"))
            cfg.attention_head_dim = j.at("attention_head_dim").get<int32_t>();
        if (j.contains("hidden_size"))
            cfg.hidden_size = j.at("hidden_size").get<int32_t>();
        if (j.contains("num_layers"))
            cfg.num_layers = j.at("num_layers").get<int32_t>();
        if (j.contains("in_channels"))
            cfg.in_channels = j.at("in_channels").get<int32_t>();
        if (j.contains("audio_in_channels"))
            cfg.audio_in_channels = j.at("audio_in_channels").get<int32_t>();
        if (j.contains("patch_size"))
            cfg.patch_size = j.at("patch_size").get<std::vector<int32_t>>();
        if (j.contains("text_dim"))
            cfg.text_dim = j.at("text_dim").get<int32_t>();
        if (j.contains("freq_dim"))
            cfg.freq_dim = j.at("freq_dim").get<int32_t>();
        if (j.contains("rope_freq_dim"))
            cfg.rope_freq_dim = j.at("rope_freq_dim").get<int32_t>();
        if (j.contains("rope_theta"))
            cfg.rope_theta = j.at("rope_theta").get<float>();
        return cfg;
    }
};

struct MiniMaxH3VideoVaeConfig {
    int32_t latent_channels = 24;
    std::vector<float> latents_mean;
    std::vector<float> latents_std;
    int32_t clip_length = 17;
    int32_t token_drop = 0;
    bool decoder_tiling = false;
    int32_t tile_size = 256;
    int32_t tile_overlap_min = 64;
    int32_t out_channels = 3;
    int32_t patch_size = 16;
    int32_t patch_size_t = 4;
    int32_t decoder_num_attention_heads = 32;
    int32_t decoder_attention_head_dim = 64;
    int32_t decoder_num_register_tokens = 4;
    float decoder_rope_theta = 100.0f;
    float decoder_rope_dim_ratio = 0.75f;
    std::array<float, 3> pixel_mean = {0.485f, 0.456f, 0.406f};
    std::array<float, 3> pixel_std = {0.229f, 0.224f, 0.225f};

    static MiniMaxH3VideoVaeConfig from_json_files(const fs::path& wrapper_path, const fs::path& source_path) {
        MiniMaxH3VideoVaeConfig cfg;
        const auto w = read_json_file(wrapper_path);
        if (w.contains("latent_channels"))
            cfg.latent_channels = w.at("latent_channels").get<int32_t>();
        if (w.contains("latents_mean"))
            cfg.latents_mean = w.at("latents_mean").get<std::vector<float>>();
        if (w.contains("latents_std"))
            cfg.latents_std = w.at("latents_std").get<std::vector<float>>();
        if (w.contains("vae_clip_length"))
            cfg.clip_length = w.at("vae_clip_length").get<int32_t>();
        if (w.contains("vae_token_drop"))
            cfg.token_drop = w.at("vae_token_drop").get<int32_t>();
        if (w.contains("vae_decoder_tiling")) {
            if (w.at("vae_decoder_tiling").is_boolean())
                cfg.decoder_tiling = w.at("vae_decoder_tiling").get<bool>();
            else
                cfg.decoder_tiling = w.at("vae_decoder_tiling").get<int32_t>() != 0;
        }
        if (w.contains("vae_tile_size"))
            cfg.tile_size = w.at("vae_tile_size").get<int32_t>();
        if (w.contains("vae_tile_overlap_min"))
            cfg.tile_overlap_min = w.at("vae_tile_overlap_min").get<int32_t>();

        const auto s = read_json_file(source_path);
        if (s.contains("out_ch"))
            cfg.out_channels = s.at("out_ch").get<int32_t>();
        if (s.contains("vae_ratio"))
            cfg.patch_size = s.at("vae_ratio").get<int32_t>();
        if (s.contains("vae_ratio_t"))
            cfg.patch_size_t = s.at("vae_ratio_t").get<int32_t>();
        if (s.contains("pixel_norm_type")) {
            const std::string pnt = s.at("pixel_norm_type").get<std::string>();
            if (pnt == "simple") {
                cfg.pixel_mean = {0.5f, 0.5f, 0.5f};
                cfg.pixel_std = {0.5f, 0.5f, 0.5f};
            } else if (pnt == "raw") {
                cfg.pixel_mean = {0.0f, 0.0f, 0.0f};
                cfg.pixel_std = {1.0f, 1.0f, 1.0f};
            }
        }
        if (s.contains("vit_decoder_kwargs")) {
            const auto& vit = s.at("vit_decoder_kwargs");
            if (vit.contains("heads"))
                cfg.decoder_num_attention_heads = vit.at("heads").get<int32_t>();
            if (vit.contains("dim_head"))
                cfg.decoder_attention_head_dim = vit.at("dim_head").get<int32_t>();
            if (vit.contains("rope_theta"))
                cfg.decoder_rope_theta = vit.at("rope_theta").get<float>();
            if (vit.contains("rope_dim_ratio"))
                cfg.decoder_rope_dim_ratio = vit.at("rope_dim_ratio").get<float>();
        }
        return cfg;
    }
};

struct MiniMaxH3AudioVaeConfig {
    int32_t latent_channels = 32;
    int32_t sampling_rate = 32000;

    static MiniMaxH3AudioVaeConfig from_json_file(const fs::path& path) {
        const auto j = read_json_file(path);
        MiniMaxH3AudioVaeConfig cfg;
        if (j.contains("latent_channels"))
            cfg.latent_channels = j.at("latent_channels").get<int32_t>();
        if (j.contains("sampling_rate"))
            cfg.sampling_rate = j.at("sampling_rate").get<int32_t>();
        return cfg;
    }
};

// Resolves unified IR bundle paths across fl2va, t2va, and ref2va workflows.
struct UnifiedIrBundlePaths {
    fs::path root;
    std::string base_family;
    fs::path tokenizer_dir;
    fs::path text_encoder_cfg;
    fs::path text_preprocess_cfg;
    fs::path vision_xml;
    fs::path text_encoder_xml;
    fs::path video_vae_wrapper_cfg;
    fs::path video_vae_source_cfg;
    fs::path video_vae_encoder_xml;
    fs::path video_vae_decoder_xml;
    fs::path transformer_cfg;
    fs::path transformer_unified_xml;
    fs::path transformer_adaln_xml;
    fs::path transformer_body_xml;
    fs::path audio_vae_cfg;
    fs::path audio_vae_decoder_xml;
    float sigma_shift_video = 12.0f;
    float sigma_shift_audio = 3.0f;
    bool used_fl2va_transformer_fallback = false;

    static std::vector<std::string> candidate_families(const std::string& primary, bool include_fl2va_fallback = true) {
        std::vector<std::string> out;
        auto push_unique = [&](const std::string& f) {
            if (!f.empty() && std::find(out.begin(), out.end(), f) == out.end()) {
                out.push_back(f);
            }
        };
        push_unique(primary);
        push_unique("shared");
        if (include_fl2va_fallback) {
            push_unique("fl2va");
        }
        return out;
    }

    static std::string lookup_family(const fs::path& root,
                                     const std::string& submodel,
                                     const std::string& default_family) {
        const fs::path alias_file = root / "minimax_h3_shared_checkpoint_aliases.json";
        if (fs::exists(alias_file)) {
            try {
                const auto j = read_json_file(alias_file);
                const std::string key = submodel + "_" + default_family;
                if (j.contains(key) && j.at(key).is_string()) {
                    return j.at(key).get<std::string>();
                }
            } catch (...) {
            }
        }
        return default_family;
    }

    static fs::path find_ir_xml_in_families(const fs::path& category_dir,
                                            const std::vector<std::string>& families,
                                            const std::string& submodel,
                                            const std::string& quant_suffix_hint = "") {
        if (!quant_suffix_hint.empty()) {
            for (const std::string& fam : families) {
                const fs::path exact = category_dir / ("minimax_h3_" + fam + "_" + submodel + quant_suffix_hint + ".xml");
                if (fs::exists(exact)) {
                    return exact;
                }
            }
        }

        for (const std::string& fam : families) {
            const std::string prefix = "minimax_h3_" + fam + "_" + submodel + "_";
            std::vector<fs::path> matches;
            if (fs::exists(category_dir)) {
                for (const auto& entry : fs::directory_iterator(category_dir)) {
                    if (!entry.is_regular_file() || entry.path().extension() != ".xml") {
                        continue;
                    }
                    const std::string stem = entry.path().stem().string();
                    if (stem.rfind(prefix, 0) == 0) {
                        // When probing a unified "transformer[_legacygather]", exclude the split
                        // "_adaln_" / "_body_" IRs and (for plain "transformer") the legacygather family.
                        if (submodel == "transformer" || submodel == "transformer_legacygather") {
                            const std::string rest = stem.substr(prefix.size());
                            if (rest.rfind("adaln_", 0) == 0 || rest.rfind("body_", 0) == 0 ||
                                (submodel == "transformer" && rest.rfind("legacygather_", 0) == 0)) {
                                continue;
                            }
                        }
                        matches.push_back(entry.path());
                    }
                }
            }
            if (matches.size() == 1) {
                return matches.front();
            }
        }
        return {};
    }

    static fs::path find_ir_xml(const fs::path& category_dir,
                                const std::string& family,
                                const std::string& submodel,
                                const std::string& quant_suffix_hint = "") {
        return find_ir_xml_in_families(category_dir, candidate_families(family, true), submodel, quant_suffix_hint);
    }

    static fs::path find_transformer_ir_xml(const fs::path& category_dir,
                                            const std::string& family,
                                            const std::string& submodel,
                                            const std::string& quant_suffix_hint,
                                            bool allow_fl2va_fallback,
                                            bool& out_used_fallback) {
        fs::path found = find_ir_xml_in_families(category_dir, {family}, submodel, quant_suffix_hint);
        if (!found.empty()) {
            return found;
        }
        if (family == "ref2va" && allow_fl2va_fallback) {
            found = find_ir_xml_in_families(category_dir, {"fl2va"}, submodel, quant_suffix_hint);
            if (!found.empty()) {
                out_used_fallback = true;
                return found;
            }
        }
        return {};
    }

    static fs::path find_cfg_json(const fs::path& category_dir,
                                  const std::string& family,
                                  const std::string& metadata_stem) {
        for (const std::string& fam : candidate_families(family, true)) {
            const fs::path candidate = category_dir / ("minimax_h3_" + fam + "_" + metadata_stem + ".json");
            if (fs::exists(candidate)) {
                return candidate;
            }
        }
        throw std::runtime_error("Missing config JSON for '" + metadata_stem + "' under " + category_dir.string());
    }

    static UnifiedIrBundlePaths resolve(const fs::path& model_dir,
                                        const std::string& task,
                                        bool split_adaln,
                                        bool legacy_adaln_gather,
                                        bool allow_fl2va_transformer_fallback,
                                        const std::string& text_quant_suffix,
                                        const std::string& vision_quant_suffix,
                                        const std::string& transformer_quant_suffix,
                                        const std::string& video_vae_quant_suffix,
                                        const std::string& audio_vae_quant_suffix) {
        UnifiedIrBundlePaths p;
        p.root = fs::absolute(model_dir);
        if (!fs::exists(p.root / "diffusion_models") || !fs::exists(p.root / "text_encoders") ||
            !fs::exists(p.root / "vae")) {
            throw std::runtime_error("Expected unified IR bundle with diffusion_models/, text_encoders/, vae/ under: " +
                                     p.root.string());
        }

        p.base_family = (task == "ref2va") ? "ref2va" : "fl2va";
        const std::string text_fam = lookup_family(p.root, "text_encoder", p.base_family);
        const std::string video_vae_fam = lookup_family(p.root, "video_vae", p.base_family);
        const std::string audio_vae_fam = lookup_family(p.root, "audio_vae", p.base_family);

        p.tokenizer_dir = p.root / "tokenizer" / p.base_family;
        if (!fs::exists(p.tokenizer_dir) && fs::exists(p.root / "tokenizer" / "fl2va")) {
            p.tokenizer_dir = p.root / "tokenizer" / "fl2va";
        }
        p.text_encoder_cfg = find_cfg_json(p.root / "text_encoders", text_fam, "text_encoder_config");
        p.text_preprocess_cfg =
            find_cfg_json(p.root / "text_encoders", text_fam, "text_encoder_preprocessor_config");
        p.vision_xml = find_ir_xml(p.root / "text_encoders", text_fam, "vision", vision_quant_suffix);
        p.text_encoder_xml = find_ir_xml(p.root / "text_encoders", text_fam, "text_encoder", text_quant_suffix);

        p.video_vae_wrapper_cfg = find_cfg_json(p.root / "vae", video_vae_fam, "video_vae_wrapper_config");
        p.video_vae_source_cfg = find_cfg_json(p.root / "vae", video_vae_fam, "video_vae_source_config");
        p.video_vae_encoder_xml =
            find_ir_xml(p.root / "vae", video_vae_fam, "video_vae_encoder", video_vae_quant_suffix);
        p.video_vae_decoder_xml =
            find_ir_xml(p.root / "vae", video_vae_fam, "video_vae_decoder", video_vae_quant_suffix);

        p.transformer_cfg = find_cfg_json(p.root / "diffusion_models", p.base_family, "transformer_config");
        // Four transformer IR variants: {segment-slice, legacy per-block Gather} x {unified, split}.
        const std::string tr_stem = legacy_adaln_gather ? "transformer_legacygather" : "transformer";
        if (!split_adaln) {
            p.transformer_unified_xml = find_transformer_ir_xml(p.root / "diffusion_models",
                                                                p.base_family,
                                                                tr_stem,
                                                                transformer_quant_suffix,
                                                                allow_fl2va_transformer_fallback,
                                                                p.used_fl2va_transformer_fallback);
        } else {
            p.transformer_adaln_xml = find_transformer_ir_xml(p.root / "diffusion_models",
                                                              p.base_family,
                                                              tr_stem + "_adaln",
                                                              transformer_quant_suffix,
                                                              allow_fl2va_transformer_fallback,
                                                              p.used_fl2va_transformer_fallback);
            p.transformer_body_xml = find_transformer_ir_xml(p.root / "diffusion_models",
                                                             p.base_family,
                                                             tr_stem + "_body",
                                                             transformer_quant_suffix,
                                                             allow_fl2va_transformer_fallback,
                                                             p.used_fl2va_transformer_fallback);
        }

        p.audio_vae_cfg = find_cfg_json(p.root / "vae", audio_vae_fam, "audio_vae_config");
        p.audio_vae_decoder_xml =
            find_ir_xml(p.root / "vae", audio_vae_fam, "audio_vae_decoder", audio_vae_quant_suffix);

        fs::path model_idx = p.root / "model_index" / ("minimax_h3_" + p.base_family + "_model_index.json");
        if (!fs::exists(model_idx)) {
            model_idx = p.root / "model_index" / "minimax_h3_fl2va_model_index.json";
        }
        if (!fs::exists(model_idx)) {
            model_idx = p.root / "model_index.json";
        }
        if (fs::exists(model_idx)) {
            const auto mi = read_json_file(model_idx);
            if (mi.contains("_minimax_h3") && mi.at("_minimax_h3").contains("sigma_shift_scales")) {
                const auto& sc = mi.at("_minimax_h3").at("sigma_shift_scales");
                if (sc.contains("video"))
                    p.sigma_shift_video = sc.at("video").get<float>();
                if (sc.contains("audio"))
                    p.sigma_shift_audio = sc.at("audio").get<float>();
            }
        }
        if (fs::exists(p.root / "scheduler" / "scheduler_config.json")) {
            const auto sc = read_json_file(p.root / "scheduler" / "scheduler_config.json");
            if (sc.contains("shift"))
                p.sigma_shift_video = sc.at("shift").get<float>();
        }
        if (fs::exists(p.root / "audio_scheduler" / "scheduler_config.json")) {
            const auto sc = read_json_file(p.root / "audio_scheduler" / "scheduler_config.json");
            if (sc.contains("shift"))
                p.sigma_shift_audio = sc.at("shift").get<float>();
        }
        return p;
    }
};

}  // namespace minimax_h3_sample
