// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "minimax_h3_config.hpp"

#include <openvino/core/type/bfloat16.hpp>
#include <openvino/core/type/float16.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/result.hpp>
#include <openvino/openvino.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace minimax_h3_sample {

constexpr float kPi = 3.14159265358979323846f;

// ---------------------------------------------------------------------------
// PyTorch-CPU-compatible MT19937 + Box-Muller normal generator
// ---------------------------------------------------------------------------
class TorchMt19937 {
public:
    explicit TorchMt19937(uint64_t seed) {
        state_[0] = static_cast<uint32_t>(seed & 0xffffffffull);
        for (int32_t j = 1; j < kN; ++j) {
            state_[static_cast<size_t>(j)] =
                1812433253u * (state_[static_cast<size_t>(j - 1)] ^ (state_[static_cast<size_t>(j - 1)] >> 30)) +
                static_cast<uint32_t>(j);
        }
        left_ = 1;
        next_ = 0;
    }

    uint32_t operator()() {
        if (--left_ == 0) {
            next_state();
        }
        uint32_t y = state_[next_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }

private:
    static constexpr int32_t kN = 624;
    static constexpr int32_t kM = 397;
    static constexpr uint32_t kMatrixA = 0x9908b0dfu;
    static constexpr uint32_t kUMask = 0x80000000u;
    static constexpr uint32_t kLMask = 0x7fffffffu;

    std::array<uint32_t, static_cast<size_t>(kN)> state_{};
    uint32_t left_ = 1;
    uint32_t next_ = 0;

    static uint32_t mix_bits(uint32_t u, uint32_t v) { return (u & kUMask) | (v & kLMask); }
    static uint32_t twist(uint32_t u, uint32_t v) { return (mix_bits(u, v) >> 1) ^ (v & 1u ? kMatrixA : 0u); }

    void next_state() {
        uint32_t* p = state_.data();
        left_ = static_cast<uint32_t>(kN);
        next_ = 0;
        for (int32_t j = kN - kM + 1; --j; ++p) {
            *p = p[kM] ^ twist(p[0], p[1]);
        }
        for (int32_t j = kM; --j; ++p) {
            *p = p[kM - kN] ^ twist(p[0], p[1]);
        }
        *p = p[kM - kN] ^ twist(p[0], state_[0]);
    }
};

inline void torch_randn_fill(TorchMt19937& engine, float* data, size_t size) {
    if (size == 0 || size % 16 != 0) {
        throw std::runtime_error("torch_randn_fill requires positive size divisible by 16, got " +
                                 std::to_string(size));
    }
    constexpr uint32_t kMask = (1u << 24) - 1u;
    constexpr float kDivisor = 1.0f / static_cast<float>(1u << 24);
    for (size_t i = 0; i < size; ++i) {
        data[i] = static_cast<float>(engine() & kMask) * kDivisor;
    }
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    for (size_t i = 0; i + 16 <= size; i += 16) {
        float* blk = data + i;
        for (int j = 0; j < 8; ++j) {
            const float u1 = 1.0f - blk[j];
            const float u2 = blk[j + 8];
            const float radius = std::sqrt(-2.0f * std::log(u1));
            const float theta = static_cast<float>(kTwoPi * static_cast<double>(u2));
            blk[j] = radius * std::cos(theta);
            blk[j + 8] = radius * std::sin(theta);
        }
    }
}

// ---------------------------------------------------------------------------
// 2x2 Spatial Patchify / Unpatchify + Noise Generation
// ---------------------------------------------------------------------------
inline ov::Tensor patchify_2x2(
    const ov::Tensor& grid, int32_t channels, int32_t height, int32_t width, int32_t ph, int32_t pw) {
    const int32_t gh = height / ph;
    const int32_t gw = width / pw;
    const float* src = grid.data<const float>();
    ov::Tensor rows(ov::element::f32, ov::Shape{static_cast<size_t>(gh * gw), static_cast<size_t>(channels * ph * pw)});
    float* dst = rows.data<float>();
    for (int32_t h = 0; h < gh; ++h) {
        for (int32_t w = 0; w < gw; ++w) {
            const int32_t row = h * gw + w;
            for (int32_t c = 0; c < channels; ++c) {
                for (int32_t phi = 0; phi < ph; ++phi) {
                    for (int32_t pwi = 0; pwi < pw; ++pwi) {
                        const int32_t idx = c * (ph * pw) + phi * pw + pwi;
                        const int32_t src_h = h * ph + phi;
                        const int32_t src_w = w * pw + pwi;
                        const size_t src_index = (static_cast<size_t>(c) * height + src_h) * width + src_w;
                        dst[static_cast<size_t>(row) * channels * ph * pw + idx] = src[src_index];
                    }
                }
            }
        }
    }
    return rows;
}

inline ov::Tensor unpatchify_2x2(
    const ov::Tensor& rows, int32_t channels, int32_t height, int32_t width, int32_t ph, int32_t pw) {
    const int32_t gh = height / ph;
    const int32_t gw = width / pw;
    const float* src = rows.data<const float>();
    ov::Tensor grid(ov::element::f32,
                    ov::Shape{static_cast<size_t>(channels), static_cast<size_t>(height), static_cast<size_t>(width)});
    float* dst = grid.data<float>();
    for (int32_t h = 0; h < gh; ++h) {
        for (int32_t w = 0; w < gw; ++w) {
            const int32_t row = h * gw + w;
            for (int32_t c = 0; c < channels; ++c) {
                for (int32_t phi = 0; phi < ph; ++phi) {
                    for (int32_t pwi = 0; pwi < pw; ++pwi) {
                        const int32_t idx = c * (ph * pw) + phi * pw + pwi;
                        const int32_t dst_h = h * ph + phi;
                        const int32_t dst_w = w * pw + pwi;
                        const size_t dst_index = (static_cast<size_t>(c) * height + dst_h) * width + dst_w;
                        dst[dst_index] = src[static_cast<size_t>(row) * channels * ph * pw + idx];
                    }
                }
            }
        }
    }
    return grid;
}

inline ov::Tensor make_torch_video_noise_rows(
    TorchMt19937& engine, int32_t channels, int32_t num_frames, int32_t height, int32_t width, int32_t ph, int32_t pw) {
    std::vector<float> raw(static_cast<size_t>(channels) * num_frames * height * width);
    torch_randn_fill(engine, raw.data(), raw.size());

    const int32_t gh = height / ph;
    const int32_t gw = width / pw;
    const int32_t patch_dim = channels * ph * pw;
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t fhw = static_cast<size_t>(num_frames) * hw;
    ov::Tensor rows(ov::element::f32,
                    ov::Shape{static_cast<size_t>(num_frames) * gh * gw, static_cast<size_t>(patch_dim)});
    ov::Tensor frame_grid(
        ov::element::f32,
        ov::Shape{static_cast<size_t>(channels), static_cast<size_t>(height), static_cast<size_t>(width)});
    for (int32_t f = 0; f < num_frames; ++f) {
        float* grid_dst = frame_grid.data<float>();
        for (int32_t c = 0; c < channels; ++c) {
            std::memcpy(grid_dst + static_cast<size_t>(c) * hw,
                        raw.data() + static_cast<size_t>(c) * fhw + static_cast<size_t>(f) * hw,
                        hw * sizeof(float));
        }
        auto frame_rows = patchify_2x2(frame_grid, channels, height, width, ph, pw);
        std::memcpy(static_cast<char*>(rows.data()) + static_cast<size_t>(f) * gh * gw * patch_dim * sizeof(float),
                    frame_rows.data(),
                    frame_rows.get_byte_size());
    }
    return rows;
}

inline ov::Tensor make_torch_audio_noise_rows(TorchMt19937& engine, int32_t rows, int32_t cols) {
    ov::Tensor noise(ov::element::f32, ov::Shape{static_cast<size_t>(rows), static_cast<size_t>(cols)});
    torch_randn_fill(engine, noise.data<float>(), noise.get_size());
    return noise;
}

// ---------------------------------------------------------------------------
// Qwen3-VL Vision Preprocessing + Baked pos_embed extraction
// ---------------------------------------------------------------------------
inline std::optional<ov::Tensor> extract_pos_embed_from_vision_model(const std::shared_ptr<ov::Model>& model) {
    constexpr const char* kPosEmbedCacheResultName = "__pos_embed_cache__";
    for (const auto& result : model->get_results()) {
        if (result->get_friendly_name() == kPosEmbedCacheResultName) {
            auto const_node =
                std::dynamic_pointer_cast<ov::op::v0::Constant>(result->input_value(0).get_node_shared_ptr());
            if (!const_node) {
                throw std::runtime_error("Cached vision IR __pos_embed_cache__ result is not a Constant");
            }
            ov::Tensor tensor(const_node->get_element_type(), const_node->get_shape());
            std::memcpy(tensor.data(), const_node->get_data_ptr(), tensor.get_byte_size());
            model->remove_result(result);
            return tensor;
        }
    }
    return std::nullopt;
}

inline ov::Tensor tensor_to_f32(const ov::Tensor& src) {
    if (src.get_element_type() == ov::element::f32) {
        return src;
    }
    ov::Tensor dst(ov::element::f32, src.get_shape());
    float* out = dst.data<float>();
    const size_t total = src.get_size();
    if (src.get_element_type() == ov::element::bf16) {
        const auto* in = src.data<const ov::bfloat16>();
        for (size_t i = 0; i < total; ++i)
            out[i] = static_cast<float>(in[i]);
        return dst;
    }
    if (src.get_element_type() == ov::element::f16) {
        const auto* in = src.data<const ov::float16>();
        for (size_t i = 0; i < total; ++i)
            out[i] = static_cast<float>(in[i]);
        return dst;
    }
    throw std::runtime_error("Unsupported pos_embed dtype in tensor_to_f32");
}

inline std::pair<size_t, size_t> smart_resize(
    size_t height, size_t width, size_t factor, size_t min_pixels, size_t max_pixels) {
    height = std::max(height, factor);
    width = std::max(width, factor);
    auto round_to_factor = [factor](double value) {
        return std::max(factor, static_cast<size_t>(std::round(value / static_cast<double>(factor)) * factor));
    };
    size_t h_bar = round_to_factor(static_cast<double>(height));
    size_t w_bar = round_to_factor(static_cast<double>(width));
    const double pixels = static_cast<double>(height) * static_cast<double>(width);
    if (static_cast<double>(h_bar) * static_cast<double>(w_bar) > static_cast<double>(max_pixels)) {
        const double beta = std::sqrt(pixels / static_cast<double>(max_pixels));
        h_bar = std::max(factor, static_cast<size_t>(std::floor(height / beta / factor) * factor));
        w_bar = std::max(factor, static_cast<size_t>(std::floor(width / beta / factor) * factor));
    } else if (static_cast<double>(h_bar) * static_cast<double>(w_bar) < static_cast<double>(min_pixels)) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / pixels);
        h_bar = static_cast<size_t>(std::ceil(height * beta / factor) * factor);
        w_bar = static_cast<size_t>(std::ceil(width * beta / factor) * factor);
    }
    return {h_bar, w_bar};
}

struct VisionPreparedInputs {
    ov::Tensor pixel_values;
    ov::Tensor grid_thw;
    ov::Tensor pos_embeds;
    ov::Tensor rotary_cos;
    ov::Tensor rotary_sin;
    int32_t vision_grid_h = 0;
    int32_t vision_grid_w = 0;
    int64_t num_visual_tokens = 0;
};

inline VisionPreparedInputs preprocess_qwen3vl_vision(const ov::Tensor& image_u8_nhwc,
                                                      const ov::Tensor& pos_embed_weight,
                                                      const Qwen3VLVisionConfig& vision_cfg,
                                                      const VisionPreprocessConfig& prep_cfg) {
    const auto img_shape = image_u8_nhwc.get_shape();
    if (img_shape.size() != 4 || img_shape[0] != 1 || img_shape[3] != 3) {
        throw std::runtime_error("preprocess_qwen3vl_vision expects (1, H, W, 3) u8 tensor");
    }
    const size_t in_h = img_shape[1];
    const size_t in_w = img_shape[2];
    const size_t channels = 3;
    const size_t patch_size = static_cast<size_t>(prep_cfg.patch_size);
    const size_t merge_size = static_cast<size_t>(prep_cfg.merge_size);
    const size_t temporal_patch = static_cast<size_t>(prep_cfg.temporal_patch_size);
    const size_t factor = patch_size * merge_size;

    const auto [out_h, out_w] = smart_resize(
        in_h, in_w, factor, static_cast<size_t>(prep_cfg.min_pixels), static_cast<size_t>(prep_cfg.max_pixels));

    // Bilinear resize HWC u8 -> CHW f32 normalized
    std::vector<float> frame_chw(channels * out_h * out_w);
    {
        const uint8_t* src = image_u8_nhwc.data<const uint8_t>();
        const float scale_y = static_cast<float>(in_h) / static_cast<float>(out_h);
        const float scale_x = static_cast<float>(in_w) / static_cast<float>(out_w);
        std::array<float, 3> norm_scale{};
        std::array<float, 3> norm_offset{};
        for (size_t c = 0; c < 3; ++c) {
            norm_scale[c] = 1.0f / (255.0f * prep_cfg.image_std[c]);
            norm_offset[c] = -prep_cfg.image_mean[c] / prep_cfg.image_std[c];
        }
        const size_t plane = out_h * out_w;
        for (size_t y = 0; y < out_h; ++y) {
            float in_y = std::clamp((static_cast<float>(y) + 0.5f) * scale_y - 0.5f, 0.0f, static_cast<float>(in_h - 1));
            const size_t y0 = static_cast<size_t>(std::floor(in_y));
            const size_t y1 = std::min(y0 + 1, in_h - 1);
            const float wy = in_y - static_cast<float>(y0);
            const float w0y = 1.0f - wy;
            for (size_t x = 0; x < out_w; ++x) {
                float in_x =
                    std::clamp((static_cast<float>(x) + 0.5f) * scale_x - 0.5f, 0.0f, static_cast<float>(in_w - 1));
                const size_t x0 = static_cast<size_t>(std::floor(in_x));
                const size_t x1 = std::min(x0 + 1, in_w - 1);
                const float wx = in_x - static_cast<float>(x0);
                const float w00 = w0y * (1.0f - wx);
                const float w01 = w0y * wx;
                const float w10 = wy * (1.0f - wx);
                const float w11 = wy * wx;
                const uint8_t* p00 = src + (y0 * in_w + x0) * 3;
                const uint8_t* p01 = src + (y0 * in_w + x1) * 3;
                const uint8_t* p10 = src + (y1 * in_w + x0) * 3;
                const uint8_t* p11 = src + (y1 * in_w + x1) * 3;
                for (size_t c = 0; c < 3; ++c) {
                    const float v = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                    frame_chw[c * plane + y * out_w + x] = v * norm_scale[c] + norm_offset[c];
                }
            }
        }
    }

    // Pad single image to temporal_patch_size frames by repeating
    std::vector<float> stacked(temporal_patch * frame_chw.size());
    for (size_t t = 0; t < temporal_patch; ++t) {
        std::copy(frame_chw.begin(), frame_chw.end(), stacked.begin() + t * frame_chw.size());
    }

    const int64_t grid_t = 1;
    const int64_t grid_h = static_cast<int64_t>(out_h / patch_size);
    const int64_t grid_w = static_cast<int64_t>(out_w / patch_size);
    const int64_t total_patches = grid_t * grid_h * grid_w;
    const size_t merged_h = static_cast<size_t>(grid_h) / merge_size;
    const size_t merged_w = static_cast<size_t>(grid_w) / merge_size;

    ov::Tensor grid_thw(ov::element::i64, {1, 3});
    int64_t* gptr = grid_thw.data<int64_t>();
    gptr[0] = grid_t;
    gptr[1] = grid_h;
    gptr[2] = grid_w;

    const size_t patch_stride = channels * temporal_patch * patch_size * patch_size;
    ov::Tensor pixel_values(ov::element::f32,
                            {static_cast<size_t>(total_patches), channels, temporal_patch, patch_size, patch_size});
    {
        float* out = pixel_values.data<float>();
        const size_t frame_stride = channels * out_h * out_w;
        size_t patch_offset = 0;
        for (size_t bh = 0; bh < merged_h; ++bh) {
            for (size_t bw = 0; bw < merged_w; ++bw) {
                for (size_t mh = 0; mh < merge_size; ++mh) {
                    for (size_t mw = 0; mw < merge_size; ++mw) {
                        float* dst = out + patch_offset * patch_stride;
                        size_t dst_idx = 0;
                        const size_t h_idx = (bh * merge_size + mh) * patch_size;
                        const size_t w_idx = (bw * merge_size + mw) * patch_size;
                        for (size_t c = 0; c < channels; ++c) {
                            for (size_t tp = 0; tp < temporal_patch; ++tp) {
                                const size_t t_idx = tp * frame_stride;
                                for (size_t ph = 0; ph < patch_size; ++ph) {
                                    for (size_t pw = 0; pw < patch_size; ++pw) {
                                        dst[dst_idx++] = stacked[t_idx + (c * out_h + h_idx + ph) * out_w + w_idx + pw];
                                    }
                                }
                            }
                        }
                        ++patch_offset;
                    }
                }
            }
        }
    }

    // Interpolate 2D pos_embed_weight
    const ov::Tensor weight_f32 = tensor_to_f32(pos_embed_weight);
    const int64_t num_pos = static_cast<int64_t>(weight_f32.get_shape()[0]);
    const int64_t vhidden = static_cast<int64_t>(weight_f32.get_shape()[1]);
    const int64_t num_grid = static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(num_pos))));
    ov::Tensor pos_embeds(ov::element::f32, {static_cast<size_t>(total_patches), static_cast<size_t>(vhidden)});
    {
        const float* weight = weight_f32.data<const float>();
        std::vector<float> pos_hw(static_cast<size_t>(grid_h * grid_w * vhidden));
        for (int64_t yy = 0; yy < grid_h; ++yy) {
            const float hy =
                (grid_h == 1) ? 0.0f : (static_cast<float>(yy) * static_cast<float>(num_grid - 1) / (grid_h - 1));
            const int64_t y0 = static_cast<int64_t>(std::floor(hy));
            const int64_t y1 = std::min(y0 + 1, num_grid - 1);
            const float dh = hy - static_cast<float>(y0);
            const float w_y0 = 1.0f - dh;
            const float* row_y0 = weight + y0 * num_grid * vhidden;
            const float* row_y1 = weight + y1 * num_grid * vhidden;
            for (int64_t xx = 0; xx < grid_w; ++xx) {
                const float wx =
                    (grid_w == 1) ? 0.0f : (static_cast<float>(xx) * static_cast<float>(num_grid - 1) / (grid_w - 1));
                const int64_t x0 = static_cast<int64_t>(std::floor(wx));
                const int64_t x1 = std::min(x0 + 1, num_grid - 1);
                const float dw = wx - static_cast<float>(x0);
                const float w00 = w_y0 * (1.0f - dw);
                const float w01 = w_y0 * dw;
                const float w10 = dh * (1.0f - dw);
                const float w11 = dh * dw;
                const float* p00 = row_y0 + x0 * vhidden;
                const float* p01 = row_y0 + x1 * vhidden;
                const float* p10 = row_y1 + x0 * vhidden;
                const float* p11 = row_y1 + x1 * vhidden;
                float* dst = pos_hw.data() + static_cast<size_t>((yy * grid_w + xx) * vhidden);
                for (int64_t k = 0; k < vhidden; ++k) {
                    dst[k] = w00 * p00[k] + w01 * p01[k] + w10 * p10[k] + w11 * p11[k];
                }
            }
        }
        float* out = pos_embeds.data<float>();
        size_t offset = 0;
        for (size_t bh = 0; bh < merged_h; ++bh) {
            for (size_t bw = 0; bw < merged_w; ++bw) {
                for (size_t mh = 0; mh < merge_size; ++mh) {
                    for (size_t mw = 0; mw < merge_size; ++mw) {
                        const size_t h_idx = bh * merge_size + mh;
                        const size_t w_idx = bw * merge_size + mw;
                        std::copy_n(pos_hw.data() + (h_idx * static_cast<size_t>(grid_w) + w_idx) * vhidden,
                                    static_cast<size_t>(vhidden),
                                    out + offset * static_cast<size_t>(vhidden));
                        ++offset;
                    }
                }
            }
        }
    }

    // Vision 2D rotary cos/sin
    const int32_t head_dim = vision_cfg.head_dim();
    const int32_t rotary_dim = head_dim / 2;
    const int32_t inv_len = rotary_dim / 2;
    ov::Tensor rotary_cos(ov::element::f32, {static_cast<size_t>(total_patches), static_cast<size_t>(head_dim)});
    ov::Tensor rotary_sin(ov::element::f32, {static_cast<size_t>(total_patches), static_cast<size_t>(head_dim)});
    {
        std::vector<float> inv_freq(static_cast<size_t>(inv_len));
        for (int32_t i = 0; i < inv_len; ++i) {
            inv_freq[static_cast<size_t>(i)] =
                1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(rotary_dim));
        }
        float* cos_out = rotary_cos.data<float>();
        float* sin_out = rotary_sin.data<float>();
        size_t offset = 0;
        for (size_t bh = 0; bh < merged_h; ++bh) {
            for (size_t bw = 0; bw < merged_w; ++bw) {
                for (size_t mh = 0; mh < merge_size; ++mh) {
                    for (size_t mw = 0; mw < merge_size; ++mw) {
                        const float r = static_cast<float>(bh * merge_size + mh);
                        const float c = static_cast<float>(bw * merge_size + mw);
                        float* cp = cos_out + offset * static_cast<size_t>(head_dim);
                        float* sp = sin_out + offset * static_cast<size_t>(head_dim);
                        for (int32_t j = 0; j < inv_len; ++j) {
                            const float fr = r * inv_freq[static_cast<size_t>(j)];
                            const float fc = c * inv_freq[static_cast<size_t>(j)];
                            cp[j] = std::cos(fr);
                            sp[j] = std::sin(fr);
                            cp[inv_len + j] = std::cos(fc);
                            sp[inv_len + j] = std::sin(fc);
                        }
                        for (int32_t j = 0; j < rotary_dim; ++j) {
                            cp[rotary_dim + j] = cp[j];
                            sp[rotary_dim + j] = sp[j];
                        }
                        ++offset;
                    }
                }
            }
        }
    }

    VisionPreparedInputs res;
    res.pixel_values = std::move(pixel_values);
    res.grid_thw = std::move(grid_thw);
    res.pos_embeds = std::move(pos_embeds);
    res.rotary_cos = std::move(rotary_cos);
    res.rotary_sin = std::move(rotary_sin);
    res.vision_grid_h = static_cast<int32_t>(merged_h);
    res.vision_grid_w = static_cast<int32_t>(merged_w);
    res.num_visual_tokens = static_cast<int64_t>(merged_h * merged_w);
    return res;
}

// ---------------------------------------------------------------------------
// Text Encoder 3D Interleaved mRoPE Tables (0, 1, or N vision blocks)
// ---------------------------------------------------------------------------
struct VisionBlock {
    int32_t token_start = 0;  // index of first <image_pad> token (after <vision_start>)
    int32_t grid_h = 0;
    int32_t grid_w = 0;
};

inline std::pair<ov::Tensor, ov::Tensor> compute_text_encoder_rope_tables(
    int32_t num_tokens,
    const std::vector<VisionBlock>& vision_blocks,
    int32_t head_dim,
    float rope_theta,
    const std::vector<int32_t>& mrope_section) {
    struct Pos3 {
        float t = 0.0f;
        float h = 0.0f;
        float w = 0.0f;
    };
    std::vector<Pos3> pos(static_cast<size_t>(num_tokens));
    int32_t cursor = 0;
    int32_t cur = 0;
    for (const auto& blk : vision_blocks) {
        if (blk.grid_h <= 0 || blk.grid_w <= 0) {
            continue;
        }
        for (int32_t i = cursor; i < blk.token_start; ++i) {
            pos[static_cast<size_t>(i)] = {static_cast<float>(cur), static_cast<float>(cur), static_cast<float>(cur)};
            ++cur;
        }
        for (int32_t r = 0; r < blk.grid_h; ++r) {
            for (int32_t c = 0; c < blk.grid_w; ++c) {
                const int32_t idx = blk.token_start + r * blk.grid_w + c;
                pos[static_cast<size_t>(idx)] = {static_cast<float>(cur),
                                                 static_cast<float>(cur + r),
                                                 static_cast<float>(cur + c)};
            }
        }
        cur += std::max(blk.grid_h, blk.grid_w);
        cursor = blk.token_start + blk.grid_h * blk.grid_w;
    }
    for (int32_t i = cursor; i < num_tokens; ++i) {
        pos[static_cast<size_t>(i)] = {static_cast<float>(cur), static_cast<float>(cur), static_cast<float>(cur)};
        ++cur;
    }

    const int32_t half = head_dim / 2;
    std::vector<float> inv_freq(static_cast<size_t>(half));
    for (int32_t i = 0; i < half; ++i) {
        inv_freq[static_cast<size_t>(i)] =
            1.0f / std::pow(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
    }
    ov::Tensor cos_t(ov::element::f32, ov::Shape{static_cast<size_t>(num_tokens), static_cast<size_t>(head_dim)});
    ov::Tensor sin_t(ov::element::f32, ov::Shape{static_cast<size_t>(num_tokens), static_cast<size_t>(head_dim)});
    float* cv = cos_t.data<float>();
    float* sv = sin_t.data<float>();
    for (int32_t tok = 0; tok < num_tokens; ++tok) {
        const std::array<float, 3> axes = {
            pos[static_cast<size_t>(tok)].t, pos[static_cast<size_t>(tok)].h, pos[static_cast<size_t>(tok)].w};
        std::vector<float> freqs(static_cast<size_t>(half));
        for (int32_t i = 0; i < half; ++i) {
            freqs[static_cast<size_t>(i)] = axes[0] * inv_freq[static_cast<size_t>(i)];
        }
        for (int32_t axis = 1; axis <= 2; ++axis) {
            const int32_t length = mrope_section[static_cast<size_t>(axis)] * 3;
            for (int32_t i = axis; i < length; i += 3) {
                freqs[static_cast<size_t>(i)] = axes[static_cast<size_t>(axis)] * inv_freq[static_cast<size_t>(i)];
            }
        }
        for (int32_t i = 0; i < half; ++i) {
            const float c = std::cos(freqs[static_cast<size_t>(i)]);
            const float s = std::sin(freqs[static_cast<size_t>(i)]);
            cv[static_cast<size_t>(tok) * head_dim + i] = c;
            cv[static_cast<size_t>(tok) * head_dim + half + i] = c;
            sv[static_cast<size_t>(tok) * head_dim + i] = s;
            sv[static_cast<size_t>(tok) * head_dim + half + i] = s;
        }
    }
    return {cos_t, sin_t};
}

// ---------------------------------------------------------------------------
// Transformer Runtime Inputs (3D RoPE + AdaLN/Timestep Indices) & Scheduler
// ---------------------------------------------------------------------------
struct TransformerRuntimeInputs {
    ov::Tensor rope_cos;
    ov::Tensor rope_sin;
    ov::Tensor adaln_gather_indices;
    ov::Tensor timestep_gather_indices;
};

inline TransformerRuntimeInputs compute_transformer_runtime_inputs(const MiniMaxH3TransformerConfig& cfg,
                                                                   int32_t num_text,
                                                                   int32_t num_cond_video,
                                                                   int32_t num_target_video,
                                                                   int32_t num_audio,
                                                                   int32_t target_grid_h,
                                                                   int32_t target_grid_w) {
    const int32_t cond_start = num_text;
    const int32_t audio_start = num_text + num_cond_video;
    const int32_t target_start = num_text + num_cond_video + num_audio;
    const int32_t seq_len = target_start + num_target_video;

    const int32_t grid_h = std::max(1, target_grid_h);
    const int32_t grid_w = std::max(1, target_grid_w);
    const int32_t rows_per_frame = grid_h * grid_w;
    const int32_t num_target_frames = std::max(1, num_target_video / rows_per_frame);
    const int32_t num_audio_latents = std::max(1, num_audio / 2);

    const float sqrt_area = std::sqrt(static_cast<float>(grid_h) * static_cast<float>(grid_w));
    auto spatial_grid = [&](int32_t dim) {
        std::vector<float> g(static_cast<size_t>(dim));
        const float ratio = static_cast<float>(dim) / sqrt_area;
        const float left = (1.0f - ratio) / 2.0f;
        for (int32_t i = 0; i < dim; ++i) {
            g[static_cast<size_t>(i)] = (left + static_cast<float>(i) * ratio / static_cast<float>(dim)) * 32.0f;
        }
        return g;
    };
    const auto h_grid = spatial_grid(grid_h);
    const auto w_grid = spatial_grid(grid_w);

    static constexpr int32_t kFramesPerLatent[5] = {1, 4, 4, 4, 4};
    std::vector<float> t_grid(static_cast<size_t>(num_target_frames));
    {
        float acc = static_cast<float>(num_text);
        for (int32_t i = 0; i < num_target_frames; ++i) {
            t_grid[static_cast<size_t>(i)] = acc;
            acc += (5.0f / 3.0f) * static_cast<float>(kFramesPerLatent[i % 5]);
        }
    }

    struct Pos3 {
        float t = 0.0f;
        float h = 0.0f;
        float w = 0.0f;
    };
    std::vector<Pos3> pos(static_cast<size_t>(seq_len));
    for (int32_t r = 0; r < num_text; ++r) {
        pos[static_cast<size_t>(r)] = {static_cast<float>(r), 0.0f, 0.0f};
    }
    for (int32_t r = 0; r < num_cond_video; ++r) {
        const int32_t local = r % rows_per_frame;
        pos[static_cast<size_t>(cond_start + r)] = {static_cast<float>(num_text),
                                                    h_grid[static_cast<size_t>(local / grid_w)],
                                                    w_grid[static_cast<size_t>(local % grid_w)]};
    }
    for (int32_t r = 0; r < num_audio; ++r) {
        const int32_t lat_idx = r % num_audio_latents;
        const bool ch1 = r >= num_audio_latents;
        pos[static_cast<size_t>(audio_start + r)] = {
            static_cast<float>(num_text + lat_idx), 0.0f, ch1 ? w_grid.back() : w_grid.front()};
    }
    for (int32_t r = 0; r < num_target_video; ++r) {
        const int32_t frame = std::min(r / rows_per_frame, num_target_frames - 1);
        const int32_t local = r % rows_per_frame;
        pos[static_cast<size_t>(target_start + r)] = {t_grid[static_cast<size_t>(frame)],
                                                      h_grid[static_cast<size_t>(local / grid_w)],
                                                      w_grid[static_cast<size_t>(local % grid_w)]};
    }

    std::vector<float> inv_freq(static_cast<size_t>(cfg.rope_freq_dim));
    for (int32_t i = 0; i < cfg.rope_freq_dim; ++i) {
        inv_freq[static_cast<size_t>(i)] =
            1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * i) / static_cast<float>(2 * cfg.rope_freq_dim));
    }
    const int32_t half = 3 * cfg.rope_freq_dim;
    const int32_t full = 2 * half;
    ov::Tensor rope_cos(ov::element::f32, ov::Shape{static_cast<size_t>(seq_len), static_cast<size_t>(full)});
    ov::Tensor rope_sin(ov::element::f32, ov::Shape{static_cast<size_t>(seq_len), static_cast<size_t>(full)});
    float* cv = rope_cos.data<float>();
    float* sv = rope_sin.data<float>();
    for (int32_t r = 0; r < seq_len; ++r) {
        const std::array<float, 3> axes = {
            pos[static_cast<size_t>(r)].t, pos[static_cast<size_t>(r)].h, pos[static_cast<size_t>(r)].w};
        std::vector<float> freqs(static_cast<size_t>(half));
        for (int32_t axis = 0; axis < 3; ++axis) {
            for (int32_t i = 0; i < cfg.rope_freq_dim; ++i) {
                freqs[static_cast<size_t>(axis * cfg.rope_freq_dim + i)] =
                    axes[static_cast<size_t>(axis)] * inv_freq[static_cast<size_t>(i)];
            }
        }
        for (int32_t c = 0; c < full; ++c) {
            const float f = freqs[static_cast<size_t>(c % half)];
            cv[static_cast<size_t>(r) * full + c] = std::cos(f);
            sv[static_cast<size_t>(r) * full + c] = std::sin(f);
        }
    }

    ov::Tensor adaln_idx(ov::element::i64, ov::Shape{static_cast<size_t>(seq_len)});
    ov::Tensor ts_idx(ov::element::i64, ov::Shape{static_cast<size_t>(seq_len)});
    int64_t* ap = adaln_idx.data<int64_t>();
    int64_t* tp = ts_idx.data<int64_t>();
    for (int32_t r = 0; r < seq_len; ++r) {
        int32_t slot = 0;
        int32_t tag = 0;  // video=0, text=1, audio=2
        if (r < num_text) {
            slot = 0;
            tag = 1;
        } else if (r < audio_start) {
            slot = 1;
            tag = 0;
        } else if (r < target_start) {
            slot = 2;
            tag = 2;
        } else {
            slot = 0;
            tag = 0;
        }
        ap[r] = static_cast<int64_t>(slot) * 3 + tag;
        tp[r] = slot;
    }
    return {rope_cos, rope_sin, adaln_idx, ts_idx};
}

inline std::vector<float> compute_time_proj(float t, int32_t freq_dim) {
    const int32_t half = freq_dim / 2;
    std::vector<float> out(static_cast<size_t>(freq_dim));
    for (int32_t i = 0; i < half; ++i) {
        const float inv_freq = std::exp(-std::log(10000.0f) * static_cast<float>(i) / static_cast<float>(half));
        const float angle = t * inv_freq;
        out[static_cast<size_t>(i)] = std::cos(angle);
        out[static_cast<size_t>(half + i)] = std::sin(angle);
    }
    return out;
}

struct DenoiseSchedule {
    std::vector<float> video_sigmas;
    std::vector<float> audio_sigmas;
    std::vector<float> video_timesteps;
    std::vector<float> audio_timesteps;
};

inline DenoiseSchedule build_denoise_schedule(int num_inference_steps, float video_shift, float audio_shift) {
    auto build_sigmas = [](int steps_in, float shift) {
        const int steps = std::max(1, steps_in);
        std::vector<float> s(static_cast<size_t>(steps));
        for (int i = 0; i < steps; ++i) {
            const float base = (steps > 1) ? (1.0f - static_cast<float>(i) / static_cast<float>(steps - 1)) : 1.0f;
            const float denom = 1.0f + (shift - 1.0f) * base;
            s[static_cast<size_t>(i)] = denom > 0.0f ? (shift * base / denom) : 0.0f;
        }
        return s;
    };
    DenoiseSchedule sched;
    sched.video_sigmas = build_sigmas(num_inference_steps, video_shift);
    sched.audio_sigmas = build_sigmas(num_inference_steps, audio_shift);
    const size_t n = sched.video_sigmas.size() > 0 ? (sched.video_sigmas.size() - 1) : 0;
    sched.video_timesteps.resize(n);
    sched.audio_timesteps.resize(n);
    for (size_t i = 0; i < n; ++i) {
        sched.video_timesteps[i] = 1.0f - sched.video_sigmas[i];
        sched.audio_timesteps[i] = 1.0f - sched.audio_sigmas[i];
    }
    return sched;
}

// ---------------------------------------------------------------------------
// Video VAE Decoder RoPE + Temporal Chunk / Spatial Tile / Blend Helpers
// ---------------------------------------------------------------------------
inline std::pair<ov::Tensor, ov::Tensor> compute_video_vae_decoder_rope_tables(const MiniMaxH3VideoVaeConfig& cfg,
                                                                               int32_t num_latent_frames,
                                                                               int32_t latent_height,
                                                                               int32_t latent_width) {
    const int32_t rope_apply_dim = static_cast<int32_t>(cfg.decoder_attention_head_dim * cfg.decoder_rope_dim_ratio);
    const int32_t num_suffix = cfg.decoder_num_register_tokens + 1;
    const int32_t freq_per_axis = rope_apply_dim / 6;
    std::vector<float> inv_freq(static_cast<size_t>(freq_per_axis));
    const float step = 6.0f / static_cast<float>(rope_apply_dim);
    for (int32_t i = 0; i < freq_per_axis; ++i) {
        inv_freq[static_cast<size_t>(i)] = 1.0f / std::pow(cfg.decoder_rope_theta, step * static_cast<float>(i));
    }
    auto length_norm = [](int32_t idx, int32_t size) {
        return 2.0f * ((static_cast<float>(idx) + 0.5f) / static_cast<float>(std::max(1, size))) - 1.0f;
    };

    const int32_t num_real = num_latent_frames * latent_height * latent_width;
    const int32_t num_tokens = num_real + num_suffix;
    const int32_t half = 3 * freq_per_axis;
    const int32_t full = 2 * half;
    ov::Tensor cos_t(ov::element::f32, ov::Shape{static_cast<size_t>(num_tokens), static_cast<size_t>(full)});
    ov::Tensor sin_t(ov::element::f32, ov::Shape{static_cast<size_t>(num_tokens), static_cast<size_t>(full)});
    float* cv = cos_t.data<float>();
    float* sv = sin_t.data<float>();
    std::fill(cv, cv + cos_t.get_size(), 1.0f);
    std::fill(sv, sv + sin_t.get_size(), 0.0f);

    for (int32_t t = 0; t < num_latent_frames; ++t) {
        for (int32_t h = 0; h < latent_height; ++h) {
            for (int32_t w = 0; w < latent_width; ++w) {
                const int32_t row = (t * latent_height + h) * latent_width + w;
                const std::array<float, 3> coords = {length_norm(t, num_latent_frames),
                                                     length_norm(h, latent_height),
                                                     length_norm(w, latent_width)};
                for (int32_t axis = 0; axis < 3; ++axis) {
                    for (int32_t i = 0; i < freq_per_axis; ++i) {
                        const float angle =
                            2.0f * kPi * coords[static_cast<size_t>(axis)] * inv_freq[static_cast<size_t>(i)];
                        const int32_t c = axis * freq_per_axis + i;
                        const float cval = std::cos(angle);
                        const float sval = std::sin(angle);
                        cv[static_cast<size_t>(row) * full + c] = cval;
                        cv[static_cast<size_t>(row) * full + half + c] = cval;
                        sv[static_cast<size_t>(row) * full + c] = sval;
                        sv[static_cast<size_t>(row) * full + half + c] = sval;
                    }
                }
            }
        }
    }
    return {cos_t, sin_t};
}

inline int32_t floor_mod(int32_t a, int32_t b) {
    const int32_t r = a % b;
    return r < 0 ? r + b : r;
}

struct TileSchedule1D {
    std::vector<int32_t> start;
    std::vector<int32_t> length;
    std::vector<int32_t> overlap;
};

inline TileSchedule1D compute_tile_schedule(int32_t input_len,
                                            int32_t tile_size,
                                            int32_t tile_overlap_min,
                                            int32_t vae_ratio) {
    TileSchedule1D sched;
    if (tile_size >= input_len) {
        sched.start = {0};
        sched.length = {input_len};
        return sched;
    }
    int32_t n = (input_len + tile_size - 1) / tile_size;
    std::vector<int32_t> overlaps;
    int32_t remaining = 0;
    while (true) {
        overlaps.assign(static_cast<size_t>(n - 1), tile_overlap_min);
        const int32_t sum_overlap = std::accumulate(overlaps.begin(), overlaps.end(), 0);
        remaining = tile_size * n - sum_overlap - input_len;
        if (remaining < 0) {
            ++n;
        } else {
            break;
        }
    }
    const int32_t remaining_units = remaining / vae_ratio;
    for (int32_t i = 0; i < remaining_units; ++i) {
        overlaps[static_cast<size_t>(i % (n - 1))] += vae_ratio;
    }
    sched.start.assign(static_cast<size_t>(n), 0);
    for (int32_t i = 0; i < n - 1; ++i) {
        sched.start[static_cast<size_t>(i + 1)] =
            sched.start[static_cast<size_t>(i)] + tile_size - overlaps[static_cast<size_t>(i)];
    }
    sched.length.assign(static_cast<size_t>(n), tile_size);
    sched.overlap = std::move(overlaps);
    return sched;
}

inline void blend_along_frame(
    float* cur, int32_t cur_f, int32_t h, int32_t w, const float* prev, int32_t prev_f, int32_t extent) {
    extent = std::min({extent, cur_f, prev_f});
    if (extent <= 0)
        return;
    const size_t plane = static_cast<size_t>(h) * w * 3;
    for (int32_t p = 0; p < extent; ++p) {
        const float wb = static_cast<float>(p) / static_cast<float>(extent);
        const float wa = 1.0f - wb;
        const float* prev_frame = prev + static_cast<size_t>(prev_f - extent + p) * plane;
        float* cur_frame = cur + static_cast<size_t>(p) * plane;
        for (size_t k = 0; k < plane; ++k) {
            cur_frame[k] = prev_frame[k] * wa + cur_frame[k] * wb;
        }
    }
}

inline void blend_along_height(
    float* cur, int32_t f, int32_t cur_h, int32_t w, const float* prev, int32_t prev_h, int32_t extent) {
    extent = std::min({extent, cur_h, prev_h});
    if (extent <= 0)
        return;
    for (int32_t fi = 0; fi < f; ++fi) {
        for (int32_t p = 0; p < extent; ++p) {
            const float wb = static_cast<float>(p) / static_cast<float>(extent);
            const float wa = 1.0f - wb;
            const float* prev_row = prev + ((static_cast<size_t>(fi) * prev_h) + (prev_h - extent + p)) * w * 3;
            float* cur_row = cur + ((static_cast<size_t>(fi) * cur_h) + p) * w * 3;
            for (int32_t k = 0; k < w * 3; ++k) {
                cur_row[k] = prev_row[k] * wa + cur_row[k] * wb;
            }
        }
    }
}

inline void blend_along_width(
    float* cur, int32_t f, int32_t h, int32_t cur_w, const float* prev, int32_t prev_w, int32_t extent) {
    extent = std::min({extent, cur_w, prev_w});
    if (extent <= 0)
        return;
    for (int32_t fi = 0; fi < f; ++fi) {
        for (int32_t hi = 0; hi < h; ++hi) {
            const float* prev_base = prev + ((static_cast<size_t>(fi) * h) + hi) * prev_w * 3;
            float* cur_base = cur + ((static_cast<size_t>(fi) * h) + hi) * cur_w * 3;
            for (int32_t p = 0; p < extent; ++p) {
                const float wb = static_cast<float>(p) / static_cast<float>(extent);
                const float wa = 1.0f - wb;
                const float* pv = prev_base + static_cast<size_t>(prev_w - extent + p) * 3;
                float* cv = cur_base + static_cast<size_t>(p) * 3;
                for (int32_t c = 0; c < 3; ++c) {
                    cv[c] = pv[c] * wa + cv[c] * wb;
                }
            }
        }
    }
}

inline int32_t decode_temporal_pad_frames(
    int32_t original_t, int32_t pad_tokens, int32_t clip_length, int32_t vae_ratio_t, int32_t tokens_chunk_size) {
    if (pad_tokens <= 0)
        return 0;
    const int32_t intra_tail = clip_length % vae_ratio_t;
    if (intra_tail == 0)
        return pad_tokens * vae_ratio_t;
    int32_t pad_frames = 0;
    for (int32_t k = 0; k < pad_tokens; ++k) {
        pad_frames += ((original_t + k) % tokens_chunk_size == 0) ? intra_tail : vae_ratio_t;
    }
    return pad_frames;
}

inline int32_t align_num_frames(int32_t num_frames, int32_t frames_per_chunk, int32_t latents_per_chunk) {
    while (num_frames % frames_per_chunk != latents_per_chunk) {
        ++num_frames;
    }
    return num_frames;
}

inline int32_t video_latent_num_frames(int32_t num_frames, int32_t frames_per_chunk, int32_t latents_per_chunk) {
    return (num_frames - latents_per_chunk) / frames_per_chunk * latents_per_chunk + 2;
}

inline int32_t audio_latent_num_frames(int32_t num_frames) {
    return static_cast<int32_t>(std::lround(static_cast<double>(num_frames) / 24.0 * 40.0));
}

}  // namespace minimax_h3_sample
