// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include "fully_connected_onednn.hpp"
#include "fully_connected_inst.h"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "primitive_onednn_base.h"
#include "registry/implementation_manager.hpp"

#include <oneapi/dnnl/dnnl.hpp>

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <cmath>
#include <tuple>
namespace cldnn {
namespace onednn {

// Helper to construct the weights memory descriptor, handling padded i4/u4/u2 layouts.
static dnnl::memory::desc make_weights_md(const layout& weights_layout, dnnl::memory::format_tag fmt) {
    if (weights_layout.data_padding && format::is_default_format(weights_layout.format) &&
        one_of(weights_layout.data_type, {data_types::i4, data_types::u4, data_types::u2})) {
        return onednn::layout_to_memory_desc_strides(weights_layout, fmt);
    }
    return onednn::layout_to_memory_desc(weights_layout, fmt);
}

static std::pair<dnnl::memory::format_tag, dnnl::memory::format_tag> get_matmul_formats(size_t prim_input_size, bool weights_transposed = true) {
    if (prim_input_size == 3) {
        return {dnnl::memory::format_tag::abc, weights_transposed ? dnnl::memory::format_tag::acb : dnnl::memory::format_tag::abc};
    }
    if (prim_input_size == 4) {
        return {dnnl::memory::format_tag::abcd, weights_transposed ? dnnl::memory::format_tag::abdc : dnnl::memory::format_tag::abcd};
    }
    if (prim_input_size == 5) {
        return {dnnl::memory::format_tag::abcde, weights_transposed ? dnnl::memory::format_tag::abced : dnnl::memory::format_tag::abcde};
    }
    if (prim_input_size == 6) {
        return {dnnl::memory::format_tag::abcdef, weights_transposed ? dnnl::memory::format_tag::abcdfe : dnnl::memory::format_tag::abcdef};
    }

    return {dnnl::memory::format_tag::ab, weights_transposed ? dnnl::memory::format_tag::ba : dnnl::memory::format_tag::ab};
}

// Flatten [d0, ..., dn-2, K] to [M, K] (M = d0 * ... * dn-2). Trailing dummy dims beyond logical_rank are dropped.
// oneDNN cannot create a matmul with a runtime batch dim that has to be broadcast against [1, N, K] weights,
// so the shape-agnostic primitive is always built as a 2D matmul.
static layout flatten_layout_to_2d(const layout& l, size_t logical_rank) {
    auto pshape = l.get_partial_shape();
    if (logical_rank > 0 && pshape.size() > logical_rank) {
        pshape.resize(logical_rank);
    }
    if (pshape.size() == 1) {
        pshape = ov::PartialShape{1, pshape[0]};
    }
    ov::Dimension m = 1;
    for (size_t i = 0; i + 1 < pshape.size(); i++) {
        m = m * pshape[i];
    }
    return layout(ov::PartialShape{m, pshape[pshape.size() - 1]}, l.data_type, format::bfyx);
}

static layout trim_matmul_output_layout(layout output_layout, size_t prim_input_size) {
    if (prim_input_size < 4) {
        auto output_pshape = output_layout.get_partial_shape();
        if (output_pshape.rank().is_static() && output_pshape.size() > prim_input_size) {
            output_pshape.resize(prim_input_size);
            output_layout.set_partial_shape(output_pshape);
        }
    }

    return output_layout;
}

static layout expand_matmul_weights_layout(layout weights_layout, const layout& input_layout, size_t prim_input_size, size_t prim_weights_rank) {
    ov::PartialShape new_weights_pshape;
    std::vector<ov::Dimension::value_type> lower_sizes;
    std::vector<ov::Dimension::value_type> upper_sizes;

    for (size_t i = 0; i < (prim_input_size - prim_weights_rank); i++) {
        new_weights_pshape.push_back(1);
        lower_sizes.push_back(0);
        upper_sizes.push_back(0);
    }

    for (size_t i = 0; i < prim_weights_rank; i++) {
        new_weights_pshape.push_back(weights_layout.get_partial_shape()[i]);
        lower_sizes.push_back(weights_layout.data_padding._lower_size[i]);
        upper_sizes.push_back(weights_layout.data_padding._upper_size[i]);
    }

    weights_layout.set_partial_shape(new_weights_pshape);
    weights_layout.data_padding = cldnn::padding(lower_sizes, upper_sizes);
    weights_layout.format = input_layout.format;
    return weights_layout;
}

struct fully_connected_onednn : typed_primitive_onednn_impl<fully_connected> {
    using parent = typed_primitive_onednn_impl<fully_connected>;
    using parent::parent;

    // static_sbzp when prepare_quantization replaced a floating-point zero point by zp * scale
    // static_sazp for the integer zero point of the fractional zero point split (s8 activations)
    static dnnl::quantization_mode get_weights_quantization_mode(const fully_connected& prim, bool integer_zp = false) {
        return (prim.decompression_zero_point_after_scale && !integer_zp) ? dnnl::quantization_mode::static_sbzp : dnnl::quantization_mode::static_sazp;
    }

    // Index of the dependency holding the integer zero point (the residual follows it) of the fractional zero point split
    static int get_split_zp_idx(const fully_connected& prim) {
        int idx = prim.bias.is_valid() ? 2 : 1;
        idx += prim.decompression_scale.is_valid() + prim.decompression_zero_point.is_valid() + prim.activation_scale.is_valid() +
               prim.activation_zero_point.is_valid() + prim.activation_precomputed_reduction.is_valid();
        return idx + 1;
    }

    // s8 [K, groups] matrix of ones in the rows of each K group: the s8 x s8 GEMM with it sums the activations of every group
    static memory::ptr get_group_sum_matrix(engine& engine, size_t K, size_t G) {
        static std::mutex mtx;
        static std::map<std::tuple<const void*, size_t, size_t>, memory::ptr> cache;
        std::lock_guard<std::mutex> lock(mtx);
        auto& mem = cache[std::make_tuple(static_cast<const void*>(&engine), K, G)];
        if (!mem) {
            mem = engine.allocate_memory(layout(ov::PartialShape{static_cast<int64_t>(K), static_cast<int64_t>(G)}, data_types::i8, format::bfyx), false);
            mem_lock<int8_t, mem_lock_type::write> ptr{mem, engine.get_service_stream()};
            const size_t gs = K / G;
            for (size_t k = 0; k < K; k++) {
                for (size_t g = 0; g < G; g++) {
                    ptr[k * G + g] = (k / gs == g) ? 1 : 0;
                }
            }
        }
        return mem;
    }

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::onednn::fully_connected_onednn)

private:
    int _ds_group_size;
    dnnl::memory::data_type _ds_data_type;
    dnnl::memory::data_type _dzp_data_type;

    // Fractional zero point split (s8 activations, see fully_connected::decompression_zp_int): a temporary tensor is first set to the
    // residual -sum_g(x_g) * E[g, :] by two small GEMMs, [C = x * S (s8 x s8 -> f16 with the activation scale)] and [T = C * E (f16)], and
    // the main GEMM with the integer zero point adds T to its result with a binary add post-op (a separate tensor: the destination may
    // hold an operand of a fused in-place post-op).
    bool _split = false;
    dnnl::matmul _corr_c;
    dnnl::matmul _corr_e;
    dnnl::memory::desc _corr_c_src_md, _corr_c_dst_md, _corr_e_wei_md, _corr_e_dst_md, _corr_add_md;
    data_types _corr_out_dt = data_types::f16;
    memory::ptr _corr_sum_matrix;
    int _split_zp_idx = 0;
    size_t _corr_M = 0, _corr_K = 0, _corr_G = 0, _corr_N = 0;
    std::unordered_map<uint32_t, std::unordered_map<int, dnnl::memory>> _corr_c_args, _corr_e_args;
    std::unordered_map<uint32_t, dnnl::memory> _corr_add_args;

    void make_corr_arguments(fully_connected_inst& instance) {
        const auto net_id = instance.get_network().get_id();
        const auto& intermediates = instance.get_intermediates_memories();
        OPENVINO_ASSERT(!intermediates.empty(), "[GPU] ", instance.id(), ": missing intermediate buffer of the fractional zero point split");
        OPENVINO_ASSERT(intermediates.size() >= 2);
        auto c_mem = intermediates[intermediates.size() - 2]->get_onednn_memory(_corr_c_dst_md, 0);

        std::unordered_map<int, dnnl::memory> a1;
        a1.insert({DNNL_ARG_SRC, instance.input_memory(0).get_onednn_memory(_corr_c_src_md, 0)});
        a1.insert({DNNL_ARG_WEIGHTS, _corr_sum_matrix->get_onednn_memory(dnnl::memory::desc({static_cast<dnnl::memory::dim>(_corr_K), static_cast<dnnl::memory::dim>(_corr_G)},
                                                                                         dnnl::memory::data_type::s8, dnnl::memory::format_tag::ab), 0)});
        a1.insert({DNNL_ARG_DST, c_mem});
        const auto act_scale_idx = get_split_zp_idx(*instance.get_impl_params()->typed_desc<fully_connected>()) - 1;
        auto act_scale_mem = instance.dep_memory_ptr(act_scale_idx);
        a1.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC,
                   act_scale_mem->get_onednn_memory(onednn::layout_to_memory_desc_flatten(act_scale_mem->get_layout(), dnnl::memory::format_tag::ab), 0)});
        _corr_c_args[net_id] = std::move(a1);

        std::unordered_map<int, dnnl::memory> a2;
        a2.insert({DNNL_ARG_SRC, c_mem});
        a2.insert({DNNL_ARG_WEIGHTS, instance.dep_memory_ptr(_split_zp_idx + 1)->get_onednn_memory(_corr_e_wei_md, 0)});
        a2.insert({DNNL_ARG_DST, intermediates.back()->get_onednn_memory(_corr_e_dst_md, 0)});
        _corr_e_args[net_id] = std::move(a2);
        _corr_add_args[net_id] = intermediates.back()->get_onednn_memory(_corr_add_md, 0);
    }

protected:
    void set_arguments_impl(fully_connected_inst& instance) override {
        parent::set_arguments_impl(instance);
        if (_split && !instance.can_be_optimized()) {
            make_corr_arguments(instance);
        }
    }

    void set_arguments_impl(fully_connected_inst& instance, kernel_arguments_data& args) override {
        parent::set_arguments_impl(instance, args);
        if (_split && !instance.can_be_optimized()) {
            make_corr_arguments(instance);
        }
    }

    event::ptr execute_impl(const std::vector<event::ptr>& events, fully_connected_inst& instance) override {
        if (_split && !instance.can_be_optimized()) {
            auto& network = instance.get_network();
            auto& stream = network.get_stream();
            const auto net_id = network.get_id();
            _args[net_id][DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | DNNL_ARG_SRC_1] = _corr_add_args[net_id];
            try {
                _corr_c.execute(stream.get_onednn_stream(), _corr_c_args[net_id]);
                _corr_e.execute(stream.get_onednn_stream(), _corr_e_args[net_id]);
            } catch (dnnl::error& err) {
                OPENVINO_THROW("[", instance.id(), "] ", err.what());
            }
        }
        return parent::execute_impl(events, instance);
    }

    std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& params) const override {
        auto descs = parent::get_internal_buffer_descs(params);
        if (_split) {
            descs.emplace_back(_corr_M * _corr_G * 2, cldnn::data_types::u8);
            descs.emplace_back(_corr_M * _corr_N, _corr_out_dt);
        }
        return descs;
    }

    std::unique_ptr<primitive_impl> clone() const override {
        return std::make_unique<fully_connected_onednn>(*this);
    }

    std::unordered_map<int, dnnl::memory> get_arguments(fully_connected_inst& instance) const override {
        std::unordered_map<int, dnnl::memory> args;

        auto input_layout = instance.get_input_layout(0);
        auto output_layout = instance.get_output_layout();

        dnnl::memory::desc in0_md, out_md;

        // Only the shape-agnostic impl (built with runtime dims) needs memory descriptors built from the actual shapes.
        // Static impls (also used for dynamic nodes) keep the descriptors of _pd.
        if (is_dynamic()) {
            const auto input_size = instance.get_impl_params()->typed_desc<fully_connected>()->input_size;
            input_layout = flatten_layout_to_2d(input_layout, input_size);
            output_layout = flatten_layout_to_2d(output_layout, input_size);
            in0_md = onednn::layout_to_memory_desc(input_layout, dnnl::memory::format_tag::ab);
            out_md = onednn::layout_to_memory_desc(output_layout, dnnl::memory::format_tag::ab);
        } else {
            in0_md = _pd.dnnl::primitive_desc_base::src_desc(0);
            out_md = _pd.dnnl::primitive_desc_base::dst_desc(0);
        }

        {
            // An empty input may be a simple_attached_memory, which cannot be converted to a oneDNN memory.
            dnnl::memory input_mem;
            if (input_layout.count() != 0) {
                auto& input0 = instance.input_memory(0);
                auto offset0 = onednn::get_offset(input_layout, in0_md);
                input_mem = input0.get_onednn_memory(in0_md, offset0);
            }
            args.insert({DNNL_ARG_SRC, input_mem});
        }
        {
            auto weights = instance.weights_memory();
            auto offset = onednn::get_offset(instance.get_input_layout(1), _pd.dnnl::primitive_desc_base::weights_desc(0));
            args.insert({DNNL_ARG_WEIGHTS, weights->get_onednn_memory(_pd.weights_desc(0), offset)});
        }
        {
            auto& output = instance.output_memory();
            auto offset = onednn::get_offset(output_layout, out_md);
            args.insert({DNNL_ARG_DST, output.get_onednn_memory(out_md, offset)});
        }

        if (instance.bias_term()) {
            auto bias = instance.bias_memory();
            auto offset = onednn::get_offset(instance.get_input_layout(2), _pd.dnnl::primitive_desc_base::weights_desc(1));
            args.insert({DNNL_ARG_BIAS, bias->get_onednn_memory(_pd.weights_desc(1), offset)});
        }

        if (_scratchpad_md.get_size() != 0) {
            const auto& intermediates = instance.get_intermediates_memories();
            OPENVINO_ASSERT(!intermediates.empty(),
                            "[GPU] oneDNN primitive ",
                            instance.id(),
                            " requires scratchpad of size ",
                            _scratchpad_md.get_size(),
                            " bytes, but intermediates memory is missing");
            auto scratchpad = intermediates[0];
            args.insert({DNNL_ARG_SCRATCHPAD, scratchpad->get_onednn_memory(_scratchpad_md, 0)});
        }

        configure_post_ops_arguments(instance, args);
        if (_split) {
            // the binary add post-op takes slot 0: shift the arguments of the fused post-ops
            std::unordered_map<int, dnnl::memory> shifted;
            for (auto& a : args) {
                shifted.insert({a.first >= DNNL_ARG_ATTR_MULTIPLE_POST_OP_BASE ? a.first + DNNL_ARG_ATTR_MULTIPLE_POST_OP_BASE : a.first, a.second});
            }
            args = std::move(shifted);
        }

        const auto& prim = instance.get_impl_params()->typed_desc<fully_connected>();
        if (prim->compressed_weights) {
            const auto weights_dt = instance.get_input_layout(1).data_type;
            auto weight_bitwidth = ov::element::Type(weights_dt).bitwidth();
            OPENVINO_ASSERT(one_of(weight_bitwidth, {8, 4, 3, 2}), "[GPU] oneDNN supports only 2bit/3bit/4bit/8bit compressed weights");
            int idx = prim->bias.is_valid() ? 3 : 2;

            if (prim->decompression_scale.is_valid()) {
                auto decompression_scale_idx = idx++;
                auto scale_mem = instance.dep_memory_ptr(decompression_scale_idx);
                dnnl::memory::desc desc = onednn::layout_to_memory_desc_flatten(scale_mem->get_layout(), dnnl::memory::format_tag::a);
                args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, scale_mem->get_onednn_memory(desc)});
            }

            if (prim->decompression_zero_point.is_valid()) {
                auto decompression_zp_idx = idx++;
                auto zp_mem = instance.dep_memory_ptr(_split ? _split_zp_idx : decompression_zp_idx);
                dnnl::memory::desc desc = onednn::layout_to_memory_desc_flatten(zp_mem->get_layout(), dnnl::memory::format_tag::a);
                args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, zp_mem->get_onednn_memory(desc)});
            }

            const auto input_dt = instance.get_input_layout(0).data_type;
            const bool is_dyn_quan_input = cldnn::one_of(input_dt, {data_types::i8, data_types::u8, data_types::f4e2m1, data_types::f8e4m3, data_types::f8e5m2});

            if (is_dyn_quan_input && prim->activation_scale.is_valid()) {
                const auto activation_scale_idx = idx++;
                const auto act_scale_mem = instance.dep_memory_ptr(activation_scale_idx);
                dnnl::memory::desc desc = onednn::layout_to_memory_desc_flatten(act_scale_mem->get_layout(), dnnl::memory::format_tag::ab);
                args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC_0, act_scale_mem->get_onednn_memory(desc)});
            }

            if (is_dyn_quan_input && prim->activation_zero_point.is_valid()) {
                const auto activation_zp_idx = idx++;
                const auto act_zp_mem = instance.dep_memory_ptr(activation_zp_idx);
                dnnl::memory::desc desc = onednn::layout_to_memory_desc_flatten(act_zp_mem->get_layout(), dnnl::memory::format_tag::ab);
                args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC_0, act_zp_mem->get_onednn_memory(desc)});
            }

            if (is_dyn_quan_input && prim->activation_precomputed_reduction.is_valid()) {
                const auto activation_precomputed_reduction_idx = idx++;
                const auto act_precomputed_reduction_mem = instance.dep_memory_ptr(activation_precomputed_reduction_idx);
                dnnl::memory::desc desc = onednn::layout_to_memory_desc_flatten(act_precomputed_reduction_mem->get_layout(), dnnl::memory::format_tag::ab);
                args.insert({DNNL_ARG_ATTR_PRECOMPUTED_REDUCTIONS | DNNL_ARG_SRC_0, act_precomputed_reduction_mem->get_onednn_memory(desc)});
            }
        }

        return args;
    }

    static std::shared_ptr<dnnl::matmul::primitive_desc>
        get_matmul_primitive_descriptor(const kernel_impl_params& impl_params,
                                        cldnn::engine& engine,
                                        size_t prim_input_size,
                                        size_t prim_weights_rank,
                                        bool has_bias,
                                        const dnnl::primitive_attr& attr = dnnl::primitive_attr()) {
        auto input_layout = impl_params.get_input_layout(0);
        auto weights_layout = impl_params.get_input_layout(1);
        auto output_layout = impl_params.get_output_layout();
        const bool weights_transposed = impl_params.typed_desc<fully_connected>()->weights_transposed;

        bool is_dynamic_shape = input_layout.is_dynamic() || output_layout.is_dynamic();

        if (is_dynamic_shape) {
            if (prim_weights_rank != 2) {
                OPENVINO_THROW("[GPU] oneDNN fully_connected dynamic shape path supports only 2D weights (weights_rank=", prim_weights_rank, ")");
            }
            if (prim_input_size > 2) {
                input_layout = flatten_layout_to_2d(input_layout, prim_input_size);
                output_layout = flatten_layout_to_2d(output_layout, prim_input_size);
                prim_input_size = 2;
            }
        }

        output_layout = trim_matmul_output_layout(output_layout, prim_input_size);
        weights_layout = expand_matmul_weights_layout(weights_layout, input_layout, prim_input_size, prim_weights_rank);
        auto [target_fmt, weights_fmt] = get_matmul_formats(prim_input_size, weights_transposed);

        dnnl::memory::desc weights_md = make_weights_md(weights_layout, weights_fmt);
        dnnl::memory::desc input_md;
        dnnl::memory::desc output_md;
        if (is_dynamic_shape) {
            // [M, K] x [K, N]: K and N are taken from the static weights, so only M can be a runtime dim.
            const auto w = weights_md.get_dims();
            const auto& m = input_layout.get_partial_shape()[0];
            const dnnl::memory::dim M = m.is_static() ? m.get_length() : DNNL_RUNTIME_DIM_VAL;
            input_md = {{M, w[0]}, convert_data_type(input_layout.data_type), dnnl::memory::format_tag::ab};
            output_md = {{M, w[1]}, convert_data_type(output_layout.data_type), dnnl::memory::format_tag::ab};
        } else {
            if (input_layout.data_padding && format::is_default_format(input_layout.format)) {
                input_md = onednn::layout_to_memory_desc_strides(input_layout, target_fmt);
            } else {
                input_md = onednn::layout_to_memory_desc(input_layout, target_fmt);
            }
            output_md = onednn::layout_to_memory_desc(output_layout, target_fmt);
        }

        if (has_bias) {
            auto bias_l = impl_params.get_input_layout(2);
            auto bias_b_size = (bias_l.get_partial_shape().size() == 1) ? 1 : bias_l.batch();
            auto bias_f_size = static_cast<int32_t>(bias_l.get_tensor().count()) / bias_b_size;

            if (prim_input_size == 3) {
                bias_l.set_partial_shape({ 1, bias_b_size, bias_f_size });
            } else if (prim_input_size == 4) {
                bias_l.set_partial_shape({ 1, 1, bias_b_size, bias_f_size });
            } else if (prim_input_size == 5) {
                bias_l.set_partial_shape({ 1, 1, 1, bias_b_size, bias_f_size });
            } else if (prim_input_size == 6) {
                bias_l.set_partial_shape({ 1, 1, 1, 1, bias_b_size, bias_f_size });
            } else {
                bias_l.set_partial_shape({ bias_b_size, bias_f_size });
            }

            auto bias_md = onednn::layout_to_memory_desc(bias_l, target_fmt);
            return std::make_shared<dnnl::matmul::primitive_desc>(
                engine.get_onednn_engine(),
                input_md,
                weights_md,
                bias_md,
                output_md,
                attr);
        }
        return std::make_shared<dnnl::matmul::primitive_desc>(engine.get_onednn_engine(), input_md, weights_md, output_md, attr);
    }

public:
    void save(BinaryOutputBuffer& ob) const override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        parent::save(ob);

        const kernel_impl_params* impl_params = reinterpret_cast<kernel_impl_params*>(ob.getKernelImplParams());
        auto prim = impl_params->typed_desc<fully_connected>();
        size_t input_size = prim->input_size;
        size_t weights_rank = prim->weights_rank;
        bool has_bias = prim->bias.is_valid();
        bool is_compressed = prim->compressed_weights;
        ob << input_size;
        ob << weights_rank;
        ob << has_bias;
        ob << is_compressed;
        ob << prim->transpose_b_scale;
        ob << prim->transpose_b_zp;
        ob << prim->dynamic_quantized_activation;
        ob << prim->dynamic_quantized_activation_zp;
        ob << prim->dynamic_quantized_precomputed_reduction;

        bool has_decompression_scale = prim->decompression_scale.is_valid();
        if (has_decompression_scale) {
            ob << _ds_group_size;
            ob << make_data(&_ds_data_type, sizeof(dnnl::memory::data_type));
        }

        bool has_decompression_zp = prim->decompression_zero_point.is_valid() || prim->decompression_zero_point_scalar.has_value();
        if (has_decompression_zp) {
            ob << make_data(&_dzp_data_type, sizeof(dnnl::memory::data_type));
        }

        ob << get_cache_blob();
#endif
    }

    void load(BinaryInputBuffer& ib) override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        parent::load(ib);

        size_t input_size = 2;
        size_t weights_rank = 2;
        bool has_bias = false;
        bool is_compressed = false;
        bool transpose_b_scale = true;
        bool transpose_b_zp = true;
        bool dynamic_quantized_activation;
        bool dynamic_quantized_activation_zp;
        bool dynamic_quantized_precomputed_reduction;
        ib >> input_size;
        ib >> weights_rank;
        ib >> has_bias;
        ib >> is_compressed;
        ib >> transpose_b_scale;
        ib >> transpose_b_zp;
        ib >> dynamic_quantized_activation;
        ib >> dynamic_quantized_activation_zp;
        ib >> dynamic_quantized_precomputed_reduction;

        const kernel_impl_params* impl_params = reinterpret_cast<kernel_impl_params*>(ib.getKernelImplParams());
        auto prim = impl_params->typed_desc<fully_connected>();
        const auto& arg = impl_params->get_program().get_node(impl_params->desc->id).as<fully_connected>();
        int idx = !arg.bias_term() ? 1 : 2;
        int grouped = (1 << prim->input_size) - 1;

        const auto qmode = get_weights_quantization_mode(*prim);
        bool has_decompression_scale = prim->decompression_scale.is_valid();
        if (has_decompression_scale) {
            ib >> _ds_group_size;
            ib >> make_data(&_ds_data_type, sizeof(dnnl::memory::data_type));

            auto decompression_scale_idx = ++idx;
            auto scale_layout = arg.get_dependency(decompression_scale_idx).get_output_layout();
            const auto params = get_fc_decompression_params(*prim, impl_params->get_input_layout(1), scale_layout,
                                                            prim->transpose_b_scale, arg.get_program().is_new_shape_infer());
            _attrs->set_scales(DNNL_ARG_WEIGHTS, params.mask, params.groups(), _ds_data_type, false, qmode);
        }

        bool has_decompression_zp = prim->decompression_zero_point.is_valid() || prim->decompression_zero_point_scalar.has_value();
        if (has_decompression_zp) {
            ib >> make_data(&_dzp_data_type, sizeof(dnnl::memory::data_type));
            if (prim->decompression_zero_point.is_valid()) {
                auto decompression_zp_idx = ++idx;
                auto dzp_layout = arg.get_dependency(decompression_zp_idx).get_output_layout();

                const auto params = get_fc_decompression_params(*prim, impl_params->get_input_layout(1), dzp_layout,
                                                                prim->transpose_b_zp, arg.get_program().is_new_shape_infer());
                _attrs->set_zero_points(DNNL_ARG_WEIGHTS, params.mask, params.groups(), _dzp_data_type, false, qmode);
            }
            // Note: scalar ZP (decompression_zero_point_scalar) requires no dependency node,
            // so skip get_dependency(). The scalar value is used during inference directly.
        }

        const auto input_dt = impl_params->get_input_layout(0).data_type;
        const bool is_dyn_quan_input = cldnn::one_of(input_dt, {data_types::i8, data_types::u8, data_types::f4e2m1, data_types::f8e4m3, data_types::f8e5m2});
        if (is_dyn_quan_input && dynamic_quantized_activation) {
            auto src_scale_idx = ++idx;
            auto partial_shape = impl_params->get_input_layout(0).get_partial_shape();
            auto innermost_len = partial_shape[partial_shape.size() - 1].get_length();
            const auto& src_scale_shape = impl_params->input_layouts[src_scale_idx].get_partial_shape();
            int64_t src_scale_ngroups = src_scale_shape[src_scale_shape.size() - 1].get_length();
            int64_t src_group_size = innermost_len / src_scale_ngroups;

            auto act_scale_data_type = convert_data_type(impl_params->get_input_layout(src_scale_idx).data_type);
            _attrs->set_scales(DNNL_ARG_SRC, grouped, dnnl::memory::dims{1, src_group_size}, act_scale_data_type);
            if (dynamic_quantized_activation_zp) {
                idx++;
                _attrs->set_zero_points(DNNL_ARG_SRC, grouped, dnnl::memory::dims{1, src_group_size}, dnnl::memory::data_type::u8);
            }

            if (dynamic_quantized_precomputed_reduction) {
                auto activation_precomputed_reduction_idx = ++idx;
                auto act_precomputed_reduction_data_type = convert_data_type(impl_params->get_input_layout(activation_precomputed_reduction_idx).data_type);
                _attrs->set_precomputed_reductions(DNNL_ARG_SRC, grouped, dnnl::memory::dims{1, src_group_size}, act_precomputed_reduction_data_type);
                // FIXME: implementation for serialization
            }
        }

        auto prim_desc = get_matmul_primitive_descriptor(*impl_params, ib.get_engine(), input_size, weights_rank, has_bias, *_attrs);
        _pd = *prim_desc;

        std::vector<uint8_t> prim_cache;
        ib >> prim_cache;

        _scratchpad_md = _pd.scratchpad_desc();

        _prim = make_primitive_from_blob(prim_cache);
#endif
    }

    // oneDNN attributes of the main GEMM of the split: the binary add post-op (adds the residual tensor) goes first, then the fused post-ops
    // (the indices of their arguments are shifted by one in get_arguments). The impl keeps the attributes without the sum.
    // memory descriptor of the residual tensor T as the binary post-op operand: same dims as the destination of the main GEMM
    static dnnl::memory::desc make_add_md(const kernel_impl_params& impl_params, size_t /*prim_input_size*/) {
        const auto out_shape = impl_params.get_output_layout().get_shape();
        OPENVINO_ASSERT(out_shape.size() >= 2 && out_shape.size() <= 3, "[GPU] fractional zero point split supports 2D and 3D output");
        dnnl::memory::dims dims(out_shape.begin(), out_shape.end());
        const auto fmt = dims.size() == 3 ? dnnl::memory::format_tag::abc : dnnl::memory::format_tag::ab;
        return dnnl::memory::desc(dims, convert_data_type(impl_params.get_output_layout().data_type), fmt);
    }

    // dnnl::primitive_attr copies share the underlying object, so clone it through the C API
    static std::shared_ptr<dnnl::primitive_attr> clone_attr(const dnnl::primitive_attr& attr) {
        dnnl_primitive_attr_t c_attr = nullptr;
        dnnl::error::wrap_c_api(dnnl_primitive_attr_clone(&c_attr, attr.get()), "could not clone primitive attributes");
        return std::make_shared<dnnl::primitive_attr>(c_attr);
    }

    static std::shared_ptr<dnnl::primitive_attr> make_split_attr(const dnnl::primitive_attr& attr, const primitive_id& id, const dnnl::memory::desc& add_md) {
        auto result = clone_attr(attr);
        const dnnl::post_ops old_ops = attr.get_post_ops();
        dnnl::post_ops new_ops;
        new_ops.append_binary(dnnl::algorithm::binary_add, add_md);
        for (int i = 0; i < old_ops.len(); i++) {
            const auto kind = old_ops.kind(i);
            if (kind == dnnl::primitive::kind::eltwise) {
                dnnl::algorithm alg;
                float alpha, beta;
                old_ops.get_params_eltwise(i, alg, alpha, beta);
                new_ops.append_eltwise(alg, alpha, beta);
            } else if (kind == dnnl::primitive::kind::binary) {
                dnnl::algorithm alg;
                dnnl::memory::desc desc;
                old_ops.get_params_binary(i, alg, desc);
                new_ops.append_binary(alg, desc);
            } else {
                OPENVINO_THROW("[GPU] ", id, ": unsupported fused post-op of an FC with the fractional zero point split");
            }
        }
        result->set_post_ops(new_ops);
        return result;
    }

    void init_split(const fully_connected_node& arg, const kernel_impl_params& impl_params, engine& engine) {
        const auto prim = impl_params.typed_desc<fully_connected>();
        const auto in_layout = impl_params.get_input_layout(0);
        OPENVINO_ASSERT(in_layout.is_static() && !in_layout.data_padding && one_of(impl_params.get_output_layout().data_type, {data_types::f16, data_types::f32}) &&
                            !impl_params.get_output_layout().data_padding,
                        "[GPU] ", arg.id(), ": fractional zero point split needs static unpadded s8 input and f16 / f32 output");
        _split = true;
        _split_zp_idx = get_split_zp_idx(*prim);
        const auto e_layout = arg.get_dependency(_split_zp_idx + 1).get_output_layout();
        _corr_G = static_cast<size_t>(e_layout.get_dim(0));
        _corr_N = static_cast<size_t>(e_layout.get_dim(1));
        const auto in_shape = in_layout.get_shape();
        _corr_K = in_shape.back();
        _corr_M = ov::shape_size(in_shape) / _corr_K;
        _corr_sum_matrix = get_group_sum_matrix(engine, _corr_K, _corr_G);

        using dt = dnnl::memory::data_type;
        using ft = dnnl::memory::format_tag;
        const dnnl::memory::dim M = _corr_M, K = _corr_K, G = _corr_G, N = _corr_N;
        _corr_c_src_md = dnnl::memory::desc({M, K}, dt::s8, ft::ab);
        _corr_c_dst_md = dnnl::memory::desc({M, G}, dt::f16, ft::ab);
        const dnnl::memory::desc c_wei_md({K, G}, dt::s8, ft::ab);
        _corr_e_wei_md = dnnl::memory::desc({G, N}, dt::f16, ft::ab);
        _corr_e_dst_md = dnnl::memory::desc({M, N}, convert_data_type(impl_params.get_output_layout().data_type), ft::ab);
        _corr_out_dt = impl_params.get_output_layout().data_type;
        _corr_add_md = make_add_md(impl_params, prim->input_size);

        auto& onednn_engine = engine.get_onednn_engine();
        dnnl::primitive_attr c_attr;
        const auto& act_scale_layout = impl_params.input_layouts[get_split_zp_idx(*prim) - 1];
        c_attr.set_scales(DNNL_ARG_SRC, 3, dnnl::memory::dims{1, K}, convert_data_type(act_scale_layout.data_type));
        _corr_c = dnnl::matmul(dnnl::matmul::primitive_desc(onednn_engine, _corr_c_src_md, c_wei_md, _corr_c_dst_md, c_attr));
        _corr_e = dnnl::matmul(dnnl::matmul::primitive_desc(onednn_engine, dnnl::memory::desc({M, G}, dt::f16, ft::ab), _corr_e_wei_md, _corr_e_dst_md));
    }

    static std::unique_ptr<primitive_impl> create(const fully_connected_node& arg, const kernel_impl_params& impl_params) {
        auto& engine = impl_params.prog->get_engine();
        const auto& config = impl_params.prog->get_config();
        auto attr = impl_params.attrs_onednn;
        auto prim_for_split = impl_params.typed_desc<fully_connected>();
        const bool split = prim_for_split->compressed_weights && prim_for_split->decompression_zp_int.is_valid() &&
                           one_of(impl_params.get_input_layout(0).data_type, {data_types::i8, data_types::u8});
        if (split) {
            // a private copy of the (possibly shared) attributes
            attr = clone_attr(*attr);
        }
        // Attributes of dynamic nodes are not initialized with the user scratchpad mode, so set it here
        // to allocate the scratchpad from the plugin's memory pool. The attributes may be shared by concurrent
        // create() calls (async compilation and the synchronous fallback), so write only when needed.
        if (attr->get_scratchpad_mode() != dnnl::scratchpad_mode::user) {
            attr->set_scratchpad_mode(dnnl::scratchpad_mode::user);
        }
        auto prim = impl_params.typed_desc<fully_connected>();
        int group_size = 0;
        dnnl::memory::data_type ds_data_type = dnnl::memory::data_type::undef;
        dnnl::memory::data_type dzp_data_type = dnnl::memory::data_type::undef;
        int idx = !arg.bias_term() ? 1 : 2;

        if (prim->compressed_weights) {
            const auto input_dt = impl_params.get_input_layout(0).data_type;
            const bool is_dyn_quan_input = cldnn::one_of(input_dt, {data_types::i8, data_types::u8, data_types::f4e2m1, data_types::f8e4m3, data_types::f8e5m2});
            if (is_dyn_quan_input) {
                OPENVINO_ASSERT(prim->input_size <= 3, "[GPU] Dynamic quantization for 4D matmul is not implemented");
            } else {
                attr->set_fpmath_mode(dnnl::fpmath_mode::f16, true);
            }

            auto weights_layout = impl_params.get_input_layout(1);
            const auto weight_rank = prim->weights_rank;
            OPENVINO_ASSERT(weight_rank <= 3, "Currently only weights with equal to or less than 3D is supported");
            int grouped = (1 << prim->input_size) - 1;
            const auto qmode = get_weights_quantization_mode(*prim, split);

            if (prim->decompression_scale.is_valid()) {
                auto decompression_scale_idx = ++idx;
                auto scale_layout = arg.get_dependency(decompression_scale_idx).get_output_layout();
                ds_data_type = convert_data_type(scale_layout.data_type);
                const auto params = get_fc_decompression_params(*prim, weights_layout, scale_layout,
                                                                prim->transpose_b_scale, arg.get_program().is_new_shape_infer());
                group_size = static_cast<int>(params.group_size);
                OPENVINO_ASSERT(is_supported_scale_group(params.group_count, group_size),
                    "[GPU] group_size should be aligned to 16 if it is not a single scale group or the group_size is not one.");
                attr->set_scales(DNNL_ARG_WEIGHTS, params.mask, params.groups(), ds_data_type, false, qmode);
            }

            if (prim->decompression_zero_point.is_valid()) {
                auto decompression_zp_idx = ++idx;
                auto dzp_layout = arg.get_dependency(split ? get_split_zp_idx(*prim) : decompression_zp_idx).get_output_layout();
                dzp_data_type = convert_data_type(dzp_layout.data_type);

                const auto params = get_fc_decompression_params(*prim, weights_layout, dzp_layout,
                                                                prim->transpose_b_zp, arg.get_program().is_new_shape_infer());
                attr->set_zero_points(DNNL_ARG_WEIGHTS, params.mask, params.groups(), dzp_data_type, false, qmode);
            }

            if (is_dyn_quan_input && prim->dynamic_quantized_activation) {
                auto src_scale_idx = ++idx;
                const auto& partial_shape = impl_params.input_layouts[0].get_partial_shape();
                auto innermost_len = partial_shape[partial_shape.size() - 1].get_length();
                const auto& src_scale_shape = impl_params.input_layouts[src_scale_idx].get_partial_shape();
                int64_t src_scale_ngroups = src_scale_shape[src_scale_shape.size() - 1].get_length();
                int64_t src_group_size = innermost_len / src_scale_ngroups;

                auto act_scale_data_type = convert_data_type(impl_params.input_layouts[src_scale_idx].data_type);
                attr->set_scales(DNNL_ARG_SRC, grouped, dnnl::memory::dims{1, src_group_size}, act_scale_data_type);

                if (prim->activation_zero_point.is_valid()) {
                    idx++;
                    attr->set_zero_points(DNNL_ARG_SRC, grouped, dnnl::memory::dims{1, src_group_size}, dnnl::memory::data_type::u8);
                }

                if (prim->dynamic_quantized_precomputed_reduction) {
                    OPENVINO_ASSERT(!prim->activation_zero_point.is_valid(), "Activation zero-point is not supported for precomputed_reduction case");
                    auto activation_precomputed_reduction_idx = ++idx;
                    auto act_precomputed_reduction_data_type = convert_data_type(impl_params.input_layouts[activation_precomputed_reduction_idx].data_type);
                    attr->set_precomputed_reductions(DNNL_ARG_SRC, grouped, dnnl::memory::dims{1, src_group_size}, act_precomputed_reduction_data_type);
                }
            }


            auto prim_desc = get_matmul_primitive_descriptor(impl_params, impl_params.prog->get_engine(),
                                                             prim->input_size, prim->weights_rank, prim->bias.is_valid(),
                                                             split ? *make_split_attr(*attr, arg.id(), make_add_md(impl_params, prim->input_size)) : *attr);

            auto prim_onednn = std::make_unique<fully_connected_onednn>(engine, config, attr, *prim_desc);
            prim_onednn->_ds_group_size = group_size;
            prim_onednn->_ds_data_type = ds_data_type;
            prim_onednn->_dzp_data_type = dzp_data_type;
            if (split) {
                prim_onednn->init_split(arg, impl_params, engine);
            }
            return prim_onednn;
        }
        auto prim_desc =
            get_matmul_primitive_descriptor(impl_params, impl_params.prog->get_engine(), prim->input_size, prim->weights_rank, prim->bias.is_valid(), *attr);

        return std::make_unique<fully_connected_onednn>(engine, config, attr, *prim_desc);
    }
};

std::unique_ptr<primitive_impl> FullyConnectedImplementationManager::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<fully_connected>());
    // A dynamic_shape impl must be built from dynamic params (runtime dims). Building it from a concrete shape would
    // produce a fixed-shape primitive that is then cached and reused for other shapes.
    // The shape-agnostic check is repeated here because validate_impl() is skipped for forced implementations.
    if (get_shape_type() == shape_types::dynamic_shape &&
        (ImplementationManager::get_shape_type(params) != shape_types::dynamic_shape || !supports_shape_agnostic_impl(node))) {
        return nullptr;
    }
    return onednn::fully_connected_onednn::create(static_cast<const fully_connected_node&>(node), params);
}

}  // namespace onednn
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::onednn::fully_connected_onednn)
