// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <string>

#include "jitter.h"
#include "kernel_selector_params.h"

using namespace kernel_selector;

namespace {

std::string get_definition(const JitDefinitions& defs, const std::string& name) {
    auto it = std::find_if(defs.begin(), defs.end(), [&](const std::pair<std::string, std::string>& d) {
        return d.first == name;
    });
    EXPECT_NE(it, defs.end()) << "no jit definition named " << name;
    return it == defs.end() ? std::string() : it->second;
}

// Regression test for DataTensorJitConstant::GetDefinitions() in jitter.cpp:
// for a tensor whose logical size equals its feature-dim size (true for any [1, N]-shaped tensor,
// e.g. a batch-axis in-place crop's output), the safe-index macro must be built as
// "offset + (f % f_size)" rather than "(offset + f) % f_size". A crop's first-element offset
// (its per-segment position within the shared parent buffer) is an exact multiple of its feature
// size, so wrapping "offset + f" together silently discards the offset and collapses every
// segment's safe-indexed reads onto segment 0's data.
TEST(KernelSelectorJitterTest, data_tensor_safe_index_keeps_nonzero_offset) {
    constexpr size_t num_segments = 4;
    constexpr size_t feature_size = 512;

    // A [1, feature_size]-shaped bfyx tensor: logical size (feature_size) equals the feature
    // dimension, and pitches match logical dims (no padding).
    Tensor::DataTensor base(std::vector<size_t>{1, 1, feature_size, 1}, Datatype::F32, DataLayout::bfyx);
    ASSERT_EQ(base.LogicalSize(), feature_size);
    ASSERT_FALSE(base.PitchesDifferFromLogicalDims());

    for (size_t segment = 0; segment < num_segments; segment++) {
        const size_t offset = segment * feature_size;
        // Same dims/layout as `base`, but viewed at `offset` into a larger, shared parent
        // buffer -- matching how a batch-axis in-place crop's output tensor is represented.
        Tensor::DataTensor segment_tensor(base.GetDims(), Datatype::F32, DataLayout::bfyx, offset);
        ASSERT_EQ(segment_tensor.GetFirstElementOffset(), offset);

        auto jit_constant = MakeJitConstant("INPUT0", segment_tensor);
        auto defs = jit_constant->GetDefinitions();

        const auto offset_str = std::to_string(offset);
        const auto feature_size_str = std::to_string(feature_size);
        EXPECT_EQ(get_definition(defs, "INPUT0_GET_INDEX(b, f, y, x)"), "(" + offset_str + " + (f))");
        EXPECT_EQ(get_definition(defs, "INPUT0_GET_INDEX_SAFE(b, f, y, x)"), "(" + offset_str + " + ((f) % " + feature_size_str + "))");
    }
}

}  // namespace
