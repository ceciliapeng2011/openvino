// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "permute/permute_kernel_ref.h"

TEST(PermuteKernelRefValidate, rejects_order_size_mismatch_with_input_layout_channels) {
    kernel_selector::PermuteKernelRef kernel;
    kernel_selector::permute_params params;
    params.layerID = "perm_mismatch";
    params.order = {0, 2, 1, 3, 4};
    params.inputs.push_back(kernel_selector::DataTensor(std::vector<size_t>{4, 3, 2, 1}, kernel_selector::Datatype::F32, kernel_selector::DataLayout::bfyx));
    params.outputs.push_back(
        kernel_selector::DataTensor(std::vector<size_t>{1, 4, 2, 3, 1}, kernel_selector::Datatype::F32, kernel_selector::DataLayout::bfzyx));

    EXPECT_FALSE(kernel.Validate(params));
    EXPECT_TRUE(kernel.GetKernelsData(params).empty());

    params.inputs[0] = kernel_selector::DataTensor(std::vector<size_t>{1, 4, 3, 2, 1}, kernel_selector::Datatype::F32, kernel_selector::DataLayout::bfzyx);
    EXPECT_TRUE(kernel.Validate(params));
}
