// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ov_ops/rotary_positional_embeddings.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <sstream>

#include "openvino/core/model.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"

namespace {

using ov::op::internal::RoPE;

std::shared_ptr<RoPE> find_rope(const std::shared_ptr<ov::Model>& model) {
    for (const auto& node : model->get_ordered_ops()) {
        if (auto rope = ov::as_type_ptr<RoPE>(node)) {
            return rope;
        }
    }
    return nullptr;
}

}  // namespace

// Regression test: RoPE::visit_attributes() did not visit Config::cos_sin_ndims, so the value was dropped when a model
// was serialized to IR and read back (it stayed 0). The GPU kernel derives COS_SIN_TABLE_OFFSET from cos_sin_ndims:
// with 0 it treated a cos/sin tensor that is only rotary_ndims / 2 wide as a rotary_ndims wide table, and for the second
// half of every head read the next row (the row past the end of the tensor for the last token). The out-of-bounds read
// returned whatever happened to be in the neighbouring buffer, so the result depended on the memory pool layout.
TEST(RoPEConfigTest, CosSinNdimsSurvivesSerializeDeserializeRoundTrip) {
    RoPE::Config config;
    config.rotary_ndims = 72;
    config.cos_sin_ndims = 36;
    config.head_cnt = 16;
    config.head_size = 72;

    const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 16, -1, 72});
    const auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, 36});
    const auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, 36});
    const auto rope = std::make_shared<RoPE>(ov::OutputVector{data, cos, sin}, config);
    const auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(rope)},
                                                   ov::ParameterVector{data, cos, sin});

    std::stringstream xml;
    std::stringstream bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);

    ov::Core core;
    core.add_extension(ov::OpExtension<RoPE>());
    const auto loaded_model = core.read_model(xml.str(), ov::Tensor());

    const auto loaded_rope = find_rope(loaded_model);
    ASSERT_NE(loaded_rope, nullptr);

    const auto& loaded = loaded_rope->get_config();
    EXPECT_EQ(loaded.cos_sin_ndims, config.cos_sin_ndims);
    EXPECT_EQ(loaded.rotary_ndims, config.rotary_ndims);
    EXPECT_EQ(loaded.head_cnt, config.head_cnt);
    EXPECT_EQ(loaded.head_size, config.head_size);
}
