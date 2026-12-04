// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/split.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

//=================================================================================
// Subgraph Topology:
// Parameter[4, N] -> Split(axis=0) -> 4x [1, N] -> Add(., broadcast Constant) -> Concat(axis=0)
//
//   Parameter[4, N]
//         |
//    Split(axis=0)          <-- lowered on GPU to an in-place batch-axis crop
//         |
//   4x [1, N] outputs
//         |
//   Add(split_output[i], Constant)   <-- per-output; Constant's shape controls ELTWISE_BROADCAST
//         |
//   Concat(axis=0) -> Result[4, N]
//
// Regression test for GPU kernel codegen when a batch-axis Split lowers to an in-place crop and
// each crop output feeds an eltwise op whose other operand is a broadcastable scalar Constant:
// ELTWISE_BROADCAST=1 routes every input of that kernel through the _GET_INDEX_SAFE jit macro,
// not just the operand that requires broadcast-safe indexing. For a [1, N] crop output whose
// logical size equals its feature dimension, _GET_INDEX_SAFE must preserve the crop's per-segment
// batch offset (`offset + (f % feature_size)`) rather than discarding multiples of feature_size.
//
// ShapeMode::Dynamic instantiates the same topology with a symbolic batch axis so the crop's
// in-place optimization runs through the runtime buffer-fusing path (do_runtime_in_place_crop)
// and exercises shape updates across different batch sizes.
//=================================================================================

namespace ov {
namespace test {

enum class BroadcastOperandShape {
    Scalar,    // triggers ELTWISE_BROADCAST on GPU
    FullShape  // same shape as the crop output -> no broadcast
};

enum class ShapeMode { Static, Dynamic };

using SplitBatchAxisEltwiseBroadcastParams = std::tuple<BroadcastOperandShape, ShapeMode>;

class SplitBatchAxisEltwiseBroadcastTest : public testing::WithParamInterface<SplitBatchAxisEltwiseBroadcastParams>, virtual public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<SplitBatchAxisEltwiseBroadcastParams>& obj) {
        const auto& [operand_shape, shape_mode] = obj.param;
        std::ostringstream result;
        result << "device=(" << std::string(utils::DEVICE_GPU) << ")_";
        result << "operand=" << (operand_shape == BroadcastOperandShape::Scalar ? "Scalar" : "FullShape") << "_";
        result << "shape=" << (shape_mode == ShapeMode::Static ? "Static" : "Dynamic");
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = utils::DEVICE_GPU;

        const auto& [operand_shape, shape_mode] = GetParam();

        constexpr int64_t num_segments = 4;
        constexpr int64_t N = 512;

        const ov::Shape input_shape{static_cast<size_t>(num_segments), static_cast<size_t>(N)};

        if (shape_mode == ShapeMode::Dynamic) {
            const ov::PartialShape dynamic_shape{ov::Dimension::dynamic(), static_cast<int64_t>(N)};
            const ov::Shape wider_batch_shape{static_cast<size_t>(num_segments * 2), static_cast<size_t>(N)};
            init_input_shapes({{dynamic_shape, {input_shape, wider_batch_shape}}});
        } else {
            init_input_shapes({{ov::PartialShape(input_shape), {input_shape}}});
        }

        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        param->set_friendly_name("input");

        auto split_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
        auto split = std::make_shared<ov::op::v1::Split>(param, split_axis, num_segments);
        split->set_friendly_name("split");

        std::shared_ptr<ov::op::v0::Constant> broadcast_operand;
        if (operand_shape == BroadcastOperandShape::Scalar) {
            broadcast_operand = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
        } else {
            broadcast_operand = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, static_cast<size_t>(N)}, std::vector<float>(N, 1.0f));
        }
        broadcast_operand->set_friendly_name("broadcast_operand");

        ov::OutputVector add_outputs;
        for (int64_t i = 0; i < num_segments; ++i) {
            auto add = std::make_shared<ov::op::v1::Add>(split->output(i), broadcast_operand);
            add->set_friendly_name("add_" + std::to_string(i));
            add_outputs.push_back(add);
        }

        auto concat = std::make_shared<ov::op::v0::Concat>(add_outputs, 0);
        concat->set_friendly_name("concat");

        auto result = std::make_shared<ov::op::v0::Result>(concat);
        function = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param}, "split_batch_axis_eltwise_broadcast");
    }
};

TEST_P(SplitBatchAxisEltwiseBroadcastTest, CompareWithRefs) {
    run();
}

namespace {

INSTANTIATE_TEST_SUITE_P(smoke_SplitBatchAxisEltwiseBroadcast,
                         SplitBatchAxisEltwiseBroadcastTest,
                         ::testing::Combine(::testing::Values(BroadcastOperandShape::FullShape, BroadcastOperandShape::Scalar),
                                            ::testing::Values(ShapeMode::Static, ShapeMode::Dynamic)),
                         SplitBatchAxisEltwiseBroadcastTest::getTestCaseName);

}  // namespace

}  // namespace test
}  // namespace ov
