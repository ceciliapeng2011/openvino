// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/disable_fp16_comp_all_rms.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/rms.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

using namespace ov::intel_gpu;

namespace {

const std::string name_producer = "producer_add";
const std::string name_rms = "rms";
const std::string name_other_add = "other_add";

// Parameter, Parameter -> Add (residual producer) -> RMS -> Add(const)
std::shared_ptr<ov::Model> create_model() {
    auto input1 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 16, 128});
    auto input2 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 16, 128});
    auto producer = std::make_shared<ov::op::v1::Add>(input1, input2);
    producer->set_friendly_name(name_producer);

    auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{128}, {1.0f});
    auto rms = std::make_shared<ov::op::internal::RMS>(producer, gamma, 1e-5);
    rms->set_friendly_name(name_rms);

    auto other_add = std::make_shared<ov::op::v1::Add>(rms, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {1.0f}));
    other_add->set_friendly_name(name_other_add);

    return std::make_shared<ov::Model>(ov::OutputVector{other_add}, ov::ParameterVector{input1, input2});
}

std::shared_ptr<ov::Node> find_node(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    for (const auto& op : model->get_ops()) {
        if (op->get_friendly_name() == name) {
            return op;
        }
    }
    return nullptr;
}

void run_convert_precision(const std::shared_ptr<ov::Model>& model, bool with_pass) {
    ov::pass::Manager manager;
    if (with_pass) {
        manager.register_pass<DisableFP16CompForAllRMS>();
    }
    const bool keep_precision_sensitive_in_fp32 = true;
    const bool convert_input_output_precision = false;
    manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}},
                                                      type_to_fuse_map{},
                                                      keep_precision_sensitive_in_fp32,
                                                      convert_input_output_precision);
    manager.run_passes(model);
}

}  // namespace

TEST(TransformationTests, DisableFP16CompForAllRMS_MarksOnlyRMS) {
    auto model = create_model();
    ov::pass::Manager manager;
    manager.register_pass<DisableFP16CompForAllRMS>();
    manager.run_passes(model);

    EXPECT_TRUE(ov::is_conversion_disabled(find_node(model, name_rms), ov::element::f16));
    EXPECT_FALSE(ov::is_conversion_disabled(find_node(model, name_producer), ov::element::f16));
    EXPECT_FALSE(ov::is_conversion_disabled(find_node(model, name_other_add), ov::element::f16));
}

TEST(TransformationTests, DisableFP16CompForAllRMS_NoRMSNoChange) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 16, 128});
    auto add = std::make_shared<ov::op::v1::Add>(input, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1}, {1.0f}));
    add->set_friendly_name(name_other_add);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{input});

    ov::pass::Manager manager;
    manager.register_pass<DisableFP16CompForAllRMS>();
    manager.run_passes(model);

    EXPECT_FALSE(ov::is_conversion_disabled(find_node(model, name_other_add), ov::element::f16));
}

// The marked RMS must keep its producer (the residual stream) in FP32 after ConvertPrecision,
// whereas without the pass the whole subgraph is compressed to FP16.
TEST(TransformationTests, DisableFP16CompForAllRMS_KeepsProducerInFP32) {
    auto with_pass = create_model();
    run_convert_precision(with_pass, true);
    EXPECT_EQ(find_node(with_pass, name_rms)->get_output_element_type(0), ov::element::f32);
    EXPECT_EQ(find_node(with_pass, name_producer)->get_output_element_type(0), ov::element::f32);

    auto without_pass = create_model();
    run_convert_precision(without_pass, false);
    EXPECT_EQ(find_node(without_pass, name_rms)->get_output_element_type(0), ov::element::f16);
    EXPECT_EQ(find_node(without_pass, name_producer)->get_output_element_type(0), ov::element::f16);
}
