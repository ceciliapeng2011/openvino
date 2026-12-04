// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "disable_fp16_comp_all_rms.hpp"

#include <memory>

#include "openvino/core/type/element_type.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/rms.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

DisableFP16CompForAllRMS::DisableFP16CompForAllRMS() {
    using namespace ov::pass::pattern;

    auto rms = wrap_type<ov::op::internal::RMS>([](const ov::Output<ov::Node>& output) {
        return !ov::is_conversion_disabled(output.get_node_shared_ptr(), ov::element::f16);
    });

    ov::matcher_pass_callback callback = [](Matcher& m) {
        const auto& node = m.get_match_root();
        if (!node) {
            return false;
        }
        ov::disable_conversion(node, ov::element::f16);
        return true;
    };

    auto m = std::make_shared<Matcher>(rms, "DisableFP16CompForAllRMS");
    register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
