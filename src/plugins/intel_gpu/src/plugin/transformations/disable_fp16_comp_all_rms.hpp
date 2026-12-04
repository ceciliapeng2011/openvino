// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

/**
 * @brief Keeps every internal RMS node (and, through ConvertPrecision with
 *        keep_precision_sensitive_in_fp32, the subgraph feeding it) in FP32.
 *
 * Some models have activations whose magnitude exceeds the FP16 range on a few
 * "massive activation" tokens/channels. Such values become +/-Inf in FP16 and the
 * following RMS normalization turns them into NaN, which then spreads over the
 * whole network. Marking the RMS nodes lets the existing precision-sensitive
 * propagation keep the producers of the residual stream in FP32.
 *
 * Only the disable_fp16_compression rt_info is added; the graph topology is unchanged.
 *
 * This pass is intentionally opt-in (see ov::intel_gpu::keep_rms_in_fp32) because keeping
 * all RMS nodes in FP32 adds FP16<->FP32 conversions on every layer and is a performance
 * regression for models that do not need it.
 */
class DisableFP16CompForAllRMS : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DisableFP16CompForAllRMS");
    DisableFP16CompForAllRMS();
};

}  // namespace ov::intel_gpu
