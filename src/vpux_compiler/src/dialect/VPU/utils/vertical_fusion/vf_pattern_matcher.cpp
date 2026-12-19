//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vf_pattern_matcher.hpp"

#include "vpux/compiler/dialect/VPU/utils/cost_model/layer_vpunn_cost.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/patterns/dynamic_dequant_conv_accumulation_vf_pattern.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/patterns/sdpa_matmul_vf_pattern.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/patterns/sdpa_vf_pattern.hpp"

using namespace vpux;
using namespace VPU;

mlir::Operation* VFPattern::getSingleInnerOp(VPU::VerticalFusionOp vfOp) const {
    auto* body = vfOp.getBody();
    if (body == nullptr) {
        return nullptr;
    }
    auto innerComputeOps = body->getOps<VPU::VerticalFusionOpInterface>();
    const auto opSize = std::distance(innerComputeOps.begin(), innerComputeOps.end());
    if (opSize != 1) {
        return nullptr;
    }
    return (*innerComputeOps.begin()).getOperation();
}

VPU::VerticalFusionOp VFPattern::getUniqUser(VPU::VerticalFusionOp vfOp) const {
    if (vfOp->use_empty()) {
        return nullptr;
    }

    VPU::VerticalFusionOp singleUser = nullptr;
    for (auto* user : vfOp->getUsers()) {
        auto vfUser = mlir::dyn_cast<VPU::VerticalFusionOp>(user);
        if (vfUser == nullptr) {
            return nullptr;
        }
        if (singleUser == nullptr) {
            singleUser = vfUser;
            continue;
        }
        if (singleUser.getOperation() != vfUser.getOperation()) {
            return nullptr;
        }
    }

    return singleUser;
}

VPU::VFPatternMatcher::VFPatternMatcher(VFMergeCostMode costMode, Logger log): _costMode(costMode), _log(log) {
    addPattern(std::make_unique<DynamicDequantConvAccumulationVFPattern>());
    addPattern(std::make_unique<SDPAMatMulVFPattern>());
    addPattern(std::make_unique<SDPAVFPattern>());
}

void VPU::VFPatternMatcher::addPattern(std::unique_ptr<VFPattern> pattern) {
    _patterns.push_back(std::move(pattern));
}

bool VPU::VFPatternMatcher::applyPatterns(mlir::func::FuncOp func, mlir::RewriterBase& rewriter) const {
    bool changed = false;
    bool localChange = true;
    const auto costFunction = std::make_unique<VPU::LayerVPUNNCost>(func, _log);

    while (localChange) {
        localChange = false;

        SmallVector<VPU::VerticalFusionOp> vfOps;
        func.walk([&](VPU::VerticalFusionOp op) {
            vfOps.push_back(op);
        });

        _log.trace("VFPatternMatcher::applyPatterns total root candidates={0}", vfOps.size());

        for (auto rootOp : vfOps) {
            if (rootOp == nullptr || rootOp->getParentOfType<VPU::VerticalFusionOp>() != nullptr ||
                rootOp->use_empty()) {
                continue;
            }

            const auto rootLoc = rootOp->getLoc();
            _log.trace("VFPatternMatcher::applyPatterns try root={0}", rootLoc);
            for (const auto& pattern : _patterns) {
                _log.trace("VFPatternMatcher::applyPatterns apply pattern={0} root={1}", pattern->getPatternName(),
                           rootLoc);
                auto mergedOp = pattern->tryMerge(rootOp, rewriter, costFunction, _costMode, _log);
                if (mlir::failed(mergedOp)) {
                    continue;
                }

                _log.trace("VFPatternMatcher::applyPatterns applied pattern={0} root={1}", pattern->getPatternName(),
                           rootLoc);
                changed = true;
                localChange = true;
                break;
            }

            if (localChange) {
                break;
            }
        }
    }

    return changed;
}
