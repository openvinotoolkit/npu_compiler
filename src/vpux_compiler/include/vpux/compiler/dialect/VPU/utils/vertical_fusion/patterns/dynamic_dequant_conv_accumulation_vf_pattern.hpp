//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/patterns/dynamic_dequant_conv_vf_pattern.hpp"

namespace vpux {
namespace VPU {

class DynamicDequantConvAccumulationVFPattern final : public DynamicDequantConvVFPattern {
public:
    mlir::FailureOr<VPU::VerticalFusionOp> tryMerge(VPU::VerticalFusionOp rootOp, mlir::RewriterBase& rewriter,
                                                    const std::unique_ptr<VPU::LayerVPUNNCost>& costFunction,
                                                    VFMergeCostMode costMode, Logger log) const override;

    StringRef getPatternName() const override {
        return "DynamicDequantConvAccumulationVFPattern";
    }

    static Byte getDynamicDequantConvAccumulationReservedMemory(VF::v2::VFConfig& config,
                                                                const TilingOperationStorage::UPtr& tilingInfo);

private:
    mlir::FailureOr<VPU::VerticalFusionOp> tryMergeAccumulation(
            VPU::VerticalFusionOp rootOp, mlir::RewriterBase& rewriter, VF::v2::VFCacheAnalysis& cache,
            const std::unique_ptr<VPU::LayerVPUNNCost>& costFunction, VFMergeCostMode costMode, Logger log) const;
    bool hasNoLargerBranchBuffers(ArrayRef<VPU::VerticalFusionOp> referenceBranch,
                                  ArrayRef<VPU::VerticalFusionOp> candidateBranch) const;
    std::optional<SmallVector<VPU::VerticalFusionOp>> getMatchedChain(VPU::VerticalFusionOp rootOp, Logger log) const;
    std::optional<SmallVector<VPU::VerticalFusionOp>> getDynamicDequantConvBranch(VPU::VerticalFusionOp convVF) const;
    bool alignMultiClusterStrategy(VPU::VF::v2::VFConfig& vfConfig, Logger log) const;
    std::optional<VPU::VF::v2::VFCase> buildVFCase(VPU::VerticalFusionOp mergedOp, VPU::VerticalFusionOp convVFOp,
                                                   VF::v2::VFCacheAnalysis& cache, VFMergeCostMode costMode,
                                                   Logger log) const;
};

}  // namespace VPU
}  // namespace vpux
