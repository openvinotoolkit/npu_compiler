//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/reduction_merge_tiling_policy.hpp"
#include "vpux/compiler/dialect/VPU/utils/precomputed_strategy_table_cache.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/merge_tiling_policy_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_utils.hpp"
#include "vpux/compiler/utils/attributes.hpp"

namespace vpux::VPU::VF::v2 {
namespace {

DimArr getReductionDims(mlir::Operation* op) {
    auto vfOp = mlir::dyn_cast_if_present<VPU::VerticalFusionOpInterface>(op);
    return vfOp != nullptr ? vfOp.getReductionDims() : DimArr{};
}

// Returns the block argument which feeds the reduced operand through exclusive pure view ops
mlir::BlockArgument getReducedOperandArgument(mlir::Operation* reductionOp) {
    auto value = reductionOp->getOperand(0);
    while (auto* producer = value.getDefiningOp()) {
        if (!value.hasOneUse() || !mlir::isa<VPU::TilingViewLikeOpInterface>(producer) ||
            !VPU::isPureViewOp(producer) || producer->getNumOperands() != 1) {
            return nullptr;
        }
        value = producer->getOperand(0);
    }
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    return argument != nullptr && argument.hasOneUse() ? argument : nullptr;
}

}  // namespace

ReductionMergeTilingPolicy::ReductionMergeTilingPolicy(bool enableVerticalFusionPipelining, Logger log,
                                                       VFCacheAnalysis& cache)
        : MergeTilingPolicy(MergeTilingPolicyType::Reduction, cache, enableVerticalFusionPipelining, log) {
}

StringRef ReductionMergeTilingPolicy::getPatternName() const {
    return "ReductionMergeTilingPolicy";
}

bool ReductionMergeTilingPolicy::match(VFConfig& prevConfig, VFConfig& currentConfig) const {
    auto prevVF = prevConfig.getSubgraph();
    auto currentVF = currentConfig.getSubgraph();
    if (prevVF == nullptr || currentVF == nullptr || currentVF->getNumResults() != 1) {
        return false;
    }

    // Partial results are valid only at the output of the merged subgraph
    const auto& outputs = currentConfig.getOutputs();
    if (outputs.size() != 1 || getReductionDims(outputs.front()).empty()) {
        return false;
    }

    const auto currentTiling = parseIntArrayAttr<int64_t>(currentVF.getTilingStrategy());
    const auto prevTiling = parseIntArrayAttr<int64_t>(prevVF.getTilingStrategy());
    if (requiresTemporaryBuffer(outputs.front(), currentTiling) ||
        llvm::any_of(prevConfig.getOutputs(), [&](mlir::Operation* op) {
            return requiresTemporaryBuffer(op, prevTiling);
        })) {
        return false;
    }

    // The previous VF must be the exclusive producer of the reduced operand
    auto argument = getReducedOperandArgument(outputs.front());
    if (argument == nullptr) {
        return false;
    }
    auto linkedValue = currentVF.getOperand(argument.getArgNumber());
    return linkedValue.getDefiningOp() == prevVF.getOperation() && linkedValue.hasOneUse();
}

SmallVector<VFSplit> ReductionMergeTilingPolicy::getSplits(DimArrRef, DimArrRef allowedDims, VFConfig& vfConfig,
                                                           const VFSplit&, const VFSplit&) const {
    const auto reductionDims = getReductionDims(vfConfig.getOutputs().back());
    SmallVector<VFSplit> splits;
    for (auto reductionDim : reductionDims) {
        VFSplit reductionSplit;
        reductionSplit[reductionDim] = std::nullopt;
        splits.push_back(reductionSplit);
        for (auto otherDim : allowedDims) {
            if (llvm::is_contained(reductionDims, otherDim)) {
                continue;
            }
            const auto otherDimLimit = getTilingLimit(otherDim, vfConfig, true);
            if (otherDimLimit > 1) {
                auto combinedSplit = reductionSplit;
                combinedSplit[otherDim] = otherDimLimit;
                splits.push_back(std::move(combinedSplit));
            }
        }
    }
    return splits;
}

bool ReductionMergeTilingPolicy::adjustMCStrategyInMergedVF(VPU::VerticalFusionOp currentVF,
                                                            VPU::VerticalFusionOp prevVF,
                                                            VPU::VerticalFusionOp mergedOp) const {
    VFConfig currentConfig(currentVF, _cache, _enableVerticalFusionPipelining);
    auto reductionOp = mlir::dyn_cast_or_null<VPU::ClusteredOpInterface>(
            details::getMappedOpInMergedVF(currentConfig.getOutputs().back(), prevVF, currentVF, mergedOp));
    if (reductionOp == nullptr) {
        return false;
    }
    if (!reductionOp.getMultiClusterStrategy().has_value()) {
        return true;
    }

    auto parents = details::getParentOpWithViewInputs(reductionOp);
    auto parentIt = llvm::find_if(parents, [](const OpWithViewInputs& parent) {
        return parent.operandIdx == 0;
    });
    if (parentIt == parents.end() || !parentIt->clusteredOp.getMultiClusterStrategy().has_value()) {
        return false;
    }

    const MultiClusterStrategyMap noAdjustments;
    if (hasCompatibleDistributedTypes(*parentIt, reductionOp, noAdjustments)) {
        return true;
    }
    if (parentIt->clusteredOp->hasAttr(VPU::pinnedStrategy)) {
        return false;
    }

    auto strategy = alignMCStrategy(*parentIt, reductionOp, noAdjustments);
    if (mlir::failed(strategy)) {
        return false;
    }
    _log.trace("adjust MC strategy: set {0} for reduction producer {1} in merged VF", strategy.value(),
               parentIt->clusteredOp->getLoc());
    parentIt->clusteredOp.setMultiClusterStrategy(strategy.value());
    return true;
}

mlir::FailureOr<VPU::MultiClusterStrategy> ReductionMergeTilingPolicy::alignMCStrategy(
        const OpWithViewInputs& parentOpInfo, VPU::ClusteredOpInterface userOp,
        const DenseMap<VPU::ClusteredOpInterface, VPU::MultiClusterStrategy>& rollbackStrategy) const {
    return details::alignParentMCStrategy(parentOpInfo, userOp, rollbackStrategy);
}

int64_t ReductionMergeTilingPolicy::getMinimumNumber(Dim dim, const VFSplit& split, ArrayRef<int64_t>,
                                                     ArrayRef<int64_t> prevTiling, VFConfig& currentConfig, VFConfig&,
                                                     size_t linkNumber) const {
    if (!llvm::is_contained(getReductionDims(currentConfig.getOutputs().back()), dim) || split.size() > 1) {
        return 1;
    }

    // The producer alone already required its tiling on the linked dim
    std::unordered_map<mlir::Operation*, vpux::Dim> opDimMap;
    const auto inputAxes = backInferVFTilingDim(currentConfig, dim, opDimMap);
    if (mlir::failed(inputAxes) || linkNumber >= inputAxes.value().size()) {
        return 1;
    }
    const auto linkedDim = inputAxes.value()[linkNumber];
    return linkedDim.ind() < static_cast<int32_t>(prevTiling.size()) ? prevTiling[linkedDim.ind()] : 1;
}

int64_t ReductionMergeTilingPolicy::getMaximalNumber(Dim dim, const VFSplit& split, VFConfig& vfConfig) const {
    auto* reductionOp = vfConfig.getOutputs().back();
    if (llvm::is_contained(getReductionDims(reductionOp), dim)) {
        return getReductionIterationShape(reductionOp)[dim];
    }
    return getTilingLimit(dim, vfConfig, split.size() > 1);
}

bool ReductionMergeTilingPolicy::hasFallbackSplits() const {
    return false;
}

}  // namespace vpux::VPU::VF::v2
