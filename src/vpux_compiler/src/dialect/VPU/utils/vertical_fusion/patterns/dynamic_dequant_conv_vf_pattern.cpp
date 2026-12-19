//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/patterns/dynamic_dequant_conv_vf_pattern.hpp"

#include "vpux/compiler/core/tiling.hpp"
#include "vpux/compiler/dialect/VPU/IR/attributes.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/data_movement.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/data_type.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/dpu.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops_interfaces.hpp"
#include "vpux/compiler/dialect/VPU/utils/cost_model/layer_vpunn_cost.hpp"
#include "vpux/compiler/dialect/VPU/utils/distributed_tensor_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_config.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_algorithm.hpp"
#include "vpux/compiler/dialect/config/IR/resources.hpp"
#include "vpux/compiler/utils/attributes.hpp"

#include <algorithm>

using namespace vpux;
using namespace VPU;

namespace {

bool isSplitOverKernel(VPU::ClusteredOpInterface clusteredOp) {
    auto strategy = clusteredOp.getMultiClusterStrategy();
    return strategy.has_value() && strategy.value() == VPU::MultiClusterStrategy::SplitOverKernel;
}

bool isSplitOverHeightLike(std::optional<VPU::MultiClusterStrategy> strategy) {
    if (!strategy.has_value()) {
        return false;
    }

    return strategy.value() == VPU::MultiClusterStrategy::SplitOverHeight ||
           strategy.value() == VPU::MultiClusterStrategy::SplitOverHeightOverlapped;
}

void restoreMultiClusterStrategy(VPU::ClusteredOpInterface clusteredOp,
                                 std::optional<VPU::MultiClusterStrategy> strategy) {
    if (strategy.has_value()) {
        clusteredOp.setMultiClusterStrategy(strategy.value());
        return;
    }

    clusteredOp->removeAttr(VPU::multiClusterStrategy);
}

VPU::NCEConvolutionOp getTrailingConvOp(VPU::VerticalFusionOp vfOp) {
    auto* body = vfOp.getBody();
    if (body == nullptr) {
        return nullptr;
    }

    mlir::Operation* lastOp = nullptr;
    for (auto& op : body->without_terminator()) {
        lastOp = &op;
    }

    return mlir::dyn_cast_or_null<VPU::NCEConvolutionOp>(lastOp);
}

VPU::DynamicDequantizeOp getDynamicDequantizeOp(VPU::VerticalFusionOp vfOp) {
    auto* body = vfOp.getBody();
    if (body == nullptr) {
        return nullptr;
    }

    for (auto& op : body->without_terminator()) {
        if (auto dequantOp = mlir::dyn_cast<VPU::DynamicDequantizeOp>(op)) {
            return dequantOp;
        }
    }

    return nullptr;
}

bool fitsDynamicDequantConvCMX(VPU::VF::v2::VFConfig& vfConfig, VPU::DynamicDequantizeOp dequantOp,
                               VPU::NCEConvolutionOp convOp, const VPU::TilingOperationStorage::UPtr& tilingStorage) {
    if (tilingStorage == nullptr) {
        return false;
    }

    const auto index = 0;
    const auto convTiling = tilingStorage->getRef(convOp.getOperation(), index);
    const auto dequantTiling = tilingStorage->getRef(dequantOp.getOperation(), index);
    if (!convTiling.has_value() || !dequantTiling.has_value()) {
        return false;
    }
    const auto& convTilingValue = convTiling.value().get();
    const auto& dequantTilingValue = dequantTiling.value().get();
    auto requiredCMX = vfConfig.getOperationRequiredCMX(dequantOp.getOperation(), dequantTilingValue.second,
                                                        dequantTilingValue.first.tiles);
    const auto& dequantTypes = vfConfig.getOperationTypes(dequantOp.getOperation(), dequantTilingValue.second,
                                                          dequantTilingValue.first.tiles);
    const auto& convTypes =
            vfConfig.getOperationTypes(convOp.getOperation(), convTilingValue.second, convTilingValue.first.tiles);
    VPUX_THROW_WHEN(dequantTypes.empty() || convTypes.empty(),
                    "Cannot get operation types for dequant or conv operations");

    requiredCMX += vfConfig.getOperationRequiredCMX(convOp.getOperation(), convTilingValue.second,
                                                    convTilingValue.first.tiles);
    requiredCMX -= dequantTypes.back().getTotalAllocSize();  // dequant output is used as conv weights (via view ops),
                                                             // so subtract it to avoid double counting
    requiredCMX += convTypes.front().getTotalAllocSize();    // prefetch next tile's conv input

    const auto thresholdCMXSize = VPU::getTotalCMXFragmentationAwareSize(convOp.getOperation());
    return requiredCMX <= thresholdCMXSize;
}

struct ConvAlignmentState {
    VPU::VerticalFusionOp convVF;
    VPU::NCEConvolutionOp convOp;
    std::optional<VPU::MultiClusterStrategy> multiClusterStrategy;
    mlir::ArrayAttr tilingStrategy;
};

std::optional<ConvAlignmentState> getConvAlignmentState(VPU::VerticalFusionOp convVF) {
    if (convVF == nullptr) {
        return std::nullopt;
    }

    auto convOp = getTrailingConvOp(convVF);
    if (convOp == nullptr) {
        return std::nullopt;
    }

    auto convClusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(convOp.getOperation());
    if (convClusteredOp == nullptr) {
        return std::nullopt;
    }

    return ConvAlignmentState{convVF, convOp, convClusteredOp.getMultiClusterStrategy(),
                              convVF.getTilingStrategyAttr()};
}

void restoreConvAlignmentState(ConvAlignmentState state) {
    auto convClusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(state.convOp.getOperation());
    if (convClusteredOp != nullptr) {
        restoreMultiClusterStrategy(convClusteredOp, state.multiClusterStrategy);
    }

    if (state.tilingStrategy != nullptr) {
        state.convVF.setTilingStrategyAttr(state.tilingStrategy);
        return;
    }

    state.convVF->removeAttr(state.convVF.getTilingStrategyAttrName());
}

}  // namespace

bool DynamicDequantConvVFPattern::alignConvStrategyWithDequant(VPU::VerticalFusionOp dequantVF,
                                                               VPU::VerticalFusionOp convVF, Logger log) const {
    auto* dequantOp = getSingleInnerOp(dequantVF);
    auto dequantClusteredOp = mlir::dyn_cast_or_null<VPU::ClusteredOpInterface>(dequantOp);
    if (dequantClusteredOp == nullptr) {
        return false;
    }

    auto convOp = getTrailingConvOp(convVF);
    if (convOp == nullptr) {
        return false;
    }

    auto convClusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(convOp.getOperation());
    if (convClusteredOp == nullptr) {
        return false;
    }
    const auto numTiles = config::getTileExecutor(convOp->getParentOfType<mlir::ModuleOp>()).getCount();
    if (numTiles == 1) {
        return true;
    }
    if (!isSplitOverKernel(dequantClusteredOp)) {
        return false;
    }
    if (isSplitOverKernel(convClusteredOp)) {
        return true;
    }
    if (!isSplitOverHeightLike(convClusteredOp.getMultiClusterStrategy())) {
        log.trace("DynamicDequantConvVFPattern skip SOK alignment, Conv has unsupported strategy at {0}",
                  convOp->getLoc());
        return false;
    }

    if (!convClusteredOp.isOperationSplitOverKernelCompatible(ShapeRef(), ShapeRef(), ShapeRef())) {
        log.trace("DynamicDequantConvVFPattern skip SOK alignment, Conv is not SOK compatible at {0}",
                  convOp->getLoc());
        return false;
    }

    convClusteredOp.setMultiClusterStrategy(VPU::MultiClusterStrategy::SplitOverKernel);

    auto newTilingStrategy = parseIntArrayAttr<int64_t>(convVF.getTilingStrategy());

    const auto maxNumTiles = vpux::getMaxNumTiles(convOp.getOperation(), /*checkMinimalWidthAndHeight=*/true,
                                                  /*checkWorkloadEfficiency=*/true);
    const auto heightIdx = Dims4D::Act::H.ind();
    const auto channelMinNumTiles = 2;
    newTilingStrategy[Dims4D::Act::C.ind()] = channelMinNumTiles;
    newTilingStrategy[heightIdx] = maxNumTiles[heightIdx];

    convVF.setTilingStrategyAttr(getIntArrayAttr(convVF->getContext(), newTilingStrategy));
    log.trace("DynamicDequantConvVFPattern aligned Conv strategy to SOK with tiling {0} at {1}", newTilingStrategy,
              convOp->getLoc());
    return true;
}

bool DynamicDequantConvVFPattern::hasExpectedChain(VPU::VerticalFusionOp dequantVF,
                                                   VPU::VerticalFusionOp convVF) const {
    auto* dequantOp = getSingleInnerOp(dequantVF);
    if (!mlir::isa_and_nonnull<VPU::DynamicDequantizeOp>(dequantOp)) {
        return false;
    }

    auto* convBody = convVF.getBody();
    if (convBody == nullptr) {
        return false;
    }
    SmallVector<mlir::Operation*> convOps;
    for (auto& op : convBody->without_terminator()) {
        convOps.push_back(&op);
    }

    if (convOps.empty()) {
        return false;
    }

    auto convOp = mlir::dyn_cast<VPU::NCEConvolutionOp>(convOps.back());
    if (convOp == nullptr) {
        return false;
    }

    auto dequantVFArg = llvm::find(convVF->getOperands(), dequantVF.getResult(0));
    if (dequantVFArg == convVF->getOperands().end()) {
        return false;
    }

    const auto argIndex = std::distance(convVF->getOperands().begin(), dequantVFArg);
    auto filterBlockArg = convBody->getArgument(argIndex);
    auto filterValue = convOp.getFilter();

    size_t filterViewDepth = 0;
    while (filterValue != filterBlockArg) {
        if (filterViewDepth >= convOps.size()) {
            return false;
        }

        auto* filterViewOp = filterValue.getDefiningOp();
        if (filterViewOp == nullptr || filterViewOp->getBlock() != convBody || !VPU::isPureViewOp(filterViewOp) ||
            filterViewOp->getNumOperands() == 0) {
            return false;
        }

        filterValue = filterViewOp->getOperand(0);
        ++filterViewDepth;
    }

    return true;
}

bool DynamicDequantConvVFPattern::hasExpectedMemPermuteProducer(VPU::VerticalFusionOp memPermuteVF,
                                                                VPU::VerticalFusionOp dequantVF) const {
    auto* memPermuteOp = getSingleInnerOp(memPermuteVF);
    if (!mlir::isa_and_present<VPU::MemPermuteOp>(memPermuteOp)) {
        return false;
    }

    auto* dequantOp = getSingleInnerOp(dequantVF);
    auto dynamicDequantizeOp = mlir::dyn_cast_if_present<VPU::DynamicDequantizeOp>(dequantOp);
    if (dynamicDequantizeOp == nullptr) {
        return false;
    }

    const auto memPermuteBlockArgs = VPU::getLinkedArgumentsBetweenVFOps(dequantVF, memPermuteVF);
    return memPermuteBlockArgs.size() == 1 && dynamicDequantizeOp.getInput() == memPermuteBlockArgs.front();
}

VPU::VerticalFusionOp DynamicDequantConvVFPattern::getExpectedMemPermuteProducer(
        VPU::VerticalFusionOp dequantVF) const {
    auto* dequantOp = getSingleInnerOp(dequantVF);
    auto dynamicDequantizeOp = mlir::dyn_cast_if_present<VPU::DynamicDequantizeOp>(dequantOp);
    if (dynamicDequantizeOp == nullptr) {
        return nullptr;
    }

    auto inputBlockArg = mlir::dyn_cast<mlir::BlockArgument>(dynamicDequantizeOp.getInput());
    if (inputBlockArg == nullptr) {
        return nullptr;
    }

    auto producerVF = dequantVF.getOperand(inputBlockArg.getArgNumber()).getDefiningOp<VPU::VerticalFusionOp>();
    if (producerVF == nullptr || getUniqUser(producerVF) != dequantVF ||
        !hasExpectedMemPermuteProducer(producerVF, dequantVF)) {
        return nullptr;
    }

    return producerVF;
}

std::optional<SmallVector<VPU::VerticalFusionOp>> DynamicDequantConvVFPattern::getMatchedChain(
        VPU::VerticalFusionOp rootOp, Logger log) const {
    auto dequantVF = rootOp;
    SmallVector<VPU::VerticalFusionOp> chain;
    auto memPermuteVF = getExpectedMemPermuteProducer(dequantVF);
    if (memPermuteVF != nullptr) {
        chain.push_back(memPermuteVF);
    }

    auto convVF = getUniqUser(dequantVF);
    if (convVF == nullptr) {
        return std::nullopt;
    }

    if (!alignConvStrategyWithDequant(dequantVF, convVF, log)) {
        return std::nullopt;
    }

    if (!hasExpectedChain(dequantVF, convVF)) {
        return std::nullopt;
    }

    chain.push_back(dequantVF);
    chain.push_back(convVF);
    return chain;
}

std::optional<VPU::VF::v2::VFCase> DynamicDequantConvVFPattern::buildVFCase(
        VPU::VerticalFusionOp mergedOp, ArrayRef<VPU::VerticalFusionOp> matchedOps, VF::v2::VFCacheAnalysis& cache,
        const std::unique_ptr<VPU::LayerVPUNNCost>& costFunction, VFMergeCostMode costMode, bool isConvStrategyChanged,
        Logger log) const {
    VPU::VF::v2::VFConfig vfConfig(mergedOp, cache, /*enableVFPipelining=*/true, /*firstVFNeedsTiling=*/true,
                                   /*secondVFNeedsTiling=*/true);
    auto convVFOp = matchedOps.back();
    const auto tiling = parseIntArrayAttr<int64_t>(convVFOp.getTilingStrategyAttr());

    auto dequantOp = getDynamicDequantizeOp(mergedOp);
    auto convOp = getTrailingConvOp(mergedOp);
    if (dequantOp == nullptr || convOp == nullptr) {
        return std::nullopt;
    }

    vfConfig.setMemoryCalculation(vfConfig.getOperationsForTiling());

    auto split = VPU::VF::v2::getVFTilingSplit(tiling);
    const auto convChannelTiles = tiling[Dims4D::Act::C.ind()];
    auto maxExistingChannelTiles = convChannelTiles;
    for (auto vfOp : matchedOps) {
        const auto vfTiling = parseIntArrayAttr<int64_t>(vfOp.getTilingStrategy());
        if (vfTiling.size() == tiling.size()) {
            maxExistingChannelTiles = std::max(maxExistingChannelTiles, vfTiling[Dims4D::Act::C.ind()]);
        }
    }

    const auto minNumCalc = [&tiling, convChannelTiles, maxExistingChannelTiles](
                                    Dim dim, const VPU::VF::v2::VFSplit& candidateSplit) {
        if (dim != Dims4D::Act::C) {
            return tiling[dim.ind()];
        }

        const auto hasFixedSpatialTiling = llvm::any_of(candidateSplit, [](const auto& item) {
            return item.second.has_value() && VPU::VF::v2::isSpatialDim(item.first);
        });
        // The C entry being searched is nullopt in candidateSplit. Keep Conv's original C tile count as the
        // baseline; without fixed spatial tiling, preserve the largest existing C count across the matched VFs.
        // A smaller starting point can miss a pipelined schedule because the range search skips some tile counts.
        return hasFixedSpatialTiling ? convChannelTiles : maxExistingChannelTiles;
    };

    int64_t minChannelSize = 1;
    int64_t minHeightSize = 1;
    int64_t minWidthSize = 1;
    vpux::updateTilingSizeForOpAlignment(convOp, getShape(convOp.getOutput()), minChannelSize, minHeightSize,
                                         minWidthSize, /*checkWorkloadEfficiency=*/true);
    const auto numTiles = config::getTileExecutor(convOp->getParentOfType<mlir::ModuleOp>()).getCount();
    const auto maxChannelTiles =
            std::max<int64_t>(1, getShape(convOp.getOutput())[Dims4D::Act::C] / (numTiles * minChannelSize));
    auto standardChannelLimit = std::min(maxChannelTiles, VPU::VF::v2::getTilingLimit(Dims4D::Act::C, vfConfig));
    auto channelLimit =
            std::min(maxChannelTiles, VPU::VF::v2::getTilingLimit(Dims4D::Act::C, vfConfig, isConvStrategyChanged));
    const auto originalStandardChannelLimit = standardChannelLimit;
    const auto originalChannelLimit = channelLimit;

    if (!isConvStrategyChanged && convChannelTiles > 1) {
        const auto activationBytes =
                mlir::cast<vpux::NDTypeInterface>(convOp->getOperand(0).getType()).getTotalAllocSize().count();
        VPUX_THROW_WHEN(activationBytes == 0, "Activation bytes should not be zero");
        const auto decodedWeightBytes =
                mlir::cast<vpux::NDTypeInterface>(dequantOp->getResult(0).getType()).getTotalAllocSize().count();
        // Bound extra C-tile activation rereads by the decoded-weight DDR write/read eliminated by fusion,
        // relative to the original Conv tiling.
        const auto trafficChannelLimit = convChannelTiles + (2 * decodedWeightBytes) / activationBytes;
        channelLimit = std::min(channelLimit, trafficChannelLimit);
        standardChannelLimit = std::min(standardChannelLimit, trafficChannelLimit);
    }

    const auto maxNumCalc = [&](Dim dim, const VPU::VF::v2::VFSplit& candidateSplit) {
        // Every C slab re-reads the whole activation. Limit splitting for efficient per-cluster SOK workloads.
        if (dim == Dims4D::Act::C && candidateSplit.size() > 1) {
            return channelLimit;
        }
        return VPU::VF::v2::getTilingLimit(dim, vfConfig);
    };

    split[Dims4D::Act::C] = std::nullopt;
    const auto findVFCase = [&]() {
        auto candidate = VPU::VF::v2::findBestVFCaseFromSplits(vfConfig, {split}, minNumCalc, maxNumCalc, costFunction,
                                                               false, log, mergedOp.getContext(), nullptr, costMode);
        if (!candidate.has_value() && channelLimit < standardChannelLimit) {
            channelLimit = standardChannelLimit;
            candidate = VPU::VF::v2::findBestVFCaseFromSplits(vfConfig, {split}, minNumCalc, maxNumCalc, costFunction,
                                                              false, log, mergedOp.getContext(), nullptr, costMode);
        }
        return candidate;
    };
    auto vfCase = findVFCase();
    if (!vfCase.has_value() && standardChannelLimit < originalStandardChannelLimit) {
        log.trace("No VFCase within traffic-based C tiling limits; retry original limits {0}, {1}",
                  originalChannelLimit, originalStandardChannelLimit);
        channelLimit = originalChannelLimit;
        standardChannelLimit = originalStandardChannelLimit;
        vfCase = findVFCase();
    }
    if (!vfCase.has_value()) {
        return std::nullopt;
    }

    Dim spatialDim = Dims4D::Act::H;
    for (auto& item : split) {
        if (item.second.has_value() && VPU::VF::v2::isSpatialDim(item.first)) {
            spatialDim = item.first;
            break;
        }
    }

    auto baseTiling = parseIntArrayAttr<int64_t>(vfCase->getTiling());
    const auto maxNumTiles = vpux::getMaxNumTiles(vfConfig.getOutputs().front(), /*checkMinimalWidthAndHeight=*/true,
                                                  /*checkWorkloadEfficiency=*/true);

    const auto adjustedMinNumCalc = [&baseTiling](Dim dim, const VPU::VF::v2::VFSplit&) {
        return baseTiling[dim.ind()];
    };
    const auto adjustedMaxNumCalc = [&](Dim dim, const VPU::VF::v2::VFSplit& candidateSplit) {
        if (dim == Dims4D::Act::C) {
            return std::min(maxNumTiles[dim.ind()], maxNumCalc(dim, candidateSplit));
        }
        return maxNumTiles[dim.ind()];
    };

    // Check the existing candidate before channel adjustment, preserving the original split-filter semantics
    // without repeating its spatial tiling search.
    const auto filterDynamicDequantConvCMXOverflow = [&](const VPU::VF::v2::VFCase& candidate) {
        return !fitsDynamicDequantConvCMX(vfConfig, dequantOp, convOp, candidate.getTilingStorage());
    };

    auto adjustedSplit = VPU::VF::v2::getVFTilingSplit(baseTiling);
    adjustedSplit[spatialDim] = std::nullopt;

    auto fullPrefetchVFCase = VPU::VF::v2::findBestVFCaseFromSplits(
            vfConfig, {std::move(adjustedSplit)}, adjustedMinNumCalc, adjustedMaxNumCalc, costFunction, false, log,
            mergedOp.getContext(), nullptr, costMode, filterDynamicDequantConvCMXOverflow);
    if (fullPrefetchVFCase.has_value()) {
        return fullPrefetchVFCase;
    }
    return vfCase;
}

mlir::FailureOr<VPU::VerticalFusionOp> DynamicDequantConvVFPattern::tryMerge(
        VPU::VerticalFusionOp rootOp, mlir::RewriterBase& rewriter,
        const std::unique_ptr<VPU::LayerVPUNNCost>& costFunction, VFMergeCostMode costMode, Logger log) const {
    VF::v2::VFCacheAnalysis cache(rootOp.getOperation());
    return tryMerge(rootOp, rewriter, cache, costFunction, costMode, log);
}

mlir::FailureOr<VPU::VerticalFusionOp> DynamicDequantConvVFPattern::tryMerge(
        VPU::VerticalFusionOp rootOp, mlir::RewriterBase& rewriter, VF::v2::VFCacheAnalysis& cache,
        const std::unique_ptr<VPU::LayerVPUNNCost>& costFunction, VFMergeCostMode costMode, Logger log) const {
    log.trace("DynamicDequantConvVFPattern::tryMerge start root={0}", rootOp->getLoc());
    auto convAlignmentState = getConvAlignmentState(getUniqUser(rootOp));
    const auto restoreConvAlignmentOnFailure = [convAlignmentState]() {
        if (convAlignmentState.has_value()) {
            restoreConvAlignmentState(convAlignmentState.value());
        }
    };

    auto matchedOps = getMatchedChain(rootOp, log);
    if (!matchedOps.has_value()) {
        log.trace("DynamicDequantConvVFPattern::tryMerge no matched chain");
        restoreConvAlignmentOnFailure();
        return mlir::failure();
    }

    const auto originalTailOp = matchedOps->back();
    rewriter.setInsertionPoint(originalTailOp);
    auto mergedOp = VPU::fuseOpsInBlock(rewriter, matchedOps.value());
    if (mergedOp == nullptr) {
        log.trace("DynamicDequantConvVFPattern::tryMerge fuseOpsInBlock failed for chain root={0}", rootOp->getLoc());
        restoreConvAlignmentOnFailure();
        return mlir::failure();
    }

    const auto convStrategyChanged =
            convAlignmentState.has_value() && isSplitOverHeightLike(convAlignmentState->multiClusterStrategy) &&
            isSplitOverKernel(mlir::cast<VPU::ClusteredOpInterface>(convAlignmentState->convOp.getOperation()));
    auto vfCase = buildVFCase(mergedOp, matchedOps.value(), cache, costFunction, costMode, convStrategyChanged, log);
    if (!vfCase.has_value()) {
        log.trace("DynamicDequantConvVFPattern::tryMerge buildVFCase failed, skip fusion at {0}", mergedOp->getLoc());
        rewriter.eraseOp(mergedOp);
        restoreConvAlignmentOnFailure();
        return mlir::failure();
    }

    // Reject SOH-to-SOK alignment when the merged VF can only satisfy the MINIMAL scenario.
    // MINIMAL only proves that tiling is valid; it does not provide the prefetching or pipelining benefit
    // expected to offset the SOK alignment in this pattern.
    if (convStrategyChanged) {
        auto vfScenario = vfCase->getScenario();
        if (vfScenario.has_value() && vfScenario.value() == VPU::VFScenario::MINIMAL) {
            log.trace("DynamicDequantConvVFPattern::tryMerge reject fusion at {0}: VF scenario is MINIMAL",
                      mergedOp->getLoc());
            rewriter.eraseOp(mergedOp);
            restoreConvAlignmentOnFailure();
            return mlir::failure();
        }
    }

    vfCase->approveScheduling();
    mergedOp = vfCase->getConfig().getSubgraph();

    rewriter.replaceOp(originalTailOp, mergedOp.getResult(0));
    for (auto it = matchedOps->rbegin() + 1; it != matchedOps->rend(); ++it) {
        if ((*it) != nullptr && (*it)->use_empty()) {
            log.trace("DynamicDequantConvVFPattern::tryMerge cleanup erase op={0}", (*it)->getLoc());
            rewriter.eraseOp(*it);
        }
    }

    return mergedOp;
}
