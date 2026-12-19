//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/patterns/dynamic_dequant_conv_accumulation_vf_pattern.hpp"

#include "vpux/compiler/core/tiling.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/data_movement.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/data_type.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/dpu.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/merge_tiling_policy_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_config.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_algorithm.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_utils.hpp"
#include "vpux/compiler/dialect/config/IR/utils.hpp"
#include "vpux/compiler/utils/analysis.hpp"
#include "vpux/compiler/utils/attributes.hpp"
#include "vpux/utils/core/numeric.hpp"

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallSet.h>

#include <algorithm>

using namespace vpux;
using namespace VPU;

namespace {

// Experimental per-cluster channel cap chosen for observed DPU performance gains.
constexpr int64_t MAX_SLAB_CHANNELS_PER_CLUSTER = 128;

}  // namespace

std::optional<SmallVector<VPU::VerticalFusionOp>> DynamicDequantConvAccumulationVFPattern::getDynamicDequantConvBranch(
        VPU::VerticalFusionOp convVF) const {
    if (!mlir::isa_and_present<VPU::NCEConvolutionOp>(getSingleInnerOp(convVF))) {
        return std::nullopt;
    }

    VPU::VerticalFusionOp dequantVF = nullptr;
    for (auto operand : convVF->getOperands()) {
        auto producerVF = operand.getDefiningOp<VPU::VerticalFusionOp>();
        if (producerVF == nullptr || !mlir::isa_and_present<VPU::DynamicDequantizeOp>(getSingleInnerOp(producerVF))) {
            continue;
        }
        if (dequantVF != nullptr || getUniqUser(producerVF) != convVF) {
            return std::nullopt;
        }
        dequantVF = producerVF;
    }
    if (dequantVF == nullptr) {
        return std::nullopt;
    }

    SmallVector<VPU::VerticalFusionOp> branch;
    VPU::VerticalFusionOp memPermuteVF = nullptr;
    for (auto operand : dequantVF->getOperands()) {
        auto producerVF = operand.getDefiningOp<VPU::VerticalFusionOp>();
        if (producerVF == nullptr || !mlir::isa_and_present<VPU::MemPermuteOp>(getSingleInnerOp(producerVF))) {
            continue;
        }
        if (memPermuteVF != nullptr || getUniqUser(producerVF) != dequantVF) {
            return std::nullopt;
        }
        memPermuteVF = producerVF;
    }
    if (memPermuteVF != nullptr) {
        branch.push_back(memPermuteVF);
    }
    branch.push_back(dequantVF);
    branch.push_back(convVF);
    return branch;
}

// With 2D C/H tiling (for example, {1, 2, 2, 1}), the schedule runs Conv0 for each H tile
// before moving to the next C tile, then interleaves Conv1 and Add across H tiles:
//   DQ_IC0 -> Conv0_H0 -> Conv0_H1 -> DQ_IC1 -> Conv1_H0 -> Add_H0 -> Conv1_H1 -> Add_H1
//
//     DQ_IC0       DQ_IC1
//       |            |
//     Conv0        Conv1
//        \          /
//           Add
//
// Conv0's H-tile outputs stay resident until the corresponding Conv1 outputs are accumulated.
// Account for these outputs, the eltwise working set, and shared branch buffers, excluding
// step outputs already covered by VF scheduling class.
Byte DynamicDequantConvAccumulationVFPattern::getDynamicDequantConvAccumulationReservedMemory(
        VF::v2::VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo) {
    VPUX_THROW_WHEN(tilingInfo == nullptr, "Cannot calculate accumulation reserved memory without tiling information");

    const auto& operations = config.getVFOperations();
    const auto firstConvolution = llvm::find_if(operations, [](mlir::Operation* op) {
        return mlir::isa<VPU::NCEConvolutionOp>(op);
    });
    const auto firstEltwise = llvm::find_if(operations, [](mlir::Operation* op) {
        return mlir::isa<VPU::NCEEltwiseOp>(op);
    });
    VPUX_THROW_UNLESS(firstConvolution != operations.end() && firstEltwise != operations.end(),
                      "Dynamic dequant convolution accumulation memory requires convolution and eltwise operations");

    constexpr size_t firstTileIndex = 0;
    const auto convolutionTiling = tilingInfo->getRef(*firstConvolution, firstTileIndex);
    const auto eltwiseTiling = tilingInfo->getRef(*firstEltwise, firstTileIndex);
    VPUX_THROW_UNLESS(convolutionTiling.has_value() && eltwiseTiling.has_value(),
                      "There is no information about tile {0} for the accumulation operations", firstTileIndex);

    const auto convolutionTiles = tilingInfo->getAll().find(*firstConvolution);
    VPUX_THROW_UNLESS(convolutionTiles != tilingInfo->getAll().end(),
                      "There is no tiling information for operation {0}", **firstConvolution);

    const auto& eltwiseTilingValue = eltwiseTiling->get();
    const auto& eltwiseTypes =
            config.getOperationTypes(*firstEltwise, eltwiseTilingValue.second, eltwiseTilingValue.first.tiles);
    VPUX_THROW_UNLESS(eltwiseTypes.size() > (*firstEltwise)->getNumResults(),
                      "There is no input type for tile of operation {0}", **firstEltwise);

    const auto eltwiseSize =
            config.getOperationRequiredCMX(*firstEltwise, eltwiseTilingValue.second, eltwiseTilingValue.first.tiles);
    const auto residentConvolutionOutputSize = eltwiseTypes.front().getTotalAllocSize();

    const auto tilingStrategy = VF::v2::getVFTilingStrategy(config, tilingInfo);
    VPUX_THROW_UNLESS(tilingStrategy.has_value(), "Cannot derive accumulation tiling strategy");
    if (tilingStrategy.value()[Dims4D::Act::C.ind()] == 0) {
        return Byte(0);
    }
    const auto slab = VF::v2::getVFTileMemorySlab(config, tilingInfo, tilingStrategy.value());
    if (!slab.has_value()) {
        return Byte(0);
    }
    const auto memoryOperations = VF::v2::getVFTileMemoryOperations(config);
    const auto usage = VF::v2::getVFTileBufferUsage(config, tilingInfo, slab.value(), firstTileIndex, memoryOperations);
    if (!usage.has_value()) {
        return Byte(0);
    }

    const auto residentConvolutionOutputs = residentConvolutionOutputSize * slab->size();
    const auto eltwiseTail = eltwiseSize - residentConvolutionOutputSize;
    // Slab-shared branch buffers need a second copy across convolution branches. After adding that copy, step
    // outputs are charged twice; both copies belong to the resident output allocation instead.
    const auto reservedMemory = residentConvolutionOutputs + eltwiseTail + usage->sharedSize;
    const auto bufferedStepOutputs = 2 * usage->memoryStepOutputSize;
    VPUX_THROW_WHEN(bufferedStepOutputs > reservedMemory, "Step outputs exceed accumulation reserved memory");
    return reservedMemory - bufferedStepOutputs;
}

bool DynamicDequantConvAccumulationVFPattern::hasNoLargerBranchBuffers(
        ArrayRef<VPU::VerticalFusionOp> referenceBranch, ArrayRef<VPU::VerticalFusionOp> candidateBranch) const {
    if (referenceBranch.size() != candidateBranch.size()) {
        return false;
    }

    const auto isNoLarger = [](mlir::Value reference, mlir::Value candidate) {
        const auto referenceType = mlir::dyn_cast<vpux::NDTypeInterface>(reference.getType());
        const auto candidateType = mlir::dyn_cast<vpux::NDTypeInterface>(candidate.getType());
        return referenceType != nullptr && candidateType != nullptr &&
               candidateType.getTotalAllocSize() <= referenceType.getTotalAllocSize();
    };

    for (const auto [referenceOp, candidateOp] : llvm::zip(referenceBranch, candidateBranch)) {
        if (referenceOp->getNumOperands() != candidateOp->getNumOperands() ||
            referenceOp->getNumResults() != candidateOp->getNumResults()) {
            return false;
        }
        for (const auto [referenceOperand, candidateOperand] :
             llvm::zip(referenceOp->getOperands(), candidateOp->getOperands())) {
            if (!isNoLarger(referenceOperand, candidateOperand)) {
                return false;
            }
        }
        for (const auto [referenceResult, candidateResult] :
             llvm::zip(referenceOp->getResults(), candidateOp->getResults())) {
            if (!isNoLarger(referenceResult, candidateResult)) {
                return false;
            }
        }
    }
    return true;
}

std::optional<SmallVector<VPU::VerticalFusionOp>> DynamicDequantConvAccumulationVFPattern::getMatchedChain(
        VPU::VerticalFusionOp rootOp, Logger log) const {
    if (!mlir::isa_and_present<VPU::DynamicDequantizeOp>(getSingleInnerOp(rootOp))) {
        return std::nullopt;
    }

    auto firstConvVF = getUniqUser(rootOp);
    if (firstConvVF == nullptr) {
        return std::nullopt;
    }
    auto firstBranch = getDynamicDequantConvBranch(firstConvVF);
    if (!firstBranch.has_value() || !llvm::is_contained(firstBranch.value(), rootOp)) {
        return std::nullopt;
    }

    SmallVector<VPU::VerticalFusionOp> matchedOps(firstBranch->begin(), firstBranch->end());
    auto accumulatedVF = firstConvVF;
    int64_t accumulationIndex = 0;

    while (auto eltwiseVF = getUniqUser(accumulatedVF)) {
        auto eltwiseOp = mlir::dyn_cast_if_present<VPU::NCEEltwiseOp>(getSingleInnerOp(eltwiseVF));
        if (eltwiseOp == nullptr || eltwiseOp.getOpType() != VPU::EltwiseType::ADD) {
            break;
        }

        bool consumesAccumulatedValue = false;
        bool isAccumulationCandidate = true;
        VPU::VerticalFusionOp nextConvVF = nullptr;
        for (auto operand : eltwiseVF->getOperands()) {
            auto producerVF = operand.getDefiningOp<VPU::VerticalFusionOp>();
            if (producerVF == accumulatedVF) {
                consumesAccumulatedValue = true;
                continue;
            }
            if (producerVF == nullptr || nextConvVF != nullptr) {
                isAccumulationCandidate = false;
                break;
            }
            nextConvVF = producerVF;
        }
        if (!isAccumulationCandidate || !consumesAccumulatedValue || nextConvVF == nullptr ||
            getUniqUser(nextConvVF) != eltwiseVF) {
            break;
        }

        auto nextBranch = getDynamicDequantConvBranch(nextConvVF);
        if (!nextBranch.has_value()) {
            break;
        }
        if (!hasNoLargerBranchBuffers(firstBranch.value(), nextBranch.value())) {
            log.trace("DynamicDequantConvAccumulationVFPattern rejected branch with larger or incompatible buffers at "
                      "{0}",
                      nextConvVF->getLoc());
            break;
        }
        matchedOps.append(nextBranch->begin(), nextBranch->end());
        matchedOps.push_back(eltwiseVF);
        accumulatedVF = eltwiseVF;
        ++accumulationIndex;
    }

    if (accumulationIndex == 0) {
        return std::nullopt;
    }

    log.trace("DynamicDequantConvAccumulationVFPattern matched {0} convolution branches at {1}", accumulationIndex + 1,
              rootOp->getLoc());
    return matchedOps;
}

bool DynamicDequantConvAccumulationVFPattern::alignMultiClusterStrategy(VPU::VF::v2::VFConfig& vfConfig,
                                                                        Logger log) const {
    const auto& operations = vfConfig.getOperationsForTiling();
    llvm::SmallPtrSet<mlir::Operation*, 16> vfOps(operations.begin(), operations.end());
    // Currently only SOK is supported for this pattern
    constexpr auto supportedStrategy = VPU::MultiClusterStrategy::SplitOverKernel;

    for (auto* operation : operations) {
        auto clusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(operation);
        if (clusteredOp == nullptr || clusteredOp.getMultiClusterStrategy() == supportedStrategy) {
            continue;
        }

        if (clusteredOp->getNumResults() != 1) {
            log.trace("DynamicDequantConvAccumulationVFPattern::alignMultiClusterStrategy cannot adjust "
                      "multi-result op at {0}",
                      clusteredOp->getLoc());
            return false;
        }
        auto outputType = mlir::dyn_cast<vpux::NDTypeInterface>(clusteredOp->getResult(0).getType());
        if (outputType == nullptr) {
            log.trace("DynamicDequantConvAccumulationVFPattern::alignMultiClusterStrategy cannot get output type "
                      "at {0}",
                      clusteredOp->getLoc());
            return false;
        }
        const auto numClusters = VPU::getOptimalNumClusters(clusteredOp, outputType.getShape(), supportedStrategy);
        if (!VPU::VF::v2::isStrategySupported(clusteredOp, supportedStrategy, checked_cast<size_t>(numClusters))) {
            log.trace("DynamicDequantConvAccumulationVFPattern::alignMultiClusterStrategy cannot use SOK for "
                      "op at {0}",
                      clusteredOp->getLoc());
            return false;
        }
        clusteredOp.setMultiClusterStrategy(supportedStrategy);
    }

    const VPU::VF::v2::MultiClusterStrategyMap strategies;
    for (auto* operation : operations) {
        auto clusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(operation);
        if (clusteredOp == nullptr) {
            continue;
        }
        for (auto& parentInfo : VPU::VF::v2::details::getParentOpWithViewInputs(clusteredOp)) {
            if (vfOps.contains(parentInfo.clusteredOp.getOperation()) &&
                !VPU::VF::v2::hasCompatibleDistributedTypes(parentInfo, clusteredOp, strategies)) {
                log.trace("DynamicDequantConvAccumulationVFPattern::alignMultiClusterStrategy found incompatible "
                          "distributed types at {0}",
                          clusteredOp->getLoc());
                return false;
            }
        }
    }
    return true;
}

std::optional<VPU::VF::v2::VFCase> DynamicDequantConvAccumulationVFPattern::buildVFCase(VPU::VerticalFusionOp mergedOp,
                                                                                        VPU::VerticalFusionOp convVFOp,
                                                                                        VF::v2::VFCacheAnalysis& cache,
                                                                                        VFMergeCostMode costMode,
                                                                                        Logger log) const {
    auto tilingStrategyAttr = convVFOp.getTilingStrategyAttr();
    if (tilingStrategyAttr == nullptr) {
        return std::nullopt;
    }

    VPU::VF::v2::VFConfig vfConfig(mergedOp, cache, /*enableVFPipelining=*/true, /*firstVFNeedsTiling=*/true,
                                   /*secondVFNeedsTiling=*/true);
    if (!alignMultiClusterStrategy(vfConfig, log)) {
        return std::nullopt;
    }

    // Use the first branch, (MemPermute ->) DynamicDequantize -> Convolution, as the baseline for CMX estimation.
    // hasNoLargerBranchBuffers ensures that subsequent branches have no larger buffers. The reserved-memory
    // calculator accounts for the additional live buffers needed by accumulation.
    SmallVector<mlir::Operation*> firstBranchMemoryOperations;
    for (auto* operation : vfConfig.getOperationsForTiling()) {
        firstBranchMemoryOperations.push_back(operation);
        if (mlir::isa<VPU::NCEConvolutionOp>(operation)) {
            // Include the convolution that ends the first branch, but exclude later branches and eltwise operations.
            break;
        }
    }
    vfConfig.setMemoryCalculation(
            std::move(firstBranchMemoryOperations),
            DynamicDequantConvAccumulationVFPattern::getDynamicDequantConvAccumulationReservedMemory);
    auto tiling = parseIntArrayAttr<int64_t>(tilingStrategyAttr);
    const auto channelDim = Dims4D::Act::C;
    auto split = VPU::VF::v2::getVFTilingSplit(tiling);
    const auto hasOnlyChannelTiling = split.size() == 1 && split.count(channelDim) != 0;
    if (hasOnlyChannelTiling) {
        const auto outputShape = getShape(mergedOp.getResult(0));
        Dim spatialDim = outputShape[Dims4D::Act::W] > outputShape[Dims4D::Act::H] ? Dims4D::Act::W : Dims4D::Act::H;
        // Keep the spatial dimension at its workload-efficient maximum during the C search.
        const auto maxNumTiles =
                vpux::getMaxNumTiles(vfConfig.getOutputs().front(), /*checkMinimalWidthAndHeight=*/true,
                                     /*checkWorkloadEfficiency=*/true);
        tiling[spatialDim.ind()] = maxNumTiles[spatialDim.ind()];
        // Recompute the C lower bound for spatial tiling using the experimentally chosen per-cluster channel cap.
        const auto numClusters = config::getTileExecutor(getModuleOp(mergedOp)).getCount();
        VPUX_THROW_UNLESS(numClusters > 0, "Number of clusters must be greater than 0");
        tiling[channelDim.ind()] = divUp(outputShape[channelDim], numClusters * MAX_SLAB_CHANNELS_PER_CLUSTER);
    }

    const auto minNumCalc = [&tiling](Dim dim, const VPU::VF::v2::VFSplit&) {
        return tiling[dim.ind()];
    };
    auto* outputOp = vfConfig.getOutputs().front();
    const auto outputShape = getShape(outputOp->getResult(0));
    int64_t minChannelSize = 1;
    int64_t minHeightSize = 1;
    int64_t minWidthSize = 1;
    vpux::updateTilingSizeForOpAlignment(outputOp, outputShape, minChannelSize, minHeightSize, minWidthSize,
                                         /*checkWorkloadEfficiency=*/true);
    const auto numClusters = config::getTileExecutor(getModuleOp(mergedOp)).getCount();
    VPUX_THROW_UNLESS(numClusters > 0, "Number of clusters must be greater than 0");
    const auto maxChannelTiles = std::max<int64_t>(1, outputShape[channelDim] / (numClusters * minChannelSize));
    const auto maxNumCalc = [&](Dim dim, const VPU::VF::v2::VFSplit&) {
        const auto limit = VPU::VF::v2::getTilingLimit(dim, vfConfig);
        // Each channel slab rereads the activation for every branch. Keep efficient per-cluster channel workloads.
        return dim == channelDim ? std::min(limit, maxChannelTiles) : limit;
    };

    split = VPU::VF::v2::getVFTilingSplit(tiling);
    split[channelDim] = std::nullopt;
    auto schedulingChecks = VPU::VF::v2::getSchedulingScenarios(vfConfig, log, costMode);
    auto vfCase = VPU::VF::v2::getVFCaseWithTiling(vfConfig, channelDim, split, minNumCalc, maxNumCalc, false, log,
                                                   schedulingChecks);
    if (!vfCase.isInitialized()) {
        return std::nullopt;
    }

    return vfCase;
}

mlir::FailureOr<VPU::VerticalFusionOp> DynamicDequantConvAccumulationVFPattern::tryMerge(
        VPU::VerticalFusionOp rootOp, mlir::RewriterBase& rewriter,
        const std::unique_ptr<VPU::LayerVPUNNCost>& costFunction, VFMergeCostMode costMode, Logger log) const {
    // Keep structural tile analysis alive when a rejected accumulation candidate is erased and the base
    // pattern clones the branch again. Tiled-type and CMX entries use structural keys rather than erased pointers.
    VF::v2::VFCacheAnalysis cache(rootOp.getOperation());
    auto mergedOp = tryMergeAccumulation(rootOp, rewriter, cache, costFunction, costMode, log);
    if (mlir::succeeded(mergedOp)) {
        return mergedOp;
    }

    return DynamicDequantConvVFPattern::tryMerge(rootOp, rewriter, cache, costFunction, costMode, log);
}

mlir::FailureOr<VPU::VerticalFusionOp> DynamicDequantConvAccumulationVFPattern::tryMergeAccumulation(
        VPU::VerticalFusionOp rootOp, mlir::RewriterBase& rewriter, VF::v2::VFCacheAnalysis& cache,
        const std::unique_ptr<VPU::LayerVPUNNCost>&, VFMergeCostMode costMode, Logger log) const {
    auto matchedOps = getMatchedChain(rootOp, log);
    if (!matchedOps.has_value()) {
        return mlir::failure();
    }

    auto convVFIter = llvm::find_if(matchedOps.value(), [this](VPU::VerticalFusionOp vfOp) {
        return mlir::isa_and_present<VPU::NCEConvolutionOp>(getSingleInnerOp(vfOp));
    });
    if (convVFIter == matchedOps->end()) {
        return mlir::failure();
    }

    auto originalTailOp = matchedOps->back();
    rewriter.setInsertionPoint(originalTailOp);
    auto mergedOp = VPU::fuseOpsInBlock(rewriter, matchedOps.value());
    if (mergedOp == nullptr) {
        return mlir::failure();
    }

    auto vfCase = buildVFCase(mergedOp, *convVFIter, cache, costMode, log);
    if (!vfCase.has_value()) {
        log.trace("DynamicDequantConvAccumulationVFPattern::tryMerge buildVFCase failed at {0}", mergedOp->getLoc());
        rewriter.eraseOp(mergedOp);
        return mlir::failure();
    }

    if (!vfCase->isPipelinedScenario()) {
        log.trace("DynamicDequantConvAccumulationVFPattern requires pipelined scheduling at {0}", mergedOp->getLoc());
        rewriter.eraseOp(mergedOp);
        return mlir::failure();
    }

    vfCase->approveScheduling();
    mergedOp = vfCase->getConfig().getSubgraph();
    rewriter.replaceOp(originalTailOp, mergedOp.getResult(0));
    for (auto it = matchedOps->rbegin() + 1; it != matchedOps->rend(); ++it) {
        if ((*it) != nullptr && (*it)->use_empty()) {
            rewriter.eraseOp(*it);
        }
    }
    return mergedOp;
}
