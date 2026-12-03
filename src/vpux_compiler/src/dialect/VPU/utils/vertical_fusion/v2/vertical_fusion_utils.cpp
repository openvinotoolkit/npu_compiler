//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_utils.hpp"
#include <mlir/Support/LLVM.h>
#include <set>
#include "vpux/compiler/dialect/VPU/utils/distributed_tensor_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/manual_strategy_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/multi_cluster_strategy_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/tile_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/merge_tiling_policy.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/merge_tiling_policy_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_case.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_config.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_scheduler_interface.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_scheduling_factory.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vf_axis_increment.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vf_scenario_cost_calculator.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_algorithm.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_utils.hpp"
#include "vpux/compiler/dialect/config/IR/resources.hpp"
#include "vpux/compiler/utils/attributes.hpp"
#include "vpux/compiler/utils/loop.hpp"
#include "vpux/compiler/utils/strings.hpp"
#include "vpux/utils/core/error.hpp"
#include "vpux/utils/core/numeric.hpp"
#include "vpux/utils/profiling/reports/api.hpp"

#include <llvm/ADT/STLExtras.h>

namespace vpux::VPU::VF::v2 {

constexpr double ELTWISE_PERFORMANT_RATIO_FOR_MULTI_DIM_TILING = 0.5;

namespace {

bool hasCompatibleDistributedTypes(const OpWithViewInputs& parentInfo, VPU::DistributedTensorType producerDataType,
                                   VPU::DistributedTensorType consumerDataType) {
    auto inferredProducerType = VPU::inferDistributedTypeThroughViewOps(producerDataType, parentInfo.viewOps);
    return inferredProducerType != nullptr &&
           VPU::areDistributionAttrsCompatible(inferredProducerType, consumerDataType, true).succeeded();
}

}  // namespace

bool hasCompatibleDistributedTypes(const OpWithViewInputs& parentInfo, VPU::ClusteredOpInterface consumerOp,
                                   const MultiClusterStrategyMap& strategies) {
    auto producerOp = parentInfo.clusteredOp;
    const auto producerHasStrategy =
            strategies.contains(producerOp) || producerOp.getMultiClusterStrategy().has_value();
    const auto consumerHasStrategy =
            strategies.contains(consumerOp) || consumerOp.getMultiClusterStrategy().has_value();
    if (!producerHasStrategy || !consumerHasStrategy || producerOp->getNumResults() != 1) {
        return false;
    }
    auto producerStrategy = details::getMultiClusterStrategy(producerOp, strategies);
    auto consumerStrategy = details::getMultiClusterStrategy(consumerOp, strategies);

    auto producerType = VPU::getDistributedOutputType(producerOp, producerOp->getResult(0), producerStrategy);
    auto consumerType =
            VPU::getDistributedInputType(consumerOp, consumerOp->getOperand(parentInfo.operandIdx), consumerStrategy);
    if (producerType == nullptr || consumerType == nullptr) {
        return false;
    }

    auto producerDataType =
            mlir::dyn_cast_if_present<VPU::DistributedTensorType>(producerType.getDistributedTypes().front());
    auto consumerDataType =
            mlir::dyn_cast_if_present<VPU::DistributedTensorType>(consumerType.getDistributedTypes().front());
    if (producerDataType == nullptr || consumerDataType == nullptr) {
        return false;
    }

    return hasCompatibleDistributedTypes(parentInfo, producerDataType, consumerDataType);
}

bool isStrategySupported(VPU::ClusteredOpInterface op, VPU::MultiClusterStrategy strategy, size_t numClusters) {
    if (!op.checkStrategyCompatibility(strategy, numClusters)) {
        return false;
    }
    if (strategy == VPU::MultiClusterStrategy::SplitOverHeight || strategy == VPU::MultiClusterStrategy::HKSwitch) {
        return op.isOperationSplitOverHeightCompatible(TileInfo(ShapeRef()));
    }
    if (strategy == VPU::MultiClusterStrategy::SplitOverKernel) {
        return op.isOperationSplitOverKernelCompatible(ShapeRef(), ShapeRef(), ShapeRef());
    }
    return true;
}

bool tryAdjustStrategy(VPU::ClusteredOpInterface opToAdjust, const OpWithViewInputs& parentInfo,
                       VPU::ClusteredOpInterface consumerOp, MultiClusterStrategyMap& strategies,
                       ArrayRef<VPU::MultiClusterStrategy> candidates) {
    if (!supportMultiClusterStrategyAdjustmentInVF(opToAdjust.getOperation())) {
        return false;
    }

    auto consumerStrategy = details::getMultiClusterStrategy(consumerOp, strategies);
    auto consumerType =
            getDistributedInputType(consumerOp, consumerOp->getOperand(parentInfo.operandIdx), consumerStrategy);
    if (consumerType == nullptr) {
        return false;
    }
    auto consumerDataType = mlir::cast<VPU::DistributedTensorType>(consumerType.getDistributedTypes().front());

    auto outType = mlir::cast<vpux::NDTypeInterface>(opToAdjust->getResult(0).getType());
    for (auto strategy : candidates) {
        const auto numClusters = getOptimalNumClusters(opToAdjust, outType.getShape(), strategy);
        if (!isStrategySupported(opToAdjust, strategy, checked_cast<size_t>(numClusters))) {
            continue;
        }

        auto producerType = getDistributedOutputTypeFromOp(opToAdjust, outType, numClusters, strategy);
        if (producerType == nullptr) {
            continue;
        }
        auto producerDataType = mlir::cast<VPU::DistributedTensorType>(producerType.getDistributedTypes().front());
        if (hasCompatibleDistributedTypes(parentInfo, producerDataType, consumerDataType)) {
            strategies[opToAdjust] = strategy;
            return true;
        }
    }
    return false;
}

bool isCmxOperation(mlir::Operation* operation, const bool checkTilingType) {
    if (!mlir::isa_and_present<VPU::TilingInfoOpInterface, VPU::VerticalFusionOp>(operation)) {
        return false;
    }

    if (!operation->hasAttr(tilingStrategy)) {
        return true;
    }

    auto tiling = parseIntArrayAttr<int64_t>(mlir::cast<mlir::ArrayAttr>(operation->getAttr(tilingStrategy)));
    auto hasTiling = llvm::any_of(tiling, [](auto value) {
        return value > 1;
    });

    if (!hasTiling) {
        return true;
    }

    if (isSpatialTiling(tiling)) {
        return false;
    }

    if (checkTilingType) {
        const auto checkNCEFunc = [](mlir::Operation* oper) {
            auto nceOp = mlir::dyn_cast<VPU::NCEOpInterface>(oper);
            auto hasWeights = nceOp != nullptr && nceOp.getWeightsOperand() != nullptr;
            auto needFullInput = true;
            if (auto vfInterface = mlir::dyn_cast<VPU::VerticalFusionOpInterface>(oper)) {
                auto restrictedAxes = vfInterface.restrictedFusionAxes();
                needFullInput =
                        !restrictedAxes.empty() && llvm::find(restrictedAxes, Dims4D::Act::C) != restrictedAxes.end();
            }
            return hasWeights && needFullInput;
        };

        if (auto vfUser = mlir::dyn_cast<VPU::VerticalFusionOp>(operation)) {
            VFCacheAnalysis cache(vfUser.getOperation());
            auto userConfig = VFConfig(vfUser, cache);
            return userConfig.getOperationsForTiling().size() == 1 &&
                   llvm::all_of(userConfig.getInputs(), checkNCEFunc);
        }
        return checkNCEFunc(operation);
    }

    auto outputSize = Byte(0);
    for (auto result : operation->getResults()) {
        auto resultType = mlir::dyn_cast<vpux::NDTypeInterface>(result.getType());
        if (resultType == nullptr) {
            continue;
        }
        outputSize += resultType.getTotalAllocSize();
    }

    return outputSize <= VPU::getTotalCMXSize(operation);
}

std::optional<Dim> backInferProducerTilingDim(mlir::Operation* consumer, mlir::Value input, Dim consumerAxis) {
    // For view like op, the dim can be inferred by the interface backInferTilingDim. For other ops, currently it
    // lacks the interface to back-infer tiling dim for the input. So here we need to handle the input tiling dim
    // case by case.
    if (auto tilingViewLikeOp = mlir::dyn_cast<VPU::TilingViewLikeOpInterface>(consumer)) {
        return tilingViewLikeOp.backInferTilingDim(consumerAxis);
    } else if (nceOpNeedsTilingAxisInference(consumer, input)) {
        const auto is5DTensor = getShape(consumer->getResult(0)).size() == 5;
        return nceBackInferWeightsTilingAxisFromOut(consumerAxis, is5DTensor);
    }

    return consumerAxis;
}

namespace {
// Using queue to traverse all ops in VF block and back-infer their tiling dims
// The data structure pattern - {(op, tilingDim)...}
void traverseVFOps(VFConfig& config, Dim outputDim, llvm::function_ref<void(mlir::Operation*, Dim)> visitor) {
    std::queue<std::pair<mlir::Operation*, Dim>> opQueue;

    VPUX_THROW_WHEN(config.getOutputs().empty(), "VF has no output operations");
    auto* lastOp = config.getOutputs().back();
    opQueue.emplace(lastOp, outputDim);
    auto operations = config.getVFOperations().getArrayRef();

    while (!opQueue.empty()) {
        auto curOp = opQueue.front().first;
        auto curAxis = opQueue.front().second;
        opQueue.pop();

        visitor(curOp, curAxis);

        for (auto input : curOp->getOperands()) {
            auto* parentOp = input.getDefiningOp();
            if (parentOp == nullptr || llvm::find(operations, parentOp) == operations.end()) {
                continue;
            }
            const auto inputAxis = backInferProducerTilingDim(curOp, input, curAxis);
            if (!inputAxis.has_value()) {
                continue;
            }
            opQueue.emplace(parentOp, inputAxis.value());
        }
    }
}
}  // namespace

mlir::DenseMap<mlir::Operation*, Dim> buildOpDimMap(VFConfig& config, Dim outputDim) {
    mlir::DenseMap<mlir::Operation*, Dim> dimMap;
    traverseVFOps(config, outputDim, [&](mlir::Operation* op, Dim dim) {
        dimMap.insert({op, dim});
    });
    return dimMap;
}

int64_t getTilingLimit(Dim axis, VFConfig& config, bool multiDimTiling) {
    SmallVector<int64_t> axisLengthsOfNonChannelAlignedOps;
    SmallVector<int64_t> axisLengthsOfChannelAlignedOps;
    auto hasChannelAxis = axis == Dims4D::Act::C;

    traverseVFOps(config, axis, [&](mlir::Operation* curOp, Dim curAxis) {
        hasChannelAxis = hasChannelAxis || curAxis == Dims4D::Act::C;

        auto limit = getMaxNumTiles(curOp)[curAxis.ind()];
        if (curAxis.ind() >= Dims4D::Act::getSpatialDim(0).ind()) {
            limit = multiDimTiling ? divUp(limit, (MINIMUM_LENGTH_TILING * MINIMUM_LENGTH_TILING))
                                   : std::max(limit / MINIMUM_LENGTH_TILING, int64_t(1));
        } else if (curAxis.ind() == Dims4D::Act::C.ind() && multiDimTiling) {
            limit = divUp(limit, (MINIMUM_LENGTH_TILING * MINIMUM_LENGTH_TILING));
        }
        limit = std::min(limit, VPU::NCEInvariant::VPU_DIMENSION_LIMIT / MINIMUM_LENGTH_TILING);
        if (mlir::isa<IE::AlignedChannelsOpInterface>(curOp) && curAxis == Dims4D::Act::C) {
            axisLengthsOfChannelAlignedOps.emplace_back(limit);
        } else {
            axisLengthsOfNonChannelAlignedOps.emplace_back(limit);
        }
    });

    auto axisIncrement = getVFAxisIncrement(axis);
    if (hasChannelAxis && axis != Dims4D::Act::C) {
        // If there exists channel tiling, use the channel axis increment logic to get divisible factors
        // otherwise, use the default axis increment
        axisIncrement = getVFAxisIncrement(Dims4D::Act::C);
    }
    VPUX_THROW_WHEN(axisIncrement == nullptr, "Cannot get functions to get values for axis {0}", axis);

    return axisIncrement->getLimitValue(axisLengthsOfChannelAlignedOps, axisLengthsOfNonChannelAlignedOps);
}

std::optional<Dim> getNonTiledDimForVFOptimization(const VFSplit& vfSplit) {
    auto dim = llvm::find_if(vfSplit, [](const auto& kv) {
        return !kv.second.has_value();
    });

    if (dim == vfSplit.end()) {
        return std::nullopt;
    }

    return dim->first;
}

mlir::FailureOr<TilingStorage> calculateTilingRegions(VFConfig& config, ArrayRef<int64_t> tilingStrategy, Logger log,
                                                      const TilingOperationStorage::UPtr& opStorage,
                                                      bool enableOutputTileAdjustmentForSW) {
    auto outputOp = config.getSubgraph() != nullptr ? config.getSubgraph() : config.getOutputs().back();
    const auto outputShape = getBoundedShape(outputOp->getResult(0));
    const auto strategy = Shape(tilingStrategy);

    // returns true for output operations as only them should be aligned dynamically
    const auto dynAlignmentFunction = [&](mlir::Operation* op) {
        return llvm::is_contained(config.getOutputs(), op);
    };

    // disable alignment for performance optimizations to let cost model decide
    // if VF with less strict alignment is better with isolated operation with additional alignment requirements
    auto* lastOp = config.getOutputs().back();
    const auto tiles =
            requiresTemporaryBuffer(lastOp, tilingStrategy)
                    ? fillReductionTiles(lastOp, config.getVFOperations().getArrayRef(), strategy, dynAlignmentFunction)
                    : fillDividedTiles(lastOp, config.getVFOperations().getArrayRef(), strategy, outputShape,
                                       dynAlignmentFunction,
                                       /*enableSWOptimizationAlignment=*/false);
    if (mlir::failed(tiles)) {
        return mlir::failure();
    }

    return calculateTilingRegions(lastOp, tiles.value(), log, opStorage, config.getVFOperations(),
                                  enableOutputTileAdjustmentForSW);
}

// get a valid tiling strategy for VF block between the given range of tiling strategy
// it returns mlir::failure() if all tiling strategies in this range can't be supported by all operations or operations
// can't fit in CMX
// otherwise, return the valid strategy that is close to the lower or upper boundary according to closeToUpperLimit
// parameter
mlir::FailureOr<SmallVector<int64_t>> getValidTilingStrategyFromRange(
        VFConfig& config, ArrayRef<int64_t> lowerTilingStrategy, ArrayRef<int64_t> upperTilingStrategy,
        bool closeToUpperLimit, Dim tilingAxis, TilingOperationStorage::UPtr& opStorage,
        bool enableOutputTileAdjustmentForSW, Logger log) {
    SmallVector<int64_t> validTilingStrategy =
            closeToUpperLimit ? to_small_vector(upperTilingStrategy) : to_small_vector(lowerTilingStrategy);

    auto notBeyondBoundary = [](int64_t value, int64_t lowerLimit, int64_t upperLimit, bool closeToUpperLimit) {
        return closeToUpperLimit ? value >= lowerLimit : value <= upperLimit;
    };

    auto axisIncrement = getVFAxisIncrement(tilingAxis);
    VPUX_THROW_WHEN(axisIncrement == nullptr, "Cannot get functions to get values for axis {0}", tilingAxis);

    SmallVector<int64_t> dimValues;
    auto dimValue = validTilingStrategy[tilingAxis.ind()];
    const auto lowerDimLimit = lowerTilingStrategy[tilingAxis.ind()];
    const auto upperDimLimit = upperTilingStrategy[tilingAxis.ind()];

    while (notBeyondBoundary(dimValue, lowerDimLimit, upperDimLimit, closeToUpperLimit)) {
        auto currentDimValue = dimValue;
        dimValues.push_back(currentDimValue);

        if (closeToUpperLimit) {
            axisIncrement->decreasedValue(dimValue, lowerDimLimit);
        } else {
            axisIncrement->increasedValue(dimValue, upperDimLimit);
        }

        if (currentDimValue == dimValue) {
            break;
        }
    }

    // Probe a small number of candidates sequentially to avoid parallel_find overhead on common cases.
    constexpr size_t sequentialProbeCount = 4;
    const auto sequentialEnd = std::min(sequentialProbeCount, dimValues.size());
    auto getTilingStrategy = [&](size_t valueIdx) {
        auto tilingStrategyCandidate = validTilingStrategy;
        tilingStrategyCandidate[tilingAxis.ind()] = dimValues[valueIdx];
        return tilingStrategyCandidate;
    };

    for (auto valueIdx : irange(sequentialEnd)) {
        auto tilingStrategyCandidate = getTilingStrategy(valueIdx);

        auto curOpStorage = std::make_unique<TilingOperationStorage>();
        auto tilingRegions = calculateTilingRegions(config, tilingStrategyCandidate, log, curOpStorage,
                                                    enableOutputTileAdjustmentForSW);
        if (mlir::failed(tilingRegions)) {
            continue;
        }

        auto tilingStrategy = std::move(validTilingStrategy);
        tilingStrategy[tilingAxis.ind()] = dimValues[valueIdx];

        opStorage = std::move(curOpStorage);
        return tilingStrategy;
    }

    if (sequentialEnd == dimValues.size()) {
        return mlir::failure();
    }

    std::vector<TilingOperationStorage::UPtr> candidateOpStorages(dimValues.size() - sequentialEnd);
    auto ctx = config.getVFOperations().front()->getContext();
    auto result = vpux::parallel_find_index(ctx, dimValues.size() - sequentialEnd, [&](size_t valueIdx) {
        const auto dimValueIdx = valueIdx + sequentialEnd;
        auto tilingStrategyCandidate = getTilingStrategy(dimValueIdx);

        auto curOpStorage = std::make_unique<TilingOperationStorage>();
        auto tilingRegions = calculateTilingRegions(config, tilingStrategyCandidate, log, curOpStorage,
                                                    enableOutputTileAdjustmentForSW);
        if (mlir::failed(tilingRegions)) {
            return false;
        }
        candidateOpStorages[valueIdx] = std::move(curOpStorage);
        return true;
    });
    if (mlir::failed(result)) {
        // No valid strategy has been found
        return mlir::failure();
    }

    const auto storageIdx = result.value();
    const auto strategyIdx = storageIdx + sequentialEnd;
    auto tilingStrategy = std::move(validTilingStrategy);
    tilingStrategy[tilingAxis.ind()] = dimValues[strategyIdx];

    opStorage = std::move(candidateOpStorages[storageIdx]);
    VPUX_THROW_WHEN(opStorage == nullptr, "Expected tiling strategy to have cached storage");
    return tilingStrategy;
}

// get a maximal valid tiling strategy for VF block between the given range of tiling strategy
// it returns mlir::failure() if all tiling strategies in this range can't be supported by all operations or operations
// can't fit in CMX
mlir::FailureOr<SmallVector<int64_t>> getMaximalValidTilingStrategyFromRange(
        VFConfig& config, ArrayRef<int64_t> lowerTilingStrategy, ArrayRef<int64_t> upperTilingStrategy, Dim tilingAxis,
        TilingOperationStorage::UPtr& opStorage, bool enableOutputTileAdjustmentForSW, Logger log) {
    return getValidTilingStrategyFromRange(config, lowerTilingStrategy, upperTilingStrategy, true, tilingAxis,
                                           opStorage, enableOutputTileAdjustmentForSW, log);
}

// get a minimal valid tiling strategy for VF block between the given range of tiling strategy
// it returns mlir::failure() if all tiling strategies in this range can't be supported by all operations or operations
// can't fit in CMX
mlir::FailureOr<SmallVector<int64_t>> getMinimalValidTilingStrategyFromRange(
        VFConfig& config, ArrayRef<int64_t> lowerTilingStrategy, ArrayRef<int64_t> upperTilingStrategy, Dim tilingAxis,
        TilingOperationStorage::UPtr& opStorage, bool enableOutputTileAdjustmentForSW, Logger log) {
    return getValidTilingStrategyFromRange(config, lowerTilingStrategy, upperTilingStrategy, false, tilingAxis,
                                           opStorage, enableOutputTileAdjustmentForSW, log);
}

bool hasBeforeDDRUsers(mlir::Operation* prevOp, mlir::Operation* nextOp) {
    // check if previous operation has more than 1 users apart from nextOp
    // and all of them are in DDR
    auto uses = findUses(prevOp);
    if (uses.size() == 1) {
        return false;
    }

    const auto checkUser = [&](auto* use) {
        auto* user = use->getOwner();
        return user != nextOp && user->isBeforeInBlock(nextOp) && !v2::isCmxOperation(use->getOwner(), true);
    };

    return llvm::any_of(uses, checkUser);
}

namespace {
bool isDataTiledOnSameAxisWithMCStrategy(VPU::DistributedTensorType dataType, ArrayRef<int64_t> tiling) {
    if (dataType == nullptr) {
        return false;
    }
    auto mode = dataType.getDistribution().getMode().getValue();
    if (mode != VPU::DistributionMode::SEGMENTED && mode != VPU::DistributionMode::OVERLAPPED) {
        return false;
    }
    auto tilingScheme = parseIntArrayAttr<int64_t>(dataType.getDistribution().getNumTiles());
    VPUX_THROW_WHEN(tilingScheme.size() != tiling.size(), "Unmatched tiling scheme and tiling size");
    auto axis = getDistributedTilingAxis(tilingScheme);
    VPUX_THROW_UNLESS(checked_cast<size_t>(axis) < tilingScheme.size(), "Invalid tiling axis");
    return tiling[axis] != 1;
}
}  // namespace

bool hasOutputSpilledForDifferentDataSizeUses(mlir::Operation* op) {
    auto outElementSize = getBoundedShape(op->getResult(0)).totalSize();
    auto usedBySizeChangedViewOps = llvm::all_of(op->getUsers(), [&](auto user) {
        if (!isPureViewOp(user)) {
            return false;
        }
        auto elementSize = getBoundedShape(user->getResult(0)).totalSize();
        return outElementSize != elementSize;
    });
    return usedBySizeChangedViewOps;
}

bool outputTileAxisIsSameAsMultiClusterStrategy(mlir::Operation* op) {
    if (!isOpTiled(op)) {
        return false;
    }
    const auto tilingDim = parseIntArrayAttr<int64_t>(mlir::cast<mlir::ArrayAttr>(op->getAttr(vpux::tilingStrategy)));
    auto distributedType =
            mlir::dyn_cast_if_present<VPU::DistributedTensorType>(getDistributedOutputType(op, op->getResult(0)));
    return isDataTiledOnSameAxisWithMCStrategy(distributedType, tilingDim);
}

bool inputTileAxisIsSameAsMultiClusterStrategy(mlir::Operation* op, mlir::Value operand) {
    if (!isOpTiled(op)) {
        return false;
    }
    const auto tilingDim = parseIntArrayAttr<int64_t>(mlir::cast<mlir::ArrayAttr>(op->getAttr(vpux::tilingStrategy)));
    auto distributedType = mlir::dyn_cast_if_present<VPU::DistributedTensorType>(getDistributedInputType(op, operand));
    return isDataTiledOnSameAxisWithMCStrategy(distributedType, tilingDim);
}

bool isSpatialDim(Dim dim) {
    return dim.ind() >= static_cast<int32_t>(Dims4D::Act::numSpatialDims);
}

bool isMultiDimTilingPerformant(VFConfig& config, const VFSplit& currentVFSplit) {
    auto outputOp = config.getOutputs().back();
    auto isInplaceEltwise = [](mlir::Operation* op) {
        return mlir::isa<VPU::NCEOpInterface>(op) && op->hasTrait<VPU::EltwiseOp>() && op->getNumOperands() > 1 &&
               op->hasAttr(VPU::isInPlace);
    };
    auto hasInplaceEltwiseOutputWithViewOpInput =
            isInplaceEltwise(outputOp) && llvm::any_of(outputOp->getOperands(), [](mlir::Value operand) {
                return mlir::isa_and_present<VPU::TilingViewLikeOpInterface>(operand.getDefiningOp());
            });
    auto hasMultiDimTiling = currentVFSplit.size() > 1;
    auto inplaceEltwiseOpCount = llvm::count_if(config.getOperationsForTiling(), isInplaceEltwise);
    auto nceOpCount = llvm::count_if(config.getOperationsForTiling(), [](mlir::Operation* op) {
        return mlir::isa<VPU::NCEOpInterface>(op);
    });
    return hasMultiDimTiling || !hasInplaceEltwiseOutputWithViewOpInput ||
           inplaceEltwiseOpCount < ELTWISE_PERFORMANT_RATIO_FOR_MULTI_DIM_TILING * nceOpCount;
}

SmallVector<VFSplit> getSplitFromDimArr(DimArrRef dimsToCheck, DimArrRef allowedDims, VFConfig& config,
                                        bool enableMultiDimTiling) {
    SmallVector<VFSplit> splits;
    for (auto dim : dimsToCheck) {
        VFSplit singleSplit = {{dim, std::nullopt}};
        splits.emplace_back(singleSplit);
        for (auto otherDim : allowedDims) {
            if (enableMultiDimTiling && dim.ind() > otherDim.ind()) {
                const auto isSpatialTilingForOther = isSpatialDim(otherDim);
                auto outerDimLimit = getTilingLimit(otherDim, config, true);
                if (outerDimLimit > 1 || isSpatialTilingForOther) {
                    VFSplit doubleSplit = {{otherDim, outerDimLimit}, {dim, std::nullopt}};
                    splits.emplace_back(doubleSplit);
                }
            }
        }
    }
    return splits;
}

SmallVector<int64_t> restoreTilingBySplit(int64_t rank, const VFSplit& split) {
    SmallVector<int64_t> tilingStrategy(rank, 1);
    for (auto& [dim, dimValue] : split) {
        if (dimValue.has_value()) {
            tilingStrategy[dim.ind()] = dimValue.value();
        }
    }

    return tilingStrategy;
}

VFSplit getVFTilingSplit(ArrayRef<int64_t> tilingStrategy) {
    VFSplit vfSplit;

    for (auto value : tilingStrategy | indexed) {
        if (value.value() > 1) {
            vfSplit[Dim(value.index())] = value.value();
        }
    }

    return vfSplit;
}

std::optional<SmallVector<int64_t>> getVFTilingStrategy(VFConfig& config,
                                                        const TilingOperationStorage::UPtr& tilingInfo) {
    if (tilingInfo == nullptr || config.getOutputs().empty()) {
        return std::nullopt;
    }
    const auto& opTiling = tilingInfo->getRef(config.getOutputs().back(), 0);
    VPUX_THROW_UNLESS(opTiling.has_value(), "Can not find tiling info for op '{0}'",
                      config.getOutputs().back()->getLoc());
    const auto& opTilingValue = opTiling.value().get();
    const auto& tilingAxis = opTilingValue.second.axis;
    if (tilingAxis.empty()) {
        return std::nullopt;
    }
    const auto allEqualOne = llvm::all_of(tilingAxis, [](auto tilesPerDim) {
        return tilesPerDim == 1;
    });
    if (allEqualOne) {
        return std::nullopt;
    }

    return SmallVector<int64_t>(tilingAxis.raw());
}

std::optional<TwoDimTilingWithOneFusionDimInfo> getTwoDimTilingWithOneFusionDimInfo(
        VFConfig& config, const std::optional<SmallVector<int64_t>>& tilingStrategy) {
    if (!tilingStrategy.has_value()) {
        return std::nullopt;
    }

    const auto split = getVFTilingSplit(tilingStrategy.value());
    if (split.size() != 2) {
        return std::nullopt;
    }

    const auto numVFOps = config.getVFOperations().size();
    std::optional<Dim> fusionDim;
    std::optional<Dim> nonFusionDim;
    for (const auto& tiledDim : split) {
        if (buildOpDimMap(config, tiledDim.first).size() == numVFOps) {
            if (fusionDim.has_value()) {
                return std::nullopt;
            }
            fusionDim = tiledDim.first;
        } else {
            nonFusionDim = tiledDim.first;
        }
    }

    if (!fusionDim.has_value() || !nonFusionDim.has_value()) {
        return std::nullopt;
    }

    return TwoDimTilingWithOneFusionDimInfo{fusionDim.value(), nonFusionDim.value()};
}

namespace {

mlir::Value getBufferRoot(mlir::Value value) {
    // Pure views and in-place results do not allocate independent buffers. Use their source value as the key so
    // producer results, consumer operands, and aliases contribute one allocation to the slab working set.
    while (auto* definingOp = value.getDefiningOp()) {
        const auto isInplace = definingOp->getAttrOfType<mlir::BoolAttr>(isInPlace);
        if ((!VPU::isPureViewOp(definingOp) && (isInplace == nullptr || !isInplace.getValue())) ||
            definingOp->getNumOperands() == 0) {
            break;
        }
        value = definingOp->getOperand(0);
    }
    return value;
}

std::optional<bool> isOperandSharedInSlab(const TilingOperationStorage::UPtr& tilingInfo, mlir::Operation* operation,
                                          size_t operandIndex, const VFTileSlab& slab) {
    std::optional<TileInfo> referenceTile;
    for (const auto tileIndex : slab) {
        const auto& opTiling = tilingInfo->getRef(operation, tileIndex);
        if (!opTiling.has_value() || operandIndex >= opTiling->get().first.tiles.size()) {
            return std::nullopt;
        }
        const auto& operandTile = opTiling->get().first.tiles[operandIndex];
        if (!referenceTile.has_value()) {
            referenceTile = operandTile;
        } else if (referenceTile.value() != operandTile) {
            return false;
        }
    }
    return referenceTile.has_value();
}

std::optional<bool> isResultSharedInSlab(const TilingOperationStorage::UPtr& tilingInfo, mlir::Operation* operation,
                                         const VFTileSlab& slab) {
    std::optional<TileInfo> referenceTile;
    for (const auto tileIndex : slab) {
        const auto& opTiling = tilingInfo->getRef(operation, tileIndex);
        if (!opTiling.has_value()) {
            return std::nullopt;
        }
        const auto& resultTile = opTiling->get().second;
        if (!referenceTile.has_value()) {
            referenceTile = resultTile;
        } else if (referenceTile.value() != resultTile) {
            return false;
        }
    }
    return referenceTile.has_value();
}

struct BufferUsage {
    Byte size = Byte(0);
    bool shared = true;
    bool externalInput = false;
    bool externalOutput = false;
    bool memoryStepOutput = false;
};

bool isMemoryStepOutput(mlir::Value value, ArrayRef<mlir::Operation*> memoryOperations) {
    SmallVector<mlir::Value> valuesToCheck{value};
    llvm::DenseSet<mlir::Value> visitedValues;
    while (!valuesToCheck.empty()) {
        const auto currentValue = valuesToCheck.pop_back_val();
        if (!visitedValues.insert(currentValue).second) {
            continue;
        }
        for (auto* user : currentValue.getUsers()) {
            if (llvm::is_contained(memoryOperations, user)) {
                continue;
            }
            if (!VPU::isPureViewOp(user)) {
                return true;
            }
            valuesToCheck.append(user->getResults().begin(), user->getResults().end());
        }
    }
    return false;
}

}  // namespace

std::optional<SmallVector<VFTileSlab>> getVFTileSlabs(
        VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
        const TwoDimTilingWithOneFusionDimInfo& twoDimTilingWithOneFusionDim) {
    if (tilingInfo == nullptr || config.getOutputs().empty()) {
        return std::nullopt;
    }

    auto* outputOperation = config.getOutputs().back();
    const auto outputTilings = tilingInfo->getAll().find(outputOperation);
    if (outputTilings == tilingInfo->getAll().end()) {
        return std::nullopt;
    }

    std::map<int64_t, SmallVector<std::pair<int64_t, size_t>>> groupedTiles;
    for (const auto& [tileIndex, tiling] : outputTilings->second) {
        const auto& offsets = tiling.second.offsets;
        if (checked_cast<size_t>(twoDimTilingWithOneFusionDim.fusionDim.ind()) >= offsets.size() ||
            checked_cast<size_t>(twoDimTilingWithOneFusionDim.nonFusionDim.ind()) >= offsets.size()) {
            return std::nullopt;
        }
        groupedTiles[offsets[twoDimTilingWithOneFusionDim.fusionDim]].emplace_back(
                offsets[twoDimTilingWithOneFusionDim.nonFusionDim], tileIndex);
    }

    SmallVector<VFTileSlab> slabs;
    slabs.reserve(groupedTiles.size());
    for (auto& [_, tiles] : groupedTiles) {
        llvm::sort(tiles);
        VFTileSlab slab;
        slab.reserve(tiles.size());
        llvm::transform(tiles, std::back_inserter(slab), [](const auto& tile) {
            return tile.second;
        });
        slabs.push_back(std::move(slab));
    }
    return slabs;
}

std::optional<VFTileSlab> getVFTileMemorySlab(VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
                                              ArrayRef<int64_t> tilingStrategy) {
    if (tilingInfo == nullptr || config.getOutputs().empty()) {
        return std::nullopt;
    }

    constexpr size_t tileIndex = 0;
    const auto optionalTilingStrategy = SmallVector<int64_t>(tilingStrategy.begin(), tilingStrategy.end());
    const auto twoDimTilingWithOneFusionDim = getTwoDimTilingWithOneFusionDimInfo(config, optionalTilingStrategy);
    if (!twoDimTilingWithOneFusionDim.has_value()) {
        return std::nullopt;
    }
    auto* outputOperation = config.getOutputs().back();
    const auto outputTilings = tilingInfo->getAll().find(outputOperation);
    if (outputTilings == tilingInfo->getAll().end()) {
        return std::nullopt;
    }
    const auto referenceTile = tilingInfo->getRef(outputOperation, tileIndex);
    const auto fusionDim = twoDimTilingWithOneFusionDim->fusionDim;
    const auto nonFusionDim = twoDimTilingWithOneFusionDim->nonFusionDim;
    const auto hasValidOffsets = [&](const TileInfo& tile) {
        return checked_cast<size_t>(fusionDim.ind()) < tile.offsets.size() &&
               checked_cast<size_t>(nonFusionDim.ind()) < tile.offsets.size();
    };
    if (!referenceTile.has_value() || !hasValidOffsets(referenceTile->get().second)) {
        return std::nullopt;
    }
    const auto fusionOffset = referenceTile->get().second.offsets[fusionDim];
    SmallVector<std::pair<int64_t, size_t>> tiles;
    for (const auto& [index, tiling] : outputTilings->second) {
        if (!hasValidOffsets(tiling.second)) {
            return std::nullopt;
        }
        if (tiling.second.offsets[fusionDim] == fusionOffset) {
            tiles.emplace_back(tiling.second.offsets[nonFusionDim], index);
        }
    }
    llvm::sort(tiles);
    VFTileSlab slab;
    slab.reserve(tiles.size());
    llvm::transform(tiles, std::back_inserter(slab), [](const auto& tile) {
        return tile.second;
    });
    return slab;
}

SmallVector<mlir::Operation*> getVFTileMemoryOperations(VFConfig& config) {
    return config.getOperationsForMemoryCalculation();
}

std::optional<VFTileBufferUsage> getVFTileBufferUsage(VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
                                                      const VFTileSlab& slab, size_t tileIndex,
                                                      ArrayRef<mlir::Operation*> operations) {
    if (tilingInfo == nullptr || slab.empty()) {
        return std::nullopt;
    }

    llvm::DenseMap<mlir::Value, BufferUsage> buffers;
    const auto addBuffer = [&](mlir::Value value, Byte size, bool shared, bool externalInput, bool externalOutput,
                               bool memoryStepOutput) {
        const auto root = getBufferRoot(value);
        auto [iterator, inserted] =
                buffers.try_emplace(root, BufferUsage{size, shared, externalInput, externalOutput, memoryStepOutput});
        if (inserted) {
            return;
        }
        auto& usage = iterator->second;
        usage.size = std::max(usage.size, size);
        usage.shared = usage.shared && shared;
        usage.externalInput = usage.externalInput || externalInput;
        usage.externalOutput = usage.externalOutput || externalOutput;
        usage.memoryStepOutput = usage.memoryStepOutput || memoryStepOutput;
    };

    for (auto* operation : operations) {
        // Pure view operations alias their source and do not reserve an independent CMX allocation.
        if (VPU::isPureViewOp(operation)) {
            continue;
        }
        const auto opTiling = tilingInfo->getRef(operation, tileIndex);
        if (!opTiling.has_value()) {
            return std::nullopt;
        }
        const auto& opTilingValue = opTiling->get();
        const auto& tiledTypes = config.getOperationTypes(operation, opTilingValue.second, opTilingValue.first.tiles);
        const auto outputCount = operation->getNumResults();
        VPUX_THROW_WHEN(tiledTypes.size() < outputCount, "Missing result types for operation {0}", *operation);
        // NCE tile types omit auxiliary operands such as the weights table.
        const auto inputCount = tiledTypes.size() - outputCount;
        VPUX_THROW_WHEN(inputCount > operation->getNumOperands() || inputCount > opTilingValue.first.tiles.size(),
                        "Incompatible tile types for operation {0}", *operation);

        const auto isOutputOperation = llvm::is_contained(config.getOutputs(), operation);
        for (const auto operandIndex : irange(inputCount)) {
            const auto isShared = isOperandSharedInSlab(tilingInfo, operation, operandIndex, slab);
            if (!isShared.has_value()) {
                return std::nullopt;
            }
            const auto root = getBufferRoot(operation->getOperand(operandIndex));
            const auto isExternalInput =
                    root.getDefiningOp() == nullptr || !config.getVFOperations().contains(root.getDefiningOp());

            addBuffer(operation->getOperand(operandIndex), tiledTypes[operandIndex].getTotalAllocSize(),
                      isShared.value(), isExternalInput, false, false);
        }

        const auto resultShared = isResultSharedInSlab(tilingInfo, operation, slab);
        if (!resultShared.has_value()) {
            return std::nullopt;
        }
        for (const auto [resultIndex, result] : llvm::enumerate(operation->getResults())) {
            const auto isStepOutput = isMemoryStepOutput(result, operations);
            addBuffer(result, tiledTypes[inputCount + resultIndex].getTotalAllocSize(), resultShared.value(), false,
                      isOutputOperation, isStepOutput);
        }
    }

    VFTileBufferUsage result;
    for (const auto& [_, usage] : buffers) {
        if (usage.memoryStepOutput) {
            result.memoryStepOutputSize += usage.size;
        }
        // A buffer is slab-shared only when every aliased occurrence has identical tiling across the slab.
        // Otherwise it belongs to the per-iteration set used by the pipelining scenarios.
        if (usage.shared) {
            result.sharedSize += usage.size;
            if (!usage.externalInput && !usage.externalOutput && !usage.memoryStepOutput) {
                result.sharedIntermediateSize += usage.size;
            }
            continue;
        }
        result.nonSharedSize += usage.size;
        if (usage.externalInput) {
            result.externalInputSize += usage.size;
        }
        if (usage.externalOutput) {
            result.externalOutputSize += usage.size;
        }
        if (usage.externalInput || usage.externalOutput) {
            result.externalInputOutputSize += usage.size;
        }
    }
    return result;
}

std::optional<VFTileBufferUsage> getVFSlabPrefetchIO(VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
                                                     ArrayRef<mlir::Operation*> operations) {
    if (tilingInfo == nullptr) {
        return std::nullopt;
    }
    llvm::DenseMap<mlir::Value, Byte> inputs;
    llvm::DenseMap<mlir::Value, Byte> outputs;
    const auto isShared = [](const TileInfo& tile) {
        return llvm::count_if(tile.axis, [](int64_t tiles) {
                   return tiles > 1;
               }) <= 1;
    };
    for (auto* operation : operations) {
        if (VPU::isPureViewOp(operation)) {
            continue;
        }
        const auto tiling = tilingInfo->getRef(operation, 0);
        if (!tiling.has_value()) {
            return std::nullopt;
        }
        const auto& tile = tiling->get();
        const auto& types = config.getOperationTypes(operation, tile.second, tile.first.tiles);
        const auto outputCount = operation->getNumResults();
        if (types.size() < outputCount) {
            return std::nullopt;
        }
        const auto inputCount = types.size() - outputCount;
        if (inputCount > operation->getNumOperands() || inputCount > tile.first.tiles.size()) {
            return std::nullopt;
        }
        for (const auto index : irange(inputCount)) {
            auto operand = operation->getOperand(index);
            if (getVFBlockArgument(operand) != nullptr && !isShared(tile.first.tiles[index])) {
                auto& size = inputs.try_emplace(getBufferRoot(operand), Byte(0)).first->second;
                size = std::max(size, types[index].getTotalAllocSize());
            }
        }
        if (llvm::is_contained(config.getOutputs(), operation) && !isShared(tile.second)) {
            for (const auto index : irange(outputCount)) {
                auto& size = outputs.try_emplace(getBufferRoot(operation->getResult(index)), Byte(0)).first->second;
                size = std::max(size, types[inputCount + index].getTotalAllocSize());
            }
        }
    }
    VFTileBufferUsage usage;
    for (const auto& [_, size] : inputs) {
        usage.externalInputSize += size;
    }
    for (const auto& [_, size] : outputs) {
        usage.externalOutputSize += size;
    }
    return usage;
}

std::optional<Byte> getVFOperationSharedSize(VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
                                             const VFTileSlab& slab, size_t tileIndex, mlir::Operation* operation) {
    const SmallVector<mlir::Operation*> operationList{operation};
    const auto usage = getVFTileBufferUsage(config, tilingInfo, slab, tileIndex, operationList);
    if (!usage.has_value()) {
        return std::nullopt;
    }
    return usage->sharedSize;
}

int64_t getVFTilesLen(const VFSplit& vfSplit) {
    SmallVector<int64_t> splitValues;
    splitValues.reserve(vfSplit.size());
    llvm::transform(vfSplit, std::back_inserter(splitValues), [](auto& kv) {
        return kv.second.value_or(1);
    });

    return std::accumulate(splitValues.begin(), splitValues.end(), 1, std::multiplies<int64_t>());
}

// return the cube root of the max tile
std::optional<int64_t> getCbrtMaxTileCandidate(int64_t minTile, int64_t maxTile) {
    auto cbrtMaxTile = static_cast<int64_t>(std::floor(std::cbrt(maxTile)));
    if (cbrtMaxTile > minTile) {
        return cbrtMaxTile;
    }
    return std::nullopt;
}

bool isOperandSharedWeightsForTiling(mlir::Operation* op, mlir::Value operand, const TileInfo& tileInfo) {
    auto nceOp = mlir::dyn_cast<VPU::NCEOpInterface>(op);
    if (nceOp == nullptr || operand != nceOp.getWeightsOperand()) {
        return false;
    }

    // Sparse weights are duplicated for each tile, referring to the OptimizeParallelCopies pass
    if (mlir::isa<VPU::SparseTensorType>(operand.getType())) {
        return false;
    }

    if (getShape(operand) == tileInfo.shape) {
        return true;
    }
    auto tileAxis = tileInfo.axis;
    if (tileAxis.size() == DimsGroups5D::Filter::numDims) {
        tileAxis[DimsGroups5D::Filter::OC] = 1;
        tileAxis[DimsGroups5D::Filter::G] = 1;
    } else {
        tileAxis[Dims4D::Filter::OC] = 1;
    }

    const auto tileOnSpatialDim = llvm::any_of(tileAxis, [](auto dimSize) {
        return dimSize > 1;
    });
    return tileOnSpatialDim;
}

namespace {
vpux::profiling::TaskInfo makeTaskInfo(const vpux::VPU::TimelineInterval& interval, vpux::Logger log) {
    vpux::profiling::TaskInfo taskInfo = {};
    switch (interval._mExecutor) {
    case vpux::config::ExecutorKind::DMA_NN:
        taskInfo.exec_type = vpux::profiling::TaskInfo::ExecType::DMA;
        break;
    case vpux::config::ExecutorKind::DPU:
        taskInfo.exec_type = vpux::profiling::TaskInfo::ExecType::DPU;
        taskInfo.isSubtask = false;
        break;
    case vpux::config::ExecutorKind::SHAVE_ACT:
        taskInfo.exec_type = vpux::profiling::TaskInfo::ExecType::SW;
        taskInfo.clusterId = 0;
        break;
    default:
        log.warning("Not supported executor type - '{0}'", interval._mExecutor);
        taskInfo.exec_type = vpux::profiling::TaskInfo::ExecType::NONE;
        break;
    }

    taskInfo.name = llvm::formatv("{0}/{1}", vpux::stringifyPrimaryLocation(interval._mLoc), interval._mIndex);
    taskInfo.layer_type = vpux::getLayerTypeFromLocation(interval._mLoc);
    taskInfo.start_time_ns = interval._mBegin;
    taskInfo.duration_ns = interval._mEnd - interval._mBegin;
    return taskInfo;
}
}  // namespace

void printVFSchedulingTrace(mlir::func::FuncOp funcOp, const std::unique_ptr<VPU::LayerVPUNNCost>& costFunction,
                            Logger log) {
    auto moduleOp = funcOp->getParentOfType<mlir::ModuleOp>();
    auto tileOp = config::getTileExecutor(moduleOp);
    VPUX_THROW_WHEN(tileOp == nullptr, "Cannot get tile executor");
    auto freqInMHz = tileOp.getProcessorFrequency().getValueAsDouble();

    auto vfOps = funcOp.getOps<VPU::VerticalFusionOp>() | filtered([](auto vfOp) {
                     return vfOp.getScenario().has_value();
                 });
    VFSchedulingFactory vfFactory(true);
    for (auto item : vfOps | indexed) {
        auto vfOp = item.value();
        auto idx = item.index();
        auto fileName = llvm::formatv("scheduling_trace_vf_{0}.json", idx);
        log.trace("Dumping scheduling trace for VF {0} to file {1}", vfOp->getLoc(), fileName);

        VFCacheAnalysis cache(vfOp.getOperation());
        VFConfig config(vfOp, cache);
        auto type = vfOp.getScenario().value();
        auto tilingDims = parseIntArrayAttr<int64_t>(vfOp.getTilingStrategy());
        auto tileLen = std::accumulate(tilingDims.begin(), tilingDims.end(), 1, std::multiplies<int64_t>());
        auto vfScheduling = std::dynamic_pointer_cast<VPU::VF::v2::VFScheduling>(vfFactory.createVFScenario(type, log));
        VPUX_THROW_WHEN(vfScheduling == nullptr, "Cannot create VF scheduling for scenario '{0}'", type);

        auto vfTilingStorage = std::make_unique<TilingOperationStorage>();
        auto tilingStorage = calculateTilingRegions(config, tilingDims, log, vfTilingStorage);
        VPUX_THROW_WHEN(mlir::failed(tilingStorage), "Cannot get tiling regions for {0} and {1} tiles", vfOp->getLoc(),
                        tilingDims);

        auto timeIntervals =
                getVFTimeIntervals(*vfScheduling, config, tileLen, vfTilingStorage, costFunction, log, true);
        std::vector<profiling::TaskInfo> taskInfos;
        taskInfos.reserve(timeIntervals.size());
        llvm::transform(timeIntervals, std::back_inserter(taskInfos), [&](auto& interval) {
            return makeTaskInfo(interval, log);
        });

        auto layers = getLayerInfo(taskInfos);
        std::ofstream outStream(fileName.str());
        VPUX_THROW_UNLESS(outStream.good(), "File for schedule traces not created correctly");
        printProfilingAsTraceEvent(taskInfos, layers, /*dpuFreq=*/{freqInMHz, profiling::FreqStatus::SIM}, outStream,
                                   log);
    }
}

std::optional<Dim> getVFOptimizedDim(const VFSplit& vfSplit) {
    auto dim = llvm::find_if(vfSplit, [](const auto& kv) {
        return !kv.second.has_value();
    });

    if (dim == vfSplit.end()) {
        return std::nullopt;
    }

    return dim->first;
}

bool cmxSizeExceedForEltwiseOpWithSwOpUser(VFConfig& currentConfig, ArrayRef<mlir::OpResult> parentResults,
                                           Logger log) {
    /*
        Check the pattern below:
                         ParentVF0
                           /   \
                 EltwiseOp    SiblingOp
                     |
                   SWOp
                     |
    The execution order of EltWiseOp, SiblingOp and SWOp will be EltwiseOp -> SwOp -> SiblingOp, in which SiblingOp is
    expected to be overlapped with SwOp, but if may result in dynamic spilling when the cmx size of EltwiseOp and SWOp
    is greater than the available CMX Size.
    */
    auto currentVFOp = currentConfig.getSubgraph();
    auto uses = findUses(currentVFOp);
    if (uses.size() != 1) {
        return false;
    }
    auto userVFOp = mlir::dyn_cast_if_present<VPU::VerticalFusionOp>((*uses.begin())->getOwner());
    if (userVFOp == nullptr) {
        return false;
    }
    VFCacheAnalysis cache(userVFOp.getOperation());
    VFConfig userConfig(userVFOp, cache, true);
    auto swOpUser = mlir::dyn_cast_if_present<VPU::SWOpInterface>(userConfig.getOperationsForTiling().front());
    if (swOpUser == nullptr) {
        return false;
    }
    auto parentHasMultiUses = llvm::any_of(parentResults, [&](auto parentResult) {
        if (parentResult == nullptr || parentResult.getOwner() == nullptr) {
            return false;
        }

        auto parentUses = findUses(parentResult.getOwner());
        auto otherUserCount = llvm::count_if(parentUses, [&](auto* use) {
            auto userOp = use->getOwner();
            return userOp != nullptr && userOp != currentVFOp && VF::v2::isCmxOperation(userOp, false);
        });
        return otherUserCount > 0;
    });
    if (!parentHasMultiUses) {
        return false;
    }

    const auto currentTiling = parseIntArrayAttr<int64_t>(currentVFOp.getTilingStrategy());
    const auto userTiling = parseIntArrayAttr<int64_t>(userVFOp.getTilingStrategy());
    auto hasTiling = [&](const auto& tiling) {
        return llvm::any_of(tiling, [](auto i) {
            return i != 1;
        });
    };
    if (hasTiling(currentTiling) || hasTiling(userTiling)) {
        // Skipp this complex scenario
        return false;
    }

    auto eltwiseOp = currentConfig.getOperationsForTiling().front();
    auto getUsedSize = [&](mlir::Operation* operation) {
        auto usedSize = vpux::VPU::getRequiredCMX(operation, TileInfo(getShape(operation->getResult(0))), log);
        return usedSize;
    };
    auto strategy = vpux::VPU::getMultiClusterStrategyFromOp(eltwiseOp);
    auto types = vpux::VPU::getTileTypes(eltwiseOp, TileInfo(getShape(eltwiseOp->getResult(0))), strategy);
    auto sharedInputSize = types.front().getTotalAllocSize();
    auto totalAvailableCMXSize = getTotalCMXVFPipelineFragmentationAwareSize(currentVFOp);
    // Caculate the required size for the eltwise op and swOp user
    auto usedSize = getUsedSize(swOpUser) + sharedInputSize;
    return usedSize > totalAvailableCMXSize;
}

mlir::BlockArgument getVFBlockArgument(mlir::Value operand) {
    if (operand == nullptr) {
        return nullptr;
    }
    if (auto blockArg = mlir::dyn_cast<mlir::BlockArgument>(operand)) {
        return blockArg;
    }
    auto definingOp = operand.getDefiningOp();
    while (definingOp != nullptr && VPU::isPureViewOp(definingOp)) {
        if (auto blockArg = mlir::dyn_cast<mlir::BlockArgument>(definingOp->getOperand(0))) {
            return blockArg;
        }
        definingOp = definingOp->getOperand(0).getDefiningOp();
    }
    return nullptr;
}

bool supportMultiClusterStrategyAdjustmentInVF(mlir::Operation* op) {
    if (op->getNumResults() != 1) {
        return false;
    }

    if (auto nceOp = mlir::dyn_cast_if_present<VPU::NCEOpInterface>(op)) {
        // Cost model is not accurate for SEP ops, disable the adjustment for now
        if (mlir::isa<VPU::SparseTensorType>(op->getOperand(0).getType())) {
            return false;
        }
        auto maybeEngine = nceOp.getMpeEngine();
        // Also disable for DCIM
        if (maybeEngine.has_value()) {
            if (auto engine60xx = mlir::dyn_cast_if_present<VPU::MPEEngine60XXAttr>(maybeEngine.value())) {
                return engine60xx.getMode().getValue() != VPU::MPEEngine60XXMode::DCIM;
            }
        }
    }
    return true;
}

std::optional<std::pair<mlir::Operation*, int64_t>> findFirstNonViewUser(mlir::Operation* operation) {
    while (operation != nullptr && !operation->use_empty()) {
        const auto use = operation->use_begin();
        auto user = use->getOwner();
        if (mlir::isa<VPU::TilingViewLikeOpInterface>(user)) {
            operation = user;
        } else {
            return std::make_pair(user, use->getOperandNumber());
        }
    }
    return std::nullopt;
}

namespace {
// The output tile of the operation in VF keeps the number of tiles of the operation itself, e.g. axis [1, 4, 1, 1]
// of DynamicDequantize tiled over C in VF with tiling [1, 4, 16, 1]. The tiling is the same for all VF tiles.
bool isTiledOverSubsetOfVFDims(mlir::Operation* operation, const TilingOperationStorage::UPtr& tilingInfo,
                               size_t tilesNumber) {
    auto opTiling = tilingInfo->getRef(operation, 0);
    if (!opTiling.has_value()) {
        return false;
    }
    return checked_cast<size_t>(getIterationTile(operation, opTiling.value().get()).axis.totalSize()) < tilesNumber;
}
}  // namespace

SmallVector<SmallVector<bool>> getRepeatedTilesMask(ArrayRef<mlir::Operation*> operations,
                                                    const TilingOperationStorage::UPtr& tilingInfo,
                                                    size_t tilesNumber) {
    SmallVector<SmallVector<bool>> repeatedTiles(operations.size(), SmallVector<bool>(tilesNumber, false));
    if (tilingInfo == nullptr) {
        return repeatedTiles;
    }
    for (auto opIdx : irange(operations.size())) {
        if (!isTiledOverSubsetOfVFDims(operations[opIdx], tilingInfo, tilesNumber)) {
            continue;
        }
        std::set<std::pair<Shape, Shape>> producedTiles;
        for (auto tileIdx : irange(tilesNumber)) {
            auto opTiling = tilingInfo->getRef(operations[opIdx], tileIdx);
            if (!opTiling.has_value()) {
                continue;
            }
            const auto& iterationTile = getIterationTile(operations[opIdx], opTiling.value().get());
            repeatedTiles[opIdx][tileIdx] = !producedTiles.emplace(iterationTile.offsets, iterationTile.shape).second;
        }
    }
    return repeatedTiles;
}

bool hasRepeatedTiles(ArrayRef<mlir::Operation*> operations, const TilingOperationStorage::UPtr& tilingInfo,
                      size_t tilesNumber) {
    if (tilingInfo == nullptr) {
        return false;
    }
    return llvm::any_of(operations, [&](mlir::Operation* operation) {
        return isTiledOverSubsetOfVFDims(operation, tilingInfo, tilesNumber);
    });
}

mlir::Operation* getVFComputeProducer(mlir::Value value, VFConfig& config) {
    const auto& vfOperations = config.getVFOperations();
    auto* producer = value.getDefiningOp();
    while (producer != nullptr && vfOperations.contains(producer) &&
           mlir::isa<VPU::TilingViewLikeOpInterface>(producer)) {
        producer = producer->getOperand(0).getDefiningOp();
    }
    return producer != nullptr && vfOperations.contains(producer) ? producer : nullptr;
}

SmallVector<mlir::Operation*> getChainMajorOrder(ArrayRef<mlir::Operation*> operations,
                                                 ArrayRef<mlir::Operation*> outputs) {
    llvm::SmallPtrSet<mlir::Operation*, 32> vfOperations(operations.begin(), operations.end());
    llvm::SmallPtrSet<mlir::Operation*, 32> visited;
    SmallVector<mlir::Operation*> order;
    order.reserve(operations.size());

    const auto visit = [&](mlir::Operation* root) {
        if (!visited.insert(root).second) {
            return;
        }
        SmallVector<std::pair<mlir::Operation*, unsigned>> stack;
        stack.push_back({root, 0});
        while (!stack.empty()) {
            auto* operation = stack.back().first;
            const auto operandIdx = stack.back().second;
            if (operandIdx < operation->getNumOperands()) {
                ++stack.back().second;
                auto* producer = operation->getOperand(operandIdx).getDefiningOp();
                if (producer != nullptr && vfOperations.contains(producer) && visited.insert(producer).second) {
                    stack.push_back({producer, 0});
                }
                continue;
            }
            order.push_back(operation);
            stack.pop_back();
        }
    };

    for (auto* output : outputs) {
        visit(output);
    }
    for (auto* operation : operations) {
        visit(operation);
    }
    return order;
}
}  // namespace vpux::VPU::VF::v2
