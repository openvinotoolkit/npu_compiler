//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/strategy_manager/subgraph_optimizer.hpp"
#include "vpux/compiler/dialect/VPU/IR/attributes.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/data_movement.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/internal.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/shape_manipulation.hpp"
#include "vpux/compiler/dialect/VPU/utils/const_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/cost_model/cost_model.hpp"
#include "vpux/compiler/dialect/VPU/utils/cost_model/layer_vpunn_cost.hpp"
#include "vpux/compiler/dialect/VPU/utils/distributed_tensor_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/generate_tiling.hpp"
#include "vpux/compiler/dialect/VPU/utils/tile_utils.hpp"
#include "vpux/compiler/dialect/config/IR/resources.hpp"
#include "vpux/compiler/dialect/config/IR/utils.hpp"
#include "vpux/utils/core/scope_exit.hpp"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/TypeSwitch.h>
#include <climits>
#include "mlir/IR/Iterators.h"

using namespace vpux;
using namespace VPU;

namespace {

// HKSwitch keeps a full output copy in every cluster; above this CMX share the long-lived buffer causes heavy spilling
constexpr double HK_SWITCH_MAX_OUTPUT_CMX_RATIO = 0.6;

bool hasLargeMulticastedOutputWithMultipleUsers(VPU::ClusteredOpInterface op) {
    auto output = op->getResult(0);
    // Don't consider outputs that are only used by a single consumer
    if (llvm::all_equal(output.getUsers())) {
        return false;
    }
    const auto outputSize = mlir::cast<vpux::NDTypeInterface>(output.getType()).getTotalAllocSize();
    const auto cmxSize = VPU::getTotalCMXSize(op.getOperation());
    return static_cast<double>(outputSize.count()) >
           HK_SWITCH_MAX_OUTPUT_CMX_RATIO * static_cast<double>(cmxSize.count());
}

bool hasUnalignedHKSwitchClusterOffset(VPU::ClusteredOpInterface clusteredOp, int64_t numClusters) {
    if (clusteredOp->getNumResults() == 0) {
        return false;
    }
    const auto output = clusteredOp->getResult(0);
    const auto outputType = mlir::cast<vpux::NDTypeInterface>(output.getType());
    const auto order = outputType.getDimsOrder();
    if (order != DimsOrder::NWCH || order.numDims() == 0 || order.dimAt(order.numDims() - 1) != Dims4D::Act::H) {
        return false;
    }

    const auto distTypeIf = VPU::getDistributedOutputTypeFromOp(clusteredOp, outputType, numClusters,
                                                                VPU::MultiClusterStrategy::HKSwitch);
    const auto distType = mlir::dyn_cast_or_null<VPU::DistributedTensorType>(distTypeIf);
    if (distType == nullptr) {
        return false;
    }

    const auto offsets = distType.getPerClusterComputeShapeOffsets();
    const auto strides = outputType.getStrides();
    constexpr int64_t kAlignBits = 16 * CHAR_BIT;

    for (const auto& offset : offsets) {
        int64_t bitOffset = 0;
        for (size_t axis = 0; axis < offset.size(); ++axis) {
            const auto dim = Dim(axis);
            bitOffset += offset[dim] * strides[dim].count();
        }
        if ((bitOffset % kAlignBits) != 0) {
            return true;
        }
    }
    return false;
}

// Cost calculations read strategies from IR, so temporarily copy the map's strategies to the operations.
// Save only attributes that change, then restore them when this scope ends. The map stays unchanged.
// Make permanent strategy changes after this scope ends, otherwise restoration could undo them.
class RollbackStrategyScope final {
public:
    explicit RollbackStrategyScope(const std::map<VPU::ClusteredOpInterface, VPU::MultiClusterStrategy>& strategies) {
        _saved.reserve(strategies.size());
        // If construction fails partway through, undo the changes already made; the destructor will not run.
        auto restoreOnFailure = llvm::scope_exit([&] {
            restore();
        });
        for (const auto& [op, strategy] : strategies) {
            auto clusteredOp = op;
            if (clusteredOp.getMultiClusterStrategy() == strategy) {
                continue;
            }
            _saved.emplace_back(op, op->getAttr(VPU::multiClusterStrategy));
            clusteredOp.setMultiClusterStrategy(strategy);
        }
        // Construction succeeded. Leave the temporary strategies in place; the destructor will restore them.
        restoreOnFailure.release();
    }

    ~RollbackStrategyScope() {
        restore();
    }

    RollbackStrategyScope(const RollbackStrategyScope&) = delete;
    RollbackStrategyScope& operator=(const RollbackStrategyScope&) = delete;

private:
    void restore() {
        // Each operation appears only once in the map, so attributes can be restored in any order.
        for (const auto& [op, previous] : _saved) {
            if (previous != nullptr) {
                op->setAttr(VPU::multiClusterStrategy, previous);
            } else {
                // No attribute existed before this scope.
                op->removeAttr(VPU::multiClusterStrategy);
            }
        }
    }

    SmallVector<std::pair<VPU::ClusteredOpInterface, mlir::Attribute>> _saved;
};

}  // namespace

SubgraphOptimizer::SubgraphOptimizer(mlir::func::FuncOp func, bool enablePrefetchTiling,
                                     SiblingOpsAnalysis& siblingsOpsAnalysis,
                                     std::shared_ptr<VPUNN::VPULayerCostModel> layerCostModelPtr, Logger log)
        : _func(func),
          _log(log),
          _layerCostModel(
                  LayerCostModel(func, enablePrefetchTiling, siblingsOpsAnalysis, std::move(layerCostModelPtr), log)),
          _siblingsOpsAnalysis(siblingsOpsAnalysis) {
}

VPU::MultiClusterStrategy SubgraphOptimizer::getRollbackStrategy(VPU::ClusteredOpInterface clusteredOp) {
    auto it = layersWithRollbackStrategy.find(clusteredOp);
    if (it != layersWithRollbackStrategy.end()) {
        return it->second;
    }

    return _layerCostModel.getMultiClusterStrategyValue(clusteredOp);
}

bool SubgraphOptimizer::isStrategySOKLike(VPU::ClusteredOpInterface op) {
    auto strategy = getRollbackStrategy(op);

    return strategy == VPU::MultiClusterStrategy::SplitOverKernel ||
           strategy == VPU::MultiClusterStrategy::Clustering || strategy == VPU::MultiClusterStrategy::HKSwitch;
}

bool SubgraphOptimizer::isStrategySOHLike(VPU::ClusteredOpInterface op) {
    auto strategy = getRollbackStrategy(op);

    return strategy == VPU::MultiClusterStrategy::SplitOverHeight ||
           strategy == VPU::MultiClusterStrategy::SplitOverHeightOverlapped;
}

bool SubgraphOptimizer::isValidStrategy(VPU::ClusteredOpInterface clusteredOp, VPU::MultiClusterStrategy strategy) {
    auto moduleOp = clusteredOp->getParentOfType<mlir::ModuleOp>();
    auto tileOp = config::getTileExecutor(moduleOp);
    const auto numTiles = tileOp.getCount();

    if (!clusteredOp.checkStrategyCompatibility(strategy, numTiles)) {
        return false;
    }

    auto isCompatibleStrategy = [&](VPU::ClusteredOpInterface op, VPU::MultiClusterStrategy targetStrategy) {
        const auto isCompressConv = mlir::isa<vpux::VPU::NCECompressConvolutionOp>(clusteredOp);
        auto isCompatible = false;
        switch (targetStrategy) {
        case MultiClusterStrategy::SplitOverHeightOverlapped:
            isCompatible = (isCompressConv || mlir::isa<vpux::VPU::NCEPermuteOp>(clusteredOp)) &&
                           op.isOperationSplitOverHeightCompatible(/*vpux::TileInfo=*/vpux::TileInfo(ShapeRef()));
            break;
        case MultiClusterStrategy::SplitOverHeight:
            isCompatible = !isCompressConv &&
                           op.isOperationSplitOverHeightCompatible(/*vpux::TileInfo=*/vpux::TileInfo(ShapeRef()));
            break;
        case MultiClusterStrategy::SplitOverKernel:
            isCompatible = op.isOperationSplitOverKernelCompatible(/*outputShape=*/ShapeRef(), /*offset=*/ShapeRef(),
                                                                   /*axis=*/ShapeRef());
            break;
        case MultiClusterStrategy::HKSwitch: {
            isCompatible = op.isOperationSplitOverHeightCompatible(/*vpux::TileInfo=*/vpux::TileInfo(ShapeRef())) &&
                           op.doesLayerFitIntoCMX(MultiClusterStrategy::HKSwitch, _siblingsOpsAnalysis, Byte(0));
            if (isCompatible && hasUnalignedHKSwitchClusterOffset(op, numTiles)) {
                _log.debug("[Subgraph Optimizer] Skip HKSwitch for {0}: NWCH output has "
                           "non-16B-aligned per-cluster offset",
                           op->getLoc());
                isCompatible = false;
            }
            if (isCompatible && hasLargeMulticastedOutputWithMultipleUsers(op)) {
                _log.trace("[Subgraph Optimizer] Skip HKSwitch for {0}: large multicasted output with multiple users",
                           op->getLoc());
                isCompatible = false;
            }
            break;
        }
        case MultiClusterStrategy::Clustering:
            isCompatible = true;
            break;
        default:
            VPUX_THROW("Unsupported strategy {0} for check nce op compatibility", targetStrategy);
        }
        return isCompatible;
    };

    return isCompatibleStrategy(clusteredOp, strategy);
}

double SubgraphOptimizer::getCandidateCost(VPU::ClusteredOpInterface op, VPU::MultiClusterStrategy strategy) {
    // Temporarily store the strategy being tested so the map and IR use the same value.
    const auto insertion = layersWithRollbackStrategy.try_emplace(op, strategy);
    const auto entry = insertion.first;
    const auto inserted = insertion.second;
    const auto previousStrategy = entry->second;
    // On exit, remove a newly added entry or restore the previously selected strategy.
    VPUX_SCOPE_EXIT {
        if (inserted) {
            static_cast<void>(layersWithRollbackStrategy.erase(entry));
        } else {
            entry->second = previousStrategy;
        }
    };
    entry->second = strategy;
    // Apply the map's strategies to IR. This guard restores IR first; the guard above restores the map next.
    RollbackStrategyScope rollbackScope(layersWithRollbackStrategy);
    if (!isValidStrategy(op, strategy)) {
        return _layerCostModel.COST_MAX;
    }
    const auto computeCost = _layerCostModel.getLayerCost(op, strategy);
    const auto spillingCost = getInputSpillingCostToMultiClusterLayer(op, strategy, _configForFindingRollbackStrategy) +
                              getOutputSpillingCostToMultiClusterLayer(op, strategy, _configForFindingRollbackStrategy);
    _log.trace("{0} has compute cost {1} and spilling cost {2}", strategy, computeCost, spillingCost);
    return computeCost + spillingCost;
}

/// @brief Return SOK-like strategie with least cost
/// @details SOK-like strategy may still have input/output spilling in some cases,
/// So we need to consider spilling costs when rollback
VPU::MultiClusterStrategy SubgraphOptimizer::getBestInSOKLikeStrategies(VPU::ClusteredOpInterface clusteredOp) {
    const auto HKCost = getCandidateCost(clusteredOp, VPU::MultiClusterStrategy::HKSwitch);
    const auto SOKCost = getCandidateCost(clusteredOp, VPU::MultiClusterStrategy::SplitOverKernel);
    const auto clusteringCost = getCandidateCost(clusteredOp, VPU::MultiClusterStrategy::Clustering);

    if ((HKCost < SOKCost) && (HKCost <= clusteringCost)) {
        _log.trace("HKSwitch is selected with cost {0}", HKCost);
        return VPU::MultiClusterStrategy::HKSwitch;
    }

    // Sometimes Clustering strategy can avoid spilling, which makes it has less overall cost than SOK
    // But spilling could be overlapped with DPU Task during scheduling, then actually SOK gives better performance.
    // Meanwhile inaccurate cost calcution may mislead the strategy selection. We can compare the cost between SOK and
    // Clustering again after intergrating VPUNN.
    if (SOKCost != _layerCostModel.COST_MAX) {
        _log.trace("SplitOverKernel is selected with cost {0}", SOKCost);
        return VPU::MultiClusterStrategy::SplitOverKernel;
    }
    if (clusteringCost != _layerCostModel.COST_MAX) {
        _log.trace("Clustering is selected with cost {0}", clusteringCost);
        return VPU::MultiClusterStrategy::Clustering;
    }

    // Here means no SOK-like strategy available
    // return original strategy as result
    return _layerCostModel.getMultiClusterStrategyValue(clusteredOp);
}

/// @brief Return SOH-like strategie with least cost
/// @details SOH-like strategy may still have input/output spilling in some cases,
/// So we need to consider spilling costs when rollback
VPU::MultiClusterStrategy SubgraphOptimizer::getBestInSOHLikeStrategies(VPU::ClusteredOpInterface clusteredOp) {
    const auto SOHCost = getCandidateCost(clusteredOp, VPU::MultiClusterStrategy::SplitOverHeight);
    // Currently only compressedConv op has SplitOverHeightOverlapped strategy on VPUX37XX
    // For general implementation, we consider both SOH & SOHO.
    const auto SOHOverlappedCost = getCandidateCost(clusteredOp, VPU::MultiClusterStrategy::SplitOverHeightOverlapped);
    const auto HKCost = getCandidateCost(clusteredOp, VPU::MultiClusterStrategy::HKSwitch);

    if (SOHCost != _layerCostModel.COST_MAX && SOHOverlappedCost != _layerCostModel.COST_MAX) {
        auto resStrategy = (SOHCost <= SOHOverlappedCost ? VPU::MultiClusterStrategy::SplitOverHeight
                                                         : VPU::MultiClusterStrategy::SplitOverHeightOverlapped);
        _log.trace("{0} is selected with cost {1}", resStrategy,
                   (SOHCost <= SOHOverlappedCost ? SOHCost : SOHOverlappedCost));
        return resStrategy;
    }
    if (SOHCost != _layerCostModel.COST_MAX) {
        if (SOHCost <= HKCost) {
            _log.trace("SplitOverHeight is selected with cost {0}", SOHCost);
            return VPU::MultiClusterStrategy::SplitOverHeight;
        } else {
            _log.trace("HKSwitch is selected with cost {0}", HKCost);
            return VPU::MultiClusterStrategy::HKSwitch;
        }
    }
    if (SOHOverlappedCost != _layerCostModel.COST_MAX) {
        if (SOHOverlappedCost <= HKCost) {
            _log.trace("SplitOverHeightOverlapped is selected with cost {0}", SOHOverlappedCost);
            return VPU::MultiClusterStrategy::SplitOverHeightOverlapped;
        } else {
            _log.trace("HKSwitch is selected with cost {0}", HKCost);
            return VPU::MultiClusterStrategy::HKSwitch;
        }
    }

    if (HKCost != _layerCostModel.COST_MAX) {
        return VPU::MultiClusterStrategy::HKSwitch;
    }

    // Here means no SOH-like strategy available
    // return original strategy as result
    return _layerCostModel.getMultiClusterStrategyValue(clusteredOp);
}

/// @brief Get the input spilling cost (cycles)
/// @details This function calculates input spilling cost to all parents which have multiCluster strategy. If we
/// calculate rollback spilling cost, we need to make sure the neighboring layer is using rollback strategy as well if
/// it has one
double SubgraphOptimizer::getInputSpillingCostToMultiClusterLayer(VPU::ClusteredOpInterface clusteredOp,
                                                                  VPU::MultiClusterStrategy strategy,
                                                                  const SubgraphOptConfig& config) {
    return llvm::TypeSwitch<mlir::Operation*, double>(clusteredOp.getOperation())
            .Case<NCEMaxPoolOp>([&](NCEMaxPoolOp origOp) {
                return getInputSpillingCostToMultiClusterLayer(origOp, origOp.getInput(), strategy, config);
            })
            .Case<NCEAveragePoolOp>([&](NCEAveragePoolOp origOp) {
                return getInputSpillingCostToMultiClusterLayer(origOp, origOp.getInput(), strategy, config);
            })
            .Case<NCEEltwiseOp>([&](NCEEltwiseOp origOp) {
                return getInputSpillingCostToMultiClusterLayer(origOp, origOp.getInput1(), strategy, config) +
                       getInputSpillingCostToMultiClusterLayer(origOp, origOp.getInput2(), strategy, config);
            })
            .Case<NCEConvolutionOp>([&](NCEConvolutionOp origOp) {
                return getInputSpillingCostToMultiClusterLayer(origOp, origOp.getInput(), strategy, config);
            })
            .Case<NCECompressConvolutionOp>([&](NCECompressConvolutionOp origOp) {
                return getInputSpillingCostToMultiClusterLayer(origOp, origOp.getInput(), strategy, config);
            })
            .Case<NCEDepthConvolutionOp>([&](NCEDepthConvolutionOp origOp) {
                return getInputSpillingCostToMultiClusterLayer(origOp, origOp.getInput(), strategy, config);
            })
            .Case<NCEInterpolateOp>([&](NCEInterpolateOp origOp) {
                return getInputSpillingCostToMultiClusterLayer(origOp, origOp.getInput(), strategy, config);
            })
            .Case<NCEPermuteOp>([&](NCEPermuteOp origOp) {
                return getInputSpillingCostToMultiClusterLayer(origOp, origOp.getInput(), strategy, config);
            })
            .Case<NCEReduceOp>([&](NCEReduceOp origOp) {
                return getInputSpillingCostToMultiClusterLayer(origOp, origOp.getInput(), strategy, config);
            })
            .Case<SWOpInterface>([&](SWOpInterface swOp) {
                return getInputSpillingCostToMultiClusterLayer(
                        mlir::cast<VPU::ClusteredOpInterface>(swOp.getOperation()), swOp->getOperand(0), strategy,
                        config);
            })
            .Case<ConcatOp>([&](ConcatOp origOp) {
                double inputSpillingCost = 0.0;
                for (const auto& concatInput : origOp.getInputs()) {
                    inputSpillingCost += getInputSpillingCostToMultiClusterLayer(origOp, concatInput, strategy, config);
                }
                return inputSpillingCost;
            })
            .Case<GatherDMAOp>([&](GatherDMAOp origOp) {
                return getInputSpillingCostToMultiClusterLayer(origOp, origOp.getIndices(), strategy, config);
            })
            .Default([&](mlir::Operation* origOp) {
                VPUX_THROW("Roll back strategy for op {0} at {1} is not supported", origOp->getName(),
                           origOp->getLoc());
                return 0.0;
            });
}

/// @brief Get the input spilling cost for specified input operand
double SubgraphOptimizer::getInputSpillingCostToMultiClusterLayer(VPU::ClusteredOpInterface clusteredOp,
                                                                  mlir::Value input, VPU::MultiClusterStrategy strategy,
                                                                  const SubgraphOptConfig& config) {
    if (!hasInputSpillingToMultiClusterLayer(clusteredOp, input, strategy, config)) {
        return 0.0;
    }

    auto targetTensorWithDistribution =
            _layerCostModel.getInputWithDistribution(clusteredOp, input.getDefiningOp(), strategy);
    auto targetTensorType = targetTensorWithDistribution.first;
    auto targetTensorDistribution = targetTensorWithDistribution.second;

    auto parent = input.getDefiningOp();
    if (parent == nullptr) {
        return _layerCostModel.getSpillingReadCost(targetTensorType, targetTensorDistribution);
    }

    if (mlir::isa<VPU::ShapeCastOp>(parent)) {
        // propagate ShapeCast
        parent = parent->getOperand(0).getDefiningOp();
        if (parent == nullptr) {
            return _layerCostModel.getSpillingReadCost(targetTensorType, targetTensorDistribution);
        }
    }

    return llvm::TypeSwitch<mlir::Operation*, double>(parent)
            .Case<VPU::ClusteredOpInterface>([&](VPU::ClusteredOpInterface parentOp) {
                if (!_layerCostModel.hasMultiClusterStrategy(parentOp)) {
                    return 0.0;
                }

                VPU::MultiClusterStrategy parentStrategy =
                        config.useRollbackStrategy ? getRollbackStrategy(parentOp)
                                                   : _layerCostModel.getMultiClusterStrategyValue(parentOp);
                auto currentSpillingCost =
                        _layerCostModel.calculateSpillingCost(parentOp, clusteredOp, parentStrategy, strategy);
                return currentSpillingCost.writeCost + currentSpillingCost.readCost;
            })
            .Default([&](mlir::Operation*) {
                return _layerCostModel.getSpillingReadCost(targetTensorType, targetTensorDistribution);
            });
}

/// @brief Get the output spilling cost (cycles)
/// @details This function calculates output spilling cost to all users which have multiCluster strategy. When we
/// calculate rollback spilling cost, we need to make sure the neighboring layer is using rollback strategy as well if
/// it has one
double SubgraphOptimizer::getOutputSpillingCostToMultiClusterLayer(VPU::ClusteredOpInterface clusteredOp,
                                                                   VPU::MultiClusterStrategy strategy,
                                                                   const SubgraphOptConfig& config) {
    bool hasCalculatedSpillingWriteCost = false;
    double totalSpillingCost = 0.0;
    // Iterate users in stable program order: the write cost is accumulated only for the first user
    // with spilling and the floating-point sum is order-sensitive, so use-list ordering (not stable
    // across toolchain/LLVM versions) must not influence the computed cost.
    for (auto* directUserOp : usersInProgramOrder(clusteredOp.getOperation())) {
        auto computeUserOp = directUserOp;
        auto isDistributedCastOpWithoutTilingDimRestriction = [&](mlir::Operation* op) {
            if (auto castOp = mlir::dyn_cast_or_null<VPU::DistributedCastOpInterface>(op)) {
                return !VPU::hasRestrictedTilingDim(castOp);
            }
            return false;
        };
        while (mlir::isa_and_nonnull<VPU::GroupSparseTensorOp>(computeUserOp) ||
               (isDistributedCastOpWithoutTilingDimRestriction(computeUserOp) &&
                !VPU::hasMultiBranches(computeUserOp))) {
            // propagate cast ops (use stable program order in case the cast has multiple users)
            computeUserOp = firstUserInProgramOrder(computeUserOp);
        }

        if (computeUserOp == nullptr || !_layerCostModel.hasMultiClusterStrategy(computeUserOp)) {
            continue;
        }

        if (hasOutputSpillingToMultiClusterLayer(clusteredOp, directUserOp, strategy, config)) {
            auto userClusteredOp = mlir::cast<VPU::ClusteredOpInterface>(computeUserOp);
            auto userStrategy = config.useRollbackStrategy
                                        ? getRollbackStrategy(userClusteredOp)
                                        : _layerCostModel.getMultiClusterStrategyValue(userClusteredOp);
            auto spillingCost =
                    _layerCostModel.calculateSpillingCost(clusteredOp, userClusteredOp, strategy, userStrategy);
            if (!hasCalculatedSpillingWriteCost) {
                totalSpillingCost += spillingCost.writeCost;
                hasCalculatedSpillingWriteCost = true;
            }
            totalSpillingCost += spillingCost.readCost;
        }
    }

    return totalSpillingCost;
}

/// @brief Check if there's spilling around a concat and ignore the excluded op
/// @details For concat, there are several scenarios which will cause spilling
/// 1. if any of input layer has incompatible strategy to concat
/// 2. if the concat has incompatible strategy to any user
/// 3. if any of input layer is non nce task. It's because currently we only enable cmx concat with nce parents
/// 4. if 2 or more inputs of concat come from the same parent layer
bool SubgraphOptimizer::hasSpillingAroundConcat(VPU::ClusteredOpInterface clusteredOp,
                                                VPU::MultiClusterStrategy clusteredStrategy,
                                                mlir::Operation* excludedOp) {
    if (auto concatOp = mlir::dyn_cast<VPU::ConcatOp>(clusteredOp.getOperation())) {
        auto currentSrcTensorTypeWithDistribution =
                _layerCostModel.getOutputWithDistribution(clusteredOp, clusteredStrategy);
        auto hasSpillingWithUser = llvm::any_of(concatOp->getUsers(), [&](auto concatUser) {
            auto concatUserClusteredOp = mlir::dyn_cast<ClusteredOpInterface>(concatUser);
            if (concatUserClusteredOp == nullptr || !_layerCostModel.hasMultiClusterStrategy(concatUserClusteredOp)) {
                return true;
            }

            auto currentDstTensorTypeWithDistribution = _layerCostModel.getInputWithDistribution(
                    concatUserClusteredOp, concatOp.getOperation(), getRollbackStrategy(concatUserClusteredOp));
            return _layerCostModel.hasSpilling(clusteredOp, currentSrcTensorTypeWithDistribution,
                                               currentDstTensorTypeWithDistribution);
        });

        if (hasSpillingWithUser) {
            return true;
        }

        llvm::DenseSet<mlir::Operation*> concatParents;
        for (auto concatInput : concatOp.getInputs()) {
            auto op = concatInput.getDefiningOp<VPU::NCEOpInterface>();
            if (op == nullptr || !_layerCostModel.hasMultiClusterStrategy(op)) {
                return true;
            }
            concatParents.insert(op);
        }

        auto inputSize = checked_cast<size_t>(std::distance(concatOp.getInputs().begin(), concatOp.getInputs().end()));
        if (concatParents.size() != inputSize) {
            return true;
        };

        concatParents.erase(excludedOp);

        auto hasSpillingWithParent = llvm::any_of(concatParents, [&](auto currentParent) {
            auto currentParentClusteredOp = mlir::cast<VPU::ClusteredOpInterface>(currentParent);
            auto currentSrcTensorTypeWithDistribution = _layerCostModel.getOutputWithDistribution(
                    currentParentClusteredOp, getRollbackStrategy(currentParentClusteredOp));
            auto currentDstTensorTypeWithDistribution =
                    _layerCostModel.getInputWithDistribution(clusteredOp, currentParent, clusteredStrategy);
            return _layerCostModel.hasSpilling(currentParentClusteredOp, currentSrcTensorTypeWithDistribution,
                                               currentDstTensorTypeWithDistribution);
        });
        if (hasSpillingWithParent) {
            return true;
        }
    }

    return false;
}

/// @brief Check if there's spilling caused by strided cmx concat
/// @details If the layer A has multiple users and one of them could be strided cmx concat. Then we have 2 options for
/// making spilling
/// 1. We enable strided cmx concat and then concat's output will propagate its stride to the output of A, which makes
/// spilling to other users of A requiring a non strided distributed tensor
/// 2. We use strided ddr concat and then A could avoid spilling to other users. But we got strided DMA from strided ddr
/// concat Here we prefer option 1 because strided DMA is usually time consuming. But in the future if we have cost
/// model for strided DMA, we can make the decision by comparing cost of option 1 vs 2
bool SubgraphOptimizer::hasSpillingCausedByStridedCMXConcat(VPU::ClusteredOpInterface clusteredOp,
                                                            VPU::MultiClusterStrategy clusteredStrategy,
                                                            const SubgraphOptConfig& config) {
    // check strided Concat
    const auto isStridedConcat = [&](VPU::ConcatOp op) -> bool {
        auto outputType = mlir::dyn_cast<vpux::NDTypeInterface>(op.getOutput().getType());
        auto outputShape = outputType.getShape();
        auto input1DataType = mlir::cast<vpux::NDTypeInterface>(op.getInputs().front().getType());
        auto input1Shape = input1DataType.getShape();
        auto dimOrder = input1DataType.getDimsOrder();
        int64_t shapeSize = 1;

        for (size_t idx = 0; idx < outputShape.size(); idx++) {
            if ((outputShape[dimOrder.dimAt(idx)] != input1Shape[dimOrder.dimAt(idx)]) && (shapeSize != 1)) {
                return true;
            }

            shapeSize *= outputShape[dimOrder.dimAt(idx)];
        }

        return false;
    };

    if (!clusteredOp->hasOneUse()) {
        auto users = clusteredOp->getUsers();
        for (auto currentUser : users) {
            if (auto concatOp = mlir::dyn_cast<VPU::ConcatOp>(currentUser)) {
                auto concatClusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(currentUser);
                auto concatStrategy = config.useRollbackStrategy
                                              ? getRollbackStrategy(concatClusteredOp)
                                              : _layerCostModel.getMultiClusterStrategyValue(concatClusteredOp);
                if (isStridedConcat(concatOp) &&
                    !hasSpillingAroundConcat(concatClusteredOp, concatStrategy, clusteredOp) &&
                    !_layerCostModel.hasSpilling(clusteredOp, clusteredStrategy, concatClusteredOp, concatStrategy)) {
                    return true;
                }
            }
        }
    }

    return false;
}

bool SubgraphOptimizer::hasSpillingRelatedToConcat(VPU::ClusteredOpInterface parentClusteredOp,
                                                   VPU::MultiClusterStrategy parentStrategy,
                                                   VPU::ClusteredOpInterface userClusteredOp,
                                                   VPU::MultiClusterStrategy userStrategy,
                                                   const SubgraphOptConfig& config) {
    if (mlir::isa<VPU::ConcatOp>(userClusteredOp.getOperation())) {
        // If the user is concat then exclude the parent op from the spilling check of concat. It's because we need to
        // use specified strategy to check if there's spilling from this parent to concat. And it will be checked out of
        // this function.
        if (hasSpillingAroundConcat(userClusteredOp, userStrategy, parentClusteredOp)) {
            return true;
        }
    } else if (hasSpillingCausedByStridedCMXConcat(parentClusteredOp, parentStrategy, config)) {
        return true;
    }

    // If the parent is concat then exclude the child op from the spilling check of concat. It's because we need to use
    // specified strategy to check if there's spilling from concat to this child. And it will be checked out of this
    // function.
    if (mlir::isa<VPU::ConcatOp>(parentClusteredOp.getOperation()) &&
        hasSpillingAroundConcat(parentClusteredOp, parentStrategy, userClusteredOp)) {
        return true;
    }

    return false;
}

// Returns the users of 'op' ordered by block position, so traversals over the
// use list do not depend on MLIR use-list ordering (which is not stable across toolchain/LLVM
// versions)
SmallVector<mlir::Operation*> SubgraphOptimizer::usersInProgramOrder(mlir::Operation* op) const {
    SmallVector<mlir::Operation*> users(op->getUsers().begin(), op->getUsers().end());
    llvm::sort(users, [](mlir::Operation* lhs, mlir::Operation* rhs) {
        return lhs->isBeforeInBlock(rhs);
    });
    return users;
}

// Returns the first user of 'op' in stable program order. This makes propagation through cast ops
// deterministic even when a cast has multiple users, where '*getUsers().begin()' would otherwise
// depend on use-list ordering (not stable across toolchain/LLVM versions).
mlir::Operation* SubgraphOptimizer::firstUserInProgramOrder(mlir::Operation* op) const {
    SmallVector<mlir::Operation*> users(op->getUsers().begin(), op->getUsers().end());
    llvm::sort(users, [](mlir::Operation* lhs, mlir::Operation* rhs) {
        return lhs->isBeforeInBlock(rhs);
    });
    return users.empty() ? nullptr : users.front();
}

/// @brief This one is to find the ResBlock structures in full model and record the startpoint, endpoint and middle ops
/// in ResBlock for next long-term spilling check in Subgraph optimizer.
/// @details The method starts from an eltwise or concat op and find its parent op which has multiple users,
/// then starts depth first search (DFS) from this parent op and try to find the starting eltwise or concat op in its
/// descendant.
/// @todo Generalize ResBlock structure to allow shortcut branch also has middle ops,
/// to make long-term spilling check available for more general case. Refer to E#70928.
SubgraphOptimizer::ShortcutMapTy SubgraphOptimizer::detectShortcuts() {
    // The shortcut DFS below iterates the use list via usersInProgramOrder() so it does not depend
    // on use-list ordering. Together with the DFS maxDepth cutoff and first-match early return, an
    // unstable user order would otherwise make '_shortcutsMap' non-reproducible and cascade into
    // different multi-cluster rollback strategies and non-deterministic compilation output.
    const auto detectFunc = [this](mlir::Operation* origOp) {
        _log.trace("Detect above shortcut from op: {0}", origOp->getLoc());

        SmallVector<mlir::Value> layerInputs;
        if (auto eltwiseOp = mlir::dyn_cast<VPU::NCEEltwiseOp>(origOp)) {
            // exclude quantization eltwise_add
            if (eltwiseOp.getInput1() == eltwiseOp.getInput2()) {
                _log.trace(" Exclude op {0} with two same inputs", eltwiseOp.getLoc());
                return;
            }

            layerInputs.push_back(eltwiseOp.getInput1());
            layerInputs.push_back(eltwiseOp.getInput2());
        } else if (auto concatOp = mlir::dyn_cast<VPU::ConcatOp>(origOp)) {
            SmallVector<mlir::Operation*> concatParents;
            for (auto concatInput : concatOp.getInputs()) {
                auto currentParent = concatInput.getDefiningOp();

                if (llvm::find(concatParents, currentParent) != concatParents.end()) {
                    _log.trace(" Exclude op {0} with two same inputs", concatOp.getLoc());
                    return;
                }

                concatParents.push_back(currentParent);
            }

            layerInputs = concatOp.getInputs();
        } else {
            return;
        }

        for (auto input : layerInputs) {
            if (mlir::isa<mlir::BlockArgument>(input)) {
                continue;
            }
            auto parent = input.getDefiningOp();
            // propagate cast ops
            // TODO: support to propagate more cast/viewLike ops in Strategy Manager, refer to E#65795
            if (mlir::isa_and_nonnull<VPU::DistributedCastOpInterface, VPU::ShapeCastOp, VPU::GroupSparseTensorOp>(
                        parent)) {
                if (mlir::isa<mlir::BlockArgument>(parent->getOperand(0))) {
                    continue;
                }
                parent = parent->getOperand(0).getDefiningOp();
            }

            if ((parent == nullptr) || (!_layerCostModel.hasMultiClusterStrategy(parent))) {
                continue;
            }
            if (parent->hasOneUse()) {
                continue;
            }

            _log.trace(" Found multi-user parent for detect point: {0}", origOp->getLoc());
            bool hasShortcut = false;
            auto depthCount = 0;
            const auto maxDepth = 100;  // dfs will go back when search depth is bigger than maxDepth
            std::unordered_set<mlir::Operation*> visitedOps;
            // DFS algorithm to find shortcut structure
            std::function<void(mlir::Operation*)> dfs = [&](mlir::Operation* op) {
                if (op == nullptr) {
                    return;
                }
                ++depthCount;
                visitedOps.insert(op);
                _log.trace("  DFS enter op: {0} , depth {1}", op->getLoc(), depthCount);
                if (depthCount > maxDepth) {
                    --depthCount;
                    return;
                }
                if (op == origOp) {
                    hasShortcut = true;
                    --depthCount;
                    return;
                }
                auto users = usersInProgramOrder(op);
                if (users.empty()) {
                    --depthCount;
                    return;
                }

                _log.trace("   Continue dfs its users");
                for (auto user : users) {
                    if (visitedOps.count(user) == 1) {
                        _log.trace("    DFS skip visited op: {0}", user->getLoc());
                        continue;
                    }
                    dfs(user);
                    if (hasShortcut) {
                        if (_shortcutsMap.find(origOp) != _shortcutsMap.end()) {
                            auto& path = _shortcutsMap.at(origOp);
                            path.second.push_back(op);
                        } else {
                            _shortcutsMap.insert({origOp, {parent, {op}}});
                        }
                        --depthCount;
                        return;
                    }
                }
                --depthCount;
            };

            auto parentUsers = usersInProgramOrder(parent);
            for (auto user : parentUsers) {
                if (user != origOp) {
                    dfs(user);
                    VPUX_THROW_UNLESS(depthCount == 0, "Depth count is not zero after finish depth first search");
                }
            }
        }
    };

    _func.walk(detectFunc);
    return _shortcutsMap;
}

/// @brief Long-term spilling catches the case that data spilled to DDR but not read back immediately utill it's needed
/// by its user. This situation is usually triggered in ResBlock structure.
bool SubgraphOptimizer::hasLongTermSpilling(VPU::ClusteredOpInterface origOp, VPU::ClusteredOpInterface parentOp,
                                            VPU::MultiClusterStrategy parentOpStrategy,
                                            const SubgraphOptConfig& config) {
    auto user = origOp.getOperation();
    auto parent = parentOp.getOperation();
    if (_shortcutsMap.find(user) == _shortcutsMap.end() || _shortcutsMap.at(user).first != parent ||
        _shortcutsMap.at(user).second.size() <= 1) {
        return false;
    }

    auto [outputType, outputDistribution] = _layerCostModel.getOutputWithDistribution(parentOp, parentOpStrategy);
    auto reservedMem = getTotalAllocSizeWithDistribution(outputType, outputDistribution);

    SmallVector<Byte> buffersSize;
    buffersSize.push_back(reservedMem);
    reservedMem = VPU::calculateAlignedBuffersMemoryRequirement(config::getArch(parentOp), buffersSize);
    auto middleOpList = _shortcutsMap.at(user).second;
    SmallVector<mlir::Operation*> middleOps{&middleOpList[0], &middleOpList[middleOpList.size() - 1]};

    auto swOpFitsInCMX = [&](VPU::SWOpInterface softwareOp) {
        // single-cluster op
        SmallVector<NDTypeInterface> operationNDTypes;
        for (auto type : softwareOp->getOperandTypes()) {
            operationNDTypes.push_back(mlir::cast<NDTypeInterface>(type));
        }
        for (auto type : softwareOp->getResultTypes()) {
            operationNDTypes.push_back(mlir::cast<NDTypeInterface>(type));
        }
        return softwareOp.fitIntoCMX(operationNDTypes, reservedMem);
    };

    auto doesMiddleOpFitCMX = [&](mlir::Operation* op) {
        return llvm::TypeSwitch<mlir::Operation*, bool>(op)
                .Case<VPU::ClusteredOpInterface>([&](VPU::ClusteredOpInterface clusteredOp) {
                    if (!_layerCostModel.hasMultiClusterStrategy(clusteredOp.getOperation())) {
                        if (auto ncePermute = mlir::dyn_cast<VPU::NCEPermuteOp>(clusteredOp.getOperation())) {
                            // single-cluster NCEPermuteOp
                            const auto inputType =
                                    mlir::cast<vpux::NDTypeInterface>(ncePermute->getOperand(0).getType());
                            const auto outputType =
                                    mlir::cast<vpux::NDTypeInterface>(ncePermute->getResult(0).getType());
                            return ncePermute.fitIntoCMX(inputType, outputType, reservedMem);
                        } else if (auto concat = mlir::dyn_cast<VPU::ConcatOp>(clusteredOp.getOperation())) {
                            const auto outputType = mlir::cast<vpux::NDTypeInterface>(concat->getResult(0).getType());
                            return concat.fitIntoCMX(outputType, reservedMem);
                        } else if (auto swOp = mlir::dyn_cast<VPU::SWOpInterface>(clusteredOp.getOperation())) {
                            return swOpFitsInCMX(swOp);
                        } else if (auto gatherDMA = mlir::dyn_cast<VPU::GatherDMAOp>(clusteredOp.getOperation())) {
                            const auto indicesType =
                                    mlir::cast<vpux::NDTypeInterface>(gatherDMA.getIndices().getType());
                            const auto outputType =
                                    mlir::cast<vpux::NDTypeInterface>(gatherDMA->getResult(0).getType());
                            return gatherDMA.fitIntoCMX(indicesType, outputType, reservedMem);
                        } else {
                            VPUX_THROW("Operation '{0}' at '{1}' has no MC strategy", clusteredOp->getName(),
                                       clusteredOp->getLoc());
                        }
                    }

                    auto clusteredOpStrategy = config.useRollbackStrategy
                                                       ? getRollbackStrategy(clusteredOp)
                                                       : _layerCostModel.getMultiClusterStrategyValue(clusteredOp);
                    return clusteredOp.doesLayerFitIntoCMX(clusteredOpStrategy, _siblingsOpsAnalysis, reservedMem);
                })
                .Case<VPU::ViewLikeOpInterface>([&](VPU::ViewLikeOpInterface) {
                    // viewLike ops don't occupy memory so skip it
                    // TODO: check memory when those layers support MC strategy, refer to E#65795
                    return true;
                })
                .Case<VPU::SWOpInterface>(swOpFitsInCMX)
                .Default([&](mlir::Operation* unknownOp) {
                    _log.trace("Operation '{0}' at '{1}' is not supported when checking its CMX memory",
                               unknownOp->getName(), unknownOp->getLoc());
                    // For a unknown op, return true to keep it safe (avoid unnecessary optimization)
                    return true;
                });
    };

    auto hasSingleResult = [](mlir::Operation* op) {
        return op->getNumResults() == 1;
    };

    auto hasSpilling = !llvm::all_of(middleOps, hasSingleResult) || !llvm::all_of(middleOps, doesMiddleOpFitCMX);
    if (hasSpilling) {
        _log.trace(" Long term spilling {0} -> {1} happens", parent->getLoc(), user->getLoc());
    }
    return hasSpilling;
}

/// @brief Check if there's input spilling to any parent which has multiCluster strategy.
bool SubgraphOptimizer::hasInputSpillingToMultiClusterLayer(VPU::ClusteredOpInterface origClusteredOp,
                                                            VPU::MultiClusterStrategy origStrategy,
                                                            const SubgraphOptConfig& config) {
    SmallVector<mlir::Value> layerInputs;
    if (auto eltwiseOp = mlir::dyn_cast<VPU::NCEEltwiseOp>(origClusteredOp.getOperation())) {
        layerInputs.push_back(eltwiseOp.getInput1());
        layerInputs.push_back(eltwiseOp.getInput2());
    } else if (auto concatOp = mlir::dyn_cast<VPU::ConcatOp>(origClusteredOp.getOperation())) {
        layerInputs = concatOp.getInputs();
    } else {
        layerInputs.push_back(origClusteredOp->getOperand(0));
    }

    for (auto& input : layerInputs) {
        if (hasInputSpillingToMultiClusterLayer(origClusteredOp, input, origStrategy, config)) {
            return true;
        }
    }

    return false;
}

/// @brief Check if there's input spilling for a specified input operand
/// @details We make different behaviors about checking concat related spilling and it depends on the place of calling
/// this function. Please check the description of function 'hasOutputSpillingToMultiClusterLayer' for details.
bool SubgraphOptimizer::hasInputSpillingToMultiClusterLayer(VPU::ClusteredOpInterface origClusteredOp,
                                                            mlir::Value input, VPU::MultiClusterStrategy origStrategy,
                                                            const SubgraphOptConfig& config) {
    MultiClusterStrategySetter candidateScope(origClusteredOp, origStrategy);
    if (mlir::isa<mlir::BlockArgument>(input)) {
        return false;
    }

    auto parent = input.getDefiningOp();
    if (mlir::isa_and_nonnull<VPU::ShapeCastOp, VPU::QuantizeCastOp, VPU::GroupSparseTensorOp>(parent)) {
        if (mlir::isa<mlir::BlockArgument>(parent->getOperand(0))) {
            return false;
        }
        // propagate cast ops
        parent = parent->getOperand(0).getDefiningOp();
    }

    if ((parent == nullptr) || (!_layerCostModel.hasMultiClusterStrategy(parent))) {
        return false;
    }

    if (auto parentClusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(parent)) {
        auto parentStrategy = config.useRollbackStrategy
                                      ? getRollbackStrategy(parentClusteredOp)
                                      : _layerCostModel.getMultiClusterStrategyValue(parentClusteredOp);
        MultiClusterStrategySetter parentScope(parentClusteredOp, parentStrategy);
        if (config.checkConcatRelatedSpilling &&
            hasSpillingRelatedToConcat(parentClusteredOp, parentStrategy, origClusteredOp, origStrategy, config)) {
            return true;
        }

        if (hasLongTermSpilling(origClusteredOp, parentClusteredOp, parentStrategy, config)) {
            return true;
        }

        if (_layerCostModel.hasSpilling(parentClusteredOp, parentStrategy, origClusteredOp, origStrategy)) {
            return true;
        }

        if (_layerCostModel.doesLayerRequireTiling(parentClusteredOp, parentStrategy) ||
            _layerCostModel.doesLayerRequireTiling(origClusteredOp, origStrategy)) {
            return true;
        }
    }

    return false;
}

/// @brief Check if there's output spilling to any user which has multiCluster strategy.
bool SubgraphOptimizer::hasOutputSpillingToMultiClusterLayer(VPU::ClusteredOpInterface origClusteredOp,
                                                             VPU::MultiClusterStrategy origStrategy,
                                                             const SubgraphOptConfig& config) {
    for (auto* userOp : origClusteredOp->getResult(0).getUsers()) {
        if (hasOutputSpillingToMultiClusterLayer(origClusteredOp, userOp, origStrategy, config)) {
            return true;
        }
    }

    return false;
}

/// @brief Check if there's output spilling for a specified user
/// @details We make different behaviors about checking concat related spilling and it depends on the place of calling
/// this function.
/// 1. If it's in the stage of finding a initial node for subgraph strategy optimization, we don't check concat related
/// spilling
/// 2. If it's in the stage of finding best rollback strategy, we don't check concat related spilling. It's because we
/// only look at neighbouring layers and it will make sub-optimal strategy if checking concat related spilling. For
/// example in the following graph, NCE1 will trigger subgraph optimiztion and the traverse order is NCE1 -> VPU.Concat
/// -> NCE2 -> NCE3 -> NCE4. When we look at NCE2, it will prefer HK because SOK can't avoid spilling from concat and
/// it's caused by NCE3 with SOH.
///     NCE1 (SOH)  NCE3 (SOH)  NCE4 (SOK)                  NCE1 (HK)  NCE3 (HK)  NCE4 (SOK)
///      |           |           |                           |          |          |
///                                          ROLLBACK TO
///              VPU.Concat (SOH)                                    VPU.Concat (SOK)
///                  |                                                   |
///                 NCE2 (SOH)                                          NCE2 (HK)
///
/// If we don't check concat related spilling, only NCE4 will trigger subgraph optimiztion and the rollback will be as
/// following
///     NCE1 (SOH)  NCE3 (SOH)  NCE4 (SOK)                  NCE1 (SOH)  NCE3 (SOH)  NCE4 (SOH)
///      |           |           |                           |           |           |
///                                          ROLLBACK TO
///              VPU.Concat (SOH)                                    VPU.Concat (SOH)
///                  |                                                   |
///                 NCE2 (SOH)                                          NCE2 (SOH)
/// 3. If it's in the stage of checking whether neighbouring layers need be added into rollback list, we check concat
/// related spilling because we want to gather concat surrounding layers to make compatible strategy and cmx concat.
/// 4. If it's in the stage of comparing original cost and rollback cost, we check concat related spilling because we
/// need accurate spilling cost of concat to make the right decision
bool SubgraphOptimizer::hasOutputSpillingToMultiClusterLayer(VPU::ClusteredOpInterface origClusteredOp,
                                                             mlir::Operation* userOp,
                                                             VPU::MultiClusterStrategy origStrategy,
                                                             const SubgraphOptConfig& config) {
    MultiClusterStrategySetter producerScope(origClusteredOp, origStrategy);
    // Follow the cast operations between the producer and compute consumer. Producer output-distribution inference
    // reads the consumer's strategy attribute, so apply the strategy being evaluated before inference.
    auto* computeUser = userOp;
    while (mlir::isa_and_nonnull<VPU::QuantizeCastOp, VPU::GroupSparseTensorOp>(computeUser) ||
           (mlir::isa_and_nonnull<VPU::ShapeCastOp, VPU::DistributedCastOpInterface>(computeUser) &&
            computeUser->hasOneUse())) {
        computeUser = firstUserInProgramOrder(computeUser);
    }
    // Keep the consumer's rollback strategy (or current strategy when rollback is disabled) installed
    // throughout the remaining checks.
    std::unique_ptr<MultiClusterStrategySetter> consumerScope;
    if (auto consumer = mlir::dyn_cast_or_null<VPU::ClusteredOpInterface>(computeUser)) {
        if (_layerCostModel.hasMultiClusterStrategy(consumer)) {
            const auto strategy = config.useRollbackStrategy ? getRollbackStrategy(consumer)
                                                             : _layerCostModel.getMultiClusterStrategyValue(consumer);
            consumerScope = std::make_unique<MultiClusterStrategySetter>(consumer, strategy);
        }
    }
    auto propagateShapeCast = false;

    if (mlir::isa<VPU::QuantizeCastOp, VPU::GroupSparseTensorOp>(userOp)) {
        // propagate cast ops (use stable program order in case the cast has multiple users)
        userOp = firstUserInProgramOrder(userOp);
    }

    if (mlir::isa<VPU::ShapeCastOp>(userOp) && userOp->hasOneUse()) {
        // propagate ShapeCastOp
        propagateShapeCast = true;
        userOp = *userOp->getResult(0).getUsers().begin();
    }

    auto [origOpCastedOutputType, origOpCastedOutputDistribution] =
            _layerCostModel.getOutputWithDistribution(origClusteredOp, origStrategy);

    // E#119697: Remove the checking when propagation OVERLAPPED through ShapeCastOp can be supported
    if (!propagateShapeCast) {
        // Infer and pass CastOp
        while (auto castOp = mlir::dyn_cast_or_null<VPU::DistributedCastOpInterface>(userOp)) {
            // Because copy optimization does not yet support 5D affine reshape, return true here to calculate the
            // spilling cost of this case and make the right decision. After copy optimization supports 5D affine
            // reshape, we can remove this check and let the algorithm to make the decision.
            if (auto affineReshapeOp = mlir::dyn_cast<VPU::AffineReshapeOp>(userOp)) {
                const auto inShape = mlir::cast<vpux::NDTypeInterface>(affineReshapeOp.getInput().getType()).getShape();
                const auto outShape =
                        mlir::cast<vpux::NDTypeInterface>(affineReshapeOp.getOutput().getType()).getShape();
                // Check both original and new shape are 4D
                if (inShape.size() != outShape.size() || inShape.size() != 4) {
                    return true;
                }
            }

            if (VPU::hasMultiBranches(userOp)) {
                break;
            }

            if (VPU::hasRestrictedTilingDim(castOp)) {
                // It may throw exception when try to infer the casted type and distribution, skip it for now.
                break;
            }
            auto origType = origOpCastedOutputType;
            if (auto sparseTensor = mlir::dyn_cast<VPU::SparseTensorType>(origOpCastedOutputType)) {
                origType = sparseTensor.getData();
            }
            auto origDistribution = origOpCastedOutputDistribution.at(origType);
            const auto castedTypeWithDistribution = castOp.inferCastedTypeAndDistribution(origType, origDistribution);

            if (mlir::failed(castedTypeWithDistribution)) {
                return true;
            } else {
                origOpCastedOutputType = castedTypeWithDistribution.value().first;
                origOpCastedOutputDistribution.clear();
                origOpCastedOutputDistribution.insert(
                        std::make_pair(origOpCastedOutputType, castedTypeWithDistribution.value().second));
            }
            userOp = *userOp->getResult(0).getUsers().begin();
        }
    }

    if (auto userClusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(userOp)) {
        if (hasLongTermSpilling(userClusteredOp, origClusteredOp, origStrategy, config)) {
            return true;
        }

        if (_layerCostModel.doesLayerRequireTiling(origClusteredOp, origStrategy)) {
            return true;
        }

        if (!config.useRollbackStrategy && !_layerCostModel.hasMultiClusterStrategy(userOp)) {
            return false;
        }

        auto userStrategy = config.useRollbackStrategy ? getRollbackStrategy(userClusteredOp)
                                                       : _layerCostModel.getMultiClusterStrategyValue(userClusteredOp);

        if (config.checkConcatRelatedSpilling &&
            hasSpillingRelatedToConcat(origClusteredOp, origStrategy, userClusteredOp, userStrategy, config)) {
            return true;
        }

        auto userInputWithDistribution =
                _layerCostModel.getInputWithDistribution(userClusteredOp, origClusteredOp.getOperation(), userStrategy);
        auto origOpCastedOutputWithDistribution =
                std::make_pair(mlir::cast<mlir::Type>(origOpCastedOutputType), origOpCastedOutputDistribution);
        if (_layerCostModel.hasSpilling(origClusteredOp, origOpCastedOutputWithDistribution,
                                        userInputWithDistribution)) {
            return true;
        }

        if (_layerCostModel.doesLayerRequireTiling(userClusteredOp, userStrategy)) {
            return true;
        }
    }

    return false;
}

/// @brief The idea of this algorithm is to avoid spilling by optimizing strategy
/// @details We execute following steps for each NCE task from input to output through a topological sort of the Op
/// Model.
/// 1. Check if a source NCE Task needs rollback strategy
/// 2. Find the best rollback strategy for the source task
/// 3. Check neighboring NCE Task. Add to queue if it needs rollback strategy.
/// 4. Execute step 2-3 for each task in queue until the queue is empty
/// @example List some typical scenarios
/// 1. {SOH -> SOH -> SOK} convert to {SOH -> HK -> SOK}
/// 2. {SOK -> SOK -> SOH} convert to {SOH -> SOH -> SOH}
/// 3. {SOH -> SOK -> SOH} convert to {SOH -> SOH -> SOH}
/// 4. {SOK -> SOH -> SOK} convert to {SOH -> HK -> SOK}
/// @todo This algorithm is a local strategy optimization for subgraphs. The final strategy maybe not global optimized.
/// For example, {SOK -> SOK -> SOH} maybe better converting to {SOK -> SOK -> SOK}
void SubgraphOptimizer::optimizeStrategyAvoidSpillingOnSubgraph(VPU::ClusteredOpInterface clusteredOp) {
    // #E112083 performance regression to be investigated in order to remove this filter
    // TODO: [E-126102] Cost model for Grouped MatMul
    if (mlir::isa<VPU::NCEPermuteOp, VPU::NCEMatMulOp>(clusteredOp.getOperation())) {
        return;
    }

    // Generic checks below  does not handle spilling on filter, making it generic causes regressions
    // As a result we specifically handle it for Runtime Dequant cases. Details : E#162100
    // Non-VF cost calculated here chooses misaligned strategy. This workaround can be removed when VF can
    // align MC strategies itself. E#148750
    if (alignStrategyWithParentRuntimeDequant(clusteredOp, _layerCostModel)) {
        _log.debug("[Subgraph Optimizer] Set SOK to Runtime Dequant Convolution to fix weights spilling");
    }

    if (!_layerCostModel.hasMultiClusterStrategy(clusteredOp) ||
        (!hasOutputSpillingToMultiClusterLayer(clusteredOp, _layerCostModel.getMultiClusterStrategyValue(clusteredOp),
                                               _configForFindingStartNode) &&
         !hasInputSpillingToMultiClusterLayer(clusteredOp, _layerCostModel.getMultiClusterStrategyValue(clusteredOp),
                                              _configForFindingStartNode) &&
         (_layerCostModel.getMultiClusterStrategyValue(clusteredOp) != VPU::MultiClusterStrategy::Clustering))) {
        return;
    }

    // A layer will have spilling regardless of multi-cluster strategy if current layer needs be tiled because CMX
    // memory is not enough. The situation will change when we enable vertical fusion. There is no benefit for
    // performance to do subgraph optimization in such case because spilling can't be removed anyways.
    if (_layerCostModel.doesLayerRequireTiling(clusteredOp,
                                               _layerCostModel.getMultiClusterStrategyValue(clusteredOp))) {
        return;
    }

    _log.debug("[Subgraph Optimizer] Begin Op {0}", clusteredOp->getLoc());

    layersNeedRollback.clear();
    layersWithRollbackStrategy.clear();
    layersWithConvergedStrategy.clear();
    opsWithSpillWriteCounted.clear();
    // If the source NCE task has SOK like strategy, we consider SOH rollback strategy because SOK usually has spilling
    // to SOH. And SOH - SOH can avoid spilling.
    // If the source NCE task has SOH like strategy, we consider SOK/Clustering/HKSwitch rollback strategy because it's
    // more possible to avoid spilling.
    bool rollbackToSOH = isStrategySOKLike(clusteredOp);

    // Processing SOH -> SOK/Clustering
    _subgraphOptBeginOp = clusteredOp;
    VPU::ClusteredOpInterface currentOp = clusteredOp;
    VPU::MultiClusterStrategy rollbackStrategy;
    layersNeedRollback.push_back(currentOp);

    // A layer doesn't need rollback strategy, if
    // 1. it has no multi-cluster strategy
    // 2. it requires tiling. Rollback Strategy aims to remove spilling between ops, while spilling is unavoidable when
    // the layer requires tilling without considering about vertical fusion
    // 3. it doesn't support cost calculation
    const auto doesLayerNeedRollbackStrategy = [&](mlir::Operation* targetOp) -> bool {
        if (auto swOp = mlir::dyn_cast<VPU::SWOpInterface>(targetOp)) {
            if (!swOp.supportCycleCostCalculation()) {
                return false;
            }
        }
        if (!_layerCostModel.hasMultiClusterStrategy(targetOp)) {
            _log.trace("Find edge node {0} without strategy", targetOp->getLoc());
            return false;
        }
        auto clusteredTargetOp = mlir::dyn_cast<ClusteredOpInterface>(targetOp);
        if (_layerCostModel.doesLayerRequireTiling(clusteredTargetOp, getRollbackStrategy(clusteredTargetOp))) {
            _log.trace("[Subgraph Optimizer] Find edge node {0} requires tiling with strategy {1}", targetOp->getLoc(),
                       getRollbackStrategy(clusteredTargetOp));
            return false;
        }

        return true;
    };

    while (!layersNeedRollback.empty()) {
        currentOp = layersNeedRollback.front();
        auto clusteredCurrentOp = mlir::dyn_cast<ClusteredOpInterface>(currentOp.getOperation());
        layersNeedRollback.pop_front();
        rollbackStrategy =
                rollbackToSOH ? getBestInSOHLikeStrategies(currentOp) : getBestInSOKLikeStrategies(currentOp);
        // Sometimes a layer triggers rollback several times in a subgraph because we allows rollback strategy be
        // changed during optimization. It makes sense when we find rollback strategy A first but later a better
        // rollback strategy B is found. However if B is equal to A, it means the rollback strategy is converged. We
        // need to stop the iteration in such case otherwise it could be infinite loop.
        if ((layersWithRollbackStrategy.find(currentOp) != layersWithRollbackStrategy.end()) &&
            (rollbackStrategy == layersWithRollbackStrategy[currentOp])) {
            _log.nest(2).trace("[Subgraph Optimizer] Layer {0} has been processed twice with same strategy {1}",
                               currentOp->getLoc(), rollbackStrategy);
            layersWithConvergedStrategy.insert(currentOp);
        } else {
            layersWithRollbackStrategy[currentOp] = rollbackStrategy;
            _log.nest(2).trace("[Subgraph Optimizer] Layer {0} has been processed, candidate strategy {1}",
                               currentOp->getLoc(), rollbackStrategy);
        }

        RollbackStrategyScope neighbourScope(layersWithRollbackStrategy);

        // Check if the child layer needs rollback strategy.
        // Iterate users in stable program order so the rollback BFS exploration (and the resulting
        // strategies) does not depend on use-list ordering.
        for (auto* directChild : usersInProgramOrder(currentOp.getOperation())) {
            auto executeChild = directChild;
            while (mlir::isa_and_nonnull<VPU::GroupSparseTensorOp>(executeChild) ||
                   (mlir::isa_and_nonnull<VPU::ShapeCastOp, VPU::DistributedCastOpInterface>(executeChild) &&
                    !VPU::hasMultiBranches(executeChild))) {
                // propagate cast ops (use stable program order in case the cast has multiple users)
                executeChild = firstUserInProgramOrder(executeChild);
            }

            if ((executeChild == nullptr) ||
                (std::find(layersNeedRollback.begin(), layersNeedRollback.end(), executeChild) !=
                 layersNeedRollback.end()) ||
                (layersWithConvergedStrategy.find(executeChild) != layersWithConvergedStrategy.end())) {
                continue;
            }

            if (!doesLayerNeedRollbackStrategy(executeChild)) {
                continue;
            }

            // If there's a spilling to the current child and it's caused by another child that is a strided cmx concat,
            // we don't add the current child into rollback list. That's because the spilling is caused by incompatible
            // stride, we can't avoid spilling even with compatible strategy.
            if (!mlir::isa_and_nonnull<VPU::ConcatOp>(executeChild) &&
                hasSpillingCausedByStridedCMXConcat(clusteredCurrentOp, rollbackStrategy,
                                                    _configForFindingNeighbourNodes)) {
                continue;
            }
            // #E112083 performance regression to be investigated in order to remove this filter
            // TODO: [E-126102] Cost model for Grouped MatMul
            if (mlir::isa_and_nonnull<VPU::NCEPermuteOp, VPU::NCEMatMulOp>(executeChild)) {
                continue;
            }

            auto clusteredChildOp = mlir::dyn_cast<ClusteredOpInterface>(executeChild);
            if ((clusteredChildOp != nullptr) &&
                hasOutputSpillingToMultiClusterLayer(clusteredCurrentOp, directChild, rollbackStrategy,
                                                     _configForFindingNeighbourNodes)) {
                layersNeedRollback.push_back(clusteredChildOp);
                _log.nest(3).trace("Push child '{0} to layersNeedRollback queue", clusteredChildOp->getLoc());
            }
        }

        // Check if the parent layer needs rollback strategy
        SmallVector<mlir::Value> layerInputs;
        if (auto eltwiseOp = mlir::dyn_cast<VPU::NCEEltwiseOp>(currentOp.getOperation())) {
            layerInputs.push_back(eltwiseOp.getInput1());
            layerInputs.push_back(eltwiseOp.getInput2());
        } else if (auto concatOp = mlir::dyn_cast<VPU::ConcatOp>(currentOp.getOperation())) {
            layerInputs = concatOp.getInputs();
        } else {
            layerInputs.push_back(currentOp->getOperand(0));
        }

        for (auto input : layerInputs) {
            auto parent = input.getDefiningOp();
            if (mlir::isa_and_nonnull<VPU::ShapeCastOp, VPU::QuantizeCastOp, VPU::GroupSparseTensorOp>(parent)) {
                if (mlir::isa<mlir::BlockArgument>(parent->getOperand(0))) {
                    continue;
                }
                // propagate cast ops
                parent = parent->getOperand(0).getDefiningOp();
            }

            if ((parent == nullptr) || !_layerCostModel.hasMultiClusterStrategy(parent) ||
                (std::find(layersNeedRollback.begin(), layersNeedRollback.end(), parent) != layersNeedRollback.end()) ||
                (layersWithConvergedStrategy.find(parent) != layersWithConvergedStrategy.end())) {
                continue;
            }

            if (!doesLayerNeedRollbackStrategy(parent)) {
                continue;
            }

            auto clusteredParentOp = mlir::dyn_cast<ClusteredOpInterface>(parent);
            if (clusteredParentOp == nullptr) {
                continue;
            }

            // If there's a spilling from the current parent and it's caused by another child of parent as strided cmx
            // concat, we don't add the current parent into rollback list. That's because the spilling is caused by
            // incompatible stride, we can't avoid spilling even with compatible strategy.
            if (!mlir::isa_and_nonnull<VPU::ConcatOp>(currentOp) &&
                hasSpillingCausedByStridedCMXConcat(clusteredParentOp, getRollbackStrategy(clusteredParentOp),
                                                    _configForFindingNeighbourNodes)) {
                continue;
            }
            // #E112083 performance regression to be investigated in order to remove this filter
            // TODO: [E-126102] Cost model for Grouped MatMul
            if (mlir::isa_and_nonnull<VPU::NCEPermuteOp, VPU::NCEMatMulOp>(parent)) {
                continue;
            }

            if (hasInputSpillingToMultiClusterLayer(clusteredCurrentOp, input, rollbackStrategy,
                                                    _configForFindingNeighbourNodes)) {
                layersNeedRollback.push_back(clusteredParentOp);
                _log.nest(3).trace("Push parent '{0} to layersNeedRollback queue", parent->getLoc());
            }
        }
    }

    // Evaluate the original graph before installing the complete rollback graph.
    const auto originalCost = getSubgraphCost(_configForCalcOrigCost);
    if (!originalCost.has_value()) {
        _log.warning("An INVALID_COST is caught, skip subgraph optimization");
        return;
    }
    const auto rollbackCost = getSubgraphCost(_configForCalcRollbackCost).value();

    if (rollbackCost < originalCost.value()) {
        for (auto& opWithStrategy : layersWithRollbackStrategy) {
            auto clusteredTask = opWithStrategy.first;
            auto newStrategy = opWithStrategy.second;
            clusteredTask.setMultiClusterStrategy(newStrategy);
            _log.nest(2).trace("[Subgraph Optimizer][rollback] '{0}' : set strategy as {1}", clusteredTask->getLoc(),
                               newStrategy);
        }
    } else {
        _log.debug("[Subgraph Optimizer] Rollback unnecessary! Strategies do not change");
    }
    _log.debug("[Subgraph Optimizer] Rollback cost: {0} , Current cost: {1}", rollbackCost, originalCost.value());

    // Adjust input NCEPermute strategy to be aligned with current SOC supported NCE
    // clustered op to avoid spilling. Accurate DMA cost model is needed to remove this check.
    // Tracked by: E112844
    auto inputPermuteOp = clusteredOp->getOperand(0).getDefiningOp<VPU::NCEPermuteOp>();
    if (inputPermuteOp != nullptr && _layerCostModel.hasMultiClusterStrategy(inputPermuteOp.getOperation())) {
        auto inputClusteredPermuteOp = mlir::cast<VPU::ClusteredOpInterface>(inputPermuteOp.getOperation());
        auto requiredNumCluster = [&]() -> int64_t {
            if (!clusteredOp.getMultiClusterStrategy().has_value()) {
                return 1;
            }

            auto outShape = getShape(clusteredOp->getResult(0));
            return clusteredOp.getOptimalNumClusters(outShape, clusteredOp.getMultiClusterStrategy().value());
        };
        auto permuteOutShape = getShape(inputPermuteOp.getOutput());
        if (isSOCSegmentedNCEOp(clusteredOp.getOperation()) || permuteOutShape[Dims4D::Act::H] < requiredNumCluster()) {
            inputClusteredPermuteOp.setMultiClusterStrategy(VPU::MultiClusterStrategy::SplitOverKernel);
        } else {
            inputClusteredPermuteOp.setMultiClusterStrategy(VPU::MultiClusterStrategy::SplitOverHeightOverlapped);
        }
    }
}

std::optional<double> SubgraphOptimizer::getSubgraphCost(const SubgraphOptConfig& config) {
    const auto costKind = config.useRollbackStrategy ? "rollback" : "original";
    std::unique_ptr<RollbackStrategyScope> rollbackScope;
    if (config.useRollbackStrategy) {
        rollbackScope = std::make_unique<RollbackStrategyScope>(layersWithRollbackStrategy);
    }
    double cost = 0;
    llvm::DenseSet<mlir::Operation*> opsWithOutputSpillingCounted;
    // Process operations in IR order, not memory-address order, to keep cost sums and spill counting consistent.
    SmallVector<VPU::ClusteredOpInterface> rollbackOps(llvm::make_first_range(layersWithRollbackStrategy));
    llvm::sort(rollbackOps, [](VPU::ClusteredOpInterface lhs, VPU::ClusteredOpInterface rhs) {
        return lhs->isBeforeInBlock(rhs);
    });
    for (auto clusteredTask : rollbackOps) {
        auto strategy = _layerCostModel.getMultiClusterStrategyValue(clusteredTask);

        // compute cost + weights dma cost
        auto basicCost = _layerCostModel.getLayerCost(clusteredTask, strategy);
        // workaround for incorrect strategy rollback when INVALID_COST is caught
        // it can be remove when INPUT_TOO_BIG issue is solved in E#79152
        if (!config.useRollbackStrategy && basicCost >= VPU::INVALID_COST_BASE) {
            return std::nullopt;
        }

        _log.trace("[Subgraph Optimizer] add {0} cost {1} for op {2} at {3} with strategy {4}", costKind, basicCost,
                   clusteredTask->getName(), clusteredTask->getLoc(), strategy);
        cost += basicCost;

        // input spilling cost is calculated by the output spilling cost of parent
        SmallVector<mlir::Value> layerInputs;
        if (auto eltwiseOp = mlir::dyn_cast<VPU::NCEEltwiseOp>(clusteredTask.getOperation())) {
            layerInputs.push_back(eltwiseOp.getInput1());
            layerInputs.push_back(eltwiseOp.getInput2());
        } else if (auto concatOp = mlir::dyn_cast<VPU::ConcatOp>(clusteredTask.getOperation())) {
            layerInputs = concatOp.getInputs();
        } else {
            layerInputs.push_back(clusteredTask->getOperand(0));
        }

        for (auto input : layerInputs) {
            auto parent = input.getDefiningOp();
            if ((parent != nullptr) && (_layerCostModel.hasMultiClusterStrategy(parent)) &&
                (!opsWithOutputSpillingCounted.contains(parent))) {
                auto clusteredParent = mlir::dyn_cast<ClusteredOpInterface>(parent);
                auto parentStrategy = _layerCostModel.getMultiClusterStrategyValue(clusteredParent);
                const auto spillingCost =
                        getOutputSpillingCostToMultiClusterLayer(clusteredParent, parentStrategy, config);
                _log.trace("[Subgraph Optimizer] add {0} input spilling cost {1} from op {2} at {3} with strategy {4}",
                           costKind, spillingCost, parent->getName(), parent->getLoc(), parentStrategy);
                cost += spillingCost;
                opsWithOutputSpillingCounted.insert(parent);
            }
        }

        // output spilling cost
        if (!opsWithOutputSpillingCounted.count(clusteredTask)) {
            const auto spillingCost = getOutputSpillingCostToMultiClusterLayer(clusteredTask, strategy, config);
            _log.trace("[Subgraph Optimizer] add {0} output spilling cost {1} for op {2} at {3} with strategy {4}",
                       costKind, spillingCost, clusteredTask->getName(), clusteredTask->getLoc(), strategy);
            cost += spillingCost;
            opsWithOutputSpillingCounted.insert(clusteredTask);
        }
    }

    return cost;
}

/*
   For op with clustering strategy, if the user has no strategy, remove the clustering strategy for the current op

     |                |
   Clustering  =>   Single
     |                |
   Single           Single
 */
void SubgraphOptimizer::removeClusteringStrategyAvoidSpillingOnSubgraph(VPU::ClusteredOpInterface clusteredOp) {
    if (!_layerCostModel.hasMultiClusterStrategy(clusteredOp) ||
        _layerCostModel.getMultiClusterStrategyValue(clusteredOp) != VPU::MultiClusterStrategy::Clustering) {
        return;
    }

    auto hasSpillingToChildrenDueToClustering = llvm::all_of(clusteredOp->getResults(), [&](auto result) {
        return llvm::all_of(result.getUsers(), [&](auto child) {
            if (mlir::isa_and_nonnull<VPU::DistributedCastOpInterface, VPU::ShapeCastOp, VPU::AffineReshapeOp>(child) &&
                !VPU::hasMultiBranches(child)) {
                child = *child->getResult(0).getUsers().begin();
            }

            return mlir::isa_and_nonnull<VPU::NCEOpInterface, VPU::SWOpInterface>(child) &&
                   !_layerCostModel.hasMultiClusterStrategy(child);
        });
    });
    if (hasSpillingToChildrenDueToClustering) {
        clusteredOp->removeAttr(multiClusterStrategy);
    }
}

bool isSOHUser(mlir::Operation* op) {
    if (auto userClusterOp = mlir::dyn_cast_or_null<VPU::ClusteredOpInterface>(op)) {
        auto userStrategyAttr = userClusterOp.getMultiClusterStrategy();
        if (!userStrategyAttr.has_value()) {
            return false;
        }
        if (userStrategyAttr.value() != VPU::MultiClusterStrategy::SplitOverHeight) {
            return false;
        }
    } else if (mlir::isa_and_nonnull<VPU::GroupSparseTensorOp, VPU::QuantizeCastOp>(op)) {
        return llvm::all_of(op->getResult(0).getUsers(), isSOHUser);
    } else {
        return false;
    }
    return true;
}

bool isKUser(mlir::Operation* op) {
    if (auto userClusterOp = mlir::dyn_cast_or_null<VPU::ClusteredOpInterface>(op)) {
        auto userStrategyAttr = userClusterOp.getMultiClusterStrategy();
        if (!userStrategyAttr.has_value()) {
            return false;
        }
        auto strategy = userStrategyAttr.value();
        if (strategy != VPU::MultiClusterStrategy::SplitOverKernel &&
            strategy != VPU::MultiClusterStrategy::Clustering) {
            return false;
        }
    } else if (mlir::isa_and_nonnull<VPU::GroupSparseTensorOp, VPU::QuantizeCastOp>(op)) {
        return llvm::all_of(op->getResult(0).getUsers(), isKUser);
    } else {
        return false;
    }
    return true;
}

void SubgraphOptimizer::tryInheritStrategyFromParent(VPU::ClusteredOpInterface clusteredOp) {
    auto parent = clusteredOp->getOperand(0);
    if (parent != nullptr) {
        if (auto parentClusteredOp = mlir::dyn_cast_or_null<VPU::ClusteredOpInterface>(parent.getDefiningOp())) {
            auto parentStrategyAttr = parentClusteredOp.getMultiClusterStrategy();
            auto currentStrategyAttr = clusteredOp.getMultiClusterStrategy();

            if (parentStrategyAttr.has_value() && currentStrategyAttr.has_value()) {
                auto parentStrategy = parentStrategyAttr.value();
                auto currentStrategy = currentStrategyAttr.value();
                auto outputTensorType = mlir::cast<vpux::NDTypeInterface>(parent.getType());
                auto numClusters =
                        VPU::getOptimalNumClusters(parentClusteredOp, outputTensorType.getShape(), parentStrategy);

                if (parentStrategy != currentStrategy &&
                    isStrategySOXCompatible(clusteredOp, parentStrategy, numClusters)) {
                    if (_layerCostModel.isUnderSubgraphOpt() || VPU::hasMultiBranches(clusteredOp.getOperation()) ||
                        clusteredOp->getResult(0).getUsers().empty()) {
                        _log.trace("Update strategy from: {0} to: {1} for op: {2}", currentStrategy, parentStrategy,
                                   clusteredOp->getLoc());
                        clusteredOp.setMultiClusterStrategy(parentStrategy);
                    } else {
                        auto userClusteredOp = mlir::dyn_cast_or_null<VPU::ClusteredOpInterface>(
                                *clusteredOp->getResult(0).getUsers().begin());

                        if ((userClusteredOp == nullptr) ||
                            isStrategySOXCompatible(userClusteredOp, parentStrategy, numClusters)) {
                            _log.trace("Update based on parent strategy from: {0} to: {1} for op: {2}", currentStrategy,
                                       parentStrategy, clusteredOp->getLoc());
                            clusteredOp.setMultiClusterStrategy(parentStrategy);
                        }
                    }
                }
            }
        }
    }
}

void SubgraphOptimizer::optimizeStrategyAvoidSpillingOnModel() {
    // Some ops don't have good greedy strategy because they lack cycle cost support
    // In these cases, now that parent has greedy strategy, try first to align with the parent
    const auto callbackForParentGreedyStrategy = [this](VPU::ClusteredOpInterface clusteredOp) {
        auto swOp = mlir::dyn_cast_or_null<VPU::SWOpInterface>(clusteredOp.getOperation());
        bool useParentStrategy = mlir::isa_and_nonnull<VPU::ConcatOp>(clusteredOp.getOperation()) ||
                                 (swOp != nullptr && !swOp.supportCycleCostCalculation());
        if (useParentStrategy) {
            tryInheritStrategyFromParent(clusteredOp);
        }
    };

    _func.walk(callbackForParentGreedyStrategy);

    // Assure Layer cost only include layer DPU cost under this phase. Exclude layer activation DMAs
    _layerCostModel.setUnderSubgraphOpt(true);
    // detect shortcuts in model like resnet
    detectShortcuts();

    const auto callback = [this](VPU::ClusteredOpInterface clusteredOp) {
        if (auto swOp = mlir::dyn_cast_or_null<VPU::SWOpInterface>(clusteredOp.getOperation())) {
            if (swOp.supportCycleCostCalculation()) {
                return;
            }
            // Parent may have an optimized strategy now, try to align if possible
            tryInheritStrategyFromParent(clusteredOp);

            return;
        }

        optimizeStrategyAvoidSpillingOnSubgraph(clusteredOp);
    };

    /// @brief Traversing nodes with preOrder to execute subgraph optimization
    _func.walk(callback);

    const auto callbackForHK = [this](VPU::ClusteredOpInterface clusteredOp) {
        auto currentStrategyAttr = clusteredOp.getMultiClusterStrategy();
        if (!currentStrategyAttr.has_value()) {
            return;
        }
        if (currentStrategyAttr.value() != VPU::MultiClusterStrategy::HKSwitch) {
            return;
        }
        // Check if all the users are SOH
        if (llvm::all_of(clusteredOp->getResult(0).getUsers(), isSOHUser)) {
            _log.trace("Converting strategy from HKSwitch to SOH for op {0} at {1}", clusteredOp->getName(),
                       clusteredOp->getLoc());
            clusteredOp.setMultiClusterStrategy(VPU::MultiClusterStrategy::SplitOverHeight);
        }
    };
    _func.walk(callbackForHK);

    // DUPLICATED output type is beneficial for removing DMAs between MaxPool/Multiply and scale table.
    // The scale size tends to be relatively small, so it is better to set
    // it Clustering rather than SOK/HKSwitch to avoid generating more DMA fragmentation
    const auto callbackForNCEOpAsConvScale = [this](VPU::ClusteredOpInterface clusteredOp) {
        if (!vpux::VPU::isNCEOpUsedAsConvScale(clusteredOp.getOperation())) {
            return;
        }

        const auto currentStrategy = clusteredOp.getMultiClusterStrategy();
        if (currentStrategy.has_value() && currentStrategy.value() == VPU::MultiClusterStrategy::Clustering) {
            return;
        }

        if (!isValidStrategy(clusteredOp, VPU::MultiClusterStrategy::Clustering)) {
            _log.trace("Skip converting strategy to Clustering for op {0} at {1}: strategy is not valid",
                       clusteredOp->getName(), clusteredOp->getLoc());
            return;
        }

        _log.trace("Converting strategy from {0} to Clustering for convolution weight table scale at {1}",
                   currentStrategy, clusteredOp->getLoc());
        clusteredOp.setMultiClusterStrategy(VPU::MultiClusterStrategy::Clustering);
    };
    _func.walk(callbackForNCEOpAsConvScale);

    const auto clusteringOptimizationCallBack = [this](VPU::ClusteredOpInterface clusteredOp) {
        removeClusteringStrategyAvoidSpillingOnSubgraph(clusteredOp);
    };
    _func.walk<mlir::WalkOrder::PostOrder, mlir::ReverseIterator>(clusteringOptimizationCallBack);
    _layerCostModel.printCostCacheStatistics("subgraph optimization");
}

/* Perform those optimizations that are only for single layers or a single producer and its consumer(s)
    Compared to subgraph scope, this does not attempt to detect shortcuts or remove spilling caused
    by incompatible multi-clustering strategies */
void SubgraphOptimizer::optimizeStrategyPairsOnModel() {
    // Some ops don't have good greedy strategy because they lack cycle cost support
    // In these cases, now that parent has greedy strategy, try to align with the parent
    const auto callbackForParentGreedyStrategy = [this](VPU::ClusteredOpInterface clusteredOp) {
        auto swOp = mlir::dyn_cast_or_null<VPU::SWOpInterface>(clusteredOp.getOperation());
        bool useParentStrategy = mlir::isa_and_nonnull<VPU::ConcatOp>(clusteredOp.getOperation()) ||
                                 (swOp != nullptr && !swOp.supportCycleCostCalculation());
        if (useParentStrategy) {
            tryInheritStrategyFromParent(clusteredOp);
        }
    };
    _func.walk(callbackForParentGreedyStrategy);

    // TODO will no longer be needed after #E-193567
    const auto callbackToSetHK = [this](VPU::ClusteredOpInterface clusteredOp) {
        auto currentStrategyAttr = clusteredOp.getMultiClusterStrategy();
        if (!currentStrategyAttr.has_value()) {
            return;
        }
        if (currentStrategyAttr.value() != VPU::MultiClusterStrategy::SplitOverHeight ||
            !isValidStrategy(clusteredOp, VPU::MultiClusterStrategy::HKSwitch)) {
            return;
        }
        // Check if all the users are SOK or Clustering
        if (llvm::all_of(clusteredOp->getResult(0).getUsers(), isKUser)) {
            _log.trace("Converting strategy from SOH to HKSwitch for op {0} at {1}", clusteredOp->getName(),
                       clusteredOp->getLoc());
            clusteredOp.setMultiClusterStrategy(VPU::MultiClusterStrategy::HKSwitch);
        }
    };
    _func.walk(callbackToSetHK);

    // DUPLICATED output type is beneficial for removing DMAs between MaxPool/Multiply and scale table.
    // The scale size tends to be relatively small, so it is better to set
    // it Clustering rather than SOK/HKSwitch to avoid generating more DMA fragmentation
    const auto callbackForNCEOpAsConvScale = [this](VPU::ClusteredOpInterface clusteredOp) {
        if (!vpux::VPU::isNCEOpUsedAsConvScale(clusteredOp.getOperation())) {
            return;
        }

        const auto currentStrategy = clusteredOp.getMultiClusterStrategy();
        if (currentStrategy.has_value() && currentStrategy.value() == VPU::MultiClusterStrategy::Clustering) {
            return;
        }

        if (!isValidStrategy(clusteredOp, VPU::MultiClusterStrategy::Clustering)) {
            _log.trace("Skip converting strategy to Clustering for op {0} at {1}: strategy is not valid",
                       clusteredOp->getName(), clusteredOp->getLoc());
            return;
        }

        _log.trace("Converting strategy from {0} to Clustering for convolution weight table scale at {1}",
                   currentStrategy, clusteredOp->getLoc());
        clusteredOp.setMultiClusterStrategy(VPU::MultiClusterStrategy::Clustering);
    };
    _func.walk(callbackForNCEOpAsConvScale);

    // TODO will no longer be needed after #E-193566
    const auto clusteringOptimizationCallBack = [this](VPU::ClusteredOpInterface clusteredOp) {
        removeClusteringStrategyAvoidSpillingOnSubgraph(clusteredOp);
    };
    _func.walk<mlir::WalkOrder::PostOrder, mlir::ReverseIterator>(clusteringOptimizationCallBack);
    _layerCostModel.printCostCacheStatistics("local optimization");
}
