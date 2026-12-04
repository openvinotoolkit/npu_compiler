//
// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_utils.hpp"
#include "vpux/compiler/core/tiling.hpp"
#include "vpux/compiler/dialect/IE/utils/slice_utils.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/control_flow.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/data_movement.hpp"
#include "vpux/compiler/dialect/VPU/utils/distributed_tensor_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/explicit_distribution_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/manual_strategy_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/sw_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/tile_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v1/vertical_fusion_config.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v1/vf_axis_increment.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_config.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vf_axis_increment.hpp"
#include "vpux/compiler/dialect/config/utils/config_option_utils.hpp"
#include "vpux/compiler/dialect/core/IR/tensor_attr.hpp"
#include "vpux/compiler/utils/attributes.hpp"
#include "vpux/compiler/utils/dma.hpp"
#include "vpux/utils/core/numeric.hpp"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SetOperations.h>
#include <llvm/ADT/TypeSwitch.h>

#include <queue>
#include <type_traits>
#include <variant>

using namespace vpux;
using namespace VPU;

TilingStorage vpux::VPU::restoreTilingRegions(VPU::VerticalFusionOp vfOp, Logger log,
                                              const TilingOperationStorage::UPtr& opStorage,
                                              bool enableOutputTileAdjustmentForSW) {
    auto storage = calculateTilingRegions(
            vfOp, ArrayRef(parseIntArrayAttr<int64_t>(mlir::cast<mlir::ArrayAttr>(vfOp.getTilingStrategy()))), log,
            opStorage, enableOutputTileAdjustmentForSW);

    VPUX_THROW_WHEN(mlir::failed(storage), "Restored tiling {0} of operation {1} is incorrect",
                    vfOp.getTilingStrategy(), vfOp);

    return storage.value();
}

mlir::FailureOr<TilingStorage> vpux::VPU::calculateTilingRegions(VPU::VerticalFusionOp vfOp, const OutputTiling& tiles,
                                                                 Logger log,
                                                                 const TilingOperationStorage::UPtr& opStorage,
                                                                 bool enableOutputTileAdjustmentForSW) {
    auto termination = vfOp.getBody()->getTerminator();

    if (termination == nullptr) {
        return mlir::failure();
    }

    if (termination->getNumOperands() == 0) {
        return mlir::failure();
    }

    auto lastOp = termination->getOperands().back().getDefiningOp();

    if (lastOp == nullptr) {
        return mlir::failure();
    }

    return calculateTilingRegions(lastOp, tiles, log, opStorage, {}, enableOutputTileAdjustmentForSW);
}

mlir::FailureOr<TilingStorage> vpux::VPU::calculateTilingRegions(VPU::VerticalFusionOp vfOp,
                                                                 ArrayRef<int64_t> tilingStrategy, Logger log,
                                                                 const TilingOperationStorage::UPtr& opStorage,
                                                                 bool enableOutputTileAdjustmentForSW) {
    const auto outputShape = getShape(vfOp->getResult(0));
    const auto strategy = Shape(tilingStrategy);

    auto* terminator = vfOp.getBody()->getTerminator();
    auto* lastOp = terminator != nullptr && terminator->getNumOperands() != 0
                           ? terminator->getOperands().back().getDefiningOp()
                           : nullptr;
    mlir::FailureOr<OutputTiling> tiles = mlir::failure();
    if (lastOp != nullptr && requiresTemporaryBuffer(lastOp, tilingStrategy)) {
        const auto operations =
                to_small_vector(llvm::map_range(vfOp.getBody()->without_terminator(), [](mlir::Operation& op) {
                    return &op;
                }));
        tiles = fillReductionTiles(lastOp, operations, strategy, [](mlir::Operation*) {
            return false;
        });
    } else {
        tiles = fillDividedTiles(vfOp, strategy, outputShape);
    }
    if (mlir::failed(tiles)) {
        return mlir::failure();
    }

    return calculateTilingRegions(vfOp, tiles.value(), log, opStorage, enableOutputTileAdjustmentForSW);
}

DimArr vpux::VPU::getTiledReductionDims(mlir::Operation* op, ArrayRef<int64_t> tilingStrategy) {
    auto vfOp = mlir::dyn_cast_if_present<VPU::VerticalFusionOpInterface>(op);
    if (vfOp == nullptr) {
        return {};
    }
    DimArr tiledDims;
    for (auto dim : vfOp.getReductionDims()) {
        if (dim.ind() < static_cast<int32_t>(tilingStrategy.size()) && tilingStrategy[dim.ind()] > 1) {
            tiledDims.push_back(dim);
        }
    }
    return tiledDims;
}

bool vpux::VPU::requiresTemporaryBuffer(mlir::Operation* op, ArrayRef<int64_t> tilingStrategy) {
    return !getTiledReductionDims(op, tilingStrategy).empty();
}

bool vpux::VPU::isReductionTile(mlir::Operation* op, const TileInfo& tile) {
    auto vfOp = mlir::dyn_cast_if_present<VPU::VerticalFusionOpInterface>(op);
    if (vfOp == nullptr) {
        return false;
    }
    return llvm::any_of(vfOp.getReductionDims(), [&](Dim dim) {
        return tile.axis[dim] > 1;
    });
}

Shape vpux::VPU::getReductionIterationShape(mlir::Operation* op) {
    auto vfOp = mlir::cast<VPU::VerticalFusionOpInterface>(op);
    auto shape = Shape(getBoundedShape(op->getResult(0)));
    const auto reducedShape = getBoundedShape(op->getOperand(0));
    for (auto dim : vfOp.getReductionDims()) {
        shape[dim] = reducedShape[dim];
    }
    return shape;
}

TileInfo vpux::VPU::getReductionOutputTile(mlir::Operation* op, const TileInfo& reductionTile) {
    auto vfOp = mlir::cast<VPU::VerticalFusionOpInterface>(op);
    auto outputTile = reductionTile;
    for (auto dim : vfOp.getReductionDims()) {
        outputTile.shape[dim] = 1;
        outputTile.offsets[dim] = 0;
        outputTile.axis[dim] = 1;
    }
    return outputTile;
}

void vpux::VPU::sortReductionTiles(OutputTiling& tiles, DimArrRef reductionDims) {
    const auto getKey = [&](const TileInfo& tile) {
        SmallVector<int64_t> key;
        key.reserve(tile.offsets.size());
        for (auto dim : irange(tile.offsets.size())) {
            if (!llvm::is_contained(reductionDims, Dim(dim))) {
                key.push_back(tile.offsets[Dim(dim)]);
            }
        }
        for (auto dim : reductionDims) {
            key.push_back(tile.offsets[dim]);
        }
        return key;
    };
    llvm::stable_sort(tiles, [&](const TileInfo& lhs, const TileInfo& rhs) {
        return getKey(lhs) < getKey(rhs);
    });
}

mlir::FailureOr<OutputTiling> vpux::VPU::fillReductionTiles(
        mlir::Operation* outputOp, ArrayRef<mlir::Operation*> operations, ShapeRef strategy,
        const std::function<bool(mlir::Operation*)>& isOpNeedDynAlignment) {
    const auto reductionShape = getReductionIterationShape(outputOp);
    auto tiles = fillDividedTiles(outputOp, operations, strategy, reductionShape, isOpNeedDynAlignment,
                                  /*enableSWOptimizationAlignment=*/false);
    if (mlir::failed(tiles)) {
        return mlir::failure();
    }
    sortReductionTiles(tiles.value(), mlir::cast<VPU::VerticalFusionOpInterface>(outputOp).getReductionDims());
    return tiles;
}

bool vpux::VPU::isFinalOutputTile(mlir::Operation* op, const TilingOperationStorage::UPtr& storage, size_t tileIndex) {
    auto vfOp = mlir::dyn_cast_if_present<VPU::VerticalFusionOpInterface>(op);
    if (storage == nullptr || vfOp == nullptr || vfOp.getReductionDims().empty()) {
        return true;
    }
    const auto& allTiles = storage->getAll();
    const auto opTiles = allTiles.find(op);
    if (opTiles == allTiles.end()) {
        return true;
    }
    const auto currentTile = opTiles->second.find(tileIndex);
    if (currentTile == opTiles->second.end()) {
        return true;
    }
    // Reduction tiles of one output tile share the stored output tile
    const auto& outputTile = currentTile->second.second;
    return llvm::none_of(opTiles->second, [&](const auto& item) {
        const auto& otherOutputTile = item.second.second;
        return item.first > tileIndex && otherOutputTile.shape == outputTile.shape &&
               otherOutputTile.offsets == outputTile.offsets;
    });
}

const TileInfo& vpux::VPU::getIterationTile(mlir::Operation* op, const VFOperationTiling& operationTiling) {
    const auto& inputTiles = operationTiling.first.tiles;
    if (!inputTiles.empty() && isReductionTile(op, inputTiles.front())) {
        return inputTiles.front();
    }
    return operationTiling.second;
}

mlir::FailureOr<TilingStorage> vpux::VPU::calculateTilingRegions(mlir::Operation* operation, const OutputTiling& tiles,
                                                                 Logger log,
                                                                 const TilingOperationStorage::UPtr& opStorage,
                                                                 const llvm::SetVector<mlir::Operation*>& fusedOps,
                                                                 bool enableOutputTileAdjustmentForSW) {
    TilingStorage storage;

    // Work queue of (output value, tile, tileNumber)
    using WorkItem = std::tuple<mlir::Value, TileInfo, size_t>;
    SmallVector<WorkItem> workQueue;
    workQueue.reserve(std::max<size_t>(fusedOps.size(), 1));
    llvm::DenseMap<mlir::Operation*, const std::pair<TilingInfo, TileInfo>*> previousTilings;

    // Finish one output tile before starting the next so an unsupported upstream tile fails early.
    for (const auto& item : tiles | indexed) {
        workQueue.clear();
        const auto tileNumber = item.index();
        workQueue.emplace_back(operation->getResult(0), item.value(), tileNumber);

        // Process all operations in the queue
        for (size_t workItemIndex = 0; workItemIndex < workQueue.size(); ++workItemIndex) {
            auto workItem = std::move(workQueue[workItemIndex]);
            auto& output = std::get<0>(workItem);
            auto& tile = std::get<1>(workItem);
            auto& tileNumber = std::get<2>(workItem);

            auto currentOp = output.getDefiningOp();
            if (currentOp == nullptr) {
                continue;
            }

            auto mainOutputTile = std::move(tile);
            auto inputTiling = TilingInfo(ArrayRef<TileInfo>{});
            const TilingInfo* cachedInputTiling = nullptr;
            if (opStorage != nullptr && currentOp->getNumResults() == 1) {
                const auto previous = previousTilings.find(currentOp);
                if (previous != previousTilings.end()) {
                    const auto& [cachedInput, cachedOutput] = *previous->second;
                    // Non-fusion dimensions can request the same upstream tile repeatedly.
                    // TileInfo equality does not include isCompletedTile.
                    if (cachedOutput == mainOutputTile &&
                        cachedOutput.isCompletedTile == mainOutputTile.isCompletedTile) {
                        cachedInputTiling = &cachedInput;
                    }
                }
            }
            if (cachedInputTiling == nullptr) {
                try {
                    if (isReductionTile(currentOp, mainOutputTile)) {
                        // The tile addresses a slice of the reduced operand. The real output tile collapses the
                        // reduction dims, and SW support checks would back-infer the full reduced operand from it,
                        // so CMX is checked with the sliced inputs instead.
                        auto tilingBuilderOp = mlir::dyn_cast<VPU::TilingBuilderOpInterface>(currentOp);
                        if (tilingBuilderOp == nullptr) {
                            return mlir::failure();
                        }
                        inputTiling = tilingBuilderOp.backInferTileInfo(mainOutputTile, log);
                        auto reducedOutputTile = getReductionOutputTile(currentOp, mainOutputTile);
                        if (!isMultiClusterCompatibleForTiling(currentOp, {reducedOutputTile}, log) ||
                            getRequiredCMX(currentOp, reducedOutputTile, log, inputTiling) >
                                    getTotalCMXSize(currentOp)) {
                            log.trace("calculateTilingRegions: reduction tile not supported for op @ {0}, tile={1}, "
                                      "tileNum={2}",
                                      currentOp->getLoc(), mainOutputTile, tileNumber);
                            return mlir::failure();
                        }
                        mainOutputTile = std::move(reducedOutputTile);
                    } else if (auto tilingBuilderOp = mlir::dyn_cast<VPU::TilingBuilderOpInterface>(currentOp)) {
                        if (currentOp->getNumResults() > 1 && output != currentOp->getResult(0)) {
                            auto inferredMainOutputTile = tilingBuilderOp.getMainOutputTile(
                                    mlir::dyn_cast<mlir::OpResult>(output), mainOutputTile, log);
                            if (inferredMainOutputTile.shape.empty()) {
                                log.trace("could not infer main output tile from secondary output tile for op @ {0}, "
                                          "secondary "
                                          "tile={1}, tileNum={2}",
                                          currentOp->getLoc(), mainOutputTile, tileNumber);
                                return mlir::failure();
                            }
                            mainOutputTile = std::move(inferredMainOutputTile);
                        }

                        /*
                        Some SW ops have alignment requirements when tiled. In certain scenarios, the compiler
                        cannot find a valid tiling strategy that satisfies those requirements, so the SW op's output
                        tile must be adjusted. For example, consider the following subgraph:

                            D2S_0(blockSize = 2)
                            [1, 32, 800, 1280]
                                 |
                            NCE.Eltwise
                            [1, 32, 800, 1280]
                                 |
                            Conv(Kernel = [3, 3], Stride=[1, 1], Padding = [1, 1, 1, 1])
                            [1, 16, 800, 1280]
                                 |
                            D2S_1(blocksize = 2)
                            [1, 4, 1600, 2560]

                        The D2S ops require H/W alignment of 2, while the convolution has an input halo because of
                        its kernel size. Consequently, D2S_1 requires the convolution's output tiles to be aligned
                        to 2 on the spatial dimensions. This can prevent the convolution's input tiles from
                        satisfying D2S_0's alignment requirement. If the subgraph uses the tiling strategy [1, 1, 4,
                        1], the adjusted tiles are as follows:

                        +------+----------------------------+----------------------------+----------------------------+
                        | Tile | Conv output                | Conv input                 | D2S_0 output               |
                        +------+----------------------------+----------------------------+----------------------------+
                        | 0    | shape:  [1, 16, 200, 1280] | shape:  [1, 32, 201, 1280] | shape:  [1, 32, 202, 1280] |
                        |      | offset: [0, 0, 0, 0]       | offset: [0, 0, 0, 0]       | offset: [0, 0, 0, 0]       |
                        | 1    | shape:  [1, 16, 200, 1280] | shape:  [1, 32, 201, 1280] | shape:  [1, 32, 204, 1280] |
                        |      | offset: [0, 0, 200, 0]     | offset: [0, 0, 199, 0]     | offset: [0, 0, 198, 0]     |
                        | 2    | shape:  [1, 16, 200, 1280] | shape:  [1, 32, 201, 1280] | shape:  [1, 32, 204, 1280] |
                        |      | offset: [0, 0, 400, 0]     | offset: [0, 0, 399, 0]     | offset: [0, 0, 398, 0]     |
                        | 3    | shape:  [1, 16, 200, 1280] | shape:  [1, 32, 201, 1280] | shape:  [1, 32, 202, 1280] |
                        |      | offset: [0, 0, 600, 0]     | offset: [0, 0, 599, 0]     | offset: [0, 0, 598, 0]     |
                        +------+----------------------------+----------------------------+----------------------------+

                        After VF unrolling, slice ops are inserted in the sequence D2S_0 -> Slice -> Eltwise -> Conv
                        -> D2S_1. The slices are then further optimized into CMX2CMX copies by the copy optimization
                        pass.
                         */
                        if (enableOutputTileAdjustmentForSW && mlir::isa<VPU::SWOpInterface>(currentOp)) {
                            correctTilingInfo(mainOutputTile, currentOp);
                        }
                        inputTiling = tilingBuilderOp.backInferTileInfo(mainOutputTile, log);
                        if (opStorage != nullptr && !inputTiling.tiles.empty()) {
                            auto& allValues = opStorage->gatherValue(currentOp);
                            const auto& mainOutTileShape = mainOutputTile.shape;
                            const auto sameTile = [&](auto& item) {
                                auto& tiling = item.second;
                                return tiling.second.shape == mainOutTileShape &&
                                       tiling.first.tiles[0].shape == inputTiling.tiles[0].shape;
                            };
                            if (llvm::none_of(allValues, sameTile)) {
                                if (auto tilingInfoOp = mlir::dyn_cast<VPU::TilingInfoOpInterface>(currentOp)) {
                                    if (auto channelAlignOp =
                                                mlir::dyn_cast<IE::AlignedChannelsOpInterface>(currentOp)) {
                                        const auto channelDim =
                                                mainOutTileShape.size() == 5 ? DimsGroups5D::Act::C : Dims4D::Act::C;
                                        if (mainOutTileShape[channelDim] % channelAlignOp.getOutputChannelAlignment() !=
                                            0) {
                                            log.trace("calculateTilingRegions: channel alignment check failed for op @ "
                                                      "{0}, "
                                                      "tile={1}, tileNum={2}",
                                                      currentOp->getLoc(), mainOutputTile, tileNumber);
                                            return mlir::failure();
                                        }
                                    }

                                    if (!isMultiClusterCompatibleForTiling(currentOp, {mainOutputTile}, log) ||
                                        !tilingInfoOp.isSupportedTiling({mainOutputTile}, TilingMode::ISOLATED, log)) {
                                        log.trace("calculateTilingRegions: tile not supported for op @ {0}, tile={1}, "
                                                  "tileNum={2}",
                                                  currentOp->getLoc(), mainOutputTile, tileNumber);
                                        return mlir::failure();
                                    }
                                }
                            }
                        }
                    } else if (auto tilingViewLikeOp = mlir::dyn_cast<VPU::TilingViewLikeOpInterface>(currentOp)) {
                        if (!tilingViewLikeOp.isSupportedOutTile(mainOutputTile)) {
                            log.trace("calculateTilingRegions: out tile unsupported for viewOp @ {0}, tile={1}, "
                                      "tileNum={2}",
                                      currentOp->getLoc(), mainOutputTile, tileNumber);
                            return mlir::failure();
                        }
                        inputTiling = tilingViewLikeOp.backInferTileInfo(mainOutputTile, log);
                    } else {
                        VPUX_THROW("Unsupported operation type {0} for VF", currentOp->getName());
                    }
                } catch (Exception&) {
                    return mlir::failure();
                }
            }

            const auto& inputTiles = cachedInputTiling != nullptr ? cachedInputTiling->tiles : inputTiling.tiles;
            // Process each operand of the current operation
            for (const auto& op : currentOp->getOperands() | indexed) {
                const auto operand = op.value();
                const auto indexOp = op.index();

                if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(operand)) {
                    // Store block argument info
                    storage.insert(std::make_pair(arg.getArgNumber(), currentOp), tileNumber, inputTiles[indexOp]);
                    log.trace("TileInfo inserted for argument {0} tile {1}, {2}", arg.getArgNumber(), tileNumber,
                              inputTiles[indexOp]);
                    continue;
                }

                if (!fusedOps.empty() && !fusedOps.contains(operand.getDefiningOp())) {
                    continue;
                }

                // Create the tile for the operand and add it to the work queue
                const auto& oneTile = inputTiles[indexOp];
                auto inputTile = TileInfo(oneTile.shape, oneTile.offsets, oneTile.axis, mainOutputTile.isCompletedTile);
                workQueue.emplace_back(operand, std::move(inputTile), tileNumber);
            }
            if (opStorage != nullptr) {
                log.trace("TileInfo inserted for operation {0} @ {1} tile {2}, {3}", currentOp->getName(),
                          currentOp->getLoc(), tileNumber, mainOutputTile);
                // Propagate the inferred inputs before moving them; a reconvergent path may retain a larger tile.
                const std::pair<TilingInfo, TileInfo>* storedTiling = nullptr;
                if (cachedInputTiling != nullptr) {
                    storedTiling = &opStorage->insert(currentOp, tileNumber,
                                                      std::make_pair(*cachedInputTiling, std::move(mainOutputTile)));
                } else {
                    storedTiling = &opStorage->insert(
                            currentOp, tileNumber, std::make_pair(std::move(inputTiling), std::move(mainOutputTile)));
                }
                previousTilings[currentOp] = storedTiling;
            }
        }
    }

    return storage;
}

int64_t vpux::VPU::getTilingLimit(Dim axis, ArrayRef<mlir::Operation*> operations, bool tilingOnHW) {
    SmallVector<int64_t> axisLengthsOfNonChannelAlignedOps;
    SmallVector<int64_t> axisLengthsOfChannelAlignedOps;
    auto hasChannelAxis = axis == Dims4D::Act::C;
    // Using queue to traverse all ops in VF block and back-infer their tiling dims
    // The data structure pattern - {(op, tilingDim)...}
    std::queue<std::pair<mlir::Operation*, Dim>> opQueue;
    opQueue.push({operations.back(), axis});
    while (!opQueue.empty()) {
        auto curOp = opQueue.front().first;
        auto curAxis = opQueue.front().second;
        opQueue.pop();

        auto limit = getMaxNumTiles(curOp)[curAxis.ind()];
        if (curAxis.ind() >= Dims4D::Act::getSpatialDim(0).ind()) {
            if (tilingOnHW) {
                limit = divUp(limit, (MINIMUM_LENGTH_TILING * MINIMUM_LENGTH_TILING));
            } else {
                limit = std::max(limit / MINIMUM_LENGTH_TILING, int64_t(1));
            }
        }
        limit = std::min(limit, VPU::NCEInvariant::VPU_DIMENSION_LIMIT / MINIMUM_LENGTH_TILING);
        if (mlir::isa<IE::AlignedChannelsOpInterface>(curOp)) {
            axisLengthsOfChannelAlignedOps.emplace_back(limit);
        } else {
            axisLengthsOfNonChannelAlignedOps.emplace_back(limit);
        }

        // Get the next parent ops in this VF region
        for (auto input : curOp->getOperands()) {
            auto parentOp = input.getDefiningOp();
            if (parentOp != nullptr && llvm::is_contained(operations, parentOp)) {
                if (auto tilingViewLikeOp = mlir::dyn_cast<VPU::TilingViewLikeOpInterface>(curOp)) {
                    curAxis = tilingViewLikeOp.backInferTilingDim(curAxis);
                    hasChannelAxis = hasChannelAxis || curAxis == Dims4D::Act::C;
                }
                opQueue.push({parentOp, curAxis});
            }
        }
    }

    auto axisIncrement = VF::v1::getVFAxisIncrement(axis);
    if (hasChannelAxis && axis != Dims4D::Act::C) {
        // If there exists channel tiling, use the channel axis increment logic to get divisible factors
        // otherwise, use the default axis increment
        axisIncrement = VF::v1::getVFAxisIncrement(Dims4D::Act::C);
    }
    VPUX_THROW_WHEN(axisIncrement == nullptr, "Cannot get functions to get values for axis {0}", axis);

    return axisIncrement->getLimitValue(axisLengthsOfChannelAlignedOps, axisLengthsOfNonChannelAlignedOps);
}

std::optional<Dim> vpux::VPU::getVFTilingDim(ArrayRef<int64_t> tilingStrategy) {
    auto maxTiledLen = std::max_element(tilingStrategy.begin(), tilingStrategy.end());
    if (maxTiledLen != tilingStrategy.end() && *maxTiledLen != 1) {
        return Dim(std::distance(tilingStrategy.begin(), maxTiledLen));
    }
    return std::nullopt;
}

mlir::FailureOr<Dim> vpux::VPU::getVFTilingDim(ArrayRef<int64_t> tilingStrategy,
                                               ArrayRef<mlir::Operation*> operations) {
    auto dim = getVFTilingDim(tilingStrategy);
    if (dim.has_value()) {
        return dim.value();
    }

    auto allowedDims = getAllowedDims(operations, Logger::global());
    if (allowedDims.empty()) {
        return mlir::failure();
    }

    return allowedDims.front();
}

namespace {
bool isNCEWeightsOperand(mlir::Operation* op, mlir::Value operand) {
    auto nceOp = mlir::dyn_cast<VPU::NCEOpInterface>(op);
    return nceOp != nullptr && nceOp.getWeightsOperand() == operand;
}

std::optional<Dim> backInferNCEWeightsTilingDim(mlir::Operation* op, Dim outputAxis) {
    const auto is5DTensor = getShape(op->getResult(0)).size() == 5;
    const auto isTilingOnChannel = is5DTensor ? outputAxis == DimsGroups5D::Act::C : outputAxis == Dims4D::Act::C;
    if (!isTilingOnChannel) {
        return std::nullopt;
    }
    return is5DTensor ? DimsGroups5D::Filter::OC : Dims4D::Filter::OC;
}
}  // namespace

DimArr vpux::VPU::getAllowedDims(ArrayRef<mlir::Operation*> operations, Logger log, bool backInferNCEWeights) {
    DimArr allowedDims;
    auto outputOp = operations.back();
    auto outputTilingDims = getTileDimOrder(outputOp, TilingMode::ISOLATED, log);

    for (auto outputDim : outputTilingDims) {
        std::queue<std::pair<mlir::Operation*, Dim>> opQueue;
        opQueue.emplace(outputOp, outputDim);
        bool isAllowed = true;
        while (!opQueue.empty()) {
            auto curOp = opQueue.front().first;
            auto curAxis = opQueue.front().second;
            opQueue.pop();

            auto curAllowedDims = getTileDimOrder(curOp, TilingMode::ISOLATED, log);
            if (llvm::find(curAllowedDims, curAxis) == curAllowedDims.end()) {
                isAllowed = false;
                break;
            }

            if (auto tilingViewLikeOp = mlir::dyn_cast<VPU::TilingViewLikeOpInterface>(curOp)) {
                if (!tilingViewLikeOp.isSupportedTilingDim({curAxis})) {
                    isAllowed = false;
                    break;
                }
                curAxis = tilingViewLikeOp.backInferTilingDim(curAxis);
            }

            for (auto input : curOp->getOperands()) {
                auto parentOp = input.getDefiningOp();
                if (parentOp != nullptr && llvm::find(operations, parentOp) != operations.end()) {
                    auto inputAxis = curAxis;
                    // Keep NCE weights-axis back-inference opt-in for v2 only. v1 VF still uses activation-axis
                    // traversal in tiling limit/storage/cost paths, so enabling this partial remap changes v1
                    // scheduling decisions without a matching CMX model update.
                    if (backInferNCEWeights && isNCEWeightsOperand(curOp, input)) {
                        auto weightsAxis = backInferNCEWeightsTilingDim(curOp, curAxis);
                        if (!weightsAxis.has_value()) {
                            continue;
                        }
                        inputAxis = weightsAxis.value();
                    }
                    opQueue.emplace(parentOp, inputAxis);
                }
            }
        }

        if (isAllowed) {
            allowedDims.push_back(outputDim);
        }
    }

    return allowedDims;
}

// Back-infer the tiling for the given operation according to infer strategy
template <typename ArgType, typename ResultType>
ResultType vpux::VPU::backInfer(VPU::TilingViewLikeOpInterface opIf, ArgType tiling, VPU::BackInferStrategy strategy) {
    std::variant<std::function<vpux::Dim(vpux::Dim)>,
                 std::function<mlir::SmallVector<int64_t>(mlir::ArrayRef<int64_t>)>>
            variantFunc;

    switch (strategy) {
    case VPU::BackInferStrategy::TILING_DIM:
        variantFunc = std::bind(&VPU::TilingViewLikeOpInterface::backInferTilingDim, opIf, std::placeholders::_1);
        break;
    case VPU::BackInferStrategy::TILING_STRATEGY:
        variantFunc = std::bind(&VPU::TilingViewLikeOpInterface::backInferTilingStrategy, opIf, std::placeholders::_1);
        break;
    default:
        VPUX_THROW("Unsupported back-infer strategy algorithm");
    }

    return std::get<std::function<ResultType(ArgType)>>(variantFunc)(tiling);
}

// Template method for inputs tiling dim (or strategy) back-infer
// Infer logic is decided by the passed strategy
// opTilingMap - record all ops in VF block and their tiling dims (or strategies) when back-infer given outputTiling
template <typename ArgType, typename ResultType, typename VFConfigType>
mlir::FailureOr<SmallVector<ResultType>> vpux::VPU::backInferVFTiling(
        VFConfigType& vfConfig, ArgType outputTiling, BackInferStrategy strategy,
        std::unordered_map<mlir::Operation*, ResultType>& opTilingMap) {
    // Vector index is the operand index in the VF op
    SmallVector<ResultType> inputTilings(vfConfig.getSubgraph().getNumOperands(), ResultType(outputTiling));
    auto vfOps = vfConfig.getVFOperations();
    VPUX_THROW_WHEN(vfConfig.getOutputs().empty(), "No output operation in VF block {0}", vfConfig.getSubgraph());
    auto outputOp = vfConfig.getOutputs().front();

    // Using queue to traverse all ops in VF block and back-infer their tiling dims (strategies)
    // The data structure pattern like {(op, tilingDims)...}
    std::queue<std::pair<mlir::Operation*, ResultType>> opQueue;
    opQueue.push({outputOp, ResultType(outputTiling)});
    while (!opQueue.empty()) {
        auto curOp = opQueue.front().first;
        auto curTiling = opQueue.front().second;
        opQueue.pop();

        opTilingMap[curOp] = curTiling;

        if (auto tilingViewLikeOp = mlir::dyn_cast<VPU::TilingViewLikeOpInterface>(curOp)) {
            if (!tilingViewLikeOp.isSupportedTilingDim(curTiling)) {
                return mlir::failure();
            }
            curTiling = VPU::backInfer<ArgType, ResultType>(tilingViewLikeOp, curTiling, strategy);
        }

        for (auto operand : curOp->getOperands()) {
            auto inputTiling = curTiling;
            // v1 does not have full weights-axis support across tiling limit/storage/cost calculation; apply this
            // remap only for v2, where the merge flow opts into the corresponding NCE weights handling.
            // Strategy-level back-inference would need a full filter-space tiling strategy remap, not this axis helper.
            if constexpr (std::is_same_v<ResultType, vpux::Dim> &&
                          std::is_same_v<VFConfigType, VPU::VF::v2::VFConfig>) {
                if (isNCEWeightsOperand(curOp, operand)) {
                    auto weightsAxis = backInferNCEWeightsTilingDim(curOp, curTiling);
                    if (!weightsAxis.has_value()) {
                        continue;
                    }
                    inputTiling = weightsAxis.value();
                }
            }
            if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(operand)) {
                inputTilings[arg.getArgNumber()] = inputTiling;
            }

            auto parentOp = operand.getDefiningOp();
            if (llvm::find(vfOps, parentOp) != vfOps.end()) {
                opQueue.push({parentOp, inputTiling});
            }
        }
    }

    return inputTilings;
}

template <typename VFConfigType>
mlir::FailureOr<SmallVector<vpux::Dim>> vpux::VPU::backInferVFTilingDim(
        VFConfigType& config, vpux::Dim outputDim, std::unordered_map<mlir::Operation*, vpux::Dim>& opDimMap) {
    return backInferVFTiling<vpux::Dim, vpux::Dim, VFConfigType>(config, outputDim, BackInferStrategy::TILING_DIM,
                                                                 opDimMap);
}

VPU::VerticalFusionOp vpux::VPU::fuseOpsInBlock(mlir::OpBuilder& rewriter, VPU::VerticalFusionOp vfOp,
                                                mlir::Operation* prevOp, mlir::ArrayAttr tilingInfo /*nullptr*/,
                                                bool isManualConfigured /*false*/) {
    SmallVector<mlir::Operation*> prevOperations;
    auto prevOperands = prevOp->getOperands();
    SmallVector<mlir::Value> prevBlockArgs = prevOp->getOperands();
    mlir::Operation* lastOp = prevOp;
    const auto getOpPointer = [](auto& op) -> mlir::Operation* {
        return &op;
    };
    if (auto prevBlock = mlir::dyn_cast<VPU::VerticalFusionOp>(prevOp)) {
        prevBlockArgs.clear();
        llvm::copy(prevBlock.getBody()->getOperations() | transformed(getOpPointer),
                   std::back_inserter(prevOperations));
        llvm::copy(prevBlock.getBody()->getArguments(), std::back_inserter(prevBlockArgs));
        lastOp = prevBlock.getBody()->getTerminator()->getOperands().back().getDefiningOp();
    } else {
        prevOperations.push_back(prevOp);
    }

    mlir::DenseMap<size_t, size_t> lastOpArgMapper;
    SmallVector<size_t> argNumCurrentOp;
    mlir::DenseMap<size_t, size_t> opArgMapper;
    const auto bodyBuilder = [&](mlir::OpBuilder& builder, mlir::Location loc, mlir::ValueRange blockArgs) {
        mlir::IRMapping mapper;

        const auto curBlockArgs = vfOp.getBody()->getArguments();

        // map new operands with previous ones for both blocks
        for (size_t i = 0; i < blockArgs.size(); ++i) {
            if (i < prevBlockArgs.size()) {
                // map operands of first block with current ones
                mapper.map(prevBlockArgs[i], blockArgs[i]);

                // in case there is operand in second block which also
                // can be mapped with this operands - map them too
                if (opArgMapper.count(i) != 0) {
                    mapper.map(curBlockArgs[opArgMapper[i]], blockArgs[i]);
                }
            } else {
                // map other operands
                if (argNumCurrentOp.size() > i - prevBlockArgs.size() &&
                    curBlockArgs.size() > argNumCurrentOp[i - prevBlockArgs.size()]) {
                    mapper.map(curBlockArgs[argNumCurrentOp[i - prevBlockArgs.size()]], blockArgs[i]);
                }
                if (opArgMapper.count(i) != 0) {
                    mapper.map(curBlockArgs[opArgMapper[i]], blockArgs[i]);
                }
            }
        }

        SmallVector<mlir::Value> newResults;

        const auto copyOps = [&](const auto& operations) {
            for (auto* op : operations) {
                if (!mlir::isa<VPU::YieldOp>(op)) {
                    auto* clonedOp = builder.clone(*op, mapper);
                    if (op == lastOp && !lastOpArgMapper.empty()) {
                        for (auto [argIndex, resultIndex] : lastOpArgMapper) {
                            if (op->getNumResults() > resultIndex) {
                                mapper.map(curBlockArgs[argIndex], clonedOp->getResult(resultIndex));
                            }
                        }
                    }
                } else {
                    for (auto operand : op->getOperands()) {
                        if (operand.getDefiningOp() != lastOp) {
                            newResults.push_back(mapper.lookupOrDefault(operand));
                        }
                    }
                }
            }
        };

        copyOps(prevOperations);
        copyOps(vfOp.getBody()->getOperations() | transformed(getOpPointer));

        VPU::YieldOp::create(builder, loc, newResults);
    };

    SmallVector<mlir::Value> newOperands(prevOperands.begin(), prevOperands.end());

    VPUX_THROW_WHEN(lastOp == nullptr, "Couldn't find last operation in region {0}", prevOp);

    // for all operands in current region
    // sort them in following baskets
    // argNumLastOp - if operand is previous region
    // argNumCurrentOp - arguments of current region
    // opArgMapper - in case operand is already in the list,
    // map this operand and argument of current block in order to
    // create right correlation
    for (auto arg : vfOp.getBody()->getArguments()) {
        auto operand = vfOp.getOperand(arg.getArgNumber());
        if (operand.getDefiningOp() == prevOp) {
            auto opResult = mlir::dyn_cast<mlir::OpResult>(operand);
            VPUX_THROW_WHEN(opResult == nullptr || opResult.getOwner() != prevOp,
                            "Value is not produced by the expected op");
            const unsigned resultIdx = opResult.getResultNumber();
            lastOpArgMapper[arg.getArgNumber()] = resultIdx;
        } else {
            const auto value = llvm::find(newOperands, operand);
            if (value == newOperands.end()) {
                newOperands.push_back(operand);
                argNumCurrentOp.push_back(arg.getArgNumber());
            } else {
                opArgMapper[std::distance(newOperands.begin(), value)] = arg.getArgNumber();
            }
        }
    }

    if (tilingInfo == nullptr) {
        tilingInfo = vfOp.getTilingStrategy();
    }
    mlir::UnitAttr isManualConfiguredAttr = isManualConfigured ? mlir::UnitAttr::get(vfOp.getContext()) : nullptr;
    return VPU::VerticalFusionOp::create(rewriter, vfOp.getLoc(), vfOp->getResultTypes(), newOperands, bodyBuilder,
                                         tilingInfo, isManualConfiguredAttr);
}

VPU::VerticalFusionOp vpux::VPU::fuseOpsInBlock(mlir::RewriterBase& rewriter, ArrayRef<VPU::VerticalFusionOp> ops,
                                                mlir::ArrayAttr tilingInfo /*nullptr*/,
                                                bool isManualConfigured /*false*/) {
    VPUX_THROW_WHEN(ops.size() <= 1, "Cannot fuse VF op list with size {0}", ops.size());

    auto mergedOp = ops.back();
    bool isMergedOpTemporary = false;
    for (size_t i = ops.size() - 1; i > 0; --i) {
        auto oldMergedOp = mergedOp;
        auto prevVFOp = ops[i - 1];
        rewriter.setInsertionPoint(mergedOp);
        mergedOp =
                vpux::VPU::fuseOpsInBlock(rewriter, mergedOp, prevVFOp.getOperation(), tilingInfo, isManualConfigured);
        if (mergedOp == nullptr) {
            if (oldMergedOp != ops.back()) {
                rewriter.eraseOp(oldMergedOp);
            }
            return nullptr;
        }

        if (isMergedOpTemporary && oldMergedOp != ops.back()) {
            rewriter.eraseOp(oldMergedOp);
        }
        isMergedOpTemporary = true;
    }

    return mergedOp;
}

// fuseSingleViewOpsChainInBlock is needed when the predecessor is a linear chain of pure
// view-like ops (e.g. Reshape -> MemPermute -> QuantizeCast) rather than a single op or an
// existing VPU::VerticalFusionOp. Avoid calling fuseOpsInBlock in a loop; it causes spurious
// intermediate VF blocks that corrupt the IR.
//
// Procedure:
//   1. Validates adjacency so every pair is a true producer-consumer link.
//   2. Collects external inputs of the whole chain as new VF block arguments in one pass,
//      avoiding duplicate operand entries.
//   3. Clones the chain ops in topological order (farthest first) before cloning vfOp's body,
//      so SSA dominance is maintained in the new block.
//   4. Replaces old VF block arguments that were fed by chain outputs with the cloned results,
//      while external-operand arguments are re-wired to the corresponding new block arguments.
VPU::VerticalFusionOp vpux::VPU::fuseSingleViewOpsChainInBlock(mlir::OpBuilder& rewriter, VPU::VerticalFusionOp vfOp,
                                                               ArrayRef<mlir::Operation*> prevOpChain,
                                                               mlir::ArrayAttr tilingInfo /*nullptr*/,
                                                               bool isManualConfigured /*false*/) {
    VPUX_THROW_WHEN(prevOpChain.empty(), "Cannot fuse an empty producer chain into {0}", vfOp);

    // Validate that each adjacent pair forms one producer-consumer link in the chain.
    for (size_t i = 0; i + 1 < prevOpChain.size(); ++i) {
        auto* childOp = prevOpChain[i];
        auto* parentOp = prevOpChain[i + 1];
        const auto isLinked = llvm::any_of(childOp->getOperands(), [&](mlir::Value operand) {
            return operand.getDefiningOp() == parentOp;
        });
        VPUX_THROW_WHEN(!isLinked, "Invalid producer chain: op {0} is not fed by op {1}", childOp->getName(),
                        parentOp->getName());
    }

    const auto isOpInChain = [&](mlir::Operation* op) {
        return llvm::is_contained(prevOpChain, op);
    };

    // Clone from farthest producer to the one closest to vfOp.
    SmallVector<mlir::Operation*> chainOps(prevOpChain.begin(), prevOpChain.end());
    std::reverse(chainOps.begin(), chainOps.end());

    SmallVector<mlir::Value> newOperands;
    mlir::DenseMap<mlir::Value, size_t> operandToIdx;
    const auto appendOperand = [&](mlir::Value operand) {
        if (operandToIdx.count(operand) == 0) {
            operandToIdx[operand] = newOperands.size();
            newOperands.push_back(operand);
        }
    };

    // 1) Collect chain external inputs.
    for (auto* op : chainOps) {
        for (auto operand : op->getOperands()) {
            if (!isOpInChain(operand.getDefiningOp())) {
                appendOperand(operand);
            }
        }
    }

    // 2) Collect current VF external inputs and remember which block args are fed by chain values.
    SmallVector<size_t> vfArgNumsFromChain;
    vfArgNumsFromChain.reserve(vfOp.getBody()->getNumArguments());
    mlir::DenseMap<size_t, mlir::Value> vfArgToChainValue;
    mlir::DenseMap<size_t, size_t> vfArgToExternalOperandIdx;
    for (auto arg : vfOp.getBody()->getArguments()) {
        const auto argNum = arg.getArgNumber();
        const auto operand = vfOp.getOperand(argNum);
        if (isOpInChain(operand.getDefiningOp())) {
            vfArgNumsFromChain.push_back(argNum);
            vfArgToChainValue[argNum] = operand;
            continue;
        }
        appendOperand(operand);
        vfArgToExternalOperandIdx[argNum] = operandToIdx[operand];
    }

    const auto bodyBuilder = [&](mlir::OpBuilder& builder, mlir::Location loc, mlir::ValueRange blockArgs) {
        mlir::IRMapping mapper;
        const auto curBlockArgs = vfOp.getBody()->getArguments();

        // Map newly created block arguments back to original external values.
        for (size_t i = 0; i < newOperands.size(); ++i) {
            mapper.map(newOperands[i], blockArgs[i]);
        }

        // Clone the whole producer chain first.
        for (auto* op : chainOps) {
            if (!mlir::isa<VPU::YieldOp>(op)) {
                builder.clone(*op, mapper);
            }
        }

        // Map old VF block args that were connected to the chain to cloned chain results.
        for (auto argNum : vfArgNumsFromChain) {
            mapper.map(curBlockArgs[argNum], mapper.lookupOrDefault(vfArgToChainValue[argNum]));
        }

        // Map old VF block args that were external operands.
        for (const auto& item : vfArgToExternalOperandIdx) {
            mapper.map(curBlockArgs[item.first], blockArgs[item.second]);
        }

        SmallVector<mlir::Value> newResults;
        const auto getOpPointer = [](auto& op) -> mlir::Operation* {
            return &op;
        };
        for (auto* op : vfOp.getBody()->getOperations() | transformed(getOpPointer)) {
            if (!mlir::isa<VPU::YieldOp>(op)) {
                builder.clone(*op, mapper);
                continue;
            }
            for (auto operand : op->getOperands()) {
                newResults.push_back(mapper.lookupOrDefault(operand));
            }
        }

        VPU::YieldOp::create(builder, loc, newResults);
    };

    if (tilingInfo == nullptr) {
        tilingInfo = vfOp.getTilingStrategy();
    }
    mlir::UnitAttr isManualConfiguredAttr = isManualConfigured ? mlir::UnitAttr::get(vfOp.getContext()) : nullptr;
    return VPU::VerticalFusionOp::create(rewriter, vfOp.getLoc(), vfOp->getResultTypes(), newOperands, bodyBuilder,
                                         tilingInfo, isManualConfiguredAttr);
}

bool vpux::VPU::isSpatialTiling(ArrayRef<int64_t> strategy) {
    if (strategy.size() <= Dims4D::Act::numSpatialDims) {
        return false;
    }

    for (auto index : irange(Dims4D::Act::numSpatialDims)) {
        if (strategy[Dims4D::Act::getSpatialDim(index).ind()] > 1) {
            return true;
        }
    }
    return false;
};

mlir::Operation* vpux::VPU::findParent(mlir::Value operand) {
    auto producerOut = findProducerValue(operand);
    return producerOut != nullptr ? producerOut.getDefiningOp() : nullptr;
}

mlir::OpResult vpux::VPU::findProducerValue(mlir::Value operand) {
    auto producerValue = mlir::dyn_cast_if_present<mlir::OpResult>(operand);
    while (producerValue != nullptr && isPureViewOp(producerValue.getOwner())) {
        auto parent = producerValue.getOwner();
        producerValue = mlir::dyn_cast_if_present<mlir::OpResult>(parent->getOperand(0));
    }

    return producerValue;
}

SmallVector<mlir::OpOperand*> vpux::VPU::findUses(mlir::Operation* operation) {
    SmallVector<mlir::OpOperand*> uses;

    for (auto& use : operation->getUses()) {
        if (!isPureViewOp(use.getOwner())) {
            uses.emplace_back(&use);
            continue;
        }

        auto usersBelow = findUses(use.getOwner());
        if (!usersBelow.empty()) {
            llvm::copy(usersBelow, std::back_inserter(uses));
        }
    }

    return uses;
}

// Previous operation will be scheduled early when:
// 1. Previous operation inputs are all from network inputs
// 2. Next operation inputs are not all from network inputs
// This function detect below case:
// VF1 input is from network input, it will be scheduled very early
// VF3 has input from VF2, it has scheduling dependency with VF2
// Therefore, VF1 will be scheduled much earlier than VF3
// There will be a spilling between VF1 and VF3 even though VF1 is a CMX operation
/*
    BlockArg    ...
        |        |
       VF1      VF2
        \       /
           VF3
            |
*/
bool vpux::VPU::isPrevOperationEarlyScheduled(mlir::Operation* prevOp, mlir::Operation* nextOp) {
    auto areOperandsFromNetworkInputs = [&](mlir::Operation* operation) {
        return llvm::all_of(operation->getOperands(), [&](mlir::Value operand) {
            auto parentOp = findParent(operand);
            return parentOp == nullptr;
        });
    };

    // Check if previous operation inputs are all from network inputs
    if (!areOperandsFromNetworkInputs(prevOp)) {
        return false;
    }

    // Check if any other input of the next operation is not from network input
    for (auto vfOperand : nextOp->getOperands()) {
        auto parentOp = findParent(vfOperand);
        if (parentOp == prevOp) {
            continue;
        }

        if (parentOp != nullptr) {
            return true;
        }
    }

    return false;
}

bool vpux::VPU::spillingCopyOpsCanBeOverlapped(config::ArchKind arch) {
    return getDMAChannelsWithIndependentLinkAgents(arch) !=
           SmallVector<VPUIP::DmaChannelType>{VPUIP::DmaChannelType::NOT_SPECIFIED};
}

VFMergeCostMode vpux::VPU::getVFMergeCostMode(mlir::Operation* op) {
    return config::isPowerOptimized(op) ? VFMergeCostMode::POWER : VFMergeCostMode::PERFORMANCE;
}

bool vpux::VPU::isOpTiled(mlir::Operation* op) {
    if (op == nullptr) {
        return false;
    }
    if (!op->hasAttr(vpux::tilingStrategy)) {
        return false;
    }
    const auto tilingDims = parseIntArrayAttr<int64_t>(mlir::cast<mlir::ArrayAttr>(op->getAttr(vpux::tilingStrategy)));
    return llvm::any_of(tilingDims, [](auto value) {
        return value != 1;
    });
}

bool vpux::VPU::onlySupportPartialTilingDims(vpux::VPU::TilingViewLikeOpInterface viewOp) {
    auto inputRank = mlir::cast<vpux::NDTypeInterface>(viewOp->getOperand(0).getType()).getRank();
    auto outputRank = mlir::cast<vpux::NDTypeInterface>(viewOp->getResult(0).getType()).getRank();
    if (inputRank != outputRank) {
        return true;
    }

    auto dims = DimsOrder::fromValue(viewOp->getResult(0)).toPermutation();
    return llvm::any_of(dims, [&](auto dim) {
        return !viewOp.isSupportedTilingDim({dim});
    });
};

SmallVector<mlir::Operation*> vpux::VPU::getParentViewLikeOpsInVF(mlir::Operation* operation) {
    SmallVector<mlir::Operation*> parents;
    for (auto operand : operation->getOperands()) {
        auto parentOp = operand.getDefiningOp();
        if (parentOp != nullptr && VPU::isPureViewOp(parentOp)) {
            parents.push_back(parentOp);
            parents.append(getParentViewLikeOpsInVF(parentOp));
        }
    }
    llvm::sort(parents, [](auto op1, auto op2) {
        return op1->isBeforeInBlock(op2);
    });
    return parents;
}

VPU::DistributedTensorType vpux::VPU::inferDistributedTypeThroughViewOps(VPU::DistributedTensorType srcType,
                                                                         ArrayRef<mlir::Operation*> viewOps) {
    vpux::NDTypeInterface type =
            vpux::getTensorType(srcType.getShape(), srcType.getElementType(), srcType.getDimsOrder(),
                                srcType.getMemSpace(), getBounds(srcType), getDynamicDimsMask(srcType));
    auto getDataShape = [](vpux::NDTypeInterface type) {
        if (auto sparseType = mlir::dyn_cast<VPU::SparseTensorType>(type)) {
            auto ndType = mlir::cast<vpux::NDTypeInterface>(sparseType.getData());
            return ndType.getShape();
        }
        return type.getShape();
    };

    auto isViewOpSizeChanged = [&](mlir::Operation* op) {
        auto inType = mlir::cast<vpux::NDTypeInterface>(op->getOperand(0).getType());
        auto outType = mlir::cast<vpux::NDTypeInterface>(op->getResult(0).getType());

        return getDataShape(inType) != getDataShape(outType) && inType.getElemTypeSize() == outType.getElemTypeSize() &&
               inType.getDimsOrder() == outType.getDimsOrder();
    };

    auto distribution = VPU::DistributionInfo::getClassFromAttr(srcType.getDistribution());
    for (auto viewOp : viewOps) {
        if (auto distCastOp = mlir::dyn_cast<VPU::DistributedCastOpInterface>(viewOp)) {
            auto castedTypeWithDistribution = distCastOp.inferCastedTypeAndDistribution(type, distribution);
            if (mlir::failed(castedTypeWithDistribution)) {
                return nullptr;
            }
            type = mlir::cast<vpux::NDTypeInterface>(castedTypeWithDistribution.value().first);
            distribution = castedTypeWithDistribution.value().second;
            continue;
        } else if (isViewOpSizeChanged(viewOp) && VPU::isDistributionWithExplicitShapesAndOffsets(distribution)) {
            // handle slice-like ops with size change, e.g. Slice
            auto sliceInShape = getDataShape(viewOp->getOperand(0).getType());
            auto sliceOutShape = getDataShape(viewOp->getResult(0).getType());

            const auto sliceDims = IE::getDiffInOutSizeDims(sliceInShape, sliceOutShape);
            if (VPU::isSegmentedLikeDistributionMode(type, distribution)) {
                // Skip for segmented-like distribution and the size change is on the distributed dim,
                auto tilingDim = Dim(VPU::getDistributedTilingAxis(distribution.getNumTiles()));
                if (llvm::is_contained(sliceDims, tilingDim)) {
                    return nullptr;
                }
            }

            auto possibleDistribution = VPU::DistributionInfo::getAttrFromClass(viewOp->getContext(), distribution);
            auto newDistributionAttr = VPU::updateSliceLikeOpsAlignment(viewOp->getContext(), type.getShape(),
                                                                        sliceOutShape, possibleDistribution);
            auto explicitDistribution = VPU::getExplicitDistrAttrForSliceLikeOps(
                    newDistributionAttr, sliceOutShape, type.getShape().raw(), viewOp->getContext());
            distribution = VPU::DistributionInfo::getClassFromAttr(explicitDistribution);
            type = mlir::cast<vpux::NDTypeInterface>(viewOp->getResult(0).getType());
            continue;
        }
    }

    TensorDistributionMap distributionMap;
    distributionMap.insert(std::make_pair(type, distribution));
    return mlir::cast<VPU::DistributedTensorType>(getDistributedTypeFromDistributionMap(type, distributionMap));
};

SmallVector<mlir::BlockArgument> vpux::VPU::getLinkedArgumentsBetweenVFOps(VerticalFusionOp currentOp,
                                                                           VPU::VerticalFusionOp prevOp) {
    SmallVector<mlir::BlockArgument> linkedArgs;
    linkedArgs.reserve(currentOp.getBody()->getNumArguments());
    for (auto blockArg : currentOp.getBody()->getArguments()) {
        auto operand = currentOp.getOperand(blockArg.getArgNumber());
        if (operand.getDefiningOp() == prevOp.getOperation()) {
            linkedArgs.push_back(blockArg);
        }
    }
    return linkedArgs;
}

// Explicit instantiation of the template function for V1/V2 VFConfig
template mlir::FailureOr<SmallVector<vpux::Dim>> vpux::VPU::backInferVFTilingDim<vpux::VPU::VF::v1::VFConfig>(
        vpux::VPU::VF::v1::VFConfig& config, vpux::Dim outputDim,
        std::unordered_map<mlir::Operation*, vpux::Dim>& opDimMap);

template mlir::FailureOr<SmallVector<vpux::Dim>> vpux::VPU::backInferVFTilingDim<vpux::VPU::VF::v2::VFConfig>(
        vpux::VPU::VF::v2::VFConfig& config, vpux::Dim outputDim,
        std::unordered_map<mlir::Operation*, vpux::Dim>& opDimMap);
