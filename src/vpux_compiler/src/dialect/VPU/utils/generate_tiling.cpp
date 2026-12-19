//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/generate_tiling.hpp"
#include <vpux/compiler/dialect/VPUIP/utils/convert_to_dma_utils.hpp>
#include "vpux/compiler/core/attributes/dim.hpp"
#include "vpux/compiler/core/tiling.hpp"
#include "vpux/compiler/dialect/IE/utils/dynamic_shape_utils.hpp"
#include "vpux/compiler/dialect/Shave/IR/ops/meta-ops.hpp"
#include "vpux/compiler/dialect/Shave/IR/ops_interfaces.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/dpu.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/internal.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/normalization.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/recurrent.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops_interfaces.hpp"
#include "vpux/compiler/dialect/VPU/utils/cost_model/cost_model.hpp"
#include "vpux/compiler/dialect/VPU/utils/dilated_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/distributed_tensor_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/manual_strategy_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/nce_reduce_output_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/nce_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/se_roll_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/sparsity_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/tiling_algorithm/tiling_context.hpp"
#include "vpux/compiler/dialect/VPUIP/interfaces/dpu_tiler.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/utils.hpp"
#include "vpux/compiler/dialect/config/IR/utils.hpp"
#include "vpux/compiler/dialect/config/utils/config_option_utils.hpp"
#include "vpux/compiler/dialect/const/ops.hpp"
#include "vpux/compiler/dialect/core/types.hpp"
#include "vpux/compiler/utils/rewriter.hpp"
#include "vpux/utils/core/error.hpp"
#include "vpux/utils/core/numeric.hpp"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/TypeSwitch.h>
#include <mlir/IR/IRMapping.h>

#include "vpux/compiler/dialect/VPU/interfaces/strategies.hpp"

namespace vpux {
namespace VPU {

namespace {

// Repeated tiling of the same axis needs a unique index for each (existing index, new index) pair.
// Existing refers to earlier tiling stages; new refers to the current tiling stage, not a different axis.
// Cantor pairing avoids needing the new tile count: (2, 0), (2, 1), (2, 2) map to 3, 7, 12.
// These indices are grouping labels, not offsets or execution order. Gaps are allowed:
// the tiling loop builder groups equal coordinates and keeps first-appearance order in the IR.
int64_t combineNestedTileIndices(int64_t existingIndex, int64_t newIndex) {
    const auto sum = checked_cast<uint64_t>(existingIndex) + checked_cast<uint64_t>(newIndex);
    VPUX_THROW_WHEN(sum > checked_cast<uint64_t>(std::numeric_limits<int64_t>::max() / (sum + 1)),
                    "Nested tile coordinate is too large to flatten");
    const auto combined = sum * (sum + 1) / 2 + checked_cast<uint64_t>(newIndex);
    VPUX_THROW_WHEN(combined > checked_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                    "Nested tile coordinate is too large to flatten");
    return checked_cast<int64_t>(combined);
}

// Preserve coordinates from earlier tiling stages when tiling again within the same loop group.
// Keep distinct axes separately: existing {C: 2} and new {H: 1} produce {C: 2, H: 1}.
// For repeated axes, use Cantor pairing: existing C index 2 and new C index 1 produce C label 7, not 2 + 1.
// Store the resulting axis/index pairs in increasing axis order.
TileCoordinate composeTileCoordinates(TileCoordinateAttr existingCoordinate, TileCoordinate newCoordinate) {
    if (existingCoordinate == nullptr) {
        return newCoordinate;
    }

    const auto existingAxes = existingCoordinate.getAs<mlir::DenseI64ArrayAttr>("axes");
    const auto existingIndices = existingCoordinate.getAs<mlir::DenseI64ArrayAttr>("indices");
    VPUX_THROW_UNLESS(
            existingAxes != nullptr && existingIndices != nullptr && existingAxes.size() == existingIndices.size(),
            "Malformed existing tile coordinate");

    TileCoordinate result;
    for (const auto [axis, index] : llvm::zip_equal(existingAxes.asArrayRef(), existingIndices.asArrayRef())) {
        result.values.emplace_back(Dim(axis), index);
    }
    for (const auto& [axis, index] : newCoordinate.values) {
        const auto existingAxis = llvm::find_if(result.values, [tileAxis = axis](const auto& value) {
            return value.first == tileAxis;
        });
        if (existingAxis == result.values.end()) {
            result.values.emplace_back(axis, index);
        } else {
            existingAxis->second = combineNestedTileIndices(existingAxis->second, index);
        }
    }
    llvm::sort(result.values, [](const auto& lhs, const auto& rhs) {
        return lhs.first.ind() < rhs.first.ind();
    });
    return result;
}

}  // namespace

// Operations with the same tiling loop ID must use the same rule for numbering tiles.
// For example, splitting C tile 0 into two tiles gives labels 0 and 2 using Cantor pairing.
// Another operation in that loop may still have C label 2 and no further tiling on C.
// Without this update, the loop builder would treat both operations labeled 2 as computing the same tile.
// Pair the unchanged operation's old label with 0: (2, 0) becomes 3, so the labels no longer match.
void normalizeRetainedTileCoordinates(mlir::Operation* funcOp, bool enableSCFTiling) {
    llvm::DenseMap<mlir::Attribute, llvm::SmallDenseSet<int64_t>> nestedAxesByLoop;
    // First, find which axes will be split again by general tiling in each tiling loop.
    // SCF tiling does not pair tile labels, so SCF operations do not add axes here.
    // Read all tiling strategies before the tiling rewrite removes them.
    funcOp->walk([&](VPU::TilingBuilderOpInterface op) {
        const auto loopIndex = op->getAttr(TILING_LOOP_INDEX_ATTR_NAME);
        const auto coordinate = getLoopAttributes(op).loopTileCoord;
        const auto strategyAttr = op->getAttrOfType<mlir::ArrayAttr>(tilingStrategy);
        if (loopIndex == nullptr || coordinate == nullptr || strategyAttr == nullptr ||
            op->hasAttr(VF_LOOP_INDEX_ATTR_NAME) || usesSCFTiling(op.getOperation(), enableSCFTiling)) {
            return;
        }
        const auto strategy = parseIntArrayAttr<int64_t>(strategyAttr);
        const auto axes = coordinate.getAs<mlir::DenseI64ArrayAttr>("axes");
        VPUX_THROW_UNLESS(axes != nullptr, "Malformed existing tile coordinate");
        for (const auto axis : axes.asArrayRef()) {
            VPUX_THROW_UNLESS(axis >= 0 && checked_cast<size_t>(axis) < strategy.size(),
                              "Tile coordinate axis is outside the tiling strategy");
            if (strategy[axis] > 1) {
                nestedAxesByLoop[loopIndex].insert(axis);
            }
        }
    });

    if (nestedAxesByLoop.empty()) {
        return;
    }

    // Next, update operations in those loops that do not split an affected axis.
    // This includes SCF operations, operations with no tiling strategy, all tile counts equal to 1,
    // or tiling only on other axes.
    // Pair each affected axis's old label with 0; leave other axes and VF operations unchanged.
    // General-tiling operations that split an affected axis keep the old label here; the rewrite pairs it with each new
    // index.
    funcOp->walk([&](mlir::Operation* op) {
        const auto loop = nestedAxesByLoop.find(op->getAttr(TILING_LOOP_INDEX_ATTR_NAME));
        const auto coordinate = getLoopAttributes(op).loopTileCoord;
        if (loop == nestedAxesByLoop.end() || coordinate == nullptr || op->hasAttr(VF_LOOP_INDEX_ATTR_NAME)) {
            return;
        }
        const auto strategyAttr = op->getAttrOfType<mlir::ArrayAttr>(tilingStrategy);
        const auto strategy =
                strategyAttr == nullptr ? SmallVector<int64_t>{} : parseIntArrayAttr<int64_t>(strategyAttr);
        const auto usesGeneralTiling = strategyAttr != nullptr && mlir::isa<VPU::TilingBuilderOpInterface>(op) &&
                                       !usesSCFTiling(op, enableSCFTiling);
        const auto axes = coordinate.getAs<mlir::DenseI64ArrayAttr>("axes");
        VPUX_THROW_UNLESS(axes != nullptr, "Malformed existing tile coordinate");
        TileCoordinate unsplitCoordinate;
        for (const auto axis : axes.asArrayRef()) {
            const auto splitsAxis = usesGeneralTiling && axis >= 0 && checked_cast<size_t>(axis) < strategy.size() &&
                                    strategy[axis] > 1;
            if (loop->second.contains(axis) && !splitsAxis) {
                unsplitCoordinate.values.emplace_back(Dim(axis), 0);
            }
        }
        if (!unsplitCoordinate.values.empty()) {
            op->setAttr(LOOP_TILE_COORD,
                        getTileCoordinateAttr(op->getContext(), composeTileCoordinates(coordinate, unsplitCoordinate)));
        }
    });
}

mlir::FailureOr<OutputTiling> getLayerTilingStrategy(VPU::TilingBuilderOpInterface origOp, bool enablePrefetchTiling,
                                                     TilingMode& mode, Logger log) {
    log.trace("getLayerTilingStrategy for op '{0}' at '{1}'", origOp->getName(), origOp->getLoc());

    log.nest().trace("Enable Prefetch Tiling: {0}", enablePrefetchTiling);

    const auto tilingModeOpt = VPU::getTilingMode(origOp.getOperation(), enablePrefetchTiling, nullptr, log);
    if (!tilingModeOpt.has_value()) {
        return mlir::failure();
    }

    mode = tilingModeOpt.value().first;

    log.nest().trace("Assigning {0} tiling strategy", getTilingModeStr(mode));
    return origOp.getTilingStrategy(mode, log.nest());
}

mlir::LogicalResult checkAndAlignActInputTiling(vpux::VPU::NCEOpInterface nceOp, InputTiling& inputTiling,
                                                vpux::Logger log) {
    auto origInputType = mlir::cast<vpux::NDTypeInterface>(nceOp->getOperand(0).getType());
    // use effective sparse output type to reduce the validation for the input sparse type.
    const auto inType = mlir::isa<VPU::SparseTensorType>(origInputType)
                                ? mlir::cast<NDTypeInterface>(VPU::getEffectiveSparseOutputType(origInputType))
                                : origInputType;

    auto tiledInputType = inType.extractDenseTile(inputTiling.tiles[0].offsets, inputTiling.tiles[0].shape);
    if (mlir::succeeded(nceOp.verifyInputType(tiledInputType))) {
        return mlir::success();
    }
    log.trace("Inferred activation input tiling {0} is invalid for {1}", inputTiling.tiles[0], nceOp->getName());

    log.nest().trace("Trying to increase tile size on the width dimension, up to the kernel width stride");
    auto stride = nceOp.getStridesVal()[Dims4D::Strides::X.ind()];  // get W side strides
    int64_t bias = 0;
    auto newInputActTiling = inputTiling.tiles[0];
    while (++bias < stride) {
        auto alignedShape =
                Shape({inputTiling.tiles[0].shape[Dims4D::Act::N], inputTiling.tiles[0].shape[Dims4D::Act::C],
                       inputTiling.tiles[0].shape[Dims4D::Act::H], inputTiling.tiles[0].shape[Dims4D::Act::W] + bias});
        newInputActTiling = TileInfo(alignedShape, inputTiling.tiles[0].offsets, inputTiling.tiles[0].axis);
        auto newInputActType = inType.extractDenseTile(newInputActTiling.offsets, newInputActTiling.shape);
        if (mlir::succeeded(nceOp.verifyInputType(newInputActType))) {
            inputTiling.tiles[0] = std::move(newInputActTiling);
            log.nest(2).trace("Input tiling is corrected to {0}", inputTiling.tiles[0]);
            return mlir::success();
        }
    }
    log.nest(2).trace("Could not find aligned input tile by increasing the last dimension");

    // It is possible for the input channels alignment to be different from the output channels alignment, if the
    // autopad feature is enabled. For this reason, ensure the input tile still satisfies the alignment requirements of
    // the operation
    if (auto alignedOp = mlir::dyn_cast<IE::AlignedChannelsOpInterface>(nceOp.getOperation())) {
        // NCEPermute represents a special case where the input and output data are reinterpreted, so that a spatial
        // dimension is treated as the inner-most dimension. As such, aligning the input channels is not necessary
        if (mlir::isa<VPU::NCEPermuteOp>(nceOp.getOperation())) {
            return mlir::success();
        }

        const auto channelAlignment = alignedOp.getInputChannelAlignment();
        const auto inChannelsTile = inputTiling.tiles[0].shape[Dims4D::Act::C];
        if (inChannelsTile % channelAlignment != 0) {
            log.nest().trace("Trying to align input tile channel dimension, based on alignment requirements");
            const auto alignedInChannelsTile = alignValUp(inChannelsTile, channelAlignment);
            if (alignedInChannelsTile > inType.getShape()[Dims4D::Act::C]) {
                return errorAt(nceOp.getOperation(),
                               "The aligned channel size ({0}) for the input tile of op '{1}' at '{2}' is larger than "
                               "the actual input channel size {3}",
                               alignedInChannelsTile, nceOp->getName(), nceOp->getLoc(),
                               inType.getShape()[Dims4D::Act::C]);
            }
            auto newInputActTiling = inputTiling.tiles[0];
            newInputActTiling.shape[Dims4D::Act::C] = alignedInChannelsTile;
            auto newInputActType = inType.extractDenseTile(newInputActTiling.offsets, newInputActTiling.shape);
            if (mlir::succeeded(nceOp.verifyInputType(newInputActType))) {
                inputTiling.tiles[0] = std::move(newInputActTiling);
                log.nest(2).trace("Input tiling is corrected to {0}", inputTiling.tiles[0]);
                return mlir::success();
            }
            log.nest(2).trace("Could not find aligned input tile by aligning the channel dimension");
        }
    }

    return errorAt(nceOp.getOperation(), "Cannot find aligned input tile for op {0} at {1}", nceOp->getName(),
                   nceOp->getLoc());
}

SmallVector<mlir::Value> reifyTiles(VPU::TilingBuilderOpInterface origOp, const TileInfo& outputTile,
                                    mlir::OpBuilder& builder, Logger log) {
    log = log.nest(2);
    log.trace("{0}", outputTile);

    auto inputTiling = origOp.backInferTileInfo(outputTile, log);
    auto& inTiles = inputTiling.tiles;

    VPUX_THROW_WHEN(inTiles.empty(), "Got empty tile information");

    mlir::IRMapping mapper;
    for (auto p : origOp->getOperands() | indexed) {
        auto origInput = p.value();
        auto inputIdx = p.index();

        const auto valName = printToString("input {0}", inputIdx);
        const auto tiledInput = vpux::VPU::makeTile(builder, origOp->getLoc(), origInput, inTiles[inputIdx], valName);

        mapper.map(origInput, tiledInput);
    }

    const auto tileLoc = appendLoc(origOp->getLoc(), "output tile {0}", outputTile.offsets);

    auto* tiledOp = builder.clone(*origOp, mapper);
    tiledOp->setLoc(tileLoc);

    auto tiledBuilderOp = mlir::dyn_cast<VPU::TilingBuilderOpInterface>(tiledOp);
    VPUX_THROW_WHEN(tiledBuilderOp == nullptr, "Operation '{0}' doesn't implement TilingBuilderOpInterface",
                    tiledBuilderOp->getName());

    tiledBuilderOp.adjustAttrs(inputTiling, outputTile);

    vpux::inferReturnTypes(tiledOp, vpux::InferShapedTypeMode::ALL);

    return tiledOp->getResults();
}

mlir::LogicalResult applyTileStrategy(VPU::TilingBuilderOpInterface origOp, const OutputTiling& tiles,
                                      mlir::RewriterBase& rewriter, Logger log) {
    const auto results = origOp->getResults();

    // Splitting along the reduced axis produces VPU.Concat tiles with identical static_offsets on
    // that axis: getReduceOutputTiling forces offset=0 for every reduce slice, so the Concat
    // receives N overlapping regions and silently miscompiles. Reject until proper
    // Concat+ReduceMax/Min reconstruction is implemented (E#207252).
    // getReducedDim() already gates on hasReduceOutputs, so no separate call is needed.
    if (const auto reducedDim = VPU::getReducedDim(origOp.getOperation())) {
        const bool splitsReducedDim = llvm::any_of(tiles, [&](const TileInfo& tile) {
            return tile.axis[*reducedDim] > 1;
        });
        VPUX_THROW_WHEN(splitsReducedDim,
                        "Tiling along the reduced axis (dim {0}) is forbidden for op '{1}' with active reduce "
                        "outputs at '{2}': VPU.Concat static_offsets would overlap (E#207252)",
                        reducedDim->ind(), origOp->getName(), origOp->getLoc());
    }

    auto resultTileValues = SmallVector<SmallVector<mlir::Value>>(results.size());
    auto resultTileOffsets = SmallVector<SmallVector<Shape>>(results.size());
    const auto tileCoordinates = getTileCoordinates(tiles);
    const auto existingTileCoordinate = getLoopAttributes(origOp).loopTileCoord;
    for (const auto& [tileIndex, mainOutputTile] : tiles | indexed) {
        auto tiledResults = reifyTiles(origOp, mainOutputTile, rewriter, log);
        const auto outputTiling = origOp.getOutputTiling(mainOutputTile, log);
        VPUX_THROW_UNLESS(results.size() == outputTiling.size(),
                          "Number of results '{0}' doesn't match with number of output tiles '{1}' at '{2}'",
                          results.size(), outputTiling.size(), origOp->getLoc());

        for (const auto i : irange(results.size())) {
            const auto& outputTile = outputTiling[i];
            auto tiledResult = tiledResults[i];

            const auto tiledShape = getShape(tiledResult);
            VPUX_THROW_UNLESS(tiledShape == outputTile.shape,
                              "Inferred output shape '{0}' doesn't match tiled shape '{1}' at '{2}'", tiledShape,
                              outputTile.shape, tiledResult.getDefiningOp()->getLoc());

            const auto resultType = mlir::cast<vpux::NDTypeInterface>(results[i].getType());
            const auto resultDenseTile = resultType.extractDenseTile(outputTile.offsets, outputTile.shape);

            tiledResult.setType(resultDenseTile);

            if (i == 0) {
                auto* tiledOp = tiledResult.getDefiningOp();
                copyLoopAttributes(origOp, tiledOp);
                if (tiledOp->hasAttr(TILING_LOOP_INDEX_ATTR_NAME) || tiledOp->hasAttr(VF_LOOP_INDEX_ATTR_NAME)) {
                    const auto tileCoordinate =
                            composeTileCoordinates(existingTileCoordinate, tileCoordinates[tileIndex]);
                    tiledOp->setAttr(LOOP_TILE_COORD, getTileCoordinateAttr(origOp->getContext(), tileCoordinate));
                }
            }

            resultTileValues[i].push_back(tiledResult);
            resultTileOffsets[i].push_back(outputTiling[i].offsets);
        }
    }

    // Identify per-result reduce kinds to guard against unsupported tiling combinations.
    // getReduceOutputKinds only covers NCE ops that support reduce outputs; for all other ops
    // it returns a single-element {None} regardless of result count.
    const auto kinds = VPU::getReduceOutputKinds(origOp.getOperation());
    const bool hasReduceOutputs = kinds.size() > 1;
    VPUX_THROW_UNLESS(!hasReduceOutputs || kinds.size() == results.size(),
                      "getReduceOutputKinds returned {0} entries but op has {1} results at '{2}'", kinds.size(),
                      results.size(), origOp->getLoc());

    SmallVector<mlir::Value> resultValues;
    const bool isActuallySplit = tiles.size() > 1;
    for (const auto i : irange(results.size())) {
        // Per-tensor reduction is unsupported only when the op is actually split into
        // multiple tiles; a single-tile (no-op) strategy must pass through unchanged.
        if (hasReduceOutputs) {
            VPUX_THROW_WHEN(kinds[i] == VPU::ReduceOutputKind::TensorMinMax && isActuallySplit,
                            "Per-tensor reduce extra output not supported with tiling (E#207252)");
        }

        auto resultType = origOp->getResult(i).getType();
        auto tileValues = mlir::ValueRange(resultTileValues[i]);
        auto tileOffsets = ArrayRef(resultTileOffsets[i]);
        auto concatOp = VPU::ConcatOp::create(rewriter, origOp->getLoc(), resultType, tileValues, tileOffsets);
        resultValues.push_back(concatOp.getOutput());
    }

    rewriter.replaceOp(origOp, resultValues);

    return mlir::success();
}

bool hasMultiBranches(mlir::Operation* op) {
    if (op == nullptr) {
        return false;
    }

    // not the only result
    if (op->getResults().size() != 1) {
        return true;
    }
    // only one user
    if (op->getResult(0).hasOneUse()) {
        return false;
    }

    if (op->use_empty()) {
        return false;
    }

    // only one result but multiple users
    auto user1 = op->getResult(0).user_begin();
    for (auto remainUser : llvm::drop_begin(op->getResult(0).getUsers())) {
        if (remainUser != *user1) {
            return true;
        }
    }
    return false;
}

mlir::Operation* getParentComputeOp(mlir::Operation* op) {
    // for const prefetch ignore cases where activation is handled by
    // intermediate operations and causes a stall
    // prefetch is wanted from current op to parent op
    const std::function<bool(mlir::Operation*)> isOpIgnorable = [&](mlir::Operation* op) -> bool {
        if (auto vfOp = mlir::dyn_cast<VPU::VerticalFusionOp>(op)) {
            return isOpIgnorable(vfOp.getBody()->getTerminator()->getOperands().back().getDefiningOp());
        }
        if (auto nceEltwiseAnd = mlir::dyn_cast<VPU::NCEEltwiseOp>(op)) {
            return nceEltwiseAnd.getOpType() == VPU::EltwiseType::AND;
        }
        if (mlir::isa<VPU::MemPermuteOp, VPU::DepthToSpaceOp, VPU::SpaceToDepthOp>(op) &&
            !VPUIP::isLegalAndBeneficialConvertToDMA(op)) {
            // don't ignore layers that will be converted to SW but not SWOpInterface now
            return true;
        }

        return !mlir::isa<VPU::NCEOpInterface>(op) && !mlir::isa<VPU::SWOpInterface>(op);
    };

    mlir::Operation* parentOp = op->getOperand(0).getDefiningOp();
    if (parentOp == nullptr) {
        if (auto vfOp = op->getParentOfType<VPU::VerticalFusionOp>()) {
            if (auto vfArg = mlir::dyn_cast_or_null<mlir::BlockArgument>(op->getOperand(0))) {
                parentOp = vfOp.getOperand(vfArg.getArgNumber()).getDefiningOp();
            }
        }
    }
    while (parentOp && isOpIgnorable(parentOp)) {
        // skip the Permute, Reshape and And
        if (parentOp->getOperands().size() < 1) {
            break;
        }
        if (hasMultiBranches(parentOp)) {
            // for parallel sub-graphs, the order is undecided yet
            // abandon prefetching these cases
            return nullptr;
        }
        parentOp = parentOp->getOperand(0).getDefiningOp();
    }

    auto isInvalidParentOp = [](mlir::Operation* op) {
        if (op == nullptr || hasMultiBranches(op)) {
            return true;
        }
        // Reject such ops from the prefetch tiling logic - their I/O always sits in DDR
        if (mlir::isa<Shave::RepeatedExternalKernelOp, VPU::SwIoDmaOpInterface>(op)) {
            return true;
        }
        return false;
    };

    return isInvalidParentOp(parentOp) ? nullptr : parentOp;
}

bool prefetchTilingConditionSatisfied(mlir::Operation* op, Logger log) {
    if (!mlir::isa<VPU::NCEOpInterface>(op) || mlir::isa<VPU::NCEPermuteOp>(op)) {
        return false;
    }
    auto parentOp = getParentComputeOp(op);
    if (parentOp == nullptr) {
        return false;
    }
    auto opTilingInter = mlir::dyn_cast<VPU::TilingInfoOpInterface>(op);
    auto parentTilingInter = mlir::isa<VPU::TilingInfoOpInterface, VPU::VerticalFusionOp>(parentOp);
    if (!opTilingInter || !parentTilingInter) {
        return false;
    }
    if (!opTilingInter.isPrefetchingTilingSupported()) {
        return false;
    }
    auto opTilingBuilder = mlir::dyn_cast<VPU::TilingBuilderOpInterface>(op);
    if (!opTilingBuilder) {
        return false;
    }

    // For parallel sub-graphs, the order is undecided yet
    // Abandon prefetching these cases
    if (!parentOp->getResult(0).hasOneUse()) {
        auto user1 = *parentOp->getResult(0).getUsers().begin();
        for (auto remainUser : parentOp->getResult(0).getUsers()) {
            if (remainUser != user1) {
                return false;
            }
        }
    }

    // Check if tile pattern is supported
    const auto resShape = getBoundedShape(op->getResult(0));
    const Shape neutralTile(resShape.size(), 1);
    auto fillTiles = fillDividedTiles(op, neutralTile, resShape);
    if (mlir::failed(fillTiles)) {
        return false;
    }
    if (opTilingInter.isSupportedTiling(fillTiles.value(), TilingMode::PREFETCHING, log)) {
        return false;
    }
    log.nest(1).trace("Attempting to satisfy PREFETCHING tiling.");
    auto tiles = opTilingBuilder.getTilingStrategy(TilingMode::PREFETCHING, log.nest());
    if (mlir::failed(tiles)) {
        return false;
    }

    return tiles.value().begin()->axis != neutralTile;
}

bool isSWLayerPipeliningTilingStrategiesBeneficial(VPU::TilingBuilderOpInterface tilingOp,
                                                   const std::unique_ptr<VPU::LayerVPUNNCost>& layerCost, Logger log) {
    auto getStrategyCost = [&](VPU::TilingBuilderOpInterface origOp,
                               TilingMode tilingMode) -> std::optional<VPU::StrategyCost> {
        auto mcStrategy = VPU::MultiClusterStrategy::Clustering;
        if (auto clusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(origOp.getOperation())) {
            mcStrategy = clusteredOp.getMultiClusterStrategy().has_value()
                                 ? clusteredOp.getMultiClusterStrategy().value()
                                 : VPU::MultiClusterStrategy::Clustering;
        }

        auto tiles = origOp.getTilingStrategy(tilingMode, log.nest());
        if (mlir::failed(tiles)) {
            return std::nullopt;
        }

        VPU::VPUNNCostParameters params(mcStrategy, tiles.value(), tilingMode);
        return layerCost->getStrategyCost(origOp, params);
    };

    auto isolateTilingCost = getStrategyCost(tilingOp, TilingMode::ISOLATED);
    auto pipeliningTilingCost = getStrategyCost(tilingOp, TilingMode::PIPELINING);

    if (!isolateTilingCost.has_value() || !pipeliningTilingCost.has_value()) {
        log.nest().trace("Cannot get cost for ISOLATED or PIPELINING tiling strategies.");
        return false;
    }

    return PIPELINING_AVAILABLE_RATIO * checked_cast<float>(pipeliningTilingCost.value()) <
           checked_cast<float>(isolateTilingCost.value());
}

bool pipeliningTilingOfSWConditionSatisfied(mlir::Operation* op, const std::unique_ptr<VPU::LayerVPUNNCost>& layerCost,
                                            Logger log) {
    if (!mlir::isa_and_nonnull<VPU::SWOpInterface>(op)) {
        return false;
    }

    auto parentOp = op->getOperand(0).getDefiningOp();
    if (parentOp == nullptr || hasMultiBranches(parentOp)) {
        return false;
    }

    if (!mlir::isa_and_nonnull<VPU::TilingInfoOpInterface>(op) ||
        !mlir::isa_and_nonnull<VPU::TilingInfoOpInterface, VPU::VerticalFusionOp>(parentOp)) {
        return false;
    }

    auto opTilingInter = mlir::dyn_cast<VPU::TilingInfoOpInterface>(op);
    auto parentTilingInter = mlir::dyn_cast<VPU::TilingInfoOpInterface>(parentOp);
    if (!opTilingInter.isPipeliningTilingSupported() || !parentTilingInter.isPipeliningTilingSupported()) {
        return false;
    }

    auto opTilingBuilder = mlir::dyn_cast<VPU::TilingBuilderOpInterface>(op);
    if (!opTilingBuilder) {
        return false;
    }

    return isSWLayerPipeliningTilingStrategiesBeneficial(opTilingBuilder, layerCost, log);
}

bool findBlockArgFilter(mlir::Value filter) {
    while (!mlir::isa<mlir::BlockArgument>(filter)) {
        auto filterOp = filter.getDefiningOp();
        if (!VPU::isPureViewOp(filterOp) && !mlir::isa<VPU::GatherDMAOp>(filterOp)) {
            return false;
        }
        filter = filterOp->getOperand(0);
    }

    return true;
}

bool isLargeFilterOp(mlir::Operation* op, Logger log) {
    // The operation should have constant filter
    if (!mlir::isa<VPU::NCEConvolutionOp>(op) && !mlir::isa<VPU::NCEDepthConvolutionOp>(op) &&
        !mlir::isa<VPU::NCECompressConvolutionOp>(op)) {
        return false;
    }

    auto nceOp = mlir::dyn_cast<VPU::NCEOpInterface>(op);
    if (nceOp == nullptr) {
        return false;
    }

    auto filter = nceOp.getWeightsOperand();
    Byte cmxThreshold(0);
    auto cmxTotalSize = VPU::getTotalCMXSize(op).count();
    if (filter.getDefiningOp<Const::DeclareOp>() != nullptr) {
        cmxThreshold =
                Byte(static_cast<int64_t>(std::ceil(static_cast<double>(cmxTotalSize) * LARGE_CONST_THRESHOLD_RATIO)));
    } else if (findBlockArgFilter(filter)) {
        cmxThreshold = Byte(static_cast<int64_t>(std::ceil(
                static_cast<double>(cmxTotalSize) *
                config::getConstraint<double>(op, config::FRAGMENTATION_AVOID_RATIO_PIPELINING_LARGE_WEIGHTS))));
    } else {
        return false;
    }

    Byte filterSize(0);
    auto filterType = mlir::cast<vpux::NDTypeInterface>(filter.getType());
    if (op->hasAttr(multiClusterStrategy)) {
        auto nceOp = mlir::cast<VPU::NCEOpInterface>(op);
        auto clusterOp = mlir::cast<VPU::ClusteredOpInterface>(op);
        auto outputType = mlir::cast<vpux::NDTypeInterface>(clusterOp->getResult(0).getType());
        auto numClusters = VPU::getOptimalNumClusters(
                clusterOp, outputType.getShape(),
                mlir::cast<vpux::VPU::MultiClusterStrategyAttr>(clusterOp->getAttr(VPU::multiClusterStrategy))
                        .getValue());
        auto filterDistributedType = VPU::getDistributedFilterTypeFromOp(nceOp, filterType, numClusters);
        for (auto filterType : filterDistributedType.getDistributedTypes()) {
            filterSize += mlir::cast<vpux::VPU::DistributedTensorType>(filterType).getTotalAllocSize();
        }
    } else {
        filterSize = filterType.getTotalAllocSize();
    }
    if (filterSize > cmxThreshold) {
        log.nest(1).trace("filter size {0} is larger than cmxThreshold {1}", filterSize, cmxThreshold);
        return true;
    }
    return false;
}

bool largeFilterPipelineConditionSatisfied(mlir::Operation* op, Logger log) {
    // Check if the operation has large constant filter
    if (!isLargeFilterOp(op, log)) {
        return false;
    }
    auto opTilingBuilder = mlir::dyn_cast<VPU::TilingBuilderOpInterface>(op);
    if (!opTilingBuilder) {
        return false;
    }

    // Find the available tiling size over C
    // The pipelining should be doable with this tiling size
    log.nest(1).trace("Checking large const pipeline tiling.");
    auto tiles = opTilingBuilder.getTilingStrategy(TilingMode::PIPELINING, log.nest());
    if (mlir::failed(tiles)) {
        return false;
    }

    if (tiles.value().begin()->axis != Shape(getShape(op->getResult(0)).size(), 1)) {
        log.nest(1).trace("Found pipelining tiling strategy {0}", tiles.value().begin()->axis);
        return true;
    }

    return false;
}

bool fitsWithoutTiling(VPU::TilingInfoOpInterface iface, Logger log) {
    auto op = iface.getOperation();
    log.trace("Check: '{0}' at '{1}'", op->getName(), op->getLoc());
    TileInfo outputTile(getBoundedShape(op->getResult(0)));
    // Mark the output tile as completed so that the inferred input shape contains the whole input
    outputTile.isCompletedTile = true;
    return iface.isSupportedTiling({std::move(outputTile)}, TilingMode::ISOLATED, log.nest());
}

std::optional<std::pair<TilingMode, bool>> getTilingMode(mlir::Operation* op, bool enablePrefetchTiling,
                                                         const std::unique_ptr<VPU::LayerVPUNNCost>& layerCost,
                                                         Logger log) {
    if (auto distributedIf = mlir::dyn_cast<vpux::VPU::DistributedTypeInterface>(op->getResult(0).getType())) {
        if (distributedIf.containsDistributedTypes()) {
            return std::nullopt;
        }
    }

    auto func = op->getParentOfType<mlir::func::FuncOp>();
    if (func == nullptr) {
        return std::nullopt;
    }

    if (!isTilingSupported(op)) {
        log.warning("Tiling is not applied to the operation '{0}' at '{1}' because of compiler limitations",
                    op->getName(), op->getLoc());
        // Track number: E-147023
        return std::nullopt;
    }

    auto iface = mlir::dyn_cast<VPU::TilingInfoOpInterface>(op);
    if (iface == nullptr) {
        return std::nullopt;
    }
    auto isolatedTilingSupported = fitsWithoutTiling(iface, log);
    const auto minNumTiles = getMinNumTiles(op);
    const auto minNumTilesRequiresTiling = llvm::any_of(minNumTiles, [](int64_t numTiles) {
        return numTiles > 1;
    });

    if (!isolatedTilingSupported || minNumTilesRequiresTiling) {
        // outputTile with complete outputShape(tilingStrategy=[1, 1, 1, 1]) can't be tiled, PIPELINING mode preferred
        if (enablePrefetchTiling && iface.isPipeliningTilingSupported()) {
            return std::make_pair(TilingMode::PIPELINING, false);
        }
        return std::make_pair(TilingMode::ISOLATED, false);
    }

    if (enablePrefetchTiling && mlir::isa<VPU::NCEOpInterface>(op)) {
        if (VPU::largeFilterPipelineConditionSatisfied(op, log.nest())) {
            return std::make_pair(TilingMode::PIPELINING, true);
        }

        return std::make_pair(TilingMode::PREFETCHING, true);
    }

    if (enablePrefetchTiling && layerCost != nullptr &&
        pipeliningTilingOfSWConditionSatisfied(op, layerCost, log.nest())) {
        // using PIPELINING mode if it's beneficial than ISOLATED mode
        return std::make_pair(TilingMode::PIPELINING, false);
    }

    return std::nullopt;
}

std::optional<std::pair<size_t, size_t>> getWorkLoadInformationForNCEWithSparseOutput(
        mlir::Operation* nceOp, ArrayRef<Shape> perClusterShapes, ArrayRef<int64_t> supportedChannels) {
    auto getWorkloadNum = [&](int64_t channelSupported) {
        size_t wlMaxNumPerCluster = 0;
        size_t wlNumInTotal = 0;
        for (const auto& perClusterShape : perClusterShapes) {
            size_t wlNum;
            const auto perClusterChannel = perClusterShape[vpux::Dims4D::Act::C];
            if (perClusterChannel % channelSupported == 0) {
                wlNum = perClusterChannel / channelSupported;
            } else {
                wlNum = divUp(perClusterChannel, channelSupported);
            }

            if (wlMaxNumPerCluster < wlNum) {
                wlMaxNumPerCluster = wlNum;
            }
            wlNumInTotal += wlNum;
        }
        return std::make_pair(wlMaxNumPerCluster, wlNumInTotal);
    };

    auto ctx = nceOp->getContext();
    const auto& strategyFactory = VPU::getVPUStrategyFactory(ctx);
    const auto sparsityConstraint = strategyFactory->getSparsityConstraint();
    for (const auto channelSupported : supportedChannels) {
        if (!sparsityConstraint.areChannelsFitForSESize(channelSupported)) {
            continue;
        }

        // Only the last cluster can have the not-even channels for workloads
        // For exapmle, we need to split OC = 736 on 6 clusters, the tiled size will be
        // { {64, 64}, {64, 64}, {64, 64}, {64, 64}, {64, 64}, {64 ,32} }.
        //
        size_t numOfClusterNotEven = 0;
        size_t indexOfClusterNotEven = 0;
        for (const auto index : irange(perClusterShapes.size())) {
            if (perClusterShapes[index][vpux::Dims4D::Act::C] % channelSupported != 0) {
                numOfClusterNotEven++;
                indexOfClusterNotEven = index;
            }
        }

        if (numOfClusterNotEven == 0) {
            return getWorkloadNum(channelSupported);
        } else if (numOfClusterNotEven == 1) {
            if (indexOfClusterNotEven != perClusterShapes.size() - 1) {
                continue;
            }

            const auto clusterChannel = perClusterShapes[indexOfClusterNotEven][vpux::Dims4D::Act::C];
            const auto lastChannelNum = clusterChannel % channelSupported;
            if (llvm::count(supportedChannels, lastChannelNum)) {
                return getWorkloadNum(channelSupported);
            }
        }
    }
    return std::nullopt;
}

// All variants of a invariant update a single barrier, therefore the barrier count would be the number of variants.
// And the available slots of a barrier is limited to a architecture specific count. So the variants count must be
// less than a specific number.
bool doesNCEOpChannelSatisfyWorkload(mlir::Operation* nceOp, const TileInfo& outputTile) {
    auto channelAlignedIface = mlir::dyn_cast<VPU::AlignedWorkloadChannelsOpInterface>(nceOp);
    if (channelAlignedIface == nullptr) {
        return true;
    }
    const auto supportedChannels = channelAlignedIface.getSupportedWorkLoadChannels();
    auto log = Logger::global().nest();
    log.trace("supportedChannels - {0}", supportedChannels);
    const auto minSupportedChannel = supportedChannels.back();

    // Tile channel counts are in post-ODU space; the HW workload divisibility constraint
    // applies to pre-ODU channels.  Invert the C-dim scale to convert.
    const auto oduScales = VPU::getODUScaling(nceOp);
    auto toPreODUChannel = [&](int64_t ch) -> int64_t {
        if (oduScales.empty()) {
            return ch;
        }
        const auto& cScale = oduScales[Dims4D::Act::C.ind()];
        if ((ch * cScale.divisor) % cScale.multiplier != 0) {
            return 0;
        }
        return ch * cScale.divisor / cScale.multiplier;
    };

    const auto tileChannel = toPreODUChannel(outputTile.shape[Dims4D::Act::C]);
    if (tileChannel == 0 || tileChannel % minSupportedChannel != 0) {
        log.trace("tileChannel {0} can not be divisible by minSupportedChannel {1}", tileChannel, minSupportedChannel);
        return false;
    }

    auto getDataType = [](mlir::Type type) {
        if (auto sparseTensor = mlir::dyn_cast<vpux::VPU::SparseTensorType>(type)) {
            return sparseTensor.getData();
        }
        return type;
    };

    const auto getPerClusterShapes = [&]() {
        auto outputType = mlir::cast<vpux::NDTypeInterface>(getDataType(nceOp->getResult(0).getType()));
        const auto outputTileType = outputType.extractDenseTile(outputTile.offsets, outputTile.shape);

        auto clusterOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(nceOp);
        if (clusterOp == nullptr || !clusterOp.getMultiClusterStrategy().has_value()) {
            return SmallVector<Shape>{outputTile.shape};
        }
        // multi cluster case
        auto strategy = clusterOp.getMultiClusterStrategy().value();
        auto numClusters = VPU::getOptimalNumClusters(clusterOp, outputTile.shape, strategy);
        auto distributedType = getDistributedOutputTypeFromOp(clusterOp, outputTileType, numClusters, strategy);
        return mlir::cast<vpux::VPU::DistributedTensorType>(getDataType(distributedType)).getPerClusterComputeShapes();
    };

    const auto perClusterShapes = getPerClusterShapes();

    // for some patterns, e.g. NCE(SOK and sparse output)->Concat->NCE, the sparse output would be removed in the
    // following pass
    auto nceOpIf = mlir::dyn_cast<VPU::NCEOpInterface>(nceOp);
    const auto isSparseRemoved =
            nceOpIf != nullptr && VPU::shouldRemoveOutputSparsity(nceOp) == VPU::SparsityRemovalFlag::Success;

    size_t wlMaxNumPerCluster = 0;
    size_t wlNumInTotal = 0;
    auto isSEPDWConvOp = VPU::isSEPDWConv(nceOp);
    if (isSEPDWConvOp || (mlir::isa<VPU::SparseTensorType>(nceOp->getResult(0).getType()) && !isSparseRemoved)) {
        // NCE operations with sparse outputs must have all variants with the same number of channels
        // except of the last one which can have fewer channels than the rest
        if (isSEPDWConvOp) {
            // for SEP DWConv, per cluster workload's channel must be supported
            // because of compiler implementation for now, only 1 workload per cluster is supported
            auto allChannelsSupported = llvm::all_of(perClusterShapes, [&supportedChannels](Shape perClusterShape) {
                return llvm::find(supportedChannels, perClusterShape[Dims4D::Act::C]) != supportedChannels.end();
            });
            if (!allChannelsSupported) {
                return false;
            }
        }
        const auto workloadInformation =
                getWorkLoadInformationForNCEWithSparseOutput(nceOp, perClusterShapes, supportedChannels);
        if (!workloadInformation.has_value()) {
            return false;
        }
        auto [wlMaxNumPerClusterTmp, wlNumInTotalTmp] = workloadInformation.value();
        wlMaxNumPerCluster = wlMaxNumPerClusterTmp;
        wlNumInTotal = wlNumInTotalTmp;
    } else {
        for (const auto& perClusterShape : perClusterShapes) {
            const auto perClusterChannel = toPreODUChannel(perClusterShape[vpux::Dims4D::Act::C]);
            if (perClusterChannel == 0) {
                log.trace("perClusterChannel {0} is invalid after converting to pre-ODU channel", perClusterChannel);
                return false;
            }
            auto wlChannels = splitWorkloadChannel(perClusterChannel, supportedChannels);
            // There may be some invalid tileChannel passed into. For example, channel is 16 but supportedChannels
            // is [32]. We can't split it over C in that case.
            if (wlChannels.size() == 0) {
                log.debug("splitWorkloadChannel failed: perClusterChannel - {0}, supportedChannels - {1}",
                          perClusterChannel, supportedChannels);
                return false;
            }
            if (wlMaxNumPerCluster < wlChannels.size()) {
                wlMaxNumPerCluster = wlChannels.size();
            }
            wlNumInTotal += wlChannels.size();
        }
    }

    // divide max available slots equally for producers and consumers to a barrier
    // for a unified solution for all architectures
    // TODO: E#107973: more bigger / relaxing availableSlot to decrease tiling

    const auto availableVariantsPerInvariant = vpux::VPUIP::getMaxNumberOfDpuVariantsPerInvariant(nceOp);

    // the variants count should be less than availableSlot on each cluster, otherwise there could be an illegal
    // scenario for the barrier
    //
    // the sum of variants count from all clusters should be less than maxSlotsSum, otherwise there could be a
    // serialized dpu execution between clusters
    //
    // but if there's no tiling for the layer when we don't consider the constraint for the sum of variants, it's
    // not worth to introduce the extra tiling to parallelize dpu execution it's because this extra tiling will be
    // on channel dimension and it will introduce stride dma which takes more time than serialized dpu execution
    const auto isTiled = llvm::any_of(outputTile.axis, [](auto axis) {
        return axis > 1;
    });
    if (!isTiled) {
        // for non-tiled operations it may not be performant to introduce extra tiling
        return wlMaxNumPerCluster <= (availableVariantsPerInvariant / 2);
    }

    // allow all clusters to execute in parallel - driven by a single barrier
    return wlNumInTotal < availableVariantsPerInvariant;
}

std::optional<DimArr> getSEPConvTilingOrder(mlir::Operation* op) {
    auto nceConv = mlir::dyn_cast<VPU::NCEConvolutionOp>(op);
    if (nceConv == nullptr) {
        return std::nullopt;
    }
    auto sparseInput = mlir::dyn_cast<vpux::VPU::SparseTensorType>(nceConv.getInput().getType());
    if (sparseInput == nullptr) {
        return std::nullopt;
    }

    auto seAttr = mlir::dyn_cast_or_null<vpux::VPU::SERollAttr>(sparseInput.getSeAttr());
    if (seAttr != nullptr) {
        return VPU::getRollSEPConvTilingOrder(seAttr);
    }
    return std::nullopt;
}

mlir::FailureOr<OutputTiling> getBestHWLayerTilingStrategy(mlir::Operation* op, TilingMode tilingMode,
                                                           const std::shared_ptr<LayerCostModel>& costModel,
                                                           bool enablePrefetchTiling, Logger log) {
    auto strategies = getHwLayerTilingStrategiesWithCost(op, tilingMode, costModel, log);
    if (strategies.empty()) {
        return mlir::failure();
    }
    double bestCost = strategies.front().cost.costWithoutPrefetching;
    Shape bestStrategy = strategies.front().strategy;
    auto tilingInfoOp = mlir::cast<VPU::TilingInfoOpInterface>(op);
    for (auto& [strategy, costs] : strategies) {
        auto [costWithoutPrefetching, costWithPrefetching] = costs;
        double currentCost = 0;
        if (enablePrefetchTiling && tilingInfoOp.isSupportedTilingStrategy(strategy, TilingMode::PREFETCHING, log)) {
            currentCost = costWithPrefetching;
        } else {
            currentCost = costWithoutPrefetching;
        }
        if (currentCost < bestCost ||
            (currentCost == bestCost && isNewTileWithSameCostHasPotentialDMABenefits(op, bestStrategy, strategy))) {
            bestCost = currentCost;
            bestStrategy = strategy;
        }
    }

    log.nest().debug("Best tiling strategy {0} with cost {1}. {2} : Op {3}", bestStrategy, bestCost, op->getName(),
                     op->getLoc());

    const auto outputShape = mlir::cast<vpux::NDTypeInterface>(op->getResult(0).getType()).getShape();
    return fillDividedTiles(op, bestStrategy, outputShape);
}

std::vector<StrategyWithCost> getHwLayerTilingStrategiesWithCost(mlir::Operation* op, TilingMode tilingMode,
                                                                 const std::shared_ptr<LayerCostModel>& costModel,
                                                                 Logger log) {
    auto nceOp = mlir::dyn_cast<VPU::NCEOpInterface>(op);
    VPUX_THROW_WHEN(nceOp == nullptr, "Operation '{0}' doesn't implement NCEop Interface", op->getName());
    const auto tileDimOrder = getTileDimOrder(op, tilingMode, log);

    auto& costModelUtils = VPU::getICostModelUtilsInterface(op->getContext());
    if (VPU::isNCEWithInt4Weights(op) && !costModelUtils.isNCEWithInt4WeightsSupported()) {
        auto strategy = getHWLayerTilingStrategyWithTileDimOrder(op, tilingMode, tileDimOrder, log);
        if (mlir::failed(strategy)) {
            return {};
        }
        return {{strategy.value()[0].axis, {0, 0}}};
    }

    auto tilingInfo = mlir::dyn_cast<VPU::TilingInfoOpInterface>(op);
    VPUX_THROW_WHEN(tilingInfo == nullptr, "Operation '{0}' doesn't implement TilingInfoOpInterface", op->getName());

    auto tilingBuilder = mlir::dyn_cast<VPU::TilingBuilderOpInterface>(op);
    VPUX_THROW_WHEN(tilingBuilder == nullptr, "Operation '{0}' doesn't implement TilingBuilderOpInterface",
                    op->getName());
    const auto outputShape = getShape(op->getResult(0));

    VPUX_THROW_UNLESS(outputShape.size() == 4 || outputShape.size() == 5,
                      "Unsupported operation '{0}' at '{1}', it has non 4D/5D result", op->getName(), op->getLoc());

    auto mcStrategy = VPU::MultiClusterStrategy::Clustering;
    auto clusteredNCEOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(op);
    if (clusteredNCEOp != nullptr) {
        auto strategy = clusteredNCEOp.getMultiClusterStrategy();
        if (strategy.has_value()) {
            mcStrategy = strategy.value();
        }
    }

    std::vector<StrategyWithCost> tilingStrategiesWithCost{};
    auto outputTiles = getAllHWLayerTilingStrategies(op, tilingMode, tileDimOrder, log);
    tilingStrategiesWithCost.reserve(outputTiles.size());
    for (const auto& outputTile : outputTiles) {
        auto cost = costModel->getDPUandDMATimeCostWithCustomTiling(nceOp, mcStrategy, outputTile);
        tilingStrategiesWithCost.push_back({outputTile[0].axis, cost});
        if (cost.costWithoutPrefetching >= INVALID_COST_BASE || cost.costWithPrefetching >= INVALID_COST_BASE) {
            tilingStrategiesWithCost.clear();
            break;
        }
    }

    if (tilingStrategiesWithCost.empty()) {
        auto strategy = getHWLayerTilingStrategyWithTileDimOrder(op, tilingMode, tileDimOrder, log);
        if (mlir::failed(strategy)) {
            return {};
        }
        return {{strategy.value()[0].axis, {0, 0}}};
    }

    return tilingStrategiesWithCost;
}

mlir::FailureOr<OutputTiling> getHWLayerTilingStrategy(VPU::TilingBuilderOpInterface origOp, bool enablePrefetchTiling,
                                                       const std::shared_ptr<LayerCostModel>& costModel, Logger log) {
    log.trace("getHWLayerTilingStrategy for op '{0}' at '{1}'", origOp->getName(), origOp->getLoc());
    log.nest().trace("Enable Prefetch Tiling: {0}", enablePrefetchTiling);
    const auto tilingModeOpt = VPU::getTilingMode(origOp.getOperation(), enablePrefetchTiling, nullptr, log);
    if (!tilingModeOpt.has_value()) {
        return mlir::failure();
    }

    const auto mode = tilingModeOpt.value().first;
    log.nest().trace("Assigning {0} tiling strategy", getTilingModeStr(mode));
    return getBestHWLayerTilingStrategy(origOp, mode, costModel, enablePrefetchTiling, log);
}

static constexpr auto MODE_ON = "true";
static constexpr auto MODE_OFF = "false";
static constexpr auto MODE_AUTO = "auto";

VPU::EnableShaveDDRAccessOptimization getShaveDDRAccessOptimizationMode(StringRef enableShaveDDRAccessOptimization) {
    std::string strMode = enableShaveDDRAccessOptimization.str();
    std::transform(strMode.begin(), strMode.end(), strMode.begin(), ::tolower);

    if (strMode == MODE_ON) {
        return VPU::EnableShaveDDRAccessOptimization::TRUE;
    } else if (strMode == MODE_OFF) {
        return VPU::EnableShaveDDRAccessOptimization::FALSE;
    } else if (strMode == MODE_AUTO) {
        VPUX_THROW("auto EnableShaveDDRAccessOptimization is not supported for now");
    }

    VPUX_THROW("Unknown value for the shave DDR access optimization mode: {0}", strMode);
}

bool isMultiClusterTilingSupported(mlir::Operation* op) {
    return mlir::isa<VPU::ClusteredOpInterface>(op) &&
           (!IE::hasDynamicTensors(op) || mlir::isa<VPU::LSTMSequenceOp>(op) ||
            mlir::isa<VPU::SwIoDmaOpInterface>(op) || config::isHostCompileMode(op));
}

bool isTilingSupported(mlir::Operation* op) {
    return !IE::hasDynamicTensors(op) || config::isHostCompileMode(op);
}

}  // namespace VPU
}  // namespace vpux
