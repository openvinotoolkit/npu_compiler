//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/core/tiling.hpp"
#include "vpux/compiler/dialect/IE/utils/slice_utils.hpp"
#include "vpux/compiler/dialect/VPU/IR/attributes.hpp"
#include "vpux/compiler/dialect/VPU/IR/dialect.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/data_movement.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/shape_manipulation.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/specialized.hpp"
#include "vpux/compiler/dialect/VPU/transforms/passes.hpp"
#include "vpux/compiler/dialect/VPU/utils/concat_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/const_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/conv_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/distributed_tensor_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/generate_tiling.hpp"
#include "vpux/compiler/dialect/VPU/utils/manual_strategy_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/nce_invariant.hpp"
#include "vpux/compiler/dialect/VPU/utils/precomputed_strategy_table_cache.hpp"
#include "vpux/compiler/dialect/config/IR/resources.hpp"
#include "vpux/compiler/dialect/config/IR/utils.hpp"
#include "vpux/compiler/dialect/const/ops.hpp"
#include "vpux/compiler/utils/rewriter.hpp"
#include "vpux/compiler/utils/sparsity.hpp"
#include "vpux/compiler/utils/types.hpp"

#include <mlir/Transforms/DialectConversion.h>

#include <numeric>

namespace vpux::VPU {
#define GEN_PASS_DECL_ENSURENCEOPSSIZEREQUIREMENTS
#define GEN_PASS_DEF_ENSURENCEOPSSIZEREQUIREMENTS
#include "vpux/compiler/dialect/VPU/passes.hpp.inc"
}  // namespace vpux::VPU

using namespace vpux;

namespace {

constexpr llvm::StringLiteral preserveConcatAlignedICSplitAttr = "preserve_concat_aligned_ic_split";

SmallVector<Dim> getDimsOverKHWLimit(ShapeRef shape, ArrayRef<int64_t> dimThresholds) {
    SmallVector<Dim> wrongDims = {};
    for (size_t i = 0; i < shape.size(); i++) {
        const auto dim = Dim(i);
        if (shape[dim] > dimThresholds[i]) {
            wrongDims.push_back(dim);
        }
    }
    return wrongDims;
}

bool hasSplitOverKernelStrategy(mlir::Operation* op) {
    if (mlir::isa<VPU::ClusteredOpInterface>(op)) {
        auto clusteredOp = mlir::cast<VPU::ClusteredOpInterface>(op);
        const auto strategy = clusteredOp.getMultiClusterStrategy();
        if (!strategy.has_value()) {
            return false;
        }

        return strategy.value() == VPU::MultiClusterStrategy::SplitOverKernel;
    }

    return false;
}

static int64_t combineOptionalAlignments(int64_t lhs, int64_t rhs) {
    if (lhs == 0) {
        return rhs;
    }

    if (rhs == 0) {
        return lhs;
    }

    return std::lcm(lhs, rhs);
}

// Returns the DynamicDequantize producing the convolution filter through single-use view-like ops, if any.
static VPU::DynamicDequantizeOp getFilterDynamicDequantize(VPU::NCEConvolutionOp convOp) {
    auto currentOp = convOp.getFilter().getDefiningOp();
    while (mlir::isa_and_present<VPU::ViewLikeOpInterface>(currentOp) && currentOp->hasOneUse()) {
        currentOp = currentOp->getOperand(0).getDefiningOp();
    }
    return mlir::dyn_cast_if_present<VPU::DynamicDequantizeOp>(currentOp);
}

static int64_t getAlignmentFromDynamicDequantize(mlir::Operation* op, bool enableSplitChannelForDynamicDequantize) {
    if (!enableSplitChannelForDynamicDequantize) {
        return 0;
    }

    auto nceConvOp = mlir::dyn_cast_if_present<VPU::NCEConvolutionOp>(op);
    if (nceConvOp == nullptr) {
        return 0;
    }
    auto weights = nceConvOp.getFilter();

    auto dequantizeOp = getFilterDynamicDequantize(nceConvOp);
    if (dequantizeOp == nullptr || !dequantizeOp->hasOneUse()) {
        return 0;
    }
    auto currentOp = dequantizeOp.getOperation();

    auto filterShape = getShape(weights);
    auto dequantInShape = getShape(currentOp->getOperand(0));
    const auto filterRank = filterShape.size();
    const auto actRank = dequantInShape.size();
    if (filterRank != 4 || actRank != 4) {
        return 0;
    }

    const auto actC = VPU::NCEInvariant::getActChannelDim(actRank);
    const auto actH = VPU::NCEInvariant::getActHeightDim(actRank);
    const auto actW = VPU::NCEInvariant::getActWidthDim(actRank);

    bool mergedIC = filterShape[VPU::NCEInvariant::getFilterChannelDim(filterRank)] == dequantInShape[actC] &&
                    filterShape[VPU::NCEInvariant::getFilterInputChannelDim(filterRank)] ==
                            dequantInShape[actH] * dequantInShape[actW] &&
                    filterShape[VPU::NCEInvariant::getFilterKernelYDim(filterRank)] == 1 &&
                    filterShape[VPU::NCEInvariant::getFilterKernelXDim(filterRank)] == 1;
    if (!mergedIC) {
        return 0;
    }

    // The post AffineReshape of DynamicDequantize merges [H, W] into IC, so alignment is set to W for
    // making pattern SplitMemPermuteAndDynamicDequantizeOp work
    const auto groupSize = dequantInShape[actW];

    // A sub-byte packed operand (e.g. a 2-bit zero-point with groupSize=1) may not be byte-aligned
    // per individual group, so splitting IC on a group boundary alone isn't enough: the group count
    // per split must also keep every operand byte-addressable. Exclude operands that broadcast along H from this
    // alignment calculation.
    int64_t subByteGroupFactor = 1;
    auto dequantOp = mlir::cast<VPU::DynamicDequantizeOp>(currentOp);
    for (auto operand : currentOp->getOperands()) {
        const auto operandAxis = dequantOp.isTransposedZp(operand) ? swapActChannelAndHeight(actH) : actH;
        const auto operandShape = getShape(operand);
        if (operandShape.size() <= static_cast<size_t>(operandAxis.ind()) || operandShape[operandAxis] == 1) {
            continue;
        }
        subByteGroupFactor = std::lcm(subByteGroupFactor, getByteAddressableTileAlignment(operand, operandAxis));
    }

    return groupSize * subByteGroupFactor;
}

// Matches the subgraph pattern for NCEConvolutionOp:
//   weights <- Slice <- PermuteCast <- AffineReshape (single use) <- Concat (single use,
//   >= 3 inputs, single axis, arg0..argN-3 equal-sized on that axis).
// Returns the LCM of the per-input concat-axis size and the NCE channel alignment,
// or 0 if the pattern does not match.
static int64_t getAlignmentFromConcatSlicePattern(mlir::Operation* op) {
    auto nceConvOp = mlir::dyn_cast_if_present<VPU::NCEConvolutionOp>(op);
    if (nceConvOp == nullptr) {
        return 0;
    }
    auto weights = nceConvOp.getFilter();

    // Trace from weights
    auto sliceOp = weights.getDefiningOp<VPU::SliceOp>();
    if (sliceOp == nullptr) {
        return 0;
    }
    auto permuteCastOp = sliceOp.getInput().getDefiningOp<VPU::PermuteCastOp>();
    if (permuteCastOp == nullptr) {
        return 0;
    }
    auto affineReshapeOp = permuteCastOp.getInput().getDefiningOp<VPU::AffineReshapeOp>();
    if (affineReshapeOp == nullptr || !affineReshapeOp->hasOneUse()) {
        return 0;
    }
    auto concatOp = affineReshapeOp.getInput().getDefiningOp<VPU::ConcatOp>();
    if (concatOp == nullptr || !concatOp->hasOneUse()) {
        return 0;
    }
    // Require exactly one concat axis.
    const auto concatAxes = VPU::getConcatAxes(concatOp);
    if (concatAxes.size() != 1) {
        return 0;
    }
    const auto axis = Dim(*concatAxes.begin());
    const auto inputs = concatOp.getInputs();
    const int64_t firstSize = getShape(inputs.front())[axis];
    if (inputs.size() > 2) {
        // inputs[0] through inputs[N-3] must have equal size on the concat axis.
        // The last two inputs are allowed to differ (e.g. remainder tiles).
        for (auto input : inputs.drop_back(2)) {
            if (getShape(input)[axis] != firstSize) {
                return 0;
            }
        }
    }

    // Align to the LCM of the per-input concat size and the NCE channel alignment
    // so that each tile satisfies both the concat boundary and HW alignment requirements.
    auto weightsType = mlir::cast<vpux::NDTypeInterface>(weights.getType());
    const int64_t nceAlignment = VPU::NCEInvariant::getAlignment(weightsType.getElementType());
    const int64_t alignment = std::lcm(firstSize, nceAlignment);

    // If the alignment exceeds the HW dimension limit, tiles cannot be produced within
    // that limit, so fall back to the default alignment.
    if (alignment > VPU::NCEInvariant::VPU_DIMENSION_LIMIT) {
        return 0;
    }
    return alignment;
}

class EnsureNCEOpSizeRequirements final : public mlir::OpInterfaceRewritePattern<VPU::TilingBuilderOpInterface> {
public:
    EnsureNCEOpSizeRequirements(mlir::MLIRContext* ctx, LoopIndexAllocator& loopIndexAllocator, Logger log)
            : mlir::OpInterfaceRewritePattern<VPU::TilingBuilderOpInterface>(ctx),
              _loopIndexAllocator(loopIndexAllocator),
              _log(log) {
        this->setDebugName("EnsureNCEOpSizeRequirements");
    }
    mlir::LogicalResult matchAndRewrite(VPU::TilingBuilderOpInterface origOp,
                                        mlir::PatternRewriter& rewriter) const final;

private:
    LoopIndexAllocator& _loopIndexAllocator;
    Logger _log;
};

mlir::LogicalResult EnsureNCEOpSizeRequirements::matchAndRewrite(VPU::TilingBuilderOpInterface origOp,
                                                                 mlir::PatternRewriter& rewriter) const {
    _log.trace("[{0}] Got '{1}' at '{2}'", this->getDebugName(), origOp->getName(), origOp->getLoc());

    auto op = origOp.getOperation();
    // Skip ops with fused reduce outputs — tiling does not support multi-result NCE ops yet.
    // TODO: E#209747 implement reduce output support after tiling, and remove this check
    if (mlir::isa<VPU::NCEOpInterface>(op) && op->getNumResults() > 1) {
        _log.trace("[{0}] Skipping: multi-result NCE op at '{1}'", this->getDebugName(), origOp->getLoc());
        return mlir::failure();
    }

    auto tilingInfo = mlir::dyn_cast<VPU::TilingInfoOpInterface>(op);
    VPUX_THROW_WHEN(tilingInfo == nullptr, "Operation '{0}' doesn't implement TilingInfoOpInterface", op->getName());
    rewriter.setInsertionPoint(op);

    const auto outputType = mlir::cast<vpux::NDTypeInterface>(op->getResult(0).getType());
    const auto outputShape = outputType.getShape();
    Shape nTilesOnDim(outputShape.size(), 1);
    const auto log = _log.nest();
    const auto tilingMode = TilingMode::ISOLATED;
    const auto tileDimOrder = getTileDimOrder(op, tilingMode, log);
    _log.nest(4).trace("Tile Dim order is {0}", tileDimOrder);
    const auto moduleOp = op->getParentOfType<mlir::ModuleOp>();
    const auto numClusters = config::getTileExecutor(moduleOp).getCount();
    const int64_t concatInputAlignment = getAlignmentFromConcatSlicePattern(op);
    const auto outChannelDim = VPU::NCEInvariant::getActChannelDim(outputShape.size());

    const auto getTilesWithOptionalConcatAlignment = [&](ShapeRef tilesOnDim) -> mlir::FailureOr<OutputTiling> {
        if (concatInputAlignment == 0) {
            return fillDividedTiles(op, tilesOnDim, outputShape);
        }

        // Preserve op-specific alignment and tile-unroll order, then LCM the C-dimension
        // alignment with the concat input alignment to respect concat boundaries.
        auto alignment = getAlignment(op, tilesOnDim, outputShape);
        alignment[outChannelDim.ind()] = std::lcm(alignment[outChannelDim.ind()], concatInputAlignment);
        auto optionalAlignment = std::optional<ArrayRef<int64_t>>(alignment);
        auto unrollSpatialFirst = isSpatialFirstNestedTiling(op, tilesOnDim);
        return fillDividedTiles(tilesOnDim, outputShape, optionalAlignment, unrollSpatialFirst);
    };

    const auto isSupportedTileSize = [&](ShapeRef nTilesOnDim, Dim dimToTile, ArrayRef<int64_t> dimThresholds) -> bool {
        const auto tiles = getTilesWithOptionalConcatAlignment(nTilesOnDim);
        if (mlir::failed(tiles)) {
            return false;
        }
        for (auto tile : tiles.value()) {
            if (tile.shape[dimToTile] > dimThresholds[dimToTile.ind()]) {
                return false;
            }
            auto inputTiling = origOp.backInferTileInfo(tile, log);
            auto& inTiles = inputTiling.tiles;
            if ((dimToTile != outChannelDim) &&
                (inTiles.begin()->shape[dimToTile] > VPU::NCEInvariant::VPU_DIMENSION_LIMIT)) {
                return false;
            }
        }
        return true;
    };

    // Construct dim-specific thresholds for input and output shapes
    // In our test, extending the threshold on Dim C can improve performance by reducing workloads for SOK NCE
    // operations when the number of clusters is greater than 2
    SmallVector<int64_t> outputDimThresholds(outputShape.size(), VPU::NCEInvariant::VPU_DIMENSION_LIMIT);
    if (hasSplitOverKernelStrategy(op) && numClusters > 2) {
        outputDimThresholds[outChannelDim.ind()] = VPU::NCEInvariant::VPU_DIMENSION_LIMIT * numClusters;
    }

    for (auto tileDimIter = tileDimOrder.begin(); tileDimIter < tileDimOrder.end(); ++tileDimIter) {
        auto dimToTile = *tileDimIter;
        while (!isSupportedTileSize(nTilesOnDim, dimToTile, outputDimThresholds) &&
               nTilesOnDim[dimToTile] <= outputShape[dimToTile]) {
            _log.nest(1).trace("Failed to tile {0} at {1} with {2}", op->getName(), dimToTile, nTilesOnDim);
            ++nTilesOnDim[dimToTile];
        }
    }

    // In case of single tile scheduled there is no need for tiling
    if (llvm::none_of(nTilesOnDim, [](int64_t tiles) {
            return tiles > 1;
        })) {
        return mlir::failure();
    }

    const auto tilesNew = getTilesWithOptionalConcatAlignment(nTilesOnDim);
    if (mlir::failed(tilesNew)) {
        return mlir::failure();
    }

    _log.nest(1).trace("Apply Tiling Strategy for {0} with {1}", op->getName(), nTilesOnDim);
    // TODO: E#241256 Move tiling to the later tiling strategy assignment pass for cost-based decisions.
    // Moving tiling out of this pass has broad impact and risks regressions in tiling strategy selection,
    // vertical fusion, and scheduling, so the existing tiling behavior is retained here.
    // Group output-channel tiles under one loop ID, preserving any existing tiling or VF group.
    // Assign the ID before applyTileStrategy so generated tiles inherit the same ID and get tile coordinates.
    // Spatial-only splits do not create a new loop group.
    if (nTilesOnDim[Dims4D::Act::C] > 1 && !op->hasAttr(TILING_LOOP_INDEX_ATTR_NAME) &&
        !op->hasAttr(VF_LOOP_INDEX_ATTR_NAME)) {
        const auto loopIndex = _loopIndexAllocator.getNextTilingLoopIndex();
        op->setAttr(TILING_LOOP_INDEX_ATTR_NAME, TilingLoopIndexAttr::get(op->getContext(), loopIndex));
    }
    return VPU::applyTileStrategy(origOp, tilesNew.value(), rewriter, log.nest());
}

//
//  EnsureConvICRequirements helpers
//

static bool shouldSkipICSplitDueToConcatAlignment(VPU::NCEConvolutionOp convOp, int64_t maxTileIC) {
    if (convOp->hasAttr(preserveConcatAlignedICSplitAttr)) {
        return true;
    }

    const auto inputShape = getShape(convOp.getInput());
    const int64_t icAlign = getAlignmentFromConcatSlicePattern(convOp);
    const int64_t inputC = inputShape[VPU::NCEInvariant::getActChannelDim(inputShape.size())];
    return icAlign > 0 && icAlign > maxTileIC && inputC <= VPU::NCEInvariant::VPU_DIMENSION_LIMIT;
}

// Heuristic: estimate the largest IC per tile that fits in CMX under a double-buffered
// (pipelined) memory layout using minimum-efficient tile dimensions (H/W=8, OC=64).
// This gives an optimistic upper bound; tiles with IC above this threshold are split further.
//
// Two pipeline layouts are considered:
//   (A) 2 × input + 1 × weight + 2 × output  (double-buffer activation)
//   (B) 1 × input + 2 × weight + 2 × output  (double-buffer weights)
//
// The workload is considered efficient only when H >= 8, W >= 8, OC >= 64.
// When the actual dimension is smaller than the threshold, the actual dimension is used instead.
// On non-supported architectures the function returns VPU_DIMENSION_LIMIT
// so the caller falls back to the legacy behaviour.
//
// The returned value is already floored to the IC alignment required by the weight layout.
//
// TODO (E#208499): this helper is a transitional step. The pipelining-aware
// IC split decision will be folded into the general tiling search range later.
static int64_t computeTileBytes(int64_t elementCount, mlir::Type elemType) {
    const int64_t totalBits = elementCount * vpux::getElemTypeSize(elemType).count();
    return llvm::divideCeil(totalBits, int64_t{8});
}

static bool hasSparseInputOrFilter(VPU::NCEConvolutionOp op) {
    return mlir::isa<VPU::SparseTensorType>(op.getInput().getType()) ||
           mlir::isa<VPU::SparseTensorType>(op.getFilter().getType());
}

static int64_t computeMaxPipelinableIC(VPU::NCEConvolutionOp op) {
    // Use the pipelining-aware IC threshold only for supported dense convolutions.
    // Unsupported architectures and sparse tensors use the legacy VPU_DIMENSION_LIMIT.
    if (!VPU::isPipelineAwareConvSplitOverICSupported(op) || hasSparseInputOrFilter(op)) {
        return VPU::NCEInvariant::VPU_DIMENSION_LIMIT;
    }

    constexpr int64_t minH = 8;
    constexpr int64_t minW = 8;
    constexpr int64_t minOC = 64;

    const auto inputShape = getShape(op.getInput());
    const auto outType = mlir::cast<vpux::NDTypeInterface>(op->getResult(0).getType());
    const auto outputShape = outType.getShape();

    const auto inType = mlir::cast<vpux::NDTypeInterface>(op.getInput().getType());
    const auto weightsType = mlir::cast<vpux::NDTypeInterface>(op.getFilter().getType());
    const auto kernelShape = getShape(op.getFilter());
    const auto filterRank = kernelShape.size();
    const auto kernelH = kernelShape[VPU::NCEInvariant::getFilterKernelYDim(filterRank)];
    const auto kernelW = kernelShape[VPU::NCEInvariant::getFilterKernelXDim(filterRank)];

    const auto inRank = inputShape.size();
    const auto outRank = outputShape.size();
    const auto inBatchDim = VPU::NCEInvariant::getActBatchDim(inRank);
    const auto inHeightDim = VPU::NCEInvariant::getActHeightDim(inRank);
    const auto inWidthDim = VPU::NCEInvariant::getActWidthDim(inRank);
    const auto outBatchDim = VPU::NCEInvariant::getActBatchDim(outRank);
    const auto outChannelDim = VPU::NCEInvariant::getActChannelDim(outRank);

    // IC alignment derived from data types (matches the existing tiling alignment logic).
    const auto inAlignment = VPU::NCEInvariant::getAlignment(inType.getElementType());
    const auto weightsAlignment = VPU::NCEInvariant::getAlignment(weightsType.getElementType());
    const auto icAlignment =
            ((inAlignment * kernelW * kernelH) % weightsAlignment == 0) ? inAlignment : weightsAlignment;

    // Per-IC-slice byte footprints use the minimum efficient tile dimensions (minH, minW, minOC)
    // rather than the actual op dimensions. This gives the largest admissible maxTileIC: we are
    // asking "how many IC can fit when the tile is the smallest workload still considered
    // efficient?" so that any tile meeting the H/W/OC guard above can be pipelined.
    // If the actual dimension is smaller than the minimum threshold, use the actual dimension.
    // (round bits up to whole bytes).
    const int64_t tileH = std::min(inputShape[inHeightDim], minH);
    const int64_t tileW = std::min(inputShape[inWidthDim], minW);
    const int64_t tileOC = std::min(outputShape[outChannelDim], minOC);

    const auto strides = parseIntArrayAttr<int64_t>(op.getStrides());
    const int64_t strideH = strides[0];
    const int64_t strideW = strides[1];
    const int64_t outTileH = (tileH + strideH - 1) / strideH;
    const int64_t outTileW = (tileW + strideW - 1) / strideW;

    const int64_t inBytesPerIC = computeTileBytes(inputShape[inBatchDim] * tileH * tileW, inType.getElementType());
    const int64_t weightBytesPerIC = computeTileBytes(tileOC * kernelH * kernelW, weightsType.getElementType());
    const int64_t outBytes =
            computeTileBytes(outputShape[outBatchDim] * tileOC * outTileH * outTileW, outType.getElementType());

    const int64_t cmxBytes = VPU::getTotalCMXSize(op).count();
    const int64_t cmxForTiles = cmxBytes - 2 * outBytes;

    if (cmxForTiles <= 0) {
        // Output alone already exceeds CMX; fall back to hardware limit.
        return VPU::NCEInvariant::VPU_DIMENSION_LIMIT;
    }

    // Choose the less restrictive pipelining pattern:
    // max(cmxForTiles/(2*in+weight), cmxForTiles/(in+2*weight)) = cmxForTiles/min(2*in+weight, in+2*weight)
    // where min(2*in+weight, in+2*weight) = in + weight + min(in, weight).
    int64_t maxTileIC = 0;
    if (const int64_t denomMin = inBytesPerIC + weightBytesPerIC + std::min(inBytesPerIC, weightBytesPerIC);
        denomMin > 0) {
        maxTileIC = cmxForTiles / denomMin;
    }
    VPUX_THROW_UNLESS(icAlignment > 0, "IC alignment must be positive");
    maxTileIC = (maxTileIC / icAlignment) * icAlignment;

    if (maxTileIC <= 0) {
        return VPU::NCEInvariant::VPU_DIMENSION_LIMIT;
    }

    // Never exceed the hardware dimension limit.
    return std::min(maxTileIC, VPU::NCEInvariant::VPU_DIMENSION_LIMIT);
}

// IC alignment each chunk of an IC split must satisfy; 0 if it cannot be derived.
// Shared by the pipelining heuristic and the IC strategy table, so both produce chunks the hardware accepts.
static int64_t getTileICAlignment(VPU::NCEConvolutionOp origOp, int64_t icAlign) {
    const auto kernelShape = getShape(origOp.getFilter());
    const auto filterRank = kernelShape.size();
    const auto kernelW = kernelShape[VPU::NCEInvariant::getFilterKernelXDim(filterRank)];
    const auto kernelH = kernelShape[VPU::NCEInvariant::getFilterKernelYDim(filterRank)];

    auto weightsType = mlir::cast<vpux::NDTypeInterface>(origOp.getFilter().getType());
    auto alignedOp = mlir::dyn_cast<IE::AlignedChannelsOpInterface>(origOp.getOperation());
    const auto inAlignment = alignedOp.getInputChannelAlignment();
    const auto weightsAlignment =
            VPU::NCEInvariant::getWeightSetAlignment(origOp.getOperation(), weightsType.getElementType());

    // Weights alignment applies to IC * KH * KW, so reduce it to an IC-only requirement.
    const auto kernelSpatialSize = kernelH * kernelW;
    const auto weightsICAlignmentDivisor = std::gcd(weightsAlignment, kernelSpatialSize);
    if (weightsICAlignmentDivisor == 0) {
        return 0;
    }
    const auto weightsICAlignment = weightsAlignment / weightsICAlignmentDivisor;

    auto tileICAlignment = std::lcm(inAlignment, weightsICAlignment);
    if (icAlign != 0) {
        tileICAlignment = std::lcm(tileICAlignment, icAlign);
    }
    return tileICAlignment;
}

// Operand preconditions of splitNCEConvolutionOverIC that the descriptor key does not cover: the key hashes
// shapes, layouts and element types only, so a sparse or runtime-table convolution can match an entry tuned for
// a dense one. The split helper cannot rewrite a non-constant weights table and supports a non-constant scale
// table only with an f16/f32 output; ConvolutionSplitOverInputChannel applies the same checks. Such a
// convolution keeps the default IC decision instead.
static bool canApplyICStrategy(VPU::NCEConvolutionOp convOp) {
    if (hasSparseInputOrFilter(convOp)) {
        return false;
    }
    const auto weightsOrBiasTable =
            convOp.getWeightsTable() != nullptr ? convOp.getWeightsTable() : convOp.getWeightTableBias();
    if (weightsOrBiasTable != nullptr && weightsOrBiasTable.getDefiningOp<Const::DeclareOp>() == nullptr) {
        return false;
    }
    const auto scaleTable = convOp.getWeightTableScale();
    if (scaleTable != nullptr && scaleTable.getDefiningOp<Const::DeclareOp>() == nullptr) {
        const auto outElemType = mlir::cast<vpux::NDTypeInterface>(convOp.getOutput().getType()).getElementType();
        return outElemType.isF16() || outElemType.isF32();
    }
    return true;
}

// Tiles for exactly numChunks aligned IC chunks within the hardware IC limit, or failure. Uses the same IC
// alignment as the heuristic split; a table entry is applied exactly as written or not at all, never adjusted.
static mlir::FailureOr<OutputTiling> getICStrategyTiles(VPU::NCEConvolutionOp convOp, int64_t numChunks,
                                                        bool enableSplitChannelForDynamicDequantize) {
    const auto icAlign = combineOptionalAlignments(
            getAlignmentFromConcatSlicePattern(convOp),
            getAlignmentFromDynamicDequantize(convOp, enableSplitChannelForDynamicDequantize));
    const auto tileICAlignment = getTileICAlignment(convOp, icAlign);
    const auto inputShape = getShape(convOp.getInput());
    const auto inChannelDim = VPU::NCEInvariant::getActChannelDim(inputShape.size());
    if (tileICAlignment == 0 || numChunks > inputShape[inChannelDim] / tileICAlignment) {
        return mlir::failure();
    }

    Shape nTilesOnDim(inputShape.size(), 1);
    nTilesOnDim[inChannelDim] = numChunks;
    SmallVector<int64_t> alignment(inputShape.size(), 1);
    alignment[inChannelDim.ind()] = tileICAlignment;
    auto tiles = fillDividedTiles(nTilesOnDim, inputShape, std::optional<ArrayRef<int64_t>>(alignment));
    if (mlir::failed(tiles) || tiles->size() != static_cast<size_t>(numChunks) ||
        llvm::any_of(*tiles, [&](const TileInfo& tile) {
            return tile.shape[inChannelDim] > VPU::NCEInvariant::VPU_DIMENSION_LIMIT;
        })) {
        return mlir::failure();
    }
    return tiles;
}

//
//  EnsureConvICRequirements
//

class EnsureConvICRequirements final : public mlir::OpRewritePattern<VPU::NCEConvolutionOp> {
public:
    EnsureConvICRequirements(mlir::MLIRContext* ctx, bool enableSplitChannelForDynamicDequantize,
                             const llvm::DenseMap<mlir::Operation*, OutputTiling>& icTiling, Logger log)
            : mlir::OpRewritePattern<VPU::NCEConvolutionOp>(ctx),
              _enableSplitChannelForDynamicDequantize(enableSplitChannelForDynamicDequantize),
              _icTiling(icTiling),
              _log(log) {
        this->setDebugName("EnsureConvICRequirements");
    }
    mlir::LogicalResult matchAndRewrite(VPU::NCEConvolutionOp origOp, mlir::PatternRewriter& rewriter) const final;

private:
    SmallVector<VPU::NCEConvolutionOp> splitOverIC(VPU::NCEConvolutionOp origOp, const OutputTiling& tiles,
                                                   mlir::PatternRewriter& rewriter) const;

    bool _enableSplitChannelForDynamicDequantize;
    const llvm::DenseMap<mlir::Operation*, OutputTiling>& _icTiling;
    Logger _log;
};

SmallVector<VPU::NCEConvolutionOp> EnsureConvICRequirements::splitOverIC(VPU::NCEConvolutionOp origOp,
                                                                         const OutputTiling& tiles,
                                                                         mlir::PatternRewriter& rewriter) const {
    auto weightInput = origOp.getFilter();
    // check for parent weight shave dequantize op
    auto weightDequantizeOp = weightInput.getDefiningOp<VPU::DequantizeOp>();
    if (weightDequantizeOp != nullptr) {
        weightInput = weightDequantizeOp.getInput();
    }

    SmallVector<VPU::NCEConvolutionOp> convOps;
    SmallVector<VPU::NCEEltwiseOp> addOps;
    SmallVector<VPU::DequantizeOp> dequantizeOps;
    auto results = VPU::splitNCEConvolutionOverIC(origOp, weightInput, convOps, addOps, dequantizeOps, tiles,
                                                  weightDequantizeOp, rewriter, _log.nest());
    rewriter.replaceOp(origOp, mlir::ValueRange(results));
    return convOps;
}

mlir::LogicalResult EnsureConvICRequirements::matchAndRewrite(VPU::NCEConvolutionOp origOp,
                                                              mlir::PatternRewriter& rewriter) const {
    _log.trace("[{0}] Got '{1}' at '{2}'", this->getDebugName(), origOp->getName(), origOp->getLoc());

    // IC strategy table entry accepted in safeRunOnFunc: split into exactly its chunks and tag them with the chunk
    // count, so that this pass and ConvolutionSplitOverInputChannel do not re-split them with their heuristics.
    if (const auto ptc = _icTiling.find(origOp.getOperation()); ptc != _icTiling.end()) {
        const auto numChunks = getIntAttr(rewriter, ptc->second.size());
        for (auto convOp : splitOverIC(origOp, ptc->second, rewriter)) {
            convOp->setAttr(VPU::ptcICTilingAttr, numChunks);
        }
        return mlir::success();
    }

    // Split over IC supported only for NCEConvolutionOp
    // TODO: E#70421

    const auto inputShape = getShape(origOp.getInput());
    const auto inChannelDim = VPU::NCEInvariant::getActChannelDim(inputShape.size());
    const auto inputC = inputShape[inChannelDim];

    // Compute the maximum IC per tile that still allows CMX pipelining with sufficient
    // spatial workload size for good DPU efficiency (H/W >= 8, OC >= 64).
    const int64_t maxTileIC = computeMaxPipelinableIC(origOp);

    _log.trace("[{0}] op '{1}' inputShape={2} inputC={3} maxTileIC={4}", this->getDebugName(), origOp->getLoc(),
               inputShape, inputC, maxTileIC);

    if (inputC <= maxTileIC) {
        return mlir::failure();
    }

    if (shouldSkipICSplitDueToConcatAlignment(origOp, maxTileIC)) {
        _log.trace("[{0}] op '{1}' skipping IC split due to concat alignment constraint", this->getDebugName(),
                   origOp->getLoc());
        return mlir::failure();
    }

    const auto concatAlignment = getAlignmentFromConcatSlicePattern(origOp);
    const auto dynamicDequantizeAlignment =
            getAlignmentFromDynamicDequantize(origOp, _enableSplitChannelForDynamicDequantize);
    const auto icAlign = combineOptionalAlignments(concatAlignment, dynamicDequantizeAlignment);

    const auto tileICAlignment = getTileICAlignment(origOp, icAlign);
    if (tileICAlignment == 0) {
        return mlir::failure();
    }

    // Keep concat-sized tiles when concat alignment meets or exceeds the pipelining budget
    // and satisfies the full IC alignment; otherwise round down before fillDividedTiles.
    const bool preserveConcatAlignedSplit = concatAlignment >= maxTileIC && tileICAlignment == concatAlignment;
    const auto roundedMaxTileIC = alignValDown(maxTileIC, tileICAlignment);
    const auto effectiveMaxTileIC = preserveConcatAlignedSplit ? tileICAlignment : roundedMaxTileIC;
    VPUX_THROW_WHEN(effectiveMaxTileIC == 0,
                    "Cannot split IC for '{0}' at '{1}': alignment requirement (tileICAlignment={2}) exceeds the "
                    "pipelining budget (maxTileIC={3})",
                    origOp->getName(), origOp->getLoc(), tileICAlignment, maxTileIC);

    const auto maxTiles = vpux::divUp(inputC, effectiveMaxTileIC);

    if (maxTiles == 1) {
        return mlir::failure();
    }

    Shape nTilesOnDim(inputShape.size(), 1);
    nTilesOnDim[inChannelDim] = maxTiles;

    SmallVector<int64_t> alignment(inputShape.size(), 1);
    alignment[inChannelDim.ind()] = tileICAlignment;
    auto optionalAlignment = std::optional<ArrayRef<int64_t>>(alignment);
    _log.trace("[{0}] op '{1}' nTilesOnDim={2} alignment={3} icAlign={4}", this->getDebugName(), origOp->getLoc(),
               nTilesOnDim, alignment, icAlign);
    const auto tiles = fillDividedTiles(nTilesOnDim, inputShape, optionalAlignment);

    if (mlir::failed(tiles)) {
        return mlir::failure();
    }

    auto convOps = splitOverIC(origOp, tiles.value(), rewriter);

    if (preserveConcatAlignedSplit) {
        for (auto [tile, convOp] : llvm::zip_equal(tiles.value(), convOps)) {
            if (tile.shape[inChannelDim] == concatAlignment) {
                convOp->setAttr(preserveConcatAlignedICSplitAttr, rewriter.getUnitAttr());
            }
        }
    }

    return mlir::success();
}

//
//  SplitMemPermuteAndDynamicDequantizeOp
//

class SplitMemPermuteAndDynamicDequantizeOp final : public mlir::OpRewritePattern<VPU::DynamicDequantizeOp> {
public:
    SplitMemPermuteAndDynamicDequantizeOp(mlir::MLIRContext* ctx, Logger log)
            : mlir::OpRewritePattern<VPU::DynamicDequantizeOp>(ctx), _log(log) {
        this->setDebugName("SplitMemPermuteAndDynamicDequantizeOp");
    }
    mlir::LogicalResult matchAndRewrite(VPU::DynamicDequantizeOp origOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger _log;
};

mlir::LogicalResult SplitMemPermuteAndDynamicDequantizeOp::matchAndRewrite(VPU::DynamicDequantizeOp origOp,
                                                                           mlir::PatternRewriter& rewriter) const {
    _log.trace("[{0}] Got '{1}' at '{2}'", this->getDebugName(), origOp->getName(), origOp->getLoc());

    VPUX_THROW_UNLESS(origOp.getOutput().hasOneUse(), "DynamicDequantize output must have one use at '{0}'",
                      origOp->getLoc());

    auto memPermuteOp = origOp.getInput().getDefiningOp<VPU::MemPermuteOp>();
    if (memPermuteOp != nullptr && !memPermuteOp->hasOneUse()) {
        // Skip splitting MemPermuteOp if it has multiple uses
        memPermuteOp = nullptr;
    }

    SmallVector<mlir::Operation*> chain;
    auto user = *origOp.getOutput().getUsers().begin();
    while (mlir::isa_and_present<VPU::ViewLikeOpInterface>(user) && user->hasOneUse()) {
        chain.push_back(user);
        user = *user->getUsers().begin();
    }

    chain.push_back(user);

    auto sliceProducer = chain.back();
    SmallVector<VPU::SliceOp> sliceOps;
    for (auto sliceProducerUser : sliceProducer->getUsers()) {
        auto sliceOp = mlir::dyn_cast<VPU::SliceOp>(sliceProducerUser);
        VPUX_THROW_WHEN(sliceOp == nullptr, "Expected Slice user for '{0}' at '{1}', got '{2}'",
                        sliceProducer->getName(), sliceProducer->getLoc(), sliceProducerUser->getName());
        sliceOps.push_back(sliceOp);
    }

    VPUX_THROW_WHEN(sliceOps.empty(), "Expected Slice users for '{0}' at '{1}'", sliceProducer->getName(),
                    sliceProducer->getLoc());

    const auto firstSliceInShape = getShape(sliceOps.front().getInput());
    const auto firstSliceOutShape = getShape(sliceOps.front().getResult());
    const auto maybeSliceAxis = IE::getSingleDiffAxis(firstSliceInShape, firstSliceOutShape);
    VPUX_THROW_UNLESS(maybeSliceAxis.has_value(), "Expected single slice axis for Slice at '{0}'",
                      sliceOps.front()->getLoc());
    const auto sliceAxis = maybeSliceAxis.value();

    struct SliceRewriteInfo final {
        VPU::SliceOp sliceOp;
        TileInfo dequantizeOutputTile;
        std::optional<TilingInfo> memPermuteInputTiling;
        SmallVector<TileInfo> viewOutputTiles;
        SmallVector<TilingInfo> viewInputTilings;
    };

    SmallVector<SliceRewriteInfo, 1> rewriteInfos;
    for (auto sliceOp : sliceOps) {
        const auto sliceInShape = getShape(sliceOp.getInput());
        const auto sliceOutShape = getShape(sliceOp.getResult());
        const auto curSliceAxis = IE::getSingleDiffAxis(sliceInShape, sliceOutShape);
        VPUX_THROW_UNLESS(curSliceAxis.has_value() && curSliceAxis.value() == sliceAxis,
                          "Expected Slice at '{0}' to use the same single axis '{1}'", sliceOp->getLoc(), sliceAxis);

        auto sliceOffsets = Shape(parseIntArrayAttr<int64_t>(sliceOp.getStaticOffsets()));
        auto sliceAxisInfo = Shape(sliceOutShape.size(), 1);
        // Use a placeholder tiling factor to mark the sliced dimension as tiled.
        sliceAxisInfo[sliceAxis] = 2;
        TileInfo curTile(sliceOutShape, sliceOffsets, sliceAxisInfo, true);

        SmallVector<TileInfo> viewOutputTiles;
        SmallVector<TilingInfo> viewInputTilings;
        viewOutputTiles.reserve(chain.size());
        viewInputTilings.reserve(chain.size());

        for (auto chainIdx : irange(chain.size()) | reversed) {
            auto viewLikeOp = mlir::cast<VPU::TilingViewLikeOpInterface>(chain[chainIdx]);
            viewOutputTiles.insert(viewOutputTiles.begin(), curTile);
            auto inputTiling = viewLikeOp.backInferTileInfo(curTile, _log.nest());
            VPUX_THROW_UNLESS(inputTiling.tiles.size() == 1,
                              "Expected one input tile for view-like op '{0}' at '{1}', got '{2}'",
                              viewLikeOp->getName(), viewLikeOp->getLoc(), inputTiling.tiles.size());
            viewInputTilings.insert(viewInputTilings.begin(), inputTiling);
            curTile = inputTiling.tiles.front();
        }

        std::optional<TilingInfo> memPermuteInputTiling;
        if (memPermuteOp != nullptr) {
            auto inputTiling = memPermuteOp.backInferTileInfo(curTile, _log.nest());
            VPUX_THROW_UNLESS(inputTiling.tiles.size() == 1,
                              "Expected one input tile for MemPermute at '{0}', got '{1}'", memPermuteOp->getLoc(),
                              inputTiling.tiles.size());
            memPermuteInputTiling = std::move(inputTiling);
        }

        rewriteInfos.push_back({sliceOp, std::move(curTile), std::move(memPermuteInputTiling),
                                std::move(viewOutputTiles), std::move(viewInputTilings)});
    }

    const auto createSliceForTile = [&](mlir::Value value, const TileInfo& tile, mlir::Location loc) -> mlir::Value {
        if (value == nullptr) {
            return nullptr;
        }

        const auto tileAxis = tile.axis.raw();
        const auto tiledAxisIt = llvm::find_if(tileAxis, [](int64_t axisTiles) {
            return axisTiles > 1;
        });
        if (tiledAxisIt == tileAxis.end()) {
            return value;
        }

        auto valueShape = getShape(value);
        const auto tiledAxis = std::distance(tileAxis.begin(), tiledAxisIt);
        if (valueShape[Dim(tiledAxis)] == 1) {
            return value;
        }

        auto offsets = SmallVector<int64_t>(valueShape.size(), 0);
        auto sizes = SmallVector<int64_t>(valueShape.raw().begin(), valueShape.raw().end());
        offsets[tiledAxis] = tile.offsets[Dim(tiledAxis)];
        sizes[tiledAxis] = tile.shape[Dim(tiledAxis)];

        return VPU::SliceOp::create(rewriter, loc, value, offsets, sizes);
    };

    for (const auto& rewriteInfoIt : rewriteInfos | indexed) {
        const auto rewriteInfo = rewriteInfoIt.value();
        const auto index = rewriteInfoIt.index();

        auto sliceOp = rewriteInfo.sliceOp;
        rewriter.setInsertionPoint(sliceOp);

        mlir::Value inputSlice;
        if (memPermuteOp != nullptr) {
            auto memPermuteInputSlice =
                    createSliceForTile(memPermuteOp.getInput(), rewriteInfo.memPermuteInputTiling->tiles.front(),
                                       appendLoc(sliceOp.getLoc(), "_mempermute_{0}", index));

            mlir::IRMapping memPermuteMapper;
            memPermuteMapper.map(memPermuteOp.getInput(), memPermuteInputSlice);
            auto* newMemPermuteOp = rewriter.clone(*memPermuteOp, memPermuteMapper);
            newMemPermuteOp->setLoc(appendLoc(memPermuteOp->getLoc(), "_c_tile_{0}", index));

            auto newMemPermute = mlir::cast<VPU::TilingBuilderOpInterface>(newMemPermuteOp);
            newMemPermute.adjustAttrs(*rewriteInfo.memPermuteInputTiling, rewriteInfo.dequantizeOutputTile);
            vpux::inferReturnTypes(newMemPermuteOp, vpux::InferShapedTypeMode::ALL);

            inputSlice = newMemPermuteOp->getResult(0);
        } else {
            inputSlice = createSliceForTile(origOp.getInput(), rewriteInfo.dequantizeOutputTile,
                                            appendLoc(sliceOp.getLoc(), "_dequantize_in_{0}", index));
        }

        auto scaleSlice = createSliceForTile(origOp.getScale(), rewriteInfo.dequantizeOutputTile,
                                             appendLoc(sliceOp.getLoc(), "_dequantize_scale_{0}", index));
        mlir::Value zeroPointSlice = nullptr;
        if (const auto zeroPoint = origOp.getZp()) {
            auto zeroPointTile = rewriteInfo.dequantizeOutputTile;
            if (origOp.getTransposeZp()) {
                swapActChannelAndHeight(zeroPointTile);
            }
            zeroPointSlice = createSliceForTile(zeroPoint, zeroPointTile,
                                                appendLoc(sliceOp.getLoc(), "_dequantize_zp_{0}", index));
        }

        auto newDequantizeOp =
                VPU::DynamicDequantizeOp::create(rewriter, appendLoc(origOp.getLoc(), "_c_tile_{0}", index), inputSlice,
                                                 scaleSlice, zeroPointSlice, origOp.getDstElemTypeAttr());
        newDequantizeOp.setTransposeZpAttr(origOp.getTransposeZpAttr());
        if (origOp.getMultiClusterStrategyAttr() != nullptr) {
            newDequantizeOp.setMultiClusterStrategyAttr(origOp.getMultiClusterStrategyAttr());
        }

        mlir::IRMapping mapper;
        mapper.map(origOp.getOutput(), newDequantizeOp.getOutput());
        mlir::Value curValue = newDequantizeOp.getOutput();
        for (auto chainIdx : irange(chain.size())) {
            mapper.map(chain[chainIdx]->getOperand(0), curValue);
            auto* newViewLikeOp = rewriter.clone(*chain[chainIdx], mapper);
            newViewLikeOp->setLoc(appendLoc(chain[chainIdx]->getLoc(), "_c_tile_{0}", index));

            auto newViewLike = mlir::cast<VPU::TilingViewLikeOpInterface>(newViewLikeOp);
            newViewLike.adjustAttrs(rewriteInfo.viewInputTilings[chainIdx], rewriteInfo.viewOutputTiles[chainIdx],
                                    getShape(chain[chainIdx]->getResult(0)));
            vpux::inferReturnTypes(newViewLikeOp, vpux::InferShapedTypeMode::ALL);

            curValue = newViewLikeOp->getResult(0);
            mapper.map(chain[chainIdx]->getResult(0), curValue);
        }

        rewriter.replaceOp(sliceOp, curValue);
    }

    for (auto oldViewLikeOp : chain | reversed) {
        rewriter.eraseOp(oldViewLikeOp);
    }

    rewriter.eraseOp(origOp);

    if (memPermuteOp != nullptr) {
        rewriter.eraseOp(memPermuteOp);
    }

    return mlir::success();
}

//
// EnsureNCEOpsSizeRequirementsPass
//

class EnsureNCEOpsSizeRequirementsPass final :
        public VPU::impl::EnsureNCEOpsSizeRequirementsBase<EnsureNCEOpsSizeRequirementsPass> {
public:
    explicit EnsureNCEOpsSizeRequirementsPass(bool enableOutputEnsurance,
                                              bool enableDequantWeightEnsuranceBeforeStrategy, SkipOCMode skipConvOC,
                                              SkipOCMode skipEltwiseOC, bool enableSplitChannelForDynamicDequantize,
                                              bool enableICStrategyTable, Logger log) {
        this->enableOutputEnsurance = enableOutputEnsurance;
        this->enableDequantWeightEnsuranceBeforeStrategy = enableDequantWeightEnsuranceBeforeStrategy;
        this->skipConvOC = skipConvOC;
        this->skipEltwiseOC = skipEltwiseOC;
        this->enableSplitChannelForDynamicDequantize = enableSplitChannelForDynamicDequantize;
        this->enableICStrategyTable = enableICStrategyTable;
        Base::initLogger(log, Base::getArgumentName());
    }

private:
    void safeRunOnFunc() final;
};

//
// safeRunOnFunc
//

void EnsureNCEOpsSizeRequirementsPass::safeRunOnFunc() {
    auto& ctx = getContext();
    auto func = getOperation();
    auto moduleOp = func->getParentOfType<mlir::ModuleOp>();
    LoopIndexAllocator loopIndexAllocator(func);

    // IC strategy table: tuned IC chunk counts for known projection convolutions replace the pipelining heuristic.
    // Every entry is checked here, before the conversion: an accepted entry stores its tiles in icTiling, which the
    // legality callback and EnsureConvICRequirements consume; an entry that cannot be applied leaves the
    // convolution to the default IC decision, so a table entry never causes a compilation failure.
    // The table is tuned for NPU5010 only; NPU5020 shares the arch kind hashed in the keys, so the platform is
    // checked here, which also excludes developer overrides on other platforms.
    const auto* icTable = enableICStrategyTable && config::getPlatform(func) == config::Platform::NPU5010
                                  ? &VPU::loadICStrategyTable(func)
                                  : nullptr;
    // Keyed by the original convolutions, which stay alive until the conversion commits its changes.
    llvm::DenseMap<mlir::Operation*, OutputTiling> icTiling;
    if (icTable != nullptr && !icTable->empty()) {
        int64_t numCandidates = 0;
        int64_t numSplit = 0;
        int64_t numUnsplit = 0;
        int64_t numFallback = 0;
        func.walk([&](VPU::NCEConvolutionOp convOp) {
            // Any convolution can match: the descriptor key (shapes, layouts, element types, strides, padding,
            // arch kind, engine kind, DPU tiles) identifies the projection whether its filter comes from
            // DynamicDequantize directly or through a data-moving op such as an f16 weight transpose.
            // Convolutions already decided by the table (when the pass runs again on its output) are left alone.
            if (convOp->hasAttr(VPU::ptcICTilingAttr)) {
                return;
            }
            ++numCandidates;
            const auto key = VPU::getOpStrategyHashKey(convOp);
            const auto strategy = icTable->find(key);
            if (strategy == icTable->end()) {
                _log.trace("IC strategy table: no entry {0} for '{1}'", key, convOp->getLoc());
                return;
            }
            // Entries on unsupported operands, and unsplit entries above the hardware IC limit, are infeasible and
            // fall back like any other.
            const bool isApplicable = canApplyICStrategy(convOp);
            const auto inputShape = getShape(convOp.getInput());
            const auto inputC = inputShape[VPU::NCEInvariant::getActChannelDim(inputShape.size())];
            if (isApplicable && strategy->second == 1 && inputC <= VPU::NCEInvariant::VPU_DIMENSION_LIMIT) {
                _log.debug("IC strategy table: entry {0} keeps '{1}' unsplit", key, convOp->getLoc());
                convOp->setAttr(VPU::ptcICTilingAttr, getIntAttr(&ctx, int64_t(1)));
                ++numUnsplit;
                return;
            }
            auto tiles = isApplicable
                                 ? getICStrategyTiles(convOp, strategy->second, enableSplitChannelForDynamicDequantize)
                                 : mlir::FailureOr<OutputTiling>(mlir::failure());
            if (mlir::failed(tiles)) {
                _log.warning("IC strategy table entry {0} (ic_tiling={1}) cannot be applied to '{2}'; using the "
                             "default IC split",
                             key, strategy->second, convOp->getLoc());
                ++numFallback;
                return;
            }
            _log.debug("IC strategy table: entry {0} splits '{1}' into {2} IC chunks", key, convOp->getLoc(),
                       strategy->second);
            icTiling[convOp.getOperation()] = std::move(tiles.value());
            ++numSplit;
        });
        _log.debug("IC strategy table: {0} of {1} candidate convolutions matched ({2} split, {3} unsplit, {4} "
                   "fallback)",
                   numSplit + numUnsplit + numFallback, numCandidates, numSplit, numUnsplit, numFallback);
    }

    mlir::ConversionTarget target(ctx);
    mlir::RewritePatternSet patterns(&ctx);
    target.addLegalOp<VPU::SliceOp, VPU::ConcatOp>();

    target.markUnknownOpDynamicallyLegal([&](mlir::Operation* op) {
        // TODO: #-196283 There is no pattern rewriter for the VPU.NCEMatMulOp,
        // it is better to catch the illegal operation and abort compilation process as soon as possible
        if (!mlir::isa<VPU::NCEConvolutionOp, VPU::NCEMatMulOp>(op)) {
            return true;
        }

        const auto inputShape = getShape(op->getOperand(0));
        const auto inChannelDim = VPU::NCEInvariant::getActChannelDim(inputShape.size());
        if (mlir::isa<VPU::NCEMatMulOp>(op)) {
            return inputShape[inChannelDim] <= VPU::NCEInvariant::VPU_DIMENSION_LIMIT;
        }

        // For NCEConvolutionOp use the dynamic pipelining-aware IC threshold.
        auto convOp = mlir::cast<VPU::NCEConvolutionOp>(op);
        // The IC split of convolutions tagged with ptc_ic_tiling is decided by the table: only the hardware limit still
        // applies, not the pipelining threshold. Convolutions with an accepted entry must be rewritten.
        if (convOp->hasAttr(VPU::ptcICTilingAttr)) {
            return inputShape[inChannelDim] <= VPU::NCEInvariant::VPU_DIMENSION_LIMIT;
        }
        if (icTiling.contains(op)) {
            return false;
        }
        const int64_t maxTileIC = computeMaxPipelinableIC(convOp);
        if (shouldSkipICSplitDueToConcatAlignment(convOp, maxTileIC)) {
            return true;
        }
        return inputShape[inChannelDim] <= maxTileIC;
    });

    patterns.add<EnsureConvICRequirements>(&ctx, enableSplitChannelForDynamicDequantize, icTiling, _log);

    if (mlir::failed(mlir::applyPartialConversion(getOperation(), target, std::move(patterns)))) {
        signalPassFailure();
        return;
    }

    func.walk([](VPU::NCEConvolutionOp convOp) {
        convOp->removeAttr(preserveConcatAlignedICSplitAttr);
    });

    // If output shape ensurance is disabled, skip the rest of the pass
    // OC will be split at multi-cluster and tiling pass if needed
    if (!enableOutputEnsurance) {
        return;
    }

    target.markUnknownOpDynamicallyLegal([&](mlir::Operation* op) {
        if (!mlir::isa<VPU::NCEOpInterface>(op)) {
            return true;
        }

        // Fused reduce outputs produce multiple results; tiling is not yet supported for such ops.
        // Always report as legal so no tiling is attempted.
        // TODO: E#209747 implement reduce output support after tiling, and remove this check
        if (op->getNumResults() > 1) {
            return true;
        }

        if (mlir::isa<VPU::TilingInfoOpInterface>(op)) {
            const auto inputShape = getShape(op->getOperand(0));
            const auto outputShape = getShape(op->getResult(0));
            const auto numClusters = config::getTileExecutor(moduleOp).getCount();
            const auto inChannelDim = VPU::NCEInvariant::getActChannelDim(inputShape.size());
            const auto outChannelDim = VPU::NCEInvariant::getActChannelDim(outputShape.size());

            // Construct dim-specific thresholds for input and output shapes
            // In our test, extending the threshold on Dim C can improve performance by reducing workloads for SOK NCE
            // operations when the number of clusters is greater than 2
            SmallVector<int64_t> inputDimThresholds(inputShape.size(), VPU::NCEInvariant::VPU_DIMENSION_LIMIT);
            SmallVector<int64_t> outputDimThresholds(outputShape.size(), VPU::NCEInvariant::VPU_DIMENSION_LIMIT);
            if (hasSplitOverKernelStrategy(op) && numClusters > 2) {
                inputDimThresholds[inChannelDim.ind()] = VPU::NCEInvariant::VPU_DIMENSION_LIMIT * numClusters;
                outputDimThresholds[outChannelDim.ind()] = VPU::NCEInvariant::VPU_DIMENSION_LIMIT * numClusters;
            }

            auto inSizeWrongDims = getDimsOverKHWLimit(inputShape, inputDimThresholds);
            if (!inSizeWrongDims.empty()) {
                _log.nest(2).debug("Input size has dims greater than HW requirements: {0}", inSizeWrongDims);
            }
            auto outSizeWrongDims = getDimsOverKHWLimit(outputShape, outputDimThresholds);
            if (!outSizeWrongDims.empty()) {
                _log.nest(2).debug("Output size has dims greater than HW requirements: {0}", outSizeWrongDims);
            }

            // Skip slicing conv with dequant weight input before strategy is assigned : this allows for more vertical
            // fusion for large convs
            if (enableDequantWeightEnsuranceBeforeStrategy) {
                if (auto convOp = mlir::dyn_cast<VPU::NCEConvolutionOp>(op)) {
                    auto weightDequantizeOp = convOp.getFilter().getDefiningOp<VPU::DequantizeOp>();
                    if (weightDequantizeOp != nullptr) {
                        _log.nest(2).debug("Allow op {0} with dequant weights to skip dimension check before strategy "
                                           "assignment",
                                           op->getLoc());
                        return true;
                    }
                }
            }

            const auto eraseChannel = [](SmallVector<Dim>& wrongDims, Dim channelDim) {
                wrongDims.erase(std::remove(wrongDims.begin(), wrongDims.end(), channelDim), wrongDims.end());
            };

            // For SOK-compatible MatMuls defer channel split until multicluster strategy has been assigned. For some
            // workloads SOK can limit the number of channels processed by each tile to a safe limit.
            if (auto clusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(op); clusteredOp && numClusters > 1) {
                const auto isCoveredByChannelSegmentation = [&](int64_t channels) {
                    return divUp(channels, numClusters) <= VPU::NCEInvariant::VPU_DIMENSION_LIMIT;
                };
                if (mlir::isa<VPU::NCEMatMulOp>(op) && !clusteredOp.getMultiClusterStrategy().has_value() &&
                    clusteredOp.isOperationSplitOverKernelCompatible(ShapeRef(), ShapeRef(), ShapeRef())) {
                    if (isCoveredByChannelSegmentation(outputShape[outChannelDim])) {
                        _log.nest(2).debug("Defer output C split of {0} at {1} to strategy assignment", op->getName(),
                                           op->getLoc());
                        eraseChannel(outSizeWrongDims, outChannelDim);
                    }
                }
            }

            // Skip slicing C for per-channel based NCE ops, which will be handled later in tiling pass
            // This will benefit vertical fusion
            if (mlir::isa<VPU::NCEDepthConvolutionOp, VPU::NCEMaxPoolOp, VPU::NCEAveragePoolOp>(op)) {
                _log.nest(2).debug("Skip checking C dimension for per-channel based NCE op {0} at {1}", op->getName(),
                                   op->getLoc());
                eraseChannel(inSizeWrongDims, inChannelDim);
                eraseChannel(outSizeWrongDims, outChannelDim);
            }

            // For NCEConvolutionOp and NCEEltwiseOp, conditionally skip slicing OC based on mode:
            //   SKIP_NONE: always enforce OC limit.
            //   SKIP_LARGE_SPATIAL: skip OC check when H or W > 4.
            //   SKIP_ALL: always skip OC check.
            // TODO: Regressions (E#209583, E#209685, E#210083) block unconditional OC skipping. Remove the
            // spatial-gated workaround after those issues are fixed and switch the default mode for
            // VPU::NCEConvolutionOp and VPU::NCEEltwiseOp to SKIP_ALL.
            const auto applySkipOCMode = [&](SkipOCMode mode, bool isEltwise) {
                if (mode == SkipOCMode::SKIP_NONE) {
                    return;
                }
                const bool ocIsInWrongDims = llvm::is_contained(outSizeWrongDims, outChannelDim);
                if (!ocIsInWrongDims) {
                    return;
                }
                constexpr int64_t kSpatialLimit = 4;
                const auto outRank = outputShape.size();
                const bool largeSpatial = outputShape[VPU::NCEInvariant::getActHeightDim(outRank)] > kSpatialLimit ||
                                          outputShape[VPU::NCEInvariant::getActWidthDim(outRank)] > kSpatialLimit;
                const bool doSkip =
                        (mode == SkipOCMode::SKIP_ALL) || (mode == SkipOCMode::SKIP_LARGE_SPATIAL && largeSpatial);
                if (doSkip) {
                    _log.nest(2).debug("Skip checking OC dimension for {0} at {1} (mode={2})", op->getName(),
                                       op->getLoc(), mode);
                    eraseChannel(outSizeWrongDims, outChannelDim);
                    if (isEltwise) {
                        eraseChannel(inSizeWrongDims, inChannelDim);
                    }
                }
            };
            if (mlir::isa<VPU::NCEConvolutionOp>(op)) {
                applySkipOCMode(skipConvOC, /*isEltwise=*/false);
            } else if (mlir::isa<VPU::NCEEltwiseOp>(op)) {
                applySkipOCMode(skipEltwiseOC, /*isEltwise=*/true);
            }

            return inSizeWrongDims.empty() && outSizeWrongDims.empty();
        }

        return true;
    });

    mlir::RewritePatternSet nceSizeRequirementPatterns(&ctx);
    nceSizeRequirementPatterns.add<EnsureNCEOpSizeRequirements>(&ctx, loopIndexAllocator, _log);

    if (mlir::failed(mlir::applyPartialConversion(getOperation(), target, std::move(nceSizeRequirementPatterns)))) {
        signalPassFailure();
    }

    // `SplitMemPermuteAndDynamicDequantizeOp` is only applicable for the platforms that support
    // `DynamicDequantConvVFPattern`
    if (!enableSplitChannelForDynamicDequantize) {
        return;
    }

    target.addDynamicallyLegalOp<VPU::DynamicDequantizeOp>([&](VPU::DynamicDequantizeOp dynamicDQ) {
        if (!dynamicDQ.getOutput().hasOneUse()) {
            return true;
        }

        SmallVector<mlir::Operation*> chain;
        auto curOp = *dynamicDQ.getOutput().getUsers().begin();
        while (mlir::isa_and_present<VPU::ViewLikeOpInterface>(curOp) && curOp->hasOneUse()) {
            chain.push_back(curOp);
            curOp = *curOp->getUsers().begin();
        }

        if (curOp->use_empty() || !mlir::isa_and_present<VPU::ViewLikeOpInterface>(curOp)) {
            return true;
        }
        chain.push_back(curOp);

        auto firstSliceOp = mlir::dyn_cast_if_present<VPU::SliceOp>(*curOp->getUsers().begin());
        if (firstSliceOp == nullptr) {
            return true;
        }

        const auto firstSliceInShape = getShape(firstSliceOp.getInput());
        const auto firstSliceOutShape = getShape(firstSliceOp.getResult());
        const auto firstSliceAxis = IE::getSingleDiffAxis(firstSliceInShape, firstSliceOutShape);
        if (!firstSliceAxis.has_value()) {
            return true;
        }

        // AffineReshape/ShapeCast can back-infer a slice only as multiple rectangular input tiles. e.g,
        // AffineReshape [1, 3584, 148, 128] -> [3584, 18944, 1, 1] maps output dim1 to input dims 2 and 3;
        // a [3584, 6320, 1, 1] slice spans 49 full rows and 48 elements of the next row will fail the back-inference.
        const auto isSupportedByViewChain = [&](VPU::SliceOp sliceOp) {
            const auto sliceOutShape = getShape(sliceOp.getResult());
            auto sliceOffsets = Shape(parseIntArrayAttr<int64_t>(sliceOp.getStaticOffsets()));
            auto sliceAxisInfo = Shape(sliceOutShape.size(), 1);
            sliceAxisInfo[firstSliceAxis.value()] = 2;
            TileInfo curTile(sliceOutShape, sliceOffsets, sliceAxisInfo, true);

            for (auto chainIdx : irange(chain.size()) | reversed) {
                auto viewLikeOp = mlir::dyn_cast<VPU::TilingViewLikeOpInterface>(chain[chainIdx]);
                if (viewLikeOp == nullptr || !viewLikeOp.isSupportedOutTile(curTile)) {
                    return false;
                }

                auto inputTiling = viewLikeOp.backInferTileInfo(curTile, _log.nest());
                if (inputTiling.tiles.size() != 1) {
                    return false;
                }
                curTile = inputTiling.tiles.front();
            }

            return true;
        };

        return !llvm::all_of(curOp->getUsers(), [&](auto sliceProducerUser) {
            auto sliceOp = mlir::dyn_cast<VPU::SliceOp>(sliceProducerUser);
            if (sliceOp == nullptr) {
                return false;
            }

            const auto sliceInShape = getShape(sliceOp.getInput());
            const auto sliceOutShape = getShape(sliceOp.getResult());
            const auto sliceAxis = IE::getSingleDiffAxis(sliceInShape, sliceOutShape);
            return sliceAxis.has_value() && sliceAxis.value() == firstSliceAxis.value() &&
                   isSupportedByViewChain(sliceOp);
        });
    });

    mlir::RewritePatternSet splitDynamicDequantizePatterns(&ctx);
    // Convert pattern
    //                                                           -> Slice
    // MemPermute (optional) -> DynamicDequantize -> ViewLikeOps -> Slice
    //                                                           -> Slice
    // To
    //
    // Slice -> MemPermute (optional) -> DynamicDequantize -> ViewLikeOps
    // Slice -> MemPermute (optional) -> DynamicDequantize -> ViewLikeOps
    // Slice -> MemPermute (optional) -> DynamicDequantize -> ViewLikeOps
    splitDynamicDequantizePatterns.add<SplitMemPermuteAndDynamicDequantizeOp>(&ctx, _log);

    if (mlir::failed(mlir::applyPartialConversion(getOperation(), target, std::move(splitDynamicDequantizePatterns)))) {
        signalPassFailure();
    }
}

}  // namespace

//
// createEnsureNCEOpsSizeRequirementsPass
//

std::unique_ptr<mlir::Pass> vpux::VPU::createEnsureNCEOpsSizeRequirementsPass(
        bool enableOutputEnsurance, bool enableDequantWeightEnsuranceBeforeStrategy, SkipOCMode skipConvOC,
        SkipOCMode skipEltwiseOC, bool enableSplitChannelForDynamicDequantize, bool enableICStrategyTable, Logger log) {
    return std::make_unique<EnsureNCEOpsSizeRequirementsPass>(
            enableOutputEnsurance, enableDequantWeightEnsuranceBeforeStrategy, skipConvOC, skipEltwiseOC,
            enableSplitChannelForDynamicDequantize, enableICStrategyTable, log);
}
