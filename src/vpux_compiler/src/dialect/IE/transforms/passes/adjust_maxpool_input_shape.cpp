//
// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/core/layers.hpp"
#include "vpux/compiler/dialect/IE/IR/dialect.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/pooling.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/shape_manipulation.hpp"
#include "vpux/compiler/dialect/IE/transforms/passes.hpp"
#include "vpux/compiler/dialect/IE/utils/pooling_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/nce_invariant.hpp"
#include "vpux/compiler/utils/attributes.hpp"
#include "vpux/compiler/utils/factors.hpp"
#include "vpux/compiler/utils/rewriter.hpp"
#include "vpux/compiler/utils/walk_utils.hpp"

namespace vpux::IE {
#define GEN_PASS_DECL_ADJUSTMAXPOOLINPUTSHAPE
#define GEN_PASS_DEF_ADJUSTMAXPOOLINPUTSHAPE
#include "vpux/compiler/dialect/IE/passes.hpp.inc"
}  // namespace vpux::IE

using namespace vpux;

namespace {

//
// ReshapeMaxPoolOutput1x1
//

/*
    Convert maxpool from
                                      reshape
                                         |
           input                       input
       [1, C, H, 1]         =>    [1, C, H/Int, Int]
            or                          or
       [1, C, 1, W]         =>    [1, C, Int, W/Int]
            |                            |
          maxpool                     maxpool
            |                            |
          output                      output
        [1, C, 1, 1]                 [1, C, 1, 1]
   */

class ReshapeMaxPoolOutput1x1 final : public mlir::OpRewritePattern<IE::MaxPoolOp> {
public:
    ReshapeMaxPoolOutput1x1(mlir::MLIRContext* ctx, Logger log): mlir::OpRewritePattern<IE::MaxPoolOp>(ctx), _log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(IE::MaxPoolOp origOp, mlir::PatternRewriter& rewriter) const final;
    bool isLegalOpToConvert(IE::MaxPoolOp& origOp) const;

private:
    Logger _log;
};

bool ReshapeMaxPoolOutput1x1::isLegalOpToConvert(IE::MaxPoolOp& origOp) const {
    const auto inputShape = getShape(origOp.getInput());
    const auto outputShape = getShape(origOp.getOutput());
    const auto kernelShape = parseIntArrayAttr<int64_t>(origOp.getKernelSize());

    if (inputShape.size() != 4 || kernelShape.size() != 2) {
        _log.trace("Can't handle input size: {0} and output size: {1} case.", inputShape.size(), kernelShape.size());
        return false;
    }

    if ((inputShape[Dims4D::Act::H] != 1 && inputShape[Dims4D::Act::W] != 1) ||
        (inputShape[Dims4D::Act::H] == 1 && inputShape[Dims4D::Act::W] == 1)) {
        _log.trace("Can't handle input Act shape [{0},{1}}]", inputShape[Dims4D::Act::H], inputShape[Dims4D::Act::W]);
        return false;
    }

    if (outputShape[Dims4D::Act::H] != 1 || outputShape[Dims4D::Act::W] != 1) {
        _log.trace("Can't handle output Act shape [{0},{1}}]", outputShape[Dims4D::Act::H],
                   outputShape[Dims4D::Act::W]);
        return false;
    }

    auto padsBeginEqualToZero = llvm::all_of(parseIntArrayAttr<int64_t>(origOp.getPadsBegin()), [](const int64_t pad) {
        return pad == 0;
    });

    auto padsEndEqualToZero = llvm::all_of(parseIntArrayAttr<int64_t>(origOp.getPadsEnd()), [](const int64_t pad) {
        return pad == 0;
    });

    if (!padsBeginEqualToZero || !padsEndEqualToZero) {
        _log.trace("Can't handle maxpool with pads");
        return false;
    }

    return true;
}

mlir::LogicalResult ReshapeMaxPoolOutput1x1::matchAndRewrite(IE::MaxPoolOp origOp,
                                                             mlir::PatternRewriter& rewriter) const {
    _log.trace("[{0}] Got MaxPool layer at '{1}'", getDebugName(), origOp->getLoc());

    auto ctx = origOp->getContext();

    if (!isLegalOpToConvert(origOp)) {
        return mlir::failure();
    }

    _log.trace("Adjust input shape for maxpool at '{0}'", origOp->getLoc());
    const auto inputShape = getShape(origOp.getInput());
    const auto& dimSize = vpux::getFactorsList(inputShape[Dims4D::Act::H] * inputShape[Dims4D::Act::W]);

    if (dimSize.empty()) {
        return mlir::failure();
    }

    if (dimSize.back().first == inputShape[Dims4D::Act::H] && dimSize.back().second == inputShape[Dims4D::Act::W]) {
        return mlir::failure();
    }

    const SmallVector<int64_t> newInShape = {inputShape[Dims4D::Act::N], inputShape[Dims4D::Act::C],
                                             dimSize.back().first, dimSize.back().second};

    const auto inputShapeAttr = getIntArrayAttr(ctx, newInShape);

    SmallVector<SmallVector<int64_t>> inDimMapping{{Dims4D::Act::N.ind()}, {Dims4D::Act::C.ind()}};

    if (inputShape[Dims4D::Act::H] > inputShape[Dims4D::Act::W]) {
        inDimMapping.push_back({Dims4D::Act::H.ind()});
        inDimMapping.push_back({Dims4D::Act::H.ind(), Dims4D::Act::W.ind()});
    } else {
        inDimMapping.push_back({Dims4D::Act::H.ind(), Dims4D::Act::W.ind()});
        inDimMapping.push_back({Dims4D::Act::W.ind()});
    }

    auto newInputResult = rewriter.createOrFold<IE::AffineReshapeOp>(
            takeOpLoc(origOp, "reshape_in"), origOp.getInput(), getIntArrayOfArray(ctx, inDimMapping), inputShapeAttr);

    std::array<int64_t, 2> newMaxPoolKernel = {dimSize.back().first, dimSize.back().second};
    const auto newMaxPoolKernelAttr = getIntArrayAttr(ctx, ArrayRef(newMaxPoolKernel));

    auto newMaxPoolOp = rewriter.replaceOpWithNewOp<IE::MaxPoolOp>(
            origOp, origOp.getOutput().getType(), newInputResult, origOp.getScale(), newMaxPoolKernelAttr,
            origOp.getStridesAttr(), origOp.getPadsBeginAttr(), origOp.getPadsEndAttr(), origOp.getRoundingType(),
            origOp.getPostOpAttr(), origOp.getClampAttr(), origOp.getStaticScaleAttr(), origOp.getOutputPaddingAttr(),
            origOp.getInputPaddingAttr());

    _log.trace("Replace with new maxpool '{0}' ", newMaxPoolOp);

    return mlir::success();
}

//
// ReshapeMaxPoolInputWithStride
//

// Split a row into equally sized rows of complete pooling windows. ReshapeMaxPool
// first transposes eligible columns so that consecutive elements stay in each window.

class ReshapeMaxPoolInputWithStride final : public mlir::OpRewritePattern<IE::MaxPoolOp> {
public:
    ReshapeMaxPoolInputWithStride(mlir::MLIRContext* ctx, Logger log)
            : mlir::OpRewritePattern<IE::MaxPoolOp>(ctx), _log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(IE::MaxPoolOp origOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger _log;
};

mlir::LogicalResult ReshapeMaxPoolInputWithStride::matchAndRewrite(IE::MaxPoolOp origOp,
                                                                   mlir::PatternRewriter& rewriter) const {
    _log.trace("[{0}] Got MaxPool layer at '{1}'", getDebugName(), origOp->getLoc());

    auto ctx = origOp->getContext();

    const auto inputShape = getShape(origOp.getInput());
    // A direct H -> [H / alignment, alignment] split would interleave the windows.
    if (inputShape.size() != 4 || inputShape[Dims4D::Act::H] != 1) {
        return mlir::failure();
    }

    const auto kernel = parseIntArrayAttr<int64_t>(origOp.getKernelSize());
    const auto strides = parseIntArrayAttr<int64_t>(origOp.getStrides());
    if (kernel.size() != 2 || strides.size() != 2 || kernel[0] != 1 || strides[0] != 1 ||
        !IE::canReshapeStridedMaxPool(origOp, inputShape[Dims4D::Act::W], kernel[1], strides[1], _log)) {
        return mlir::failure();
    }

    _log.trace("Adjust input shape for maxpool at '{0}'", origOp->getLoc());
    using namespace Dims4D::Act;
    constexpr auto alignment = VPU::NCEInvariant::VPU_SPATIAL_ALIGNMENT;
    const SmallVector<int64_t> newInShape = {inputShape[N], inputShape[C], alignment, inputShape[W] / alignment};
    const auto inputShapeAttr = getIntArrayAttr(ctx, newInShape);
    const SmallVector<SmallVector<int64_t>> inDimMapping{{N.ind()}, {C.ind()}, {H.ind()}, {H.ind(), W.ind()}};

    auto newInputResult = rewriter.createOrFold<IE::AffineReshapeOp>(
            takeOpLoc(origOp, "reshape_in"), origOp.getInput(), getIntArrayOfArray(ctx, inDimMapping), inputShapeAttr);
    mlir::IRMapping mapper;
    mapper.map(origOp.getInput(), newInputResult);
    auto newMaxPoolOp = mlir::dyn_cast<IE::MaxPoolOp>(rewriter.clone(*origOp, mapper));

    const auto outputShape = getShape(origOp.getOutput());
    const Shape newOutputShape{outputShape[N], outputShape[C], alignment, outputShape[W] / alignment};
    auto newOutputType = mlir::cast<vpux::NDTypeInterface>(newMaxPoolOp.getOutput().getType());
    newOutputType = newOutputType.changeShape(newOutputShape);
    newMaxPoolOp.getOutput().setType(mlir::cast<mlir::RankedTensorType>(newOutputType));
    const auto outShapeAttr = getIntArrayAttr(ctx, outputShape.raw());
    const SmallVector<SmallVector<int64_t>> outDimMapping{{N.ind()}, {C.ind()}, {H.ind(), W.ind()}, {W.ind()}};

    rewriter.replaceOpWithNewOp<IE::AffineReshapeOp>(origOp, newMaxPoolOp.getOutput(),
                                                     getIntArrayOfArray(ctx, outDimMapping), outShapeAttr);

    _log.trace("Replace with new maxpool with stride '{0}' ", newMaxPoolOp);

    return mlir::success();
}

//
// AdjustMaxPoolInputShape
//

class AdjustMaxPoolInputShapePass final : public IE::impl::AdjustMaxPoolInputShapeBase<AdjustMaxPoolInputShapePass> {
public:
    explicit AdjustMaxPoolInputShapePass(Logger log) {
        Base::initLogger(log, Base::getArgumentName());
    }

private:
    void safeRunOnFunc() final;
};

void AdjustMaxPoolInputShapePass::safeRunOnFunc() {
    auto& ctx = getContext();
    auto func = getOperation();

    mlir::RewritePatternSet patterns(&ctx);
    patterns.add<ReshapeMaxPoolOutput1x1>(&ctx, _log);
    patterns.add<ReshapeMaxPoolInputWithStride>(&ctx, _log);

    collectOpsAndApplyPatterns(func, std::move(patterns));
}
}  // namespace

//
// createAdjustMaxPoolInputShapePass
//

std::unique_ptr<mlir::Pass> vpux::IE::createAdjustMaxPoolInputShapePass(Logger log) {
    return std::make_unique<AdjustMaxPoolInputShapePass>(log);
}
