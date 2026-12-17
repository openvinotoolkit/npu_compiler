//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/core/layers.hpp"
#include "vpux/compiler/dialect/IE/IR/dialect.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/data_movement.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/pooling.hpp"
#include "vpux/compiler/dialect/IE/transforms/passes.hpp"
#include "vpux/compiler/utils/attributes.hpp"
#include "vpux/compiler/utils/rewriter.hpp"

#include <mlir/Transforms/DialectConversion.h>

#include <algorithm>

namespace vpux::IE {
#define GEN_PASS_DECL_HANDLEEXCLUDEPADFORAVGPOOL
#define GEN_PASS_DEF_HANDLEEXCLUDEPADFORAVGPOOL
#include "vpux/compiler/dialect/IE/passes.hpp.inc"
}  // namespace vpux::IE

using namespace vpux;

namespace {

mlir::Value createSubAvgPool(IE::AvgPoolOp origOp, mlir::PatternRewriter& rewriter, ArrayRef<int64_t> begins,
                             ArrayRef<int64_t> ends, mlir::ArrayAttr avgPoolOpKernelAttr,
                             mlir::ArrayAttr avgPoolOpStridesAttr, StringRef locSuffix) {
    mlir::MLIRContext* ctx = origOp->getContext();
    const auto beginMask = getIntArrayAttr(ctx, ArrayRef({1, 1, 0, 0}));
    const auto endMask = getIntArrayAttr(ctx, ArrayRef({1, 1, 0, 0}));
    const auto newAxisMask = getIntArrayAttr(ctx, ArrayRef({0, 0, 0, 0}));
    const auto shrinkAxisMask = getIntArrayAttr(ctx, ArrayRef({0, 0, 0, 0}));
    const auto ellipsisMask = getIntArrayAttr(ctx, ArrayRef({0, 0, 0, 0}));
    const auto stridesAttr = getIntArrayAttr(ctx, ArrayRef({1, 1, 1, 1}));
    const auto beginsAttr = getIntArrayAttr(ctx, begins);
    const auto endsAttr = getIntArrayAttr(ctx, ends);

    auto stridedSliceOp = rewriter.createOrFold<IE::StridedSliceOp>(
            takeOpLoc(origOp, "slice_{0}", locSuffix), origOp.getInput(), nullptr, nullptr, nullptr, beginsAttr,
            endsAttr, stridesAttr, beginMask, endMask, newAxisMask, shrinkAxisMask, ellipsisMask);

    const auto zeroPadAttr = getIntArrayAttr(ctx, ArrayRef({0, 0}));

    auto avgPoolOp = IE::AvgPoolOp::create(rewriter, takeOpLoc(origOp, "pool_{0}", locSuffix),
                                           stridedSliceOp == nullptr ? origOp.getInput() : stridedSliceOp,
                                           origOp.getScale(), avgPoolOpKernelAttr, avgPoolOpStridesAttr, zeroPadAttr,
                                           zeroPadAttr, origOp.getRoundingTypeAttr(), nullptr, origOp.getPostOpAttr(),
                                           origOp.getClampAttr(), origOp.getStaticScaleAttr(),
                                           origOp.getOutputPaddingAttr(), origOp.getInputPaddingAttr());
    return avgPoolOp.getOutput();
}

//
// AveragePoolRewriter
//

class AveragePoolRewriter final : public mlir::OpRewritePattern<IE::AvgPoolOp> {
public:
    AveragePoolRewriter(mlir::MLIRContext* ctx, Logger log): mlir::OpRewritePattern<IE::AvgPoolOp>(ctx), _log(log) {
        setDebugName("AveragePoolRewriter");
    }

    mlir::LogicalResult matchAndRewrite(IE::AvgPoolOp origOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger _log;
};

mlir::LogicalResult AveragePoolRewriter::matchAndRewrite(IE::AvgPoolOp origOp, mlir::PatternRewriter& rewriter) const {
    _log.trace("[{0}] Got AveragePool layer at '{1}'", getDebugName(), origOp->getLoc());
    auto nestLog = _log.nest();
    auto* ctx = origOp->getContext();

    const auto padsBegin = parseIntArrayAttr<int64_t>(origOp.getPadsBegin());
    const auto padsEnd = parseIntArrayAttr<int64_t>(origOp.getPadsEnd());

    const auto outputShape = getShape(origOp.getOutput());
    const auto outputWidth = outputShape[Dims4D::Act::W];
    const auto outputHeight = outputShape[Dims4D::Act::H];
    const auto inputShape = getShape(origOp.getInput());
    const auto inputWidth = inputShape[Dims4D::Act::W];
    const auto inputHeight = inputShape[Dims4D::Act::H];
    const auto origStrides = parseIntArrayAttr<int64_t>(origOp.getStrides());
    const auto kernelSize = parseIntArrayAttr<int64_t>(origOp.getKernelSize());
    auto kernelHeight = kernelSize[Dims4D::Kernel::Y.ind()];
    auto kernelWidth = kernelSize[Dims4D::Kernel::X.ind()];
    SmallVector<mlir::Value> inputs;
    SmallVector<SmallVector<int64_t>> staticOffsets;
    nestLog.trace("Create AvgPool center op without any padding");
    auto stridePadsbeginHDiff =
            padsBegin[Dims4D::PadsBegin::Top.ind()] == 0
                    ? 0
                    : origStrides[Dims4D::Strides::Y.ind()] - padsBegin[Dims4D::PadsBegin::Top.ind()];
    const auto beginH = stridePadsbeginHDiff > 0 ? stridePadsbeginHDiff : 0;
    auto stridePadsbeginWDiff =
            padsBegin[Dims4D::PadsBegin::Left.ind()] == 0
                    ? 0
                    : origStrides[Dims4D::Strides::X.ind()] - padsBegin[Dims4D::PadsBegin::Left.ind()];
    const auto beginW = stridePadsbeginWDiff > 0 ? stridePadsbeginWDiff : 0;

    // Handle the case of kernelSize = dataShape + pads
    if (kernelHeight > inputHeight) {
        kernelHeight -= (padsBegin[Dims4D::PadsBegin::Top.ind()] + padsEnd[Dims4D::PadsEnd::Bottom.ind()]);
    }
    if (kernelWidth > inputWidth) {
        kernelWidth -= (padsBegin[Dims4D::PadsBegin::Left.ind()] + padsEnd[Dims4D::PadsEnd::Right.ind()]);
    }
    auto centerKernelAttr = getIntArrayAttr(ctx, ArrayRef({kernelHeight, kernelWidth}));

    // Input window of the last output row / column. With FLOOR rounding the end padding is not always
    // reached: e.g. H = 12, kernel = 3, stride = 2, pads = 1 gives 6 output rows and the last one reads
    // input rows [9, 12), i.e. the bottom padding row is not used. So the window size must be computed
    // from the actual position of the last window instead of `kernel - padsEnd`.
    const auto lastWindowBeginH = std::max<int64_t>(
            (outputHeight - 1) * origStrides[Dims4D::Strides::Y.ind()] - padsBegin[Dims4D::PadsBegin::Top.ind()], 0);
    const auto lastWindowH = std::min(kernelHeight, inputHeight - lastWindowBeginH);
    const auto lastWindowEndH = lastWindowBeginH + lastWindowH;
    const auto lastWindowBeginW = std::max<int64_t>(
            (outputWidth - 1) * origStrides[Dims4D::Strides::X.ind()] - padsBegin[Dims4D::PadsBegin::Left.ind()], 0);
    const auto lastWindowW = std::min(kernelWidth, inputWidth - lastWindowBeginW);
    const auto lastWindowEndW = lastWindowBeginW + lastWindowW;

    auto avgCenterOp =
            createSubAvgPool(origOp, rewriter, /*begins=*/
                             {0, 0, beginH, beginW},
                             /*ends=*/{0, 0, inputHeight, inputWidth}, centerKernelAttr, origOp.getStrides(), "center");

    // The padsEnd attribute maybe redundant. e.g.
    // input: 1x256x96x32xf16, output: 1x256x48x16xf16
    // kernel_size = [2, 2], pads_begin = [0, 0], pads_end = [1, 1], strides = [2, 2]
    // For this specific case, only avgCenterOp should exist.
    const auto zeros = SmallVector<int64_t>{0, 0};
    if (padsBegin == zeros) {
        auto avgCenterOutputShape = getShape(avgCenterOp);
        if (avgCenterOutputShape == outputShape) {
            rewriter.replaceOp(origOp, avgCenterOp);
            return mlir::success();
        }
    }

    inputs.push_back(avgCenterOp);
    staticOffsets.push_back({0, 0, padsBegin[Dims4D::PadsBegin::Top.ind()] == 0 ? 0 : 1,
                             padsBegin[Dims4D::PadsBegin::Left.ind()] == 0 ? 0 : 1});

    nestLog.trace("Create SubAvgPool operation for top left corner");
    auto cornerKernelH = kernelHeight - padsBegin[Dims4D::PadsBegin::Top.ind()];
    auto cornerKernelW = kernelWidth - padsBegin[Dims4D::PadsBegin::Left.ind()];
    auto cornerKernelAttr = getIntArrayAttr(ctx, ArrayRef({cornerKernelH, cornerKernelW}));
    const auto cornerStridesAttr = getIntArrayAttr(ctx, ArrayRef({1, 1}));

    if (padsBegin[Dims4D::PadsBegin::Top.ind()] != 0 && padsBegin[Dims4D::PadsBegin::Left.ind()] != 0) {
        inputs.push_back(createSubAvgPool(origOp, rewriter, /*begins=*/{0, 0, 0, 0},
                                          /*ends=*/{0, 0, cornerKernelH, cornerKernelW}, cornerKernelAttr,
                                          cornerStridesAttr, "top_left"));
        staticOffsets.push_back({0, 0, 0, 0});
    }

    nestLog.trace("Create SubAvgPool operation for top right corner");
    if (padsBegin[Dims4D::PadsBegin::Top.ind()] != 0 && padsEnd[Dims4D::PadsEnd::Right.ind()] != 0) {
        cornerKernelAttr = getIntArrayAttr(ctx, ArrayRef({cornerKernelH, lastWindowW}));
        inputs.push_back(createSubAvgPool(origOp, rewriter, /*begins=*/{0, 0, 0, lastWindowBeginW},
                                          /*ends=*/{0, 0, cornerKernelH, lastWindowEndW}, cornerKernelAttr,
                                          cornerStridesAttr, "top_right"));
        staticOffsets.push_back({0, 0, 0, ((outputWidth - 1))});
    }

    nestLog.trace("Create SubAvgPool operation for bottom right corner");
    if (padsEnd[Dims4D::PadsEnd::Bottom.ind()] != 0 && padsEnd[Dims4D::PadsEnd::Right.ind()] != 0) {
        cornerKernelAttr = getIntArrayAttr(ctx, ArrayRef({lastWindowH, lastWindowW}));
        inputs.push_back(createSubAvgPool(origOp, rewriter,
                                          /*begins=*/{0, 0, lastWindowBeginH, lastWindowBeginW},
                                          /*ends=*/{0, 0, lastWindowEndH, lastWindowEndW}, cornerKernelAttr,
                                          cornerStridesAttr, "bottom_right"));
        staticOffsets.push_back({0, 0, (outputHeight - 1), (outputWidth - 1)});
    }

    nestLog.trace("Create SubAvgPool operation for bottom left corner");
    if (padsEnd[Dims4D::PadsEnd::Bottom.ind()] != 0 && padsBegin[Dims4D::PadsBegin::Left.ind()] != 0) {
        cornerKernelW = kernelWidth - padsBegin[Dims4D::PadsBegin::Left.ind()];
        cornerKernelAttr = getIntArrayAttr(ctx, ArrayRef({lastWindowH, cornerKernelW}));
        inputs.push_back(createSubAvgPool(origOp, rewriter, /*begins=*/{0, 0, lastWindowBeginH, 0},
                                          /*ends=*/{0, 0, lastWindowEndH, cornerKernelW}, cornerKernelAttr,
                                          cornerStridesAttr, "bottom_left"));
        staticOffsets.push_back({0, 0, (outputHeight - 1), 0});
    }
    nestLog.trace("Create SubAvgPool operation for left side");

    const auto verticalKernelH = kernelHeight;
    auto verticalKernelW = kernelWidth - padsBegin[Dims4D::PadsBegin::Left.ind()];
    SmallVector<int64_t> verticalStrides({origStrides[Dims4D::Strides::Y.ind()], 1});
    auto verticalStridesAttr = getIntArrayAttr(ctx, ArrayRef({verticalStrides[0], verticalStrides[1]}));
    auto verticalKernelAttr = getIntArrayAttr(ctx, ArrayRef({verticalKernelH, verticalKernelW}));
    if (padsBegin[Dims4D::PadsBegin::Left.ind()] != 0) {
        inputs.push_back(createSubAvgPool(origOp, rewriter, /*begins=*/{0, 0, beginH, 0},
                                          /*ends=*/{0, 0, inputHeight, verticalKernelW}, verticalKernelAttr,
                                          verticalStridesAttr, "left"));
        staticOffsets.push_back({0, 0, padsBegin[Dims4D::PadsBegin::Top.ind()] == 0 ? 0 : 1, 0});
    }

    nestLog.trace("Create SubAvgPool operation for right side");
    if (padsEnd[Dims4D::PadsEnd::Right.ind()] != 0) {
        verticalKernelAttr = getIntArrayAttr(ctx, ArrayRef({verticalKernelH, lastWindowW}));
        inputs.push_back(createSubAvgPool(origOp, rewriter, /*begins=*/{0, 0, beginH, lastWindowBeginW},
                                          /*ends=*/{0, 0, inputHeight, lastWindowEndW}, verticalKernelAttr,
                                          verticalStridesAttr, "right"));
        staticOffsets.push_back({0, 0, padsBegin[Dims4D::PadsBegin::Top.ind()] == 0 ? 0 : 1, (outputWidth - 1)});
    }

    nestLog.trace("Create SubAvgPool operation for top side");

    auto horizontalKernelH = kernelHeight - padsBegin[Dims4D::PadsBegin::Top.ind()];
    const auto horizontalKernelW = kernelWidth;
    SmallVector<int64_t> horizontalStrides({1, origStrides[Dims4D::Strides::X.ind()]});

    auto horizontalStridesAttr = getIntArrayAttr(ctx, ArrayRef({horizontalStrides[0], horizontalStrides[1]}));
    auto horizontalKernelAttr = getIntArrayAttr(ctx, ArrayRef({horizontalKernelH, horizontalKernelW}));
    if (padsBegin[Dims4D::PadsBegin::Top.ind()] != 0) {
        inputs.push_back(createSubAvgPool(origOp, rewriter, /*begins=*/{0, 0, 0, beginW},
                                          /*ends=*/{0, 0, horizontalKernelH, inputWidth}, horizontalKernelAttr,
                                          horizontalStridesAttr, "top"));
        staticOffsets.push_back({0, 0, 0, padsBegin[Dims4D::PadsBegin::Left.ind()] == 0 ? 0 : 1});
    }

    nestLog.trace("Create SubAvgPool operation for bottom side");
    horizontalKernelAttr = getIntArrayAttr(ctx, ArrayRef({lastWindowH, horizontalKernelW}));
    if (padsEnd[Dims4D::PadsEnd::Bottom.ind()] != 0) {
        inputs.push_back(createSubAvgPool(origOp, rewriter, /*begins=*/{0, 0, lastWindowBeginH, beginW},
                                          /*ends=*/{0, 0, lastWindowEndH, inputWidth}, horizontalKernelAttr,
                                          horizontalStridesAttr, "bottom"));
        staticOffsets.push_back({0, 0, (outputHeight - 1), padsBegin[Dims4D::PadsBegin::Left.ind()] == 0 ? 0 : 1});
    }
    mlir::ArrayAttr staticOffsetsAttr = getIntArrayOfArray(ctx, staticOffsets);
    auto concatOp = rewriter.replaceOpWithNewOp<IE::ConcatOp>(origOp, origOp.getType(), inputs, staticOffsetsAttr);
    extendOpLoc(concatOp, "out_concat");
    return mlir::success();
}

//
// HandleExcludePadForAvgPoolPass
//

class HandleExcludePadForAvgPoolPass final :
        public IE::impl::HandleExcludePadForAvgPoolBase<HandleExcludePadForAvgPoolPass> {
public:
    explicit HandleExcludePadForAvgPoolPass(Logger log) {
        Base::initLogger(log, Base::getArgumentName());
    }

private:
    void safeRunOnFunc() final;
};

void HandleExcludePadForAvgPoolPass::safeRunOnFunc() {
    auto& ctx = getContext();

    mlir::ConversionTarget target(ctx);
    target.addDynamicallyLegalOp<IE::AvgPoolOp>([&](IE::AvgPoolOp op) {
        const auto inputType = mlir::cast<vpux::NDTypeInterface>(op.getInput().getType());
        // Only suport input Rank == 4.
        if (inputType.getRank() != 4) {
            return true;
        }
        if (!op.getExcludePads() || op.getRoundingType() != vpux::IE::RoundingType::FLOOR) {
            return true;
        }
        const auto padsBegin = parseIntArrayAttr<int64_t>(op.getPadsBegin());
        const auto padsEnd = parseIntArrayAttr<int64_t>(op.getPadsEnd());
        const auto zeros = SmallVector<int64_t>{0, 0};
        if (padsBegin == zeros && padsEnd == zeros) {
            return true;
        }
        return false;
    });

    target.addLegalOp<IE::StridedSliceOp>();
    target.addLegalOp<IE::ConcatOp>();

    mlir::RewritePatternSet patterns(&ctx);
    patterns.add<AveragePoolRewriter>(&ctx, _log);

    auto func = getOperation();
    if (mlir::failed(mlir::applyPartialConversion(func, target, std::move(patterns)))) {
        signalPassFailure();
    }
}

}  // namespace

//
// HandleExcludePadForAvgPoolPass
//

std::unique_ptr<mlir::Pass> vpux::IE::createHandleExcludePadForAvgPoolPass(Logger log) {
    return std::make_unique<HandleExcludePadForAvgPoolPass>(log);
}
