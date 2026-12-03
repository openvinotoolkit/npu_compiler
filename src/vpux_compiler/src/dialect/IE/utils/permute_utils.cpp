//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/IE/utils/permute_utils.hpp"
#include "vpux/compiler/core/tiling.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/data_type.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/specialized.hpp"
#include "vpux/compiler/dialect/config/IR/utils.hpp"
#include "vpux/compiler/dialect/const/ops.hpp"
#include "vpux/compiler/dialect/const/utils/sub_byte.hpp"
#include "vpux/compiler/utils/permute_utils.hpp"
#include "vpux/compiler/utils/quantization.hpp"

#include <climits>

using namespace vpux;

bool IE::hasWholeByteRows(mlir::Value operand, mlir::AffineMap memPerm, bool checkPermuted) {
    const auto operandType = mlir::cast<NDTypeInterface>(operand.getType());
    const auto elemBits = getElemTypeSize(operandType.getElementType()).count();
    if (elemBits >= CHAR_BIT || operand.getDefiningOp<Const::DeclareOp>() != nullptr) {
        return true;
    }
    const auto elementsInOneByte = CHAR_BIT / elemBits;
    const auto isInnermostAligned = [&](ArrayRef<int64_t> memShape) {
        const auto innermostIt = llvm::find_if(llvm::reverse(memShape), [](int64_t dim) {
            return dim != 1;
        });
        return innermostIt == llvm::reverse(memShape).end() || *innermostIt % elementsInOneByte == 0;
    };
    const auto memShape = operandType.getMemShape();
    return isInnermostAligned(memShape.raw()) &&
           (!checkPermuted || isInnermostAligned(applyPerm(memShape, memPerm).raw()));
}

bool IE::canFuseDynamicDequantizeZpPermute(IE::DynamicDequantizeOp dequantOp, IE::MemPermuteOp permuteOp) {
    // p00 kernel is only supported on specific platform
    // Need to extend
    if (config::getArch(dequantOp) != config::ArchKind::NPU50XX) {
        return false;
    }

    const auto zp = dequantOp.getZp();
    if (zp == nullptr) {
        return false;
    }

    const auto ctx = dequantOp.getContext();
    const auto memPerm = permuteOp.getMemPerm();
    // The target-specific kernel handles only a C/H exchange between NCHW operands.
    if (memPerm != DimsOrder::NHCW.toAffineMap(ctx) || permuteOp.getDstOrder() != DimsOrder::NCHW.toAffineMap(ctx)) {
        return false;
    }

    const auto hasNCHWOperands = llvm::all_of(dequantOp->getOperands(), [](mlir::Value operand) {
        return mlir::cast<NDTypeInterface>(operand.getType()).getDimsOrder() == DimsOrder::NCHW;
    });
    if (!hasNCHWOperands) {
        return false;
    }
    const auto inputType = mlir::cast<NDTypeInterface>(dequantOp.getInput().getType());
    const auto scaleType = mlir::cast<NDTypeInterface>(dequantOp.getScale().getType());
    const auto zpType = mlir::cast<NDTypeInterface>(zp.getType());
    // Both shapes must be 4D before accessing their C/H coordinates.
    if (inputType.getRank() != 4 || scaleType.getRank() != 4) {
        return false;
    }
    // Validate the post-rewrite layout: input and scale are permuted, but ZP stays unchanged.
    auto permutedInputShape = inputType.getShape().toValues();
    auto permutedScaleShape = scaleType.getShape().toValues();
    swapActChannelAndHeight(permutedInputShape.raw());
    swapActChannelAndHeight(permutedScaleShape.raw());
    return isTransposedU2ZpLayout(permutedInputShape, inputType.getElementType(), permutedScaleShape,
                                  scaleType.getElementType(), zpType.getShape(), zpType.getElementType(),
                                  dequantOp.getDstElemType()) &&
           // Fuse only when ZP rows are byte-aligned before permutation but would become unaligned afterward.
           hasWholeByteRows(zp, memPerm, false) && !hasWholeByteRows(zp, memPerm);
}

// for a given input and a output requirement(outOrdr and outShape), the function is trying to find a permutation that
// can use permuteCastOp to convert input to output requirement.
std::optional<IE::PermuteCastOp> IE::tryToFindPermuteCastOp(mlir::Location loc, mlir::Value input,
                                                            const DimsOrder& outOrder, ShapeRef outShape,
                                                            mlir::PatternRewriter& rewriter) {
    const auto ctx = rewriter.getContext();
    const auto inputType = mlir::cast<vpux::NDTypeInterface>(input.getType());
    auto hasValidPermutationMap =
            tryToFindPermutationForPermuteCast(inputType, outOrder, outShape, rewriter.getContext());
    if (hasValidPermutationMap.has_value()) {
        return IE::PermuteCastOp::create(rewriter, loc, input, mlir::AffineMapAttr::get(outOrder.toAffineMap(ctx)),
                                         mlir::AffineMapAttr::get(hasValidPermutationMap.value()));
    } else {
        return std::nullopt;
    }
}

IE::LayerWithPermuteInterface IE::getFusableLayerWithPermuteInterface(mlir::Operation* op) {
    auto inputOp = op->getOperand(0).getDefiningOp();
    if (auto quantizeCastOp = mlir::dyn_cast_or_null<IE::QuantizeCastOp>(inputOp)) {
        auto outElemType = quantizeCastOp.getOutput().getType().getElementType();
        if (quantizeCastOp->hasOneUse() && mlir::isa<mlir::quant::UniformQuantizedType>(outElemType)) {
            inputOp = quantizeCastOp.getInput().getDefiningOp();
        }
    }
    return mlir::dyn_cast_or_null<IE::LayerWithPermuteInterface>(inputOp);
}

bool IE::isTrivialReorder(IE::ReorderOp origOp) {
    const auto inOrder = DimsOrder::fromValue(origOp.getInput());
    const auto outOrder = DimsOrder::fromValue(origOp.getOutput());
    const auto inShape = getShape(origOp.getInput());

    return isTrivialReorder(inOrder, outOrder, inShape);
}

bool IE::isTrivialTranspose(IE::TransposeOp origOp) {
    if (!origOp.getOrderValue().has_value()) {
        return false;
    }

    const auto inOrder = DimsOrder::fromValue(origOp.getInput());
    const auto inShape = getShape(origOp.getInput());
    const auto inMemShape = inOrder.toMemoryOrder(inShape);
    const auto perm = inOrder.toAffineMap(origOp.getContext()).compose(origOp.getOrderValue().value());
    return isTrivialPermute(inMemShape, perm);
}

bool IE::isTrivialMemPermute(IE::MemPermuteOp origOp) {
    const auto inOrder = DimsOrder::fromValue(origOp.getInput());
    const auto inShape = getShape(origOp.getInput());
    const auto inMemShape = inOrder.toMemoryOrder(inShape);
    return isTrivialPermute(inMemShape, origOp.getMemPerm());
}

std::optional<mlir::AffineMap> IE::createTrivialAffineMap(int64_t rank, mlir::MLIRContext* ctx) {
    if (rank == 1) {
        return DimsOrder::C.toAffineMap(ctx);
    } else if (rank == 2) {
        return DimsOrder::NC.toAffineMap(ctx);
    } else if (rank == 3) {
        return DimsOrder::CHW.toAffineMap(ctx);
    } else if (rank == 4) {
        return DimsOrder::NCHW.toAffineMap(ctx);
    }

    return std::nullopt;
}
