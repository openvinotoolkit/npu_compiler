//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <mlir/Dialect/Utils/StaticValueUtils.h>
#include <mlir/Support/LLVM.h>
#include "vpux/compiler/core/attributes/shape.hpp"
#include "vpux/compiler/core/layers.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/eltwise.hpp"
#include "vpux/compiler/dialect/IE/utils/dynamic_shape_utils.hpp"
#include "vpux/compiler/dialect/IE/utils/type_padding.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/dpu.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/internal.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops_interfaces.hpp"
#include "vpux/compiler/dialect/VPU/utils/const_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/distributed_tensor_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/eltwise_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/explicit_distribution_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/nce_reduce_output_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/sprlut_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/tile_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/type_infer.hpp"
#include "vpux/compiler/dialect/config/IR/utils.hpp"
#include "vpux/compiler/utils/error.hpp"
#include "vpux/compiler/utils/infer_output_shape.hpp"
#include "vpux/compiler/utils/quantization.hpp"
#include "vpux/compiler/utils/rewriter.hpp"

using namespace vpux;

//
// fitIntoCMX
//

bool vpux::VPU::NCEEltwiseOp::fitIntoCMX(vpux::NDTypeInterface input1, vpux::NDTypeInterface input2,
                                         vpux::NDTypeInterface output) {
    if (this->getIsInplace().value_or(false)) {
        return VPU::NCEEltwiseOp::fitIntoCMX(input1, input2, Byte(0));
    }

    return fitIntoCMX(input1, input2, output, Byte(0));
}

bool vpux::VPU::NCEEltwiseOp::fitIntoCMX(vpux::NDTypeInterface input1, vpux::NDTypeInterface input2,
                                         vpux::NDTypeInterface output, Byte reservedMem) {
    if (this->getIsInplace().value_or(false)) {
        return VPU::NCEEltwiseOp::fitIntoCMX(input1, input2, reservedMem);
    }

    const auto OC = output.getShape()[Dims4D::Act::C];

    const bool sameOperands = (this->getInput1() == this->getInput2());
    SmallVector<Byte> buffers = sameOperands ? SmallVector<Byte>{input1.getTotalAllocSize(), output.getTotalAllocSize()}
                                             : SmallVector<Byte>{input1.getTotalAllocSize(), input2.getTotalAllocSize(),
                                                                 output.getTotalAllocSize()};

    const auto op = getOperation();

    auto ppeAttr = getPpe();
    addSprLutBufferIfPresent(ppeAttr, buffers);

    if (mlir::failed(NCEInvariant::getWeightTableBuffers(op, buffers, OC))) {
        VPUX_THROW("getWeightTableBuffers function failed");
    }
    if (mlir::failed(getReduceOutputBuffers(op, buffers, output))) {
        VPUX_THROW("getReduceOutputBuffers failed at '{0}' for op '{1}', outputTileShape '{2}', axes_value '{3}'",
                   getLoc(), op->getName(), output.getShape(), op->getAttr("axes_value"));
    }

    auto totalAvailableCMXSize =
            reservedMem.count() == 0 ? getTotalCMXSize(op).count() : getTotalCMXFragmentationAwareSize(op).count();

    return vpux::VPU::calculateAlignedBuffersMemoryRequirement(config::getArch(op), buffers).count() +
                   reservedMem.count() <=
           totalAvailableCMXSize;
}

bool vpux::VPU::NCEEltwiseOp::fitIntoCMX(vpux::NDTypeInterface input1, vpux::NDTypeInterface input2, Byte reservedMem) {
    const auto OC = input1.getShape()[Dims4D::Act::C];
    const auto op = getOperation();

    const bool sameOperands = (this->getInput1() == this->getInput2());
    SmallVector<Byte> buffers = sameOperands
                                        ? SmallVector<Byte>{input1.getTotalAllocSize()}
                                        : SmallVector<Byte>{input1.getTotalAllocSize(), input2.getTotalAllocSize()};

    if (mlir::failed(NCEInvariant::getWeightTableBuffers(op, buffers, OC))) {
        VPUX_THROW("getWeightTableBuffers function failed");
    }
    // In-place mode: the main output shares input1's buffer, so derive reduce output sizes from input1.
    if (mlir::failed(getReduceOutputBuffers(op, buffers, input1))) {
        VPUX_THROW("getReduceOutputBuffers failed at '{0}' for op '{1}', outputTileShape '{2}', axes_value '{3}'",
                   getLoc(), op->getName(), input1.getShape(), op->getAttr("axes_value"));
    }

    auto totalAvailableCMXSize =
            reservedMem.count() == 0 ? getTotalCMXSize(op).count() : getTotalCMXFragmentationAwareSize(op).count();

    return vpux::VPU::calculateAlignedBuffersMemoryRequirement(config::getArch(op), buffers).count() +
                   reservedMem.count() <=
           totalAvailableCMXSize;
}

//
// ShapeInfoOpInterface
//

mlir::LogicalResult vpux::VPU::NCEEltwiseOp::verifyShapeInfo() {
    if (mlir::failed(vpux::VPU::verifyInputIs4D(getInput1()))) {
        return mlir::failure();
    }

    return vpux::VPU::verifyInputIs4D(getInput2());
}

//
// isSupported
//

bool vpux::VPU::NCEEltwiseOp::isSupported(mlir::Operation* op, bool allowDifferentScales, bool allowDifferentZp,
                                          LogCb logCb, bool checkLayout, bool checkChannelAlignment) {
    if (op->getNumOperands() != 2) {
        return false;
    }
    auto input1Type = mlir::cast<vpux::NDTypeInterface>(op->getOperand(0).getType());
    auto input2Type = mlir::cast<vpux::NDTypeInterface>(op->getOperand(1).getType());
    auto outputType = mlir::cast<vpux::NDTypeInterface>(op->getResult(0).getType());
    return vpux::VPU::isNCEEltwiseSupported(op, input1Type, input2Type, outputType, allowDifferentScales,
                                            allowDifferentZp, checkLayout, checkChannelAlignment, logCb);
}

//
// InferTypeOpInterface
//

mlir::LogicalResult vpux::VPU::NCEEltwiseOp::inferReturnTypes(mlir::MLIRContext* ctx,
                                                              std::optional<mlir::Location> optLoc,
                                                              mlir::ValueRange operands, mlir::DictionaryAttr attrs,
                                                              mlir::OpaqueProperties prop,
                                                              mlir::RegionRange /*regions*/,
                                                              mlir::SmallVectorImpl<mlir::Type>& inferredReturnTypes) {
    const auto loc = optLoc.value_or(mlir::UnknownLoc::get(ctx));

    NCEEltwiseOpAdaptor op(operands, attrs, prop);
    if (mlir::failed(op.verify(loc))) {
        return mlir::failure();
    }

    auto in1Shape = SmallVector<int64_t>(getShape(op.getInput1()).raw());
    auto in2Shape = SmallVector<int64_t>(getShape(op.getInput2()).raw());
    if (mlir::failed(IE::unpadInputShape(in1Shape, op.getInputPaddingAttr(), loc))) {
        return mlir::failure();
    }
    if (mlir::failed(IE::unpadInputShape(in2Shape, op.getInputPaddingAttr(), loc))) {
        return mlir::failure();
    }

    if (in1Shape != in2Shape) {
        return errorAt(loc, "Broadcasting is not supported for {0} operation", NCEEltwiseOp::getOperationName());
    }

    auto inputType = mlir::cast<vpux::NDTypeInterface>(op.getInput1().getType());

    auto [outStaticShape, outBounds, outDimMask] = callOnShapeOf(inputType, [&](const auto& inShape) {
        auto oShape = copyShape(inShape);
        mlir::ArrayAttr inputPaddingAttr = op.getInputPaddingAttr();
        if (inputPaddingAttr != nullptr) {
            const auto inputPadding = parseIntArrayAttr<int64_t>(inputPaddingAttr);
            for (size_t i = 0; i < oShape.size(); ++i) {
                oShape[Dim(i)] -= inputPadding[i];
            }
        }

        mlir::ArrayAttr outputPaddingAttr = op.getOutputPaddingAttr();
        if (outputPaddingAttr != nullptr) {
            const auto outputPadding = parseIntArrayAttr<int64_t>(outputPaddingAttr);
            for (size_t i = 0; i < oShape.size(); ++i) {
                oShape[Dim(i)] += outputPadding[i];
            }
        }

        return splitShapeAndRepresentation(oShape);
    });

    SmallVector<int64_t> outputShape(outStaticShape.begin(), outStaticShape.end());
    const auto tensorAttr = vpux::getTensorAttr(ctx, DimsOrder::fromNumDims(outputShape.size()),
                                                inputType.getMemSpace(), outBounds, outDimMask);
    auto outputType = mlir::RankedTensorType::get(outputShape, inputType.getElementType(), tensorAttr);

    inferredReturnTypes.push_back(outputType);

    // Infer the extra NCE output types if any
    auto resultSegmentSizes = op.getProperties().getResultSegmentSizes();

    return inferReduceExtraNCETypes(loc, outputType, op.getAxesValue(), resultSegmentSizes, inferredReturnTypes);
}

//
// ClusteredOpInterface
//

bool vpux::VPU::NCEEltwiseOp::checkStrategyCompatibility(VPU::MultiClusterStrategy strategy, size_t) {
    // SOK in-place eltwise-add is functionally supported, but broad enablement causes multiple CI regressions,
    // potentially related to multicluster strategy, tiling strategy, vertical fusion, copy optimization, scheduling,
    // and cost modeling. Temporarily restrict support to eltwise-add operations wrapped in VPU::VerticalFusionOp
    // to avoid CI regressions.
    // TODO: E#240793 - Remove this temporary restriction and enable SOK in-place eltwise-add in all valid scenarios.
    if (this->getIsInplace().value_or(false)) {
        return strategy == VPU::MultiClusterStrategy::Clustering ||
               strategy == VPU::MultiClusterStrategy::SplitOverHeight ||
               (strategy == VPU::MultiClusterStrategy::SplitOverKernel &&
                mlir::isa_and_present<VPU::VerticalFusionOp>(getOperation()->getParentOp()));
    }

    const auto outputType = mlir::cast<vpux::NDTypeInterface>(getOutput().getType());
    const auto outputDimsOrder = outputType.getDimsOrder();
    // Unsupported to broadcast the lowest dimension
    // Track E#120804
    if (outputDimsOrder.dimAt(outputDimsOrder.numDims() - 1) == Dims4D::Act::H) {
        return strategy == VPU::MultiClusterStrategy::Clustering ||
               strategy == VPU::MultiClusterStrategy::SplitOverHeight;
    }

    // Support SplitOverKernel for eltwise Multiply operation
    // More eltwise types support need implement E#164581
    // During VerticalFusion, the post-eltwise merging policy may select SplitOverKernel for other eltwise
    // operations to avoid DMA spilling between the eltwise and its parent. The check can be removed when E#164581 is
    // implemented.
    if (strategy == VPU::MultiClusterStrategy::SplitOverKernel) {
        return getOpType() == VPU::EltwiseType::MULTIPLY ||
               mlir::isa_and_present<VPU::VerticalFusionOp>(getOperation()->getParentOp());
    }

    return strategy == VPU::MultiClusterStrategy::Clustering ||
           strategy == VPU::MultiClusterStrategy::SplitOverHeight || strategy == VPU::MultiClusterStrategy::HKSwitch;
}

vpux::VPU::DistributionInfo vpux::VPU::NCEEltwiseOp::getExplicitDistributionInfoAttr(
        vpux::ShapeRef shape, vpux::VPU::DistributionMode distributionMode, ArrayRef<int64_t> numTiles,
        const int64_t numClusters, ArrayRef<int64_t> alignment, const bool uniformDistributedSegments,
        const vpux::VPU::OverlapDistributionParams& overlapParams,
        const std::optional<ArrayRef<int64_t>> memoryNumTiles) {
    return VPU::getNCEExplicitDistributionInfo(mlir::dyn_cast<VPU::NCEOpInterface>(getOperation()), shape,
                                               distributionMode, numTiles, numClusters, alignment,
                                               uniformDistributedSegments, overlapParams, memoryNumTiles);
}

bool VPU::NCEEltwiseOp::isOperationSplitOverHeightCompatible(const vpux::TileInfo& outputTile) {
    return VPU::isOperationSplitOverHeightCompatible(getOperation(), outputTile);
}

bool VPU::NCEEltwiseOp::isOperationSplitOverWidthCompatible(ShapeRef outputShape, ShapeRef offset, ShapeRef axis) {
    return VPU::isOperationSplitOverWidthCompatible(getOperation(), outputShape, offset, axis);
}

bool VPU::NCEEltwiseOp::isOperationSplitOverKernelCompatible(ShapeRef outputShape, ShapeRef offset, ShapeRef axis) {
    return VPU::isOperationSplitOverKernelCompatible(getOperation(), outputShape, offset, axis);
}

bool VPU::NCEEltwiseOp::doesLayerFitIntoCMX(VPU::MultiClusterStrategy strategy, SiblingOpsAnalysis& siblingsAnalysis,
                                            Byte reservedMem) {
    auto nceOp = mlir::cast<VPU::NCEEltwiseOp>(getOperation());
    const auto outputType = mlir::cast<vpux::NDTypeInterface>(nceOp->getResult(0).getType());
    auto numClusters = VPU::getOptimalNumClusters(nceOp, outputType.getShape(), strategy);
    auto output = mlir::cast<vpux::NDTypeInterface>(getOutput().getType());

    auto totalAvailableCMXSize = reservedMem.count() == 0 ? getTotalCMXSize(getOperation()).count()
                                                          : getTotalCMXFragmentationAwareSize(getOperation()).count();

    // These depend on a particular tile
    const auto OC = output.getShape()[Dims4D::Act::C];

    // Compute output distribution once; needed for both the main-output buffer (non-inplace)
    // and for deriving the reduce-output buffer sizes via getReduceOutputBuffers.
    const auto outputDistributionMap = std::make_pair(
            output, getOutputDistributionAttrFromOp(nceOp, output, numClusters, strategy, siblingsAnalysis));

    SmallVector<Byte> buffers = {
            VPU::getTotalAllocSizeWithDistribution(
                    getInput1().getType(),
                    getActivationDistributionAttrFromOp(nceOp, getInput1Mutable(), getInput1().getType(), numClusters,
                                                        strategy, siblingsAnalysis)),
            VPU::getTotalAllocSizeWithDistribution(
                    getInput2().getType(),
                    getActivationDistributionAttrFromOp(nceOp, getInput2Mutable(), getInput2().getType(), numClusters,
                                                        strategy, siblingsAnalysis))};
    auto ppeAttr = getPpe();
    addSprLutBufferIfPresent(ppeAttr, buffers);

    if (!this->getIsInplace().value_or(false)) {
        buffers.push_back(
                VPU::getTotalAllocSizeWithDistribution(outputDistributionMap.first, outputDistributionMap.second));
    }

    const auto op = getOperation();
    if (mlir::failed(NCEInvariant::getWeightTableBuffers(op, buffers, OC))) {
        VPUX_THROW("getWeightTableBuffers function failed");
    }
    if (mlir::failed(getReduceOutputBuffers(op, buffers, outputDistributionMap))) {
        VPUX_THROW("getReduceOutputBuffers function failed");
    }

    return vpux::VPU::calculateAlignedBuffersMemoryRequirement(config::getArch(getOperation()), buffers).count() +
                   reservedMem.count() <=
           totalAvailableCMXSize;
}

vpux::NDTypeInterface vpux::VPU::NCEEltwiseOp::getDistributedTypeForOpOperand(mlir::OpOperand& operand,
                                                                              bool hasExplicitDistributedAttr,
                                                                              SiblingOpsAnalysis& siblingsAnalysis) {
    auto clusteredOp = mlir::cast<VPU::ClusteredOpInterface>(getOperation());
    const auto strategy = clusteredOp.getMultiClusterStrategy().value();

    if (operand.get() == getInput1() || operand.get() == getInput2()) {
        return VPU::getDistributedActivationTypeForOpOperand(clusteredOp, operand, strategy, hasExplicitDistributedAttr,
                                                             siblingsAnalysis);
    }
    VPUX_THROW("Failed to compute distributed type for op {0}", clusteredOp);
    return nullptr;
}

DimArr vpux::VPU::NCEEltwiseOp::restrictedFusionAxes() {
    if (getReduceXyMax() != nullptr || getReduceXyMin() != nullptr) {
        return {Dims4D::Act::C};
    }
    return {};
}

bool vpux::VPU::NCEEltwiseOp::isVFSupported() {
    return getReduceTensorMinMax() == nullptr;
}

//
// sparsitySupport
//

vpux::VPU::SparsitySupport vpux::VPU::NCEEltwiseOp::sparsitySupport() {
    // TODO E#66913: enable input sparsity support once inputs are aligned with respect to storage element
    // size
    return VPU::SparsitySupport::SPARSE_OUTPUTS;
}
//
// TilingBuilderOpInterface
//

vpux::InputTiling vpux::VPU::NCEEltwiseOp::backInferTileInfo(const vpux::TileInfo& outputTile, vpux::Logger) {
    return backInferEltwiseTile(this->getOperation(), outputTile);
}

void vpux::VPU::NCEEltwiseOp::adjustAttrs(const TilingInfo&, const TileInfo&) {
    // Do nothing
}

vpux::OutputTiling vpux::VPU::NCEEltwiseOp::getOutputTiling(const vpux::TileInfo& firstOutputTile,
                                                            vpux::Logger /*log*/) {
    OutputTiling outputTiling;
    outputTiling.push_back(firstOutputTile);
    const auto reduceOutputTiles = VPU::getReduceOutputTiling(getOperation(), firstOutputTile);
    outputTiling.append(reduceOutputTiles.begin(), reduceOutputTiles.end());
    return outputTiling;
}

vpux::TileInfo vpux::VPU::NCEEltwiseOp::getMainOutputTile(mlir::OpResult secondaryOutput,
                                                          const vpux::TileInfo& secondaryOutputTile,
                                                          vpux::Logger /*log*/) {
    return VPU::getMainTileFromReduceOutputTiling(getOperation(), {secondaryOutput, secondaryOutputTile});
}

mlir::FailureOr<OutputTiling> vpux::VPU::NCEEltwiseOp::getTilingStrategy(TilingMode tilingMode, Logger log) {
    return vpux::getHWLayerTilingStrategy(this->getOperation(), tilingMode, log);
}

//
// verify
//

mlir::LogicalResult vpux::VPU::NCEEltwiseOp::verify() {
    const auto op = getOperation();
    if (mlir::failed(vpux::VPU::verifyNCEOp(op))) {
        return mlir::failure();
    }
    return mlir::success();
}

//
// verifyEltwiseKernel
//

static mlir::LogicalResult verifyEltwiseKernel(vpux::NDTypeInterface input1, vpux::NDTypeInterface input2,
                                               vpux::NDTypeInterface output, const bool allowDifferentScales,
                                               const bool allowDifferentZp, VPU::EltwiseType eltwiseType) {
    // Eltwise add is expected to have the same shapes for all operands
    if (input1.getRank() != 4 || input2.getRank() != 4 || output.getRank() != 4) {
        return mlir::failure();
    }

    if (input1.getShape() != input2.getShape()) {
        return mlir::failure();
    }

    // Output type can differ from input type. In case of quantization
    // this can be different quant scale value.
    // Input types can also differ when both of them are quantized. E.g. scale value for Eltwise Multiply
    auto input1ElemType = input1.getElementType();
    auto input2ElemType = input2.getElementType();
    auto outputElemType = output.getElementType();

    const bool anyPerAxisQuantized = mlir::isa<mlir::quant::UniformQuantizedPerAxisType>(input1ElemType) ||
                                     mlir::isa<mlir::quant::UniformQuantizedPerAxisType>(input2ElemType) ||
                                     mlir::isa<mlir::quant::UniformQuantizedPerAxisType>(outputElemType);

    if (anyPerAxisQuantized) {
        if (eltwiseType != VPU::EltwiseType::ADD) {
            return mlir::failure();
        }
        if (mlir::isa<mlir::quant::UniformQuantizedPerAxisType>(input1ElemType) &&
            mlir::isa<mlir::quant::UniformQuantizedPerAxisType>(input2ElemType) &&
            !mlir::isa<mlir::quant::QuantizedType>(outputElemType)) {
            // Dequantize direction: per-axis inputs → float output.
            if (!isSupportedEltwisePerAxisQuantization(input1ElemType, input2ElemType)) {
                return mlir::failure();
            }
        } else if (!mlir::isa<mlir::quant::QuantizedType>(input1ElemType) &&
                   !mlir::isa<mlir::quant::QuantizedType>(input2ElemType) &&
                   mlir::isa<mlir::quant::UniformQuantizedPerAxisType>(outputElemType)) {
            // Quantize direction: float inputs → per-axis output.
            if (!isSupportedEltwisePerAxisQuantization(outputElemType)) {
                return mlir::failure();
            }
        } else {
            return mlir::failure();
        }
    } else if (!mlir::isa<mlir::quant::QuantizedType>(input1ElemType) &&
               !mlir::isa<mlir::quant::QuantizedType>(input2ElemType)) {
        if (input1ElemType != input2ElemType) {
            return mlir::failure();
        }
    } else if (mlir::isa<mlir::quant::UniformQuantizedType>(input1ElemType) &&
               mlir::isa<mlir::quant::UniformQuantizedType>(input2ElemType)) {
        if (!isSupportedEltwiseQuantization(input1ElemType, input2ElemType, allowDifferentScales, allowDifferentZp,
                                            eltwiseType)) {
            return mlir::failure();
        }
    } else {
        VPUX_THROW("Unsupported inputs type. in1='{0}', in2='{1}'", input1ElemType, input2ElemType);
    }

    return mlir::success();
}

mlir::LogicalResult vpux::VPU::NCEEltwiseOp::verifyKernel(IE::AddOp origOp, Logger) {
    auto input1Type = mlir::cast<vpux::NDTypeInterface>(origOp.getInput1().getType());
    auto input2Type = mlir::cast<vpux::NDTypeInterface>(origOp.getInput2().getType());
    auto outputType = mlir::cast<vpux::NDTypeInterface>(origOp.getOutput().getType());

    return verifyEltwiseKernel(input1Type, input2Type, outputType, true, true, VPU::EltwiseType::ADD);
}

mlir::LogicalResult vpux::VPU::NCEEltwiseOp::verifyKernel(IE::MultiplyOp origOp, Logger) {
    auto input1Type = mlir::cast<vpux::NDTypeInterface>(origOp.getInput1().getType());
    auto input2Type = mlir::cast<vpux::NDTypeInterface>(origOp.getInput2().getType());
    auto outputType = mlir::cast<vpux::NDTypeInterface>(origOp.getOutput().getType());
    return verifyEltwiseKernel(input1Type, input2Type, outputType, true, true, VPU::EltwiseType::MULTIPLY);
}

mlir::LogicalResult vpux::VPU::NCEEltwiseOp::verifyKernel(IE::SubtractOp origOp, Logger) {
    auto input1Type = mlir::cast<vpux::NDTypeInterface>(origOp.getInput1().getType());
    auto input2Type = mlir::cast<vpux::NDTypeInterface>(origOp.getInput2().getType());
    auto outputType = mlir::cast<vpux::NDTypeInterface>(origOp.getOutput().getType());
    return verifyEltwiseKernel(input1Type, input2Type, outputType, false, true, VPU::EltwiseType::SUBTRACT);
}

mlir::LogicalResult vpux::VPU::NCEEltwiseOp::verifyEltwiseCMX(mlir::Location loc, mlir::ModuleOp module, bool isInplace,
                                                              vpux::NDTypeInterface firstInputType,
                                                              vpux::NDTypeInterface secondInputType,
                                                              vpux::NDTypeInterface outputType, Logger log) {
    log.setName("NCEInvariant");

    const bool sameInputs = secondInputType == nullptr;
    auto bufferTypes =
            isInplace ? (sameInputs ? SmallVector<vpux::NDTypeInterface>{firstInputType}
                                    : SmallVector<vpux::NDTypeInterface>{firstInputType, secondInputType})
                      : (sameInputs ? SmallVector<vpux::NDTypeInterface>{firstInputType, outputType}
                                    : SmallVector<vpux::NDTypeInterface>{firstInputType, secondInputType, outputType});
    auto requiredCMX = VPU::getRequiredCMXSizeForNCEOps(bufferTypes, 0);

    const auto cmxSize = vpux::VPU::getTotalCMXSize(module);
    if (requiredCMX > cmxSize) {
        log.trace("[{0}] CMX memory is not enough for Eltwise, available '{1}', required '{2}' output '{3}'", loc,
                  cmxSize, requiredCMX, outputType);
        return mlir::failure();
    }

    return mlir::success();
}

mlir::LogicalResult vpux::VPU::NCEEltwiseOp::reifyResultShapes(mlir::OpBuilder& builder,
                                                               mlir::ReifiedRankedShapedTypeDims& reifiedReturnShapes) {
    auto loc = getLoc();

    // Broadcasting is not supported
    auto outShape =
            reifyEltwiseTensors(builder, getInput1(), getInput2(), IE::AutoBroadcastType::NONE_OR_EXPLICIT, loc);

    if (mlir::failed(outShape)) {
        return outShape;
    }

    // reifyEltwiseTensors return out_shape == in_shape (broadcasting rules apply), as is normal for an eltwise-like op.
    // However, NCE. Eltwise is capable of input/output padding, which mean that in_dim != out_dim (usually C-dim) in
    // some cases. To be able to obtain a correct output shape, we need to remove the input padding/add the output
    // padding to the reified shape.
    // E.g. input shape = 1x16x?x? with input_padding = [1, 13, 1, 1] -> output shape 1x3x?x?
    //          => out[C] = in[C] - input_padding[C]
    auto oShape = outShape.value();
    if (auto inputPaddingAttr = getInputPaddingAttr()) {
        const auto inputPadding = parseIntArrayAttr<int64_t>(inputPaddingAttr);
        for (size_t i = 0; i < oShape.size(); ++i) {
            if (inputPadding[i] == 0) {
                continue;
            }

            if (auto val = mlir::getConstantIntValue(oShape[i])) {
                oShape[i] = mlir::getAsIndexOpFoldResult(builder.getContext(), val.value() - inputPadding[i]);
                continue;
            }

            auto oShapeVal = llvm::dyn_cast_if_present<mlir::Value>(oShape[i]);
            if (!oShapeVal) {
                return mlir::failure();
            }

            auto inPad = builder.createOrFold<mlir::arith::ConstantOp>(appendLoc(loc, "input_pad_{0}", i),
                                                                       builder.getIndexAttr(inputPadding[i]));
            oShape[i] =
                    builder.createOrFold<mlir::arith::SubIOp>(appendLoc(loc, "input_pad_sub_{0}", i), oShapeVal, inPad);
        }
    }

    if (auto outputPaddingAttr = getOutputPaddingAttr()) {
        const auto outputPadding = parseIntArrayAttr<int64_t>(outputPaddingAttr);
        for (size_t i = 0; i < oShape.size(); ++i) {
            if (outputPadding[i] == 0) {
                continue;
            }

            if (auto val = mlir::getConstantIntValue(oShape[i])) {
                oShape[i] = mlir::getAsIndexOpFoldResult(builder.getContext(), val.value() + outputPadding[i]);
                continue;
            }

            auto oShapeVal = llvm::dyn_cast_if_present<mlir::Value>(oShape[i]);
            if (!oShapeVal) {
                return mlir::failure();
            }

            auto outPad = builder.createOrFold<mlir::arith::ConstantOp>(appendLoc(loc, "output_pad_{0}", i),
                                                                        builder.getIndexAttr(outputPadding[i]));
            oShape[i] = builder.createOrFold<mlir::arith::AddIOp>(appendLoc(loc, "output_pad_add_{0}", i), oShapeVal,
                                                                  outPad);
        }
    }

    reifiedReturnShapes.emplace_back(std::move(oShape));
    return mlir::success();
}
