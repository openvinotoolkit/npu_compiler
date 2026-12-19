//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifndef VPUX_COMPILER_DIALECT_VPU_OPS_DATA_TYPE
#define VPUX_COMPILER_DIALECT_VPU_OPS_DATA_TYPE

include "vpux/compiler/dialect/core/ops_interfaces.td"
include "vpux/compiler/dialect/core/types.td"
include "vpux/compiler/dialect/VPU/ops/base.td"
include "vpux/compiler/dialect/VPU/attributes.td"
include "vpux/compiler/dialect/VPU/ops_interfaces.td"
include "vpux/compiler/dialect/VPU/types.td"

include "mlir/Dialect/Quant/IR/QuantBase.td"
include "mlir/Interfaces/CastInterfaces.td"


def VPU_ConvertOp :
        VPU_LayerOp<
            "Convert",
            [
                DeclareOpInterfaceMethods<CastOpInterface>,
                VPU_TilingBuilderOpInterface,
                VPU_EltwiseOp,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface, ["isOperationSplitOverHeightCompatible",
                                                                     "isOperationSplitOverKernelCompatible",
                                                                     "isOperationSplitOverWidthCompatible"]>,
                DeclareOpInterfaceMethods<VPU_VerticalFusionOpInterface>,
                DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, ["reifyResultShapes"]>,
                DeclareOpInterfaceMethods<StaticShapeOpInterface>
            ]
        > {
    let summary = "Convert VPU layer";

    let arguments = (ins
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$input,

        TypeAttr:$dstElemType,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);

        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
    }] # baseExtraClassDeclaration;

    let results = (outs
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$output
    );

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$input,
            "::mlir::TypeAttr":$dstElemType
        )>
    ];

    let hasFolder = 1;

    let elemComparisonModes = [IE_TypeComparisonMode_ALLOW_DISTRIBUTED_OUTPUT];
}


def VPU_DequantizeOp :
        VPU_LayerOp<"Dequantize",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface>,
                VPU_EltwiseOp,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface, [
                    "isOperationSplitOverKernelCompatible",]>,
                DeclareOpInterfaceMethods<VPU_VerticalFusionOpInterface>,
                DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, ["reifyResultShapes"]>
            ]
        > {
    let summary = "Dequantize VPU layer";

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[quant_QuantizedType]>, VPU_DistributedTensor]>:$input,
        TypeAttr:$dstElemType,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[F16, F32,]>, VPU_DistributedTensor]>:$output
    );

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$input,
            "::mlir::TypeAttr":$dstElemType
        )>
    ];

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
        bool isVFSupported();
    }] # baseExtraClassDeclaration;
}


def VPU_DynamicQuantizeOp :
        VPU_LayerOp<"DynamicQuantize",
            [
                AttrSizedOperandSegments,
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface,
                                          ["getOutputTiling", "getMainOutputTile", "getMaxNumTiles"]>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface, ["getDistributedTypeForOpOperand",
                                                                     "getDistributedTypeForOpResult"]>
            ]
        > {
    let summary = "Dynamic-Quantize VPU layer";

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[F32]>, VPU_DistributedTensor]>:$input,
        Optional<AnyTypeOf<[RankedTensorOf<[F32]>, VPU_DistributedTensor]>>:$min,
        Optional<AnyTypeOf<[RankedTensorOf<[F32]>, VPU_DistributedTensor]>>:$max,
        TypeAttr:$dstElemType,
        OptionalAttr<I64ArrayAttr>:$axes_value,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[AnyInteger]>, VPU_DistributedTensor]>:$output,
        AnyTypeOf<[RankedTensorOf<[F32]>, VPU_DistributedTensor]>:$scale,
        AnyTypeOf<[RankedTensorOf<[AnyInteger]>, VPU_DistributedTensor]>:$zero_point
    );

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$input,
            "::mlir::Value":$min,
            "::mlir::Value":$max,
            "::mlir::TypeAttr":$dstElemType
        )>
    ];

    let hasVerifier = 1;

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
    }] # baseExtraClassDeclaration;
}


def VPU_SparsifyOp :
        VPU_LayerOp<"Sparsify",
            [
                VPU_TilingBuilderOpInterface,
                VPU_EltwiseOp
            ]
        > {
    let summary = "Sparsify VPU layer";

    let arguments = (ins
        4DTensorOf<[quant_QuantizedType, F16, BF16]>:$input
    );

    let results = (outs
        VPU_SparseTensor:$output
    );
}


def VPU_DesparsifyOp :
        VPU_LayerOp<"Desparsify",
            [
                VPU_TilingBuilderOpInterface,
                VPU_EltwiseOp
            ]
        > {
    let summary = "Desparsify VPU layer";

    let arguments = (ins
        VPU_SparseTensor:$input
    );

    let results = (outs
        4DTensorOf<[quant_QuantizedType, F16, BF16]>:$output
    );
}


def VPU_QuantizeOp :
        VPU_LayerOp<"Quantize",
            [
                VPU_TilingBuilderOpInterface,
                VPU_EltwiseOp
            ]
        > {
    let summary = "Quantize VPU layer";

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,

        TypeAttr:$dstElemType
    );

    let results = (outs
        RankedTensorOf<[quant_QuantizedType]>:$output
    );
}




def VPU_DynamicDequantizeOp :
        VPU_LayerOp<"DynamicDequantize",
            [
                VPU_EltwiseOp,
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_VerticalFusionOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface>
            ]
        > {
    let summary = "InferenceEngine Dynamic Dequantize layer";

    let description = [{
        Integer element types are accepted via `AnyInteger` in the type constraint;
        the supported bit widths (2/4/8/16) and the input/zp type compatibility
        are enforced by the op verifier.

        transposeZp records packed zero points [1,T,G,1] for input
        [1,G,T,64] and scale [1,G,T,1]. It is preserved across tiling;
        input tile coordinates C/H map to zero-point coordinates H/C.
    }];

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[AnyInteger, F8E4M3FN, F8E5M2, F4E2M1FN, vpux_QuantileType, quant_QuantizedType]>, VPU_DistributedTensor]>:$input,
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$scale,
        Optional<AnyTypeOf<[RankedTensorOf<[AnyInteger, F8E4M3FN, F8E5M2, F4E2M1FN]>, VPU_DistributedTensor]>>:$zp,

        TypeAttr:$dstElemType,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy,
        OptionalAttr<UnitAttr>:$transposeZp
    );

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$output
    );

    let extraClassDeclaration = [{
        bool isTransposedZp(mlir::Value operand);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
    }] # baseExtraClassDeclaration;

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$input,
            "::mlir::Value":$scale,
            "::mlir::Value":$zp,
            "::mlir::TypeAttr":$dstElemType
        )>
    ];

    let hasVerifier = 1;
}


def VPU_FakeConvertOp :
        VPU_LayerOp<
            "FakeConvert"
        > {
    let summary = "FakeConvert VPU layer";

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,
        RankedTensorOf<[F16, F32]>:$scale,
        Optional<RankedTensorOf<[F16, F32]>>:$shift,

        TypeAttr:$dst_type
    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );

    let hasVerifier = 1;
}


def VPU_FakeQuantizeOp :
        VPU_LayerOp<
            "FakeQuantize",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface, ["isOperationSplitOverHeightCompatible",
                                                                     "isOperationSplitOverWidthCompatible"]>,
                VPU_EltwiseOp
            ]
        > {
    let summary = "FakeQuantize VPU layer";

    let description = [{
        The operation works in two modes:
         * integral quantization: specified by an IntegerAttr in 'levels_or_low_fp_type'
         * type-based quantization: specified by a TypeAttr in 'levels_or_low_fp_type' (supported low-fp types)

        Exactly one of these attribute kinds must be provided.
    }];

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$input,
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$input_low,
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$input_high,
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$output_low,
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$output_high,

        AnyAttrOf<[IntAttr, TypeAttr]>:$levels_or_low_fp_type,
        IE_AutoBroadcastTypeAttr:$auto_broadcast,

        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$output
    );

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);

        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);

        // Facade: decode merged attribute to optional<int64_t> for integer quantization levels
        std::optional<int64_t> getLevels() {
            if (auto intAttr = ::mlir::dyn_cast_or_null<::mlir::IntegerAttr>(getLevelsOrLowFpTypeAttr())) {
                return intAttr.getInt();
            }
            return std::nullopt;
        }

        // Facade: decode merged attribute to optional<Type> for low-precision FP type
        std::optional<::mlir::Type> getLowFpType() {
            if (auto typeAttr = ::mlir::dyn_cast_or_null<::mlir::TypeAttr>(getLevelsOrLowFpTypeAttr())) {
                return typeAttr.getValue();
            }
            return std::nullopt;
        }

        // For call sites that clone the attribute (returns nullptr if not IntegerAttr)
        ::mlir::IntegerAttr getLevelsAttr() {
            return ::mlir::dyn_cast_or_null<::mlir::IntegerAttr>(getLevelsOrLowFpTypeAttr());
        }

        // For call sites that clone the attribute (returns nullptr if not TypeAttr)
        ::mlir::TypeAttr getLowFpTypeAttr() {
            return ::mlir::dyn_cast_or_null<::mlir::TypeAttr>(getLevelsOrLowFpTypeAttr());
        }
    }] # baseExtraClassDeclaration;

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$input,
            "::mlir::Value":$input_low,
            "::mlir::Value":$input_high,
            "::mlir::Value":$output_low,
            "::mlir::Value":$output_high,
            "::mlir::Attribute":$levels_or_low_fp_type,
            "vpux::IE::AutoBroadcastTypeAttr":$auto_broadcast
        )>
    ];

    let hasVerifier = 1;

    let elemComparisonModes = [IE_TypeComparisonMode_ALLOW_DISTRIBUTED_OUTPUT];
}


def VPU_QuantizeCastOp :
        VPU_LayerOp<
            "QuantizeCast",
            [
                VPU_ViewLikeOpInterface,
                DeclareOpInterfaceMethods<VPU_TilingViewLikeOpInterface>,
                DeclareOpInterfaceMethods<VPU_DistributedCastOpInterface>,
                DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, ["reifyResultShapes"]>
            ]
        > {
    let summary = "Quantize Cast VPU layer";

    let arguments = (ins
        AnyTypeOf<[AnyRankedTensor, VPU_SparseTensor, VPU_DistributedTensor]>:$input,

        TypeAttr:$dstElemType
    );

    let results = (outs
        AnyTypeOf<[AnyRankedTensor, VPU_SparseTensor, VPU_DistributedTensor]>:$output
    );

    let hasVerifier = 1;
    let hasFolder = 1;
}

#endif
