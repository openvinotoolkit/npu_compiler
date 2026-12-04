//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifndef VPUX_COMPILER_DIALECT_IE_OPS_DATA_TYPE
#define VPUX_COMPILER_DIALECT_IE_OPS_DATA_TYPE

include "vpux/compiler/dialect/IE/ops/base.td"
include "vpux/compiler/dialect/IE/ops_interfaces.td"
include "vpux/compiler/dialect/IE/attributes.td"
include "vpux/compiler/dialect/core/ops_interfaces.td"
include "vpux/compiler/dialect/core/types.td"

include "mlir/Dialect/Quant/IR/QuantBase.td"
include "mlir/Interfaces/CastInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

def IE_ConvertOp :
        IE_LayerOp<
            "Convert",
            [
                DeclareOpInterfaceMethods<IE_ShaveCodeGenSupportedOpInterface, ["shouldJITCompile"]>,
                DeclareOpInterfaceMethods<CastOpInterface>,
                DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, ["reifyResultShapes"]>,
                IE_EltwiseOp
            ]
        > {
    let summary = "InferenceEngine Convert layer";

    let arguments = (ins
        AnyRankedTensor:$input,

        TypeAttr:$dstElemType
    );

    let results = (outs
        AnyRankedTensor:$output
    );

    let hasCanonicalizer = 1;
    let hasFolder = 1;

    let hasVerifier = 1;
}

def IE_ConvertLikeOp :
        IE_LayerOp<
            "ConvertLike"
        > {
    let summary = "InferenceEngine ConvertLike layer";

    let description = [{
        This operator returns a tensor with the same shape as the data input
        and same type as the like input
    }];

    let arguments = (ins
        AnyRankedTensor:$input,
        AnyRankedTensor:$like
    );

    let results = (outs
        AnyRankedTensor:$output
    );

    let hasCanonicalizer = 1;
    let hasFolder = 1;
}

def IE_DequantizeOp :
        IE_LayerOp<"Dequantize",
            [
                DeclareOpInterfaceMethods<IE_ShaveCodeGenSupportedOpInterface,  ["shouldJITCompile"]>,
                IE_EltwiseOp
            ]
        > {
    let summary = "InferenceEngine Dequantize layer";

    let arguments = (ins
        RankedTensorOf<[quant_QuantizedType]>:$input,

        TypeAttr:$dstElemType
    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );
}

def IE_DynamicDequantizeOp :
        IE_LayerOp<"DynamicDequantize",
            [
                IE_EltwiseOp
            ]
        > {
    let summary = "InferenceEngine Dynamic Dequantize layer";

    let description = [{
        The operation dequantizes the input from like u/i16 u/i8 u/i4 or u/i2 to f16 or f32.
        The input data type should be signed or unsigned, we can not support
        signless because we can not determine the data range.

        Integer element types are accepted via `AnyInteger` in the type constraint;
        the supported bit widths (2/4/8/16) and the input/zp type compatibility
        are enforced by the op verifier.

        With transposeZp, input and scale have shape [1,G,T,64] and
        [1,G,T,1], while zero points have shape [1,T,G,1]. Zero points
        remain packed in this order; tiling must exchange their C/H axes.
    }];

    let arguments = (ins
        RankedTensorOf<[AnyInteger, F8E4M3FN, F8E5M2, F4E2M1FN, vpux_QuantileType, quant_QuantizedType]>:$input,
        RankedTensorOf<[F16, F32]>:$scale,
        Optional<RankedTensorOf<[AnyInteger, F8E4M3FN, F8E5M2, F4E2M1FN]>>:$zp,

        TypeAttr:$dstElemType,
        OptionalAttr<UnitAttr>:$transposeZp
    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );

    let hasVerifier = 1;
    let builders = [
        OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$scale,
                       "::mlir::Value":$zp, "::mlir::TypeAttr":$dstElemType), [{
            build($_builder, $_state, input, scale, zp, dstElemType, nullptr);
        }]>,
        OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$scale,
                       "::mlir::Value":$zp, "::mlir::Type":$dstElemType), [{
            build($_builder, $_state, input, scale, zp, ::mlir::TypeAttr::get(dstElemType), nullptr);
        }]>
    ];
}

def IE_DynamicFakeQuantizeOp :
        IE_LayerOp<
            "DynamicFakeQuantize",
            [
                IE_EltwiseOp
            ]
        > {
    let summary = "InferenceEngine DynamicFakeQuantize layer";

    let description = [{
        The operation works in two modes:
        * integral quantization: specified by the 'levels' attribute
        * floating-point quantization: specified by the 'low_fp_type' attribute, [f8E4M3FN | f8E5M2 | f4E2M1FN]

        Only one of these attributes should be provided.

        Scale and zp attributes provided for weights quantization
    }];

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,

        // Used for dyn quant on weights path
        RankedTensorOf<[F16, F32]>:$scale,
        RankedTensorOf<[I8, I4]>:$zp,

        OptionalAttr<IntAttr>:$levels,
        OptionalAttr<TypeAttr>:$low_fp_type,
        IE_AutoBroadcastTypeAttr:$auto_broadcast
    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );

    let hasVerifier = 1;
}

def IE_DynamicQuantizeOp :
        IE_LayerOp<
            "DynamicQuantize",
            [
                AttrSizedOperandSegments
            ]
        > {
    let summary = "InferenceEngine Dynamic-Quantize layer";

    let arguments = (ins
        RankedTensorOf<[F32]>:$input,
        Optional<RankedTensorOf<[F32]>>:$min,
        Optional<RankedTensorOf<[F32]>>:$max,
        OptionalAttr<I64ArrayAttr>:$axes_value,
        TypeAttr:$dstElemType
    );

    let results = (outs
        RankedTensorOf<[AnyInteger]>:$output,
        RankedTensorOf<[F32]>:$scale,
        RankedTensorOf<[AnyInteger]>:$zero_point
    );

    let hasVerifier = 1;
}

def IE_FakeConvertOp :
        IE_LayerOp<
            "FakeConvert",
            [
                IE_EltwiseOp
            ]
        > {
    let summary = "InferenceEngine FakeConvert layer";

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


def IE_FakeQuantizeOp :
        IE_LayerOp<
            "FakeQuantize",
            [
                IE_EltwiseOp,
                DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, ["reifyResultShapes"]>,
                DeclareOpInterfaceMethods<StaticShapeOpInterface>
            ]
        > {
    let summary = "InferenceEngine FakeQuantize layer";

    let description = [{
        The operation works in two modes:
         * integral quantization: specified by an IntegerAttr in 'levels_or_low_fp_type'
         * type-based quantization: specified by a TypeAttr in 'levels_or_low_fp_type' (supported low-fp types or QuantileType)

        Exactly one of these attribute kinds must be provided.
    }];

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,
        RankedTensorOf<[F16, F32]>:$input_low,
        RankedTensorOf<[F16, F32]>:$input_high,
        RankedTensorOf<[F16, F32]>:$output_low,
        RankedTensorOf<[F16, F32]>:$output_high,

        AnyAttrOf<[IntAttr, TypeAttr]>:$levels_or_low_fp_type,
        IE_AutoBroadcastTypeAttr:$auto_broadcast
    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );

    let extraClassDeclaration = [{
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
    }];

    let hasCanonicalizer = 1;
    let hasFolder = 1;
    let hasVerifier = 1;
}

def IE_QuantizeOp :
        IE_LayerOp<"Quantize",
            [
                DeclareOpInterfaceMethods<IE_ShaveCodeGenSupportedOpInterface,  ["shouldJITCompile"]>,
                IE_EltwiseOp
            ]
        > {
    let summary = "InferenceEngine Quantize layer";

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,

        TypeAttr:$dstElemType
    );

    let results = (outs
        RankedTensorOf<[quant_QuantizedType]>:$output
    );

    let hasFolder = 1;
    let hasCanonicalizer = 1;
}

def IE_QuantizeCastOp :
        IE_LayerOp<
            "QuantizeCast",
            [
                IE_ViewLikeOpInterface
            ]
        > {
    let summary = "InferenceEngine Quantize Cast layer";

    let arguments = (ins
        AnyRankedTensor:$input,

        TypeAttr:$dstElemType
    );

    let results = (outs
        AnyRankedTensor:$output
    );

    let hasCanonicalizer = 1;
    let hasFolder = 1;
    let hasVerifier = 1;
}


#endif
