//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifndef VPUX_COMPILER_DIALECT_VPU_OPS_SPECIALIZED
#define VPUX_COMPILER_DIALECT_VPU_OPS_SPECIALIZED

include "vpux/compiler/dialect/core/ops_interfaces.td"
include "vpux/compiler/dialect/core/types.td"
include "vpux/compiler/dialect/VPU/ops/base.td"
include "vpux/compiler/dialect/VPU/attributes.td"
include "vpux/compiler/dialect/VPU/ops_interfaces.td"
include "vpux/compiler/dialect/VPU/types.td"


def VPU_BucketizeOp :
        VPU_LayerOp<
            "Bucketize"
        > {
    let summary = "Bucketize VPU layer";

    let arguments = (ins
        AnyRankedTensor:$data,
        1DTensorOf<[AnyInteger, AnyFloat]>:$buckets,

        TypeAttr:$output_type,
        UnitAttr:$with_right_bound
    );

    let results = (outs
        RankedTensorOf<[SI32, SI64]>:$output
    );

    let hasVerifier = 1;
}


def VPU_DetectionOutputOp :
        VPU_LayerOp<
            "DetectionOutput",
            [
                AttrSizedOperandSegments
            ]
        > {
    let summary = "DetectionOutput VPU layer";

    let arguments = (ins
        2DTensorOf<[AnyFloat]>:$in_box_logits,
        2DTensorOf<[AnyFloat]>:$in_class_preds,
        3DTensorOf<[AnyFloat]>:$in_proposals,
        Optional<2DTensorOf<[AnyFloat]>>:$in_additional_preds,
        Optional<2DTensorOf<[AnyFloat]>>:$in_additional_proposals,

        IE_DetectionOutputAttr:$attr
    );

    let results = (outs
        AnyRankedTensor:$output
    );
}


def VPU_DetectionOutputNormalizeOp:
        VPU_LayerOp<
            "DetectionOutputNormalize"
        > {
    let summary = "DetectionOutputNormalize VPU layer";

    let arguments = (ins
        4DTensorOf<[AnyFloat]>:$prior_boxes,

        IntAttr:$input_width,
        IntAttr:$input_height
    );

    let results = (outs
        4DTensorOf<[AnyFloat]>:$out_prior_boxes
    );

    let hasVerifier = 1;
}


def VPU_DetectionOutputDecodeBoxesOp:
        VPU_LayerOp<
            "DetectionOutputDecodeBoxes",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface>
            ]
        > {
    let summary = "DetectionOutputDecodeBoxes VPU layer";

    let arguments = (ins
        4DTensorOf<[AnyFloat]>:$box_logits,
        4DTensorOf<[AnyFloat]>:$prior_boxes,

        IE_DetectionOutputCodeTypeAttr:$code_type,
        BoolAttr:$clip_before_nms
    );

    let results = (outs
        4DTensorOf<[AnyFloat]>:$out_decoded_boxes
    );
}


def VPU_DetectionOutputSortOp:
        VPU_LayerOp<
            "DetectionOutputSort",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMainOutputTile"]>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface, ["isOperationSplitOverHeightCompatible",
                                                                     "isOperationSplitOverWidthCompatible",
                                                                     "isOperationSplitOverKernelCompatible"]>,
                DeclareOpInterfaceMethods<VPU_AuxiliaryBufferOpInterface>
            ]
        > {
    let summary = "DetectionOutputSort VPU layer";

    let arguments = (ins
        AnyTypeOf<[4DTensorOf<[AnyFloat]>, VPU_DistributedTensor]>:$confidence,
        AnyTypeOf<[4DTensorOf<[SI32]>, VPU_DistributedTensor]>:$indicesBuffer,
        AnyTypeOf<[4DTensorOf<[SI32]>, VPU_DistributedTensor]>:$sortingBuffer,

        F64Attr:$confidence_threshold,
        IntAttr:$top_k,

        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[4DTensorOf<[AnyFloat]>, VPU_DistributedTensor]>:$out_confidence,
        AnyTypeOf<[4DTensorOf<[SI32]>, VPU_DistributedTensor]>:$out_indices,
        AnyTypeOf<[4DTensorOf<[SI32]>, VPU_DistributedTensor]>:$out_sizes
    );

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$confidence,
            "::mlir::FloatAttr":$confidence_threshold,
            "::mlir::IntegerAttr":$top_k
        )>
    ];

    let extraClassDeclaration = [{
        OutputTiling getOutputTiling(const vpux::TileInfo& outputTile, vpux::Logger log);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
    }] # baseExtraClassDeclaration;

    let hasVerifier = 1;
    let elemComparisonModes = [IE_TypeComparisonMode_ALLOW_DISTRIBUTED_OUTPUT];
}


def VPU_DetectionOutputNmsCaffeOp:
        VPU_LayerOp<
            "DetectionOutputNmsCaffe",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMainOutputTile"]>
            ]
        > {
    let summary = "DetectionOutputNmsCaffe VPU layer";

    let arguments = (ins
        4DTensorOf<[AnyFloat]>:$confidence,
        4DTensorOf<[AnyFloat]>:$boxes,
        4DTensorOf<[SI32]>:$indices,
        4DTensorOf<[SI32]>:$sizes,

        IntAttr:$top_k,
        F64Attr:$nms_threshold,
        IntAttr:$background_id
    );

    let results = (outs
        4DTensorOf<[AnyFloat]>:$out_confidence,
        4DTensorOf<[AnyFloat]>:$out_boxes,
        4DTensorOf<[SI32]>:$out_sizes
    );

    let extraClassDeclaration = [{
        OutputTiling getOutputTiling(const vpux::TileInfo& outputTile, vpux::Logger log);
    }] # baseExtraClassDeclaration;
}


def VPU_DetectionOutputCollectResultsOp:
        VPU_LayerOp<
            "DetectionOutputCollectResults"
        > {
    let summary = "DetectionOutputCollectResults VPU layer";

    let arguments = (ins
        4DTensorOf<[AnyFloat]>:$confidence,
        4DTensorOf<[AnyFloat]>:$boxes,
        4DTensorOf<[SI32]>:$sizes,

        IntAttr:$keep_top_k,
        BoolAttr:$clip_after_nms
    );

    let results = (outs
        4DTensorOf<[AnyFloat]>:$out_detections
    );
}


def VPU_DFTOp :
        VPU_LayerOp<
            "DFT",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMaxNumTiles"]>
            ]
        > {
    let summary = "InferenceEngine DFT layer";

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,
        Optional<RankedTensorOf<[F16, F32]>>:$twiddle_factors,
        I64ArrayAttr:$axes_attr,
        I64ArrayAttr:$signal_size_attr
    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );
}


def VPU_RDFTOp :
        VPU_LayerOp<
            "RDFT"
        > {
    let summary = "InferenceEngine RDFT layer";

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,
        Optional<RankedTensorOf<[F16, F32]>>:$twiddle_factors,
        I64ArrayAttr:$axes_attr,
        I64ArrayAttr:$signal_size_attr

    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );
}


def VPU_IDFTOp :
        VPU_LayerOp<
            "IDFT",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMaxNumTiles"]>
            ]
        > {
    let summary = "InferenceEngine IDFT layer";

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,
        Optional<RankedTensorOf<[F16, F32]>>:$twiddle_factors,
        I64ArrayAttr:$axes_attr,
        I64ArrayAttr:$signal_size_attr

    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );
}


def VPU_IRDFTOp :
        VPU_LayerOp<
            "IRDFT"
        > {
    let summary = "InferenceEngine IRDFT layer";

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,
        Optional<RankedTensorOf<[F16, F32]>>:$twiddle_factors,
        I64ArrayAttr:$axes_attr,
        I64ArrayAttr:$signal_size_attr

    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );
}


def VPU_RDFTUncutOp :
        VPU_LayerOp<
            "RDFTUncut",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMaxNumTiles"]>
            ]
        > {
    let summary = "RDFTUncut VPU layer";

    let description = [{
        Operation apply RDFT transformation but not cut symmetric part on last axis width value from axes_attr.
    }];

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,
        Optional<RankedTensorOf<[F16, F32]>>:$twiddle_factors,
        I64ArrayAttr:$axes_attr,
        I64ArrayAttr:$signal_size_attr

    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );
}


def VPU_IRDFTLastAxisOp :
        VPU_LayerOp<
            "IRDFTLastAxis",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMaxNumTiles"]>
            ]
        > {
    let summary = "IRDFTLastAxis VPU layer";

    let description = [{
        Operation apply IRDFT transformation but just on last axis from standard IRDFT operation.
        Used to produce full IRDFT capability (in combination with IDFT) without computation
        and the data movement unnecessary for the direction of the last transform axis.
    }];

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,
        Optional<RankedTensorOf<[F16, F32]>>:$twiddle_factors,
        I64ArrayAttr:$axes_attr,
        I64ArrayAttr:$signal_size_attr

    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );
}


def VPU_DynamicDataMaskOp :
        VPU_LayerOp<
            "DynamicDataMask"
        > {
    let summary = "Create mask to clear garbage from pad area, added by processing dynamic tensors by upper bounds";

    let arguments = (ins
        Optional<1DTensorOf<[SI64, SI32]>>:$realShape,
        TypeAttr:$outputTensorType
    );

    let results = (outs
        AnyRankedTensor:$output
    );
}


def VPU_EmbeddingBagOffsetsSumOp :
        VPU_LayerOp<
            "EmbeddingBagOffsetsSum",
            [
                AttrSizedOperandSegments
            ]
        > {
    let summary = "InferenceEngine EmbeddingBagOffsetsSum layer";

    let arguments = (ins
        AnyRankedTensor:$emb_table,
        Optional<1DTensorOf<[SI32, SI64]>>:$indices,
        Optional<1DTensorOf<[SI32, SI64]>>:$offsets,
        Optional<1DTensorOf<[AnyInteger, AnyFloat]>>:$per_sample_weights,

        OptionalAttr<I64ArrayAttr>:$indices_value,
        OptionalAttr<I64ArrayAttr>:$offsets_value,
        IntAttr:$default_index_value,
        OptionalAttr<F64ArrayAttr>:$per_sample_weights_value
    );

    let results = (outs
        AnyRankedTensor:$output
    );
}


def VPU_EmbeddingSegmentsSumOp :
        VPU_LayerOp<
            "EmbeddingSegmentsSum",
            [
                AttrSizedOperandSegments
            ]
        > {
    let summary = "EmbeddingSegmentsSum VPU layer";

    let arguments = (ins
        AnyRankedTensor:$emb_table,
        Optional<1DTensorOf<[SI64, SI32]>>:$indices,
        Optional<1DTensorOf<[SI64, SI32]>>:$segment_ids,
        Optional<1DTensorOf<[AnyInteger, AnyFloat]>>:$per_sample_weights,

        OptionalAttr<I64ArrayAttr>:$indices_value,
        OptionalAttr<I64ArrayAttr>:$segment_ids_value,
        IntAttr:$num_segments_value,
        IntAttr:$default_index_value,
        OptionalAttr<F64ArrayAttr>:$per_sample_weights_value
    );

    let results = (outs
        AnyRankedTensor:$output
    );
}


def VPU_EmbeddingBagPackedSumOp :
        VPU_LayerOp<
            "EmbeddingBagPackedSum"
        > {
    let summary = "EmbeddingBagPackedSum VPU layer";

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$emb_table,
        2DTensorOf<[SI32, SI64]>:$indices,
        Optional<2DTensorOf<[F16, F32]>>:$per_sample_weights
    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output
    );
}


def VPU_EyeOp :
        VPU_LayerOp<
            "Eye"
        > {
    let summary = "Eye VPU layer";

    let arguments = (ins
        1DTensorOf<[SI32, SI64]>:$diagonal_index,

        IntAttr:$num_rows_value,
        IntAttr:$num_columns_value,
        I64ArrayAttr:$batch_shape_value,

        TypeAttr:$outputType
    );

    let results = (outs
        AnyRankedTensor:$output
    );
}


def VPU_SDPAOp :
        VPU_LayerOp<
            "SDPA",
            [
                AttrSizedOperandSegments,
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMaxNumTiles"]>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface>,
                DeclareOpInterfaceMethods<VPU_AuxiliaryBufferOpInterface>
            ]
        > {
    let summary = "SDPA VPU layer";

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$inputQ,
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$inputK,
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$inputV,
        Optional<AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>>:$inputMask,
        Optional<AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>>:$inputScale,
        Optional<AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>>:$inputBias,
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$dataStorage,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$output
    );

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);

        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
    }] # baseExtraClassDeclaration;

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$inputQ,
            "::mlir::Value":$inputK,
            "::mlir::Value":$inputV,
            "::mlir::Value":$inputMask,
            "::mlir::Value":$inputScale,
            "::mlir::Value":$inputBias
        )>
    ];

    let hasVerifier = 1;
    let elemComparisonModes = [IE_TypeComparisonMode_ALLOW_DISTRIBUTED_OUTPUT];
}

def VPU_AttentionOp :
        VPU_LayerOp<
            "Attention",
            [
                AttrSizedOperandSegments,
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface>,
                DeclareOpInterfaceMethods<VPU_AuxiliaryBufferOpInterface>
            ]
        > {
    let summary = "Attention VPU layer";

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$inputQ,
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$inputK,
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$inputV,
        Optional<AnyTypeOf<[RankedTensorOf<[F16, F32, Bool8]>, VPU_DistributedTensor]>>:$inputMask,
        Optional<AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>>:$inputScale,
        Optional<AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>>:$inputSink,
        Optional<AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>>:$inputBias,
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$dataStorage,
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$dpuStorage,
        OptionalAttr<IntAttr>:$padSizeS,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$output
    );

    let extraClassDeclaration = [{
        static bool isSupported(vpux::IE::AttentionOp origOp);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
    }] # baseExtraClassDeclaration;

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$inputQ,
            "::mlir::Value":$inputK,
            "::mlir::Value":$inputV,
            "::mlir::Value":$inputMask,
            "::mlir::Value":$inputScale,
            "::mlir::Value":$inputSink,
            "::mlir::Value":$inputBias,
            "::mlir::IntegerAttr":$padSizeS
        )>
    ];

    let hasVerifier = 1;
    let elemComparisonModes = [IE_TypeComparisonMode_ALLOW_DISTRIBUTED_OUTPUT];
}


def VPU_AttentionDMAOp :
        VPU_SwIoDmaOp<
            "AttentionDMA",
            [
                AttrSizedOperandSegments,
                SameVariadicResultSize,
                DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, ["reifyResultShapes"]>
            ]
        > {
    let summary = "Attention VPU layer with DMA support";

    let description = [{
        `pastK`/`pastV` carry the sliding-window KV cache the kernel updates in place. When they are
        provided, the updated caches are returned as the extra `presentK`/`presentV` results, which
        keep the shape and element type of the corresponding `pastK`/`pastV` operand. Both cache
        operands and both cache results are always present or absent together.
        `querySeqLen` marks the valid (non-padded) rows of a right-padded query chunk.
    }];

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$inputQ,
        RankedTensorOf<[F16, F32, SI8]>:$inputK,
        RankedTensorOf<[F16, F32, SI8]>:$inputV,
        Optional<RankedTensorOf<[F16, F32, SI8]>>:$pastK,
        Optional<RankedTensorOf<[F16, F32, SI8]>>:$pastV,
        Optional<RankedTensorOf<[F16, F32, Bool8]>>:$inputMask,
        Optional<RankedTensorOf<[F16, F32]>>:$inputScale,
        Optional<RankedTensorOf<[F16, F32]>>:$inputSink,
        Optional<RankedTensorOf<[F16, F32]>>:$inputBias,
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$aux_buffer,
        Optional<AnyTypeOf<[RankedTensorOf<[SI32]>, VPU_DistributedTensor]>>:$seqLenK,
        Optional<RankedTensorOf<[F16, F32]>>:$k_scale,
        Optional<RankedTensorOf<[F16, F32]>>:$v_scale,
        Optional<AnyTypeOf<[RankedTensorOf<[SI32]>, VPU_DistributedTensor]>>:$querySeqLen,
        OptionalAttr<IntAttr>:$padSizeS,
        OptionalAttr<IntAttr>:$localWindowSize,
        UnitAttr:$smoothSoftmax,
        UnitAttr:$slidingWindowCache,
        UnitAttr:$vTransposed,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output,
        Optional<RankedTensorOf<[F16, F32, SI8]>>:$presentK,
        Optional<RankedTensorOf<[F16, F32, SI8]>>:$presentV
    );

    let extraClassDeclaration = [{
        static bool fitsAndLegalForNonFlashKernel(vpux::VPU::AttentionDMAOp origOp);
        static bool fitsFoldedTslKernel(vpux::VPU::AttentionDMAOp origOp);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
    }] # baseExtraClassDeclaration;

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$inputQ,
            "::mlir::Value":$inputK,
            "::mlir::Value":$inputV,
            "::mlir::Value":$pastK,
            "::mlir::Value":$pastV,
            "::mlir::Value":$inputMask,
            "::mlir::Value":$inputScale,
            "::mlir::Value":$inputSink,
            "::mlir::Value":$inputBias,
            "::mlir::Value":$seqLenK,
            "::mlir::Value":$k_scale,
            "::mlir::Value":$v_scale,
            "::mlir::Value":$querySeqLen,
            "::mlir::IntegerAttr":$padSizeS,
            "::mlir::IntegerAttr":$localWindowSize,
            "::mlir::UnitAttr":$smoothSoftmax,
            "::mlir::UnitAttr":$slidingWindowCache,
            "::mlir::UnitAttr":$vTransposed
        )>
    ];
}

def VPU_RoPEOp :
        VPU_LayerOp<
            "RoPE",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMaxNumTiles"]>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface>,
                DeclareOpInterfaceMethods<VPU_VerticalFusionOpInterface>,
            ]
        > {
    let summary = "RoPE VPU layer";

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$input,
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$input_cos,
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$input_sin,
        IE_RoPEModeAttr:$mode,

        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$output
    );

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);

        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);

        DimArr restrictedFusionAxes();
    }] # baseExtraClassDeclaration;

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$input,
            "::mlir::Value":$input_cos,
            "::mlir::Value":$input_sin,
            "IE::RoPEModeAttr":$mode
        )>
    ];

    let elemComparisonModes = [IE_TypeComparisonMode_ALLOW_DISTRIBUTED_OUTPUT];
}


def VPU_NonMaxSuppressionOp :
        VPU_LayerOp<
            "NonMaxSuppression",
            [
                DeclareOpInterfaceMethods<VPU_AuxiliaryBufferOpInterface>,
                VPU_BoundsRepresentationInterface
            ]
        > {
    let summary = "NonMaxSuppression VPU layer";

    let description = [{
        VPU-level NonMaxSuppression op. Output count is data-dependent; shape inference produces:
          * static output shape `<B*C*min(N,K) x 3>` for fully static inputs;
          * dynamic shape with explicit bounds for BoundedTensorType inputs (via
            BoundsRepresentationInterface, default representation is BOUNDS).

        The static branch is a compatibility shim while ConvertNMS9ToNMSIEInternal is enabled in
        the frontend; once it is disabled, static inputs should also yield a bounded dynamic output.
    }];

    let arguments = (ins
        3DTensorOf<[F16, F32]>:$in_box_coords,
        3DTensorOf<[F16, F32]>:$in_box_scores,
        1DTensorOf<[F16, F32]>:$iou_threshold,
        1DTensorOf<[F16, F32]>:$score_threshold,
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$dataBuffer,

        IE_BoxEncodingTypeAttr:$box_encoding,
        UnitAttr:$sort_result_descending,

        OptionalAttr<IntAttr>:$max_output_boxes_per_class_value,
        OptionalAttr<F64Attr>:$soft_nms_sigma_value,

        DefaultValuedAttr<VPU_BoundsRepresentationAttr, "vpux::VPU::BoundsRepresentation::BOUNDS">:$bounds_representation
    );

    let results = (outs
        2DTensorOf<[SI32]>:$out_selected_indices,
        2DTensorOf<[F16, F32]>:$out_selected_scores,
        1DTensorOf<[SI32]>:$out_valid_outputs
    );

    let builders = [
        OpBuilder<(ins
            "mlir::Value":$inBoxCoords,
            "mlir::Value":$inBoxScores,
            "mlir::Value":$iouThreshold,
            "mlir::Value":$scoreThreshold,
            "IE::BoxEncodingTypeAttr":$boxEncoding,
            "mlir::UnitAttr":$sortResultDescending,
            "mlir::IntegerAttr":$maxOutputBoxesPerClassValue,
            "mlir::FloatAttr":$softNmsSigmaValue,
            "vpux::VPU::BoundsRepresentationAttr":$boundsRepresentation
        )>
    ];

    let hasVerifier = 1;
}


def VPU_NonZeroOp :
        VPU_LayerOp<
            "NonZero",
            [
                VPU_BoundsRepresentationInterface
            ]
        > {
    let summary = "NonZero VPU layer";

    let arguments = (ins
        RankedTensorOf<[F16, SI32, Bool8]>:$input,

        DefaultValuedAttr<VPU_BoundsRepresentationAttr, "vpux::VPU::BoundsRepresentation::BOUNDS">:$bounds_representation
    );

    let results = (outs
        2DTensorOf<[SI32]>:$output
    );

    let hasVerifier = 1;
}


def VPU_OneHotOp :
        VPU_LayerOp<
            "OneHot",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMaxNumTiles"]>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface>
            ]
        > {
    let summary = "InferenceEngine OneHot layer";

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[SI32, SI64]>, VPU_DistributedTensor]> :$input,

        IntAttr:$depth,
        F64Attr:$on_value,
        F64Attr:$off_value,
        IntAttr:$axis,
        IE_OneHotModeAttr:$mode,
        OptionalAttr<BoolAttr>:$rank_expanded,

        TypeAttr:$outputType,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$output
    );

    let builders = [
        OpBuilder<(ins
            "mlir::Value":$input,
            "mlir::IntegerAttr":$depth,
            "mlir::FloatAttr":$onValue,
            "mlir::FloatAttr":$offValue,
            "mlir::IntegerAttr":$axis,
            "IE::OneHotModeAttr":$mode,
            "mlir::BoolAttr":$rankExpanded,
            "mlir::TypeAttr":$outputType
        )>
    ];

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
    }];
}


def VPU_ProposalOp :
        VPU_LayerOp<
            "Proposal",
            [
                DeclareOpInterfaceMethods<VPU_AuxiliaryBufferOpInterface>
            ]
        > {
    let summary = "Proposal VPU layer";

    let description = [{
        Proposal operation filters bounding boxes and outputs only those with the highest prediction confidence.
        The auxiliary buffer has the role of storing the intermediate results obtained inside the operation,
        then sorting them. Depending on some criteria, it recalculates the results and extracts the output from them.
    }];

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$class_probs,
        RankedTensorOf<[F16, F32]>:$bbox_deltas,
        RankedTensorOf<[F16, F32]>:$image_shape,
        1DTensorOf<[UI8]>:$auxiliary,

        IE_ProposalAttr:$proposal_attrs
    );

    let results = (outs
        RankedTensorOf<[F16, F32]>:$output,
        RankedTensorOf<[F16, F32]>:$probs
    );

    let builders = [
        OpBuilder<(ins
            "mlir::Value":$classProbs,
            "mlir::Value":$bboxDelta,
            "mlir::Value":$imageShape,
            "IE::ProposalAttr":$proposalAttr
        )>
    ];

    let hasVerifier = 1;
}


def VPU_RandomUniformOp :
        VPU_LayerOp<
            "RandomUniform",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface>
            ]
        > {
    let summary = "RandomUniform VPU layer";

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[F16, F32, SI32]>, VPU_DistributedTensor]>:$min,
        AnyTypeOf<[RankedTensorOf<[F16, F32, SI32]>, VPU_DistributedTensor]>:$max,

        I64ArrayAttr:$output_shape,
        TypeAttr:$outputType,
        IntAttr:$global_seed,
        IntAttr:$op_seed,

        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[F16, F32, SI32]>, VPU_DistributedTensor]>:$output
    );

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$min,
            "::mlir::Value":$max,

            "::mlir::ArrayAttr":$output_shape,
            "::mlir::TypeAttr":$outputType,
            "::mlir::IntegerAttr":$global_seed,
            "::mlir::IntegerAttr":$op_seed
        )>
    ];

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);

        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
    }] # baseExtraClassDeclaration;

    let checkInferredMemSpace = 0;
    let elemComparisonModes = [IE_TypeComparisonMode_ALLOW_DISTRIBUTED_OUTPUT];
}


def VPU_RangeOp :
        VPU_LayerOp<
            "Range",
            [
                VPU_BoundsRepresentationInterface
            ]
        > {
    let summary = "Range VPU layer";

    let arguments = (ins
        1DTensorOf<[AnyInteger, AnyFloat]>:$start,
        1DTensorOf<[AnyInteger, AnyFloat]>:$stop,
        1DTensorOf<[AnyInteger, AnyFloat]>:$step,
        TypeAttr:$dstElemType,

        DefaultValuedAttr<VPU_BoundsRepresentationAttr, "vpux::VPU::BoundsRepresentation::BOUNDS">:$bounds_representation
    );

    let results = (outs
        1DTensorOf<[AnyInteger, AnyFloat]>:$output
    );

    let hasVerifier = 1;
}




def VPU_RegionYoloOp :
        VPU_LayerOp<
            "RegionYolo"
        > {
    let summary = "RegionYolo VPU layer";

    let arguments = (ins
        4DTensorOf<[AnyFloat]>:$input,

        IntAttr:$coords,
        IntAttr:$classes,
        IntAttr:$num_regions,
        BoolAttr:$do_softmax,
        I64ArrayAttr:$mask,
        IntAttr:$axis,
        IntAttr:$end_axis,
        F64ArrayAttr:$anchors
    );

    let results = (outs
        AnyRankedTensor:$output
    );
}


def VPU_ReorgYoloOp :
        VPU_LayerOp<
            "ReorgYolo"
        > {
    let summary = "ReorgYolo VPU layer";

    let arguments = (ins
        4DTensorOf<[AnyInteger, AnyFloat]>:$input,

        IntAttr:$stride
    );

    let results = (outs
        AnyRankedTensor:$output
    );

    let hasVerifier = 1;
}

def VPU_SelectOp :
        VPU_LayerOp<
            "Select",
            [
                VPU_TilingBuilderOpInterface,
                VPU_EltwiseOp,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface, ["isOperationSplitOverHeightCompatible",
                                                                     "isOperationSplitOverWidthCompatible"]>,
            ]
        > {
    let summary = "Select VPU layer";

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[Bool8, SI32, F16]>, VPU_DistributedTensor]>:$input1,
        AnyTypeOf<[RankedTensorOf<[SI32, F16]>, VPU_DistributedTensor]>:$input2,
        AnyTypeOf<[RankedTensorOf<[SI32, F16]>, VPU_DistributedTensor]>:$input3,
        IE_AutoBroadcastTypeAttr:$auto_broadcast,

        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[SI32, F16]>, VPU_DistributedTensor]>:$output
    );

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);

        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
    }] # baseExtraClassDeclaration;

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$input1,
            "::mlir::Value":$input2,
            "::mlir::Value":$input3,
            "vpux::IE::AutoBroadcastTypeAttr":$auto_broadcast
        )>
    ];

    let hasVerifier = 1;

    let elemComparisonModes = [IE_TypeComparisonMode_ALLOW_DISTRIBUTED_OUTPUT];
}


def VPU_StubOp :
        VPU_Op<
            "Stub",
            [
                Pure
            ]
        > {
    let summary = "Substitute operation for stubbing.";

    let arguments = (ins
        Variadic<AnyRankedTensor>:$inputs
    );

    let results = (outs
        Variadic<AnyRankedTensor>:$outputs
    );

    let assemblyFormat = [{
        `(` operands `)` attr-dict `:` type(operands) `->` type(results)
    }];
}


def VPU_TopKOp :
        VPU_LayerOp<
            "TopK",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMainOutputTile"]>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface>,
                DeclareOpInterfaceMethods<VPU_AuxiliaryBufferOpInterface>,
                DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, ["reifyResultShapes"]>
            ]
        > {
    let summary = "TopK VPU layer";

    let description = [{
        * lineBuffer - it is an auxiliary buffer, which has the role of storing
        some intermediate results in the software kernel of the operation.
    }];

    let arguments = (ins
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$input,
        Optional<RankedTensorOf<[AnyInteger]>>:$k,
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$lineBuffer,
        OptionalAttr<IntAttr>:$k_value,

        IntAttr:$axis,
        IE_TopKModeAttr:$mode,
        IE_TopKSortTypeAttr:$sort,
        TypeAttr:$element_type,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$output_values,
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$target_shape
    );

    let builders = [
        OpBuilder<(ins
            "mlir::Value":$input,
            "mlir::Value":$k,
            "mlir::IntegerAttr":$kValue,
            "mlir::IntegerAttr":$axis,
            "IE::TopKModeAttr":$mode,
            "IE::TopKSortTypeAttr":$sort,
            "mlir::TypeAttr":$elementType,
            "VPU::MultiClusterStrategyAttr":$multiClusterStrategy
        )>
    ];

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
        OutputTiling getOutputTiling(const vpux::TileInfo& outputTile, vpux::Logger log);
    }] # baseExtraClassDeclaration;

    let hasVerifier = 1;
    let checkInferredMemSpace = 0;
    let elemComparisonModes = [IE_TypeComparisonMode_ALLOW_DISTRIBUTED_OUTPUT];
}

def VPU_TopKDmaOp :
        VPU_SwIoDmaOp<
            "TopKDma"
        > {
    let summary = "TopK VPU layer with DMA support";

    let arguments = (ins
        AnyRankedTensor:$input,
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$aux_buffer,

        IntAttr:$k_value,
        IntAttr:$axis,
        IE_TopKModeAttr:$mode,
        IE_TopKSortTypeAttr:$sort,
        TypeAttr:$index_element_type,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyRankedTensor:$output_values,
        AnyRankedTensor:$output_indices
    );

    let builders = [
        OpBuilder<(ins
            "mlir::Value":$input,
            "mlir::IntegerAttr":$kValue,
            "mlir::IntegerAttr":$axis,
            "IE::TopKModeAttr":$mode,
            "IE::TopKSortTypeAttr":$sort,
            "mlir::TypeAttr":$indexElementType,
            "VPU::MultiClusterStrategyAttr":$multiClusterStrategy
        )>
    ];
}

def VPU_PermuteCastOp :
        VPU_LayerOp<
            "PermuteCast",
            [
                VPU_ViewLikeOpInterface,
                DeclareOpInterfaceMethods<VPU_DistributedCastOpInterface>,
                DeclareOpInterfaceMethods<VPU_TilingViewLikeOpInterface>,
                DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, ["reifyResultShapes"]>,
                DeclareOpInterfaceMethods<StaticShapeOpInterface>
            ]
        > {
    let summary = "PermuteCast VPU layer";

    let description = [{
        The op changes layout information in the following way:
            * dst_order: layout attribute of result is set to value of this arg
            * mem_perm: describes the permutation applied on the input value's memory shape
                        to obtain the memory shape of the output value.
    }];

    let extraClassDeclaration = [{
        bool isVFSupported();
        mlir::FailureOr<mlir::SmallVector<int64_t>> inferTilingStrategy(mlir::ArrayRef<int64_t> inputTilingStrategy);
        SmallVector<int64_t> backInferTilingStrategy(mlir::ArrayRef<int64_t> outputTilingStrategy);
        vpux::Dim backInferTilingDim(vpux::Dim outputDim);
        mlir::SmallVector<vpux::Dim> inferTilingDim(vpux::Dim inputDim);
    }] # baseExtraClassDeclaration;

    let arguments = (ins
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$input,

        AffineMapAttr:$dst_order,
        AffineMapAttr:$mem_perm
    );

    let results = (outs
        AnyTypeOf<[AnyRankedTensor, VPU_DistributedTensor]>:$output
    );

    let checkInferredDimsOrder = 1;
    let checkInferredMemSpace = 1;
    let hasCanonicalizer = 1;
    let hasFolder = 1;
}

def VPU_PermuteQuantizeOp :
        VPU_LayerOp<
            "PermuteQuantize",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface>
            ]
        > {
    let summary = "PermuteQuantize VPU layer";

    let arguments = (ins
        RankedTensorOf<[F16, F32]>:$input,

        AffineMapAttr:$dst_order,
        AffineMapAttr:$mem_perm,
        TypeAttr:$dstElemType,
        I64ArrayAttr:$pads_begin,
        I64ArrayAttr:$pads_end
    );

    let results = (outs
        RankedTensorOf<[quant_QuantizedType]>:$output
    );
}

def VPU_LayoutCastOp :
        VPU_LayerOp<
            "LayoutCast",
            [
                VPU_ViewLikeOpInterface,
                DeclareOpInterfaceMethods<VPU_DistributedCastOpInterface>,
                DeclareOpInterfaceMethods<VPU_TilingViewLikeOpInterface>
            ]
        > {
    let summary = "This layer overrides layout of a given tensor.";

    let extraClassDeclaration = [{
        bool isVFSupported();
    }] # baseExtraClassDeclaration;

    let arguments = (ins
        AnyTypeOf<[AnyRankedTensor, VPU_SparseTensor, VPU_DistributedTensor]>:$input,
        AffineMapAttr:$dst_order
    );

    let results = (outs
        AnyTypeOf<[AnyRankedTensor, VPU_SparseTensor, VPU_DistributedTensor]>:$output
    );

    let hasCanonicalizer = 1;
    let hasFolder = 1;
    let hasVerifier = 1;
}

def VPU_FlashSDPAOp :
        VPU_LayerOp<
            "FlashSDPA",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMainOutputTile"]>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface>,
                DeclareOpInterfaceMethods<VPU_AuxiliaryBufferOpInterface>
            ]
        > {
    let summary = "Implements SDPA computation using FlashAttention-2 algorithm";

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[F16]>, VPU_DistributedTensor]>:$query,
        AnyTypeOf<[RankedTensorOf<[F16]>, VPU_DistributedTensor]>:$key,
        AnyTypeOf<[RankedTensorOf<[F16]>, VPU_DistributedTensor]>:$value,

        AnyTypeOf<[RankedTensorOf<[F16]>, VPU_DistributedTensor]>:$aux_buffer,

        AnyTypeOf<[RankedTensorOf<[SI32]>, VPU_DistributedTensor]>:$dpu_descriptor_buffer,
        AnyTypeOf<[RankedTensorOf<[SI32]>, VPU_DistributedTensor]>:$dpu_weights_table0,
        AnyTypeOf<[RankedTensorOf<[SI32]>, VPU_DistributedTensor]>:$dpu_weights_table1,

        AnyTypeOf<[RankedTensorOf<[F16]>, VPU_DistributedTensor]>:$input_running_output,
        AnyTypeOf<[RankedTensorOf<[F16]>, VPU_DistributedTensor]>:$input_running_max,
        AnyTypeOf<[RankedTensorOf<[F32]>, VPU_DistributedTensor]>:$input_running_sum,

        Optional<AnyTypeOf<[RankedTensorOf<[F16]>, VPU_DistributedTensor]>>:$attention_mask,

        IntAttr:$source_seq_len_pad_size,

        BoolAttr:$is_head,
        BoolAttr:$is_tail,

        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$query,
            "::mlir::Value":$key,
            "::mlir::Value":$value,
            "::mlir::Value":$input_running_output,
            "::mlir::Value":$input_running_max,
            "::mlir::Value":$input_running_sum,
            "::mlir::Value":$attention_mask,
            "::mlir::IntegerAttr":$source_seq_len_pad_size,
            "::mlir::BoolAttr":$is_head,
            "::mlir::BoolAttr":$is_tail
        )>,

        OpBuilder<(ins
            "::mlir::Value":$query,
            "::mlir::Value":$key,
            "::mlir::Value":$value,
            "::mlir::Value":$input_running_output,
            "::mlir::Value":$input_running_max,
            "::mlir::Value":$input_running_sum,
            "::mlir::Value":$attention_mask,
            "::mlir::IntegerAttr":$source_seq_len_pad_size,
            "::mlir::BoolAttr":$is_head,
            "::mlir::BoolAttr":$is_tail,
            "vpux::VPU::MultiClusterStrategyAttr":$multi_cluster_strategy
        )>
    ];

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[F16, F32, F64]>, VPU_DistributedTensor]>:$result_running_output,
        AnyTypeOf<[RankedTensorOf<[F16, F32, F64]>, VPU_DistributedTensor]>:$result_running_max,
        AnyTypeOf<[RankedTensorOf<[F16, F32, F64]>, VPU_DistributedTensor]>:$result_running_sum
    );

    let extraClassDeclaration = [{
        OutputTiling getOutputTiling(const vpux::TileInfo& outputTile, vpux::Logger log);

        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);

        bool fitIntoCMXAfterKeyValueTiling(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem, int64_t kvNumBlocks);

        // SourceSequenceLength covered by a single Key/Value block when the operation is
        // unrolled 'kvNumBlocks' times on that dimension.
        int64_t getKeyValueBlockSize(int64_t kvNumBlocks);
    }] # baseExtraClassDeclaration;

    let hasVerifier = 1;
    let elemComparisonModes = [IE_TypeComparisonMode_ALLOW_DISTRIBUTED_OUTPUT];
    let hasVerifier = 1;
}

def VPU_LogSoftmaxTopKOp :
        VPU_LayerOp<
            "LogSoftmaxTopK",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMainOutputTile"]>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface>
            ]
        > {
    let summary = "LogSoftmaxTopK VPU layer";

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[F16]>, VPU_DistributedTensor]>:$input,

        IntAttr:$axisInd,
        IntAttr:$padSize,
        TypeAttr:$dstElemType,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[F32]>, VPU_DistributedTensor]>:$output,
        AnyTypeOf<[RankedTensorOf<[SI64]>, VPU_DistributedTensor]>:$topKOutput
    );

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);

        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
        OutputTiling getOutputTiling(const vpux::TileInfo& outputTile, vpux::Logger log);
    }] # baseExtraClassDeclaration;

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$input,
            "::mlir::IntegerAttr":$axisInd,
            "::mlir::IntegerAttr":$padSize,
            "::mlir::TypeAttr":$dstElemType
        )>
    ];
}

def VPU_LogSoftmaxPeakOp :
        VPU_LayerOp<
            "LogSoftmaxPeak",
            [
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface, ["getMainOutputTile"]>,
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface>
            ]
        > {
    let summary = "LogSoftmaxPeak VPU layer";

    let arguments = (ins
        AnyTypeOf<[RankedTensorOf<[F16]>, VPU_DistributedTensor]>:$input,

        IntAttr:$axisInd,
        IntAttr:$padSize,
        TypeAttr:$dstElemType,
        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[RankedTensorOf<[F32]>, VPU_DistributedTensor]>:$output,
        AnyTypeOf<[RankedTensorOf<[SI64]>, VPU_DistributedTensor]>:$topKOutput
    );

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);

        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
        OutputTiling getOutputTiling(const vpux::TileInfo& outputTile, vpux::Logger log);
    }] # baseExtraClassDeclaration;

    let builders = [
        OpBuilder<(ins
            "::mlir::Value":$input,
            "::mlir::IntegerAttr":$axisInd,
            "::mlir::IntegerAttr":$padSize,
            "::mlir::TypeAttr":$dstElemType
        )>
    ];
}

def VPU_GroupQuantCorrectionOp :
        VPU_LayerOp<
            "GroupQuantCorrection",
            [
                DeclareOpInterfaceMethods<VPU_SWOpInterface>,
                DeclareOpInterfaceMethods<VPU_TilingBuilderOpInterface>,
                DeclareOpInterfaceMethods<VPU_ClusteredOpInterface, ["isOperationSplitOverKernelCompatible"]>,
                DeclareOpInterfaceMethods<VPU_VerticalFusionOpInterface, ["getReductionDims",
                                                                        "setReductionAccumulator"]>,
                DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, ["reifyResultShapes"]>
            ]
        > {
    let summary = "GroupQuantCorrection applies per-group quantization correction to MatMul";

    let description = [{
        MatMul computes the product using fp16 activations and ui2 weights, and applies neither scale
        nor zero-point correction. This kernel applies the remaining correction:

            output = accumulator + sum_g(scale[g] * (act_out[g] - reduce_sum(act_in[g]) * zp[g]))

        where reduce_sum(act_in[g]) is the sum of activation elements within group g.

        Limitations:
        - Supports only UI2 zero point and weights
        - Supports both FP16 & FP32 scales

        Operands:
        - `act_out` : stacked per-group MatMul outputs; [G, OC, 1, 1]
        - `act_in`  : original fp16 activation (before MatMul); [G, 1, 1, GS]
        - `scales`  : per-group per-channel scale factors; [G, OC, 1, 1]
        - `zp`      : per-group per-channel zero points; [G, OC, 1, 1]
        - `accumulator` : optional running result; [1, OC, 1, 1].
          Without an accumulator, the kernel initializes the output to zero.
          With an accumulator, the kernel copies the running result into a separate
          output buffer before continuing the reduction. The accumulator is read-only.

        Result:
        - `output` : corrected result reduced over groups; [1, OC, 1, 1]
    }];

    let arguments = (ins
        AnyTypeOf<[4DTensorOf<[F16]>, VPU_DistributedTensor]>:$act_out,
        AnyTypeOf<[4DTensorOf<[F16]>, VPU_DistributedTensor]>:$act_in,
        AnyTypeOf<[4DTensorOf<[F16, F32]>, VPU_DistributedTensor]>:$scales,
        AnyTypeOf<[4DTensorOf<[UI2]>, VPU_DistributedTensor]>:$zp,
        Optional<AnyTypeOf<[4DTensorOf<[F32]>, VPU_DistributedTensor]>>:$accumulator,

        OptionalAttr<VPU_MultiClusterStrategyAttr>:$multiClusterStrategy
    );

    let results = (outs
        AnyTypeOf<[4DTensorOf<[F32]>, VPU_DistributedTensor]>:$output
    );

    let elemComparisonModes = [IE_TypeComparisonMode_ALLOW_DISTRIBUTED_OUTPUT];

    let extraClassDeclaration = [{
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers, Byte reservedMem);
        bool fitIntoCMX(::llvm::ArrayRef<vpux::NDTypeInterface> buffers);
    }] # baseExtraClassDeclaration;

    let hasVerifier = 1;
}

#endif
