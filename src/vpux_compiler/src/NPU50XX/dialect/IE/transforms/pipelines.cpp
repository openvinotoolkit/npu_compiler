//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/NPU40XX/dialect/IE/transforms/passes.hpp"
#include "vpux/compiler/NPU50XX/dialect/IE/transforms/passes.hpp"
#include "vpux/compiler/conversion.hpp"
#include "vpux/compiler/dialect/IE/transforms/passes.hpp"
#include "vpux/compiler/dialect/Shave/transforms/passes.hpp"
#include "vpux/compiler/dialect/core/transforms/passes.hpp"
#include "vpux/compiler/locverif/passes.hpp"
#include "vpux/compiler/pipelines/options_setup.hpp"
#include "vpux/compiler/utils/rewriter.hpp"

#include <mlir/Pass/PassManager.h>
#include <mlir/Transforms/Passes.h>

using namespace vpux;

void vpux::IE::arch50xx::buildInitialLowPrecisionTransformationsPipeline(mlir::OpPassManager& pm,
                                                                         const LowPrecisionTransformOptions& options,
                                                                         Logger log) {
    if (options.enableGroupQuantCorrection) {
        pm.addPass(IE::createUseGroupQuantCorrectionPass(log));
    }
    pm.addPass(IE::createReshapeMatMulInputsPass(options.enableGroupedMatMul, log));
    pm.addPass(IE::createConvertScalarToTensorPass(log));
    pm.addPass(IE::createQDQOptimizationAggressivePass(options.fuseFQAndMulWithNonConstInput, log));
    pm.addPass(IE::createConsolidateNF4WeightsPatternPass(log));
    pm.addPass(IE::createInitialLowPrecisionTransformationsPipelineRewriterExecutorPass(log));
    pm.addPass(IE::createFuseInputScaleShiftPass(log));
    pm.addPass(IE::arch50xx::createConvertFakeConvertToDynamicDequantizePass(log));
    pm.addPass(IE::arch50xx::createConvertFakeConvertToFakeQuantizePass(log));
    pm.addPass(IE::createConvertMinMaxToClampPass(log));
    pm.addPass(IE::createFoldActivationBeforeFQPass(log));

    pm.addPass(IE::createAdjustFakeQdqParamsPass(log));
    pm.addPass(IE::createFuseQuantizationMultiplyPass(options.fuseFQAndMulWithNonConstInput, log));

    pm.addPass(IE::createHandleU16FakeQuantizePass(log));
}

void vpux::IE::arch50xx::buildLowPrecisionPipeline(mlir::OpPassManager& pm, const LowPrecisionOptions& options,
                                                   Logger log) {
    const auto grc = getDefaultGreedyRewriteConfig();

    pm.addPass(IE::createOptimizeUnalignedQDQSeqPass(log));
    pm.addPass(IE::createSwapFakeQuantWithReshapeAndStridedSlicePass(log));
    pm.addPass(IE::createSwapConvertWithReshapeKindOpsPass(log));
    if (options.enableAlignScales) {
        pm.addPass(IE::createAlignScalesPass(log));
    }
    if (options.enableAdjustNonZeroFakeQuant) {
        pm.addPass(IE::createAdjustNonZeroFakeQuantPass(log));
    }
    if (options.enableMatmulMixedPrecisionDecomposition) {
        pm.addPass(IE::createProcessAsymmetricZeroPointsForMatmulPass(options.matmulMixedPrecisionDecompositionRatio,
                                                                      log));
    }

    pm.addPass(IE::createSplitFakeQuantPass(log));

    pm.addPass(mlir::createCanonicalizerPass());  // Note: folds constants before convert-to-dequantize

    pm.addPass(IE::createConvertDQRawDataTypeToQuantizedPass(log));
    pm.addPass(IE::createConvertConstantDynamicDequantizeToDequantizePass(log));
    pm.addPass(mlir::createCanonicalizerPass());  // fold QuantizeCast into the weight const

    pm.addPass(IE::createConvertToQuantizedOpsPass(log));
    pm.addPass(mlir::createCanonicalizerPass(grc));
    pm.addPass(IE::createPropagateAndFuseQuantizeDequantizePass(log));
    pm.addPass(IE::createFuseConvertWithQDQPass(log));
    if (options.enableSwapTransposeWithFQ) {
        pm.addPass(IE::createSwapTransposeWithFQPass(log));
    }
    pm.addPass(IE::createPropagateDequantThroughConcatPass(log));
    pm.addPass(IE::createConvertWeightsToUnsignedPass(log));
    pm.addPass(IE::createFuseQuantizedOpsPass(log));

    // Enable sequence FuseQuantizedOps->FuseActivationOps->FuseOutstandingDequant->ConvertToMixedPrecision->
    // ConvertQuantizeOpsToNceOps. The sequence allows Conv->Quantize->Dequantize->LeakyReLU->Quantize->Dequantize
    // fused into a single Conv.
    pm.addPass(IE::createFuseActivationOpsPass(log));

    if (options.enableConvertWeightsToU8I4) {
        pm.addPass(IE::createConvertWeightsToI8Pass(log));
    }
    if (options.enableConvertToPalletizationLUT) {
        pm.addPass(IE::createConvertToPalletizationLUT(log));
    }
    pm.addPass(IE::createConvertToMixedPrecision(isOptionEnabled(options.enableFloatInQuantWeightsMixedMode), log));
    if (options.enableQuantDequantRemoval) {
        pm.addPass(IE::createRemoveQuantDequantSeqPass(log));
    }
    if (options.enableConvertWeightsToU8I4) {
        pm.addPass(IE::createConvertWeightsToUnsignedPass(log));
        pm.addPass(IE::createConvertWeightsToI4Pass(log));
    }
    // After the execution of ConvertWeightsToUnsigned could appear new cases when FuseQuantizedOps and
    // ConvertToMixedPrecision can be applied. The execution ConvertWeightsToUnsigned can align the data type of the
    // operands of NCE operations to U8, condition that is necessary in rewriters like: FuseWithEltwiseConverter,
    // FloatOutAddRewriter where it required that the operands to have the same data type and this happens only after
    // execution of ConvertWeightsToUnsigned.
    pm.addPass(IE::createFuseQuantizedOpsPass(log));
    if (options.enableFuseOutstandingDequant) {
        if (!options.functionOutlining.hasValue()) {
            pm.addPass(IE::createFuseOutstandingDequant(log));
        }
        // This is a short term solution to call ConvertToMixedPrecision when we have
        //     Original subgraph
        //         Conv -> FQ1 -> FQ2 -> Conv (FQ1 and FQ2 have different params)
        //     At this point
        //        (Conv-Q1-DQ1) -> Q2 -> (DQ2-Conv)
        // In long term need to consider a new pass to fuse FQs with different params
    }
    // Note: this ConvertToMixedPrecision call serves both FuseQuantizedOps and
    // FuseOutstandingDequant
    pm.addPass(IE::createConvertToMixedPrecision(isOptionEnabled(options.enableFloatInQuantWeightsMixedMode), log));
    if (options.enableFuseOutstandingQuant) {
        pm.addPass(IE::createFuseOutstandingQuantPass(log));
        pm.addPass(IE::createConvertWeightsToI8Pass(log));
    }
    pm.addPass(mlir::createCanonicalizerPass(grc));
    pm.addPass(IE::createDequantizeConstPass(options.runtimeDequantizationLimit,
                                             isOptionEnabled(options.enableRuntimeDequant), log));
    pm.addPass(IE::createOptimizePrecisionAcrossFunctionCallsPass(log));

    // E#176434: remove option
    if (options.enableConvertQuantizeOpsToNceOps) {
        pm.addPass(IE::createConvertQuantizeOpsToNceOpsPass(log));
    }

    pm.addPass(IE::createMergeFakeQuantPass(log));
    pm.addPass(mlir::createCanonicalizerPass(grc));
}

void vpux::IE::arch50xx::buildOperationConversionPipeline(mlir::OpPassManager& pm,
                                                          const IE::OperationConversionOptions& options, Logger log) {
    const auto grc = getDefaultGreedyRewriteConfig();
    // Resolve group quant MatMul pattern
    pm.addPass(mlir::createCSEPass());
    pm.addPass(IE::createMergeParallelFullyConnectedPass(log));

    // this pass is added here so that every DynamicDequant op will have a quantized input.
    // For now Dequantize op can only receive quantized inputs, with the current refactoring ongoing (Deq->DynamicDeq
    // and quant inputs -> raw data types) there were regressions observed because ConvertDynamicDequantizeToDequantize
    // received raw data types at input and needed to insert a QuantCast for Dequant. This led to
    // MergeFullyConnectedPass not being able to merge the FCs because of the QuantCast in between. The consensus
    // reached was that there should be no QuantCast inserted for Dequantize op, and the op should be extended to also
    // receive raw data types through which probably it assumes that they are dummy quant casts (scale=1 zp =0). This is
    // a temporary solution until the refactoring is completed. Ticket to address this issue:
    // TODO #E-225955
    pm.addPass(IE::createConvertDQRawDataTypeToQuantizedPass(log));
    pm.addPass(IE::createUnrollGroupQuantizePass(log));
    pm.addPass(IE::createUnrollFullyConnectedPass(log));
    pm.addPass(IE::createFuseMatMulWithSlicePass(log));
    if (options.convertDynamicDequantize) {
        pm.addPass(IE::createConvertDynamicDequantizeToDequantizePass(log));
    }
    pm.addPass(IE::createMoveMultiplyDividePostOpPass(log));
    pm.addPass(IE::createSwapOperationsWithGatherAndSlicePass(options.enableLoopAllocation, log));
    pm.addPass(IE::createMergeFullyConnectedPass(isOptionEnabled(options.mergeUnrolledMatmulForLargeOC), log));

    pm.addPass(IE::createConvertMatMulToConvPass(log));
    if (options.enableConvertFCToConv) {
        pm.addPass(IE::createConvertFCToConvPass(log));
    }

    pm.addPass(IE::createDecomposeConcatMatMulPass(log));
    pm.addPass(IE::createConvertExtractImagePatchesPass(log));
    pm.addPass(IE::createSwapEltwiseAndReducePass(log));
    pm.addPass(IE::createConvertReduceSumToConvPass(log));
    pm.addPass(IE::createUnrollReduceMinAllAxesPass(log));
    pm.addPass(IE::createConvertReduceToPoolingPass(options.enableFuseReduceMinMaxToDpu, log));
    pm.addPass(IE::createConvertPowerToMultPass(log));
    pm.addPass(IE::createConvertGatherPass(log));
    pm.addPass(mlir::createCanonicalizerPass(grc));
}

void vpux::IE::arch50xx::buildConvertToEfficientOpsPipeline(mlir::OpPassManager& pm,
                                                            const ConvertToEfficientOpsOptions& options, Logger log) {
    const auto grc = getDefaultGreedyRewriteConfig();

    pm.addPass(IE::createConvertDivideToMultiplyPass(log));
    // NOTE: ReassociateMultiply relies on ConvertDivideToMultiply
    pm.addPass(IE::createReassociateMultiplyPass(log));
    pm.addPass(IE::createConvertShapeTo4DPass(isOptionEnabled(options.forceConvertGatherTo4D), log));
    pm.addPass(IE::createAdaptShapesForScaleShiftPass(log));
    // NOTE: Canonicalizer required after ConvertShapeTo4DPass
    pm.addPass(mlir::createCanonicalizerPass(grc));
    pm.addPass(IE::createConvertGatherElementsToGatherPass(log));
    pm.addPass(IE::createConvertToSpatialOpPass(log));
    pm.addPass(IE::createConvertSubtractToAddPass(log));
    pm.addPass(IE::createSwapTransposeConcatPass(log));
    pm.addPass(IE::createConvertSplitConcatToAffineReshapePass(log));
    pm.addPass(IE::createConvertBranchesConcatToConvPass(log));
    pm.addPass(IE::createSwapOperationsPass(log));
    pm.addPass(mlir::createCanonicalizerPass(grc));
    pm.addPass(IE::createSwapPadLayerPass(log));
    // NOTE: apply FuseStaticScale after ConvertDivideToMultiply to increase
    // the applicability
    pm.addPass(IE::createFuseScalePass(log));
    pm.addPass(IE::createSwapOperationsPass(log));
    pm.addPass(IE::createBroadcastInputForAddPass(log));
    pm.addPass(IE::createConvertGRNToNormalizeL2Pass(log));
    pm.addPass(IE::createConvertToScaleShiftPass(options.enableNCEEltwiseMultiply, log));
    pm.addPass(mlir::createCanonicalizerPass(grc));
    pm.addPass(IE::createResolveScatterUpdateByTransposePass(log));
    pm.addPass(IE::createConvertGroupConvToConvPass(log));
    // NOTE: Required to avoid performance regression related to AddOp
    pm.addPass(IE::createSwapOperationsPass(log));
    if (options.enableD2SToTransposedConvConversion) {
        pm.addPass(IE::createConvertDepth2SpaceToTransposedConvPass(log));
    }
    // NOTE: SwapD2SAndScaleShift depends on ConvertDepth2SpaceToTransposedConv
    pm.addPass(IE::createSwapD2SAndScaleShiftPass(log));
    pm.addPass(IE::createConvertReverseToDWConvPass(log));
}

void vpux::IE::arch50xx::buildFinalTransformationPipeline(mlir::OpPassManager& pm,
                                                          const IE::arch50xx::DefaultHWOptions& options, Logger log) {
    pm.addPass(IE::createAdaptODUPermutePass(log));
    pm.addPass(IE::createFuseInefficientTileForAddPass(log));
    pm.addPass(IE::createBroadcastInputForMultiplyPass(options.broadcastInputForMultiply, log));

    if (options.enableConvertExpandToConvPass) {
        pm.addPass(IE::createConvertExpandToConvPass(log));
    }

    // Operation optimizations
    pm.addPass(IE::createPropagateShapeCastPass(log));
    pm.addPass(IE::createPropagatePermuteCastPass(log));
    pm.addPass(IE::createMoveDynamicDequantizeToUserPass(log));

    // Operation Fusions
    pm.addPass(IE::createOptimizeIdentityPoolPass(log));
    pm.addPass(IE::createFuseSoftMaxConvertPass(log));
    pm.addPass(IE::createFuseLogSoftmaxVariantsPass(log));
    if (options.enableFuseD2SExpand) {
        pm.addPass(IE::createFuseD2SExpandChannelsPass(log));
    }

    pm.addPass(IE::createFuseActivationOpsPass(log));
}

//
// AttentionPipeline
//

void vpux::IE::arch50xx::buildAttentionProcessingPipeline(mlir::OpPassManager& pm,
                                                          const IE::AttentionProcessingOptions& options, Logger log) {
    const auto grc = getDefaultGreedyRewriteConfig();

    pm.addPass(IE::createConvertGQAToAttentionDMAPass(log));
    pm.addPass(IE::createOptimizeQuantizationForAttentionPass(log));
    if (options.enableFlashSDPAConversion) {
        pm.addPass(IE::createConvertSDPAToFlashSDPAPass(log));
    }
    pm.addPass(IE::createResolveStridedSlicePass(log));
    if (options.enableConvertToAttention) {
        pm.addPass(IE::createFuseAttentionPass(/*fuseOnlyAttentionDMAPatterns=*/false, log));
        pm.addPass(IE::createConvertBlockCacheAttentionToFlashSDPAPass(log));
        pm.addPass(mlir::createCanonicalizerPass(grc));
    }
    if (options.enableDecomposeAttention) {
        pm.addPass(IE::createAdjustQKVTransposeForUnrollSDPAPass(log));
        pm.addPass(IE::createExpandAttentionPass(log));
        pm.addPass(mlir::createCanonicalizerPass(grc));
        pm.addPass(IE::createDecomposeAttentionPass(options.forceAttentionDecomposition, log));
    }
    pm.addPass(IE::createReshapeMatMulInputsPass(options.enableGroupedMatMul, log));
}

//
// DefaultHWPipeline
//

void vpux::IE::arch50xx::buildDefaultHWPipeline(mlir::OpPassManager& pm, const IE::arch50xx::DefaultHWOptions& options,
                                                Logger log) {
    const auto grc = getDefaultGreedyRewriteConfig();

    /*
      Memory reservation for CMX has to happen as early as possible, before any use of getTotalCMXSize. It is required
      because memory reservation decreases usable CMX size which can result in different tiling decisions. If different
      passes see different effective CMX size different failures which can be hard to diagnose can happen. Examples of
      such failures include:
      - Fail during compilation if additional memory was reserved after tiling but before scheduling since tiles
      selected by tiling pipeline won't fit CMX anymore
      - Memory corruption if additional memory is reserved after scheduler since additional memory will overlap
      addresses allocated by the scheduler Currently there is no validation if memory is not reserved before the first
      call to getTotalCMXSize.
    */

    // E#224661: CMX reserve mem passes moved to the beginning of IE pipeline to get correct available memory size.
    pm.addPass(VPU::createCMXStackFramesReserveMemPass(log));
    pm.addPass(VPU::createCMXMetadataReserveMemPass(log));
    if (options.enableCompressActivationSpill) {
        pm.addPass(VPU::createCompressDmaReserveMemPass(log));
    }
    pm.addPass(VPU::createReserveProfilingMemPass(
            options.enableProfiling ? options.enableDMAProfiling.getValue() : "false", log));

    pm.addPass(locverif::createStartLocationVerifierPass(log, options.locationsVerificationMode));

    IE::buildOutliningPipeline(pm, options, log);

    // No passes should be run before this pipeline, with very few exceptions.
    IE::buildPostImportPipeline(pm, log);
    pm.addPass(mlir::createCanonicalizerPass(grc));

    pm.addPass(IE::createDumpStatisticsOfIeOpsPass("Start of IE pipeline statistics", log));

    if (options.enableReduceNumTilesForSmallModelsPass) {
        pm.addPass(IE::createReduceNumTilesForSmallModelsPass(log));
    }

    // Level 3 : Topology
    if (options.logOpOptimizations) {
        pm.addPass(IE::createLogOpOptimizationsPass());
    }

    if (options.enableDynamicShapeTransformationsPipeline) {
        IE::buildDynamicShapeTransformationsPipeline(pm, IE::DynamicShapeTransformOptions(options), log);
    }
    IE::arch50xx::buildInitialLowPrecisionTransformationsPipeline(pm, IE::LowPrecisionTransformOptions(options), log);
    IE::arch50xx::buildAttentionProcessingPipeline(pm, IE::AttentionProcessingOptions(options), log);
    IE::buildInitialTransformationsPipeline(pm, IE::TransformOptions(options), log);
    if (options.enableAdjustPrecisionPipeline) {
        IE::buildAdjustPrecisionPipeline(pm, IE::AdjustPrecisionOptions(options), log);
    }

    // Couldn't move the pass before convert_precision_to_fp16 because of regressions, extra conversions are added
    pm.addPass(IE::createConvertAssignReadValueToReturnsAndInputs(log));

    IE::arch50xx::buildOperationConversionPipeline(pm, IE::OperationConversionOptions(options), log);

    IE::buildAdjustShapePipeline(pm, log);
    IE::buildSplitLargeOpsPipeline(pm, log);
    IE::arch50xx::buildConvertToEfficientOpsPipeline(pm, IE::ConvertToEfficientOpsOptions(options), log);

    IE::buildAdjustForVPUPipeline(pm, log);
    pm.addPass(mlir::createCSEPass());

    IE::buildHandleHyperParametersPipeline(pm, log);
    IE::buildConvertToConvolutionPipeline(pm, log);
    IE::buildReorderFakeQuantizePipeline(pm, IE::ReorderFakeQuantizeOptions(options), log);

    pm.addPass(mlir::createCanonicalizerPass(grc));
    IE::buildScaleShiftProcessingPipeline(pm, log);

    IE::arch50xx::buildLowPrecisionPipeline(pm, IE::LowPrecisionOptions(options), log);
    pm.addPass(IE::createConvertShapeTo4DPass(isOptionEnabled(options.forceConvertGatherTo4D),
                                              /*enableShapeVerification=*/true, log));
    pm.addPass(IE::createSwapViewOpAndClampPass(log));

    IE::buildOptimizeActivationsPipeline(pm, IE::OptimizeActivationsOptions(options), log);

    IE::buildSplitAndMapBilinearInterpolateOnDPUPipeline(pm, IE::SplitAndMapBilinearInterpolateOnDPUOptions(options),
                                                         log);

    IE::buildBatchTransformationPipeline(pm, BatchUnrollOptions::create(options, log), log);

    IE::buildAdjustLayoutPipeline(pm, IE::AdjustLayoutOptions(options), log);

    IE::buildOptimizeMemPermuteAndActivationChannelsExpandPipeline(pm, IE::ExpandActivationChannelsOptions(options),
                                                                   log);

    IE::buildOptimizeViewLikeOpsPipeline(pm, log);

    IE::buildOptimizeSliceOpPipeline(pm, options.disableSliceToConvMinHWThreshold, log);

    IE::buildDimensionAlignmentPipeline(pm, log);

    IE::arch50xx::buildFinalTransformationPipeline(pm, options, log);

    // Shave custom kernel configuration pass, which applies the external kernel configurations to the model.
    pm.addPass(Shave::createApplyExternalKernelConfigsPass(log));

    if (options.enableShaveCodeGen) {
        ShaveCodeGen::buildShaveCodeGenPipelineIE(pm, log, options.enableShaveCodeGenTiling);
    }

    // Logging of optimizations at the end of the pipeline
    if (options.logOpOptimizations) {
        pm.addPass(IE::createLogOpOptimizationsPass());
    }

    pm.addPass(IE::createDumpStatisticsOfIeOpsPass("End of IE pipeline statistics", log));

    pm.addPass(locverif::createStopLocationVerifierPass(log));
}

void vpux::IE::arch50xx::buildReferenceSWPipeline(mlir::OpPassManager& pm,
                                                  const IE::arch50xx::DefaultHWOptions& options, Logger log) {
    const auto grc = getDefaultGreedyRewriteConfig();

    // E#224661: CMX reserve mem passes moved to the beginning of IE pipeline to get correct available memory size.
    pm.addPass(VPU::createCMXStackFramesReserveMemPass(log));
    pm.addPass(VPU::createCMXMetadataReserveMemPass(log));
    pm.addPass(VPU::createReserveProfilingMemPass(
            options.enableProfiling ? options.enableDMAProfiling.getValue() : "false", log));

    // No passes should be run before this pipeline, with very few exceptions.
    IE::buildPostImportPipeline(pm, log);

    // Level 3 : Topology

    IE::arch50xx::buildInitialLowPrecisionTransformationsPipeline(pm, IE::LowPrecisionTransformOptions(options), log);
    IE::arch50xx::buildAttentionProcessingPipeline(pm, IE::AttentionProcessingOptions(options), log);
    IE::buildInitialTransformationsPipeline(pm, IE::TransformOptions(options), log);
    IE::buildAdjustPrecisionPipeline(pm, IE::AdjustPrecisionOptions(options), log);

    // Couldn't move the pass before convert_precision_to_fp16 because of regressions, extra conversions are added
    pm.addPass(IE::createConvertAssignReadValueToReturnsAndInputs(log));

    // Resolve group quant MatMul pattern
    pm.addPass(mlir::createCSEPass());
    pm.addPass(IE::createUniquifySimilarOpsPass(log));
    pm.addPass(IE::createMergeParallelFullyConnectedPass(log));
    pm.addPass(IE::createUnrollGroupQuantizePass(log));
    pm.addPass(IE::createUnrollFullyConnectedPass(log));
    pm.addPass(IE::createMergeFullyConnectedPass(isOptionEnabled(options.mergeUnrolledMatmulForLargeOC), log));
    pm.addPass(IE::createConvertMatMulToConvPass(log));
    pm.addPass(IE::createConvertDynamicDequantizeToFakeQuantizePass(log));
    if (options.enableConvertFCToConv) {
        pm.addPass(IE::createConvertFCToConvPass(log));
    }

    pm.addPass(IE::createResolveStridedSlicePass(log));
    pm.addPass(IE::createConvertStridedSlice2ConvPass(log));
    pm.addPass(IE::createConvertNceOpsTo4DPass(log));
    pm.addPass(IE::createConvertShapeTo4DPass(isOptionEnabled(options.forceConvertGatherTo4D), log));
    pm.addPass(mlir::createCanonicalizerPass(grc));
    pm.addPass(IE::createConvertToSpatialOpPass(log));
    pm.addPass(IE::createConvertGRNToNormalizeL2Pass(log));
    pm.addPass(IE::createResolveScatterUpdateByTransposePass(log));
    IE::buildAdjustForVPUPipeline(pm, log);

    pm.addPass(IE::createSplitFakeQuantPass(log));
    pm.addPass(mlir::createCanonicalizerPass(grc));

    pm.addPass(IE::createConvertDQRawDataTypeToQuantizedPass(log));
    pm.addPass(IE::createConvertConstantDynamicDequantizeToDequantizePass(log));

    pm.addPass(IE::createDequantizeConstPass(options.runtimeDequantizationLimit,
                                             isOptionEnabled(options.enableRuntimeDequant), log));
    pm.addPass(IE::createMergeFakeQuantPass(log));
    pm.addPass(mlir::createCanonicalizerPass(grc));

    IE::buildAdjustLayoutPipeline(pm, IE::AdjustLayoutOptions(options), log);

    pm.addPass(IE::createConvertToMemPermutePass(log));
    pm.addPass(mlir::createCanonicalizerPass(grc));

    if (options.enableShaveCodeGen) {
        ShaveCodeGen::buildShaveCodeGenPipelineIE(pm, log, options.enableShaveCodeGenTiling);
    }
}

//
// registerIEPipelines
//

void vpux::IE::arch50xx::registerIEPipelines() {
    mlir::PassPipelineRegistration<IE::arch50xx::DefaultHWOptions>(
            "default-hw-mode-ie", "IE dialect part of Default HW pipeline",
            [](mlir::OpPassManager& pm, const IE::arch50xx::DefaultHWOptions& options) {
                IE::arch50xx::buildDefaultHWPipeline(pm, options);
            });
    mlir::PassPipelineRegistration<IE::LowPrecisionTransformOptions>(
            "initial-low-precision-transformations",
            "[LEGALIZATION] Initial Low Precision Transformations, convert initial low precision IR operations to "
            "equivalent operations supported by the lower compilation levels",
            [](mlir::OpPassManager& pm, const IE::LowPrecisionTransformOptions& options) {
                IE::arch50xx::buildInitialLowPrecisionTransformationsPipeline(pm, options);
            });

    mlir::PassPipelineRegistration<OperationConversionOptions>(
            "operation-conversion",
            "[OPTIMIZATION] Operation Conversion pipeline is responsible for changing type of existing operations."
            "Main purpose is reducing subset of ops"
            "which using in our graph for improve pattern matching of next passes ",
            [](mlir::OpPassManager& pm, const OperationConversionOptions& options) {
                IE::arch50xx::buildOperationConversionPipeline(pm, options);
            });

    mlir::PassPipelineRegistration<IE::AttentionProcessingOptions>(
            "attention-processing",
            "[OPTIMIZATION] Attention processing transformations: fuse patterns into AttentionOp and apply "
            "attention decomposition strategies, including block-cache-Attention-to-FlashSDPA conversion on NPU50XX",
            [](mlir::OpPassManager& pm, const IE::AttentionProcessingOptions& options) {
                IE::arch50xx::buildAttentionProcessingPipeline(pm, options);
            });

    mlir::PassPipelineRegistration<LowPrecisionOptions>(
            "low-precision", "[OPTIMIZATION] Low precision transformations",
            [](mlir::OpPassManager& pm, const LowPrecisionOptions& options) {
                IE::arch50xx::buildLowPrecisionPipeline(pm, options);
            });

    mlir::PassPipelineRegistration<DynamicShapeTransformOptions>(
            "dynamic-shape-transformations", "[LEGALIZATION] Introduces operation to handle dynamic shapes",
            [](mlir::OpPassManager& pm, const DynamicShapeTransformOptions& options) {
                IE::buildDynamicShapeTransformationsPipeline(pm, options);
            });

    mlir::PassPipelineRegistration<IE::arch50xx::DefaultHWOptions>(
            "reference-sw-mode-ie", "IE dialect part of Reference SW pipeline",
            [](mlir::OpPassManager& pm, const IE::arch50xx::DefaultHWOptions& options) {
                IE::arch50xx::buildReferenceSWPipeline(pm, options);
            });
}
