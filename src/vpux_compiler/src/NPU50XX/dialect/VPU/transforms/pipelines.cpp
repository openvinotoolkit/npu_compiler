//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/NPU37XX/dialect/VPU/transforms/passes.hpp"
#include "vpux/compiler/NPU40XX/dialect/VPU/transforms/passes.hpp"
#include "vpux/compiler/NPU50XX/conversion.hpp"
#include "vpux/compiler/NPU50XX/dialect/VPU/transforms/passes.hpp"

#include "vpux/compiler/conversion.hpp"
#include "vpux/compiler/dialect/Shave/transforms/passes.hpp"
#include "vpux/compiler/dialect/VPU/transforms/passes.hpp"
#include "vpux/compiler/utils/rewriter.hpp"

#include <mlir/Pass/PassManager.h>
#include <mlir/Transforms/Passes.h>

using namespace vpux;

void vpux::VPU::arch50xx::buildIncrementalPipeline(mlir::OpPassManager& pm, const vpux::MCAndTilingOptionsBase& options,
                                                   Logger log, bool enableLegacyConvSplitOverIC) {
    if (options.enableVerticalFusion) {
        pm.addPass(VPU::createInsertIdentityPoolBetweenD2SAndConvPass(log));
    }

    // When RunMVNNormalizeOnDPU is enabled, force-decompose all NHWC MVN ops so that the
    // resulting MVN1NormalizeOp can be converted to NCE.MaxPool even when per-channel tiles
    // fit in CMX (which is the common case for K2-style models with large spatial MVN ops).
    const bool forceDecompose = options.enableRunMVNNormalizeOnDPU;
    pm.addPass(VPU::createDecomposeMVNPass(log, forceDecompose));
    if (options.enableRunMVNNormalizeOnDPU) {
        pm.addPass(VPU::createRunMVNNormalizeOnDPUPass(log));
    }
    pm.addPass(VPU::createMultiClusterStrategyAssignmentPass(options.enablePrefetching, options.opTilingCacheThreshold,
                                                             options.mcOptimizationScope,
                                                             options.enableTilingFullSearchSpace, log));
    if (options.enablePrintStatistics) {
        pm.addPass(VPU::createPrintNNCacheStatisticsPass(log, "multi-cluster-strategy-assignment"));
    }
    pm.addPass(VPU::createConvertNCEInterpolateToDWPass(log));

    pm.addPass(VPU::createManualStrategyUtilsPass(options.writeStrategyToJson, writeStrategyDefaultFileLocation,
                                                  options.readStrategyFromJson, readStrategyDefaultFileLocation,
                                                  options.dumpStrategyToLog, false, log));
    pm.addPass(VPU::createSplitGRUSequencePass(log));
    pm.addPass(VPU::createApplyTilingMVN1SumPass(options.enablePrefetching, log));
    pm.addPass(VPU::createTileLSTMSequencePass(log));
    pm.addPass(VPU::createSplitGatedDeltaNetPass(log));

    pm.addPass(VPU::createEnsureNCEOpsSizeRequirementsPass(/*enableOutputEnsurance=*/true,
                                                           /*enableDequantWeightEnsuranceBeforeStrategy=*/false,
                                                           /*skipConvOC=*/SkipOCMode::SKIP_LARGE_SPATIAL,
                                                           /*skipEltwiseOC=*/SkipOCMode::SKIP_LARGE_SPATIAL,
                                                           /*enableSplitChannelForDynamicDequantize=*/true,
                                                           /*enableICStrategyTable=*/false, log));
    pm.addPass(VPU::createOptimizeConcatPass(/*optimizeOnlyOuterConcat*/ true, log));

    auto tilingOpts = VPU::TilingOptions(options);
    tilingOpts.enableLegacyConvSplitOverIC = enableLegacyConvSplitOverIC;
    VPU::buildTilingPipeline(pm, tilingOpts, log);

    if (options.enableScfComputeOpsOutlining) {
        VPU::buildScfComputeOpsOutliningPipeline(
                pm, options.loopUnrollFactor, options.enableProfiling, options.enableCascadedUnrolling,
                options.enableBacktrackingBeyondResidualKernel, options.tailOverlapBacktrackMarginPercent,
                options.autoUnrollingMode, options.enableWeightsExtraction, log);
    }

    auto& nestedPm = options.enableScfComputeOpsOutlining ? pm.nest<mlir::ModuleOp>() : pm;

    // Re-run RunMVNNormalizeOnDPU after tiling and ScfComputeOpsOutlining.
    // Note: RunMVNNormalizeOnDPU is a FunctionPass; adding it to a ModuleOp-scoped nestedPm is
    // valid -- OpPassManager::addPass() implicitly nests it under func::FuncOp (standard MLIR behaviour).
    if (options.enableRunMVNNormalizeOnDPU) {
        nestedPm.addPass(VPU::createRunMVNNormalizeOnDPUPass(log));
    }

    if (options.enableBoundedTensorsToDynamicDimsMask) {
        nestedPm.addPass(VPU::createBoundedTensorsToDynamicDimsMaskPass(log));
    }

    nestedPm.addPass(VPU::createMakeOpsWithDistributedTensorPass(options.enableExplicitDistributionInfoAttr, log));

    nestedPm.addPass(VPU::createRelocateWeightTableForReusePass(log));
    nestedPm.addPass(VPU::createComputeInterpolateCoordinatesPass(options.enableExplicitDistributionInfoAttr, log));
    nestedPm.addPass(VPU::createRemoveOutputSparseToAvoidSuboptimalDPUWorkloadsPass(log));

    nestedPm.addPass(VPU::createMakeDistributedCopiesPass(log));
    nestedPm.addPass(VPU::createAdjustDistributedTensorAroundOpsPass(log));

    if (options.enableBoundedTensorsToDynamicDimsMask) {
        // restore dynamic tensor representation after MC tiling
        nestedPm.addPass(VPU::createDynamicDimsMaskToBoundedTensorsPass(log));
    }
}

//
// NCEWorkloadsPipeline
//
// Splits NCE operations onto DPU workloads and legalizes them. When SCF tiling is enabled the workloads are
// generated on the still-rolled loops and the loops are fully unrolled only after all workload legalization
// passes have run, so that every unrolled tile inherits an already correct workload.
//

void vpux::VPU::arch50xx::buildNCEWorkloadsPipeline(mlir::OpPassManager& pm, const VPU::NCEWorkloadsOptions& options,
                                                    Logger log) {
    if (options.enableSCFTiling) {
        pm.addPass(VPU::createWorkloadsForNCEOpsSCFPass(log));
    }

    pm.addPass(VPU::createSplitNCEOpsOntoWorkloadsPass(log));
    if (options.enablePrintStatistics) {
        pm.addPass(VPU::createPrintNNCacheStatisticsPass(log, "split-NCE-ops-onto-workloads"));
    }
    pm.addPass(VPU::createCorrectNCEWorkloadsPass(log));
    pm.addPass(VPU::createComputeNCEInputWorkloadsPass(log));
    pm.addPass(VPU::createShiftOutputWorkloadsForHaloPass(log));

    if (options.enableSCFTiling) {
        pm.addPass(VPU::createFullUnrollSCFLoopPass(log));
    }
}

//
// DefaultHWPipeline
//

void vpux::VPU::arch50xx::buildDefaultHWPipeline(mlir::OpPassManager& pm,
                                                 const VPU::arch50xx::DefaultHWOptions& options, Logger log) {
    const auto grc = getDefaultGreedyRewriteConfig();

    // Custom Kernel scratch and replication handling
    pm.addPass(Shave::createMaterializeScratchBuffersPass(log));
    pm.addPass(Shave::createHandleExternalKernelTilingRequirementsPass(log));

    if (options.enableConcatRepeatingBlockOutlining) {
        pm.addPass(VPU::createConcatRepeatingBlocksOutliningPass(
                options.concatRepeatingBlockOutliningSeqLength, options.concatRepeatingBlockOutliningSdpaMinSeqLength,
                options.concatRepeatingBlockOutliningSdpaHeadThreshold, log));
        pm.addPass(mlir::createCanonicalizerPass(grc));
    }

    pm.addPass(VPU::createConvertOpToDMAForPerformantExecutionPass(log));
    pm.addPass(VPU::createMoveConvertAroundViewLikeOpsPass(log));
    if (options.enableSoftmaxDecomposition) {
        pm.addPass(VPU::arch50xx::createDecomposeSoftmaxInSdpaPass(log));
    }
    pm.addPass(VPU::createAdjustForOptimizedLayersPass(log));
    pm.addPass(VPU::createConvertTileWithEltwiseToNCEPoolPass(log));
    pm.addPass(VPU::createDetectionOutputDecompositionPass(log));
    pm.addPass(VPU::createSplitRealDFTOpsPass(log));
    pm.addPass(VPU::createAdjustLSTMCellInputsPass(log));
    if (options.enableSEPtrsOperations || options.enableExperimentalSEPtrsOperations) {
        pm.addPass(VPU::createSplitSEOpsPass(log));
        pm.addPass(VPU::createLowerOpsToSENCEPass(log));
    }

    pm.addPass(VPU::createFuseConvertPass(log));

    // The only instance that applies the IC strategy table: its keys are computed from the IR at this point.
    pm.addPass(VPU::createEnsureNCEOpsSizeRequirementsPass(
            options.enableOutputEnsurance, options.enableDequantWeightEnsuranceBeforeStrategy,
            /*skipConvOC=*/SkipOCMode::SKIP_LARGE_SPATIAL,
            /*skipEltwiseOC=*/SkipOCMode::SKIP_ALL,
            /*enableSplitChannelForDynamicDequantize=*/true, options.enableICStrategyTable, log));
    pm.addPass(VPU::createOptimizeConcatPass(/*optimizeOnlyOuterConcat*/ true, log));

    if (options.enableWeightsSparsity) {
        VPU::buildWeightsSparsityPipeline(pm, VPU::WeightsSparsityOptions(options), log);
    }
    if (VPU::isActSparsityEnabled(options.enableActivationSparsity)) {
        VPU::buildActivationSparsityPipeline(pm, VPU::ActivationSparsityOptions(options), log);
        pm.addPass(VPU::createLowerSparsityOpsPass(/*fakeSparsify=*/false, log));
    }

    pm.addPass(VPU::arch50xx::createAutopadChannelsPass(log));
    pm.addPass(VPU::createAddExplicitPaddingBeforeNCEPermutePass(log));

    pm.addPass(VPU::createDetectInPlaceEltwisePass(log));

    pm.addPass(VPU::createCostModelAnalysisConstructPass(log));

    if (options.enableShaveCodeGen) {
        ShaveCodeGen::buildShaveCodeGenPipelineVPU(pm, log, options.enableShaveCodeGenTiling);
    }

    if (options.enableSMPipeline) {
        VPU::buildSMPipeline(pm, vpux::MCAndTilingOptionsBase(options), log);
    } else {
        VPU::arch50xx::buildIncrementalPipeline(pm, vpux::MCAndTilingOptionsBase(options), log,
                                                options.enableLegacyConvSplitOverIC);
    }

    auto& nestedPm = options.enableScfComputeOpsOutlining ? pm.nest<mlir::ModuleOp>() : pm;

    nestedPm.addPass(VPU::createAdjustMemorySpacePass(log));
    nestedPm.addPass(VPU::createOptimizeSharedInputCopyForConcatPass(log));
    nestedPm.addPass(VPU::createOptimizeConcatPass(/*optimizeOnlyOuterConcat*/ true, log));
    nestedPm.addPass(mlir::createCanonicalizerPass(grc));

    nestedPm.addPass(VPU::createCMXConcatPass(log));
    nestedPm.addPass(mlir::createCanonicalizerPass(grc));
    nestedPm.addPass(VPU::createMoveReflectPadToCMXPass(log));
    nestedPm.addPass(VPU::createMoveTensorOpsToCMXPass(log));

    VPU::arch50xx::buildNCEWorkloadsPipeline(nestedPm, VPU::NCEWorkloadsOptions(options), log);

    nestedPm.addPass(mlir::createCanonicalizerPass(grc));
    if (options.enableSCFTiling) {
        // Must run after the tensor.pad readers (MoveTensorOpsToCMX, WorkloadsForNCEOpsSCF) and
        // before bufferization.
        nestedPm.addPass(VPU::createConvertTensorPadToVPUPadPass(log));
    }
    nestedPm.addPass(createAdjustDynamicOpsBeforeBufferizationPass());
    nestedPm.addPass(VPU::createLegalizeDynamicShapeConcatForSWLayersPass(log));
    nestedPm.addPass(Shave::createExternalKernelMemSpaceAdjustmentPass(log));
    nestedPm.addPass(VPU::createAdjustMemorySpaceForSHVOpsPass(log));
    if (options.enableEntireMainContentOutlining) {
        nestedPm.addPass(VPU::createOutlineEntireMainContentPass(log));
    }
}

void vpux::VPU::arch50xx::registerVPUPipelines() {
    mlir::PassPipelineRegistration<VPU::arch50xx::DefaultHWOptions>(
            "default-hw-mode-vpu", "VPU dialect part of Default HW pipeline",
            [](mlir::OpPassManager& pm, const VPU::arch50xx::DefaultHWOptions& options) {
                VPU::arch50xx::buildDefaultHWPipeline(pm, options);
            });

    mlir::PassPipelineRegistration<vpux::arch40xx::MCAndTilingOptionsDevice>(
            "incremental-pipeline", "Apply Incremental Pipeline",
            [](mlir::OpPassManager& pm, const vpux::arch40xx::MCAndTilingOptionsDevice& options) {
                VPU::arch50xx::buildIncrementalPipeline(pm, vpux::MCAndTilingOptionsBase(options), Logger::global(),
                                                        /*enableLegacyConvSplitOverIC=*/false);
            });

    mlir::PassPipelineRegistration<vpux::arch40xx::MCAndTilingOptionsDevice>(
            "sm-pipeline", "Apply SM Pipeline",
            [](mlir::OpPassManager& pm, const vpux::arch40xx::MCAndTilingOptionsDevice& options) {
                VPU::buildSMPipeline(pm, vpux::MCAndTilingOptionsBase(options));
            });

    mlir::PassPipelineRegistration<VPU::NCEWorkloadsOptions>(
            "nce-workloads", "Split NCE operations onto DPU workloads and legalize them",
            [](mlir::OpPassManager& pm, const VPU::NCEWorkloadsOptions& options) {
                VPU::arch50xx::buildNCEWorkloadsPipeline(pm, options);
            });
}
