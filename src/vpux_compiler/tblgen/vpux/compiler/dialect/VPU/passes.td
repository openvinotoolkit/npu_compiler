//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifndef VPUX_COMPILER_DIALECT_VPU_PASSES
#define VPUX_COMPILER_DIALECT_VPU_PASSES

include "mlir/Pass/PassBase.td"

//
// InitResources
//

def InitResources : PassBase<"init-resources", "vpux::ModulePass"> {
    let summary = "Initializes compiler for VPU platforms";
    let description = [{
        AI-generated summary

        Initializes VPU resource configuration by reading compilation options and populating
        config::ResourcesOp, config::MemoryResourceOp, and config::ExecutorResourceOp attributes.
        Sets DPU count per tile, available memory sizes for each memory kind (CMX, DDR),
        and SHAVE actor count based on the target platform (NPU37XX, NPU40XX, etc.).
    }];

    let constructor = "vpux::VPU::createInitResourcesPass()";

    let options = [
        Option<
            "platformOpt", "platform",
            "std::string", "",
            "Target NPU platform"
        >,
        Option<
            "compilationModeOpt", "compilation-mode",
            "std::string", [{"DefaultHW"}],
            "[Optional] Set compilation mode as `ReferenceSW` or `DefaultHW`"
        >,
        Option<
            "revisionIDOpt", "revision-id",
            "int", "",
            "[Optional] Revision ID of the platform"
        >,
        Option<
            "numberOfDPUGroupsOpt", "num-of-dpu-groups",
            "int", "",
            "[Optional] Number of available DPU groups"
        >,
        Option<
            "numberOfDMAPortsOpt", "num-of-dma-ports",
            "int", "",
            "[Optional] Number of available DMA ports"
        >,
        Option<
            "availableCMXMemoryOpt", "available-cmx-memory",
            "int", "",
            "[Optional] Available CMX memory"
        >,
        Option<
            "allowCustomValues", "allow-custom-values",
            "bool", "",
            "[Optional] Allows keep predefined values in IR"
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// SetupPassTools
//

def SetupPassTools : PassBase<"setup-pass-tools", "vpux::ModulePass"> {
    let summary = "Sets up pass instrumentation tools";
    let description = [{
        Sets up pass instrumentation tools, such as pass disabling and
        pass usage observing.
    }];

    let constructor = "vpux::VPU::createSetupPassToolsPass()";

    let options = [
        Option<
            "disabledPassesOpt", "disabled-passes",
            "std::string", "",
            "Regex for disabling specific passes in the compiler pipeline"
        >,
        Option<
            "enableOutdatedPassDetectionOpt", "enable-outdated-pass-detection",
            "bool", "false",
            "Enable outdated pass detection"
        >,
        Option<
            "constantTracingOpt", "constant-tracing",
            "bool", "false",
            "Flag for enabling constant tracing in the compiler pipeline"
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "vpux::config::ConfigDialect"
    ];
}

//
// ReserveProfilingMem
//

def ReserveProfilingMem : PassBase<"reserve-profiling-mem", "vpux::ModulePass"> {
    let summary = "DMA, DPU and ActShave profiling memory reserving";

    let description = [{
        AI-generated summary

        Reserves CMX and DDR memory for DMA, DPU and ActShave task profiling buffers.
        Inserts config::MemoryResourceOp declarations to account for hardware profiling storage,
        ensuring profiling data collection does not conflict with inference workload memory allocation.
    }];

    let options = [
        Option<
            "enableDMAProfiling", "dma-profiling",
            "std::string", [{"false"}],
            "Enable DMA task profiling (true|static|false)"
        >
    ];

    let constructor = "vpux::VPU::createReserveProfilingMemPass()";
}

//
// Reserve memory for compressed DMA
//

def CompressDmaReserveMem : PassBase<"compress-dma-reserve-mem", "vpux::ModulePass"> {
    let summary = "Reserve memory for additional compressedDMA metadata";

    let description = [{
        AI-generated summary

        Reserve memory in CMX where additional metadata is stored for compressed DMAs handling activation spilling.
        In this memory Compressed DMA will store a LUT with actual compressed data size that is later to be used
        by decompress DMA.
    }];

    let constructor = "vpux::VPU::createCompressDmaReserveMemPass()";
}

//
// SWKernelDataPrefetchReserveMem
//

def SWKernelDataPrefetchReserveMem : PassBase<"sw-kernel-data-prefetch-reserve-mem", "vpux::ModulePass"> {
    let summary = "Reserve memory for SW Kernel data prefetching";

    let description = [{
        AI-generated summary

        SW Kernel reads extra few bytes of data for better performance.
        When input buffer is at the end of CMX, reading extra data would cause ACT SHAVE read violation.
        Now we reserve CMX for profiling and activation compression at the end of CMX.
        This pass checks the total reserved memory size and inserts a dummy section if necessary, to ensure
        the total reserved memory size is safe for SW Kernel data prefetching.

        This pass eliminates the risk of ACT SHAVE read violation, but model performance might be impacted.
        One case is described in E#122488, where DMA and DPU execution pipeline is impacted by the memory layout adjustment.
        This can be optimized in the future by CMX allocation improvement.
    }];

    let constructor = "vpux::VPU::createSWKernelDataPrefetchReserveMemPass()";
}

//
// SWKernelInstructionPrefetchReserveMemForDummyKernels
//

def SWKernelInstructionPrefetchReserveMemForDummyKernels : PassBase<"sw-kernel-instruction-prefetch-reserve-mem-for-dummy-kernels", "vpux::ModulePass"> {
    let summary = "Reserve I/O memory for dummy SW kernels used instruction prefetching";

    let description = [{
        Dummy SW kernel is used to mimic SW instruction prefetch feature.
        To build these tasks up some reserved memory is required as dummy I/O space.
    }];

    let constructor = "vpux::VPU::createSWKernelInstructionPrefetchReserveMemForDummyKernelsPass()";
}

//
// CMXStackFramesReserveMem
//

def CMXStackFramesReserveMem : PassBase<"cmx-stack-frames-reserve-mem", "vpux::ModulePass"> {
    let summary = "Reserve CMX memory for shave stack frames";

    let description = [{
        On NPU4+ platforms reserves CMX memory for two shave stack frames and 1KB of legacy FW scratch.
        Creates config::MemoryResourceOp declaration that reduces available CMX capacity, ensuring
        stack regions do not overlap with tensor data during inference execution.
    }];

    let constructor = "vpux::VPU::createCMXStackFramesReserveMemPass()";
}

//
// CMXAdditionalStackFramesReserveMem
//

def CMXAdditionalStackFramesReserveMem : PassBase<"cmx-additional-stack-frames-reserve-mem", "vpux::ModulePass"> {
    let summary = "Reserve CMX memory for additional shave stack frames";

    let description = [{
        On NPU4+ platforms shave stack frames and network metadata are in CMX as reserved ranges.
        In case of more than two shaves per tile more stack frames are needed. The first two stack frames are reserved at the beginning of CMX,
        while additional stack frames are reserved as a top-anchored range (at the end of CMX) to preserve the current CMX memory map.
        Reserved ranges for stack frames will get merged and reclaimed if shave stacks in DDR or no shave tasks present at all as part of E#179925.

        Creates config::MemoryResourceOp declaration that reduces available CMX capacity, ensuring
        stack regions do not overlap with tensor data during inference execution.
    }];

    let constructor = "vpux::VPU::createCMXAdditionalStackFramesReserveMemPass()";
}

//
// CMXMetadataReserveMem
//

def CMXMetadataReserveMem : PassBase<"cmx-metadata-reserve-mem", "vpux::ModulePass"> {
    let summary = "Reserve CMX memory for network metadata";

    let description = [{
        On NPU4+ platforms reserves CMX memory for network metadata.
        Creates config::MemoryResourceOp declaration that reduces available CMX capacity, ensuring
        metadata region does not overlap with tensor data during inference execution.
    }];

    let constructor = "vpux::VPU::createCMXMetadataReserveMemPass()";
}

//
// SCFVerticalFusion
//

def SCFVerticalFusion : PassBase<"scf-vertical-fusion", "vpux::FunctionPass"> {
    let summary = "Apply VF to operations and convert it to scf representation";

    let description = [{
        Wraps tiling-capable operations and their fusible producers into scf.for loops
        that implement vertical fusion.

        Operations are visited in reverse program order. Each unfused operation that
        carries a tiling strategy seeds a vertical-fusion group. The backward cone of
        fusible producers is collected, and the nested candidate groups are enumerated by
        shrinking from the input side, evaluating candidate splits for each size.

        Two merge configurations are supported:
        - GREEDY: prioritizes merging by accepting the first (largest) valid candidate
          found while shrinking from the input side, then stops. No cost or scenario
          check is applied.
        - COST_BASED: evaluates split options across dimensions with the cost model and
          keeps only candidates the cost model finds profitable relative to the unfused
          operations. The objective is the VPUNN performance model, or the DMA-byte power
          proxy when the module is configured as power optimized. The fusion boundary is then chosen by
          bottom-up growth: starting from the smallest valid group nearest the anchor,
          the group is extended toward
          the inputs only while the fused cost of the enlarged group does not exceed the
          previous group's fused cost plus the standalone cost of the added operations (a
          pairwise marginal check), and growth stops at the first non-profitable boundary.
          Operations left outside are picked up by a later anchor. This mirrors the
          incremental pairwise merge of the non-scf path and avoids over-merging.

        For the operations selected for fusion the number of tiles is computed so the
        group meets memory requirements when fused.
    }];

    let constructor = "vpux::VPU::createSCFVerticalFusionPass()";

    let options = [
        Option<
            "vfMergeConfiguration", "vf-merge-configuration",
            "vpux::VFMergeConfiguration", "",
            "Merge VF configuration",
            [{::llvm::cl::values(
                clEnumValN(vpux::VFMergeConfiguration::COST_BASED, "COST_BASED", "Merge decision based on cost function"),
                clEnumValN(vpux::VFMergeConfiguration::GREEDY, "GREEDY", "Merging is prioretized")
            )}]
        >,

        Option<
            "enableDynamicDimAlignment", "enable-dynamic-dim-alignment",
            "bool", "false",
            "Align dynamic dimensions during tiling to make it easier to merge strided DMAs into batched DMAs"
        >
    ];
}

//
// SCFMulticlustering
//

def SCFMulticlustering : PassBase<"scf-multiclustering", "vpux::FunctionPass"> {
    let summary = "Wrap ops with multicluster strategy into an scf.forall loop.";

    let description = [{
        All ops with a multicluster strategy attached will be wrapped into an scf.forall
        loop which describes how its inputs/outputs are sliced and distributed per cluster.
        For each op with a `multiClusterStrategy` attribute, the pass attempts to fuse
        it and its producers. If fusion succeeds, they share the same scf.forall loop (avoiding spills).
        Otherwise, the op is wrapped in its own multiclustering loop.

        Additional transformations:
        - when the pattern `scf.for { tensor.pad -> scf.forall {} }` is found, the tensor.pad
          is moved inside the scf.forall loop to be closer to the consumer operation.
    }];

    let constructor = "vpux::VPU::createSCFMulticlusteringPass()";
}

//
// OutputPipelineTiling
//

def OutputPipelineTiling : PassBase<"output-pipeline-tiling", "vpux::FunctionPass"> {
    let summary = "Increase the number of tiles so that sub-tiles can be executed in parallel";

    let description = [{
        AI-generated summary

        Originally, tiling pipeline created tiles for a conv based operation to fit below operands on CMX with PIPELINING tiling mode:
        1) Activation of current tile
        2) Weights of current tile
        3) Result of current tile
        4) Activation or weights of next tile for prefetching

        As a result, DPU computation of next tile has to wait for previous tile's output spilling
        when there's no enough CMX memory size left for the next tile's result.

        Output pipelining is introduced to optimize such case by creating more and smaller tiles
        to fit all operands of 2 sub-tiles on CMX at the same time.
        This allows for better overlap between the cost of DMA data transmission and DPU computation.
    }];

    let constructor = "vpux::VPU::createOutputPipelineTilingPass()";

    let options = [
        Option<
            "tilingMode", "tiling-mode",
            "std::string", "",
            "[Optional] Set tiling mode as `ISOLATED` or `PREFETCH`"
        >
    ];
}

//
// Cost model analysis construct
//

def CostModelAnalysisConstruct : PassBase<"cost-model-analysis-construct", "vpux::ModulePass"> {
    let summary = "This pass constructs a vpunn cost model instance and preserve it in an analysis";

    let description = [{
        AI-generated summary

        The pass constructs a VPUNN cost model and preserves it in the AnalysisManager.
        Two analyses are created if not already cached:
        - CostModelAnalysis: provides access to the raw VPUNN cost model instance.
        - LayerCostModelAnalysis: provides a higher-level layer cost model built on top of VPUNN.
        These instances exist until the AnalysisManager is cleared
        or the cost model analysis is cleared explicitly by pass `CostModelAnalysisDestroy`.
    }];

    let constructor = "vpux::VPU::createCostModelAnalysisConstructPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// Cost model analysis destroy
//

def CostModelAnalysisDestroy : PassBase<"cost-model-analysis-destroy", "vpux::ModulePass"> {
    let summary = "This pass destroys a vpunn cost model instance if it exists";

    let description = [{
        AI-generated summary

        The pass invalidates the cached cost model analyses if they exist.
        Two analyses are targeted:
        - CostModelAnalysis: the raw VPUNN cost model instance.
        - LayerCostModelAnalysis: the higher-level layer cost model.
        After invalidation, subsequent passes that need cost estimation must
        reconstruct the analyses via CostModelAnalysisConstruct.
    }];

    let constructor = "vpux::VPU::createCostModelAnalysisDestroyPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// NN Cache Statistics
//
def PrintNNCacheStatistics : PassBase<"print-nn-cache-statistics", "vpux::ModulePass"> {
    let summary = "This pass prints nn cache statistics log";

    let description = [{
        AI-generated summary

        Since the cost model is a singleton, passA can mutate the cache state observed by passB.
        This pass logs the current VPUNN cache hit counter (`preloaded` count) for the
        immediately preceding pass, allowing cache-effectiveness tracking across the pipeline.
    }];

    let constructor = "vpux::VPU::createPrintNNCacheStatisticsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// Multi-cluster strategy assignment
//

def MultiClusterStrategyAssignment : PassBase<"multi-cluster-strategy-assignment", "vpux::FunctionPass"> {
    let summary = "Assign optimal multi-cluster strategies using greedy cost model analysis and subgraph optimization";

    let description = [{
        AI-generated summary

        Determines optimal multi-cluster execution strategies for operations using VPUNN
        cost model analysis. Assigns ISOLATED or PREFETCH tiling mode per operation.
        Performs subgraph-level optimization and caches tiling results for performance.
        Skips pure HostCompile functions and requires 2+ clusters.
    }];

    let constructor = "vpux::VPU::createMultiClusterStrategyAssignmentPass()";

    let options = [
        Option<
            "tilingMode", "tiling-mode",
            "std::string", [{"PREFETCH"}],
            "[Optional] Set tiling mode as `ISOLATED` or `PREFETCH`. `PREFETCH` is set by default"
        >,
        Option<
            "mcOptimizationScope", "mc-optimization-scope",
            "std::string", [{"subgraph"}],
            "[Optional] Set optimization scope as `local`, `subgraph` or `global`. `subgraph` is set by default"
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// Make individual ops with distributed tensor for input and or output
//

def MakeOpsWithDistributedTensor : PassBase<"make-ops-with-distributed-tensor", "vpux::FunctionPass"> {
    let summary = "This pass creates vpu operations that should be executed across multiple clusters";

    let description = [{
        AI-generated summary

        This pass materializes multi-cluster compilation by converting operations with a
        `multiClusterStrategy` attribute into their distributed-tensor equivalents.

        For each ClusteredOpInterface operation with an assigned strategy, the pass:
        1. Computes DistributedTensorType for each output result via `getDistributedTypeForOpResult`,
           using SiblingOpsAnalysis to align distributions with sibling consumers.
        2. Computes DistributedTensorType for each input operand via `getDistributedTypeForOpOperand`.
        3. Replaces the types of the original operations with their DistributedTensor variants.

        After conversion, the `multiClusterStrategy` attribute is removed from each processed op.
        The pass handles both DPU and ACT SHAVE operations.
    }];

    let constructor = "vpux::VPU::createMakeOpsWithDistributedTensorPass()";

    let options = [
        Option<
            "enableExplicitDistributionInfoAttr", "enable-explicit-distributed-attr",
            "bool", "false",
            "Flag to enable generating explicit DistributionInfoAttr for Distributed data type."
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// Create DMAs from/to distributed tensors
//

def MakeDistributedCopies : PassBase<"make-distributed-copies", "vpux::FunctionPass"> {
    let summary = "";

    let description = [{
        AI-generated summary

        Lowers VPU.UnrolledTypeOp placeholders into concrete VPU.CopyOp operations for
        distributed multi-tile data movement:
        - UnrolledTypeToCopyConversion: replaces each UnrolledTypeOp with a VPU.CopyOp
          (or eliminates it when both sides are non-distributed)
        - OptimizeShapeCastDistributedCopies: when a VPU.ShapeCastOp sits between two
          UnrolledTypeOps with OVERLAPPED distributions, inserts copy pairs so that
          redundant copies cancel out after canonicalization
    }];

    let constructor = "vpux::VPU::createMakeDistributedCopiesPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// AdjustDistributedTensorAroundOps
//

def AdjustDistributedTensorAroundOps : PassBase<"adjust-distributed-tensor-around-ops", "vpux::FunctionPass"> {
    let summary = "This pass adjusts distributed tensor type for ops that should be executed across multiple clusters";

    let description = [{
        This pass will adjust the activation distributed tensor type for ops that should be executed across multiple clusters,
        so that the copy op chains can be optimized in further passes.
        For subgraph:
           Op0-> Overlapped type0 -> Copy0(CMX2DDR) -> Copy1(DDR2CMX) -> Overlapped type1 -> Op1
        When type0's compute shape is equal to type1's memory shape
    }];

    let constructor = "vpux::VPU::createAdjustDistributedTensorAroundOpsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// Reorder IR to archive more efficient order for scheduler
//

def EfficientIROrder : PassBase<"efficient-ir-order", "vpux::FunctionPass"> {
    let summary = "Change the IR order to execute operation more efficiently";

    let description = [{
        Reorders operations in the IR to minimize live tensor memory by scheduling operations
        that free memory before those that allocate. Uses a topological sort heuristic that
        prioritizes operations consuming tensors with the fewest remaining users, reducing
        peak CMX memory pressure.

        When moving an NCE op with a DequantizeOp producer for its second input (typically weights),
        move the DequantizeOp closer to the NCE op, if possible. Thus we can avoid spilling from
        needing to keep the dequantized buffer in CMX for a long time, until the NCE op is ready to
        execute.
    }];

    let constructor = "vpux::VPU::createEfficientIROrderPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "enableReorderConcatBranches", "enable-reorder-concat-branches",
            "bool", "true",
            "Flag to enable reorder concat branches"
        >
    ];
}

//
// Wrap operations in VerticalFusionOp
//

def WrapVerticalFusionRegion : PassBase<"wrap-in-vertical-fusion", "vpux::FunctionPass"> {
    let summary = "This pass wraps vpu operations that might be tiled in order to implement VF";

    let description = [{
        AI-generated summary

        Wrap operations to VerticalFusion block which match criterias
        - Operation has activation tiling (activation doesn't fit in CMX)
        - NCE operations don't have strides larger than 1
        - Even if NCE operation doesn't have activation tiling, but its kernel is 1x1,
        it also might be wrapped because there is no additional computation cost of it
    }];

    let constructor = "vpux::VPU::createWrapVerticalFusionRegionPass()";

    let options = [
        Option<
            "workloadManagementModeOpt", "workload-management-mode",
            "vpux::WorkloadManagementMode", "",
            "Setting which controls mode of WLM",
            [{::llvm::cl::values(
                clEnumValN(vpux::WorkloadManagementMode::PWLM_V0_1_PAGES, "PWLM_V0_1_PAGES", "PWLM with split into subgraphs (pages)"),
                clEnumValN(vpux::WorkloadManagementMode::FWLM_V1_PAGES, "FWLM_V1_PAGES", "Full WLM with split into pages")
            )}]
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// Move view like operations to VF
//

def MoveViewOpsToVF : PassBase<"move-view-ops-to-vf", "vpux::FunctionPass"> {
    let summary = "Move view like operations to VF subgraphs";

    let description = [{
        Move view like operations to nearest VF subgraphs,
        which allows to build larger ones on the next step.
    }];

    let constructor = "vpux::VPU::createMoveViewOpsToVerticalFusionPass()";

    let options = [
        Option<
            "workloadManagementModeOpt", "workload-management-mode",
            "vpux::WorkloadManagementMode", "",
            "Setting which controls mode of WLM",
            [{::llvm::cl::values(
                clEnumValN(vpux::WorkloadManagementMode::PWLM_V0_1_PAGES, "PWLM_V0_1_PAGES", "PWLM with split into subgraphs (pages)"),
                clEnumValN(vpux::WorkloadManagementMode::FWLM_V1_PAGES, "FWLM_V1_PAGES", "Full WLM with split into pages")
            )}]
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// Pattern-Based VF
//

def PatternBasedVF : PassBase<"pattern-based-vf", "vpux::FunctionPass"> {
    let summary = "Apply pattern-based VF merging before generic merging";

    let description = [{
        Applies pattern-based vertical fusion before generic VF merging in FWLM modes.
        The pass recognizes and merges the following operation chains:
        1. SDPA: Convolution -> Eltwise -> SoftMax -> Convolution
        2. SDPA: Convolution -> SoftMax -> {Convolution, Reduce -> Convolution} -> Eltwise
        3. SDPA: MatMul -> Eltwise -> SoftMax -> MatMul
        4. Dynamic dequantization: optional MemPermute -> DynamicDequantize -> Convolution
        5. Dynamic-dequant convolution branches followed by an input-channel accumulation Eltwise chain
        DynamicDequantize -> Convolution merges require SplitOverKernel dequantization and align Conv to SplitOverKernel.
        With one configured tile, the base chain also accepts dequantization and Conv when neither has a
        multi-cluster strategy, preserving the existing tiling without adding a SplitOverKernel strategy.
        After SOH-to-SOK alignment, the search starts with the multidimensional channel limit and retries
        with the standard channel limit only on failure, retaining the per-cluster cap.
        Multidimensional merges cap channel tiling at the floor of
        output channels divided by the configured cluster count and the pipeline-tiling minimum channel size.
        This bound applies to both aligned and already-SplitOverKernel convolutions during both tiling searches,
        including channel refinement after spatial adjustment, to limit repeated activation reads.
        Rejected merges preserve the original Conv strategy and tiling.
        Accumulation patterns provide reserved-memory accounting and support DPU/SHAVE double buffering.
        Accumulation merges require a scheduler implementing the pipelined scheduling interface.
        Their channel search is capped by output channels divided by the configured cluster count and
        the output operation's minimum efficient channel size from updateTilingSizeForOpAlignment.
        Rejected accumulation merges fall back to separate branches.
        For slab accounting and calculator-backed patterns, pipelining validates per-operation working sets
        and double buffering validates distinct step buffers against full CMX, including reserved memory.
        Ordinary VF pipelining retains the 95% CMX limit
        Matching chains are merged first so that the generic VF algorithm processes the resulting regions.
    }];

    let constructor = "vpux::VPU::createPatternBasedVFPass()";

    let options = [
        Option<
            "workloadManagementModeOpt", "workload-management-mode",
            "vpux::WorkloadManagementMode", "",
            "Setting which controls mode of WLM",
            [{::llvm::cl::values(
                clEnumValN(vpux::WorkloadManagementMode::PWLM_V0_1_PAGES, "PWLM_V0_1_PAGES", "PWLM with split into subgraphs (pages)"),
                clEnumValN(vpux::WorkloadManagementMode::FWLM_V1_PAGES, "FWLM_V1_PAGES", "Full WLM with split into pages")
            )}]
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// Build VF Subgraph
//

def MergeVfSubgraphs : PassBase<"merge-vertical-fusion-subgraphs", "vpux::FunctionPass"> {
    let summary = "Build subgraph from VF single regions";

    let description = [{
        AI-generated summary

        Merge VF blocks and add operations to them recalculating tiling information
        and halo regions in following cases:
        - All operations have compatible tensor types (distributed and not distributed)
        - Region which is supposed to be added doesn't have any other users except current region or
        all its users point to current region too. In newest versions the merging process is not skipped for other operands.
        - All operations in new region after merging fit in CMX when they are tiled for VF. In case they don't, number of tiles
        increases.
        - Required CMX memory by constant weights shouldn't exceed the threshold to avoid spilling.

        There are two versions of the VF merging implementation, referred to as v1 and v2. The differences in VF pipelining between
        these versions are as follows:
        - v1 only enables pipelining for the pattern NCE -> SW -> NCE.
        - v2 supports generic pipelining for any subgraph that includes both DPU and ActShave executor

        v2 selects the tiling of a merged subgraph through merge tiling policies, tried in order:
        - Reduction: the current VF ends with an operation which declares reduction dims through
          VerticalFusionOpInterface::getReductionDims, and its first operand is produced exclusively
          by the previous VF through pure view ops. The merged VF is tiled over the reduction dim,
          optionally combined with a non-reduction dim. The search starts from the producer tiling on the
          linked dim, so no reduction split is made when the merged subgraph fits without it.
          The multi-cluster strategy of the producer is aligned to the reduction operation.
          The merge is accepted by the regular cost comparison. Partial results of a split reduction stay
          in CMX: their size is reserved in scheduling validation, and the output write is counted only
          for the last tile of each output slice.
        - ConvPostEltwise: pinned NCE convolution followed by an eltwise keeps the convolution tiling.
        - General: searches the allowed dims of the merged subgraph.

            VF { Producer }  [R, C]                         VF { Producer
                  |                                               |
            VF { view ops                ======>                view ops
                 ReductionOp }  [1, C]                          ReductionOp }  tilingStrategy[R] = nR
    }];

    let constructor = "vpux::VPU::createMergeVfSubgraphsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "enableVerticalFusionPipelining", "enable-vertical-fusion-pipelining",
            "bool", "false",
            "Flag to enable vertical fusion pipelining"
        >,

        Option<
            "tilingMode", "tiling-mode",
            "std::string", [{"PREFETCH"}],
            "[Optional] Set tiling mode as `ISOLATED` or `PREFETCH`. `PREFETCH` is set by default"
        >,

        Option<
            "workloadManagementModeOpt", "workload-management-mode",
            "vpux::WorkloadManagementMode", "",
            "Setting which controls mode of WLM",
            [{::llvm::cl::values(
                clEnumValN(vpux::WorkloadManagementMode::PWLM_V0_1_PAGES, "PWLM_V0_1_PAGES", "PWLM with split into subgraphs (pages)"),
                clEnumValN(vpux::WorkloadManagementMode::FWLM_V1_PAGES, "FWLM_V1_PAGES", "Full WLM with split into pages")
            )}]
        >
    ];
}


//
// VF outlining
//

def VerticalFusionOutlining : PassBase<"vertical-fusion-outlining", "vpux::ModulePass"> {
    let summary = "Apply outlining on graph with vertical fusion regions as separator";

    let description = [{
        Apply outlining on graph with vertical fusion regions as the point where we separate the graph.
        Flag options control the outlining process based on thresholds.
        Keep eligible producers with their consumers to enable DDR transfer optimization across outlining boundaries.
        Views over function arguments are duplicated into each consumer function when every view value has at most
        one compute consumer; a view value read by several compute operations stays shared so its data is loaded
        from DDR only once.
        The following function:

        func.func @main (%arg) {
            %0 = Op0(%arg)
            %1 = VFOp(%0)
            %2 = Op1(%1)
            return %2
        }

        Will be outlined into:

        func.func @main_vf1 (%arg) {
            %0 = Op0(%arg)
            return %0
        }
        func.func @main_vf2 (%arg) {
            %0 = VFOp(%arg)
            return %0
        }
        func.func @main_vf3 (%arg) {
            %0 = Op1(%arg)
            return %0
        }
        func.func @main (%arg) {
            %0 = call @main_vf1(%arg)
            %1 = call @main_vf2(%0)
            %2 = call @main_vf3(%1)
            return %2
        }
    }];

    let constructor = "vpux::VPU::createVerticalFusionOutliningPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "verticalFusionTileThreshold", "vf-outlining-tile-threshold",
            "int", "",
            "Tiling threshold for outlining vertical fusion regions"
        >,
        Option<
            "numInstanceThreshold", "vf-outlining-instance-threshold",
            "int", "",
            "Threshold for number of instances to perform outlining"
        >
    ];
}

//
// VF Tiling
//

def VfTiling : PassBase<"vertical-fusion-tiling", "vpux::FunctionPass"> {
    let summary = "Apply tiling on VF subgraph";

    let description = [{
        AI-generated summary

        Tiles and unwraps VPU.VerticalFusionOp regions into sequences of individually tiled
        operations that fit within CMX memory constraints. Computes tile dimensions along
        spatial axes so each fused subgraph executes in CMX-sized chunks, then replaces the
        VerticalFusionOp wrapper with the tiled operation sequence.

        The steps which depend on the kind of tiling are implemented by a strategy selected per VF:
        DefaultVFTilingStrategy tiles the VF outputs and joins the tiles with Concat;
        ReductionVFTilingStrategy is selected when the tiling strategy splits a reduction dim of the output operation.

        When the tiling strategy splits a reduction dim of the output operation
        (VerticalFusionOpInterface::getReductionDims), tiles divide the reduced operand instead of the output.
        Tiles of one output slice are emitted consecutively, and each tile receives the result of the previous
        tile through VerticalFusionOpInterface::setReductionAccumulator. The last result of each output slice
        replaces the VF result; distinct output slices are joined with Concat.

            tile 0: Slice -> Producer -> views -> ReductionOp(slice 0)          = acc0
            tile 1: Slice -> Producer -> views -> ReductionOp(slice 1, acc0)    = acc1
            ...
            result = acc(n-1)
    }];

    let constructor = "vpux::VPU::createVfTilingPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "enableVerticalFusionPipelining", "enable-vertical-fusion-pipelining",
            "bool", "false",
            "Flag to enable vertical fusion pipelining"
        >,
        Option<
            "enableVFScheduleTrace", "enable-vf-schedule-trace",
            "bool", "false",
            "Flag to enable vertical fusion schedule tracing"
        >,
        Option<
            "workloadManagementModeOpt", "workload-management-mode",
            "vpux::WorkloadManagementMode", "",
            "Setting which controls mode of WLM",
            [{::llvm::cl::values(
                clEnumValN(vpux::WorkloadManagementMode::PWLM_V0_1_PAGES, "PWLM_V0_1_PAGES", "PWLM with split into subgraphs (pages)"),
                clEnumValN(vpux::WorkloadManagementMode::FWLM_V1_PAGES, "FWLM_V1_PAGES", "Full WLM with split into pages")
            )}]
        >
    ];
}

//
// Unroll unused VerticalFusionOp
//

def UnrollUnusedVerticalFusionRegion : PassBase<"unroll-unused-vertical-fusion", "vpux::FunctionPass"> {
    let summary = "Unroll single VF blocks";

    let description = [{
        AI-generated summary

        Removes vertical fusion regions that contain only a single operation or that did not
        benefit from fusion. Extracts the operations from the VPU.VerticalFusion region body
        back into the parent block and erases the empty region wrapper.
    }];

    let constructor = "vpux::VPU::createUnrollUnusedVerticalFusionRegionPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// Manual strategy utils
//

def ManualStrategyUtils : PassBase<"manual-strategy-utils", "vpux::FunctionPass"> {
    let summary = "Utils for reading or writing a json strategy";

    let description = [{
        AI-generated summary

        Utility for serializing, deserializing, and overriding compilation strategies
        (multi-cluster, tiling, vertical fusion) as JSON. Supports:
        - Writing current strategies to a JSON file for analysis/debugging
        - Reading strategies from a JSON file to manually override assignments
        - Dumping strategies to log for inspection (dump-to-log mode)
        - Updating output pipelining strategies after tile count changes
        - Storing vertical fusion (VF) tiling strategies to preserve info after unrolling
        Thread-safe for parallel compilation via shared mutexes on file I/O. A model ID
        hash prevents race conditions when multiple models compile concurrently.
    }];

    let constructor = "vpux::VPU::createManualStrategyUtilsPass()";

    let options = [
        Option<
            "writeStrategyToJSON", "write-strategy-to-json",
            "bool", "false",
            "Flag to enable writing strategy to file"
        >,
        Option<
            "writeStrategyFileLocation", "write-strategy-file-location",
            "std::string", [{"strategy_out.json"}],
            "Location/path to write strategy file"
        >,
        Option<
            "readStrategyFromJSON", "read-strategy-from-json",
            "bool", "false",
            "Flag to enable reading strategy from file"
        >,
        Option<
            "readStrategyFileLocation", "read-strategy-file-location",
            "std::string", [{"strategy_in.json"}],
            "Location/path to read strategy file"
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// SplitNCEOpsOntoWorkloads
//

def SplitNCEOpsOntoWorkloads : PassBase<"split-NCE-ops-onto-workloads", "vpux::FunctionPass"> {
    let summary = "Partition NCE operations into cost-optimized DPU workloads respecting hardware constraints";

    let description = [{
        AI-generated summary

        Decomposes NCE operations into DPU workloads. Uses VPUNN LayersPreSplit API
        when supported by the operation type, falling back to generic heuristic splitting
        otherwise. Validates that per-cluster workload count does not exceed barrier variant
        slot limits; reverts to heuristic mode if exceeded. Assigns the total VPUNN cost as
        a DPUCost attribute on each NCE operation.

        Note: This pass skips NCE operations inside scf.forall, scf.for bodies. Those are handled
        by WorkloadsForNCEOpsSCF (create-workloads-for-nce-ops-scf).
    }];

    let constructor = "vpux::VPU::createSplitNCEOpsOntoWorkloadsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// WorkloadsForNCEOpsSCF
//

def WorkloadsForNCEOpsSCF : PassBase<"create-workloads-for-nce-ops-scf", "vpux::FunctionPass"> {
    let summary = "Create DPU workloads for NCE operations inside SCF loops";

    let description = [{
        Handles NCE operations that reside inside scf.forall, scf.for loop bodies (i.e., ops
        that have not been unrolled by full-unroll-scf-loop). For ops with static output
        shapes, applies the same compute/correct/back-infer/materialize pipeline as the
        non-SCF pass. For ops with dynamic (bounded) output shapes, computes workloads
        from the bounded shape and materializes either a single bounded-shape descriptor
        set or runtime selection logic over dynamic dimensions (for example, scf.if-based
        equality checks, with special handling for dynamic channels).
    }];

    let constructor = "vpux::VPU::createWorkloadsForNCEOpsSCFPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::arith::ArithDialect",
        "mlir::scf::SCFDialect",
        "mlir::tensor::TensorDialect"
    ];
}

//
// CorrectNCEWorkloads
//

def CorrectNCEWorkloads : PassBase<"correct-NCE-workloads", "vpux::FunctionPass"> {
    let summary = "Correct NCE workloads if they do not fit requirements";

    let description = [{
        The pass adjusts workload size for NCEDepthConvolution, NCEMaxPool and NCEAveragePool,
        as well as for NCE operations that produce sparse activations.

        NCEDepthConvolutionOp, NCEMaxPoolOp and NCEAveragePoolOp require the number of channels to be of the supported channel values for the platform.
        If the number of channels does not match, workload is split.

        NCE operations with sparse outputs must have all variants with the same number of channels. Additionally, if the NCE op shares a
        consumer with another NCE op (directly or indirectly), the number of channels of their variants must be aligned.
    }];

    let constructor = "vpux::VPU::createCorrectNCEWorkloadsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// CreateNewWeightTablesData
//

def CreateNewWeightTablesData : PassBase<"create-new-weight-tables-data", "vpux::FunctionPass"> {
    let summary = "Correct new weight tables data with known workloads information";
    let description = [{
        This pass updates dedicated operations for table creation, used by NCE operations with the new weight table format.
        It creates the zero-point table data or data-pointer table data. Appends it to attribute of ZeroPointTableOp or DataPointerTableOp
        operation. Following steps are done:
        - Extracting workload channel counts from NCE operation
        - Getting sliced quantization parameters (zero-points and scales) that match the NCE operation's output channels
        - Generating zero-point table or data-pointer table data with correct workload sizes
        - Updating distributed types and memory shapes, to ensure proper alignment (32-byte for zero-point and 256-byte for data-pointer tables)
        - Updating CopyOp operations which have ZeroPointTableOp or DataPointerTableOp as input

        To see more, read Zero-point table and Data-pointer table documentation in npu_compiler_hld.md
    }];

    let constructor = "vpux::VPU::createCreateNewWeightTablesDataPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// Strategy manager pass
//

def StrategyManagerImpl : PassBase<"strategy-manager", "vpux::FunctionPass"> {
    let summary = "Assignment and optimization multi-cluster strategies to operations";

    let description = [{
        Pass consists of two parts:
        1. Assignment of multicluster strategies and tiling strategies to each operation based on vpunn cost of each strategy.
        2. Optimization/adjustment of strategies based on one of common optimization algorithm.
    }];

    let constructor = "vpux::VPU::createStrategyManagerImplPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "tilingMode", "tiling-mode",
            "std::string", [{"PREFETCH"}],
            "[Optional] Set tiling mode as `ISOLATED` or `PREFETCH`. `PREFETCH` is set by default"
        >
    ];
}

//
// ResolveEltwiseWithZTiledWorkloads
//

def ResolveEltwiseWithZTiledWorkloads : PassBase<"resolve-eltwise-with-z-tiled-workloads", "vpux::FunctionPass"> {
    let summary = "Resolves Eltwise operations which have workloads tiled over Z";

    let description = [{
        Hardware Eltwise does not support variants tiled over the Z dimension. If such cases are encountered,
        these operations are split into separate Eltwise operations, each containing the workloads that cover
        a different subset of channels.

        For example, if the original Eltwise contains the following workloads:
            1. offset = [0, 0,  0, 0], sizes = [1, 64, 8, 16], cluster_id = 0
            2. offset = [0, 64, 0, 0], sizes = [1, 64, 8, 16], cluster_id = 0
            3. offset = [0, 0,  8, 0], sizes = [1, 64, 8, 16], cluster_id = 1
            4. offset = [0, 64, 8, 0], sizes = [1, 64, 8, 16], cluster_id = 1
        Two Eltwise operations will be created, the first one containing workloads 1 and 3, the other one
        workloads 2 and 4, with their channel offsets reset to zero. The correct subset of channels is
        sliced individually for each new Eltwise operation.

        In case the inputs are distributed types in CMX, manual copy operations that spill them to DDR are
        introduced, in order to avoid Slice operations that work with these types. These Slice operations
        would get lowered to copies where both the input and output are distributed types; such scenarios
        are not fully supported (E#78676).

        The outputs of the smaller Eltwise operations get copied to DDR in order to avoid accuracy degradation
        that takes place when the outputs are concatenated in CMX.
    }];

    let constructor = "vpux::VPU::createResolveEltwiseWithZTiledWorkloadsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// ShiftOutputWorkloadsForHalo
//

def ShiftOutputWorkloadsForHalo : PassBase<"shift-dpu-workloads-start", "vpux::FunctionPass"> {
    let summary = "Adjust output workload start for each dpu task according to halo information";

    let description = [{
        For arch 40XX, output workload start offsets are computed relative to the full tensor. The start offsets need to be
        adjusted to reflect position in the cluster that computes the current section of output.

        In addition to that, in case of output Distributed OVERLAPPED, this pass will take care to shift the offsets to
        make space for any halo that needs to be put at the beginning of any dimension.
    }];

    let constructor = "vpux::VPU::createShiftOutputWorkloadsForHaloPass()";
    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// AdjustMemorySpace
//

def AdjustMemorySpace : PassBase<"adjust-memory-space", "vpux::FunctionPass"> {
    let summary = "Adjusts the tensor location for VPU-driven operations";

    let description = [{
        The pass adjusts the location of tensors that are used by hardware-driven operations

        Currently, it surrounds VPU-driven nodes with Copy operations to specify that all the data
        that they consume/produce must reside in CMX
    }];

    let constructor = "vpux::VPU::createAdjustMemorySpacePass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// AdjustMemorySpaceForSHVOps
//

def AdjustMemorySpaceForSHVOps : PassBase<"adjust-memory-space-for-shv-ops", "vpux::FunctionPass"> {
    let summary = "Adjusts the memory space for SHAVE operations";

    let description = [{
        The pass adjusts the memory space for SHAVE operations, by placing their tensors in either CMX or DDR.

        It identifies all operations that are known to be lowered to SHAVE and attempts to place all of the
        operands and results in CMX. In case not all tensors fit, the pass selects the ones which will
        maximize the CMX utilization. For example, if the operand is small and the result is large, the result
        is chosen to be placed in CMX.

        Copies are introduced to move the operands to CMX or to move the results back to DDR.
    }];

    let constructor = "vpux::VPU::createAdjustMemorySpaceForSHVOpsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// OptimizeSharedInputCopyForConcat
//

def OptimizeSharedInputCopyForConcat : PassBase<"optimize-shared-input-copy-for-concat", "vpux::FunctionPass"> {
    let summary = "Optimize duplicated input copy for concat";

    let constructor = "vpux::VPU::createOptimizeSharedInputCopyForConcatPass()";

    let description = [{
        Convert pattern:
        ```
                                  / Concat -> Slice - Copy(DDR2CMX)
            Copy(CMX2DDR) -> Concat
                                  \ Concat -> Slice - Copy(DDR2CMX)
        ```
        as
        ```
                                  / Slice -> Copy(DDR2CMX) -> CMXConcat
            Copy(CMX2DDR) -> Concat
                                  \ Slice ->  Copy(DDR2CMX) -> CMXConcat
        ```
        The original subgraph will try to copy to DDR multi times, and after this converion,
        the CMX2DDR copy will be reduced to only once.
    }];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}



//
// CMXConcat
//

def CMXConcat : PassBase<"cmx-concat", "vpux::FunctionPass"> {
    let summary = "Move Concat operations from DDR to NNCMX";

    let constructor = "vpux::VPU::createCMXConcatPass()";

    let description = [{
        AI-generated summary

        Moves Concat operations from DDR to NNCMX when the following conditions are met:
        - Concat must be single-axis and not 5D.
        - Input/output dimensions must not exceed VPU_DIMENSION_LIMIT.
        - Input pattern: each concat input must come from an NCE op followed by a Copy,
          or be a block argument / constant. NCEPermuteOp inputs are excluded.
        - Output pattern: concat users must be Slice (DPU-supported split) or Copy
          followed by an NCE op.
        - For distributed (multi-cluster) types, input and output distribution attributes
          must be compatible (same mode, num_clusters, per-cluster shapes/offsets).
        - Combined input and output buffers must fit in available CMX memory.
        When output pattern validation fails but input buffers alone fit in CMX, an
        input-only CMX concat is performed as a fallback.
    }];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// SplitGRUSequence
//

def SplitGRUSequence : PassBase<"split-gru-sequence", "vpux::FunctionPass"> {
    let summary = "Split GRUSequence into GRUSequenceFirstPart and GRUSequenceLastPart";

    let description = [{
        The pass can split GRUSequence into two parts to fit into CMX when tiling strategy can't be generated.
    }];

    let constructor = "vpux::VPU::createSplitGRUSequencePass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// DetectInPlaceEltwise
//

def DetectInPlaceEltwise : PassBase<"detect-in-place-eltwise", "vpux::FunctionPass"> {
    let summary = "Convert Eltwise operation to read and write to the same buffer in memory";

    let description = [{
        AI-generated summary

        Marks NCEEltwiseOp eligible for inplace execution when the operation does NOT fit in CMX,
        so the result is written into one of the input buffers in DDR. The pass skips operations
        that use sprLUT (which adds a dummy DPU task that would corrupt the input). Each input
        candidate must be single-use, must not be a block argument, and must have a type compatible
        with the output (checked via isCompatibleForInplaceOp). The first qualifying input is
        selected and the isInplace attribute is set.
    }];

    let constructor = "vpux::VPU::createDetectInPlaceEltwisePass()";
}


//=================================================================================
// Sparsity
//=================================================================================

//
// WrapOpsInSparsifyDesparsifyPairs
//

def WrapOpsInSparsifyDesparsifyPairs : PassBase<"wrap-ops-in-sparsify-pairs", "vpux::FunctionPass"> {
    let summary = "Wrap operations in pairs of Sparsify-Desparsify";

    let description = [{
        Wraps operations in pairs of Sparsify-Desparify ops. The sparsity profile
        will determine which operations will be wrapped:
        - profile S0: add SparsifyOp for each input and Sparsify-Desparsify chain for output
        - profile S1: add Sparsify-Desparsify chain both for inputs and output
    }];

    let constructor = "vpux::VPU::createWrapOpsInSparsifyDesparsifyPairsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "enableActivationSparsityMode", "enable-activation-sparsity-mode",
            "std::string", [{"false"}],
            "Activation sparsity enablement mode (auto, true or false)"
        >,
        Option<
            "sparsityProfile", "sparsity-profile",
            "std::string", [{""}],
            "Flag to choose sparsity profile"
        >
    ];
}

//
// FuseReduceMinMaxToDpu
//
//

def FuseReduceMinMaxToDpu : PassBase<"fuse-reduce-minmax-to-dpu", "vpux::FunctionPass"> {
    let summary = "Fuse reduce min and max operations into DPU operations.";

    let description = [{
    The DPU can calculate a few output statistics of min and max in parallel to normal output.
    It supports min/max across channel dimension, generating an XY tensor, or across the whole output, generating a single value.
    NOTE: The pass does not currently support fusing the whole tensor reduce scenario.
    So we can fuse patterns like this:

    NCEOp ->  ReduceMin/MaxOp
          \-> ReduceMin/MaxOp

              to:

    NCEOp -> normal nce output
          -> min/max output
          -> min/max output

    Patterns like above could be fused, if the reduce axes are compatible with DPU capabilities.
    }];

    let constructor = "vpux::VPU::createFuseReduceMinMaxToDpuPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

}

//
// FuseSparsityOps
//

def FuseSparsityOps : PassBase<"fuse-sparsity-ops", "vpux::FunctionPass"> {
    let summary = "Eliminate redundant Sparsify/Desparsify conversions by fusing with compatible operations";

    let description = [{
        AI-generated summary

        Removes redundant sparsity conversion operations by fusing Sparsify/Desparsify
        with compatible sparse-aware producers and consumers. In desparsify-fusion mode,
        replaces Desparsify->SparseCompatibleConsumer patterns with direct sparse output.
        In sparsify-fusion mode, removes Sparsify operations when the producer supports
        sparse outputs. This avoids the overhead of materializing dense intermediates between
        sparse-aware operations.
    }];

    let constructor = "vpux::VPU::createFuseSparsityOpsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "fuseSparsify", "fuse-sparsify",
            "bool", "false",
            "Flag to choose inputs or output will be handled"
        >
    ];
}

//
// OptimizeSparsifyDesparsifyPairs
//

def OptimizeSparsifyDesparsifyPairs : PassBase<"optimize-sparsify-desparsify-pairs", "vpux::FunctionPass"> {
    let summary = "Eliminate Desparsify->Sparsify pair sequences and unwrap sparsity converters around Concat";

    let description = [{
        AI-generated summary

        Removes unnecessary Desparsify->Sparsify pair sequences and simplifies sparsity
        wrappers around Concat operations per the configured activation sparsity profile
        (S0, S1, AUTO). S0/AUTO profiles require all Desparsify consumers to be Sparsify
        ops; S1 profile allows mixed-mode consumers.
    }];

    let constructor = "vpux::VPU::createOptimizeSparsifyDesparsifyPairsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "actSparsityProfile", "act-sparsity-profile",
            "std::string", [{""}],
            "Flag to choose activation sparsity profile"
        >
    ];
}

//
// OptimizeSparsityOps
//

def OptimizeSparsityOps : PassBase<"optimize-sparsity-ops", "vpux::FunctionPass"> {
    let summary = "Optimize additional sparsity patterns";

    let description = [{
        AI-generated summary

        Optimizes sparsity operations that cannot be handled during WrapOpsInSparsifyDesparsifyPairs
        because they depend on output sparsity fusion having already been applied.

        Three rewrite patterns are applied:
        - RemoveExtraSparsifyOp: For non-S1 profiles, removes SparsifyOp operations that have a
           single use, replacing the sparse output with the dense input directly.
        - RemoveDuplicatedSparsifyOps: When an NCEEltwiseOp has two separate SparsifyOp inputs
           that originate from the same dense value, one duplicate SparsifyOp is eliminated.
        - RemoveExtraDesparsifyOp: When a DesparsifyOp is the sole user of a SparseOpInterface
           producer, the producer is changed to produce dense output directly and the DesparsifyOp
           is removed.
    }];

    let constructor = "vpux::VPU::createOptimizeSparsityOpsPass(vpux::VPU::symbolizeEnum<VPU::ActivationSparsityProfile>)";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "sparsityProfile", "sparsity-profile",
            "std::string", [{""}],
            "Flag to choose sparsity profile"
        >
    ];
}

//
// LowerSparsityOps
//

def LowerSparsityOps : PassBase<"lower-sparsity-ops", "vpux::FunctionPass"> {
    let summary = "Convert Sparsify/Desparsify ops to Eltwise or GroupSparseBufferOp";

    let constructor = "vpux::VPU::createLowerSparsityOpsPass()";

    let description = [{
        Converts Sparsify operations to Convolutions and Desparsify operations to Eltwise ops.

        In case the `fakeSparsity` flag is set to true, Sparsify operations are instead converted to a
        GroupSparseTensor operation whose sparsity map contains only values of 1. This lets the data be
        interpreted as a sparse one without actually removing the sparse values.
    }];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "fakeSparsify", "fake-sparsify",
            "bool", "false",
            "Flag to choose method of VPU.Sparsify lowering"
        >
    ];
}

//
// SparsifyWeights
//

def SparsifyWeights : PassBase<"sparsify-weights", "vpux::FunctionPass"> {
    let summary = "Sparsify weights for NCE ops";

    let description = [{
        AI-generated summary

        Converts dense weight constants into sparse representation by analyzing zero-value
        density. Generates sparsity maps and compressed data for weights that exceed a
        configurable sparsity threshold, enabling the DPU to skip zero-weight MAC operations
        and reduce DDR-to-CMX transfer bandwidth.
    }];

    let constructor = "vpux::VPU::createSparsifyWeightsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

}

//
// RecomputeSparsityPtrs
//

def RecomputeSparsityPtrs : PassBase<"recompute-sparsity-ptrs", "vpux::FunctionPass"> {
    let summary = "Recomputes sparsity pointers";

    let description = [{
        AI-generated summary

        Patches sparsity pointer columns in weights table constants for NCE operations
        with sparse weights. Computes the sparsity pointer step from the sparsity map
        shape (IC x KY x KX in bits, converted to bytes) and writes sequential pointer
        offsets into the weights table. Caches recomputed tables keyed by (step,
        weightsTableConstOp) to avoid redundant work.
    }];

    let constructor = "vpux::VPU::createRecomputeSparsityPtrsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

}

//
// AddSparsityMapToSparseActivations
//

def AddSparsityMapToSparseActivations : PassBase<"add-sparsity-map-to-sparse-activations", "vpux::FunctionPass"> {
    let summary = "Update type of result for operations which produce SparseTensor type.";

    let description = [{
        Pass updates output type of operations which produce sparsified output. It adds sparsity_map to output tensor type.
        Then it propagates type to all users until sparse data consumer is reached.
    }];

    let constructor = "vpux::VPU::createAddSparsityMapToSparseActivationsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// SplitSEOps
//

def SplitSEOps : PassBase<"split-se-ops", "vpux::FunctionPass"> {
    let summary = "Split compatible SE operations for better performance";

    let description = [{
        AI-generated summary

        Finds operations that can be executed on hardware using the Storage Element pointers
        feature and splits them if they have benefits for performance.

        The pass is only active when SE pointers operations are enabled in the module configuration.

        Supported operations and their splitting criteria:
        - SplitInterpolate (VPU.InterpolateOp):
           - The NCEInterpolate size is larger than the CMX size;
           - Both scale factors on H and W are larger than 4.
           Splits the interpolate into two sequential operations, each handling one spatial axis.
        - SplitRoll (VPU.RollOp):
           - The roll operation with SE table does not fit into CMX;
           - The roll operates on two spatial dimensions simultaneously (both H and W shifts are non-zero).
           Splits into two sequential single-axis roll operations (first W, then H).
    }];

    let constructor = "vpux::VPU::createSplitSEOpsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// LowerOpsToSENCE
//

def LowerOpsToSENCE : PassBase<"lower-ops-to-se-nce", "vpux::FunctionPass"> {
    let summary = "Converts compatible operations to SE NCE operations";

    let description = [{
        AI-generated summary

        Lowers operations that can leverage the Storage Element pointers (SEP) hardware
        feature into VPU.NCE equivalents. Each operation is checked via SEOpInterface for
        layout, channel alignment, and batch compatibility before conversion.

        Supported operations:
        - Interpolate -> VPU.NCE.Interpolate
          * NEAREST mode: axes H/W, all coord modes (except ALIGN_CORNERS), integer scale
          * LINEAR/LINEAR_ONNX mode: axes H/W, ASYMMETRIC/PYTORCH_HALF_PIXEL/HALF_PIXEL,
            integer scale [1-11] (or [1-5] for even scale with HALF_PIXEL variants)
        - TransposedConvolution -> VPU.NCE.Convolution (with upsampled input via SEP)
        - Dilated GroupConvolution -> VPU.NCE.DepthConvolution (gated by experimental
          SEP flag; dilation handled via SE table)
        - Pad -> VPU.NCE.DepthConvolution (padding represented as SE pointers)
        - Roll -> VPU.NCE.DepthConvolution (circular shift via SE table)
    }];

    let constructor = "vpux::VPU::createLowerOpsToSENCEPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}


//
// ConvertNCEInterpolateToDW
//

def ConvertNCEInterpolateToDW : PassBase<"convert-nce-interpolate-to-dw", "vpux::FunctionPass"> {
    let summary = "Converts SEP NCE.Interpolate into NCE.DepthConvolution with SEP input";

    let description = [{
        In certain configurations, running a DPU interpolate op on DW.Conv instead of Conv brings
        performance benefits. This pass makes the decision to switch from VPU.NCE.Interpolate (Conv)
        to VPU.NCE.DepthConvolution with SEP input when it is beneficial to do so.

        The pass takes into consideration the multiclustering strategy when deciding how to run the
        interpolate. As such it is placed after MC strategy is known, but before tiling, as some
        tiling might be needed to make workload channels supported for SEP DW.Conv. Experiments show
        that it could still be better performance-wise with the added tiling in some cases.
    }];

    let constructor = "vpux::VPU::createConvertNCEInterpolateToDWPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// FuseNCEInterpolateConsumers
//

def FuseNCEInterpolateConsumers : PassBase<"fuse-nce-interpolate-consumers", "vpux::FunctionPass"> {
    let summary = "Fuses NCE.Interpolate into consumer NCE.Convolution";

    let description = [{
        Fuses NCE.Interpolate with consumer NCE.Convolution.

        NCE.Interpolate with mode "nearest" is lowered to a dummy NCE.Convolution with
        SE table that upsamples tensor.

        We can simply pass the SE table to this consumer and avoid the dummy convolution.
    }];

    let constructor = "vpux::VPU::createFuseNCEInterpolateConsumersPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//=================================================================================
// Tiling
//=================================================================================

//
// Tiling Strategy Assignment
//

def TilingStrategyAssignment : PassBase<"tiling-strategy-assignment", "vpux::FunctionPass"> {
    let summary = "Assign tiling strategy for layers applicable";

    let description = [{
        The pass assigns tiling strategy for layers whose memory requirements exceed the capacity available.
        The pass only assigns strategy and do not perform any tiling actions, and if tiling strategy is set by
        ManualStrategyUtilsPass, it will not be processed by this pass.

        Isolated tiling: split each single layer in isolation, with no smarter heuristics such as
                         "allow running in parallel" or "allow continious computation in tiles" or any else.
        Prefetch tiling: tries to run tiles in parallel, and 'prefetch' means that the next tile could be loaded
                         in advance when the current tile is computing.

        The pass does not use any cost model to optimize the entire layer's processing time.
    }];

    let constructor = "vpux::VPU::createTilingStrategyAssignmentPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "vpux::VPUIP::VPUIPDialect"
    ];

    let options = [
        Option<
            "tilingMode", "tiling-mode",
            "std::string", [{"PREFETCH"}],
            "[Optional] Set tiling mode as `ISOLATED` or `PREFETCH`"
        >,
        Option<
            "enableVpunnCostForTiling", "enable-vpunn-cost-for-tiling",
            "bool", "false",
            "Use VPUNN cost model to determine tiling strategy, with this flag the pass will be utilizing tiling strategy selected based on least DMA+DPU cost"
        >,
        Option<
            "enableShaveDDRAccessOptimization", "enable-shave-ddr-access-optimization",
            "std::string", [{"true"}],
            "SHAVE DDR access optimization option (true, false or auto)"
        >,
        Option<
            "enableDynamicDimAlignment", "enable-dynamic-dim-alignment",
            "bool", "false",
            "Align dynamic dimensions during tiling to make it easier to merge strided DMAs into batched DMAs"
        >,
        Option<
            "enableTilingFullSearchSpace", "enable-tiling-full-search-space",
            "bool", "false",
            "Enable full search space for tiling"
        >
    ];
}

//
// Apply Tiling
//

def ApplyTiling : PassBase<"apply-tiling", "vpux::FunctionPass"> {
    let summary = "Apply tiling on layers with assigned tiling strategy";

    let description = [{
        AI-generated summary

        Materializes tiling decisions by splitting operations with computed tile schemes into
        explicit VPU.Slice and VPU.Concat sequences. For each operation with an attached tiling
        strategy, generates per-tile sliced inputs, creates tiled operation instances, and
        concatenates partial results, transforming logical tiles into concrete IR operations.
        All VF-tagged operations remove standalone tiling loop IDs while preserving VF IDs
        and tile coordinates, even without a tiling strategy.
        For non-VF operations, a strategy producing at least MIN_TILING_LOOP_OPS tiles
        gets a new tiling loop ID and clears existing tile coordinates. Smaller strategies keep
        the existing loop ID or allocate one if absent.
        General tiling preserves coordinates on different axes and combines indices on the same axis.
        Siblings in retained groups use the same nested indexing on axes split again by general tiling,
        including SCF-tiled siblings. SCF-only groups keep their coordinates unchanged.
        Operations without a tiling strategy otherwise keep their loop metadata unchanged.
    }];

    let constructor = "vpux::VPU::createApplyTilingPass()";

    let options = [
        Option<
            "enableSCFTiling", "enable-scf-tiling",
            "bool", "false",
            "Flag to enable tiling with scf dialect"
        >,
        Option<
            "enableDynamicDimAlignment", "enable-dynamic-dim-alignment",
            "bool", "false",
            "Align dynamic dimensions during tiling to make it easier to merge strided DMAs into batched DMAs"
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// DetectionOutput decomposition
//

def DetectionOutputDecomposition : PassBase<"detection-output-decomposition", "vpux::FunctionPass"> {
    let summary = "Replace DetectionOutput operation with a subgraph of smaller operations";

    let description = [{
        Replace DetectionOutput operation
        ┌─────────┐   ┌────────────────┐  ┌──────────┐
        │BoxLogits│   │ClassPredictions│  │PriorBoxes│
        └────┬────┘   └───────┬────────┘  └─────┬────┘
             │                │                 │
             │         ┌──────┴────────┐        │
             └─────────┤DetectionOutput├────────┘
                       └───────────────┘

        with a subgraph (Reshapes and MemPermutes are ommited)
        ┌─────────┐  ┌──────────┐        ┌────────────────┐
        │BoxLogits│  │PriorBoxes│        │ClassPredictions│
        └───────┬─┘  └─┬────────┘        └───────┬────────┘
                │      │                         │
        ┌───────┴──────┴───────────┐  ┌──────────┴────────┐
        │DetectionOutputDecodeBoxes│  │DetectionOutputSort│
        └───────────────────────┬──┘  └──┬───┬───┬────────┘
                                │        │   │   │
                                │        │   │   │
                             ┌──┴────────┴───┴───┴───┐
                             │DetectionOutputNmsCaffe│
                             └─────────┬─┬─┬─────────┘
                                       │ │ │
                          ┌────────────┴─┴─┴────────────┐
                          │DetectionOutputCollectResults│
                          └─────────────────────────────┘
    }];

    let constructor = "vpux::VPU::createDetectionOutputDecompositionPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

def AdjustLSTMCellInputs : PassBase<"adjust-lstmcell-inputs", "vpux::FunctionPass"> {
    let summary = "Reorder and reshape the weights for LSTMCell";

    let description = [{
        To satisfy the software kernel constraints necessary for performance,
        this pass reorders the weights of LSTMCell as follows:

        weights - 4D tensor of shape [1, 4, hidden_size, input_size] and layout
        NWHC.
        recurrenceWeights - 4D tensor of shape [1, 4, hidden_size, hidden_size]
        and layout NWHC.
        biases - 4D tensor of shape [1, 1, 4, hidden_size] and layout NCWH.
    }];

    let constructor = "vpux::VPU::createAdjustLSTMCellInputsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// Tile LSTMSequence
//

def TileLSTMSequence : PassBase<"tile-lstm-sequence", "vpux::FunctionPass"> {
    let summary = "Tile the LSTMSequenceOp sequentially";

    let description = [{
        AI-generated summary

        Tiles VPU.LSTMSequence operations along the sequence length dimension to reduce
        per-step memory requirements. Splits the input sequence into individual time steps,
        creating separate LSTM cell operations for each step with proper hidden and cell
        state forwarding between consecutive tiles.
    }];

    let constructor = "vpux::VPU::createTileLSTMSequencePass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// SplitGatedDeltaNet
//

def SplitGatedDeltaNet : PassBase<"split-gated-delta-net", "vpux::FunctionPass"> {
    let summary = "Split large GatedDeltaNet over sequence to fit CMX";

    let description = [{
        Splits a GatedDeltaNet over the sequence dimension into a chain of smaller GatedDeltaNet ops (each threading
        its output_state into the next op's recurrent_state) plus a Concat over the sequence, so a block that does not
        fit CMX becomes a chain of blocks that do. The chunk size is CMX-fit-driven: the fewest splits (largest chunk)
        that fit, accounting for the multi-cluster (SplitOverHeight) tiling, so it adapts to CMX, cluster count and
        platform. The Gated Delta Rule recurrence is exact under this split.
    }];

    let constructor = "vpux::VPU::createSplitGatedDeltaNetPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}


//
// ComputeInterpolateCoordinates
//

def ComputeInterpolateCoordinates : PassBase<"compute-interpolate-coordinates", "vpux::FunctionPass"> {
    let summary = "Compute interpolate coordinates and lambdas for the innermost axis.";

    let description = [{
        The interpolate coordinates and lambdas coefficients are computed at
        compile time to improve performance and simplify the kernel.

        This computation is only done for the innermost axis because this is
        where the kernel's main loop operates and where the most complexity
        lies. Without this pass, the kernel would need to calculate these
        constants multiple times to avoid excessive stack usage. Calculating
        these constants for other axes would make the multi-cluster and
        multi-shave tiling more restrictive.

        This pass has to run after the Interpolate operation is tiled to fit
        into CMX.
        Additionally, the interpolate operation must ensure that the constants
        calculated by this pass will also fit into CMX.

        The coordinates are byte offsets in the tiled input. The lambdas
        contain two interleaved values for each coordinate.

    }];

    let options = [
        Option<
            "enableExplicitDistributionInfoAttr", "enable-explicit-distributed-attr",
            "bool", "false",
            "Flag to enable generating explicit DistributionInfoAttr for Distributed data type."
        >
    ];

    let constructor = "vpux::VPU::createComputeInterpolateCoordinatesPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// RelocateWeightTableForReuse
//

def RelocateWeightTableForReuse : PassBase<"relocate-weight-table-for-reuse", "vpux::FunctionPass"> {
    let summary = "Relocate weight table constant for reuse.";

    let description = [{
        Relocates the weight table constant so that per-cluster (or per-tile)
        offsets start from zero, enabling the constant to be reused across tiles.

        Three flows are handled:

        1. Multicluster (DistributedTensor / UnrolledTypeOp):
           The weight table is distributed in SEGMENTED mode. Each cluster's
           slice is re-indexed so its first entry is 0.
           Example — tensor<1152x1x1x4xsi32>, 4 clusters:
             Before: 0, 256, 512, ..., 294400, 294656
             After:  0, 256, ..., 73472,  0, 256, ..., 73472,
                     0, 256, ..., 73472,  0, 256, ..., 73472

        2. SCF forall (even split):
           The weight table is sliced inside an scf.forall loop, each iteration
           handling one cluster tile. The per-iteration offsets are the raw
           induction variable values (lb, lb+step, lb+2*step, ...).

        3. SCF forall (uneven / balanced split):
           Produced by the balanced multiclustering fallback in
           MulticlusterTilingSCFAlgorithm when cluster tiles are not equal.
           Two equivalent IR forms are recognized:
             a) Scaled-IV form (IV increments by smallTile):
                realOff = iv + minui(divui(iv, smallTile), numLarge) * delta
             b) Index-IV form (IV is the cluster index):
                realOff = iv * smallTile + minui(iv, numLarge) * delta
           The pass detects the arith chain (divui or muli entry, followed by
           minui / muli / addi) in the forall body and derives the correct
           per-iteration offsets from smallTile, delta, and numLarge.

        For nested scf.for (outer tiling) + scf.forall (inner clustering)
        flows, the per-tile offsets from the outer loop are combined with the
        per-cluster offsets from the inner forall.

        The pass is a no-op for operations that use the new weight-table
        format (useNewWeightTableFormat returns true).
    }];

    let constructor = "vpux::VPU::createRelocateWeightTableForReusePass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// CorrectStorageElementTableSeSizeForSEPDWConv
//

def CorrectStorageElementTableSeSizeForSEPDWConv : PassBase<"correct-storage-element-table-sesize-for-sep-dwconv", "vpux::FunctionPass"> {
    let summary = "Correct sesize attribute for VPU.StorageElementTable which is used as input for NCE DWConv";

    let description = [{
        For SEP DWConv, input has sparse tensor type with default seSize 16. While there is HW limitation which requires the workload offset start_z equals to 0,
        which means there should be only one workload per cluster.
        Through TilingStrategyAssignmentPass, the op is guaranteed to have only one workload per cluster, but every cluster may have different worload size on Z
        For exmaple,
        With numClusters = 2, seSize=16, SOK multi cluster strategy
        1. Original input Shape [1, 64, 8, 8], the updated seSize should be [32, 32]
            CL0: Workload [1, 32, 8, 8], seSize = 32
            CL1: Workload [1, 32, 8, 8], seSize = 32
        2. Original input Shape [1, 96, 8, 8], the updated seSize should be [64, 32]
            CL0: Workload [1, 64, 8, 8], seSize = 64
            CL1: Workload [1, 32, 8, 8], seSize = 32

    }];


    let constructor = "vpux::VPU::createCorrectStorageElementTableSeSizeForSEPDWConvPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// EnsureNCEOpsSizeRequirements
//

// Shared ::llvm::cl::values block for all SkipOCMode options.
defvar SkipOCModeValues = [{::llvm::cl::values(
    clEnumValN(vpux::SkipOCMode::SKIP_NONE, "SKIP_NONE", "Always enforce OC limit"),
    clEnumValN(vpux::SkipOCMode::SKIP_LARGE_SPATIAL, "SKIP_LARGE_SPATIAL", "Skip OC check when H or W > 4"),
    clEnumValN(vpux::SkipOCMode::SKIP_ALL, "SKIP_ALL", "Always skip OC check")
)}];

def EnsureNCEOpsSizeRequirements : PassBase<"ensure-nce-ops-size-requirements", "vpux::FunctionPass"> {
    let summary = "Ensure hw operations meet size requirements";

    let description = [{
        AI-generated summary

        Ensures NCE operations meet hardware dimension limits (VPU_DIMENSION_LIMIT = 8192
        per dimension) by tiling oversized operations. Includes two rewrite patterns:
        - EnsureConvICRequirements: splits NCEConvolutionOp input channels exceeding the
          limit, respecting weights alignment, optional Concat-Slice alignment and
          DynamicDequantize alignment.
        - EnsureNCEOpSizeRequirements: tiles output dimensions that exceed the limit,
          iterating through the tile dimension order.
        For SplitOverKernel strategies with more than 2 clusters, the channel dimension
        threshold is extended to VPU_DIMENSION_LIMIT * numClusters. Per-channel ops
        (DepthConv, MaxPool, AvgPool) skip channel-dimension checks to benefit vertical
        fusion. Concat-Slice alignment is preserved by computing the LCM of the per-input
        concat-axis size and the NCE channel alignment.
        The output channel (OC) check for NCEConvolutionOp and NCEEltwiseOp can be
        independently controlled via skip-conv-oc and skip-eltwise-oc options.
        Output-channel tiles materialized by this pass share a tiling loop identity and carry
        per-tile coordinates so later tiling can retain one scheduling region.
        Existing tiling and VF identities are preserved. ApplyTiling later applies its
        tile-count-based grouping policy independently of which pass created the tiles.
        Split-channel rewriting for DynamicDequantize weight chains can be enabled
        with enable-split-channel-for-dynamic-dequantize for platforms that support
        DynamicDequantize convolution vertical-fusion patterns.
        With enable-ic-strategy-table, convolutions whose descriptor matches an entry of the
        precomputed IC strategy table are split over IC into the chunk count of that entry, instead
        of the pipelining-aware heuristic split. An entry that cannot be applied leaves the default
        IC split, with a warning. The resulting convolutions carry `ptc_ic_tiling` (the chunk count on
        each chunk, 1 for an entry that keeps the convolution unsplit) so that later IC splitting does not
        re-split them.

        For MatMuls that can be split over kernels split is deferred until strategy is
        assigned. This is to allow SOK for MatMuls.
    }];

    let constructor = "vpux::VPU::createEnsureNCEOpsSizeRequirementsPass()";

    let options = [
        Option<
            "enableOutputEnsurance", "enable-output-ensurance",
            "bool", "true",
            "Flag to enable output size ensurance"
        >,
        Option<
            "enableDequantWeightEnsuranceBeforeStrategy", "enable-dequant-weight-ensurance-before-strategy",
            "bool", "false",
            "Skip ops where the weights are dequantized via an explicit operation before strategy is assigned"
        >,
        Option<
            "skipConvOC", "skip-conv-oc",
            "vpux::SkipOCMode", "vpux::SkipOCMode::SKIP_NONE",
            "Mode to skip checking the output channel of NCEConvolutionOp.",
            SkipOCModeValues
        >,
        Option<
            "skipEltwiseOC", "skip-eltwise-oc",
            "vpux::SkipOCMode", "vpux::SkipOCMode::SKIP_NONE",
            "Mode to skip checking the output channel of NCEEltwiseOp.",
            SkipOCModeValues
        >,
        Option<
            "enableSplitChannelForDynamicDequantize", "enable-split-channel-for-dynamic-dequantize",
            "bool", "false",
            "Enable split-channel rewriting for DynamicDequantize weight chains"
        >,
        Option<
            "enableICStrategyTable", "enable-ic-strategy-table",
            "bool", "false",
            "Apply IC chunk counts from the precomputed IC strategy table to matching convolutions"
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// ConvolutionSplitOverInputChannel
//

def ConvolutionSplitOverInputChannel : PassBase<"convolution-split-over-input-channel", "vpux::FunctionPass"> {
    let summary = "Split convolution over input channel to avoid 2D tiling";

    let description = [{
        AI-generated summary

        This pass applies an `NCEConvolutionSplitOverInputChannel` rewrite pattern on `VPU.NCE.Convolution`
        operations that have a 2D tiling strategy (tiles on both output-channel and height/width dimensions).

        The pattern is skipped when:
        - The operation has quantized inputs, weights, or outputs
        - The operation has sparse inputs or weights
        - The operation carries `ptc_ic_tiling`: its IC split is pinned by the IC strategy table
          in EnsureNCEOpsSizeRequirements
        - The operation has only a 1D tiling strategy
        - The operation already supports pipelining with the current strategy
        - A profitability check fails: the DMA reload overhead of 2D tiling must exceed
          the round-trip cost of writing and reading intermediate partial sums

        When profitable, the pass splits the convolution input and weights along the input-channel
        dimension into aligned tiles using `splitNCEConvolutionOverIC`. The resulting sub-convolutions
        are accumulated via `VPU.NCE.Eltwise` (Add) operations. Multi-cluster strategies (SplitOverKernel,
        SplitOverHeight) and 1D tiling strategies are assigned to each new operation.
    }];

    let constructor = "vpux::VPU::createConvolutionSplitOverInputChannelPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// FuseConvertPass
//

def FuseConvertPass : PassBase<"fuse-convert", "vpux::FunctionPass"> {
    let summary = "Fuses VPU.Convert into a neighbouring operation";

    let description = [{
        Fuses VPU.ConvertOp into a preceding VPU.DepthToSpaceOp when the configuration is
        supported (BLOCKS_FIRST mode, blockSize 2, 16 input channels, F16-to-F32 conversion).
        Sets the dstElemType attribute on DepthToSpaceOp and removes the standalone ConvertOp.

        Removes an F32-to-F16 VPU.ConvertOp found on the scales path of a VPU.GroupQuantCorrectionOp
        by walking back through view-like ops. GroupQuantCorrection accepts F32 scales directly, so the
        conversion is redundant: the view-like chain is replayed in F32 and the F32 scales are fed
        directly, avoiding a software Convert on the large scales tensor.
    }];

    let constructor = "vpux::VPU::createFuseConvertPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// ConvertDepthToSpaceToNCEConvolutionPass
//

def ConvertDepthToSpaceToNCEConvolutionPass : PassBase<"convert-depth-to-space-to-nce-convolution", "vpux::FunctionPass"> {
    let summary = "Rewrites supported VPU.DepthToSpace ops into passthrough VPU.NCE.Convolution";

    let description = [{
        Rewrites legal VPU.DepthToSpace ops into a passthrough VPU.NCE.Convolution that uses
        ODU DepthToSpace mode for the final layout transformation.
        Supported cases:
        - only VPU.DepthToSpace ops accepted by the pass legality checks
        - no padded channels on the input or output tensors
        - blockSize equal to 2 or 4
        - input/output layout is NHWC
        - input element type is F16 or quantized
        The produced VPU.NCE.Convolution does not perform actual convolution. The pass configures the NCE
        op as a passthrough and enables ODU D2S so that hardware performs the same data
        rearrangement as the original DepthToSpace op.
    }];

    let constructor = "vpux::VPU::createConvertDepthToSpaceToNCEConvolutionPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// ConvertDepthToSpaceToNCEMaxPoolPass
//

def ConvertDepthToSpaceToNCEMaxPoolPass : PassBase<"convert-depth-to-space-to-nce-max-pool", "vpux::FunctionPass"> {
    let summary = "Rewrites supported VPU.DepthToSpace ops into passthrough VPU.NCE.MaxPool";

    let description = [{
        Rewrites legal VPU.DepthToSpace ops into a passthrough VPU.NCE.MaxPool that uses
        ODU DepthToSpace mode for the final layout transformation.
        Supported cases:
        - only VPU.DepthToSpace ops accepted by the pass legality checks
        - no padded channels on the input or output tensors
        - blockSize equal to 2 or 4
        - input/output layout is NHWC
        - input element type is not a plain signed/unsigned integer
        The produced VPU.NCE.MaxPool does not perform pooling. The pass configures the NCE
        op as a passthrough and enables ODU D2S so that hardware performs the same data
        rearrangement as the original DepthToSpace op.
    }];

    let constructor = "vpux::VPU::createConvertDepthToSpaceToNCEMaxPoolPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// FuseDepthToSpaceToDpuPass
//

def FuseDepthToSpaceToDpuPass : PassBase<"fuse-depth-to-space-to-dpu", "vpux::FunctionPass"> {
    let summary = "Fuse VPU.DepthToSpace into a preceding DPU operation using ODU D2S";

    let description = [{
        Fuses a VPU.DepthToSpace op into its producer VPU.NCE.Convolution by enabling the
        ODU D2S feature on the producer, so that the DepthToSpace rearrangement is performed
        directly by the DPU output pipeline instead of a separate op.

        NOTE: this is an initial version of the pass, currently only VPU.NCE.Convolution
        producers are supported.
    }];

    let constructor = "vpux::VPU::createFuseDepthToSpaceToDpuPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// OptimizeConcat
//

def OptimizeConcat : PassBase<"optimize-concat", "vpux::FunctionPass"> {
    let summary = "Try to eliminate Concat for Concat-Slice pattern";

    let description = [{
        AI-generated summary

        Optimizes redundant Concat operations introduced by tiling. Applies these patterns:
        - EliminateConcat: removes a Concat when all users are Slice ops whose output is a
          sub-tensor of one of the Concat inputs. Also handles an intermediate PermuteCast
          between Concat and Slice when present. Successful reconnections invalidate the
          standalone tiling loop indices and tile coordinates of the affected producer
          and consumer groups so their operations can be scheduled independently.
          Coordinates are preserved when a VF loop identity remains.
        - EliminateSameSiblingConcat: deduplicates sibling Concat ops that share the same
          root activation input, same offsets, same types, and whose constant inputs are
          splat values with identical content. Redundant siblings are replaced by the
          original Concat output.
        - FuseMultipleConcatOpsAroundGatherDMA: fuses nested Concat ops produced by
          separate Gather DMA tiling passes (TileGather + general tiling) into a single
          Concat, recalculating offsets through optional AffineReshape ops.
        - AbsorbConcatIntoForOpAroundGatherDMA: Similar to the previous pattern, absorbs
          Concat ops into tensor.insert_slice ops within an scf.for loop generated by scf
          tiling of Gather DMAs. The loop's output is the final concatenated tensor.
    }];

    let constructor = "vpux::VPU::createOptimizeConcatPass()";

    let options = [
        Option<
            "optimizeOnlyOuterConcat", "optimize-only-outer-concat",
            "bool", "false",
            "Flag to check dimension and only optimize concat when the dimension is the highest."
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// SetupPipelineOptions
//

def SetupPipelineOptions : PassBase<"setup-pipeline-options", "vpux::ModulePass"> {
    let summary = "Initialize the symbol table for global options in the model/IR";

    let description = [{
        AI-generated summary

        Configures compilation pipeline options by storing key compilation flags as module-level
        attributes. Reads hash value, compilation mode, number of DMA ports, and option flags
        from the compiler configuration, making them accessible to downstream passes without
        requiring the original options objects.
    }];

    let constructor = "vpux::VPU::createSetupPipelineOptionsPass()";

    let options = [
        Option<
            "platformOpt", "platform",
            "std::string", "",
            "Target NPU platform"
        >,
        Option<
            "archOpt", "vpu-arch",
            "std::string", "",
            "Target NPU architecture"
        >,
        Option<
            "allowCustomValues", "allow-custom-values",
            "bool", "",
            "[Optional] Allows keep predefined values in IR"
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// SetupNpuConstraint
//

def SetupNpuConstraint : PassBase<"setup-npu-constraint", "vpux::ModulePass"> {
    let summary = "Set WLM related constraints in the model/IR";

    let description = [{
        AI-generated summary

        Stores Workload Management (WLM) and hardware constraints into the PipelineOptionsOp
        symbol table so they are globally accessible by subsequent passes.

        The pass performs the following:
        - Sets the WorkloadManagementStatus (ENABLED / DISABLED). WLM is force-disabled on
          NPU37XX architectures.
        - Configures per-SHAVE-engine FIFO support when the architecture and WLM settings
          allow dedicated FIFOs.
        - Adds per-barrier variant constraints: BarrierMaxVariantSum, BarrierMaxVariantCount.
        - Adds DPU and SHV register FIFO addresses, barrier FIFO address and depth.
        - Adds CMX metadata limits: MetadataMaxVariantCount, MetadataMaxInvariantCount,
          MetadataMaxKernelInvocationCount, and MetadataMaxKernelRangeCount.
        - On supported architectures, sets MaxBarriersPerTask to 8 for 4K barrier task descriptors.
        - On platforms that define it, sets MinTiles: the smallest number of NCE tiles among the
          devices of the platform, which may differ from device to device. Code compiled for at most
          MinTiles tiles runs on every device of the platform.
    }];

    let constructor = "vpux::VPU::createSetupNpuConstraintPass()";

    let options = [
        Option<
            "allowCustomValues", "allow-custom-values",
            "bool", "",
            "[Optional] Allows keep predefined values in IR"
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// SetupCustomConstraints
//

def SetupCustomConstraints : PassBase<"setup-custom-constraints", "vpux::ModulePass"> {
    let summary = "Setup custom constraints";

    let description = [{
        The MLIR pass is for testing purposes only.

        The pass is to override the NPU constraints (capabilities) based on the
        content of a given IR and the passed options.

        To override the NPU constraints with the IR, add the block
        config.CustomConstraints into the IR.

        To override the NPU constraints with the command line options, add the
        options inside --init-compiler.
    }];

    let constructor = "vpux::VPU::createSetupCustomConstraintsPass()";

    let options = [
        Option<
            "enableAsymmetricPerTensorZP", "enable-asymmetric-per-tensor-zp",
            "bool", "false",
            "[Optional] Enable asymmetric weights with per tensor zero point to run on NCE without dequantization"
        >,
    ];
}

//
// SetTargetIndependentPassOptions
//

def SetTargetIndependentPassOptions : PassBase<"set-target-independent-options", "vpux::ModulePass"> {
    let summary = "Enable pass options and store it in the Module/IR";

    let description = [{
        AI-generated summary

        Stores target-independent compilation options in the PipelineOptionsOp symbol table
        so they are globally accessible by subsequent passes. Each option is added as a
        `config::OptionOp` symbol.

        Categories of options stored include: auto-padding (ODU/IDU), NCE reduce support,
        FP16 compressed convolution, VPUNN pre-split, ODU local region, SE-pointer operations,
        QDQ optimization, adaptive stripping, weights table reuse mode, unbounded dynamism mode, profiling,
        asymmetric zero-point handling, weights dynamic dequantization, optimization level, and architecture-specific
        options such as sprLUT, DCIM, and power optimization.
    }];

    let constructor = "vpux::VPU::createSetTargetIndependentPassOptionsPass()";

    let options = [
        Option<
            "optimizationLevel", "optimization-level",
            "int", "1",
            "Compilation optimization level"
        >,
        Option<
            "enableAutoPaddingODU", "enable-auto-padding-odu",
            "bool", "false",
            "[Optional] Set auto padding for ODU to true/false"
        >,
        Option<
            "enableAutoPaddingIDU", "enable-auto-padding-idu",
            "bool", "false",
            "[Optional] Set auto padding for IDU to true/false"
        >,
        Option<
            "enableIsReduceSupported", "enable-is-reduce-supported",
            "bool", "false",
            "[Optional] Set IsReduceSupported for NCE to true/false"
        >,
        Option<
            "enableFP16CompressedConvolution", "enable-fp16-compressed-convolution",
            "bool", "false",
            "Enable FP16 Compressed convolution op"
        >,
        Option<
            "enableVPUNNPreSplit", "enable-vpunn-pre-split",
            "bool", "false",
            "Enable VPUNN pre-split API"
        >,
        Option<
            "preferredSpatialAlignment", "preferred-spatial-alignment",
            "int64_t", "4",
            "Preferred spatial (H W) alignment used by tiling. Default is 4; NPU5 pipeline overrides to 8 for better DPU efficiency."
        >,
        Option<
            "enableODULocalRegion", "enable-odu-local-region",
            "bool", "false",
            "Enable ODU Local Region"
        >,
        Option<
            "weightsTableReuseMode", "weights-table-reuse-mode",
            "vpux::WeightsTableReuseMode", "",
            "Setting the weights table reuse mode",
            [{::llvm::cl::values(
                clEnumValN(vpux::WeightsTableReuseMode::ENABLED, "ENABLED", "Weights table can be reused for all operations that support it"),
                clEnumValN(vpux::WeightsTableReuseMode::VF_ENABLED, "VF_ENABLED", "Weights table can be reused for operations in pure-vertical-fusion region, to avoid possible memory fragmentation"),
                clEnumValN(vpux::WeightsTableReuseMode::DISABLED, "DISABLED", "Weights table cannot be reused")
            )}]
        >,
        Option<
            "unboundedDynamismMode", "unbounded-dynamism-mode",
            "vpux::UnboundedDynamismMode", "",
            "Setting the unbounded dynamism mode",
            [{::llvm::cl::values(
                clEnumValN(vpux::UnboundedDynamismMode::DISABLED, "DISABLED", "Disable unbounded dynamism"),
                clEnumValN(vpux::UnboundedDynamismMode::LOWER, "LOWER", "Enable lower unbounded dynamism"),
                clEnumValN(vpux::UnboundedDynamismMode::UPPER, "UPPER", "Enable upper unbounded dynamism"),
                clEnumValN(vpux::UnboundedDynamismMode::LOWER_UPPER, "LOWER_UPPER", "Enable lower and upper unbounded dynamism")
            )}]
        >,
        Option<
            "enableSEPtrsOperations", "enable-se-ptrs-operations",
            "bool", "false",
            "[Optional] Set SEPtrsOperations to true/false"
        >,
        Option<
            "enableExperimentalSEPtrsOperations", "enable-experimental-se-ptrs-operations",
            "bool", "false",
            "[Optional] Set ExperimentalSEPtrsOperations to true/false"
        >,
        Option<
            "enableQDQOptimizationAggressive", "enable-qdq-optimization-aggressive",
            "bool", "false",
            "[Optional] Set QDQOptimizationAggressive to true/false"
        >,
        Option<
            "enableAdaptiveStripping", "enable-adaptive-stripping",
            "bool", "true",
            "[Optional] Set AdaptiveStripping to true/false"
        >,
        Option<
            "enableExtraStaticShapeOps", "enable-extra-static-shape-ops",
            "bool", "true",
            "[Optional] Set ExtraStaticShapeOps to true/false"
        >,
        Option<
            "enableSprLUT", "enable-sprlut",
            "bool", "false",
            "[Optional] Set sprLUT to true/false"
        >,
        Option<
            "enableDCIM", "enable-dcim",
            "bool", "false",
            "[Optional] Set EnableDCIM for NCE to true/false"
        >,
        Option<
            "powerOptimized", "power-optimized",
            "bool", "false",
            "[Optional] Set PowerConfig for NCE to true/false"
        >,
        Option<
            "enableSoftmaxMaskAware", "enable-softmax-mask-aware",
            "bool", "false",
            "[Optional] Enable Softmax mask aware true/false"
        >,
        Option<
            "softmaxMaskAwareThreshold", "softmax-mask-aware-threshold",
            "double", "-65504.0",
            "[Optional] Softmax mask aware threshold. Default: FP16 lowest finite value"
        >,
        Option<
            "allowCustomValues", "allow-custom-values",
            "bool", "",
            "[Optional] Allows keep predefined values in IR"
        >,
        Option<
            "enableAsymmetricPerTensorZP", "enable-asymmetric-per-tensor-zp",
            "bool", "false",
            "[Optional] Enable asymmetric weights with per tensor zp to run on NCE without dequantization"
        >,
        Option<
            "enableAsymmetricPerChannelZP", "enable-asymmetric-per-channel-zp",
            "bool", "false",
            "[Optional] Enable asymmetric weights with per channel zp to run on NCE without dequantization"
        >,
        Option<
            "enableProfiling", "enable-profiling",
            "bool", "false",
            "Enable profiling"
        >,
        Option<
            "enableWeightsDynamicDequantization", "enable-weights-dynamic-dequantization",
            "bool", "false",
            "[Optional] Set WeightsDynamicDequantization to true/false"
        >,
        Option<
            "enableNativeFP4Weights", "enable-native-fp4-weights",
            "bool", "false",
            "[Optional] Enable native FP4 weights"
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// SetupTilingConstraint
//

def SetupTilingConstraint : PassBase<"setup-tiling-contraint", "vpux::ModulePass"> {
    let summary = "Set tiling related constraint by arch in the model/IR";

    let description = [{
        Uses the PipelineOptionsOp structure from the IR so the constant could be exposed globally. The constraint includes:
        - LargeFilterFragmentationThreshold: threshold to avoid memory fragmentation due to large filter size
    }];

    let constructor = "vpux::VPU::createSetupTilingConstraintPass()";

    let options = [
        Option<
            "allowCustomValues", "allow-custom-values",
            "bool", "",
            "[Optional] Allows keep predefined values in IR"
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// ConvertOpToDMAForPerformantExecution
//

def ConvertOpToDMAForPerformantExecution : PassBase<"convert-op-to-dma-for-performant-execution", "vpux::FunctionPass"> {
    let summary = "Adapt and move ops to DMA if possible and efficient";

    let description = [{
        AI-generated summary

        Converts operations to DMA equivalents when this is more efficient. Currently targets
        GatherOp on VPU40XX and newer architectures.

        The pass applies four rewrite patterns in sequence:

        1. **TileGatherElement**: Tiles the GatherOp output on dimensions after the gather axis
           so that each tile's element size (in bits) fits within the architecture-specific
           GatherDMA maximum element size limit.

        2. **TileGatherIndices**: Tiles the GatherOp output so that the indices list length
           per tile does not exceed the architecture-specific GatherDMA maximum indices list
           length.

        3. **MoveToDMAGather** (NPU40XX+): Converts GatherOp to GatherDMAOp. Handles negative
           constant indices by converting them to positive values. Reshapes indices to match
           the input tensor rank. Converts indices to 64-bit integers (HW requirement). For
           non-4D inputs, reshapes to 4D for multi-SHAVE utilization. The resulting sequence is:
           Reshape(indices) + Convert(i64) + GatherDMA + Reshape(output).
           Sets addressing mode (INDEXED) based on tiling and multi-clustering compatibility.

        4. **SplitBigElementToChunkedIndices** (NPU40XX+): For a big-element GatherOp whose row
           size divides evenly by the GatherDMA element limit, reshapes the input into chunk-sized
           rows and expands each index into K consecutive sub-indices, keeping a single GatherDMA
           instead of element-tiling into many ops + Concat.
    }];

    let constructor = "vpux::VPU::createConvertOpToDMAForPerformantExecutionPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

#endif

//
// RemoveOutputSparseToAvoidSuboptimalDPUWorkloadsPass
//

def RemoveOutputSparseToAvoidSuboptimalDPUWorkloadsPass : PassBase<"remove-output-sparse-to-avoid-suboptimal-dpu-workloads", "vpux::FunctionPass"> {
    let summary = "Remove output sparsity for SOK layer to avoid suboptimal dpu workloads";

    let description = [{
        AI-generated summary

        This pass removes SOK layer's output sparsity if
        - SOK layer has different split sizes on clusters excluding the last one. For example, we need to split OC = 128 on 6 tiles,
        the tiled size will be {32, 32, 16, 16, 16, 16}. If there's output sparsity, we need to split 32 into two pieces of 16 because
        we must have the same workload channel excluding the last one. However, two workloads with 16 channels have much worse
        performance than a workload with 32 channels. If there's no sparsity, we can keep the workload with 32 channels.
        This is only relevant to the senario with more than 2 tiles so it doesn't exist for NPU37XX.
        - SOK layer's output is used by `VPU.Concat`

        Conv1_1 (OC = 256, SOK)  Conv1_2 (OC = 256, SOK)
             \                               /
                         Concat on C
                              |
                            Conv2

       Take above graph as an example, we need to split OC = 256 on 6 tiles, the tiled size will be {48, 48, 48, 48, 48, 16}.
       After concatenation, the combined workloads will be {48, 48, 48, 48, 48, 16, 48, 48, 48, 48, 48, 16}. If there's output sparsity for Conv1_1 and Conv1_2,
       we need to split 48 into three pieces of 16 because we must have the same workload channel excluding the last one. If there's no sparsity, we can
       keep the workload with 48 channels.
    }];

    let constructor = "vpux::VPU::createRemoveOutputSparseToAvoidSuboptimalDPUWorkloadsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// AddExplicitPaddingBeforeNCEPermute
//

def AddExplicitPaddingBeforeNCEPermute : PassBase<"add-explicit-padding-before-nce-permute", "vpux::FunctionPass"> {
    let summary = "Insert explicit padding before NCE Permute.";

    let description = [{
        When output element type of NCEPermuteOp is FP16 and expandedChannels is greater than Input Channels,
        there is no explicit padding done here, and when the consumer op tries to use the whole output tensor
        of the NCEPermuteOp we don't know if inside the memory for padding we have something allocated or
        we have NaN values. This will cause accuracy issues. This pass insert explicit padding in order to
        avoid such cases.
    }];

    let constructor = "vpux::VPU::createAddExplicitPaddingBeforeNCEPermutePass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

def LegalizeDynamicShapeConcatForSWLayers : PassBase<"legalize-dynamic-shape-concat-for-sw-layers", "vpux::FunctionPass"> {
    let summary = "Unroll a `VPU.Concat` with more than two dynamic operands.";

    let description = [{
        Express `VPU.Concat` with more then two dynamic inputs as a chain of concatenations.
        For example:
        ```
            %0 = VPU.Concat(%arg0, %arg1, %arg2) {static_offsets = [[0, 0, 0, 0], [0, 2, 0, 0], [0, 4, 0, 0]]}
        ```
        becomes
        ```
            %0 = VPU.Concat(%arg0, %arg1) {static_offsets = [[0, 0, 0, 0], [0, 2, 0, 0]]}
            %1 = VPU.Concat(%0, %arg2) {static_offsets = [[0, 0, 0, 0], [0, 4, 0, 0]]}
        ```
        This transformation is necessary because a concatenation with dynamic inputs
        is executed as an activation shave kernel. The kernel expects only two inputs.
        This pass expresses a `VPU.Concat` that cannon be lowered into the kernel with
        a chain of concatenations that can be lowered.
    }];

    let constructor = "vpux::VPU::createLegalizeDynamicShapeConcatForSWLayersPass()";

    let options = [
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}
//
// ConvertConstArgsToMultiConstants
//

def ConvertConstArgsToMultiConstants : PassBase<"convert-const-args-to-multi-constants", "vpux::ModulePass"> {
    let summary = "Converts constant arguments of outlined functions to 'const.MultiDeclare' ops";

    let description = [{
        When an outlined function's argument value comes from a 'const.Declare' op on all call sites, this pass
        will move that 'const.Declare' op to a 'const.Rodata' op in the global scope and replace all occurances
        of the argument value in the function body with a 'const.MultiDeclare' op. Finally, the argument is
        deleted from the call site and the function signature.

        Example:
        ```MLIR
        func.func @main_fn1(%arg0: tensor<48x48x3x3xf32>, %arg1: tensor<48x48x3x3xf32>) -> tensor<48x48x3x3xf32> {
            %0 = VPU.Add(%arg0, %arg1) : tensor<48x48x3x3xf32>, tensor<48x48x3x3xf32> -> tensor<48x48x3x3xf32>
            return %0 : tensor<48x48x3x3xf32>
        }

        func.func @main(...) {
            ...
            %cst = const.Declare tensor<48x48x3x3xf32> = dense<1.0> : tensor<48x48x3x3xf32>
            %0 = call @main_fn1(%input, %cst) : (tensor<48x48x3x3xf32>, tensor<48x48x3x3xf32>) -> tensor<48x48x3x3xf32>
            ...
        }
        ```
        would get converted into
        ```MLIR
        const.Data @Data {
            const.Rodata @rodata_0 dense<1.0> : tensor<48x48x3x3xf32>
        }

        const.BundleData @BundleData {
            const.RodataBundle @bundle_0 = [@Data::@rodata_0] : tensor<48x48x3x3xf32>
        }

        func.func @main_fn1(%arg0: tensor<48x48x3x3xf32>) -> tensor<48x48x3x3xf32> {
            %mcst = const.MultiDeclare tensor<48x48x3x3xf32> = @BundleData::@bundle_0 : tensor<48x48x3x3xf32>
            %0 = VPU.Add(%arg0, %mcst) : tensor<48x48x3x3xf32>, tensor<48x48x3x3xf32> -> tensor<48x48x3x3xf32>
            return %0 : tensor<48x48x3x3xf32>
        }

        func.func @main(...) {
            ...
            %0 = call @main_fn1(%input) : (tensor<48x48x3x3xf32>) -> tensor<48x48x3x3xf32>
            ...
        }
        ```
    }];

    let constructor = "vpux::VPU::createConvertConstArgsToMultiConstantsPass()";

    let options = [
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}



//
// ConcatRepeatingBlocksOutlining
//

def ConcatRepeatingBlocksOutlining : PassBase<"concat-repeating-blocks-outlining", "vpux::ModulePass"> {
    let summary = "Outline concats with repeating input branches into functions";

    let description = [{
        Identifies concat operations that has identical input branches and outlines them into functions.
        For example, the following concat could be a candidate for outlining:
            A   A
            |   |
            B   B
            \   /
            Concat

        The pass can be configured with the following options:
        - min-seq-length: minimum number of compute operations that should be found on an input branch
        - sdpa-min-seq-length: minimum number of compute operations for an SDPA input branch, applied only on
                               newer platforms so that short SDPA branches can be outlined
        - sdpa-head-threshold: maximum number of SDPA input branches for skipping concat outlining
        - single-function-per-concat: decides whether to outline each input branch into an individual function (false)
                                      or outline all input branches and the concat into a single function (true)
    }];

    let constructor = "vpux::VPU::createConcatRepeatingBlocksOutliningPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "minSeqLength", "min-seq-length",
            "int", "",
            "Minimum threshold for the length of an input branch"
        >,

        Option<
            "sdpaMinSeqLength", "sdpa-min-seq-length",
            "int", "4",
            "Minimum threshold for the length of an SDPA input branch on newer platforms"
        >,

        Option<
            "sdpaHeadThreshold", "sdpa-head-threshold",
            "int", "8",
            "Maximum number of SDPA input branches for skipping concat outlining"
        >,

        Option<
            "singleFunctionPerConcat", "single-function-per-concat",
            "bool", "true",
            "Outline a concat operation into a single function along with its branches"
        >,
    ];
}

//
// OutlineEntireMainContent
//

def OutlineEntireMainContent : PassBase<"outline-entire-main-content", "vpux::ModulePass"> {
    let summary = "Outline all operations from main into functions if other outlining instances exist";

    let description = [{
        In case some operations were already outlined before calling this pass, all the remaining
        operations from main will be outlined as well. The end-result will have main only containing
        call operations (and the return terminator).

        This is done to work-around a limitation in the scheduler, as it does not support scenarios
        where call operations are mixed with non-call operations.

        For cases where an input / output of a new function is set in CMX, copies to DDR are introduced
        so that all values passed between functions are in DDR. This is to accomodate another limitation
        in the scheduler, where each function / call operation must work with DDR values.
        For example, if the following Convolution is targeted for outlining in this pass:
            func @main(...) {
                ...
                %conv = VPU.NCEConvolution(...) -> !VPU.DistributedTensor<..., @CMX_NN, ...>
                ...
            }
        the resulting IR would contain:
            func @conv(...) -> tensor<..., @DDR> {
                %conv = VPU.NCEConvolution(...) -> !VPU.DistributedTensor<..., @CMX_NN>
                %copy = VPU.Copy(%conv) -> tensor<..., @DDR>
                return %copy
            }
            func @main(...) {
                ...
                call @conv(...) -> tensor<..., @DDR>
                ...
            }
    }];

    let constructor = "vpux::VPU::createOutlineEntireMainContentPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

def ConstructWsAnalysis : PassBase<"construct-ws-analysis", "vpux::ModulePass"> {
    let summary = "Create weights separation analysis";

    let description = [{
        This pass constructs weights separation analysis object used across
        weights separation passes.

        Note: The analysis is preserved until --destruct-ws-analysis pass.
    }];

    let constructor = "vpux::VPU::createConstructWsAnalysisPass()";
}

def DestructWsAnalysis : PassBase<"destruct-ws-analysis", "vpux::ModulePass"> {
    let summary = "Destroy weights separation analysis";

    let description = [{
        AI-generated summary

        Invalidates the cached VPU::WeightsSeparationInfo analysis after weights-separation
        decisions have been consumed by downstream passes.
    }];

    let constructor = "vpux::VPU::createDestructWsAnalysisPass()";
}

def IntroduceInitFunction : PassBase<"introduce-init-function", "vpux::ModulePass"> {
    let summary = "Introduce the `init` function into the IR";

    let description = [{
        IntroduceInitFunctionPass creates the init() function in the IR. The pass maps the transformation attributes of
        const.Declare ops to IE-level ops, so they can be executed at inference time on the accelerator.

        Every constants can have a list of transformation attributes. Most of these
        transformation attributes can be mapped to combinations IE-dialect level operations.
        A trivial example is
        ```MLIR
            %cst = const.Declare tensor<4x4xf32> = dense<[1, 2, ..., 16]> : tensor<4x4xf32>, [#const.Add<1.0 : f32>]
        ```
        , which can be mapped to
        ```MLIR
            %original = const.Declare tensor<4x4xf32> = dense<[1, 2, ..., 16]>
            %one = const.Declare tensor<1x1xf32> = dense<1.0> : tensor<1x1xf32>
            %1 = IE.Add(%original, %one) {...} : tensor<4x4xf32>, tensor<4x4xf32> -> tensor<4x4xf32>
        ```
        The IntroduceInitFunctionPass packs these IE operations into a new init() function:
        ```MLIR
            func @init(%arg : tensor<4x4xf32>) -> tensor<4x4xf32> {
                %one = const.Declare tensor<1x1xf32> = dense<1.0> : tensor<1x1xf32>
                %0 = IE.Add(%arg, %one) {...} : tensor<4x4xf32>, tensor<4x4xf32> -> tensor<4x4xf32>
                return %0 : tensor<4x4xf32>
            }

            %original = const.Declare tensor<4x4xf32> = dense<[1, 2, ..., 16]>
            %0 = call @init(%original) : (tensor<4x4xf32>) -> tensor<4x4xf32>
        ```

        This pass comes with 3 modes: GenMain, GenInit and GenAll. Their meaning is explained below.

        GenMain (generate main):
            This mode allows the user to produce a blob that only contains the main()-schedule.
            The network IO info is updated accordingly. Uses of the candidate DeclareOps in main() are replaced by
            the newly associated function inputs. Any transformations that do *not* belong into init() (e.g. SubView)
            are inserted between associated function argument and its use in main().

        GenInit (generate init):
            This mode allows the user to produce a blob that only contains the init()-schedule.
            The main() function is erased. The network IO info is set to reflect the function signature of init().

        Additionally, the pass also acknowledges a special memory limit option (see pass options).
        The memory limit is a threshold that controls how much memory an init schedule uses for input and output
        arguments (note: any additional memory allocated during schedule execution is not accounted for). When the
        threshold is exceeded, the init schedule is split into (several) "parts". Note that init generation procedure
        guarantees that every given input constant (e.g. OV weight) is only processed by a single init schedule part,
        regardless of the specified memory limit. This in turn guarantees that once a particular init schedule part is
        run, all inputs of that part are no longer needed by any other init schedule part and thus could be safely
        discarded (e.g. deallocated by the caller of the init schedule).
    }];

    let options = [
        Option<
            "wsExtractionMode", "ws-extraction-mode",
            "std::string", [{"gen-init"}],
            "Can be one of the following values: 'gen-init', 'gen-main'"
        >,
        Option<
            "initPart", "init-part", "int64_t", "-1", "Specifies which part of"
            "the init schedule to generate when it is split by the memory"
            "limit. Note that this option only works in 'gen-init' mode."
        >,
        Option<
            "memoryLimit", "memory-limit", "int64_t",
            "std::numeric_limits<int64_t>::max()", "Specifies the memory limit"
            "(in bytes) that init schedule must acknowledge when splitting"
            "inits into parts in 'gen-init' mode."
        >
    ];

    let constructor = "vpux::VPU::createIntroduceInitFunctionPass()";
}

def QueryWSInfo : PassBase<"query-ws-info", "vpux::ModulePass"> {
    let summary = "Analyze IR and store weights separation meta information";

    let description = [{
        This pass analyzes IR and produces weights separation meta information
        that is stored into the attributes of the entry point function. One
        could then access this information via the attributes. The following
        information is stored:

        * VPU.WsTotalInitPartCount - the amount of init parts for the specified
          memory limit (see options for details)
    }];

    let options = [
        Option<
            "memoryLimit", "memory-limit", "int64_t",
            "std::numeric_limits<int64_t>::max()", "Specifies the memory limit"
            "(in bytes) that init schedule must acknowledge when splitting"
            "inits into parts. This option's value MUST be aligned to the same"
            "option's value in --introduce-init-function pass"
        >
    ];

    let constructor = "vpux::VPU::createQueryWSInfoPass()";
}

def ConcatInitInputs : PassBase<"concat-init-inputs", "vpux::ModulePass"> {
    let summary = "Concatenates init function inputs into a single tensor";

    let description = [{
        This pass concatenates the inputs of init function into a single tensor,
        reducing the overall number of weights passed to init to a single
        concatenated weight (note: it is currently highly preferred to limit the
        amount of inputs, when possible, as every schedule input uses CMX-placed
        meta information).
    }];

    let constructor = "vpux::VPU::createConcatInitInputsPass()";
}

def ConcatInitResults : PassBase<"concat-init-results", "vpux::ModulePass"> {
    let summary = "Concatenates init function results into a single tensor";

    let description = [{
        This pass concatenates the results of init function into a single
        tensor, reducing the overall number of I/O between init and main
        schedules (note: it is currently highly preferred to limit the amount of
        inputs of main schedule, when possible, as every main schedule input
        uses CMX-placed meta information).

        Consequently, the pass also converts the single input (coming from init
        result) into correct multiple inputs inside the main schedule.
    }];

    let options = [
        Option<
            "wsExtractionMode", "ws-extraction-mode",
            "std::string", [{"gen-init"}],
            "Can be one of the following values: 'gen-init', 'gen-main'"
        >,
        Option<
            "initPart", "init-part", "int64_t", "-1", "Specifies which part of"
            "the init schedule to use when it is split by the memory limit."
            "Note that this option only works in 'gen-init' mode."
        >,
        Option<
            "memoryLimit", "memory-limit", "int64_t",
            "std::numeric_limits<int64_t>::max()", "Specifies the memory limit"
            "(in bytes) that init schedule must acknowledge when splitting"
            "inits into parts in 'gen-init' mode."
        >
    ];

    let constructor = "vpux::VPU::createConcatInitResultsPass()";
}

//
// BoundedTensorsToDynamicDimsMask
//

def BoundedTensorsToDynamicDimsMask : PassBase<"bounded-tensors-to-dynamic-dims-mask", "vpux::ModulePass"> {
    let summary = "Convert dynamic tensors with upper bounds to a static tensor with upper-bounds as shape";

    let description = [{
        Change dynamic tensor with upper-bound attribute from
            tensor<1x2x?x512xf16, {bounds = #const.OpaqueI64Elements<[1, 2, 64, 512]>: tensor<4xsi64>}>
        to
            tensor<1x2x35x512xf16, {dynamic_dims_mask = #const.OpaqueI64Elements<[0, 0, 1, 0]: tensor<4xsi64>}>

        Makes it possible to do cluster tiling on static upper-bounded shape by hiding dynamic nature of the tensor.
    }];

    let constructor = "vpux::VPU::createBoundedTensorsToDynamicDimsMaskPass()";

    let dependentDialects = [
        "mlir::arith::ArithDialect",
        "mlir::math::MathDialect",
        "mlir::linalg::LinalgDialect",

        "vpux::VPU::VPUDialect"
    ];
}

def DynamicDimsMaskToBoundedTensors : PassBase<"dynamic-dims-mask-to-bounded-tensors", "vpux::ModulePass"> {
    let summary = "Convert dynamic tensors with upper bounds to a static tensor with upper-bounds as shape";

    let description = [{
        Change a tensor with dynamic dims mask and upper-bound shape to a
        dynamic tensor with upper-bound attribute from
            tensor<1x2x35x512xf16, {dynamic_dims_mask = #const.OpaqueI64Elements<[0, 0, 1, 0]: tensor<4xsi64>}>
        to
            tensor<1x2x?x512xf16, {bounds = #const.OpaqueI64Elements<[1, 2, 64, 512]>: tensor<4xsi64>}>

        This is an inverse of a BoundedTensorsToDynamicDimsMask pass. This pass
        is called after cluster tiling is applied and it is used to restore a
        more preferrable tensor format (for example, because it is closer
        aligned to upstream MLIR, as well as to SCF-based tiling, etc.).
    }];

    let constructor = "vpux::VPU::createDynamicDimsMaskToBoundedTensorsPass()";

    let dependentDialects = [
        "mlir::arith::ArithDialect",
        "mlir::math::MathDialect",
        "mlir::linalg::LinalgDialect",

        "vpux::VPU::VPUDialect"
    ];
}

//
// PopulateDynamicDimensionsHW
//

def PopulateDynamicDimensionsHW : PassBase<"populate-dynamic-dimensions-hw-vpu", "vpux::FunctionPass"> {
    let summary = "Adapter for `mlir::bufferization::populateDynamicDimSizes` that targets HW operations";

    let description = [{
        VPU-dialect counterpart of the IE `populate-dynamic-dimensions-hw` pass.

        1. Decide whether the operation is a tail of a HW executed operation chain, i.e. the operation
           requires static shape (`StaticShapeOpInterface`, e.g. NCE.Convolution) and its single consumer does not.
           Operands with non-default dims order are skipped, since `VPU.DynamicReshape` supports only the default order.
        2. Call `populateDynamicDimSizes` to insert `tensor.dim` operations into the graph.
        3. Concatenate values of static dimensions with dynamic dimensions.
           a. Cast `tensor.dim` to i32 via `mlir::arith::IndexCastOp`
           b. Cast i32 to tensor<1xi32> via `mlir::tensor::FromElementsOp`
           c. Cast tensor<1xi32> to tensor<1xsi32> with `mlir::tensor::BitcastOp`
           d. These steps are necessary because VPU.DynamicReshape and VPU.StridedSlice expect si32 shape tensors.
        4. Create a `VPU.StridedSlice` operation to slice the output (only when dynamic data is not contiguous).
        5. Insert a `VPU.DynamicReshape` operation to reconcile type differences.
           a. One of the inputs of the `VPU.StridedSlice` is the output of `VPU.Concat`
           b. `VPU.StridedSlice` infers tensor<?x?x?x?xf16> if any of its inputs are unknown at compile time.
           c. Consumer does not always expect every dimension to be ?, so the `VPU.DynamicReshape` is required.
    }];

    let constructor = "vpux::VPU::createPopulateDynamicDimensionsHWPass()";

    let dependentDialects = [
        "mlir::arith::ArithDialect",
        "mlir::tensor::TensorDialect",
        "vpux::Const::ConstDialect",
        "vpux::VPU::VPUDialect"
    ];
}

//
// SCF compute outlining
//

def ScfComputeOpsOutlining : PassBase<"scf-compute-ops-outlining", "vpux::ModulePass"> {
    let summary = "Outlines operations from the bodies of scf dialect operations";

    let description = [{
        The host dynamism approach separates scheduling (host) and compute functions in the main function.
        This pass moves all compute operations from the host main function into separate functions and
        rewrites the main function to call these newly created compute functions.

        The following function:

        func.func @main (%arg0) {
            %1 = scf.for ... {
                %2 = tensor.extract_slice
                %3 = scf.if %2 -> ... {
                    %4 = VPU.OP1
                    scf.yield
                } else {
                    %5 = VPU.OP2
                    scf.yield
                }
                scf.yield
            }
        }

        Will be outlined into:

        func.func @compute_func0 (%arg) {
            %0 = VPU.OP1
            return %0
        }

        func.func @compute_func1 (%arg) {
            %0 = VPU.OP2
            return %0
        }

        func.func @main (%arg0) {
            %1 = scf.for ... {
                %2 = tensor.extract_slice
                %3 = scf.if %2 -> ... {
                    %4 = call @compute_func0
                    scf.yield
                } else {
                    %5 = call @compute_func1
                    scf.yield
                }
                scf.yield
            }
        }
    }];

    let constructor = "vpux::VPU::createScfComputeOpsOutliningPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::scf::SCFDialect",
        "mlir::tensor::TensorDialect"
    ];
}

def PrepareDynamicKernelAllocationSizes : PassBase<"prepare-dynamic-kernel-allocation-sizes", "vpux::ModulePass"> {
    let summary = "Prepare exact allocation sizes for dynamic kernel results";

    let description = [{
        Prepares the VPU operations that will later be outlined into dynamic compute functions.

        For eligible VPU ops outside scf.for regions, the pass reifies result shapes and inserts an
        exact-sized tensor.empty followed by tensor.insert_slice. This mimics destination-passing
        style (DPS) at the boundary so downstream bufferization can reuse the destination buffer
        prepared here instead of materializing an additional upper-bounded allocation and copy.
    }];

    let constructor = "vpux::VPU::createPrepareDynamicKernelAllocationSizesPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::scf::SCFDialect",
        "mlir::tensor::TensorDialect",
        "mlir::arith::ArithDialect"
    ];
}

//
// AssignTilesForSwIoDmaModules
//

def AssignTilesForSwIoDmaModules : PassBase<"assign-tiles-for-sw-io-dma-modules", "vpux::ModulePass"> {
    let summary = "Compile kernel modules holding only SW IO DMA ops for multiple tiles";

    let description = [{
        The pass runs on every nested kernel module, right after PackNestedModules in the SCF compute
        ops outlining pipeline, which only host compilation uses. Each kernel module holds a single
        function and gets a copy of the parent config.Resources, so all kernels are compiled for the
        same number of tiles. When MinTiles is above one, the pass fails on a single-tile module that
        holds more than one function.

        A module is changed only when all of the following hold:
          - the config.MinTiles pipeline option (set per platform by SetupNpuConstraint) exists
            and is larger than 1;
          - the module is compiled for exactly one tile; modules compiled for more tiles keep them;
          - all its compute ops implement VPU::SwIoDmaOpInterface (for example VPU.InterpolateDMA).
            Only constants, aux buffer allocations and function boundary casts may appear next to
            them;
          - at least one of these ops supports the Clustering strategy on MinTiles tiles.

        The pass then sets the NCE tile count of the module to MinTiles. Multi-cluster strategies
        were assigned for the network tile count before the kernel modules were created, so the pass
        sets Clustering on the ops that support it, as MultiClusterStrategyAssignment would. Ops that
        do not support it (for example single-tile kernels) get no strategy and stay on one tile, as
        in a multi-tile compilation. Other modules and the parent module keep their tile count.
        A MinTiles value above the tile count of the platform fails the pass.

        SW IO DMA ops keep whole input and output tensors in DDR and split the work across tiles
        and SHAVEs at runtime. Clustering does not tile them; it only makes MakeOpsWithDistributedTensor
        duplicate the CMX aux buffer on every tile, so that later passes create one kernel run per
        tile and SHAVE and the kernel receives the tile count.

            module @ModuleN {                            module @ModuleN {
              config.Resources 1 of @NCE {...}             config.Resources N of @NCE {...}
              func.func @main_func0(...) {       ->       func.func @main_func0(...) {
                VPU.InterpolateDMA(...)                      VPU.InterpolateDMA(...)
                                                               {multiClusterStrategy = Clustering}
    }];

    let constructor = "vpux::VPU::createAssignTilesForSwIoDmaModulesPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// FinalizeComputeFunctionBoundaries
//

def FinalizeComputeFunctionBoundaries : PassBase<"finalize-compute-function-boundaries", "vpux::ModulePass"> {
    let summary = "Finalize compute function boundaries for Host Pipeline";

    let description = [{
        AI-generated summary

        This pass finalizes the compute function boundaries for the Host Pipeline.

        It ensures that all compute functions are properly outlined and that their
        boundaries are correctly defined. After executing this pass, @main function
        can contain only ops/types that can be lowered to something executable
        on the host.

        The pass performs several key transformations:

        - NPU-specific encoding is preserved only inside compute functions
        - NPU-specific attributes (layout, memory space, bounds) are stripped from
           tensor types in function signatures and @main function
        - Tensor types are transformed to be compatible with upstream MLIR components
        - Necessary bridging operations (like Core.ReinterpretCast) are inserted at
           function boundaries
        - Quantized types are handled by preserving quantization parameters while
           transforming the underlying storage tensor types

        Important contract established by this pass:
        - NPU-specific information (layout, bounds) is preserved INSIDE compute functions
        - Function signatures and @main function use "clean" tensor types without NPU-specific attributes
        - For dynamic shapes with bounds, the bounds information is preserved only within
          compute functions but not in the function signatures or @main


        Examples of tensor type transformations:

        ```mlir
        // Static shape with layout
        // Before: NPU-specific tensor with NHWC layout
        tensor<1x16x720x1000xf16, {order = #NHWC}>

        // After: Standard tensor with default layout
        tensor<1x720x1000x16xf16>

        // Dynamic shape with bounds
        // Before: NPU-specific tensor with bounds and NHWC layout
        tensor<1x16x256x?xf16, {bounds = #const.OpaqueI64Elements<[1, 16, 256, 480]> : tensor<4xsi64>, order = #NHWC}>

        // After: Standard tensor without bounds, layout preserved through dimension reordering
        tensor<1x256x?x16xf16>
        ```

        Shape manipulation operations like `tensor.extract_slice` and `tensor.insert_slice` are special cases
        since they contain explicit offsets, sizes, and strides as operands. These operands must be permuted
        to match the new tensor layout:

        ```mlir
        // Before: extract_slice with NHWC ordering
        %0 = tensor.extract_slice %arg0[0, 0, 0, 0] [1, 16, 90, 1000] [1, 1, 1, 1]
            : tensor<1x16x90x1000xf16, {order = #NHWC}>
            to tensor<1x16x90x1000xf16, {order = #NHWC}>

        // After: extract_slice with standard ordering, dimensions permuted
        %0 = tensor.extract_slice %arg0[0, 0, 0, 0] [1, 90, 1000, 16] [1, 1, 1, 1]
            : tensor<1x90x1000x16xf16> to tensor<1x90x1000x16xf16>
        ```

        The pass bridges the host-NPU boundary by inserting Core.ReinterpretCast operations:

        ```mlir
        func.func private @main_func0(%arg0: tensor<1x256x?x16xf16>) -> tensor<1x256x?x16xf16> {
            // Convert from "clean" tensor to NPU-specific tensor with layout and bounds
            %0 = Core.ReinterpretCast(%arg0) : tensor<1x256x?x16xf16> ->
                tensor<1x16x256x?xf16, {bounds = #const.OpaqueI64Elements<[1, 16, 256, 480]> : tensor<4xsi64>, order = #NHWC}>

            // NPU operations with full NPU-specific type information
            %1 = VPU.NCE.Eltwise(%0, %0) {...} ->
                tensor<1x16x256x?xf16, {bounds = #const.OpaqueI64Elements<[1, 16, 256, 480]> : tensor<4xsi64>, order = #NHWC}>

            // Convert back to "clean" tensor for function return
            %2 = Core.ReinterpretCast(%1) :
                tensor<1x16x256x?xf16, {bounds = #const.OpaqueI64Elements<[1, 16, 256, 480]> : tensor<4xsi64>, order = #NHWC}> ->
                tensor<1x256x?x16xf16>

            return %2 : tensor<1x256x?x16xf16>
        }
        ```
    }];

    let constructor = "vpux::VPU::createFinalizeComputeFunctionBoundariesPass()";

    let dependentDialects = [
        "mlir::func::FuncDialect",
        "mlir::scf::SCFDialect",
        "mlir::tensor::TensorDialect",
        "mlir::arith::ArithDialect",
        "vpux::VPU::VPUDialect"

    ];
}

//
// MoveReflectPadToCMX
//

def MoveReflectPadToCMX : PassBase<"move-reflect-pad-to-cmx", "vpux::FunctionPass"> {
    let summary = "Moves Reflect Pad ops to CMX";

    let description = [{
        This pass moves the Reflect Pad patterns to CMX for better performance. The patterns are formed by Subview ops,
        Copy ops and each ending with a ConcatView op. The input of the pattern that does padding on a certain dimension will be moved
        from DDR to CMX, all the ops forming the pattern will be executed in CMX, the output of the ConcatView op
        will be moved from CMX to DDR. The same will happen for each dimension. The copies are expected to be later optimized by OptimizeCopies.
    }];

    let constructor = "vpux::VPU::createMoveReflectPadToCMXPass()";
}

//
// ConvertDynamicToStaticKernels
//

def ConvertDynamicToStaticKernels : PassBase<"convert-dynamic-to-static-kernels", "vpux::ModulePass"> {
    let summary = "Converts compute function ops with dynamic tensor shapes to static shapes";

    let description = [{
        The pass identifies scf.for loops where the iteration space is determined by dynamic dimensions of input tensors for compute functions.
        Using the step size of the loop and tensor slice operations, the pass will convert the dynamic tensor shapes
        to static shapes by using index adjustments through backtracking. NPU compute function / kernel will be transformed
        to use static shapes instead of dynamic shapes, based on the static shape inferred from the previous step. For the cases
        where backtracking is not possible, the pass throws a runtime error. Pass currently does not support padding of the input tensors.

        This conversion enables better optimization and scheduling as static shapes allow for
        more effective tiling and resource allocation during compilation.
    }];

    let constructor = "vpux::VPU::createConvertDynamicToStaticKernelsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::tensor::TensorDialect",
        "mlir::arith::ArithDialect",
        "mlir::scf::SCFDialect",
        "mlir::cf::ControlFlowDialect",
    ];
}

//
// FoldAvgPoolChannelExpand
//

def FoldAvgPoolChannelExpand : PassBase<"fold-avgpool-channel-expand", "vpux::FunctionPass"> {
    let summary = "Folds width into channels for eltwise NCE.AveragePool ops fed by a channel-alignment Expand";

    let description = [{
        When an eltwise `VPU.NCE.AveragePool` (kernel=[1,1], stride=[1,1]) is fed by a `VPU.Expand` that only pads
        the channel dimension for HW alignment (e.g. 3 channels padded to 16), the padding overhead can be large
        for small channel counts. This pass instead folds part of the width dimension into channels via
        `VPU.ShapeCast`, replacing the large channel Expand with a much smaller width-padding Expand. This is
        valid because the op is purely elementwise and both operands are NHWC, so width/channel regrouping is a
        lossless bitcast. Requires static shapes.
    }];

    let constructor = "vpux::VPU::createFoldAvgPoolChannelExpandPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// ExtractWeights
//

def ExtractWeights : PassBase<"extract-weights", "vpux::ModulePass"> {
    let summary = "Extract repeated constants into the host pipeline function";

    let description = [{
        The pass moves repeated constant weights from outlined kernel functions to the host pipeline function
        and changes function boundaries so outlined calls consume these values as inputs.

        It queries `WeightsSeparationInfo`, takes extraction splits, materializes
        corresponding `Const.DeclareOp` values in the host pipeline function, and updates the outlined call graph.
    }];

    let constructor = "vpux::VPU::createExtractWeightsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::tensor::TensorDialect",
        "mlir::arith::ArithDialect",
        "mlir::func::FuncDialect",
    ];
}

//
// ConcatHostConsts
//

def ConcatHostConsts : PassBase<"concat-host-consts", "vpux::ModulePass"> {
    let summary = "Concatenate host constants into a single arith constant";

    let description = [{
        The pass identifies constants in the host pipeline function that are used as inputs to the outlined kernel functions,
        concatenates them into a single constant, and updates the outlined call graph to consume the corresponding slices of the concatenated constant.
    }];

    let constructor = "vpux::VPU::createConcatHostConstsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "vpux::Core::CoreDialect",
        "mlir::tensor::TensorDialect",
        "mlir::arith::ArithDialect",
    ];
}

//
// AdjustForOptimizedLayers
//

def AdjustForOptimizedLayers : PassBase<"adjust-for-optimized-layers", "vpux::FunctionPass"> {
    let summary = "Adjust layer shapes or layout to utilize more compute engines or leverage optimized kernel implementation";

    let description = [{
        AI-generated summary

        Adjusts layer shapes or layouts via ShapeCast to utilize more compute engines and
        leverage optimized kernel implementations.
        Supported Optimizations:
        - Softmax: Adjust shape for axis=0 optimization and multi-SHAVE utilization
        - Gelu, Convert & Swish: Gather dimensions on tile axis for multi-SHAVE/multi-cluster
          utilization, avoiding Clustering strategy due to batch size
        - Multiply: Gather dimensions on tile axis for multi-SHAVE/multi-cluster utilization
        - MVN: Fuse batch dimension into channel dimension (batch-to-channel reshape)
          for multi-SHAVE optimization when batch > 1 and layout is NCHW
        - Reduce ops (ReduceMin, ReduceMax, ReduceMean, ReduceSum, ReduceProd, ReduceL1,
          ReduceL2, ReduceLogicalAnd, ReduceLogicalOr): Gather dimensions for multi-SHAVE
          utilization when batch > 1
        - NCEPermute: Ensure sufficient height dimension for multi-cluster split
        - NCEMatMul: Balance H and W dimensions via factorization for improved DPU
          utilization
        - NCEAveragePool: Reshape batch dimension into spatial dimensions when batch > 1
          to enable HW execution with aligned channels
    }];

    let constructor = "vpux::VPU::createAdjustForOptimizedLayersPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// SplitRealDFTOpsPass
//

def SplitRealDFTOps : PassBase<"split-real-dft-ops", "vpux::FunctionPass"> {
    let summary = "Replace RDFT and IRDFT operations with a subgraph of smaller operations";

    let description = [{
        AI-generated summary

        Decomposes DFT-family operations into computational subgraphs with precomputed
        twiddle factor constants:
        - VPU.RDFT  -> VPU.RDFTUncutOp + VPU.SliceOp (cuts symmetric part)
        - VPU.IRDFT -> VPU.IDFTOp (all axes except last) + VPU.IRDFTLastAxisOp
        - VPU.DFTOp and VPU.IDFTOp -> same op type recreated with an attached
          twiddle factor constant tensor (root-of-unity complex multiplicative
          coefficients computed per-axis)
        Twiddle factors are generated with precision matching the output element type
        (FP16 or FP32). The sign of the angle constant is positive for inverse transforms
        (IDFT, IRDFT) and negative for forward transforms (DFT, RDFT).
    }];

    let constructor = "vpux::VPU::createSplitRealDFTOpsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// InsertIdentityPoolBetweenD2SAndConv
//

def InsertIdentityPoolBetweenD2SAndConv : PassBase<"insert-identity-pool-between-d2s-and-conv", "vpux::FunctionPass"> {
    let summary = "Insert an identity NCE average pool between DepthToSpace and convolution users";

    let description = [{
        Inserts a 1x1 identity VPU.NCE.AveragePool between VPU.DepthToSpace and its users when
        at least one user is a VPU.NCE.Convolution with a non-1x1 kernel. All DepthToSpace users
        are redirected through the identity pool so they can be handled as a single VF producer.

        This is an intentional workaround for incompatible VF distribution requirements. DepthToSpace
        requires spatial tiles to satisfy its block-size alignment, while a non-1x1 convolution adds
        input halo regions that can violate that alignment. The identity pool separates these constraints
        so Vertical Fusion can distribute the operations independently.

        The pass runs only when the module is configured as power optimized, since the extra pool pays
        off only for the power-oriented vertical fusion objective.
    }];

    let constructor = "vpux::VPU::createInsertIdentityPoolBetweenD2SAndConvPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// DecomposeMVN
//

def DecomposeMVN : PassBase<"decompose-mvn", "vpux::FunctionPass"> {
    let summary = "Decompose MVN into 3 separate tiled functions";

    let description = [{
        Decomposes VPU.MVNOp into 3 separate tiled ops:
                IN -> MVN -> OUT
            becomes:
                IN -> MVN1SumOp -> MVN1MeanVarOp -> MVN1NormalizeOp -> OUT
                    \_____________________________/

        Fires unconditionally when the input does not fit in CMX (canDecomposeMVN).

        With forceDecompose=true (opt-in constructor parameter, defaulted false so existing
        callers are unaffected), also decomposes MVN ops that already fit in CMX, when all of
        the following hold; otherwise the CMX-fitting op is left untouched:
        - input layout is NHWC
        - element type is f16 or bf16
        - channel count is at least VPU_CHANNEL_ALIGNMENT per tile
        - channel count is divisible by VPU_CHANNEL_ALIGNMENT (required by NCE.MaxPool)
        - tensor size is at least ceil(total CMX / number of tiles)
        This exists so a downstream pass (RunMVNNormalizeOnDPU) can convert the resulting
        MVN1NormalizeOp to a DPU NCE.MaxPool even for CMX-fitting MVN, which the pass would
        otherwise never produce for such ops. Enabled by default on NPU50XX+ (NPU50XX, NPU60XX).
        Ops decomposed this way have MVN1NormalizeOp.from_force_decompose set to true,
        distinguishing them from MVN1NormalizeOps produced by the ordinary CMX-overflow
        decomposition.
    }];

    let constructor = "vpux::VPU::createDecomposeMVNPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// ApplyTilingMVN1Sum
//

def ApplyTilingMVN1Sum : PassBase<"apply-tiling-mvn1sum", "vpux::FunctionPass"> {
    let summary = "Tiling for mvn1_sum op";

    let description = [{
        AI-generated summary

        Applies tiling to MVN1SumOp using two rewrite patterns:

        - **MVN1SumCorrectHeight**: Adjusts the input height of MVN1SumOp to ensure alignment
           constraints are met before tiling.

        - **MVN1SumTiling**: Tiles the MVN1SumOp along the height dimension. Standard output-first
           back-inference tiling cannot be used because the output tensor shape is NxCx2 (and can be
           as small as 1x1x2), making back-inference impossible. Instead, the pass tiles on the input
           side directly. Supports both ISOLATED and PREFETCH tiling modes.

        MVN1MeanVarOp does not need tiling because its tensor shape is NxCx2.
    }];

    let constructor = "vpux::VPU::createApplyTilingMVN1SumPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];

    let options = [
        Option<
            "tilingMode", "tiling-mode",
            "std::string", [{"PREFETCH"}],
            "[Optional] Set tiling mode as `ISOLATED` or `PREFETCH`"
        >
    ];
}

//
// ComputeNCEInputWorkloads
//

def ComputeNCEInputWorkloads : PassBase<"compute-nce-input-workloads", "vpux::FunctionPass"> {
    let summary = "Compute input workloads start/end";

    let description = [{
        This pass will compute the input workloads start/end for each VPU.DPU.WorkloadOp, based on
        the output workloads' start/end.

        For arch 40XX, in cases where there are multiple consumers with different halo requirements
        from the parent op, we can select the largest halo size for the parent op, but we need to set
        the input workloads accordingly in the consumer ops.

        For example, an NCE op needs to have its input start at offset X on height to be able to compute
        its first output line. Due to kernel requirements, another NCE op that shares the same parent needs
        to have its input start at X - 2 height line. This situation can be resolved by having the previous
        NCE op put its output starting with line X - 2 and have the first NCE op set its inStart = 2.
    }];

    let constructor = "vpux::VPU::createComputeNCEInputWorkloadsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// MoveConvertAroundViewLikeOps
//

def MoveConvertAroundViewLikeOps : PassBase<"move-convert-around-viewlike-ops", "vpux::FunctionPass"> {
    let summary = "Move ConvertOp around Viewlike ops";

    let description = [{
        This is the base pass which contains all rewriters for moving convertOp around in the IR
        MoveConvertAfterPermuteCast -> Moves ConvertOp after PermuteCast so we can fuse the CopyOp and ConvertDMAOp and avoid DDR DMAs
        MoveConvertAfterShapeCast -> Moves ConvertOp after ShapeCastOp so we can fuse the CopyOp and ConvertDMAOp and avoid DDR DMAs
        MoveConvertBeforeAffineReshape -> Moves ConvertOp before AffineReshape with all 4 Dims
        MergeConvertBeforeSliceBranches -> Merges >=8 per-branch Converts after an AffineReshape/Slice fan-out
            into a single Convert before the AffineReshape, when doing so does not increase converted elements
            and makes the Convert eligible for multi-SHAVE tiling
    }];

    let constructor = "vpux::VPU::createMoveConvertAroundViewLikeOpsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// ConvertVPUOpsToUpstreamOps
//

def ConvertVPUOpsToUpstreamOps : PassBase<"convert-vpuops-to-upstream", "vpux::ModulePass"> {
    let summary = "Converts VPU operations to equivalent ones in MLIR upstream";

    let description = [{
        The pass converts operations in the compiler which might be represented as
        existing operations from MLIR upstream taking into consideration possible restrictions.
        For instance:
        VPU.SliceOp -> tensor.extract_slice (applicable for not sparse tensors only)
    }];

    let constructor = "vpux::VPU::createConvertVPUOpsToUpstreamOpsPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::tensor::TensorDialect"
    ];
}

//
// MoveTensorOpsToCMX
//

def MoveTensorOpsToCMX : PassBase<"move-tensor-ops-to-cmx", "vpux::FunctionPass"> {
    let summary = "Move tensor dialect operations to CMX";

    let description = [{
        Pass does the following transformations:
        - Move tensor.Pad operation which was moved outside due to SCF tiling support to CMX.
        - Swap tensor.cast feeding into tensor.insert_slice with its Copy op predecessor.
    }];

    let constructor = "vpux::VPU::createMoveTensorOpsToCMXPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::tensor::TensorDialect"
    ];
}

//
// RestorePadAttrAfterSCFTiling
//

def RestorePadAttrAfterSCFTiling : PassBase<"restore-tensor-pad-after-scf-tiling", "vpux::FunctionPass"> {
    let summary = "Restores tensor padding after SCF tiling";

    let description = [{
        In the HostCompile pipeline, the SCF tiling pass removes the padding attribute from convolution operations
        and replaces the implicit padding with explicit padding operations. Before outlining NCE operations in the
        host pipeline, we need to fold the padding into corresponding operations to avoid costly compute splits between
        NPU and CPU. This pass restores the padding information for convolution operations and removes tensor.pad operations.

    }];

    let constructor = "vpux::VPU::createRestorePadAttrAfterSCFTilingPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::tensor::TensorDialect",
        "mlir::arith::ArithDialect",
        "mlir::scf::SCFDialect",
    ];
}

//
// ConvertTensorPadToVPUPad
//

def ConvertTensorPadToVPUPad : PassBase<"convert-tensor-pad-to-vpu-pad", "vpux::FunctionPass"> {
    let summary = "Convert the SCF-tiling tensor.pad subset into VPU.Pad";

    let description = [{
        Converts `tensor.pad` (CONSTANT mode, static low/high padding, static or bounded-dynamic
        input) into `VPU.Pad` so padding lowers through the existing VPU.Pad infrastructure
        (dynamic/bounds/SW-kernel support + bufferization) instead of a tensor.pad-specific
        bufferization that materialized generic linalg ops.

        The rewrite is best effort: a pad outside the supported subset is left untouched and keeps
        its tensor bufferization path. Pure-host functions are skipped entirely. A `nofold`
        pad whose source and result types are equal is excluded, because `VPU::PadOp::fold` would
        remove exactly the op `nofold` must preserve.

        The pass is architecture agnostic and is scheduled once, in the DefaultHW pipeline under
        scf-tiling after the NCE workloads pipeline. The device flow keeps tensor.pad explicit
        through workloads-for-nce-ops-scf and move-tensor-ops-to-cmx, and full-unroll-scf-loop makes
        further pad amounts static, so that is the last rewrite point before bufferization.
    }];

    let constructor = "vpux::VPU::createConvertTensorPadToVPUPadPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::tensor::TensorDialect"
    ];
}

//
// FlashSDPATiling
//

def FlashSDPATiling : PassBase<"flash-sdpa-tiling", "vpux::FunctionPass"> {
    let summary = "Tiles VPU.FlashSDPA on heads, Query sequence length and Key/Value sequence length";

    let description = [{
        Tiles VPU.FlashSDPA operation, reserving memory for pipelined Query tiles and,
        when the Key/Value sequence is unrolled, for prefetched KV blocks.

        The pass first annotates each operation with the transient head_tile_size, kv_num_tiles and
        q_num_tiles attributes, then applies three stages in order.
        The head tiling stage consumes head_tile_size and splits the op on the Heads (C) dimension.
        A tile normally holds one whole GQA group, and a group-aligned subset of one group when that
        is what it takes to fit CMX with the Query pipelining reservation.
        KV unrolling consumes kv_num_tiles before Query sequence tiling consumes q_num_tiles,
        producing Query tiles for each KV block. The resulting nesting is head, then KV block, then
        Query tile, with Query tiles innermost to match the CMX reservation for pipelining
        consecutive Q tiles. Decoder models have one Query tile, so the nesting reduces to head
        followed by KV blocks. KV unrolling slices
        FlashSDPA along the Key/Value sequence length. In the decode case (target
        sequence length 1) the CMX estimate reserves one extra KV block of Key and Value. That
        reservation makes a single full-KV block stop fitting, so the pass splits the Key/Value
        sequence, and it leaves room for the scheduler to prefetch the next block's Key and Value
        while the current block computes, overlapping block DMA with block compute instead of
        serializing them. Prefill keeps the tightest KV fit because its Query-tile loop already
        reuses each KV block across Q tiles.
        Newly assigned head tiles receive separate tiling loop indices so loop allocation can schedule
        each head's KV and Query pipeline independently; preassigned loop indices are preserved.
        When head tiling introduces a removable concat/view/slice running-state chain, the pass
        bypasses it, then reorders each original loop group into head-major KV chains while
        preserving SSA dominance.
    }];

    let constructor = "vpux::VPU::createFlashSDPATilingPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

// FuseLastViewLikeOp
//

def SCFFuseLastViewLikeOp : PassBase<"scf-fuse-last-viewlike-op", "vpux::FunctionPass"> {
    let summary = "Fuses the last view-like op into the preceding scf.for loop";

    let description = [{
        View-like ops placed after the last compute op in an scf.for loop will remain outside
        of it after the SCF VF pass. That will however lead to errors later on.

        This pass takes the final view-like ops and integrates them into the scf.for loop by
        cloning the operation inside the loop body before the insert_slice, updating offsets and
        sizes as needed, and adapting the loop's iter_args and result types.

        Currently supported view-like ops: PermuteCast, Slice, and QuantizeCast.
        The pass handles arbitrarily nested scf.for loops.
    }];

    let constructor = "vpux::VPU::createSCFFuseLastViewLikeOpPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect"
    ];
}

//
// AdjustBlockSizeForScfTiling
//

def AdjustBlockSizeForScfTiling : PassBase<"adjust-block-size-for-scf-tiling", "vpux::ModulePass"> {
    let summary = "Adjusts block sizes for SCF tiling";

    let description = [{
        In the Host dynamism approach, the ApplyTiling pass tiles over output tensor dimensions using scf.for loops.
        The resulting block sizes for output and input tensors may not have fixed sizes, depending on the tensor dimensions
        and step sizes. This pass adjusts the block sizes for input and output tensors to static sizes by backtracking the
        index for the last tile.

        Backtracking requires every dynamic output dimension to hold at least one full tile (step size). By default the
        pass emits a runtime `cf.assert` for this requirement before the loop nest.

        With `enable-sub-tile-fallback` the assert is replaced by a runtime dispatch: the outermost scf.for of a loop nest
        is wrapped into `scf.if`, whose condition is the OR over all dynamic output dimensions of `dim < step`. The `then`
        branch holds a clone of the original loop nest taken before any block-size adjustment; every `func.call` in it
        targets a dedicated clone of the callee named `<callee>_sub_tile` (uniquified when the name is taken), which keeps
        dynamic operand types. The `else` branch holds the adjusted loop nest with static tile sizes. Loops in the `then`
        branch and the cloned kernels are marked with the `sub_tile_fallback` attribute so that later static-shape
        legalization passes skip them.

        ```mlir
        %is_sub_tile = arith.cmpi slt, %dim, %step : index
        %result = scf.if %is_sub_tile -> (tensor<...>) {
          %r = scf.for ... {sub_tile_fallback} { ... func.call @kernel_sub_tile(...) ... }
          scf.yield %r
        } else {
          %r = scf.for ... { ... func.call @kernel_dims_W_cases_2(...) ... }
          scf.yield %r
        }
        ```
    }];

    let constructor = "vpux::VPU::createAdjustBlockSizeForScfTilingPass()";

    let options = [
        Option<
            "enableSubTileFallback", "enable-sub-tile-fallback",
            "bool", "false",
            "Route dynamic output dimensions smaller than the tile step to a dedicated dynamic kernel instead of asserting at runtime"
        >
    ];

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::tensor::TensorDialect",
        "mlir::arith::ArithDialect",
        "mlir::scf::SCFDialect",
        "mlir::cf::ControlFlowDialect",
    ];
}


//
// UnrollSCFLoop
//

def UnrollSCFLoop : PassBase<"unroll-scf-loop", "vpux::ModulePass"> {
    let summary = "Unrolls SCF loops";

    let description = [{
        Unrolls scf.for loops by a specified unroll factor.
        This optimization can improve performance by reducing loop overhead.
        The pass is used in the HostCompile pipeline.

        Option priority: loop-unroll-factor takes precedence over auto-unrolling-mode.
        For each dimension, if the manual factor from loop-unroll-factor is > 1 it is used
        directly. Auto-unrolling is applied only for dimensions where the manual factor is <= 1.

        Auto-unrolling factor selection:
        - Dynamic shapes with upper bounds: factor = max trip count derived from tensor bounds. The
          runtime trip count may be smaller, so residual iterations are covered by cascade stages /
          epilogue.
        - Static shapes: factor = fullTiles / maxDpuTiles,
          where fullTiles = (ub - lb) / step counts only complete source tiles and maxDpuTiles is
          the platform maximum. The main stage runs once per DPU tile over full tiles; a partial
          tail tile and any remaining full tiles fall into the residual loop, and cascade stages
          are not applied in that case. This keeps the tail out of the merged main loop, whose
          HostCompile body is expected to be a single Core.NestedCall or an scf.index_switch
          selecting that call. Factors that would leave the main loop with a single iteration are
          rejected, since such a loop is promoted to straight-line code and skips kernel merging.
        Static residual loops run either zero or at least two iterations. The main loop is marked
        no_await_all and its command list is submitted after the residual loop (no_reset_cmdlist),
        but canonicalization promotes a single-iteration loop to straight-line code and drops these
        attributes. When the residual loop would run a single iteration, one more main-loop
        iteration (unroll-factor trips) is moved into it.
        With cascaded unrolling on a static loop without a partial tail, a stage is skipped when it
        would run fewer than two iterations or leave fewer than two iterations to the next loop.
        Dynamic loops are not affected by these static-loop rules.

        The pass takes an unroll factor for each tensor dimension (N, C, H, W) and unrolls
        loops accordingly. Post unrolling,  tensor extract_slice and insert_slice operations
        within the loop body are optimized using VPU Slice and Concat operations and fused into NPU
        kernel functions where applicable.

        Example:
        Before unrolling with unroll-factor=[1, 1, 2, 1]:
        ```mlir
        %result = scf.for %i = %c0 to %c8 step %c1 iter_args(%arg = %init) -> tensor<1x16x8x32xf16> {
            %slice = tensor.extract_slice %input[0, 0, %i, 0] [1, 16, 1, 32] [1, 1, 1, 1]
            %processed = VPU.SomeOp %slice : tensor<1x16x1x32xf16> -> tensor<1x16x1x32xf16>
            %updated = tensor.insert_slice %processed into %arg[0, 0, %i, 0] [1, 16, 1, 32] [1, 1, 1, 1]
            scf.yield %updated : tensor<1x16x8x32xf16>
        }
        ```

        After unrolling (H dimension unrolled by factor 2):
        ```mlir
        %result = scf.for %i = %c0 to %c8 step %c2 iter_args(%arg = %init) -> tensor<1x16x8x32xf16> {
            // First iteration (i)
            %slice0 = tensor.extract_slice %input[0, 0, %i, 0] [1, 16, 1, 32] [1, 1, 1, 1]
            %processed0 = VPU.SomeOp %slice0 : tensor<1x16x1x32xf16> -> tensor<1x16x1x32xf16>
            %updated0 = tensor.insert_slice %processed0 into %arg[0, 0, %i, 0] [1, 16, 1, 32] [1, 1, 1, 1]

            // Second iteration (i+1)
            %i_plus_1 = arith.addi %i, %c1 : index
            %slice1 = tensor.extract_slice %input[0, 0, %i_plus_1, 0] [1, 16, 1, 32] [1, 1, 1, 1]
            %processed1 = VPU.SomeOp %slice1 : tensor<1x16x1x32xf16> -> tensor<1x16x1x32xf16>
            %updated1 = tensor.insert_slice %processed1 into %updated0[0, 0, %i_plus_1, 0] [1, 16, 1, 32] [1, 1, 1, 1]

            scf.yield %updated1 : tensor<1x16x8x32xf16>
        }
        ```

        Post-processing optimization using VPU operations:
        ```mlir
        %result = scf.for %i = %c0 to %c8 step %c2 iter_args(%arg = %init) -> tensor<1x16x8x32xf16> {
            // Extract a slice covering two H elements
            %slice0 = tensor.extract_slice %input[0, 0, %i, 0] [1, 16, 2, 32] [1, 1, 1, 1]

            // Further extract single H slices using VPU.Slice
            %slice0_view = VPU.Slice %input [0, 0, 0, 0] [1, 16, 1, 32] : tensor<1x16x8x32xf16> to tensor<1x16x1x32xf16>
            %slice1 = VPU.Slice %input [0, 0, 1, 0] [1, 16, 1, 32] : tensor<1x16x8x32xf16> to tensor<1x16x1x32xf16>

            // Process slices (potentially fused into NPU kernel)
            %processed0 = VPU.SomeOp %slice0_view : tensor<1x16x1x32xf16> -> tensor<1x16x1x32xf16>
            %processed1 = VPU.SomeOp %slice1 : tensor<1x16x1x32xf16> -> tensor<1x16x1x32xf16>

            // Concatenate processed slices using VPU.Concat
            %combined = VPU.Concat(%processed0, %processed1) {axis = 2 : i64} :
            tensor<1x16x1x32xf16>, tensor<1x16x1x32xf16> -> tensor<1x16x2x32xf16>

            // Insert combined result back into output tensor
            %updated = tensor.insert_slice %combined into %arg[0, 0, %i, 0] [1, 16, 2, 32] [1, 1, 1, 1]

            scf.yield %updated : tensor<1x16x8x32xf16>
        }
    ```
    }];

    let constructor = "vpux::VPU::createUnrollSCFLoopPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::tensor::TensorDialect",
        "mlir::arith::ArithDialect",
        "mlir::scf::SCFDialect",
        "mlir::cf::ControlFlowDialect",
    ];

    let options = [
        Option<
            "loopUnrollFactor", "loop-unroll-factor",
            "std::string", [{"1,1,1,1"}],
            "Loop unroll factor for the SCF loop"
        >,
        Option<
            "enableCascadedUnrolling", "enable-cascaded-unrolling",
            "bool", "true",
            "Enables cascaded multi-stage loop unrolling with progressively decreasing unroll factors. "
            "Instead of a single unrolling pass, the compiler applies multiple unrolling stages, "
            "where each stage's epilogue becomes the input for the next stage with a smaller factor. "
            "This technique reduces the number of residual (non-unrolled) iterations at the cost of "
            "generating larger code. Works transparently for both static and dynamic loop bounds."

            "Algorithm: Given an initial unroll factor N, generates a sequence of factors by "
            "successive division by 2: N, N/2, N/4, ..., until factor reaches 1."
            "Each stage:"
            "1. Creates a loop with current factor (step = base_step x factor)"
            "2. Marks it with 'unrolled-factor' attribute"
            "3. Generates corresponding merged NPU kernel function"
            "4. Passes remaining iterations to next stage as epilogue"

            "Example with loop-unroll-factor=1,1,10,1 (unroll H dimension by factor 10):"
            "  Input: Loop iterating H=0..X with step=47 (e.g., X=1024)"
            "  Stage 1 - Factor 10: Loop(0..X-X%470, step=470) {'unrolled-factor'=10}"
            "    → Calls merged_vpu_func_0 with 470xW tensor (contains 10 slices of 47XW)"
            "  Stage 2 - Factor 5: Loop(X-X%470..X-X%94, step=235) {'unrolled-factor'=5}"
            "    → Calls merged_vpu_func_1 with 235xW tensor (contains 5 slices of 47xW)"
            "  Stage 3 - Factor 2: Loop(X-X%94..X-X%47, step=94) {'unrolled-factor'=2}"
            "    → Calls merged_vpu_func_2 with 94xW tensor (contains 2 slices of 47xW)"
            "  Residual: Loop(X-X%47..X, step=47) [no unrolling]"
            "    → Calls main_func_static with 47xW tensor (single iteration)"

            "Benefits: Significantly reduces residual loop iterations, improving performance "
            "for both cases:"
            " - static loops (when iteration count doesn't divide evenly by unroll factor) "
            " - dynamic loops (with runtime-determined upper bounds). "

            "Trade-off: Increases compiled code size due to multiple specialized kernel functions."
        >,
        Option<
            "autoUnrollingMode", "auto-unrolling-mode",
            "vpux::AutoUnrollingMode", "vpux::AutoUnrollingMode::DISABLED",
            "Auto-unrolling mode controlling which loop nesting levels are unrolled automatically. "
            "Accepted values: disabled | inner | outer | all | biggest. "
            "disabled - no auto-unrolling. "
            "inner - unroll innermost loops; outer loops skipped when inner already carries 'unrolled-factor'. "
            "outer - unroll outermost loops; inner loops skipped when any ancestor loop in the candidate set has unroll factor > 1. "
            "all - unroll all loops without anti-nesting guard. "
            "biggest - unroll only the loop with the largest auto-assigned factor; skip all others. "
            "Nesting guard (active for all non-disabled modes unless manual factors are supplied): "
            "see mode description above. ",
            [{::llvm::cl::values(
                clEnumValN(vpux::AutoUnrollingMode::DISABLED, "disabled", "Auto-unrolling off"),
                clEnumValN(vpux::AutoUnrollingMode::INNER, "inner",
                           "Unroll innermost loops; skip outer if inner already unrolled"),
                clEnumValN(vpux::AutoUnrollingMode::OUTER, "outer",
                           "Unroll outermost loops; skip inner if parent loop will be unrolled"),
                clEnumValN(vpux::AutoUnrollingMode::ALL, "all",
                           "Unroll all loops without anti-nesting guard"),
                clEnumValN(vpux::AutoUnrollingMode::BIGGEST, "biggest",
                           "Unroll only the loop with the largest auto-assigned factor")
            )}]
        >,
        Option<
            "enableBacktrackingBeyondResidualKernel", "enable-backtracking-beyond-residual-kernel",
            "bool", "false",
            "Enables an optional tail-overlap branch for cascaded loop unrolling. When the remaining "
            "deficit is small enough, the pass can keep a larger kernel stage alive and backtrack it "
            "instead of descending to smaller cascaded factors."
        >,
        Option<
            "tailOverlapBacktrackMarginPercent", "tail-overlap-backtrack-margin-percent",
            "int64_t", "15",
            "Allowed deficit for tail-overlap backtracking as a percentage (0..100) of one overlap tile step. "
            "The pass avoids relying on uncertain compile-time heuristics here, because the true tail "
            "extent is only known at runtime; when the runtime shortfall is within this margin, the "
            "current stage can absorb the tail instead of falling through to smaller cascade stages."
        >
    ];
}

//
// FullUnrollSCFLoop
//

def FullUnrollSCFLoop : PassBase<"full-unroll-scf-loop", "vpux::ModulePass"> {
    let summary = "Unrolls SCF loops";

    let description = [{
        Fully unroll scf loops to operations supported in NPU compiler

        For instance:

        %result = scf.for %i = %c0 to %c8 step %c2 iter_args(%arg = %init) -> tensor<1x16x8x32xf16> {
            %slice = tensor.extract_slice %input[0, 0, %i, 0] [1, 16, 1, 32] [1, 1, 1, 1]
            %processed = VPU.SomeOp %slice0 : tensor<1x16x1x32xf16> -> tensor<1x16x1x32xf16>
            %updated = tensor.insert_slice %processed0 into %arg[0, 0, %i, 0] [1, 16, 1, 32] [1, 1, 1, 1]

            scf.yield %updated1 : tensor<1x16x8x32xf16>
        }

        will be unrolled to

        %slice0 = tensor.extract_slice %input[0, 0, 0, 0] [1, 16, 1, 32] [1, 1, 1, 1]
        %processed0 = VPU.Op %slice0 : tensor<1x16x1x32xf16> -> tensor<1x16x1x32xf16>
        %updated0 = tensor.insert_slice %processed0 into %arg[0, 0, 0, 0] [1, 16, 1, 32] [1, 1, 1, 1]

        %slice1 = tensor.extract_slice %input[0, 0, 1, 0] [1, 16, 1, 32] [1, 1, 1, 1]
        %processed1 = VPU.Op %slice1 : tensor<1x16x1x32xf16> -> tensor<1x16x1x32xf16>
        %updated1 = tensor.insert_slice %processed1 into %updated0[0, 0, 1 0] [1, 16, 1, 32] [1, 1, 1, 1]

        after unrolling and IR simplifications mlir upstream operations will be converted to
        NPU Compiler ops

        tensor.extract_slice -> Slice
        tensor.insert_slice -> Concat

    ```
    }];

    let constructor = "vpux::VPU::createFullUnrollSCFLoopPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::tensor::TensorDialect",
        "mlir::arith::ArithDialect",
        "mlir::scf::SCFDialect"
    ];
}

//
// RunMVNNormalizeOnDPU
//

def RunMVNNormalizeOnDPU : PassBase<"run-mvn-normalize-on-dpu", "vpux::FunctionPass"> {
    let summary = "Run MVN normalize on DPU instead of SHAVE";

    let description = [{
        Replaces VPU.MVN1NormalizeOp with DPU-executable operations, keeping data CMX-resident
        on an all-DPU chain and avoiding SW kernel dispatch overhead:
           - Extracts pre-computed mean and scale from the meanVar input via VPU.SliceOp
           - Computes bias (negated mean) via VPU.NCEEltwiseOp (multiply by -1)
           - Converts scale/bias to fp32 via a DPU identity NCE.MaxPool (scale=1.0, bias=0.0
             weight table), not a SW Convert -- see convertToFp32ViaIdentityMaxPool
           - Builds a weights table (sparsity pointers, scale, bias) via VPU.ConcatOp
           - Replaces the original op with VPU.NCEMaxPoolOp (1x1 kernel) that applies
             per-channel scale and bias on the DPU
           Only fires when all of the following hold; otherwise the op is left on SHAVE:
           - from_force_decompose is set (this op came from DecomposeMVN's forceDecompose
             path -- see DecomposeMVN); ops from the ordinary CMX-overflow decompose path
             are already SHAVE-efficient and are left unconverted
           - input layout is NHWC and element type is f16 or bf16
           - the original (pre-flatten) MVN input was not 1D (orig_shape W > 1)
    }];

    let constructor = "vpux::VPU::createRunMVNNormalizeOnDPUPass()";
}

//
// SCF Loop Analysis and Debug
//

def SCFLoopAnalysisAndDebug : PassBase<"scf-loop-analysis-and-debug", "vpux::ModulePass"> {
    let summary = "Provides static analysis and debug information for SCF loops";

    let description = [{
        This pass performs comprehensive static analysis of SCF (Structured Control Flow) loop hierarchies
        and generates detailed debug output to help understand loop behavior and optimization opportunities.

        The pass outputs detailed debug information including:
        - Operation hierarchy with proper nesting levels
        - Iteration ranges and stable operation states for each interval
        - Evaluated tensor slice sizes and padding values across loop iterations
        - Consolidated interval groups showing which patterns can be merged

        This analysis is crucial for debugging SCF tiling transformations and understanding
        how tensor operations behave across different loop iterations before optimization passes.

        Runtime Analysis Attributes:
        - `upperbound` attribute on scf.for operations: Specifies the runtime upper bound value for
          dynamic loop ranges. Without the attribute set, the upper bound value is obtained from the bounds attribute
          on the dynamic tensor.
          Example: scf.for %i = %c0 to %dim step %c90 {upperbound=1440}

        - `analyze` attribute on operations: Marks specific operations (affine.max, affine.min,
          affine.apply, arith ops) for detailed value tracking and evaluation across loop iterations.
          The analyzer computes and displays all unique result values for marked operations, helping
          identify patterns and optimization opportunities.
          Example: %result = affine.max affine_map<(d0) -> (d0 - 1, 0)>(%iv) {analyze="op1"}
    }];

    let constructor = "vpux::VPU::createSCFLoopAnalysisAndDebugPass()";

    let dependentDialects = [
        "vpux::VPU::VPUDialect",
        "mlir::scf::SCFDialect",
        "mlir::tensor::TensorDialect"
    ];
}

//
// ConvertTileWithEltwiseToNCEPool
//

def ConvertTileWithEltwiseToNCEPool : PassBase<"convert-tile-with-eltwise-to-nce-pool", "vpux::FunctionPass"> {
    let summary = "Convert Tile + NCE.Eltwise broadcasts to NCE.MaxPool scale/bias tables";

    let description = [{
        Converts a spatially broadcast per-channel FP tensor followed by NCE.Eltwise
        ADD or MULTIPLY into an NCE.MaxPool with per-channel scale or bias data.

        The transformation is supported only on NPU50XX and newer platforms. NPU37XX
        and NPU40XX are excluded because NCE.MaxPool does not support per-channel
        scale/bias there.

        The generated weight-table representation depends on the target architecture.
    }];

    let constructor = "vpux::VPU::createConvertTileWithEltwiseToNCEPoolPass()";

    let dependentDialects = [
        "vpux::Const::ConstDialect",
        "vpux::VPU::VPUDialect",
    ];
}

//
// AddKernelsForOverlappingEdgeTiles
//

def AddKernelsForOverlappingEdgeTiles : PassBase<"add-kernels-for-overlapping-edge-tiles", "vpux::ModulePass"> {
    let summary = "Adds the kernels of the overlapping edge tiles of a dim whose runtime size is in the 2-tile low "
                  "resolution range";

    let description = [{
        AdjustBlockSizeForScfTiling computes a dim whose runtime size D is in S < D <= S + halo (S is the loop step)
        with two FULLBLK tiles: tile 0 at 0 and tile 1 at bt = D - S, both with full pads. It marks such a dim with a
        `vpux.lowres` loop attribute, the pre-loop low resolution predicate with `vpux.lowres_pred`, and the input
        slices of the FULLBLK cases with `vpux.lowres_slice`.

        A low resolution tile runs only in a loop whose step is S (not unrolled, or the residual loop of UnrollSCF).
        For each such loop the pass:
        - sets the offset of the tagged FULLBLK input slices on the dim to bt, the offset of the output tile;
        - adds a tile-1 case for every FULLBLK case of the dispatch switch. It calls a clone of the kernel that takes
          the accumulator part [bt, bt + O_l) as one more input (the outputs of tile 0) and returns
          concat(that part, its own outputs [O_l, S)): O_l outputs at the start of a tile computed with full left pad
          are invalid. The selector adds a case offset when the predicate is set and bt != 0. The switch keeps one
          result and the output insert is unchanged.
        Unrolled main loops (step f * S) never run a low resolution tile and are not changed. The tags are removed.

        This pass must run after the UnrollSCF pass
    }];

    let constructor = "vpux::VPU::createAddKernelsForOverlappingEdgeTilesPass()";

    let dependentDialects = [
        "mlir::tensor::TensorDialect",
        "mlir::arith::ArithDialect",
        "mlir::scf::SCFDialect",
        "mlir::func::FuncDialect",
        "vpux::VPU::VPUDialect",
    ];
}
