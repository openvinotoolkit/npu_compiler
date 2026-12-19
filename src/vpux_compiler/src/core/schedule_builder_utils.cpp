//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/core/schedule_builder_utils.hpp"
#include "vpux/compiler/core/cost_model_utils.hpp"
#include "vpux/compiler/core/types/quantile_types/types.hpp"
#include "vpux/compiler/dialect/VPU/utils/manual_strategy_utils.hpp"
#include "vpux/compiler/dialect/VPUIP/IR/dialect.hpp"
#include "vpux/compiler/dialect/VPUIP/IR/ops.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/async_dialect_utils.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/utils.hpp"
#include "vpux/compiler/utils/analysis.hpp"
#include "vpux/compiler/utils/async_dialect_utils.hpp"
#include "vpux/compiler/utils/dma.hpp"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Support/JSON.h>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <utility>
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "vpux/compiler/dialect/config/IR/resources.hpp"
#include "vpux/utils/core/developer_build_utils.hpp"
#include "vpux/utils/logger/logger.hpp"

using namespace vpux;

namespace {
constexpr size_t GQC_INPUTS_PER_SLICE = 4;
constexpr size_t GQC_ACCUMULATING_INPUTS_PER_SLICE = GQC_INPUTS_PER_SLICE + 1;

VPURT::TaskQueueType getQueueType(mlir::async::ExecuteOp execOp) {
    VPURT::TaskQueueType queueType = {};
    queueType.type = VPUIP::getExecutorType(execOp);

    if (auto dmaTask = VPUIP::getDmaTypeOp(execOp)) {
        queueType.id = getDMAQueueIdEncoding(dmaTask.getChannelType());
    }
    return queueType;
}

AllocationType getAllocationType(mlir::async::ExecuteOp execOp, bool hasValidDep) {
    if (VPUIP::isDmaDDR2CMX(execOp)) {
        return AllocationType::DATA_IN;
    }
    if (VPUIP::isDmaCMX2CMX(execOp)) {
        return AllocationType::DATA_UPDATE;
    }

    if (hasValidDep && VPUIP::isDmaCMX2DDR(execOp)) {
        // valid dependency needed for DMA->DMA patterns
        return AllocationType::DATA_OUT;
    }

    return AllocationType::COMPUTE;
}

std::optional<size_t> getGroupQuantCorrectionInputsPerSlice(VPUIP::SwKernelOp kernel) {
    if (!kernel.getKernelFunction().getLeafReference().getValue().starts_with("builtin_GroupQuantCorrection")) {
        return std::nullopt;
    }
    const auto inputs = kernel.getInputs();
    const auto outputs = kernel.getOutputBuffs();
    if (outputs.empty() || (inputs.size() != GQC_INPUTS_PER_SLICE * outputs.size() &&
                            inputs.size() != GQC_ACCUMULATING_INPUTS_PER_SLICE * outputs.size())) {
        return std::nullopt;
    }
    return inputs.size() / outputs.size();
}

std::pair<SmallVector<mlir::Value>, SmallVector<mlir::Value>> getOperationBuffers(mlir::async::ExecuteOp execOp,
                                                                                  AliasesInfo& aliasInfo) {
    SmallVector<mlir::Value> inBuffers;
    SmallVector<mlir::Value> outBuffers;

    auto isTargetMemType = [&](mlir::Value buf) {
        auto bufType = getAsyncValueType(buf);
        auto bufNDType = mlir::dyn_cast<vpux::NDTypeInterface>(bufType);

        if (bufNDType == nullptr) {
            return false;
        }

        return bufNDType.getMemoryKind() == VPU::MemoryKind::CMX_NN;
    };

    auto updateBufferStorage = [&](const SmallVector<mlir::Value>& buffers, SmallVector<mlir::Value>& bufferStorage,
                                   llvm::DenseSet<mlir::Value>& cache) {
        bufferStorage.reserve(bufferStorage.size() + buffers.size());
        for (const auto& buffer : buffers) {
            if (!isTargetMemType(buffer)) {
                continue;
            }
            const auto& roots = aliasInfo.getRoots(buffer);
            if (roots.size() == 1 && roots.front() == buffer) {
                if (cache.count(buffer)) {
                    continue;
                }
                cache.insert(buffer);
                bufferStorage.push_back(buffer);
            } else {
                const auto root = aliasInfo.getRoot(buffer);
                if (cache.count(root)) {
                    continue;
                }
                cache.insert(root);
                bufferStorage.push_back(root);
            }
        }
    };

    auto* bodyBlock = execOp.getBody();

    llvm::DenseSet<mlir::Value> inBuffersCache;
    llvm::DenseSet<mlir::Value> outBuffersCache;

    for (auto& innerOp : bodyBlock->getOperations()) {
        if (auto layerOp = mlir::dyn_cast<VPUIP::LayerOpInterface>(innerOp)) {
            auto inputs = VPUIP::getInputsSanitized(layerOp);
            auto outputs = layerOp.getOutputs();

            updateBufferStorage(inputs, inBuffers, inBuffersCache);
            updateBufferStorage(outputs, outBuffers, outBuffersCache);
        }
    }

    return {std::move(inBuffers), std::move(outBuffers)};
}

bool hasNonDmaDependency(ArrayRef<size_t> depInd, const llvm::DenseSet<size_t>& nonDmaOps) {
    for (auto& depIdx : depInd) {
        if (nonDmaOps.find(depIdx) != nonDmaOps.end()) {
            return true;
        }
    }
    return false;
}

std::unique_ptr<SchedulingLoop> makeSchedulingLoopFromIterations(std::vector<LoopBody> iterations, LoopType type) {
    auto loop = std::make_unique<SchedulingLoop>();
    loop->type = type;
    loop->loopBodies = std::move(iterations);
    return loop;
}

OpAllocationInfo createAllocInfo(size_t opIdx, AsyncDepsInfo& depsInfo, AliasesInfo& aliasInfo,
                                 [[maybe_unused]] Logger log) {
    auto execOp = depsInfo.getExecuteOpAtIndex(opIdx);
    const auto dependencies = depsInfo.getOpDeps(opIdx);
    // has non-dma dependency
    bool hasNonDmaDep = false;
    hasNonDmaDep = std::any_of(dependencies.begin(), dependencies.end(), [&](size_t depIdx) {
        return VPUIP::getExecutorType(depIdx, depsInfo) != config::ExecutorKind::DMA_NN;
    });

    const auto queueType = getQueueType(execOp);
    const auto consumers = depsInfo.getConsumerOps(opIdx);
    auto [inBuffers, outBuffers] = getOperationBuffers(execOp, aliasInfo);
    const auto allocationType = getAllocationType(execOp, hasNonDmaDep);

#ifdef VPUX_DEVELOPER_BUILD
    log.trace("createAllocInfo: Op {0} executor {1} type {2} inBuffers {3} outBuffers {4} "
              "deps {5} cons {6}",
              opIdx, queueType.type, toString(allocationType), inBuffers, outBuffers, dependencies, consumers);
#endif

    auto allocInfo = OpAllocationInfo(opIdx, queueType, inBuffers, outBuffers, allocationType);
    for (auto& innerOp : execOp.getBody()->getOperations()) {
        auto nceOp = mlir::dyn_cast<VPUIP::NCEClusterTaskOp>(innerOp);
        if (!nceOp) {
            continue;
        }
        // TODO: To be removed as part of E#240845
        for (auto lookup : {nceOp.getSprLookupTable(), nceOp.getPalletLookupTable()}) {
            if (lookup && mlir::cast<NDTypeInterface>(lookup.getType()).getMemoryKind() == VPU::MemoryKind::CMX_NN) {
                allocInfo.auxiliaryInputs.push_back(aliasInfo.getRoot(lookup));
            }
        }
    }
    allocInfo.cycleCost =
            execOp->hasAttr(cycleCostAttrName)
                    ? checked_cast<size_t>(mlir::cast<mlir::IntegerAttr>(execOp->getAttr(cycleCostAttrName))
                                                   .getValue()
                                                   .getSExtValue())
                    : 1;
    return allocInfo;
}

/**
 *   @name createInnerLoopsFromIterations
 *   @brief create compute regions from loop iterations based on shared dependencies and consumers
 *
 *   @param loop - vector of LoopBody representing iterations
 *   @param allLoopOperations - set of all operations inside the loop
 *   @param depsInfo - async dependencies info
 *   @param nonDmaOps - set of all non-dma operation indexes
 *   @return map of compute regions grouped by insertion points,
 *           insertion point is the first compute operation index in the loop
 *
 *   @details
 *   Algorithm:
 *   for: every iteration in the loop
 *       get global deps and cons for the iteration
 *       for every other iteration in the loop
 *           compare local buffer counts with current iteration
 *           if they match add other iteration to matching iterations
 *       create compute region from matching iterations
 *
 *   Matching criteria considerations:
 *       - Same number of compute ops per iteration
 *       - Same number of local buffers (raw and deduplicated)
 *
 *   Limitations and assumptions:
 *       - Matching criteria met for all merged iterations
 *       - Minimum number of operations in the loop: MIN_TILING_LOOP_OPS, MIN_VF_LOOP_OPS
 *       - Loops are created inplace of first compute operation in the loop
 */

llvm::DenseMap<size_t, ComputeRegionVec> createInnerLoopsFromIterations(
        ArrayRef<LoopBody> loop, llvm::DenseSet<size_t>& allLoopOperations, LoopType loopType, AsyncDepsInfo& depsInfo,
        [[maybe_unused]] llvm::DenseSet<size_t>& nonDmaOps, AliasesInfo& aliasInfo, Logger log) {
    // Precompute global deps for each iteration to avoid recomputing inside matching loop
    SmallVector<std::set<size_t>> cachedGlobalDeps(loop.size());

    for (size_t iterIdx = 0; iterIdx < loop.size(); ++iterIdx) {
        // deps
        llvm::DenseSet<size_t> loopBodyOpsIdxs;
        for (const auto& op : loop[iterIdx]) {
            loopBodyOpsIdxs.insert(op.opIdx);
        }
        std::set<size_t> loopGlobalDeps;
        for (const auto& op : loop[iterIdx]) {
            for (const auto& dep : depsInfo.getOpDepsUnordered(op.opIdx)) {
                if (loopBodyOpsIdxs.count(dep) == 0) {
                    loopGlobalDeps.insert(dep);
                }
            }
        }
        cachedGlobalDeps[iterIdx] = std::move(loopGlobalDeps);

#ifdef VPUX_DEVELOPER_BUILD
        // Log the DDR2DDR consumer cases for performance debug hints
        // DDR2DDR consumer after loop region is possible to cause schedule difference
        // This doesn't cause any real performance regression so only keep this log for developer debug
        for (const auto& op : loop[iterIdx]) {
            const auto execOp = depsInfo.getExecuteOpAtIndex(op.opIdx);
            const auto deps = depsInfo.getOpDeps(op.opIdx);
            const auto allocationType = getAllocationType(execOp, hasNonDmaDependency(deps, nonDmaOps));
            if (allocationType == AllocationType::DATA_IN || allocationType == AllocationType::DATA_UPDATE) {
                continue;
            }
            for (const auto& con : depsInfo.getConsumerOps(op.opIdx)) {
                if (loopType == LoopType::Tiling && VPUIP::isDmaDDR2DDR(depsInfo.getExecuteOpAtIndex(con))) {
                    //   COMPUTE         COMPUTE
                    //     |                |
                    // DMA(CMX2DDR)     DMA(CMX2DDR)
                    //      \            /
                    //       DMA(DDR2DDR)
                    // with loop logic such DDR2DDR DMAs are scheduled after loop
                    log.debug("DDR2DDR DMA consumer detected in loop iteration {0}/{1}", iterIdx, loop.size());
                    break;
                }
            }
        }
#endif
    }

    auto getGlobalDepsForLoop = [&](const std::vector<LoopBody>& loop, const std::set<size_t>& matchingIters) {
        // Collect all op indices across merged iterations
        llvm::DenseSet<size_t> loopOps;
        for (const auto& iteration : loop) {
            for (const auto& op : iteration) {
                loopOps.insert(op.opIdx);
            }
        }
        // Reuse cached per-iteration global deps, filter out cross-iteration references
        llvm::DenseSet<size_t> loopGlobalDeps;
        for (auto iterIdx : matchingIters) {
            for (auto dep : cachedGlobalDeps[iterIdx]) {
                if (loopOps.count(dep) == 0) {
                    loopGlobalDeps.insert(dep);
                }
            }
        }
        return loopGlobalDeps;
    };

    auto getDedupBufferCount = [](ArrayRef<mlir::Value> buffers) -> size_t {
        llvm::DenseSet<mlir::Value> uniqueBuffers;
        for (const auto& buf : buffers) {
            uniqueBuffers.insert(buf);
        }
        return uniqueBuffers.size();
    };

    // Cache compute ops for each iteration to avoid recomputing O(N^2) times inside loop
    SmallVector<SmallVector<OpAllocationInfo>> cachedComputeAllocs(loop.size());
    for (size_t i = 0; i < loop.size(); ++i) {
        cachedComputeAllocs[i].reserve(loop[i].size());
        for (const auto& op : loop[i]) {
            if (op.allocationType == AllocationType::COMPUTE || op.allocationType == AllocationType::DATA_UPDATE) {
                cachedComputeAllocs[i].push_back(op);
            }
        }
    }

    auto getComputeAlloc = [&](size_t iterationIdx) -> const SmallVector<OpAllocationInfo>& {
        VPUX_THROW_UNLESS(iterationIdx < cachedComputeAllocs.size(), "Invalid loop iteration index {0}", iterationIdx);
        return cachedComputeAllocs[iterationIdx];
    };

    log.trace("Creating compute regions from iterations = {0}", loop.size());
    // Merge individual iterations into 1D loops based on shared dependencies and consumers
    llvm::DenseMap<size_t, ComputeRegionVec> computeRegions;
    llvm::DenseSet<size_t> handledIterations;
    for (size_t currentIdx = 0; currentIdx < loop.size(); ++currentIdx) {
        if (handledIterations.count(currentIdx) > 0) {
            log.trace("handled iteration idx {0}", currentIdx);
            continue;
        }
        const auto& computeAllocVec = getComputeAlloc(currentIdx);
        // The loop is inserted at its first COMPUTE op, so an iteration made only of CMX2CMX DMAs cannot form a loop
        if (llvm::none_of(computeAllocVec, [](const OpAllocationInfo& info) {
                return info.allocationType == AllocationType::COMPUTE;
            })) {
            log.trace("skip currentIdx {0} without compute operations", currentIdx);
            continue;
        }

        // Topology of current iteration compute ops does not depend on otherIdx,
        // so cache it once per currentIdx and reuse in the nested comparison loop.
        SmallVector<BufferEqualityTopology> currentComputeTopologies;
        currentComputeTopologies.reserve(computeAllocVec.size());
        for (const auto& currentCompute : computeAllocVec) {
            currentComputeTopologies.push_back(getBufferEqualityTopology(currentCompute));
        }

        std::set<size_t> matchingIterations;
        matchingIterations.insert(currentIdx);

        // Check if any other iteration uses these deps.
        for (size_t otherIdx = 0; otherIdx < loop.size(); ++otherIdx) {
            if (handledIterations.count(otherIdx) > 0 || otherIdx == currentIdx) {
                log.trace("skip otherIdx {0}", otherIdx);
                continue;
            }
            const auto& otherComputeAllocVec = getComputeAlloc(otherIdx);
            if (computeAllocVec.size() != otherComputeAllocVec.size()) {
                log.trace("Inconsistent number of compute ops between iterations");
                continue;
            }
            bool consistentOperands = true;
            for (size_t computeIndex : irange(computeAllocVec.size())) {
                const auto& currentCompute = computeAllocVec[computeIndex];
                const auto& otherCompute = otherComputeAllocVec[computeIndex];

                // Use deduplicated counts to handle repeated operands that alias the same buffer.
                const auto currentDedupInCount = getDedupBufferCount(currentCompute.inBuffers);
                const auto currentDedupOutCount = getDedupBufferCount(currentCompute.outBuffers);
                const auto otherDedupInCount = getDedupBufferCount(otherCompute.inBuffers);
                const auto otherDedupOutCount = getDedupBufferCount(otherCompute.outBuffers);
                if (currentDedupInCount != otherDedupInCount || currentDedupOutCount != otherDedupOutCount) {
                    log.trace("skip otherIdx {0} different dedup local buffers, current in/out {1}/{2}, other in/out "
                              "{3}/{4}",
                              otherIdx, currentDedupInCount, currentDedupOutCount, otherDedupInCount,
                              otherDedupOutCount);
                    consistentOperands = false;
                    break;
                }

                // Iterations must also be isomorphic by in/out equality topology (e.g. in-place overlap).
                // Example mismatch to reject:
                //   iter A: in=[A,B], out=[C]  -> in=[0,1], out=[2]
                //   iter B: in=[X,Y], out=[X]  -> in=[0,1], out=[0]
                const auto& currentTopology = currentComputeTopologies[computeIndex];
                const auto otherTopology = getBufferEqualityTopology(otherCompute);
                if (currentTopology.inClassIds != otherTopology.inClassIds ||
                    currentTopology.outClassIds != otherTopology.outClassIds) {
                    log.trace("skip otherIdx {0} different buffer equality topology", otherIdx);
                    consistentOperands = false;
                    break;
                }
            }

            if (!consistentOperands) {
                continue;
            }

            // loops can be merged
            matchingIterations.insert(otherIdx);
        }

        if ((loopType == LoopType::VF && matchingIterations.size() < MIN_VF_LOOP_OPS) ||
            (loopType == LoopType::Tiling && matchingIterations.size() < MIN_TILING_LOOP_OPS)) {
            log.trace("skip currentIdx {0} only {1} matching iterations", currentIdx, matchingIterations.size());
            continue;
        }

        // Merge matching iterations into a single loop and mark their ops as handled
        std::vector<LoopBody> mergedIterations;
        mergedIterations.reserve(matchingIterations.size());
        for (auto matchIdx : matchingIterations) {
            handledIterations.insert(matchIdx);
            LoopBody tempIteration;
            for (auto& op : loop[matchIdx]) {
                tempIteration.push_back(op);
                allLoopOperations.insert(op.opIdx);
            }
            log.nest().trace("Add op to loop {0}", depsInfo.getExecuteOpAtIndex(tempIteration[0].opIdx).getLoc());
            mergedIterations.push_back(std::move(tempIteration));
        }

        // Insert inplace of first compute
        size_t insertionPoint = std::numeric_limits<size_t>::max();
        for (auto& op : mergedIterations[0]) {
            if (op.allocationType == AllocationType::COMPUTE) {
                insertionPoint = std::min(insertionPoint, op.opIdx);
            }
        }

        const auto loopGlobalDeps = getGlobalDepsForLoop(mergedIterations, matchingIterations);
        // Ensure loop inserted after all deps
        auto lastDepOpIdx = std::max_element(loopGlobalDeps.begin(), loopGlobalDeps.end());
        if (lastDepOpIdx != loopGlobalDeps.end()) {
            insertionPoint = std::max(insertionPoint, *lastDepOpIdx);
        }
        SmallVector<size_t> globalDeps(loopGlobalDeps.begin(), loopGlobalDeps.end());
        llvm::sort(globalDeps);

        // Create compute region
        const auto iterations = matchingIterations.size();
        log.nest().debug("Created sub-loop with iterations = {0}", iterations);

        // For VF loops: detect loop-produced buffers that are consumed by ops outside this region.
        // These are externally live: they must stay resident past the end of the loop so the outer
        // scheduler can hand them to downstream ops. Pre-populating sharedExternalBuffers here lets
        // the VF classifier's explicitExternal path promote them to PERSISTENT_CANDIDATE correctly,
        // instead of leaving them as TEMPORARY (which would cause use-after-free at runtime or
        // spurious infeasibility from incorrect temporaryPeakBytes accounting).
        ValueOrderedSet regionExternallyLiveBuffers;
        if (loopType == LoopType::VF) {
            // Build a per-region op index set (not the global allLoopOperations which spans all regions).
            llvm::DenseSet<size_t> thisRegionOpSet;
            for (const auto& iteration : mergedIterations) {
                for (const auto& info : iteration) {
                    thisRegionOpSet.insert(info.opIdx);
                }
            }
            // Fast-lookup set of root buffer values produced anywhere in this region.
            llvm::DenseSet<mlir::Value> loopOutBufferSet;
            for (const auto& iteration : mergedIterations) {
                for (const auto& info : iteration) {
                    // A buffer with no producer inside this loop is treated as an external input.
                    // We do not classify such buffers here; we only track values produced by this
                    // loop and then consumed outside it, because those are the ones whose lifetime
                    // must be extended beyond the region boundary.
                    for (auto outBuf : info.outBuffers) {
                        loopOutBufferSet.insert(outBuf);
                    }
                }
            }
            // Walk every op's consumer list. A consumer outside thisRegionOpSet is external.
            // Intersect its CMX inBuffers with loopOutBufferSet to find exactly which
            // region-produced buffers it needs — those are externally live. This keeps loop outputs
            // that are consumed after the region boundary from being mistaken for purely temporary
            // buffers, so the VF classifier's explicitExternal path can classify them as persistent
            // and avoid incorrect lifetime / peak-byte accounting.
            for (const auto& iteration : mergedIterations) {
                for (const auto& info : iteration) {
                    for (auto conIdx : depsInfo.getConsumerOps(info.opIdx)) {
                        if (thisRegionOpSet.count(conIdx)) {
                            continue;  // region-internal consumer
                        }
                        const auto consumerExecOp = depsInfo.getExecuteOpAtIndex(conIdx);
                        auto [conInBufs, unusedOut] = getOperationBuffers(consumerExecOp, aliasInfo);
                        for (auto conInBuf : conInBufs) {
                            if (loopOutBufferSet.count(conInBuf)) {
                                regionExternallyLiveBuffers.insert(conInBuf);
                                log.trace("VF externally live buffer detected (loopOp={0}, externalConsumer={1}, "
                                          "buf={2})",
                                          info.opIdx, conIdx, conInBuf);
                            }
                        }
                    }
                }
            }
        }

        auto schedulingLoop = makeSchedulingLoopFromIterations(std::move(mergedIterations), loopType);
        ComputeRegion region(std::move(schedulingLoop), std::move(globalDeps));
        for (auto buf : regionExternallyLiveBuffers) {
            region.externalBuffers.insert(buf);
        }
        computeRegions[insertionPoint].push_back(std::move(region));
    }  // end current iteration loop

    return computeRegions;
}

/**
    Improves determinism and keeps data-move ops aligned with the compute op’s operand order,
    which can simplify later allocation and scheduling logic.
 */
void sortDataOpsAroundComputeOp(LoopBody& allocInfos, size_t computeOpPosition, AsyncDepsInfo& depsInfo) {
    // Sort data in allocations
    // 1. lookup based on compute op
    llvm::DenseMap<mlir::Value, size_t> position;
    auto recordPositions = [&](ArrayRef<mlir::Value> buffers) {
        position.reserve(position.size() + buffers.size());
        for (size_t i = 0; i < buffers.size(); ++i) {
            // keeps the first (earliest, since i iterates upwards) occurrence; duplicates are ignored.
            position.try_emplace(buffers[i], i);
        }
    };

    recordPositions(allocInfos[computeOpPosition].inBuffers);
    // 2. Sort based on compute op buffer order
    auto getOrderKey = [&](const OpAllocationInfo& a, bool useInputs) {
        size_t best = std::numeric_limits<size_t>::max();
        const auto& buffers = useInputs ? a.inBuffers : a.outBuffers;
        for (const auto& buf : buffers) {
            auto it = position.find(buf);
            if (it != position.end()) {
                best = std::min(best, it->second);
            }
        }
        return best;
    };

    // Propagate the compute operand position through DATA_IN chains. This keeps an upstream DMA immediately before
    // the downstream DMA that consumes its CMX output (for example, indices DMA -> GatherDMA), while preserving the
    // compute operand order for independent chains.
    llvm::DenseMap<size_t, size_t> dataInOrder;
    for (const auto& allocInfo : ArrayRef(allocInfos).take_front(computeOpPosition)) {
        dataInOrder[allocInfo.opIdx] = getOrderKey(allocInfo, /*useInputs=*/false);
    }
    for (const auto& allocInfo : llvm::reverse(ArrayRef(allocInfos).take_front(computeOpPosition))) {
        for (const auto consumerIdx : depsInfo.getConsumerOps(allocInfo.opIdx)) {
            const auto consumerOrder = dataInOrder.find(consumerIdx);
            if (consumerOrder != dataInOrder.end()) {
                dataInOrder[allocInfo.opIdx] = std::min(dataInOrder[allocInfo.opIdx], consumerOrder->second);
            }
        }
    }

    // stable_sort keeps the dependency order inside each DATA_IN chain.
    std::stable_sort(allocInfos.begin(), allocInfos.begin() + computeOpPosition,
                     [&](const OpAllocationInfo& a, const OpAllocationInfo& b) {
                         return dataInOrder[a.opIdx] < dataInOrder[b.opIdx];
                     });

    // Sort data out allocations
    // 1. lookup based on compute op
    position.clear();
    recordPositions(allocInfos[computeOpPosition].outBuffers);

    // 2. sort based on compute op buffer order
    if (computeOpPosition + 1 < allocInfos.size()) {
        std::stable_sort(allocInfos.begin() + computeOpPosition + 1, allocInfos.end(),
                         [&](const OpAllocationInfo& a, const OpAllocationInfo& b) {
                             return getOrderKey(a, /*useInputs=*/true) < getOrderKey(b, /*useInputs=*/true);
                         });
    }
}

// Create minimalistic description of tiled operations including unique/local data in/out dependencies and consumers
SmallVector<LoopBody> createTiledOpDepsConsDescriptor(llvm::DenseMap<size_t, SmallVector<size_t>>& loopOps,
                                                      LoopType loopType, AliasesInfo& aliasInfo,
                                                      AsyncDepsInfo& depsInfo, const llvm::DenseSet<size_t>& nonDmaOps,
                                                      Logger log,
                                                      const llvm::DenseMap<mlir::Operation*, size_t>* vfOpOrder) {
    log.trace("createTiledOpDepsConsDescriptor called for {0} tiles", loopOps.size());
    auto iterations = loopOps.size();
    SmallVector<LoopBody> loop;
    auto computeOps = nonDmaOps;

    for (size_t i = 0; i < iterations; ++i) {
        // In the first version we'll only consider compute ops with loop attributes (loopOps is built based on loop
        // attributes)
        // TODO E#211215: consider pulling in also compute ops directly linked to vf but without vf loop attributes

        SmallVector<size_t> computeIndices = loopOps[i];
        llvm::DenseSet<size_t> processed(computeIndices.begin(), computeIndices.end());
        LoopBody currentIteration;

        if (loopType == LoopType::VF) {
            // If op is CMX2CMX DMA treat is as compute loop op
            // TODO E#230500 For now to avoid changing the VF loop behavior,
            // DATA_UPDATE is handled as compute op.
            // A proper solution would be classify the ops by allocation type and queue type
            auto handleCmxToCmxDmaOpAsCompute = [&depsInfo, &nonDmaOps](llvm::DenseSet<size_t>& processed,
                                                                        SmallVector<size_t>& computeIndices,
                                                                        llvm::DenseSet<size_t>& computeOps,
                                                                        size_t candidateOpIdx) {
                if (processed.count(candidateOpIdx)) {
                    return;
                }
                processed.insert(candidateOpIdx);

                const auto execOp = depsInfo.getExecuteOpAtIndex(candidateOpIdx);
                if (!VPUIP::isDmaCMX2CMX(execOp)) {
                    return;
                }
                const auto deps = depsInfo.getOpDeps(candidateOpIdx);
                const auto allocationType = getAllocationType(execOp, hasNonDmaDependency(deps, nonDmaOps));
                if (allocationType == AllocationType::COMPUTE || allocationType == AllocationType::DATA_UPDATE) {
                    computeIndices.push_back(candidateOpIdx);
                    // Since CMX2CMX DMAs within the loop are treated as compute ops, include them in the
                    // compute ops list to ensure they are included when looking for DATA_IN and DATA_OUT ops
                    computeOps.insert(candidateOpIdx);
                }
            };

            // Iterate over compute op dependencies and consumers and find
            // CMX2CMX DMAs. Since they will not be treated as DATA_IN and DATA_OUT ops handle
            // such data transfers as VF loop compute ops.
            for (const auto opIdx : loopOps[i]) {
                for (auto depIdx : depsInfo.getOpDepsUnordered(opIdx)) {
                    handleCmxToCmxDmaOpAsCompute(processed, computeIndices, computeOps, depIdx);
                }

                for (auto conIdx : depsInfo.getConsumerOps(opIdx)) {
                    handleCmxToCmxDmaOpAsCompute(processed, computeIndices, computeOps, conIdx);
                }
            }
            llvm::sort(computeIndices);
            processed.clear();
            processed.insert(computeIndices.begin(), computeIndices.end());
        }

        for (const auto& opIdx : computeIndices) {
            LoopBody currentOperation;
            const auto collectDataInDependencies = [&](auto&& collectDataInDependencies, size_t candidateIdx) -> void {
                if (processed.count(candidateIdx)) {
                    return;
                }

                const auto execOp = depsInfo.getExecuteOpAtIndex(candidateIdx);
                const auto deps = depsInfo.getOpDeps(candidateIdx);
                const auto allocationType = getAllocationType(execOp, hasNonDmaDependency(deps, computeOps));
                // Propagate input dependencies through DMA dependency chain.
                // Currently DATA_IN and DATA_UPDATE are supposed to be DMA ops
                // After E#230500, should change to queueType check (DMA) and allocation direction (DATA_IN and
                // DATA_UPDATE)
                if (allocationType != AllocationType::DATA_IN && allocationType != AllocationType::DATA_UPDATE) {
                    return;
                }

                for (const auto depIdx : deps) {
                    collectDataInDependencies(collectDataInDependencies, depIdx);
                }
                processed.insert(candidateIdx);
                currentOperation.push_back(createAllocInfo(candidateIdx, depsInfo, aliasInfo, log));
            };

            for (const auto depIdx : depsInfo.getOpDeps(opIdx)) {
                collectDataInDependencies(collectDataInDependencies, depIdx);
            }

            currentOperation.push_back(createAllocInfo(opIdx, depsInfo, aliasInfo, log));
            const size_t computeOpPosition = currentOperation.size() - 1;

            for (auto conIdx : depsInfo.getConsumerOps(opIdx)) {
                if (processed.count(conIdx)) {
                    continue;
                }

                processed.insert(conIdx);

                const auto deps = depsInfo.getOpDeps(conIdx);

                auto lastDepOpIndex = std::max_element(deps.begin(), deps.end());
                // ensure data out fully unlocked at this stage
                if (lastDepOpIndex != deps.end() && *lastDepOpIndex > opIdx) {
                    continue;
                }
                const auto execOp = depsInfo.getExecuteOpAtIndex(conIdx);
                const auto allocationType = getAllocationType(execOp, hasNonDmaDependency(deps, computeOps));
                if (allocationType != AllocationType::DATA_OUT) {
                    // only include data out ops
                    continue;
                }

                if (auto dmaTask = VPUIP::getDmaTypeOp(execOp)) {
                    // Skip profiling management DMA as they are not related to compute path and loop regions and where
                    // not considered during strategy manager and tiling Including profiling DMA in loop region may
                    // create coupling between loop and nonLoop ops and result in scheduler failure due to cyclic
                    // dependency between compute region and nonLoop op.
                    // TODO: Profiling handling at memory scheduler will no longer be needed after E#193554
                    if (auto nnDmaOp = mlir::dyn_cast<VPUIP::NNDMAOp>(dmaTask.getOperation())) {
                        if (nnDmaOp.getProfilingBufferMgmt()) {
                            continue;
                        }
                    }
                }

                currentOperation.push_back(createAllocInfo(conIdx, depsInfo, aliasInfo, log));
            }

            sortDataOpsAroundComputeOp(currentOperation, computeOpPosition, depsInfo);
            for (auto& op : currentOperation) {
                currentIteration.push_back(std::move(op));
            }
        }
        loop.push_back(std::move(currentIteration));
    }

    // Mark DATA_IN ops that have dependencies on other ops in the same iteration
    // to ensure that the DATA_IN ops with inner-loop dependencies are scheduled inside of predefined loop.
    // Otherwise scheduling the DMA ops outside of the loop breaks pipelining.
    for (auto& iterationBody : loop) {
        llvm::DenseSet<size_t> iterationOps;
        for (const auto& op : iterationBody) {
            iterationOps.insert(op.opIdx);
        }
        for (auto& op : iterationBody) {
            if (op.allocationType != AllocationType::DATA_IN) {
                continue;
            }
            op.hasInnerLoopDependency = llvm::any_of(depsInfo.getOpDeps(op.opIdx), [&](size_t dependency) {
                return iterationOps.contains(dependency);
            });
        }
    }

    // Count how many iterations each op appears in
    llvm::DenseMap<size_t, size_t> loopOpCounts;
    for (const auto& iterationBody : loop) {
        for (const auto& op : iterationBody) {
            ++loopOpCounts[op.opIdx];
        }
    }

    // re-create loops without global-shared ops
    // An op appearing in all iterations (global-shared) is factored out of the iteration body
    // so that createInnerLoopsFromIterations treats it as a global dependency. Partially-shared
    // ops (appearing in more than one but not all iterations) are kept inside their iteration
    // bodies so that createInnerLoopsFromIterations can use them for correct matching:
    // iterations sharing a partially-shared op (e.g., a weight DMA used by one C-tile's
    // H-tile group) will match on that kept op, while iterations with different partially-shared
    // ops form separate loops.
    SmallVector<LoopBody> filteredLoop;
    const auto numIterations = loop.size();
    for (auto& iterationBody : loop) {
        LoopBody filteredIteration;
        for (auto& op : iterationBody) {
            VPUX_THROW_WHEN(loopOpCounts[op.opIdx] > 1 && op.allocationType == AllocationType::COMPUTE &&
                                    !VPUIP::isDmaCMX2CMX(depsInfo.getExecuteOpAtIndex(op.opIdx)),
                            "Compute op {0} count {1} is shared between iterations, but it should not be", op.opIdx,
                            loopOpCounts[op.opIdx]);

            // With a single iteration every op trivially appears in "all" iterations, so nothing can be
            // classified as shared and the whole body must be kept.
            if (numIterations > 1 && loopOpCounts[op.opIdx] == numIterations) {
                // op appears in all the iterations of the loop, consider it as shared op and filter it out
                continue;
            }
            filteredIteration.push_back(std::move(op));
        }
        // Restore only the order of collected VF members, after removing shared operations.
        if (loopType == LoopType::VF && vfOpOrder != nullptr) {
            const auto hasOriginalVFOrder = [&](const OpAllocationInfo& info) {
                return vfOpOrder->contains(depsInfo.getExecuteOpAtIndex(info.opIdx).getOperation());
            };
            if (llvm::all_of(filteredIteration, hasOriginalVFOrder)) {
                llvm::stable_sort(filteredIteration, [&](const OpAllocationInfo& lhs, const OpAllocationInfo& rhs) {
                    return vfOpOrder->lookup(depsInfo.getExecuteOpAtIndex(lhs.opIdx).getOperation()) <
                           vfOpOrder->lookup(depsInfo.getExecuteOpAtIndex(rhs.opIdx).getOperation());
                });
            } else {
                log.debug("vfOpOrder replay failed: Loop has operations not recorded in original VF order");
            }
        }
        filteredLoop.push_back(std::move(filteredIteration));
    }

    return filteredLoop;
}

std::optional<std::pair<size_t, size_t>> getICInnerVFBodyPattern(const LoopBody& body, AsyncDepsInfo& depsInfo) {
    size_t dequantCount = 0;
    size_t convCount = 0;
    size_t addCount = 0;
    llvm::DenseMap<mlir::Value, size_t> dequantOutputs;
    llvm::DenseSet<mlir::Value> convOutputs;
    SmallVector<const OpAllocationInfo*> convs;
    SmallVector<const OpAllocationInfo*> adds;

    for (const auto& allocInfo : body) {
        if (allocInfo.allocationType != AllocationType::COMPUTE) {
            continue;
        }

        auto execOp = depsInfo.getExecuteOpAtIndex(allocInfo.opIdx);
        bool hasRecognizedCompute = false;
        for (auto& innerOp : execOp.getBody()->getOperations()) {
            if (auto swKernel = mlir::dyn_cast<VPUIP::SwKernelOp>(innerOp)) {
                if (!swKernel.getKernelFunction().getLeafReference().getValue().starts_with(
                            "builtin_DynamicDequantize")) {
                    return std::nullopt;
                }
                for (auto output : allocInfo.outBuffers) {
                    if (!dequantOutputs.insert({output, dequantCount}).second) {
                        return std::nullopt;
                    }
                }
                ++dequantCount;
                hasRecognizedCompute = true;
                continue;
            }
            if (auto nceOp = mlir::dyn_cast<VPUIP::NCEClusterTaskOp>(innerOp)) {
                if (nceOp.getTaskType() == VPUIP::NCETaskType::CONV) {
                    ++convCount;
                    convs.push_back(&allocInfo);
                    convOutputs.insert(allocInfo.outBuffers.begin(), allocInfo.outBuffers.end());
                    hasRecognizedCompute = true;
                    continue;
                }
                const auto eltwiseType = nceOp.getEltwiseTypeAttr();
                if (nceOp.getTaskType() == VPUIP::NCETaskType::ELTWISE && eltwiseType &&
                    eltwiseType.getValue() == VPU::EltwiseType::ADD) {
                    ++addCount;
                    adds.push_back(&allocInfo);
                    hasRecognizedCompute = true;
                    continue;
                }
                return std::nullopt;
            }
        }
        if (!hasRecognizedCompute) {
            return std::nullopt;
        }
    }

    if (dequantCount == 0 || convCount < dequantCount || convCount % dequantCount != 0) {
        return std::nullopt;
    }
    const auto convsPerDequant = convCount / dequantCount;
    if (convsPerDequant == 0 || addCount != convCount - convsPerDequant) {
        return std::nullopt;
    }

    // Each dequant feeds N convolutions. Track which IC contributions each value
    // contains, so matching counts alone cannot admit unrelated ADD subgraphs.
    SmallVector<size_t> dequantConsumers(dequantCount, 0);
    llvm::DenseMap<mlir::Value, SmallVector<size_t>> contributions;
    for (const auto* conv : convs) {
        std::optional<size_t> dequant;
        for (auto input : conv->inBuffers) {
            // IC partial sums must not depend on another convolution in this body.
            if (convOutputs.contains(input)) {
                return std::nullopt;
            }
            const auto it = dequantOutputs.find(input);
            if (it == dequantOutputs.end()) {
                continue;
            }
            if (dequant.has_value() && dequant.value() != it->second) {
                return std::nullopt;
            }
            dequant = it->second;
        }
        if (!dequant.has_value() || conv->outBuffers.size() != 1 ||
            !contributions.insert({conv->outBuffers.front(), {dequant.value()}}).second) {
            return std::nullopt;
        }
        ++dequantConsumers[dequant.value()];
    }
    if (llvm::any_of(dequantConsumers, [&](size_t count) {
            return count != convsPerDequant;
        })) {
        return std::nullopt;
    }

    // An ADD joins two disjoint partial sums. Consuming each partial sum once
    // yields N independent reductions, each containing exactly one conv per IC.
    for (const auto* add : adds) {
        if (add->inBuffers.size() < 2 || add->outBuffers.size() != 1) {
            return std::nullopt;
        }
        const auto lhs = contributions.find(add->inBuffers[0]);
        const auto rhs = contributions.find(add->inBuffers[1]);
        if (lhs == contributions.end() || rhs == contributions.end()) {
            return std::nullopt;
        }
        auto combined = lhs->second;
        for (const auto ic : rhs->second) {
            if (llvm::is_contained(combined, ic)) {
                return std::nullopt;
            }
            combined.push_back(ic);
        }
        contributions.erase(add->inBuffers[0]);
        contributions.erase(add->inBuffers[1]);
        if (!contributions.insert({add->outBuffers.front(), std::move(combined)}).second) {
            return std::nullopt;
        }
    }
    if (contributions.size() != convsPerDequant || llvm::any_of(contributions, [&](const auto& value) {
            return value.second.size() != dequantCount;
        })) {
        return std::nullopt;
    }
    return std::make_pair(dequantCount, convsPerDequant);
}

/**
 * Matches one scheduler iteration of the restricted 64-group U2 decoder CONV -> GroupQuantCorrection pattern.
 * The iteration holds one or more CONV tasks and the GroupQuantCorrection kernels consuming them. When the
 * correction accumulates into the previous slice the whole slice chain forms a single iteration, e.g.
 *
 *   CONV0, GQC(CONV0), CONV1, GQC(CONV1, acc), ... CONVn, GQC(CONVn, acc)
 *
 * Every CONV output must feed exactly one correction and every correction must read the output of a CONV of the
 * iteration as its first input. One CONV followed by one correction is the original single-pair form. This is a
 * temporary VF allocator whitelist, not a general convolution/correction legality check (E#202070).
 */
bool getDecoderVFBodyPattern(const LoopBody& body, AsyncDepsInfo& depsInfo) {
    SmallVector<const OpAllocationInfo*> corrections;
    llvm::DenseSet<mlir::Value> convOutputs;
    size_t convCount = 0;

    for (const auto& allocInfo : body) {
        if (allocInfo.allocationType != AllocationType::COMPUTE) {
            continue;
        }
        auto execOp = depsInfo.getExecuteOpAtIndex(allocInfo.opIdx);
        size_t recognizedComputeCount = 0;
        for (auto& innerOp : execOp.getBody()->getOperations()) {
            if (auto nceOp = mlir::dyn_cast<VPUIP::NCEClusterTaskOp>(innerOp)) {
                if (nceOp.getTaskType() != VPUIP::NCETaskType::CONV || nceOp.getWeights() == nullptr) {
                    return false;
                }
                const auto weightsType = mlir::cast<NDTypeInterface>(nceOp.getWeights().getType());
                const auto quantizedType = mlir::dyn_cast<mlir::quant::QuantizedType>(weightsType.getElementType());
                if (quantizedType == nullptr) {
                    return false;
                }
                const auto quantileType = mlir::dyn_cast<mlir::quant::QuantileType>(quantizedType.getStorageType());
                if (quantileType == nullptr || !quantileType.getStorageType().isUnsignedInteger(2) ||
                    weightsType.getRank() != 5 || weightsType.getShape()[Dim(2)] != 64) {
                    return false;
                }
                if (allocInfo.outBuffers.size() != 1 || !convOutputs.insert(allocInfo.outBuffers.front()).second) {
                    return false;
                }
                ++convCount;
                ++recognizedComputeCount;
            } else if (auto swKernel = mlir::dyn_cast<VPUIP::SwKernelOp>(innerOp)) {
                const auto inputsPerSlice = getGroupQuantCorrectionInputsPerSlice(swKernel);
                if (!inputsPerSlice.has_value() || swKernel.getOutputs().size() > 2) {
                    return false;
                }
                for (size_t inputIndex = 0; inputIndex < swKernel.getInputs().size(); inputIndex += *inputsPerSlice) {
                    const auto partialType = mlir::cast<NDTypeInterface>(swKernel.getInputs()[inputIndex].getType());
                    const auto activationType =
                            mlir::cast<NDTypeInterface>(swKernel.getInputs()[inputIndex + 1].getType());
                    const auto scaleType = mlir::cast<NDTypeInterface>(swKernel.getInputs()[inputIndex + 2].getType());
                    const auto zeroPointType =
                            mlir::cast<NDTypeInterface>(swKernel.getInputs()[inputIndex + 3].getType());
                    if (!partialType.getElementType().isF16() || !activationType.getElementType().isF16() ||
                        !scaleType.getElementType().isF32() || !zeroPointType.getElementType().isUnsignedInteger(2) ||
                        partialType.getRank() != 4 || activationType.getRank() != 4 ||
                        activationType.getShape()[Dim(3)] != 64 || partialType.getShape() != scaleType.getShape() ||
                        partialType.getShape() != zeroPointType.getShape()) {
                        return false;
                    }
                }
                corrections.push_back(&allocInfo);
                ++recognizedComputeCount;
            }
        }
        if (recognizedComputeCount != 1) {
            return false;
        }
    }
    if (convCount == 0 || corrections.empty()) {
        return false;
    }

    // The first input of each correction is the output of exactly one distinct CONV of the iteration. A single
    // CONV with a single correction is the original one-pair pattern.
    llvm::DenseSet<mlir::Value> consumedConvOutputs;
    for (const auto* correction : corrections) {
        if (correction->inBuffers.empty() || correction->outBuffers.size() != 1) {
            return false;
        }
        const auto partial = correction->inBuffers.front();
        if (!convOutputs.contains(partial) || !consumedConvOutputs.insert(partial).second) {
            return false;
        }
    }
    return consumedConvOutputs.size() == convCount;
}

bool isDecoderVFRegion(const ComputeRegion& computeRegion, AsyncDepsInfo& depsInfo, const Logger& log) {
    if (computeRegion.getLoopType() != LoopType::VF || computeRegion.schedulingLoop->loopBodies.empty() ||
        !llvm::all_of(computeRegion.schedulingLoop->loopBodies, [&](const auto& body) {
            return getDecoderVFBodyPattern(body, depsInfo);
        })) {
        return false;
    }
    log.info("U2 decoder VF region matched: loop={0}, iterations={1}", computeRegion.vfLoopIndex,
             computeRegion.schedulingLoop->loopBodies.size());
    return true;
}

bool isICInnerVFRegion(const ComputeRegion& computeRegion, AsyncDepsInfo& depsInfo, const Logger& log) {
    if (computeRegion.getLoopType() != LoopType::VF || computeRegion.schedulingLoop->loopBodies.empty()) {
        return false;
    }
    std::optional<std::pair<size_t, size_t>> firstPattern;
    const bool matched = llvm::all_of(computeRegion.schedulingLoop->loopBodies, [&](const auto& body) {
        const auto pattern = getICInnerVFBodyPattern(body, depsInfo);
        if (!firstPattern.has_value()) {
            firstPattern = pattern;
        }
        return pattern.has_value();
    });
    if (matched) {
        log.info("IC-inner VF region matched: first iteration IC={0}, N={1}, iterations={2}", firstPattern->first,
                 firstPattern->second, computeRegion.schedulingLoop->loopBodies.size());
    }
    return matched;
}

}  // namespace

// A VF tile index is local to an operation. It cannot identify a scheduler iteration when a DynamicDequantize is
// tiled over channels and its NCE consumer is tiled over channels and height. For example:
//
//   Groups created from tile indices       Dependencies in the VF
//
//   tile 0: {DDQ(C0), NCE(C0,H0)}          DDQ(C0) ----> NCE(C0,H0)
//                                              |
//   tile 1: {NCE(C0,H1)}                       +-------> NCE(C0,H1)
//
//   tile 2: {DDQ(C1), NCE(C1,H0)}          DDQ(C1) ----> NCE(C1,H0)
//                                              |
//   tile 3: {NCE(C1,H1)}                       +-------> NCE(C1,H1)
//
// `NCE(C0,H1)` has a different operation-local tile index, but it consumes the same `DDQ(C0)` result as
// `NCE(C0,H0)`. Scheduling it as a separate iteration would split one dependency-connected unit. Union-find merges
// the groups crossed by those dependency edges, producing:
//
//   iteration 0: {DDQ(C0), NCE(C0,H0), NCE(C0,H1)}
//   iteration 1: {DDQ(C1), NCE(C1,H0), NCE(C1,H1)}
//
// The components are then sorted and re-keyed with contiguous scheduler iteration indices.
void vpux::groupVfOpsByDependencies(llvm::DenseMap<size_t, SmallVector<size_t>>& loopOps, AsyncDepsInfo& depsInfo) {
    llvm::DenseMap<size_t, size_t> parent;
    for (const auto& entry : loopOps) {
        const auto& opIndices = entry.second;
        for (const auto opIdx : opIndices) {
            parent[opIdx] = opIdx;
        }
    }

    const auto findRoot = [&](auto&& self, size_t opIdx) -> size_t {
        auto& opParent = parent.find(opIdx)->second;
        if (opParent != opIdx) {
            opParent = self(self, opParent);
        }
        return opParent;
    };
    const auto merge = [&](size_t lhs, size_t rhs) {
        lhs = findRoot(findRoot, lhs);
        rhs = findRoot(findRoot, rhs);
        if (lhs != rhs) {
            parent[rhs] = lhs;
        }
    };

    // Preserve the grouping explicitly represented by equal tile indices, including parallel branches.
    for (const auto& entry : loopOps) {
        const auto& opIndices = entry.second;
        for (size_t idx = 1; idx < opIndices.size(); ++idx) {
            merge(opIndices.front(), opIndices[idx]);
        }
    }

    // Merge those groups when the VF dependency graph crosses operation-local tile indices.
    for (const auto& entry : parent) {
        const auto opIdx = entry.first;
        for (const auto depIdx : depsInfo.getOpDepsUnordered(opIdx)) {
            if (parent.count(depIdx)) {
                merge(opIdx, depIdx);
            }
        }
    }

    llvm::DenseMap<size_t, SmallVector<size_t>> groupedOpsByRoot;
    for (const auto& entry : parent) {
        const auto opIdx = entry.first;
        groupedOpsByRoot[findRoot(findRoot, opIdx)].push_back(opIdx);
    }

    SmallVector<SmallVector<size_t>> sortedGroups;
    sortedGroups.reserve(groupedOpsByRoot.size());
    for (auto& entry : groupedOpsByRoot) {
        llvm::sort(entry.second);
        sortedGroups.push_back(std::move(entry.second));
    }
    llvm::sort(sortedGroups, [](const auto& lhs, const auto& rhs) {
        return lhs.front() < rhs.front();
    });

    // union-find roots are operation indices, while the descriptor builder reads groups using contiguous
    //  iteration indices. Root keys 5 and 9 therefore make lookups for iterations 0 and 1 create empty groups:
    //
    //    root-keyed groups:   5 -> {5, 6}    9 -> {9, 10}
    //
    //  Sort the groups and replace each root key with its scheduler iteration index:
    //
    //    scheduler groups:   0 -> {5, 6}    1 -> {9, 10}
    llvm::DenseMap<size_t, SmallVector<size_t>> groupedOps;
    for (const auto iterationIdx : irange(sortedGroups.size())) {
        groupedOps[iterationIdx] = std::move(sortedGroups[iterationIdx]);
    }
    loopOps = std::move(groupedOps);
}

BufferEqualityTopology vpux::getBufferEqualityTopology(const OpAllocationInfo& op) {
    BufferEqualityTopology topo;
    llvm::DenseMap<mlir::Value, uint32_t> classByValue;
    uint32_t nextClassId = 0;

    auto encode = [&](ArrayRef<mlir::Value> buffers, SmallVector<uint32_t>& outIds) {
        outIds.reserve(buffers.size());
        for (auto value : buffers) {
            auto [it, inserted] = classByValue.try_emplace(value, nextClassId);
            if (inserted) {
                ++nextClassId;
            }
            outIds.push_back(it->second);
        }
    };

    encode(op.inBuffers, topo.inClassIds);
    encode(op.outBuffers, topo.outClassIds);
    return topo;
}

std::string vpux::stringifyClassIds(ArrayRef<uint32_t> classIds) {
    // Keeps topology mismatch logs compact and easy to compare across iterations.
    std::string out;
    llvm::raw_string_ostream os(out);
    os << "[";
    for (size_t i = 0; i < classIds.size(); ++i) {
        if (i != 0) {
            os << ",";
        }
        os << classIds[i];
    }
    os << "]";
    return os.str();
}

void vpux::dumpScheduleASCII(const PredefinedSchedule& schedule, const Logger& log, llvm::StringRef tag,
                             size_t regionIdx) {
    if (!log.isActive(LogLevel::Trace) || !isDeveloperBuild()) {
        return;
    }

    if (schedule.empty()) {
        log.info("Schedule: {0}: (empty schedule)", tag);
        return;
    }

    size_t maxOpIdx = 0;
    for (const auto& step : schedule) {
        for (const auto& entry : step) {
            maxOpIdx = std::max(maxOpIdx, entry.allocInfo.opIdx);
        }
    }
    const int digits = (maxOpIdx >= 10000) ? 5 : (maxOpIdx >= 1000) ? 4 : (maxOpIdx >= 100) ? 3 : 2;
    const int minCellW = digits + 2;

    // Map cycleCost to a cell width so the ASCII art conveys relative task duration.
    // log1p keeps a few huge outliers from dwarfing everything else while still
    // preserving the relative ordering/spread of costs.
    size_t minCost = std::numeric_limits<size_t>::max();
    size_t maxCost = 0;
    for (const auto& step : schedule) {
        for (const auto& entry : step) {
            minCost = std::min(minCost, entry.allocInfo.cycleCost);
            maxCost = std::max(maxCost, entry.allocInfo.cycleCost);
        }
    }
    if (minCost > maxCost) {
        minCost = maxCost = 0;
    }
    const int maxCellW = minCellW + 20;
    const double logMin = std::log1p(static_cast<double>(minCost));
    const double logRange = std::log1p(static_cast<double>(maxCost)) - logMin;

    auto costCellWidth = [&](size_t cost) -> int {
        if (logRange <= 0.0) {
            return minCellW;
        }
        const double normalized = (std::log1p(static_cast<double>(cost)) - logMin) / logRange;
        return minCellW + static_cast<int>(std::lround(normalized * (maxCellW - minCellW)));
    };

    // Render an op as "[-00-]": opIdx centered inside a cost-proportional width, padded
    // with dashes so the cell's visual width communicates its relative cycle cost.
    auto formatCostCell = [&](size_t opIdx, int width) {
        char label[16];
        ::snprintf(label, sizeof(label), "%0*zu", digits, opIdx);
        const int labelLen = static_cast<int>(std::strlen(label));
        const int inner = std::max(width - 2, labelLen);
        const int padLeft = (inner - labelLen) / 2;
        const int padRight = inner - labelLen - padLeft;
        llvm::SmallString<32> cell;
        cell += '[';
        cell.append(padLeft, '-');
        cell += label;
        cell.append(padRight, '-');
        cell += ']';
        return cell;
    };

    constexpr int numLanes = 5;
    const char* laneNames[numLanes] = {"DMA_IN  ", "DPU     ", "SHV     ", "DMA_OUT ", "OTHER   "};
    auto classifyLane = [](const ComputeExplicitSchedule& entry) -> int {
        if (entry.allocInfo.allocationType == AllocationType::DATA_IN) {
            return 0;
        }
        if (entry.allocInfo.allocationType == AllocationType::DATA_OUT) {
            return 3;
        }
        if (entry.allocInfo.queueType.type == config::ExecutorKind::DPU) {
            return 1;
        }
        if (entry.allocInfo.queueType.type == config::ExecutorKind::SHAVE_ACT) {
            return 2;
        }
        return 4;
    };

    const bool isBefore = tag.contains("before");
    llvm::StringRef txtName = "undefinedvf.txt";
    std::error_code ec;
    const auto openFlags =
            (isBefore && regionIdx == 0) ? llvm::sys::fs::OpenFlags::OF_None : llvm::sys::fs::OpenFlags::OF_Append;
    llvm::raw_fd_ostream file(txtName, ec, openFlags);
    if (ec) {
        log.warning("Schedule: could not write {0}: {1}", txtName, ec.message());
        return;
    }

    if (isBefore) {
        file << "\n=== region " << regionIdx << " ===\n\n";
        file << "BEFORE schedule rewrite (" << schedule.size() << " steps):\n";
    } else {
        file << "\nAFTER schedule rewrite (" << schedule.size() << " steps):\n";
    }

    constexpr int screenWidth = 200;
    constexpr int prefixWidth = 12;
    struct StepCols {
        llvm::SmallString<512> rows[numLanes];
        int width = 0;
    };
    std::vector<StepCols> stepCols(schedule.size());
    for (size_t stepIdx = 0; stepIdx < schedule.size(); ++stepIdx) {
        const auto& step = schedule[stepIdx];
        int stepWidth = 0;
        for (const auto& entry : step) {
            const int cellW = costCellWidth(entry.allocInfo.cycleCost);
            stepWidth += cellW;
            const int lane = classifyLane(entry);
            const auto cell = formatCostCell(entry.allocInfo.opIdx, cellW);
            for (int laneIdx = 0; laneIdx < numLanes; ++laneIdx) {
                if (laneIdx == lane) {
                    stepCols[stepIdx].rows[laneIdx] += cell;
                } else {
                    for (int pos = 0; pos < cellW; ++pos) {
                        stepCols[stepIdx].rows[laneIdx] += ' ';
                    }
                }
            }
        }
        stepCols[stepIdx].width = stepWidth;
    }

    size_t stepIdx = 0;
    while (stepIdx < schedule.size()) {
        int rowWidth = 0;
        const size_t rowStart = stepIdx;
        size_t rowEnd = stepIdx;
        while (rowEnd < schedule.size()) {
            const int addWidth = stepCols[rowEnd].width + (rowEnd > rowStart ? 1 : 0);
            if (rowWidth > 0 && prefixWidth + rowWidth + addWidth > screenWidth) {
                break;
            }
            rowWidth += addWidth;
            ++rowEnd;
        }
        if (rowEnd == rowStart) {
            ++rowEnd;
        }

        file << "          ";
        for (size_t colIdx = rowStart; colIdx < rowEnd; ++colIdx) {
            file << "| ";
            llvm::SmallString<32> label;
            llvm::raw_svector_ostream labelStream(label);
            labelStream << "Step" << colIdx << "(" << schedule[colIdx].size() << ")";
            file << label;
            const int padding = stepCols[colIdx].width - static_cast<int>(label.size()) - 1;
            for (int pos = 0; pos < padding; ++pos) {
                file << ' ';
            }
        }
        file << "|\n";

        auto printSeparator = [&]() {
            file << "----------";
            for (size_t colIdx = rowStart; colIdx < rowEnd; ++colIdx) {
                file << "+";
                for (int pos = 0; pos <= stepCols[colIdx].width; ++pos) {
                    file << '-';
                }
            }
            file << "\n";
        };
        printSeparator();

        for (int laneIdx = 0; laneIdx < numLanes; ++laneIdx) {
            bool hasContent = false;
            for (size_t colIdx = rowStart; colIdx < rowEnd && !hasContent; ++colIdx) {
                hasContent = llvm::any_of(stepCols[colIdx].rows[laneIdx], [](char character) {
                    return character != ' ';
                });
            }
            if (!hasContent) {
                continue;
            }
            file << "  " << laneNames[laneIdx] << "| ";
            for (size_t colIdx = rowStart; colIdx < rowEnd; ++colIdx) {
                if (colIdx > rowStart) {
                    file << "| ";
                }
                file << stepCols[colIdx].rows[laneIdx];
            }
            file << "\n";
        }
        printSeparator();
        file << "\n";
        stepIdx = rowEnd;
    }

    log.trace("Schedule: schedule ({0}) -> {1} region={2}", tag, txtName, regionIdx);
}

// Extract compute regions from async.execute ops based on loop attributes
ComputeRegionVec vpux::getComputeRegionsFromAsyncExec(AliasesInfo& aliasInfo, AsyncDepsInfo& depsInfo, Logger log,
                                                      const llvm::DenseMap<mlir::Operation*, size_t>* vfOpOrder) {
    depsInfo.buildConsMap();

    // 1. Scan all async.exec ops to collect loop regions (via loop attributes) and track non-DMA ops.

    // Use std::map so iteration is ordered (by LoopType enum value, then by loop index) ensuring
    // deterministic ComputeRegion ordering when multiple loops share the same insertion point (good for
    // reproducibility and debugging).
    // Usage: loopRegions[loopType][loopIndex][loopTileIndex] = SmallVector<size_t: opIdx in the loop iteration>
    std::map<LoopType, std::map<size_t, llvm::DenseMap<size_t, SmallVector<size_t>>>> loopRegions;
    std::map<size_t, std::string> requestedVfStrategies;
    llvm::DenseSet<size_t> nonDmaOps;

    log.debug("Scanning async.exec ops for tiled regions, total ops {0}", depsInfo.getExecOpCount());
    for (size_t opIdx = 0; opIdx < depsInfo.getExecOpCount(); ++opIdx) {
        auto execOp = depsInfo.getExecuteOpAtIndex(opIdx);
        auto* bodyBlock = execOp.getBody();

        for (auto& op : bodyBlock->getOperations()) {
            const auto loopAttributes = vpux::getLoopAttributes(&op);

            if (loopAttributes.tilingLoopIndex != nullptr && mlir::isa<I64Attr>(loopAttributes.tilingLoopIndex)) {
                auto tilingLoopIndex = mlir::cast<mlir::IntegerAttr>(loopAttributes.tilingLoopIndex).getInt();
                const auto tileIdx = loopRegions[LoopType::Tiling][tilingLoopIndex].size();
                loopRegions[LoopType::Tiling][tilingLoopIndex][tileIdx].push_back(opIdx);
            }
            if (loopAttributes.vfLoopIndex != nullptr && mlir::isa<I64Attr>(loopAttributes.vfLoopIndex) &&
                loopAttributes.vfLoopTileIndex != nullptr && mlir::isa<I64Attr>(loopAttributes.vfLoopTileIndex)) {
                auto vfLoopIndex = mlir::cast<mlir::IntegerAttr>(loopAttributes.vfLoopIndex).getInt();
                auto vfLoopTileIdx = mlir::cast<mlir::IntegerAttr>(loopAttributes.vfLoopTileIndex).getInt();
                loopRegions[LoopType::VF][vfLoopIndex][vfLoopTileIdx].push_back(opIdx);
                if (const auto scenario =
                            getVfSchedulingScenario(execOp->getParentOfType<mlir::func::FuncOp>(), vfLoopIndex)) {
                    requestedVfStrategies[vfLoopIndex] = *scenario;
                }
            }
        }

        // keep track of non-DMA ops even if they are not tiled or vf
        const auto execKind = VPUIP::getExecutorType(execOp);
        if (execKind != config::ExecutorKind::DMA_NN) {
            nonDmaOps.insert(opIdx);
        }
    }

    // If no loop regions are found, return an empty result
    if (loopRegions.empty()) {
        log.debug("No loop regions found in async.exec ops");
        return {};
    }
    log.debug("Found {0} loop regions", loopRegions.size());

    ComputeRegionVec computeRegionVec;
    llvm::DenseMap<size_t, ComputeRegionVec> insertionPoints;
    llvm::DenseSet<size_t> allLoopOperations;

    // Process loop regions and create ComputeRegion per detected loop
    for (auto& [loopType, loopRegion] : loopRegions) {
        for (auto& [loopIndex, loopOps] : loopRegion) {
            if (loopType == LoopType::VF) {
                const auto tilesBeforeGrouping = loopOps.size();
                // A scheduler iteration may contain tiles with different operation-local tile indices.
                groupVfOpsByDependencies(loopOps, depsInfo);
                log.trace("VF loop index {0}: {1} tile index(es) grouped into {2} scheduler iteration(s)", loopIndex,
                          tilesBeforeGrouping, loopOps.size());
            }

            // For each loop region with enough iterations
            const auto iterations = loopOps.size();
            log.debug("Loop type {0} index {1}: {2} tile(s) found", toString(loopType), loopIndex, iterations);
            if ((loopType == LoopType::VF && iterations < MIN_VF_LOOP_OPS) ||
                (loopType == LoopType::Tiling && iterations < MIN_TILING_LOOP_OPS)) {
                log.trace("Skip loop type {0} index {1}: only {2} tile(s), minimum is {3}", toString(loopType),
                          loopIndex, iterations, loopType == LoopType::VF ? MIN_VF_LOOP_OPS : MIN_TILING_LOOP_OPS);
                continue;
            }

            if (loopType == LoopType::VF) {
                // every loop iterations needs to have at least MIN_VF_LOOP_BODY_COMPUTE_OPS compute ops to be
                // considered for vf loop-based scheduling
                const bool hasInsufficientComputeOpsInIteration = llvm::any_of(loopOps, [](const auto& iterOps) {
                    return iterOps.second.size() < MIN_VF_LOOP_BODY_COMPUTE_OPS;
                });
                if (hasInsufficientComputeOpsInIteration) {
                    log.trace("Skip VF loop index {0} with iteration having less than {1} compute ops", loopIndex,
                              MIN_VF_LOOP_BODY_COMPUTE_OPS);
                    continue;
                }
            }

            // build per-iteration descriptors of compute + data-in/out ops (excluding shared ops)
            SmallVector<LoopBody> loop =
                    createTiledOpDepsConsDescriptor(loopOps, loopType, aliasInfo, depsInfo, nonDmaOps, log, vfOpOrder);

            // Merge per-iteration LoopBody entries into schedulable loops
            llvm::DenseMap<size_t, ComputeRegionVec> thisOpInsertionPoints = createInnerLoopsFromIterations(
                    loop, allLoopOperations, loopType, depsInfo, nonDmaOps, aliasInfo, log);

            for (auto& [insertionPoint, regions] : thisOpInsertionPoints) {
                if (loopType == LoopType::VF) {
                    for (auto& region : regions) {
                        region.vfLoopIndex = loopIndex;
                        if (const auto scenario = requestedVfStrategies.find(loopIndex);
                            scenario != requestedVfStrategies.end()) {
                            region.requestedVfStrategy = scenario->second;
                        }
                    }
                }
                auto& dest = insertionPoints[insertionPoint];
                if (loopType == LoopType::VF) {
                    for (auto& region : regions) {
                        region.isICInnerVFRegion = isICInnerVFRegion(region, depsInfo, log);
                        region.isDecoderVFRegion = isDecoderVFRegion(region, depsInfo, log);
                    }
                }
                dest.insert(dest.end(), std::make_move_iterator(regions.begin()),
                            std::make_move_iterator(regions.end()));
            }
        }
    }  // end process tiled regions loop
    log.debug("Loop compute regions created: {0}", computeRegionVec.size());

    for (size_t opIdx = 0; opIdx < depsInfo.getExecOpCount(); ++opIdx) {
        // handle non-loop operations. Insert them into computeRegionVec as trivial region with 1 iteration
        if (!allLoopOperations.count(opIdx)) {
            log.trace("Add opIdx {0} non-loop operation", opIdx);
            const auto alloc = createAllocInfo(opIdx, depsInfo, aliasInfo, log);
            auto schedulingLoop = makeSchedulingLoopFromIterations({{alloc}}, LoopType::None);
            computeRegionVec.emplace_back(std::move(schedulingLoop));
        }
        // insert loops at proper position
        if (insertionPoints.count(opIdx)) {
            auto& computeRegions = insertionPoints[opIdx];
            for (auto& computeRegion : computeRegions) {
                computeRegionVec.push_back(std::move(computeRegion));
                log.trace("Add tiled compute region: {0}", computeRegion);
            }
        }
    }

    log.debug("Total compute regions created: {0}", computeRegionVec.size());

    return computeRegionVec;
}
