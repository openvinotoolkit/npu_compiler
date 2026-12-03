//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/scheduling/undefined_vf.hpp"
#include "vpux/compiler/core/scheduling/classifier_vf.hpp"
#include "vpux/compiler/dialect/VPU/utils/scheduling/pipeline_utils.hpp"
#include "vpux/utils/core/developer_build_utils.hpp"
#include "vpux/utils/core/numeric.hpp"

namespace vpux::VPU {

namespace {

// Walk over strategies in priority order and return first feasible
// The MINIMAL acts as a fallback and should be always feasible
// if VF tiling was done sufficiently with respect to memory constraints
constexpr VfStrategyRecipe vfStrategyRecipes[] = {
        {VPU::VFScenario::VF_DPU_SHV_DOUBLE_BUFFERING, VfSchedStrategyDescriptor::IntraIterFetch::DISABLED,
         VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
         VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED},
        {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
         VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
         VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED},
        {VPU::VFScenario::LASTOP_PREFETCHING, VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
         VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::ENABLED,
         VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED},
        // Minimal is last so any earlier feasible recipe short-circuits the search.
        {VPU::VFScenario::MINIMAL, VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
         VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
         VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED},
};

// Create a map which associates each buffer value in the template body with
// its position (opPos, slot, isInput) in the template body.
// This will be later used to find the corresponding buffer value of other iteration bodies
// when replicating the template schedule across iterations.
// Outputs are recorded first so a producer's position wins over a consumer's; input entries
// act as a fallback for buffers that have no in-loop producer (e.g. a persistent candidate
// that got downgraded to temporary and thus appears only in inBuffers of consumer ops).
struct BufferPosition {
    size_t opPos;
    size_t slot;
    bool isInput;
};
llvm::DenseMap<mlir::Value, BufferPosition> buildBufferPositionMap(const LoopBody& templateBody) {
    llvm::DenseMap<mlir::Value, BufferPosition> map;
    for (size_t opPos = 0; opPos < templateBody.size(); ++opPos) {
        const auto& outBufs = templateBody[opPos].outBuffers;
        for (size_t slot = 0; slot < outBufs.size(); ++slot) {
            // First-seen position wins — duplicates would imply structural
            // in-place aliasing; they map to their original allocation site.
            map.insert({outBufs[slot], BufferPosition{opPos, slot, /*isInput=*/false}});
        }
    }
    for (size_t opPos = 0; opPos < templateBody.size(); ++opPos) {
        const auto& inBufs = templateBody[opPos].inBuffers;
        for (size_t slot = 0; slot < inBufs.size(); ++slot) {
            // Fallback only — do not overwrite a producer position recorded above.
            map.insert({inBufs[slot], BufferPosition{opPos, slot, /*isInput=*/true}});
        }
    }
    return map;
}

// Substitute one template value with its iteration-k counterpart.
// `posMap` is built from loopBodies[0]; `bodyK` is loopBodies[k].
mlir::Value findIterationBufferMatchingTemplateBuffer(mlir::Value templateValue,
                                                      const llvm::DenseMap<mlir::Value, BufferPosition>& posMap,
                                                      const LoopBody& bodyK) {
    const auto it = posMap.find(templateValue);
    VPUX_THROW_WHEN(it == posMap.end(),
                    "Template schedule references value {0} not produced or consumed by any template op. All "
                    "buffers are expected to appear in inBuffers or outBuffers of loop body ops",
                    templateValue);
    const auto [opPos, slot, isInput] = it->second;
    VPUX_THROW_UNLESS(opPos < bodyK.size(),
                      "Iteration body shape diverges from template at op {0} slot {1} (isInput={2})", opPos, slot,
                      isInput);
    const auto& bufList = isInput ? bodyK[opPos].inBuffers : bodyK[opPos].outBuffers;
    VPUX_THROW_UNLESS(slot < bufList.size(),
                      "Iteration body shape diverges from template at op {0} slot {1} (isInput={2})", opPos, slot,
                      isInput);
    return bufList[slot];
}

// Replicate the single iteration template emitted by VfAllocateLinear across
// every iteration body in the region. Use same offsets as in template body but use
// given iteration buffers.
PredefinedSchedule replicateTemplateScheduleAcrossAllLoopIterations(const VfAllocateResult& result,
                                                                    const SchedulingLoop& loop,
                                                                    AddressType oddIterationBankOffset) {
    PredefinedSchedule out;
    if (loop.loopBodies.empty() || result.iterationSchedule.empty()) {
        return out;
    }

    const auto& templateBody = loop.loopBodies.front();
    VPUX_THROW_UNLESS(result.iterationSchedule.size() == templateBody.size(),
                      "Template iteration schedule size {0} != template body size {1}", result.iterationSchedule.size(),
                      templateBody.size());

    const auto posMap = buildBufferPositionMap(templateBody);

    out.reserve(loop.loopBodies.size());
    for (size_t k = 0; k < loop.loopBodies.size(); ++k) {
        const auto& bodyK = loop.loopBodies[k];
        VPUX_THROW_UNLESS(bodyK.size() == templateBody.size(),
                          "Iteration {0} body size {1} != template body size {2} (iteration-identity "
                          "invariant violated)",
                          k, bodyK.size(), templateBody.size());

        IterationSchedule entryK;
        entryK.reserve(templateBody.size());
        for (size_t opPos = 0; opPos < templateBody.size(); ++opPos) {
            const auto& templateEntry = result.iterationSchedule[opPos];

            SmallVector<mlir::Value> deallocs;
            deallocs.reserve(templateEntry.deallocations.size());
            for (auto v : templateEntry.deallocations) {
                deallocs.push_back(findIterationBufferMatchingTemplateBuffer(v, posMap, bodyK));
            }

            SmallVector<std::pair<mlir::Value, vpux::AddressType>> allocs;
            allocs.reserve(templateEntry.allocations.size());
            // Pipelining bank placement happens here: odd iterations are moved
            // to Bank B by +oddIterationBankOffset, even iterations stay in
            // Bank A. Shared externals are owned by outer scheduling and keep
            // their base addresses.
            const bool useUpperBank = oddIterationBankOffset > 0 && (k % 2 == 1);
            for (const auto& [v, addr] : templateEntry.allocations) {
                const auto mapped = findIterationBufferMatchingTemplateBuffer(v, posMap, bodyK);
                const bool isSharedExternal =
                        result.sharedExternalBuffers.find(mapped) != result.sharedExternalBuffers.end();
                const auto adjustedAddr = (useUpperBank && !isSharedExternal) ? (addr + oddIterationBankOffset) : addr;
                allocs.push_back({mapped, adjustedAddr});
            }

            // Note: the iteration-identity invariant promises positional
            // outBuffer-slot equality between iterations Both `allocInfo` and the substituted
            // `allocations` must come from the SAME `bodyK[templatePos]` so
            // the two halves agree on the per-iter SSA values they reference.
            const size_t srcPos = templateEntry.templatePos;
            VPUX_THROW_UNLESS(srcPos < bodyK.size(),
                              "TemplatePos {0} out of range (bodyK size {1}) at iter {2} opPos {3}", srcPos,
                              bodyK.size(), k, opPos);
            const auto& srcAlloc = bodyK[srcPos];

            entryK.emplace_back(/*allocInfo=*/srcAlloc, std::move(deallocs), std::move(allocs),
                                templateEntry.templatePos);
        }
        out.push_back(std::move(entryK));
    }
    return out;
}

// In case both banks (DPU and SHV) are not used because there is only 1 SHV and 1 DPU task
// then switch banks in odd iterations to improve cross iteration overlap
bool alternateBothDpuAndShvBanksInOddIterations(PredefinedSchedule& schedule, VfAllocateResult& result,
                                                const Logger& log) {
    // If there are carry-over pools used skip alternating as nevertheless
    // cross-iteration overlap will be blocked by carryover pool usage
    if (result.executorKindToPoolRanges.contains(config::ExecutorKind::UNKNOWN)) {
        return false;
    }

    const auto& templateSchedule = result.iterationSchedule;

    // In case there is only 1 DPU and 1 SHV there then 1 DPU bank and 1 SHV bank is free
    // thus there is a possibility to alternate the pools for double buffering.
    SmallVector<const OpAllocationInfo*> computeOps;
    for (const auto& entry : templateSchedule) {
        if (entry.allocInfo.allocationType == AllocationType::COMPUTE) {
            computeOps.push_back(&entry.allocInfo);
        }
    }

    // Check if there are two compute ops, one DPU and one SHV
    if (computeOps.size() != 2) {
        return false;
    }

    if (llvm::find_if(computeOps, [](const auto* op) {
            return op->queueType.type == config::ExecutorKind::DPU;
        }) == computeOps.end()) {
        return false;
    }

    if (llvm::find_if(computeOps, [](const auto* op) {
            return op->queueType.type == config::ExecutorKind::SHAVE_ACT;
        }) == computeOps.end()) {
        return false;
    }

    const auto& dpuPools = result.executorKindToPoolRanges.at(config::ExecutorKind::DPU);
    const auto& shvPools = result.executorKindToPoolRanges.at(config::ExecutorKind::SHAVE_ACT);
    if (dpuPools.size() == 2 && shvPools.size() == 2) {
        const auto relocationOffset = [&](const auto& allocation) -> std::optional<AddressType> {
            const auto size = checked_cast<AddressType>(getTotalSize(allocation.first).count());
            for (const auto* pools : {&dpuPools, &shvPools}) {
                const auto& source = pools->front();
                const auto& target = pools->back();
                if (allocation.second < source.begin || allocation.second >= source.end ||
                    size > source.end - allocation.second || target.begin < source.begin) {
                    continue;
                }
                const auto offset = target.begin - source.begin;
                const auto address = allocation.second + offset;
                if (address <= target.end && size <= target.end - address &&
                    address % getAlignment(allocation.first) == 0) {
                    return offset;
                }
            }
            return std::nullopt;
        };
        const bool canAlternatePools = llvm::all_of(templateSchedule, [&](const auto& entry) {
            return llvm::all_of(entry.allocations, [&](const auto& allocation) {
                return result.sharedExternalBuffers.count(allocation.first) != 0 ||
                       relocationOffset(allocation).has_value();
            });
        });
        if (canAlternatePools) {
            for (size_t iteration = 1; iteration < schedule.size(); iteration += 2) {
                for (auto& entry : schedule[iteration]) {
                    for (auto& allocation : entry.allocations) {
                        if (result.sharedExternalBuffers.count(allocation.first) != 0) {
                            continue;
                        }
                        const auto offset = relocationOffset(allocation);
                        VPUX_THROW_UNLESS(offset.has_value(), "Iteration allocation differs from template pools");
                        allocation.second += offset.value();
                        result.peakUsedBytes = std::max(
                                result.peakUsedBytes,
                                allocation.second + checked_cast<AddressType>(getTotalSize(allocation.first).count()) +
                                        result.persistentReservedBytes);
                    }
                }
            }
            log.trace("DPU-to-SHAVE iterations alternate both executor pools");
            return true;
        }
    }
    return false;
}

// In case only one executor op can be hoisted and it matches free bank then update this task
// bank assignment for odd iterations
bool alternateOneExecutorBankInOddIterations(PredefinedSchedule& schedule, VfAllocateResult& result,
                                             config::ExecutorKind firstComputeExecutor,
                                             SmallVector<size_t>& opPositionsToHoist, const Logger& log) {
    const auto& templateSchedule = result.iterationSchedule;
    // Check if there are two executor pools for the first compute executor
    const auto& executorPools = result.executorKindToPoolRanges.at(firstComputeExecutor);
    if (executorPools.size() != 2) {
        log.trace("Expected exactly two executor pools for the first compute executor");
        return false;
    }

    // Check if all operations to hoist are executed on the same compute executor as the first one
    // that is to be hoisted
    if (!llvm::all_of(opPositionsToHoist, [&](size_t pos) {
            const auto& info = templateSchedule[pos].allocInfo;
            return info.allocationType != AllocationType::COMPUTE || info.queueType.type == firstComputeExecutor;
        })) {
        log.trace("Not all operations to hoist are executed on the same compute executor as the first one");
        return false;
    }

    // Free memory is what the double-buffering banks reserved but the schedule does not
    // use: [current peak, top of the highest bank). The hoisted task of an odd iteration
    // is moved there so it cannot collide with the iteration it is hoisted into, while
    // even iterations keep the addresses the allocator gave them - the slot of a hoisted
    // task is vacated in its own iteration, so the next one can reuse it.
    VPUX_THROW_UNLESS(result.peakUsedBytes >= result.persistentReservedBytes,
                      "UndefinedVF: peakUsedBytes {0} < persistentReservedBytes {1}", result.peakUsedBytes,
                      result.persistentReservedBytes);

    const auto temporaryHighWater = result.peakUsedBytes - result.persistentReservedBytes;
    const auto& usedPool = executorPools[0];
    const auto& freePool = executorPools[1];
    if (temporaryHighWater > freePool.begin) {
        log.trace("Temporary high water {0} exceeds free pool begin {1}", temporaryHighWater, freePool.begin);
        return false;
    }

    const auto isInUsedPool = [&](const auto& allocation) {
        return allocation.second >= usedPool.begin && allocation.second < usedPool.end;
    };
    if (!llvm::all_of(opPositionsToHoist, [&](size_t pos) {
            return llvm::all_of(templateSchedule[pos].allocations, isInUsedPool);
        })) {
        log.trace("Hoisting rejected: hoisted allocations span multiple pools");
        return false;
    }
    const auto poolOffset = freePool.begin - usedPool.begin;
    for (size_t iteration = 1; iteration < schedule.size(); iteration += 2) {
        for (auto& entry : schedule[iteration]) {
            for (auto& allocation : entry.allocations) {
                if (!isInUsedPool(allocation)) {
                    continue;
                }
                allocation.second += poolOffset;
                result.peakUsedBytes =
                        std::max(result.peakUsedBytes,
                                 allocation.second + checked_cast<AddressType>(getTotalSize(allocation.first).count()) +
                                         result.persistentReservedBytes);
            }
        }
    }
    log.trace("Hoisting approved: odd iterations relocate executor {0} pool [{1}, {2}) to [{3}, {4})",
              firstComputeExecutor, usedPool.begin, usedPool.end, freePool.begin, freePool.end);
    return true;
}

// Updates iteration allocations and returns the set of ops approved for hoisting for DPU and SHV double buffering.
// In case of SHV and DPU double buffering and schedule of structure 1 DPU/SHV - sequence of SHV/DPU there is
// possibility to hoist first task of next iteration including its inputs DMAs and allocated their buffers in available
// memory. For available memory get the current peakUsed and check largest address previously assumed for double
// buffering. In this range the first task on next iteration can be hoisted. Update their allocation to be shifted to
// that space accordingly for odd iterations Example:
//  Iteration 0: op1(SHV) -> op2(DPU)-> op3(DPU) -> op4(DPU) -> op5(DPU)
//  Iteration 1: op6(SHV) -> op7(DPU)-> op8(DPU) -> op9(DPU) -> op10(DPU)
// In above case op6(SHV) and its inputs DMAs can be hoisted from Iteration 1 to Iteration 0.
// Update their allocations to use free space from corresponding free pool.
mlir::DenseSet<size_t> updateIterAllocsAndGetOpsForHoistingForDpuAndShvDoubleBuffering(
        PredefinedSchedule& schedule, VfAllocateResult& result, const ComputeRegion& region,
        std::optional<size_t>& earliestBankReuseTemplatePos, const Logger& log) {
    mlir::DenseSet<size_t> templatePosTasksApprovedForHoisting;

    if (!result.feasible || result.iterationSchedule.empty() || schedule.size() < 2) {
        return templatePosTasksApprovedForHoisting;
    }
    if (!result.executorKindToPoolRanges.contains(config::ExecutorKind::DPU) ||
        !result.executorKindToPoolRanges.contains(config::ExecutorKind::SHAVE_ACT)) {
        return templatePosTasksApprovedForHoisting;
    }
    if (!isScheduleApprovedForDpuAndShvDoubleBuffering(region)) {
        return templatePosTasksApprovedForHoisting;
    }

    log.trace("Updating iteration allocations and determining ops for hoisting for DPU and SHV double buffering.");

    // Check if both DPU and SHV banks can be alternated in odd iterations
    // Such case can happen with 1 DPU and 1 SHV schedules
    auto banksUsageUpdated = alternateBothDpuAndShvBanksInOddIterations(schedule, result, log);

    // The hoisted task is the first compute op of the body together with the transfers the
    // pairwise rewrite moves with it. The range comes from findPipelineHoistRange(), the
    // very function the rewrite uses, so DMA-to-DMA chains (DATA_IN -> DATA_UPDATE ->
    // compute) and the entries in between are covered: an entry left out here would keep
    // its template address in odd iterations and overwrite a buffer the preceding
    // iteration is still using.
    const auto& templateSchedule = result.iterationSchedule;
    const auto firstComputeIt = llvm::find_if(templateSchedule, [](const ComputeExplicitSchedule& entry) {
        return entry.allocInfo.allocationType == AllocationType::COMPUTE;
    });
    if (firstComputeIt == templateSchedule.end()) {
        return templatePosTasksApprovedForHoisting;
    }
    const auto firstComputePos = static_cast<size_t>(std::distance(templateSchedule.begin(), firstComputeIt));

    const auto hoistRange = findPipelineHoistRange(templateSchedule, firstComputePos);
    if (!hoistRange.has_value()) {
        return templatePosTasksApprovedForHoisting;
    }
    SmallVector<size_t> opPositionsToHoist;
    opPositionsToHoist.reserve(hoistRange->second - hoistRange->first);
    for (size_t pos = hoistRange->first; pos < hoistRange->second; ++pos) {
        opPositionsToHoist.push_back(pos);
    }
    for (const auto pos : opPositionsToHoist) {
        templatePosTasksApprovedForHoisting.insert(templateSchedule[pos].templatePos);
    }

    const auto reuseAnchor = findPipelineBankReuseAnchor(
            templateSchedule,
            ArrayRef(templateSchedule).slice(hoistRange->first, hoistRange->second - hoistRange->first));
    // `reuseAnchor` is the first template position after every allocation whose address
    // overlaps the hoisted range has been released. If an opposite-executor stage can
    // accept the hoisted work at or after that position, the next iteration can reuse
    // the original addresses safely, so no odd-iteration allocation relocation is needed.
    if (!banksUsageUpdated && reuseAnchor.has_value()) {
        for (size_t pos = reuseAnchor.value(); pos < templateSchedule.size(); ++pos) {
            const auto& info = templateSchedule[pos].allocInfo;
            if (info.allocationType != AllocationType::COMPUTE ||
                info.queueType.type == firstComputeIt->allocInfo.queueType.type) {
                continue;
            }
            const auto anchorRange = findPipelineHoistRange(templateSchedule, pos);
            if (anchorRange.has_value() && anchorRange->first >= reuseAnchor.value()) {
                earliestBankReuseTemplatePos = templateSchedule[reuseAnchor.value()].templatePos;
                log.trace("Hoisting approved with existing bank reuse from template position {0}", reuseAnchor.value());
                return templatePosTasksApprovedForHoisting;
            }
        }
    }

    const auto firstComputeExecutor = firstComputeIt->allocInfo.queueType.type;

    // If banks were not yet updated, try to alternate one executor bank in odd iterations
    if (banksUsageUpdated ||
        alternateOneExecutorBankInOddIterations(schedule, result, firstComputeExecutor, opPositionsToHoist, log)) {
        return templatePosTasksApprovedForHoisting;
    }

    return {};
}

void AddRemainingDeallocationsForTempBufs(const VfAllocateResult& result, const SchedulingLoop& loop,
                                          LoopScheduleResult& scheduleResult, const Logger& log) {
    ValueOrderedSet liveTemplateBuffers;
    for (const auto& entry : result.iterationSchedule) {
        for (auto buffer : entry.deallocations) {
            liveTemplateBuffers.erase(buffer);
        }
        for (const auto& [buffer, offset] : entry.allocations) {
            if (result.sharedExternalBuffers.find(buffer) == result.sharedExternalBuffers.end()) {
                liveTemplateBuffers.insert(buffer);
            }
        }
    }
    log.trace("Adding remaining deallocations for {0} temporary template buffers", liveTemplateBuffers.size());
    if (liveTemplateBuffers.empty() || scheduleResult.schedule.size() < 2) {
        return;
    }

    const auto posMap = buildBufferPositionMap(loop.loopBodies.front());
    for (size_t iteration = 0; iteration + 1 < scheduleResult.schedule.size(); ++iteration) {
        size_t nextIteration = iteration + 1;
        while (nextIteration < scheduleResult.schedule.size() && scheduleResult.schedule[nextIteration].empty()) {
            ++nextIteration;
        }
        if (nextIteration == scheduleResult.schedule.size()) {
            break;
        }
        auto& deallocations = scheduleResult.schedule[nextIteration].front().deallocations;
        for (auto templateBuffer : liveTemplateBuffers) {
            const auto buffer =
                    findIterationBufferMatchingTemplateBuffer(templateBuffer, posMap, loop.loopBodies[iteration]);
            if (scheduleResult.sharedExternalBuffers.find(buffer) == scheduleResult.sharedExternalBuffers.end() &&
                !llvm::is_contained(deallocations, buffer)) {
                deallocations.push_back(buffer);
                log.trace("Iteration {0}: release temporary buffer {1} from iteration {2} at the first operation",
                          nextIteration, buffer, iteration);
            }
        }
    }
}

LoopScheduleResult buildLoopScheduleResult(VfAllocateResult& result, const ComputeRegion& region,
                                           const SearchOutcome& outcome, const Logger& log) {
    LoopScheduleResult out;

    // Derive baseAlignment from the strictest operand alignment requirement up front: oddIterationBankOffset
    // below must be rounded up to it, otherwise addr + oddIterationBankOffset can violate a buffer's own
    // alignment even though addr itself was correctly aligned.
    vpux::AddressType baseAlignment = vpux::DEFAULT_CMX_ALIGNMENT;
    for (const auto& entry : result.iterationSchedule) {
        for (const auto& [v, _] : entry.allocations) {
            const auto bufAlign = vpux::getAlignment(v);
            baseAlignment = baseAlignment < bufAlign ? bufAlign : baseAlignment;
        }
    }

    AddressType oddIterationBankOffset = 0;
    auto selectedVFStrategy = outcome.selectedVFStrategy;
    if (selectedVFStrategy.has_value() && selectedVFStrategy->id == VPU::VFScenario::VF_PIPELINING &&
        selectedVFStrategy->separateDpuAndShvDoubleBuffering ==
                VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED) {
        // For pipelining, tryStrategy() stores doubled footprint as
        // persistent + 2 * bankSize. Convert that back to bankSize so
        // replication can place odd iterations into the upper bank.
        VPUX_THROW_UNLESS(result.peakUsedBytes >= result.persistentReservedBytes,
                          "UndefinedVF pipelining invariant violated: peakUsedBytes {0} < persistentReservedBytes {1}",
                          result.peakUsedBytes, result.persistentReservedBytes);
        const AddressType volatileBytes = result.peakUsedBytes - result.persistentReservedBytes;
        VPUX_THROW_UNLESS((volatileBytes % 2) == 0,
                          "UndefinedVF pipelining invariant violated: volatile footprint {0} must be even",
                          volatileBytes);
        // bankSize (volatileBytes / 2) is a raw high-water mark, not aligned to any boundary; round the
        // offset up so odd-iteration buffers keep their own alignment after the shift.
        oddIterationBankOffset = vpux::alignValUp(volatileBytes / 2, baseAlignment);
    }

    out.schedule =
            replicateTemplateScheduleAcrossAllLoopIterations(result, *region.schedulingLoop, oddIterationBankOffset);
    if (selectedVFStrategy.has_value() && (selectedVFStrategy->id == VPU::VFScenario::VF_PIPELINING ||
                                           selectedVFStrategy->id == VPU::VFScenario::VF_DPU_SHV_DOUBLE_BUFFERING)) {
        log.trace("UndefinedVF: VF_PIPELINING selected — applying pairwise hoisting rewrite "
                  "(oddIterationBankOffset={0}, iterations={1})",
                  oddIterationBankOffset, out.schedule.size());
        log.trace("UndefinedVF: pipelining feasible and applied for the first VF region");

        std::optional<mlir::DenseSet<size_t>> templatePosTasksApprovedForHoisting = std::nullopt;
        std::optional<size_t> earliestBankReuseTemplatePos;
        if (selectedVFStrategy->separateDpuAndShvDoubleBuffering ==
            VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED) {
            templatePosTasksApprovedForHoisting = updateIterAllocsAndGetOpsForHoistingForDpuAndShvDoubleBuffering(
                    out.schedule, result, region, earliestBankReuseTemplatePos, log);
        }
        // A successful hoist moves stages between adjacent iterations, so the
        // rewritten pairwise schedule already enables iteration overlap. Keep
        // the regular overlap path enabled only when no hoisting was applied.
        VFPipelineRewriteStats rewriteStats;
        out.enableIterationOverlap = !rewriteVFPipelinedScheduleIntoPairwiseSteps(
                out.schedule, templatePosTasksApprovedForHoisting, earliestBankReuseTemplatePos, &rewriteStats);
        out.pipelineHoistedEntries = rewriteStats.hoistedEntries;
        out.pipelineHoistedComputeOps = rewriteStats.hoistedComputeOps;
        // Note: dumpScheduleASCII can be used for visualization as below
        // dumpScheduleASCII(out.schedule, log, "after pairwise rewrite", regionIdx);
    }

    AddRemainingDeallocationsForTempBufs(result, *region.schedulingLoop, out, log);

    // `reservedSize` is the local working-area size the outer scheduler must
    // carve out for the loop body — i.e. the bytes occupied by per-iteration
    // TEMPORARY allocations. Confirmed persistents flow separately through
    // `sharedExternalBuffers` (allocated contiguously by the outer scheduler),
    // so the persistent zone bytes must be excluded here. Mirrors
    // `UndefinedTiling::usedMemory` semantics consumed at
    // feasible_memory_scheduler.cpp `prepareLoopRegion`.
    VPUX_THROW_UNLESS(result.peakUsedBytes >= result.persistentReservedBytes,
                      "UndefinedVF: peakUsedBytes {0} < persistentReservedBytes {1} (allocator invariant violated)",
                      result.peakUsedBytes, result.persistentReservedBytes);
    out.reservedSize = result.peakUsedBytes - result.persistentReservedBytes;
    out.sharedExternalBuffers = result.sharedExternalBuffers;
    for (auto shared : region.externalBuffers) {
        out.sharedExternalBuffers.insert(shared);
    }

    out.baseAlignment = baseAlignment;
    return out;
}

void verifyLocalSchedule(const LoopScheduleResult& scheduleResult) {
    struct LocalRange {
        vpux::AddressType offset = 0;
        vpux::AddressType size = 0;
        size_t producerOp = 0;
    };

    llvm::DenseMap<mlir::Value, LocalRange> liveLocalRanges;
    for (size_t iteration = 0; iteration < scheduleResult.schedule.size(); ++iteration) {
        const auto& iterationSchedule = scheduleResult.schedule[iteration];
        for (const auto& entry : iterationSchedule) {
            for (const auto& dealloc : entry.deallocations) {
                liveLocalRanges.erase(dealloc);
            }

            for (const auto& [buffer, offset] : entry.allocations) {
                const auto size = checked_cast<vpux::AddressType>(getTotalSize(buffer).count());
                for (const auto& [liveBuffer, liveRange] : liveLocalRanges) {
                    VPUX_THROW_WHEN(Partitioner::intersects(offset, size, liveRange.offset, liveRange.size),
                                    "UndefinedVF verifier: local offset overlap in iteration {0}: opIdx={1} "
                                    "allocates buffer {2} at [{3}, {4}) but live buffer {5} from opIdx={6} occupies "
                                    "[{7}, {8})",
                                    iteration, entry.allocInfo.opIdx, buffer, offset, offset + size, liveBuffer,
                                    liveRange.producerOp, liveRange.offset, liveRange.offset + liveRange.size);
                }
                liveLocalRanges[buffer] = {offset, size, entry.allocInfo.opIdx};
            }

            for (auto outBuffer : entry.allocInfo.outBuffers) {
                const auto hasLocalRange = liveLocalRanges.find(outBuffer) != liveLocalRanges.end();
                const auto isSharedExternal = scheduleResult.sharedExternalBuffers.find(outBuffer) !=
                                              scheduleResult.sharedExternalBuffers.end();
                VPUX_THROW_UNLESS(hasLocalRange || isSharedExternal,
                                  "UndefinedVF verifier: output buffer {0} produced by opIdx={1} in iteration {2} has "
                                  "no local allocation and is not listed as a shared external buffer",
                                  outBuffer, entry.allocInfo.opIdx, iteration);
            }
        }
    }
}

// Run allocator for given strategy recipe for VF compute region
// Create IterationSchedule if feasible, otherwise return infeasible result
VfAllocateResult tryStrategy(const VfStrategyRecipe& recipe, const ComputeRegion& region,
                             const ClassifierVFResult& classifier, AddressType memoryLimit, Logger log) {
    VfSchedStrategyDescriptor params{recipe.intraIterFetch, recipe.lastCompOverlapNextIterIn,
                                     recipe.separateDpuAndShvDoubleBuffering};

    if (recipe.id == VPU::VFScenario::VF_PIPELINING &&
        recipe.separateDpuAndShvDoubleBuffering !=
                VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED) {
        // Analytical feasibility gate for double-buffered VF pipelining:
        //   2*largestOpLocalBytes + persistentCandidateBytes <= memoryLimit
        // largestOpLocalBytes is the largest COMPUTE op's own (non-shared) footprint;
        // persistentCandidateBytes is the total size of buffers invariant across iterations.
        // Both values map onto classifier fields already computed
        // for that scenario:
        //   persistentCandidateBytes = persistentCandidateTotalBytes
        //   largestOpLocalBytes      = peakBaselineBytes - persistentCandidateBytes (peakBaselineBytes
        //             already excludes the largest op's own persistent candidates from
        //             persistentCandidateTotalBytes
        //             to avoid double counting; see computeMemoryStats() in classifier_vf.cpp)
        // Reserved space is already reflected in memoryLimit.
        const auto persistentCandidateBytes = classifier.persistentCandidateTotalBytes;
        const auto largestOpLocalBytes = saturatingSub(classifier.peakBaselineBytes, persistentCandidateBytes);
        if (2 * largestOpLocalBytes + persistentCandidateBytes > memoryLimit) {
            log.debug("VF_PIPELINING infeasible by analytical budget: 2*largestOpLocalBytes({0}) + "
                      "persistentCandidateBytes({1}) > memoryLimit({2})",
                      largestOpLocalBytes, persistentCandidateBytes, memoryLimit);
            VfAllocateResult infeasibleResult;
            return infeasibleResult;
        }

        // Pipelining is MINIMAL allocation on one bank + bank alternation at replication.
        // The allocator only answers "does one iteration fit in the one-bank budget?". Cross-iteration
        // double-buffering is handled entirely by the bank offset applied in
        // buildLoopScheduleResult — not by the allocator params
        //
        // The allocator places persistent candidates (single-copy, ~persistentCandidateBytes) and volatile
        // (to-be-doubled) buffers inside the same memory-limit budget. Splitting memoryLimit in half ignores
        // persistentCandidateBytes and either under- or over-constrains
        // the volatile bank relative to the formula above. Derive the one-bank budget so that
        // persistent + bankSize <= oneBankBudget implies 2*bankSize + persistent <= memoryLimit once
        // doubled:
        //   oneBankBudget = (memoryLimit + persistentCandidateBytes) / 2
        const AddressType oneBankBudget = static_cast<AddressType>((memoryLimit + persistentCandidateBytes) / 2);
        auto oneBankResult = VfAllocateLinear(region, classifier, oneBankBudget, params, log).performAllocation();
        if (!oneBankResult.feasible) {
            return oneBankResult;
        }

        VPUX_THROW_UNLESS(oneBankResult.peakUsedBytes >= oneBankResult.persistentReservedBytes,
                          "UndefinedVF pipelining invariant violated: one-bank peak {0} < persistent {1}",
                          oneBankResult.peakUsedBytes, oneBankResult.persistentReservedBytes);
        // buildLoopScheduleResult rounds the odd-iteration bank offset up to the strictest buffer
        // alignment, so bankSize must be pre-aligned here too — otherwise the aligned shift exceeds
        // bankSize and odd-iteration offsets land outside the reserved footprint computed below.
        AddressType baseAlignment = vpux::DEFAULT_CMX_ALIGNMENT;
        for (const auto& entry : oneBankResult.iterationSchedule) {
            for (const auto& [v, _] : entry.allocations) {
                const auto bufAlign = vpux::getAlignment(v);
                baseAlignment = baseAlignment < bufAlign ? bufAlign : baseAlignment;
            }
        }
        // Convert one-bank peak to pipelined total footprint:
        // peak = persistent + 2 * bankSize.
        const AddressType bankSize =
                vpux::alignValUp(oneBankResult.peakUsedBytes - oneBankResult.persistentReservedBytes, baseAlignment);
        oneBankResult.peakUsedBytes = oneBankResult.persistentReservedBytes + 2 * bankSize;

        // Decompose the analytical-vs-real gap into its independently measurable sources — only
        // computed/logged when the doubled peak actually exceeds memoryLimit below:
        //   classifier error    = peakLiveTemporaryBytes - largestOpLocalBytes (estimate too low)
        //   scan fragmentation  = bankSize - peakLiveTemporaryBytes (address-space gaps in the real allocator)
        //     strandedPersistent = persistentCandidateBytes - oneBankResult.persistentReservedBytes: bytes admitted
        //       as persistent but evicted mid-schedule and never reclaimed by the bump allocator (see
        //       findAndSpillPersistentBuffer in vf_allocate_linear.cpp) — usually the dominant term.
        //     residualFragmentation = whatever scan fragmentation remains after removing stranded-persistent
        //       bytes — real address-order-dependent packing gaps (e.g. a small dead buffer's hole being too
        //       small to reuse for a later, larger one).
        //
        // The analytical gate above is an idealized-packing estimate; the real linear-scan
        // allocator can still exceed it (fragmentation from address-based placement, eviction
        // order, etc.). Fail soft into the next recipe instead of aborting compilation.
        if (oneBankResult.peakUsedBytes > memoryLimit) {
            if (log.isActive(LogLevel::Trace) && isDeveloperBuild()) {
                const AddressType scanFragmentation = saturatingSub(bankSize, oneBankResult.peakLiveTemporaryBytes);
                const AddressType strandedPersistentBytes =
                        saturatingSub(persistentCandidateBytes, oneBankResult.persistentReservedBytes);
                const AddressType analyticalTotal = 2 * largestOpLocalBytes + persistentCandidateBytes;
                log.trace("VF_PIPELINING peak breakdown: analytical largestOpLocalBytes={0}, real ideal-packing "
                          "peak={1} (classifier error={2}), real bankSize={3} (scan fragmentation={4} = "
                          "strandedPersistent{5} + residual{6})",
                          largestOpLocalBytes, oneBankResult.peakLiveTemporaryBytes,
                          saturatingSub(oneBankResult.peakLiveTemporaryBytes, largestOpLocalBytes), bankSize,
                          scanFragmentation, strandedPersistentBytes,
                          saturatingSub(scanFragmentation, strandedPersistentBytes));
                log.trace("VF_PIPELINING infeasible after allocation: doubled peak {0} exceeds memoryLimit {1}; "
                          "reconciled as analytical({2}) + 2*scanFragmentation({3}) - strandedPersistent({4}) = "
                          "{5}",
                          oneBankResult.peakUsedBytes, memoryLimit, analyticalTotal, scanFragmentation,
                          strandedPersistentBytes, analyticalTotal + 2 * scanFragmentation - strandedPersistentBytes);
            }
            log.debug("VF_PIPELINING infeasible after allocation: doubled peak {0} exceeds memoryLimit {1}",
                      oneBankResult.peakUsedBytes, memoryLimit);
            VfAllocateResult infeasibleResult;
            return infeasibleResult;
        }

        return oneBankResult;
    }

    return VfAllocateLinear(region, classifier, memoryLimit, params, log).performAllocation();
}

}  // namespace

UndefinedVF::UndefinedVF(): UndefinedVF(Logger::global()) {
}

UndefinedVF::UndefinedVF(Logger log): _log(std::move(log)) {
    _log.setName("UndefinedVF");
}

llvm::StringRef UndefinedVF::getName() const {
    return "UndefinedVF";
}

// Perform search for a feasible strategy and build a schedule for the given VF loop region and memory size
SearchOutcome UndefinedVF::runStrategySearch(const AllocatorFn& allocator) const {
    return runStrategySearch(allocator, vfStrategyRecipes);
}

SearchOutcome UndefinedVF::runStrategySearch(const AllocatorFn& allocator,
                                             ArrayRef<VfStrategyRecipe> acceptedStrategies) const {
    VPUX_THROW_UNLESS(static_cast<bool>(allocator), "Allocator callback is empty");
    // Walk recipes in priority order and pick the FIRST feasible one.
    // TODO: In future more sophisticated approach could be tried where multiple strategies
    // are evaluated and the best one from cost perspective is picked
    SearchOutcome out;
    for (const auto& recipe : acceptedStrategies) {
        _log.trace("UndefinedVF: trying strategy {0} in VF recipe priority order", recipe);
        out.result = allocator(recipe);
        if (out.result.feasible) {
            _log.trace("UndefinedVF: first feasible strategy selected: {0} (peakUsed={1})",
                       stringifyVFScenario(recipe.id), out.result.peakUsedBytes);
            out.selectedVFStrategy = recipe;
            return out;
        }

        _log.trace("UndefinedVF: strategy {0} is infeasible or unsupported (peakUsed={1})",
                   stringifyVFScenario(recipe.id), out.result.peakUsedBytes);
    }
    return out;
}

LoopScheduleResult UndefinedVF::getScheduleStrategy(const ComputeRegion& loopRegion,
                                                    vpux::AddressType memorySize) const {
    return buildScheduleForStrategies(loopRegion, memorySize, vfStrategyRecipes);
}

LoopScheduleResult UndefinedVF::getScheduleStrategy(const ComputeRegion& loopRegion, vpux::AddressType memorySize,
                                                    ArrayRef<VfStrategyRecipe> acceptedStrategies) const {
    return buildScheduleForStrategies(loopRegion, memorySize, acceptedStrategies);
}

LoopScheduleResult UndefinedVF::buildScheduleForStrategies(const ComputeRegion& loopRegion,
                                                           vpux::AddressType memorySize,
                                                           ArrayRef<VfStrategyRecipe> acceptedStrategies) const {
    VPUX_THROW_WHEN(loopRegion.schedulingLoop == nullptr, "ComputeRegion has no scheduling loop");
    VPUX_THROW_UNLESS(loopRegion.schedulingLoop->type == LoopType::VF, "UndefinedVF invoked on non-VF loop type: {0}",
                      toString(loopRegion.schedulingLoop->type));

    const auto numIterations = loopRegion.schedulingLoop->loopBodies.size();

    LoopScheduleResult scheduleResult;

    if (numIterations == 0) {
        return scheduleResult;
    }

    // Step 1 — Classify the region.
    auto classifyLog = _log.nest();
    const auto classifier = classifyVFRegion(loopRegion, memorySize, classifyLog);
    // Classifier reported the region contains a structural pattern it cannot model
    // soundly. Early return from loop allocator
    if (!classifier.classifierSupportedRegion) {
        _log.warning("Classifier marked region as unsupported (reason={0}), returning empty schedule",
                     stringifyClassifierVFFallbackReason(classifier.fallbackReason));
        return scheduleResult;
    }

    // Currently VF loop allocator does not accept external buffers which are distinct between iterations
    // TODO: This will be enabled once E#229223 is done.
    for (const auto& group : classifier.explicitExternalGroups) {
        if (group.iterationValues.size() > 1) {
            _log.warning(
                    "Explicit external group has multiple iteration values. This is not supported yet by allocator");
            return scheduleResult;
        }
    }

    // Pipelining and DPU/SHV double buffering require mixed DPU+SHV compute in the template body.
    // This is the strategy feasibility gate before allocation is attempted.
    const bool hasMixedDpuShvCompute = supportsVFPipelining(loopRegion);
    // VF_PIPELINING alternates banks between consecutive iterations so it needs at least two of them.
    // Separate DPU/SHV pools of double buffering are also useful within a single iteration, cross iteration
    // parts (hoisting, odd iteration relocation) skip themselves for single iteration schedules.
    const bool canUsePipelining = hasMixedDpuShvCompute && numIterations >= 2;
    _log.trace(
            "UndefinedVF: VF region dump (iterations={0}, memoryLimit={1}, mixedDpuShv={2}, pipeliningSupported={3})",
            numIterations, memorySize, hasMixedDpuShvCompute, canUsePipelining);

    // Step 2 — Search best strategy.
    // Allocator callback: evaluates a recipe against the region's constraints.
    const AllocatorFn allocator = [&](const VfStrategyRecipe& recipe) {
        // If a strategy is structurally unsupported, mark only this recipe as
        // infeasible and continue searching for the next strategy.
        if (recipe.id == VPU::VFScenario::VF_DPU_SHV_DOUBLE_BUFFERING && !hasMixedDpuShvCompute) {
            _log.trace("Strategy {0} skipped: region has no mixed DPU+SHV compute", stringifyVFScenario(recipe.id));
            VfAllocateResult infeasibleResult;
            return infeasibleResult;
        }
        if (recipe.id == VPU::VFScenario::VF_PIPELINING && !canUsePipelining) {
            _log.trace("Strategy {0} skipped: needs mixed DPU+SHV compute and at least 2 iterations (iterations={1})",
                       stringifyVFScenario(recipe.id), numIterations);
            VfAllocateResult infeasibleResult;
            return infeasibleResult;
        }
        return tryStrategy(recipe, loopRegion, classifier, memorySize, _log);
    };

    auto outcome = runStrategySearch(allocator, acceptedStrategies);

    auto& chosen = outcome.result;
    _log.trace("UndefinedVF: strategy search result: feasible={0}, peakUsed={1}, memoryLimit={2}", chosen.feasible,
               chosen.peakUsedBytes, memorySize);
    if (outcome.selectedVFStrategy.has_value()) {
        _log.trace("UndefinedVF: Selected strategy: {0}", outcome.selectedVFStrategy.value());
    }

    if (!chosen.feasible) {
        _log.warning("No feasible schedule found (MINIMAL infeasible) for region (peakUsed={0}, memoryLimit={1}). "
                     "Single-iteration fit precondition violated.",
                     chosen.peakUsedBytes, memorySize);
        return scheduleResult;
    }

    // Step 3 — Replicate template for all iterations.
    scheduleResult = buildLoopScheduleResult(chosen, loopRegion, outcome, _log);

    // Step 4 — Verify.
    verifyLocalSchedule(scheduleResult);

#ifdef VPUX_DEVELOPER_BUILD
    llvm::DenseSet<mlir::Value> uniqueSpilledBuffers(chosen.spilledBuffers.begin(), chosen.spilledBuffers.end());
    const auto requestedStrategy = loopRegion.requestedVfStrategy.empty() ? "UNKNOWN" : loopRegion.requestedVfStrategy;
    const auto allocatedStrategy = stringifyVFScenario(outcome.selectedVFStrategy.value().id);
    const auto& stats = chosen.stats;
    const auto downgradedPersistent = saturatingSub(stats.persistentCandidates, stats.persistentRetained);
    const auto loopIndex = loopRegion.vfLoopIndex == std::numeric_limits<size_t>::max()
                                   ? std::string("UNKNOWN")
                                   : std::to_string(loopRegion.vfLoopIndex);
    _log.info("VF scheduling loop={0}: requested={1}, classifier={2}, "
              "allocated={3}, iterations={4}, opsPerIteration={5}, intraIterPrefetch={6}/{7} "
              "(cancelled={8}), spilledBuffers={9} (events={10}), persistentRetained={11}/{12} "
              "(initiallyAdmitted={13}, downgraded={14}), hoistedComputeOps={15} "
              "(entries={16})",
              loopIndex, requestedStrategy, stringifyPrefetchHint(classifier.prefetchHint), allocatedStrategy,
              numIterations, classifier.opsPerIteration, stats.intraIterPrefetched, stats.intraIterPrefetchCandidates,
              stats.intraIterPrefetchCancelled, uniqueSpilledBuffers.size(), chosen.spilledBuffers.size(),
              stats.persistentRetained, stats.persistentCandidates, stats.persistentInitiallyAdmitted,
              downgradedPersistent, scheduleResult.pipelineHoistedComputeOps, scheduleResult.pipelineHoistedEntries);
#endif

    return scheduleResult;
}

}  // namespace vpux::VPU
