//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/scheduling/pipeline_utils.hpp"
#include "vpux/compiler/utils/types.hpp"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>

#include <algorithm>
#include "vpux/compiler/dialect/config/IR/resources.hpp"
namespace vpux::VPU {

namespace {

enum class ComputeKind { DPU, SHV, OTHER };
using HoistDependencies = SmallVector<SmallVector<size_t>>;

// A group of entries moved from one iteration to the preceding iteration.
struct PipelineHoistSegment {
    SmallVector<size_t, 4> positions;
    SmallVector<ComputeExplicitSchedule, 4> entries;
};

}  // namespace

bool supportsVFPipelining(const ComputeRegion& region) {
    if (region.schedulingLoop == nullptr || region.schedulingLoop->loopBodies.empty()) {
        return false;
    }

    bool hasDPU = false;
    bool hasSHV = false;
    for (const auto& info : region.schedulingLoop->loopBodies.front()) {
        hasDPU |= info.queueType.type == config::ExecutorKind::DPU;
        hasSHV |= info.queueType.type == config::ExecutorKind::SHAVE_ACT;
        if (hasDPU && hasSHV) {
            return true;
        }
    }

    return false;
}

namespace {

// Find the first compute entry in a step.
std::optional<size_t> findFirstComputeEntry(const IterationSchedule& step) {
    for (size_t idx = 0; idx < step.size(); ++idx) {
        if (step[idx].allocInfo.allocationType == AllocationType::COMPUTE) {
            return idx;
        }
    }
    return std::nullopt;
}

// Map a compute entry to its executor kind used by pipelining placement logic.
ComputeKind getComputeKind(const ComputeExplicitSchedule& entry) {
    const auto kind = entry.allocInfo.queueType.type;
    if (kind == config::ExecutorKind::DPU) {
        return ComputeKind::DPU;
    }
    if (kind == config::ExecutorKind::SHAVE_ACT) {
        return ComputeKind::SHV;
    }
    return ComputeKind::OTHER;
}

// DATA_UPDATE transfers also produce compute inputs, but copy them within CMX.
bool isDmaEntry(const ComputeExplicitSchedule& entry) {
    return entry.allocInfo.allocationType == AllocationType::DATA_IN ||
           entry.allocInfo.allocationType == AllocationType::DATA_OUT ||
           entry.allocInfo.allocationType == AllocationType::DATA_UPDATE;
}

bool producesRequiredBuffer(const ComputeExplicitSchedule& entry, const llvm::DenseSet<mlir::Value>& required) {
    return llvm::any_of(entry.allocInfo.outBuffers, [&](mlir::Value buffer) {
        return required.contains(buffer);
    });
}

// Walking backwards through an entry replaces its outputs with its inputs.
// Deallocations must also follow their producers: replay may need to spill them.
void updateRequiredBuffers(const ComputeExplicitSchedule& entry, llvm::DenseSet<mlir::Value>& required) {
    for (auto buffer : entry.allocInfo.outBuffers) {
        required.erase(buffer);
    }
    required.insert(entry.allocInfo.inBuffers.begin(), entry.allocInfo.inBuffers.end());
    required.insert(entry.deallocations.begin(), entry.deallocations.end());
}

SmallVector<size_t> getComputePositions(const IterationSchedule& step, std::optional<ComputeKind> kind = std::nullopt) {
    SmallVector<size_t> computePositions;
    computePositions.reserve(step.size());
    for (size_t idx = 0; idx < step.size(); ++idx) {
        if (step[idx].allocInfo.allocationType != AllocationType::COMPUTE) {
            continue;
        }
        if (kind.has_value() && getComputeKind(step[idx]) != kind.value()) {
            continue;
        }
        computePositions.push_back(idx);
    }
    return computePositions;
}

bool isAlternatingComputePattern(const IterationSchedule& step) {
    const auto computePositions = getComputePositions(step);
    if (computePositions.size() < 2) {
        return false;
    }

    auto prevKind = getComputeKind(step[computePositions.front()]);
    if (prevKind == ComputeKind::OTHER) {
        return false;
    }

    for (size_t idx = 1; idx < computePositions.size(); ++idx) {
        const auto kind = getComputeKind(step[computePositions[idx]]);
        if (kind == ComputeKind::OTHER || kind == prevKind) {
            return false;
        }
        prevKind = kind;
    }

    return true;
}

// Build a predecessor graph for deciding whether an entry can be hoisted.
// `dependencies[pos]` contains every earlier schedule position that must move
// with `pos` to preserve:
//   - dataflow ordering between buffer writers and users
//   - allocation ownership before buffer use or production
//   - all recorded users before a buffer is deallocated
//   - deallocation before a later allocation reuses an overlapping CMX range.
// Selection walks this graph recursively, so an entry is hoisted only when its
// complete dependency closure can be hoisted with it.
HoistDependencies buildHoistDependencies(const IterationSchedule& step) {
    struct AllocationRange {
        AddressType offset = 0;
        AddressType size = 0;
        size_t owner = 0;
    };
    struct ReleasedRange {
        AllocationRange range;
        size_t releaser = 0;
    };

    HoistDependencies dependencies(step.size());
    llvm::DenseMap<mlir::Value, SmallVector<size_t>> writers;
    llvm::DenseMap<mlir::Value, SmallVector<size_t>> users;
    llvm::DenseMap<mlir::Value, AllocationRange> liveRanges;
    SmallVector<ReleasedRange> releasedRanges;

    // Replay the schedule in order while tracking dataflow and fixed-address lifetimes.
    for (size_t pos = 0; pos < step.size(); ++pos) {
        const auto& entry = step[pos];
        const auto addDependency = [&](size_t predecessor) {
            if (predecessor != pos && !llvm::is_contained(dependencies[pos], predecessor)) {
                dependencies[pos].push_back(predecessor);
            }
        };

        // Preserve all recorded users and the allocation owner before releasing a buffer.
        for (auto buffer : entry.deallocations) {
            // Make every earlier reader or writer precede the release.
            for (auto user : users[buffer]) {
                addDependency(user);
            }
            users.erase(buffer);
            writers.erase(buffer);
            const auto live = liveRanges.find(buffer);
            if (live != liveRanges.end()) {
                addDependency(live->second.owner);
                releasedRanges.push_back({live->second, pos});
                liveRanges.erase(live);
            }
        }

        // Preserve deallocation-before-allocation ordering when a fixed CMX range is reused.
        for (const auto& [buffer, offset] : entry.allocations) {
            const auto size = checked_cast<AddressType>(getTotalSize(buffer).count());
            // Make every overlapping range release precede its reuse.
            for (const auto& released : releasedRanges) {
                if (offset < released.range.offset + released.range.size && released.range.offset < offset + size) {
                    addDependency(released.releaser);
                }
            }
            liveRanges[buffer] = {offset, size, pos};
        }

        // Preserve allocation ownership and writer-before-reader dataflow for every input.
        for (auto buffer : entry.allocInfo.inBuffers) {
            const auto allocation = liveRanges.find(buffer);
            if (allocation != liveRanges.end()) {
                addDependency(allocation->second.owner);
            }
            // Make every earlier writer of the input precede this reader.
            for (auto writer : writers[buffer]) {
                addDependency(writer);
            }
        }
        // Preserve allocation ownership and earlier-user ordering before overwriting an output.
        for (auto buffer : entry.allocInfo.outBuffers) {
            const auto allocation = liveRanges.find(buffer);
            if (allocation != liveRanges.end()) {
                addDependency(allocation->second.owner);
            }
            // Make recorded users precede a new write to the same buffer.
            for (auto user : users[buffer]) {
                addDependency(user);
            }
        }
        // Record this entry as a reader so a later deallocation or overwrite stays behind it.
        for (auto buffer : entry.allocInfo.inBuffers) {
            users[buffer].push_back(pos);
        }
        // Record this entry as the latest writer and as a user of each produced buffer.
        for (auto buffer : entry.allocInfo.outBuffers) {
            writers[buffer].push_back(pos);
            users[buffer].push_back(pos);
        }
    }

    return dependencies;
}

// Recursively add `pos` and all of its predecessors to a proposed hoist set.
// The closure is rejected if it reaches an entry that cannot participate in
// this wave: an opposite-executor compute, an unsupported non-DMA operation, or
// an entry carrying an inner-loop dependency. Returning false leaves the caller
// free to discard the proposed set, while true guarantees that every dependency
// required by `pos` is marked in `selected`.
bool selectDependencyClosure(const IterationSchedule& step, const HoistDependencies& dependencies, size_t pos,
                             ComputeKind leadKind, SmallVector<bool>& selected) {
    if (selected[pos]) {
        return true;
    }

    const auto& entry = step[pos];
    const bool incompatibleCompute =
            entry.allocInfo.allocationType == AllocationType::COMPUTE && getComputeKind(entry) != leadKind;
    const bool unsupportedEntry = entry.allocInfo.allocationType != AllocationType::COMPUTE && !isDmaEntry(entry);
    if (entry.allocInfo.hasInnerLoopDependency || incompatibleCompute || unsupportedEntry) {
        return false;
    }

    for (auto predecessor : dependencies[pos]) {
        if (!selectDependencyClosure(step, dependencies, predecessor, leadKind, selected)) {
            return false;
        }
    }
    selected[pos] = true;
    return true;
}

// Remove entries that became unsafe after candidate selection. A selected DMA
// must stay behind if one of its produced buffers is consumed by an unhoisted
// entry, and any selected entry must stay behind if one of its predecessors is
// unselected. Removing one entry can invalidate its dependents, so repeat until
// the selected set reaches a fixed point.
void pruneIncompleteHoists(const IterationSchedule& step, const HoistDependencies& dependencies,
                           SmallVector<bool>& selected) {
    bool changed = true;
    while (changed) {
        changed = false;
        llvm::DenseSet<mlir::Value> unhoistedInputs;
        for (size_t pos = 0; pos < step.size(); ++pos) {
            if (!selected[pos]) {
                unhoistedInputs.insert(step[pos].allocInfo.inBuffers.begin(), step[pos].allocInfo.inBuffers.end());
            }
        }

        for (size_t pos = 0; pos < step.size(); ++pos) {
            if (!selected[pos]) {
                continue;
            }
            const bool dmaFeedsUnhoistedEntry =
                    isDmaEntry(step[pos]) && producesRequiredBuffer(step[pos], unhoistedInputs);
            const bool dependencyWasPruned = llvm::any_of(dependencies[pos], [&](size_t predecessor) {
                return !selected[predecessor];
            });
            if (dmaFeedsUnhoistedEntry || dependencyWasPruned) {
                selected[pos] = false;
                changed = true;
            }
        }
    }
}

// True when the caller allows this entry's template position to leave its iteration.
// Without a restriction list every stage is allowed.
bool isApprovedForHoisting(const ComputeExplicitSchedule& entry,
                           const std::optional<mlir::DenseSet<size_t>>& templatePosTasksApprovedForHoisting) {
    if (!templatePosTasksApprovedForHoisting.has_value()) {
        return true;
    }
    return templatePosTasksApprovedForHoisting->contains(entry.templatePos);
}

// Build the dependency-closed stages that may move from `nextStep` into the
// preceding iteration. Each lead-executor compute starts as a candidate seed:
// its input-DMA chain and all data, allocation, deallocation, and CMX-reuse
// predecessors are selected recursively. Candidates whose closure reaches an
// unhoistable entry are skipped, then forward relationships to unhoisted work
// are pruned to a fixed point. Finally, selected positions are emitted in their
// original order and split into segments ending at each selected compute. A
// segment may therefore contain non-contiguous source positions, which allows a
// required deallocation to move without hoisting an unrelated iteration prefix.
//
// A compute the caller did not approve for hoisting is left out: the segment is never
// built for it, so neither the compute nor its input DMAs leave the iteration.
SmallVector<PipelineHoistSegment, 2> collectPipelineHoistSegments(
        const IterationSchedule& nextStep, ComputeKind leadKind,
        const std::optional<mlir::DenseSet<size_t>>& templatePosTasksApprovedForHoisting) {
    SmallVector<PipelineHoistSegment, 2> segments;

    const auto computePositions = getComputePositions(nextStep);
    if (computePositions.size() == 2 && isAlternatingComputePattern(nextStep) &&
        !templatePosTasksApprovedForHoisting.has_value()) {
        return segments;
    }

    const auto dependencies = buildHoistDependencies(nextStep);
    SmallVector<bool> selected(nextStep.size(), false);
    for (const auto computePos : computePositions) {
        if (getComputeKind(nextStep[computePos]) != leadKind) {
            continue;
        }
        if (!isApprovedForHoisting(nextStep[computePos], templatePosTasksApprovedForHoisting)) {
            continue;
        }

        const auto hoistRange = findPipelineHoistRange(nextStep, computePos);
        if (!hoistRange.has_value()) {
            continue;
        }

        const auto [startPos, endPos] = hoistRange.value();
        auto proposed = selected;
        bool canHoist = true;
        for (size_t pos = startPos; pos < endPos; ++pos) {
            if (!selectDependencyClosure(nextStep, dependencies, pos, leadKind, proposed)) {
                canHoist = false;
                break;
            }
        }
        if (canHoist) {
            selected = std::move(proposed);
        }
    }

    pruneIncompleteHoists(nextStep, dependencies, selected);
    PipelineHoistSegment segment;
    for (size_t pos = 0; pos < nextStep.size(); ++pos) {
        if (!selected[pos]) {
            continue;
        }
        segment.positions.push_back(pos);
        segment.entries.push_back(nextStep[pos]);
        if (nextStep[pos].allocInfo.allocationType == AllocationType::COMPUTE) {
            segments.push_back(std::move(segment));
            segment = PipelineHoistSegment{};
        }
    }
    return segments;
}

// Assigns segments to anchor groups. With enough anchors this is a 1:1 mapping
// (unchanged from before); when segments outnumber anchors, the first
// (anchorCount - 1) segments each keep their own anchor and the remaining overflow
// segments are all merged into the last anchor's group. The full overflow chain is
// always merged as one unit - partially hoisting it can split a buffer's allocation
// from its consumer across the iteration boundary (see UndefinedVF verifier failures).
SmallVector<SmallVector<size_t, 4>, 2> groupSegmentsByAnchor(ArrayRef<PipelineHoistSegment> segments,
                                                             size_t anchorCount) {
    SmallVector<SmallVector<size_t, 4>, 2> groups;
    const size_t segmentCount = segments.size();
    if (segmentCount <= anchorCount) {
        for (size_t idx = 0; idx < segmentCount; ++idx) {
            groups.push_back({idx});
        }
        return groups;
    }

    const size_t keepIndividual = anchorCount - 1;
    for (size_t idx = 0; idx < keepIndividual; ++idx) {
        groups.push_back({idx});
    }

    SmallVector<size_t, 4> mergedGroup;
    for (size_t idx = keepIndividual; idx < segmentCount; ++idx) {
        mergedGroup.push_back(idx);
    }
    if (!mergedGroup.empty()) {
        groups.push_back(std::move(mergedGroup));
    }
    return groups;
}

bool insertPipelineSegmentsBeforeOppositeKind(IterationSchedule& currStep, IterationSchedule& nextStep,
                                              SmallVectorImpl<PipelineHoistSegment>& segments, ComputeKind leadKind,
                                              std::optional<size_t> earliestBankReuseTemplatePos,
                                              VFPipelineRewriteStats* stats) {
    if (segments.empty()) {
        return false;
    }

    const auto oppositeKind = leadKind == ComputeKind::DPU ? ComputeKind::SHV : ComputeKind::DPU;
    const auto oppositeComputePositions = getComputePositions(currStep, oppositeKind);
    if (oppositeComputePositions.empty()) {
        return false;
    }

    const auto groups = groupSegmentsByAnchor(segments, oppositeComputePositions.size());
    if (groups.empty()) {
        return false;
    }

    // Anchor before the opposite kind's own input DMAs (not between them and its compute),
    // so the hoisted lead-kind work is fully in place before the opposite kind starts fetching.
    SmallVector<size_t> anchorPositions;
    anchorPositions.reserve(groups.size());
    size_t oppositeIdx = 0;
    for (size_t idx = 0; idx < groups.size(); ++idx) {
        size_t earliestAnchor = 0;
        if (earliestBankReuseTemplatePos.has_value()) {
            for (const auto segIdx : groups[idx]) {
                const auto reuseAnchor = findPipelineBankReuseAnchor(currStep, segments[segIdx].entries);
                if (!reuseAnchor.has_value()) {
                    return false;
                }
                earliestAnchor = std::max(earliestAnchor, reuseAnchor.value());
            }
        }
        for (; oppositeIdx < oppositeComputePositions.size(); ++oppositeIdx) {
            const auto hoistRange = findPipelineHoistRange(currStep, oppositeComputePositions[oppositeIdx]);
            const auto anchor = hoistRange.has_value() ? hoistRange->first : oppositeComputePositions[oppositeIdx];
            if (anchor >= earliestAnchor && (!earliestBankReuseTemplatePos.has_value() ||
                                             currStep[anchor].templatePos >= earliestBankReuseTemplatePos.value())) {
                anchorPositions.push_back(anchor);
                ++oppositeIdx;
                break;
            }
        }
        if (anchorPositions.size() != idx + 1) {
            return false;
        }
    }

    SmallVector<bool> eraseMask(nextStep.size(), false);
    size_t hoistedEntryCount = 0;
    size_t hoistedComputeCount = 0;
    for (const auto& group : groups) {
        for (const auto segIdx : group) {
            const auto& segment = segments[segIdx];
            hoistedEntryCount += segment.entries.size();
            hoistedComputeCount += llvm::count_if(segment.entries, [](const auto& entry) {
                return entry.allocInfo.allocationType == AllocationType::COMPUTE;
            });
            for (const auto position : segment.positions) {
                eraseMask[position] = true;
            }
        }
    }

    IterationSchedule rewrittenCurrent;
    rewrittenCurrent.reserve(currStep.size() + hoistedEntryCount);
    size_t groupIdx = 0;
    for (size_t idx = 0; idx < currStep.size(); ++idx) {
        if (groupIdx < groups.size() && anchorPositions[groupIdx] == idx) {
            for (const auto segIdx : groups[groupIdx]) {
                for (const auto& entry : segments[segIdx].entries) {
                    rewrittenCurrent.push_back(entry);
                }
            }
            ++groupIdx;
        }
        rewrittenCurrent.push_back(currStep[idx]);
    }

    IterationSchedule rewrittenNext;
    rewrittenNext.reserve(nextStep.size() - hoistedEntryCount);
    for (size_t idx = 0; idx < nextStep.size(); ++idx) {
        if (!eraseMask[idx]) {
            rewrittenNext.push_back(nextStep[idx]);
        }
    }

    currStep = std::move(rewrittenCurrent);
    nextStep = std::move(rewrittenNext);
    if (stats != nullptr) {
        ++stats->rewrittenPairs;
        stats->hoistedEntries += hoistedEntryCount;
        stats->hoistedComputeOps += hoistedComputeCount;
    }
    return true;
}

}  // namespace

std::optional<size_t> findPipelineBankReuseAnchor(const IterationSchedule& step,
                                                  ArrayRef<ComputeExplicitSchedule> hoistedEntries) {
    SmallVector<std::pair<AddressType, AddressType>> ranges;
    for (const auto& entry : hoistedEntries) {
        for (const auto& [buffer, offset] : entry.allocations) {
            ranges.emplace_back(offset, checked_cast<AddressType>(getTotalSize(buffer).count()));
        }
    }

    llvm::DenseSet<mlir::Value> conflictingBuffers;
    size_t anchor = 0;
    for (size_t pos = 0; pos < step.size(); ++pos) {
        for (auto buffer : step[pos].deallocations) {
            if (conflictingBuffers.erase(buffer)) {
                // Deallocations belong to this entry; insert only after it has run.
                anchor = pos + 1;
            }
        }
        for (const auto& [buffer, offset] : step[pos].allocations) {
            const auto allocationOffset = offset;
            const auto size = checked_cast<AddressType>(getTotalSize(buffer).count());
            if (llvm::any_of(ranges, [&](const auto& range) {
                    return allocationOffset < range.first + range.second && range.first < allocationOffset + size;
                })) {
                conflictingBuffers.insert(buffer);
            }
        }
    }
    if (!conflictingBuffers.empty()) {
        return std::nullopt;
    }
    return anchor;
}

// Find a contiguous compute/input-DMA seed. Additional non-contiguous
// prerequisites are added later from the dependency graph.
std::optional<std::pair<size_t, size_t>> findPipelineHoistRange(const IterationSchedule& step, size_t computePos) {
    VPUX_THROW_UNLESS(computePos < step.size(), "Compute position {0} outside the step (size {1})", computePos,
                      step.size());

    llvm::DenseSet<mlir::Value> required;
    updateRequiredBuffers(step[computePos], required);

    size_t startIdx = computePos;
    for (size_t idx = computePos; idx > 0; --idx) {
        const auto& prevEntry = step[idx - 1];
        if (!isDmaEntry(prevEntry) || prevEntry.allocInfo.allocationType == AllocationType::DATA_OUT) {
            break;
        }
        if (!producesRequiredBuffer(prevEntry, required)) {
            continue;
        }
        // Include intervening entries too, and resolve their inputs on the
        // remaining backward walk rather than checking only the compute inputs.
        for (size_t pos = startIdx; pos > idx - 1; --pos) {
            updateRequiredBuffers(step[pos - 1], required);
        }
        startIdx = idx - 1;
    }

    return std::make_pair(startIdx, computePos + 1);
}

bool rewriteVFPipelinedScheduleIntoPairwiseSteps(
        PredefinedSchedule& schedule, const std::optional<mlir::DenseSet<size_t>>& templatePosTasksApprovedForHoisting,
        std::optional<size_t> earliestBankReuseTemplatePos, VFPipelineRewriteStats* stats) {
    if (earliestBankReuseTemplatePos.has_value()) {
        const auto boundaryExists = llvm::any_of(schedule, [&](const auto& step) {
            return llvm::any_of(step, [&](const auto& entry) {
                return entry.templatePos == earliestBankReuseTemplatePos.value();
            });
        });
        VPUX_THROW_UNLESS(boundaryExists, "Bank-reuse template position {0} is absent from the schedule",
                          earliestBankReuseTemplatePos.value());
    }

    // Process adjacent iteration pairs from left to right. The first compute in
    // the next step selects the lead executor for that wave. For every compute
    // on that executor, collectPipelineHoistSegments builds a dependency-closed
    // candidate containing the required DMA chain, data producers, allocation
    // owners, deallocations, and CMX-reuse predecessors; incomplete closures are
    // pruned before any schedule mutation. The surviving ordered segments are
    // inserted before opposite-executor anchors in the current step and removed
    // from their exact source positions in the next step. Two-compute alternating
    // bodies use ordinary iteration overlap unless explicit bank-safe hoisting approval is supplied.
    // Return true when at least one adjacent pair was rewritten.
    // When `templatePosTasksApprovedForHoisting` is set, only the stages whose template
    // position it lists are considered - see collectPipelineHoistSegments().
    if (stats != nullptr) {
        *stats = {};
    }
    bool hoisted = false;
    for (size_t iter = 0; iter + 1 < schedule.size(); ++iter) {
        auto& currStep = schedule[iter];
        auto& nextStep = schedule[iter + 1];

        const auto firstComputePos = findFirstComputeEntry(nextStep);
        if (!firstComputePos.has_value()) {
            continue;
        }

        const auto leadKind = getComputeKind(nextStep[firstComputePos.value()]);
        if (leadKind == ComputeKind::OTHER) {
            continue;
        }

        auto segments = collectPipelineHoistSegments(nextStep, leadKind, templatePosTasksApprovedForHoisting);
        if (segments.empty()) {
            continue;
        }

        hoisted |= insertPipelineSegmentsBeforeOppositeKind(currStep, nextStep, segments, leadKind,
                                                            earliestBankReuseTemplatePos, stats);
    }
    return hoisted;
}

}  // namespace vpux::VPU
