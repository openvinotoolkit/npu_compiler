//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/core/schedule_builder_utils.hpp"

#include <llvm/ADT/DenseSet.h>

#include <optional>

namespace vpux::VPU {

bool supportsVFPipelining(const ComputeRegion& region);

struct VFPipelineRewriteStats {
    size_t rewrittenPairs = 0;
    size_t hoistedEntries = 0;
    size_t hoistedComputeOps = 0;
};

// Find a contiguous compute/input-DMA seed. Additional non-contiguous
// prerequisites are added later from the dependency graph.
std::optional<std::pair<size_t, size_t>> findPipelineHoistRange(const IterationSchedule& step, size_t computePos);

// Earliest insertion position after all allocations overlapping the hoisted entries
// have been released. A range still live at the end of the step cannot be reused.
std::optional<size_t> findPipelineBankReuseAnchor(const IterationSchedule& step,
                                                  ArrayRef<ComputeExplicitSchedule> hoistedEntries);

// Build a VF wavefront across adjacent iterations. Lead-executor computes are
// moved into the preceding step only with a complete hoistable closure of their
// DMA, dataflow, allocation/deallocation, and CMX-reuse dependencies. Surviving
// segments preserve source order, are placed before opposite-executor anchors,
// and are removed from their exact source positions. Returns true if any pair
// was rewritten; two-compute alternating bodies require explicit hoisting approval.
//
// `templatePosTasksApprovedForHoisting`, when set, restricts hoisting to the compute
// stages whose `ComputeExplicitSchedule::templatePos` it lists: a stage outside the set
// stays in its own iteration. The input DMAs of an approved stage are hoisted with it, as
// they form one unit - a compute moved ahead of the DMA filling its input would read a
// buffer that is not loaded yet. Unset means every dependency-safe stage may be hoisted.
// `earliestBankReuseTemplatePos` is a template schedule position, not a memory-bank
// index. When set, it is one conservative insertion boundary covering all banks and
// allocation ranges used by the hoisted segment: bank reuse is allowed only after
// every conflicting lifetime has ended. It is independent of
// `templatePosTasksApprovedForHoisting`: the boundary may also constrain an otherwise
// unrestricted dependency-safe hoist.
bool rewriteVFPipelinedScheduleIntoPairwiseSteps(
        PredefinedSchedule& schedule,
        const std::optional<mlir::DenseSet<size_t>>& templatePosTasksApprovedForHoisting = std::nullopt,
        std::optional<size_t> earliestBankReuseTemplatePos = std::nullopt, VFPipelineRewriteStats* stats = nullptr);

}  // namespace vpux::VPU
