//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/core/scheduling/vf_allocate_linear.hpp"
#include "vpux/compiler/dialect/VPU/utils/scheduling/vf_scenario_base.hpp"

#include <functional>
#include <optional>

namespace vpux::VPU {

// VF strategy recipe
struct VfStrategyRecipe {
    VPU::VFScenario id;
    VfSchedStrategyDescriptor::IntraIterFetch intraIterFetch;
    VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs lastCompOverlapNextIterIn;
    VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering separateDpuAndShvDoubleBuffering;

    void printFormat(llvm::raw_ostream& stream) const {
        stream << "VfStrategyRecipe{id=" << stringifyVFScenario(id) << ", intraIterFetch="
               << (intraIterFetch == VfSchedStrategyDescriptor::IntraIterFetch::ENABLED ? "ENABLED" : "DISABLED")
               << ", lastComputeOverlapWithNextIterInputs="
               << (lastCompOverlapNextIterIn == VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::ENABLED
                           ? "ENABLED"
                           : "DISABLED")
               << ", separateDpuAndShvDoubleBuffering="
               << (separateDpuAndShvDoubleBuffering ==
                                   VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED
                           ? "ENABLED"
                           : "DISABLED")
               << "}";
    }
};

// Outcome of runStrategySearch — carries the
// VfAllocateResult for selected strategy
struct SearchOutcome {
    VfAllocateResult result;
    std::optional<VfStrategyRecipe> selectedVFStrategy;
};

// Local region scheduler for Vertical Fusion (LoopType::VF) compute regions.
// Phase 1 stub (E#202070): only getScheduleStrategy is meaningful.
class UndefinedVF : public VFScenarioBase {
public:
    // Strategy-search allocator callback (see `runStrategySearch`):
    // evaluates a single recipe and returns an allocation result.
    using AllocatorFn = std::function<VfAllocateResult(const VfStrategyRecipe&)>;

    UndefinedVF();
    explicit UndefinedVF(Logger log);
    llvm::StringRef getName() const override;
    // Generates a schedule for the given VF loop region and memory size using a simple allocation strategy:
    //   1. Analyze buffer usage across iterations to identify shared buffers and dependencies. Classify buffers as
    //      persistent or temporary
    //   2. Reserve (not allocate) space for shared buffers
    //   3. Allocate per-iteration buffers depending on strategy
    LoopScheduleResult getScheduleStrategy(const ComputeRegion& loopRegion,
                                           vpux::AddressType memorySize) const override;

    // Test-only variant: try only `acceptedStrategies`, in the given order, instead of the
    // built-in recipe priority list. It lets a unit test pin the schedule to the strategy
    // it covers, so the test does not depend on which recipe the production list happens
    // to prefer. Not meant for production call sites.
    LoopScheduleResult getScheduleStrategy(const ComputeRegion& loopRegion, vpux::AddressType memorySize,
                                           ArrayRef<VfStrategyRecipe> acceptedStrategies) const;

    // Iterate over predefined list of strategies and return the first feasible one:
    // VF_PIPELINING, FULL_PREFETCHING, LASTOP_PREFETCHING, WEIGHTS_PREFETCHING, MINIMAL.
    // Note: unsupported recipes are treated as infeasible by the selected allocator implementation.
    SearchOutcome runStrategySearch(const AllocatorFn& allocator) const;

    // Same search over a caller-provided strategy list - see the test-only
    // getScheduleStrategy() overload above.
    SearchOutcome runStrategySearch(const AllocatorFn& allocator, ArrayRef<VfStrategyRecipe> acceptedStrategies) const;

private:
    // Shared body of both getScheduleStrategy() entry points: classify the region, search
    // `acceptedStrategies` for the first feasible one, replicate and verify its schedule.
    LoopScheduleResult buildScheduleForStrategies(const ComputeRegion& loopRegion, vpux::AddressType memorySize,
                                                  ArrayRef<VfStrategyRecipe> acceptedStrategies) const;

    Logger _log;
};

}  // namespace vpux::VPU
