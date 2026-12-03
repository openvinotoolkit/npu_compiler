//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/// @file loop_schedule_utils.cpp
/// @brief Predefined loop schedule generation for tiled compute regions.
///
/// Transforms ComputeRegion objects (produced by getComputeRegionsFromAsyncExec)
/// into predefined schedules that FeasibleMemoryScheduler replays during loop
/// region scheduling. Each recognized LoopType is mapped to a temporal tiling
/// strategy that determines buffer allocation order and ping-pong placement.
///
/// Usage: called in FeasibleAllocationPass after ComputeRegion extraction
/// before FeasibleMemoryScheduler construction which applies predefined schedules.

#include "vpux/compiler/dialect/VPU/utils/scheduling/loop_schedule_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/scheduling/undefined_tiling.hpp"
#include "vpux/compiler/dialect/VPU/utils/scheduling/undefined_vf.hpp"

#include <llvm/ADT/DenseSet.h>
#include <map>
#include <memory>
#include <string>

using namespace vpux;

namespace {

/// Map from LoopType to temporal tiling scenario name identifier
std::map<LoopType, std::string> getLoopTypeToScenarioMap(bool enableVfUndefinedScheduler) {
    std::map<LoopType, std::string> scenarios = {{LoopType::Tiling, "UNDEFINED_TILING"}};
    if (enableVfUndefinedScheduler) {
        scenarios.emplace(LoopType::VF, "UNDEFINED_VF");
    }
    return scenarios;
}

/// Create the per-LoopType scheduling scenario instances keyed by scenario name
std::map<std::string, std::unique_ptr<VPU::TilingScenarioInterface>> createTilingScenarios(
        bool enableVfUndefinedScheduler, Logger log) {
    std::map<std::string, std::unique_ptr<VPU::TilingScenarioInterface>> scenarios;
    scenarios["UNDEFINED_TILING"] = std::make_unique<VPU::UndefinedTiling>();
    if (enableVfUndefinedScheduler) {
        scenarios["UNDEFINED_VF"] = std::make_unique<VPU::UndefinedVF>(log);
    }
    return scenarios;
}

}  // namespace

ComputeRegionsSchedule vpux::VPU::generateLoopSchedules(const ComputeRegionVec& loopRegions,
                                                        vpux::AddressType memorySize, bool enableVfUndefinedScheduler,
                                                        Logger log, ArrayRef<VfStrategyRecipe> vfStrategiesSetToUse) {
    ComputeRegionsSchedule computeRegionsSchedule;

    auto loopTypeToScenarioMap = getLoopTypeToScenarioMap(enableVfUndefinedScheduler);
    auto tilingScenarios = createTilingScenarios(enableVfUndefinedScheduler, log);

    for (size_t idx = 0; idx < loopRegions.size(); ++idx) {
        const auto& computeRegion = loopRegions[idx];
        if (computeRegion.getLoopType() != LoopType::None) {
            log.trace("{0}", computeRegion);
        }
        if (computeRegion.getLoopType() == LoopType::None) {
            continue;
        }
        // Only support VF loops for recognized ICInner and U2 decoder regions.
        // VF loop allocator is not mature enough for generic patterns.
        // [E#202070] To enable VF loop for all VF regions by default.
        if (computeRegion.getLoopType() == LoopType::VF && !enableVfUndefinedScheduler) {
            if (!computeRegion.isICInnerVFRegion && !computeRegion.isDecoderVFRegion) {
                continue;
            }
            loopTypeToScenarioMap.emplace(LoopType::VF, "UNDEFINED_VF");
            tilingScenarios.try_emplace("UNDEFINED_VF", std::make_unique<VPU::UndefinedVF>(log));
            log.info("Enable UNDEFINED_VF scenario for {0} VF region {1}",
                     computeRegion.isDecoderVFRegion ? "U2 decoder" : "ICInner", idx);
        }

        auto scenarioIt = loopTypeToScenarioMap.find(computeRegion.getLoopType());
        if (scenarioIt == loopTypeToScenarioMap.end()) {
            continue;
        }

        const auto& scenarioName = scenarioIt->second;
        auto scenarioImplIt = tilingScenarios.find(scenarioName);
        VPUX_THROW_WHEN(scenarioImplIt == tilingScenarios.end(), "Temporal tiling scenario '{0}' not found",
                        scenarioName);
        // Forced strategies only apply to VF regions, whose scenario is the UndefinedVF scheduler.
        const bool useForcedVfStrategies = computeRegion.getLoopType() == LoopType::VF && !vfStrategiesSetToUse.empty();
        auto result = useForcedVfStrategies
                              ? static_cast<VPU::UndefinedVF&>(*scenarioImplIt->second)
                                        .getScheduleStrategy(computeRegion, memorySize, vfStrategiesSetToUse)
                              : scenarioImplIt->second->getScheduleStrategy(computeRegion, memorySize);
        if (result.empty()) {
            continue;
        }

        // Categorize operations from loop bodies into scheduling sets
        for (const auto& loop : computeRegion.schedulingLoop->loopBodies) {
            for (const auto& alloc : loop) {
                if (alloc.allocationType == AllocationType::DATA_IN && !alloc.hasInnerLoopDependency) {
                    // DATA_IN operations without inner loop dependencies (input DMAs)
                    // can be prefetched normally
                    computeRegionsSchedule.loopPrefetchInd.insert(alloc.opIdx);
                    continue;
                }
                // DATA_UPDATE, COMPUTE, and DATA_OUT operations require loop scheduling.
                computeRegionsSchedule.loopRegionInd.insert(alloc.opIdx);
            }
        }

        computeRegionsSchedule.scheduleResults[idx] = std::move(result);
    }

    return computeRegionsSchedule;
}
