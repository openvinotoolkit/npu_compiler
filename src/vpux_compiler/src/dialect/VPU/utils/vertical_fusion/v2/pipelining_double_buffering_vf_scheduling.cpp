//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/pipelining_double_buffering_vf_scheduling.hpp"
#include "vpux/compiler/dialect/VPU/utils/tile_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vf_scenario_cost_calculator.hpp"
#include "vpux/compiler/utils/attributes.hpp"

namespace vpux::VPU::VF::v2 {

PipeliningDoubleBufferingVFScheduling::PipeliningDoubleBufferingVFScheduling(
        Logger log, bool prefetching, std::shared_ptr<const VFCostStrategy> costStrategy)
        : PipeliningVFScheduling(log, prefetching, std::move(costStrategy)) {
}

bool PipeliningDoubleBufferingVFScheduling::isSupportedPattern(const VFConfig& config) const {
    const size_t supportedOpNumber = 2;
    return config.isPipelined() &&
           (config.hasReservedMemoryCalculator() || config.getOperationsForTiling().size() == supportedOpNumber);
}

bool PipeliningDoubleBufferingVFScheduling::validateScenario(VFConfig& config,
                                                             const TilingOperationStorage::UPtr& tilingInfo,
                                                             const Byte reservedMemory) const {
    if (!isSupportedPattern(config)) {
        return false;
    }

    const auto thresholdCMXSize = getTotalCMXSize(config.getOperationsForTiling().front());
    const auto tilingStrategy = getVFTilingStrategy(config, tilingInfo);
    const auto twoDimTilingWithOneFusionDim = getTwoDimTilingWithOneFusionDimInfo(config, tilingStrategy);
    constexpr size_t tileIndex = 0;
    if (twoDimTilingWithOneFusionDim.has_value() || config.hasReservedMemoryCalculator()) {
        // Formula for the whole memory step:
        //   2 * N0 + S0 + R + P <= totalCMX(firstOp)
        // N0 and S0 are sizes of distinct tile-0 buffers that vary across the slab or stay shared, respectively.
        // N0 needs current/next ping-pong copies; S0 and caller/pattern-specific reserved memory R stay single-copy.
        // P reserves a second copy of slab-shared intermediates unless the pattern already accounts for branch
        // residency. Producer/consumer aliases are counted once. Unlike ordinary VF pipelining, all memory-step buffers
        // contribute simultaneously, and the threshold uses full CMX rather than the 0.95 pipeline ratio.
        if (!tilingStrategy.has_value()) {
            return false;
        }
        const auto slab = getVFTileMemorySlab(config, tilingInfo, tilingStrategy.value());
        if (!slab.has_value()) {
            return false;
        }
        const auto memoryOperations = getVFTileMemoryOperations(config);
        const auto usage = getVFTileBufferUsage(config, tilingInfo, *slab, tileIndex, memoryOperations);
        if (!usage.has_value()) {
            return false;
        }
        const auto nextSlabReservedMemory =
                config.hasReservedMemoryCalculator() ? Byte(0) : usage->sharedIntermediateSize;
        return 2 * usage->nonSharedSize + usage->sharedSize + reservedMemory + nextSlabReservedMemory <=
               thresholdCMXSize;
    }

    SmallVector<Byte> opNotSharedSizes;
    Byte totalSharedSize = Byte(0);
    if (!calculateBufferSizes(config, tilingInfo, opNotSharedSizes, totalSharedSize)) {
        return false;
    }

    // Buffers holding the same data for every tile are allocated once, the rest need a ping-pong pair so the next
    // tile can be prefetched while both executors are busy with the current one.
    Byte totalNotSharedSize = Byte(0);
    for (auto size : opNotSharedSizes) {
        totalNotSharedSize += size;
    }

    // calculateBufferSizes reports a per-operation footprint, so a tensor produced and consumed inside the region is
    // charged by both its producer and its consumer. Summing those footprints requires discounting it once.
    const auto& operations = config.getOperationsForTiling();
    const int comparisonTileIndex = 1;
    for (auto* operation : operations) {
        auto opTiling = tilingInfo->getRef(operation, comparisonTileIndex);
        if (!opTiling.has_value()) {
            return false;
        }
        const auto& opTilingValue = opTiling.value().get();
        const auto& tiledTypes = config.getOperationTypes(operation, opTilingValue.second, opTilingValue.first.tiles);
        const auto inputCount = tiledTypes.size() - operation->getNumResults();
        for (auto operandIdx : irange(inputCount)) {
            auto* producer = operation->getOperand(operandIdx).getDefiningOp();
            if (producer != nullptr && llvm::is_contained(operations, producer)) {
                totalNotSharedSize -= tiledTypes[operandIdx].getTotalAllocSize();
            }
        }
    }

    return 2 * totalNotSharedSize + totalSharedSize + reservedMemory <= thresholdCMXSize;
}

VFScenario PipeliningDoubleBufferingVFScheduling::getType() const {
    return VFScenario::VF_DPU_SHV_DOUBLE_BUFFERING;
}

VFPipelineContainer PipeliningDoubleBufferingVFScheduling::getPipelining(
        VFConfig& config, int64_t tilesNumber, const TilingOperationStorage::UPtr& tilingInfo,
        const std::unique_ptr<VPU::LayerVPUNNCost>& costFunction) const {
    VFScenarioCostCalculationContext context(*this, config, tilesNumber, tilingInfo, costFunction, _log, _prefetching);
    PipeliningVFScenarioCostCalculator calculator(true);
    return calculator.getPipelining(context);
}

}  // namespace vpux::VPU::VF::v2
