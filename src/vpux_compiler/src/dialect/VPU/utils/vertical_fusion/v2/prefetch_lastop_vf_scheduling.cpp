//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/prefetch_lastop_vf_scheduling.hpp"
#include "vpux/compiler/dialect/VPU/utils/tile_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_utils.hpp"
#include "vpux/compiler/utils/attributes.hpp"

namespace vpux::VPU::VF::v2 {
PrefetchingLastOpVFScheduling::PrefetchingLastOpVFScheduling(Logger log, bool prefetching,
                                                             std::shared_ptr<const VFCostStrategy> costStrategy)
        : v2::VFScheduling(log, prefetching, std::move(costStrategy)) {
}

bool PrefetchingLastOpVFScheduling::validateScenario(VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
                                                     const Byte reservedMemory) const {
    if (tilingInfo == nullptr) {
        return false;
    }

    auto outputOperations = config.getOutputs();
    VPUX_THROW_WHEN(outputOperations.empty(), "No output operations found for {0}", config.getSubgraph());
    auto* lastOp = outputOperations.back();
    const auto tilingStrategy = getVFTilingStrategy(config, tilingInfo);
    const auto twoDimTilingWithOneFusionDim = getTwoDimTilingWithOneFusionDimInfo(config, tilingStrategy);
    const auto thresholdCMXSize = twoDimTilingWithOneFusionDim.has_value() ? getTotalCMXSize(lastOp)
                                                                           : getTotalCMXFragmentationAwareSize(lastOp);
    if (twoDimTilingWithOneFusionDim.has_value()) {
        // Within a slab, overlap the next last-op tile's external input DMA with the current last-op compute.
        // The current output remains live until its DMA completes, so the next iteration also needs an output
        // buffer. Shared weights are already included in W_last.
        constexpr size_t tileIndex = 0;
        const auto opTiling = tilingInfo->getRef(lastOp, tileIndex);
        if (!opTiling.has_value()) {
            return false;
        }
        const auto& opTilingValue = opTiling->get();
        const auto lastOpSize = config.getOperationRequiredCMX(lastOp, opTilingValue.second, opTilingValue.first.tiles);
        const SmallVector<mlir::Operation*> operations{lastOp};
        const auto usage = getVFSlabPrefetchIO(config, tilingInfo, operations);
        if (!usage.has_value()) {
            return false;
        }
        const auto requiredSize = lastOpSize + usage->externalInputSize + usage->externalOutputSize + reservedMemory;
        _log.trace("Slab last-op prefetch at {0}: tiling={1}, working={2}, input={3}, output={4}, reserved={5}, "
                   "required={6}, threshold={7}",
                   lastOp->getLoc(), tilingStrategy.value(), lastOpSize, usage->externalInputSize,
                   usage->externalOutputSize, reservedMemory, requiredSize, thresholdCMXSize);
        return requiredSize < thresholdCMXSize;
    }

    // assuming almost all tiles are same
    const auto index = 0;
    auto inputSize =
            getInputsSize(config, tilingInfo) - getSharedSizeByAllTiles(config.getInputs(), config, tilingInfo);

    auto opTiling = tilingInfo->getRef(lastOp, index);
    VPUX_THROW_WHEN(!opTiling.has_value(), "There is no information about tile {0} of operation {1}", index, *lastOp);

    const auto& opTilingValue = opTiling.value().get();
    auto lastOpSize = config.getOperationRequiredCMX(lastOp, opTilingValue.second, opTilingValue.first.tiles);
    lastOpSize -= getSharedSizeByAllTiles({lastOp}, config, tilingInfo);

    auto sharedSize = getSharedSizeByAllTiles(config.getVFOperations().getArrayRef(), config, tilingInfo);

    return inputSize + sharedSize + lastOpSize + reservedMemory < thresholdCMXSize;
}

VFScenario PrefetchingLastOpVFScheduling::getType() const {
    return VFScenario::LASTOP_PREFETCHING;
}

}  // namespace vpux::VPU::VF::v2
