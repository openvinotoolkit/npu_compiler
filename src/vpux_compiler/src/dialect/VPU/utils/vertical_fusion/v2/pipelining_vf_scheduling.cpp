//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/pipelining_vf_scheduling.hpp"
#include "vpux/compiler/dialect/VPU/utils/tile_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vf_scenario_cost_calculator.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_pipeline_container.hpp"
#include "vpux/compiler/utils/attributes.hpp"
#include "vpux/utils/core/string_ref.hpp"

static constexpr double PIPELINING_AVAILABLE_RATIO = 0.95;

struct OpIndexWithCost {
    size_t tileIdx;
    size_t opIdx;
    std::optional<vpux::VPU::StrategyCost> cost;
};

namespace vpux::VPU::VF::v2 {
PipeliningVFScheduling::PipeliningVFScheduling(Logger log, bool prefetching,
                                               std::shared_ptr<const VFCostStrategy> costStrategy)
        : VFScheduling(log, prefetching, std::move(costStrategy)) {
}

bool PipeliningVFScheduling::calculateBufferSizes(VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
                                                  SmallVector<Byte>& opNotSharedSizes, Byte& sharedSize) const {
    if (tilingInfo == nullptr) {
        return false;
    }

    auto operations = config.getOperationsForTiling();
    VPUX_THROW_WHEN(operations.empty(), "There is no operations in the subgraph {0}", config.getSubgraph());

    const auto isChannelOnlyTiling = [](ShapeRef tilingAxis) {
        const auto channelIdx = static_cast<size_t>(Dims4D::Act::C.ind());
        return tilingAxis.size() > channelIdx && llvm::all_of(tilingAxis.raw() | indexed, [&](const auto& item) {
                   return (item.value() > 1) == (item.index() == channelIdx);
               });
    };

    // check not first tile, cause all offsets of the first tile is 0, we cannot detect shared inputs
    const int index = 1;
    opNotSharedSizes.clear();
    opNotSharedSizes.reserve(operations.size());
    sharedSize = Byte(0);
    for (auto* operation : operations) {
        auto opTiling = tilingInfo->getRef(operation, index);
        if (!opTiling.has_value()) {
            return false;
        }
        Byte sharedInputsSize = Byte(0);
        Byte crossTileSharedSize = Byte(0);
        const auto& opTilingValue = opTiling.value().get();
        const auto isOpChannelOnlyTiling = isChannelOnlyTiling(opTilingValue.second.axis);
        auto tiledTypes = config.getOperationTypes(operation, opTilingValue.second, opTilingValue.first.tiles);
        auto tilingSize = tiledTypes.size();
        auto isInplaceOp = false;
        if (operation->hasAttr(isInPlace)) {
            auto isInplaceAttr = mlir::dyn_cast<mlir::BoolAttr>(operation->getAttr(isInPlace));
            VPUX_THROW_WHEN(isInplaceAttr == nullptr, "Unexpected attribute type for op '{0};", operation->getLoc());
            isInplaceOp = isInplaceAttr.getValue();
        }

        const auto outputSize = operation->getNumResults();
        // Get the input size that requires buffer allocation
        // The tilingSize includes the output, so we need to subtract num results by default.
        VPUX_THROW_WHEN(tilingSize <= outputSize || tilingSize - outputSize > operation->getNumOperands() ||
                                tilingSize - outputSize > opTilingValue.first.tiles.size(),
                        "Incompatible number of tiles {0} for {1}", tilingSize, *operation);
        auto inputSize = tilingSize - outputSize;

        for (auto operandIndex : irange(inputSize)) {
            auto offsets = opTilingValue.first.tiles[operandIndex].offsets;

            auto operandType = mlir::cast<vpux::NDTypeInterface>(operation->getOperand(operandIndex).getType());
            // With channel tiling an operand produced inside the subgraph is the producer's output buffer, whose
            // ping-pong pair is already charged by the producer's own check, so count it once.
            auto* producer = operation->getOperand(operandIndex).getDefiningOp();
            const auto isSubgraphInternal =
                    isOpChannelOnlyTiling && producer != nullptr && config.getVFOperations().contains(producer);
            // looking for operands without tiling
            if (!isSubgraphInternal && offsets != Shape(operandType.getRank(), 0)) {
                continue;
            }
            VPUX_THROW_WHEN(tiledTypes.size() <= operandIndex, "Incorrect tiling info of operation {0} for operand {1}",
                            *operation, operandIndex);
            const auto operandSize = tiledTypes[operandIndex].getTotalAllocSize();
            sharedInputsSize += operandSize;
            if (!isSubgraphInternal) {
                crossTileSharedSize += operandSize;
            }
        }

        sharedSize += crossTileSharedSize;
        if (isInplaceOp) {
            /* when the op is a inplace op, for example inplace eltwise op, which means the output will reuse the input
             buffer as output, so we need to remove it from the operand list to avoid duplicated calculation.
             For example, with the VF op pattern:

                                            Input0    Input1
                                                \      /
                                               EltwiseOp
                                                   |
                                                 Output0
                                                   |
                                                SoftMaxOp
                                                   |

            The total size for eltwisop should be Input0 + Input1 when it's a inplace op.
            */
            tiledTypes.resize(inputSize);
        }

        opNotSharedSizes.emplace_back(VPU::getRequiredCMXSize(tiledTypes) - sharedInputsSize);
    }

    return true;
}

bool PipeliningVFScheduling::validateScenario(VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
                                              const Byte reservedMemory) const {
    if (tilingInfo == nullptr) {
        return false;
    }

    auto operations = config.getOperationsForTiling();
    VPUX_THROW_WHEN(operations.empty(), "There is no operations in the subgraph {0}", config.getSubgraph());

    const auto totalCMXSize = getTotalCMXSize(operations.front());
    const auto tilingStrategy = getVFTilingStrategy(config, tilingInfo);
    const auto twoDimTilingWithOneFusionDim = getTwoDimTilingWithOneFusionDimInfo(config, tilingStrategy);
    constexpr size_t tileIndex = 0;

    if (twoDimTilingWithOneFusionDim.has_value() || config.hasReservedMemoryCalculator()) {
        const auto thresholdCMXSize = config.hasReservedMemoryCalculator()
                                              ? totalCMXSize
                                              : getTotalCMXFragmentationAwareSize(operations.front());
        // Formula for every op:
        //   2 * (W_op0 - S_op0) + S0 + R + P <= thresholdCMXSize
        // W_op0 is the op's tile-0 working set and S_op0 is the part already included in the slab-shared allocation
        // S0. Only W_op0 - S_op0 needs current/next ping-pong copies; S0 and caller/pattern-specific reserved memory R
        // stay single-copy within a slab. P reserves another copy of intermediate buffers when the next slab's
        // producers overlap the current slab's consumers. Ops are checked independently because VF pipelining does not
        // keep every op working set live simultaneously. A pattern may provide the operations relevant to one prefetch
        // step and include additional simultaneously resident buffers in R.

        if (!tilingStrategy.has_value()) {
            return false;
        }
        const auto slab = getVFTileMemorySlab(config, tilingInfo, tilingStrategy.value());
        if (!slab.has_value()) {
            return false;
        }
        operations = getVFTileMemoryOperations(config);
        const auto usage = getVFTileBufferUsage(config, tilingInfo, *slab, tileIndex, operations);
        if (!usage.has_value()) {
            return false;
        }
        // Calculator-backed patterns already reserve simultaneously resident branch buffers.
        const auto nextSlabReservedMemory =
                config.hasReservedMemoryCalculator() ? Byte(0) : usage->sharedIntermediateSize;
        for (auto* operation : operations) {
            const auto opTiling = tilingInfo->getRef(operation, tileIndex);
            const auto sharedSize = getVFOperationSharedSize(config, tilingInfo, *slab, tileIndex, operation);
            if (!opTiling.has_value() || !sharedSize.has_value()) {
                return false;
            }
            const auto& opTilingValue = opTiling->get();
            const auto operationSize =
                    config.getOperationRequiredCMX(operation, opTilingValue.second, opTilingValue.first.tiles);

            VPUX_THROW_WHEN(sharedSize.value() > operationSize, "Shared buffers exceed required CMX for operation {0}",
                            *operation);
            const auto doubleBufferedSize = 2 * (operationSize - sharedSize.value());
            const auto requiredSize = doubleBufferedSize + usage->sharedSize + reservedMemory + nextSlabReservedMemory;
            _log.trace("VF pipelining slab CMX: op={0}, shared={1}, reserved={2}, threshold={3}",
                       doubleBufferedSize.count(), usage->sharedSize.count(),
                       (reservedMemory + nextSlabReservedMemory).count(), thresholdCMXSize.count());
            if (requiredSize > thresholdCMXSize) {
                return false;
            }
        }
        return true;
    }

    const auto thresholdCMXSize = Byte(
            static_cast<int64_t>(std::ceil(static_cast<double>(totalCMXSize.count()) * PIPELINING_AVAILABLE_RATIO)));
    // check if operation without shared inputs fits into (CMX size - shared inputs) / 2
    SmallVector<Byte> opNotSharedSize;
    Byte totalSharedSize = Byte(0);
    if (!calculateBufferSizes(config, tilingInfo, opNotSharedSize, totalSharedSize)) {
        return false;
    }

    for (const auto& item : opNotSharedSize | indexed) {
        const auto requiredSize = 2 * item.value() + totalSharedSize + reservedMemory;
        _log.trace("VF pipelining CMX: op={0}, notShared={1}, shared={2}, reserved={3}, required={4}, threshold={5}",
                   operations[item.index()]->getLoc(), item.value().count(), totalSharedSize.count(),
                   reservedMemory.count(), requiredSize.count(), thresholdCMXSize.count());
        if (requiredSize > thresholdCMXSize) {
            return false;
        }
    }

    return true;
}

VFScenario PipeliningVFScheduling::getType() const {
    return VFScenario::VF_PIPELINING;
}

VFPipelineContainer PipeliningVFScheduling::getPipelining(
        VFConfig& config, int64_t tilesNumber, const TilingOperationStorage::UPtr& tilingInfo,
        const std::unique_ptr<VPU::LayerVPUNNCost>& costFunction) const {
    VFScenarioCostCalculationContext context(*this, config, tilesNumber, tilingInfo, costFunction, _log, _prefetching);
    PipeliningVFScenarioCostCalculator calculator(false);
    return calculator.getPipelining(context);
}

bool PipeliningVFScheduling::isSharedWeightsSupported(VFConfig&) const {
    return false;
}

}  // namespace vpux::VPU::VF::v2
