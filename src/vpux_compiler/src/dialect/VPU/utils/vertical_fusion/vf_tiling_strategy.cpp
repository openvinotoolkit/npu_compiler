//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vf_tiling_strategy.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/data_movement.hpp"
#include "vpux/compiler/utils/rewriter.hpp"

using namespace vpux;

//
// DefaultVFTilingStrategy
//

StringRef VPU::DefaultVFTilingStrategy::getName() const {
    return "DefaultVFTilingStrategy";
}

const TileInfo& VPU::DefaultVFTilingStrategy::getLoopCoordinateTile(mlir::Operation*,
                                                                    const VFOperationTiling& operationTiling) const {
    return operationTiling.second;
}

void VPU::DefaultVFTilingStrategy::onTileCreated(mlir::Operation*, mlir::Operation*, ArrayRef<Shape>) {
}

SmallVector<mlir::Value> VPU::DefaultVFTilingStrategy::buildResults(
        mlir::OpBuilder& builder, VPU::VerticalFusionOp vfOp, ArrayRef<SmallVector<mlir::Value>> resultTileVals,
        ArrayRef<SmallVector<Shape>> resultTileOffsets) const {
    SmallVector<mlir::Value> results;
    results.reserve(vfOp->getNumResults());
    for (auto resultIdx : irange(vfOp->getNumResults())) {
        auto concatOp = VPU::ConcatOp::create(
                builder, appendLoc(vfOp.getLoc(), "concat_{0}", resultIdx), vfOp->getResult(resultIdx).getType(),
                mlir::ValueRange(resultTileVals[resultIdx]), ArrayRef(resultTileOffsets[resultIdx]));
        results.push_back(concatOp.getResult());
    }
    return results;
}

//
// ReductionVFTilingStrategy
//

VPU::ReductionVFTilingStrategy::ReductionVFTilingStrategy(mlir::Operation* reductionOp): _reductionOp(reductionOp) {
    VPUX_THROW_UNLESS(mlir::isa_and_present<VPU::VerticalFusionOpInterface>(reductionOp),
                      "Reduction tiling requires an operation with VerticalFusionOpInterface");
}

StringRef VPU::ReductionVFTilingStrategy::getName() const {
    return "ReductionVFTilingStrategy";
}

const TileInfo& VPU::ReductionVFTilingStrategy::getLoopCoordinateTile(mlir::Operation* operation,
                                                                      const VFOperationTiling& operationTiling) const {
    // Reduction tiles share the collapsed output tile; the reduced first operand tile distinguishes them
    return getIterationTile(operation, operationTiling);
}

void VPU::ReductionVFTilingStrategy::onTileCreated(mlir::Operation* operation, mlir::Operation* tiledOperation,
                                                   ArrayRef<Shape> resultOffsets) {
    if (operation != _reductionOp) {
        return;
    }
    VPUX_THROW_WHEN(resultOffsets.empty(), "Reduction tile of {0} has no result offsets", operation->getLoc());

    const auto& outputOffsets = resultOffsets.front();
    auto& accumulator = _accumulators[SmallVector<int64_t>(outputOffsets.begin(), outputOffsets.end())];
    if (accumulator != nullptr) {
        mlir::cast<VPU::VerticalFusionOpInterface>(tiledOperation).setReductionAccumulator(accumulator);
    }
    accumulator = tiledOperation->getResult(0);
}

SmallVector<mlir::Value> VPU::ReductionVFTilingStrategy::buildResults(mlir::OpBuilder& builder,
                                                                      VPU::VerticalFusionOp vfOp,
                                                                      ArrayRef<SmallVector<mlir::Value>>,
                                                                      ArrayRef<SmallVector<Shape>>) const {
    VPUX_THROW_UNLESS(vfOp->getNumResults() == 1, "Reduction tiling expects one result of VF {0}, got {1}",
                      vfOp->getLoc(), vfOp->getNumResults());
    VPUX_THROW_WHEN(_accumulators.empty(), "Reduction tiling produced no results for VF {0}", vfOp->getLoc());

    if (_accumulators.size() == 1) {
        return {_accumulators.begin()->second};
    }

    SmallVector<mlir::Value> sliceResults;
    SmallVector<Shape> sliceOffsets;
    sliceResults.reserve(_accumulators.size());
    sliceOffsets.reserve(_accumulators.size());
    for (const auto& [offsets, result] : _accumulators) {
        sliceOffsets.push_back(Shape(offsets));
        sliceResults.push_back(result);
    }
    auto concatOp = VPU::ConcatOp::create(builder, appendLoc(vfOp.getLoc(), "concat_0"), vfOp->getResult(0).getType(),
                                          mlir::ValueRange(sliceResults), ArrayRef(sliceOffsets));
    return {concatOp.getResult()};
}

//
// createVFTilingStrategy
//

std::unique_ptr<VPU::VFTilingStrategyInterface> VPU::createVFTilingStrategy(VPU::VerticalFusionOp vfOp,
                                                                            ArrayRef<mlir::Operation*> outputOps,
                                                                            ArrayRef<int64_t> tilingStrategy) {
    if (vfOp->getNumResults() == 1 && !outputOps.empty() && requiresTemporaryBuffer(outputOps.back(), tilingStrategy)) {
        return std::make_unique<ReductionVFTilingStrategy>(outputOps.back());
    }
    return std::make_unique<DefaultVFTilingStrategy>();
}
