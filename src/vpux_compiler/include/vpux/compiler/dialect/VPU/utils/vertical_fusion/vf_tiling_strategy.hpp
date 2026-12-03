//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/dialect/VPU/IR/ops/internal.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_utils.hpp"

#include <mlir/IR/Builders.h>

#include <map>
#include <memory>

namespace vpux::VPU {

//
// VFTilingStrategyInterface
//
// Strategy of VfTiling which defines the steps that differ between kinds of VF tiling:
// loop tile coordinates, post-processing of a created operation tile and the values replacing the VF results.
// Slicing of inputs, cloning of operations and tile scheduling are shared and stay in the rewriter.
//

class VFTilingStrategyInterface {
public:
    virtual ~VFTilingStrategyInterface() = default;

    // Returns the strategy name used for tracing
    virtual StringRef getName() const = 0;

    // Returns the tile which identifies the loop iteration of the operation for loop_tile_coord
    virtual const TileInfo& getLoopCoordinateTile(mlir::Operation* operation,
                                                  const VFOperationTiling& operationTiling) const = 0;

    // Processes the created tile of the operation; resultOffsets are the offsets of the tile results
    virtual void onTileCreated(mlir::Operation* operation, mlir::Operation* tiledOperation,
                               ArrayRef<Shape> resultOffsets) = 0;

    // Builds the values replacing the VF results from the tiles of VF results
    virtual SmallVector<mlir::Value> buildResults(mlir::OpBuilder& builder, VPU::VerticalFusionOp vfOp,
                                                  ArrayRef<SmallVector<mlir::Value>> resultTileVals,
                                                  ArrayRef<SmallVector<Shape>> resultTileOffsets) const = 0;
};

//
// DefaultVFTilingStrategy
//
// Tiles split the outputs of the VF. Each VF result is the Concat of its tiles.
//

class DefaultVFTilingStrategy final : public VFTilingStrategyInterface {
public:
    StringRef getName() const override;
    const TileInfo& getLoopCoordinateTile(mlir::Operation* operation,
                                          const VFOperationTiling& operationTiling) const override;
    void onTileCreated(mlir::Operation* operation, mlir::Operation* tiledOperation,
                       ArrayRef<Shape> resultOffsets) override;
    SmallVector<mlir::Value> buildResults(mlir::OpBuilder& builder, VPU::VerticalFusionOp vfOp,
                                          ArrayRef<SmallVector<mlir::Value>> resultTileVals,
                                          ArrayRef<SmallVector<Shape>> resultTileOffsets) const override;
};

//
// ReductionVFTilingStrategy
//
// Tiles split a reduction dim of the VF output operation (VerticalFusionOpInterface::getReductionDims).
// Each tile of the output operation accumulates into the previous tile with the same output offsets
// through VerticalFusionOpInterface::setReductionAccumulator. The last accumulator of each output slice
// is a VF result; distinct output slices are joined with Concat.
//
//     tile 0: ReductionOp(slice 0)          = acc0
//     tile 1: ReductionOp(slice 1, acc0)    = acc1
//     ...
//     result = acc(n-1)
//

class ReductionVFTilingStrategy final : public VFTilingStrategyInterface {
public:
    explicit ReductionVFTilingStrategy(mlir::Operation* reductionOp);

    StringRef getName() const override;
    const TileInfo& getLoopCoordinateTile(mlir::Operation* operation,
                                          const VFOperationTiling& operationTiling) const override;
    void onTileCreated(mlir::Operation* operation, mlir::Operation* tiledOperation,
                       ArrayRef<Shape> resultOffsets) override;
    SmallVector<mlir::Value> buildResults(mlir::OpBuilder& builder, VPU::VerticalFusionOp vfOp,
                                          ArrayRef<SmallVector<mlir::Value>> resultTileVals,
                                          ArrayRef<SmallVector<Shape>> resultTileOffsets) const override;

private:
    mlir::Operation* _reductionOp;
    // Last partial result for each output slice, ordered by the output offsets
    std::map<SmallVector<int64_t>, mlir::Value> _accumulators;
};

// Selects ReductionVFTilingStrategy when the single output operation of the VF is tiled on a reduction dim,
// otherwise DefaultVFTilingStrategy
std::unique_ptr<VFTilingStrategyInterface> createVFTilingStrategy(VPU::VerticalFusionOp vfOp,
                                                                  ArrayRef<mlir::Operation*> outputOps,
                                                                  ArrayRef<int64_t> tilingStrategy);

}  // namespace vpux::VPU
