//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_config.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_scheduler_interface.hpp"

#include <functional>
#include <map>
#include <optional>

namespace vpux::VPU {
class LayerVPUNNCost;
}

namespace vpux::VPU::VF::v2 {

struct OpWithViewInputs;

using VFSplit = std::map<Dim, std::optional<int64_t>>;
using MultiClusterStrategyMap = DenseMap<VPU::ClusteredOpInterface, VPU::MultiClusterStrategy>;

bool hasCompatibleDistributedTypes(const OpWithViewInputs& parentInfo, VPU::ClusteredOpInterface consumerOp,
                                   const MultiClusterStrategyMap& strategies);

bool isStrategySupported(VPU::ClusteredOpInterface op, VPU::MultiClusterStrategy strategy, size_t numClusters);

bool tryAdjustStrategy(VPU::ClusteredOpInterface opToAdjust, const OpWithViewInputs& parentInfo,
                       VPU::ClusteredOpInterface consumerOp, MultiClusterStrategyMap& strategies,
                       ArrayRef<VPU::MultiClusterStrategy> candidates);

// Describes the two tiled axes when one spans every operation in the VF subgraph
// (the fusion dimension) and the other does not.
struct TwoDimTilingWithOneFusionDimInfo {
    Dim fusionDim;
    Dim nonFusionDim;
};

// A slab groups output tile indices with the same fusion-dimension coordinate; the other tiled dimension varies
// within the slab. For C/H tiling, a slab therefore contains all H tiles for one C tile.
// Example 1:
//   DQ -> Conv:                    Conv(C0,H0), Conv(C0,H1), ... form one slab.
// Example 2:
//   DQ0 -> Conv0 --+
//                   Add: Add(C0,H0), Add(C0,H1), ... form one slab.
//   DQ1 -> Conv1 --+
using VFTileSlab = SmallVector<size_t>;

// Summarizes distinct buffers for a slab: sharedSize counts buffers with identical tiles across the slab;
// nonSharedSize counts tile-varying buffers, with external input/output sizes identifying their IO categories.
// externalInputOutputSize is the union of the non-shared external input and output buffers.
// memoryStepOutputSize is the subset of output buffers that must remain live across memory steps.
// Example 1 (for C/H tiling and the slabs above):
//   DQ -> Conv: shared DQ weights contribute to sharedSize; H-varying activation inputs and Conv outputs
//               contribute to nonSharedSize and their respective external IO categories.
//
// Example 2 (for C/H tiling and the slabs above):
//   DQ0 -> Conv0 --+
//                   Add: H-varying Conv0 outputs retained until accumulation contribute to
//   DQ1 -> Conv1 --+     memoryStepOutputSize; slab-shared buffers are counted once in sharedSize.
struct VFTileBufferUsage {
    Byte sharedSize = Byte(0);
    Byte sharedIntermediateSize = Byte(0);
    Byte externalInputSize = Byte(0);
    Byte externalOutputSize = Byte(0);
    Byte externalInputOutputSize = Byte(0);
    Byte nonSharedSize = Byte(0);
    Byte memoryStepOutputSize = Byte(0);
};

// check if whole operation is in CMX
bool isCmxOperation(mlir::Operation* operation, const bool checkTilingType);

// check if previous operation has some DDR users apart from VF
bool hasBeforeDDRUsers(mlir::Operation* prevOp, mlir::Operation* nextOp);

// Check if the op has multi view op user with shape changed, which will cause the output to be spilled
bool hasOutputSpilledForDifferentDataSizeUses(mlir::Operation* op);

// Check if the op's output is tiled on same axis as the distributed output type's tiling axis
bool outputTileAxisIsSameAsMultiClusterStrategy(mlir::Operation* op);

// Check if the op's input is tiled on same axis as the distributed input type's tiling axis
bool inputTileAxisIsSameAsMultiClusterStrategy(mlir::Operation* op, mlir::Value operand);

// Check if dim is spatial for 4D activation layouts
bool isSpatialDim(Dim dim);

// Check whether multi-dimensional tiling is performant for the VF subgraph and current split
bool isMultiDimTilingPerformant(VFConfig& config, const VFSplit& currentVFSplit);

// Build candidate single- and multi-dimensional VF splits from the requested dimensions
SmallVector<VFSplit> getSplitFromDimArr(DimArrRef dimsToCheck, DimArrRef allowedDims, VFConfig& config,
                                        bool enableMultiDimTiling);

// get the maximal valid tiling strategy for VF block between the given range of tiling strategy
mlir::FailureOr<SmallVector<int64_t>> getMaximalValidTilingStrategyFromRange(
        VFConfig& config, ArrayRef<int64_t> lowerTilingStrategy, ArrayRef<int64_t> upperTilingStrategy, Dim tilingAxis,
        TilingOperationStorage::UPtr& opStorage, bool enableOutputTileAdjustmentForSW, Logger log);

// get the minimal valid tiling strategy for VF block between the given range of tiling strategy
mlir::FailureOr<SmallVector<int64_t>> getMinimalValidTilingStrategyFromRange(
        VFConfig& config, ArrayRef<int64_t> lowerTilingStrategy, ArrayRef<int64_t> upperTilingStrategy, Dim tilingAxis,
        TilingOperationStorage::UPtr& opStorage, bool enableOutputTileAdjustmentForSW, Logger log);

// calculate tiling regions based on particular tiling strategy
mlir::FailureOr<TilingStorage> calculateTilingRegions(VFConfig& config, ArrayRef<int64_t> tilingStrategy, Logger log,
                                                      const TilingOperationStorage::UPtr& opStorage,
                                                      bool enableOutputTileAdjustmentForSW = false);

// Restore tiling strategy by VF split
SmallVector<int64_t> restoreTilingBySplit(int64_t rank, const VFSplit& split);

// Return Vf tiling split from strategy
VFSplit getVFTilingSplit(ArrayRef<int64_t> tilingStrategy);

// Derive the VF tiling strategy from the output tiles of the current tiling candidate
std::optional<SmallVector<int64_t>> getVFTilingStrategy(VFConfig& config,
                                                        const TilingOperationStorage::UPtr& tilingInfo);

// Return the tiled dimensions when exactly one of two tiled output dimensions propagates through the whole VF
std::optional<TwoDimTilingWithOneFusionDimInfo> getTwoDimTilingWithOneFusionDimInfo(
        VFConfig& config, const std::optional<SmallVector<int64_t>>& tilingStrategy);

// Group VF tile indices by fusion-dimension offset
std::optional<SmallVector<VFTileSlab>> getVFTileSlabs(
        VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
        const TwoDimTilingWithOneFusionDimInfo& twoDimTilingWithOneFusionDim);

// Return the slab containing tile 0 when exactly two dimensions are tiled and only one propagates through the VF.
std::optional<VFTileSlab> getVFTileMemorySlab(VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
                                              ArrayRef<int64_t> tilingStrategy);

// Return the compute operations whose buffers are simultaneously relevant to one slab prefetch step
SmallVector<mlir::Operation*> getVFTileMemoryOperations(VFConfig& config);

// Calculate distinct shared and tile-varying buffers for one tile in a slab
std::optional<VFTileBufferUsage> getVFTileBufferUsage(VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
                                                      const VFTileSlab& slab, size_t tileIndex,
                                                      ArrayRef<mlir::Operation*> operations);

// Count distinct external IO with more than one tiled axis in a two-dimensional, one-fusion-dimension slab.
std::optional<VFTileBufferUsage> getVFSlabPrefetchIO(VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
                                                     ArrayRef<mlir::Operation*> operations);

// Calculate the buffers of one operation that are shared by all tiles in a slab
std::optional<Byte> getVFOperationSharedSize(VFConfig& config, const TilingOperationStorage::UPtr& tilingInfo,
                                             const VFTileSlab& slab, size_t tileIndex, mlir::Operation* operation);

// Get dim for optimization (the one without tiling value)
std::optional<Dim> getNonTiledDimForVFOptimization(const VFSplit& vfSplit);

// Get number of tiles from split
int64_t getVFTilesLen(const VFSplit& vfSplit);

// Back-infer the tiling dimension of `producer` from the tiling dimension of its `consumer`.
// The producer may hold its data in a different layout than the consumer output, e.g. the weights of an NCE
// operation are in filter layout, so the activation channel maps to the filter output channel.
// Returns std::nullopt when the producer cannot be tiled for the given consumer axis.
std::optional<Dim> backInferProducerTilingDim(mlir::Operation* consumer, mlir::Value input, Dim consumerAxis);

// Build a map from each VF operation to its back-inferred tiling dimension.
mlir::DenseMap<mlir::Operation*, Dim> buildOpDimMap(VFConfig& config, Dim outputDim);

// calculate limit for number of tiles for set of operations
int64_t getTilingLimit(Dim axis, VFConfig& config, bool multiDimTiling = false);

// if the maxTile is too large, return the cbrt of it if it's a valid max tile candidate
std::optional<int64_t> getCbrtMaxTileCandidate(int64_t minTile, int64_t maxTile);

// Determines if the operand represents shared weights for the operation in Vertical Fusion
bool isOperandSharedWeightsForTiling(mlir::Operation* op, mlir::Value operand, const TileInfo& tileInfo);

// Dump VF scheduling trace to JSON file
void printVFSchedulingTrace(mlir::func::FuncOp funcOp, const std::unique_ptr<VPU::LayerVPUNNCost>& costFunction,
                            Logger log);

// Get dim for optimization (the one without tiling value)
std::optional<Dim> getVFOptimizedDim(const VFSplit& vfSplit);

// Get the mapped VF block argument for the operand, the intermediate view like op will be ignored
mlir::BlockArgument getVFBlockArgument(mlir::Value operand);

// Check if the op supports multi cluster strategy adjustment when merging into VF
bool supportMultiClusterStrategyAdjustmentInVF(mlir::Operation* op);

// Find the first non-view-like user of the operation and its operand index
std::optional<std::pair<mlir::Operation*, int64_t>> findFirstNonViewUser(mlir::Operation* operation);

// Check if the eltwise op with sw op user will cause cmx size exceed for the shared input, which will cause dynamic
// spilling
bool cmxSizeExceedForEltwiseOpWithSwOpUser(VFConfig& currentConfig, ArrayRef<mlir::OpResult> parentResults, Logger log);

// Marks VF tiles in which an operation produces the same output tile as for one of the previous VF tiles.
// Such operation is tiled over a subset of VF tiling dims and is executed only for the first tile which produces
// the output tile, e.g. DynamicDequantize of Convolution weights in VF tiled over C and H is executed once per C tile.
// Returns mask[opIdx][tileIdx], true when the tile repeats an earlier tile of the same operation.
SmallVector<SmallVector<bool>> getRepeatedTilesMask(ArrayRef<mlir::Operation*> operations,
                                                    const TilingOperationStorage::UPtr& tilingInfo, size_t tilesNumber);

// Returns true when at least one operation produces the same output tile in several VF tiles, see
// getRepeatedTilesMask. Only the first VF tile is checked: the operation has fewer tiles than VF.
bool hasRepeatedTiles(ArrayRef<mlir::Operation*> operations, const TilingOperationStorage::UPtr& tilingInfo,
                      size_t tilesNumber);

// Order of VF operations which keeps the operations of one chain together.
// Post-order traversal from the VF outputs: an operation is placed right after all its producers. For
//   Eltwise_2(Eltwise_1(Conv_A(DQ_A), Conv_B(DQ_B)), Conv_C(DQ_C))
// the order is DQ_A, Conv_A, DQ_B, Conv_B, Eltwise_1, DQ_C, Conv_C, Eltwise_2, so the accumulated value is
// consumed as soon as the next chain is ready.
SmallVector<mlir::Operation*> getChainMajorOrder(ArrayRef<mlir::Operation*> operations,
                                                 ArrayRef<mlir::Operation*> outputs);

// Returns the VF operation which produces the value, view-like operations in VF are skipped.
// Returns nullptr when the value comes from outside of VF.
mlir::Operation* getVFComputeProducer(mlir::Value value, VFConfig& config);
}  // namespace vpux::VPU::VF::v2
