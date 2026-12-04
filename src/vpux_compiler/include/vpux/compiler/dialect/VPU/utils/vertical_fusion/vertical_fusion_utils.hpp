//
// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/dialect/VPU/IR/ops/internal.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_pipeline_container.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_storage.hpp"
#include "vpux/compiler/utils/options.hpp"

namespace vpux {
namespace VPU {

constexpr vpux::StringLiteral isInPlace = "is_inplace";  // inplace attribute name

// min length of tensor by tiled axis. It limits number of tiles
// which we may increase in order to fit in CMX
constexpr int64_t MINIMUM_LENGTH_TILING = 4;
constexpr int64_t MIN_REQUIRED_TILES = 2;

// The specific back-infer strategy type
enum class BackInferStrategy { TILING_DIM, TILING_STRATEGY };

// information about input and output tiles for operands and result
using VFOperationTiling = std::pair<InputTiling, TileInfo>;

// storage keeps connection between {argument number of the block, block argument user op} and biggest tile
// for parent operation of the block for each separate VF tile
using TilingStorage = VFContainer<std::pair<size_t, mlir::Operation*>, TileInfo>;

// storage keeps connection between operation in the block and its information
// about input and output tiles for each VF tile
using TilingOperationStorage = VFContainer<mlir::Operation*, VFOperationTiling, llvm::less_second>;

// storage keeps information for each pipelined "container"
// in each "container" there are operations which might be executed in parallel
using VFContainerPipelineStorage = VFContainer<size_t, VFPipelineContainer>;

// function gets tiling information from VF subgraph and builds tiling info going up
// to arguments of the block
// it returns tiles for parent operations of the block and connection between them and block arguments
// for each VF tile
TilingStorage restoreTilingRegions(VPU::VerticalFusionOp vfOp, Logger log,
                                   const TilingOperationStorage::UPtr& opStorage,
                                   bool enableOutputTileAdjustmentForSW = false);

// calculate recursively tiling regions for the block starting from last operation and known output tiles for it
// function builds connection between block arguments and tiles
// in case TilingOperationStorage pointer was passed, it fills in connection between each operation and
// its input and output tiles
mlir::FailureOr<TilingStorage> calculateTilingRegions(mlir::Operation* operation, const OutputTiling& tiles, Logger log,
                                                      const TilingOperationStorage::UPtr& opStorage,
                                                      const llvm::SetVector<mlir::Operation*>& fusedOps = {},
                                                      bool enableOutputTileAdjustmentForSW = false);

mlir::FailureOr<TilingStorage> calculateTilingRegions(VPU::VerticalFusionOp vfOp, const OutputTiling& tiles, Logger log,
                                                      const TilingOperationStorage::UPtr& opStorage,
                                                      bool enableOutputTileAdjustmentForSW = false);

mlir::FailureOr<TilingStorage> calculateTilingRegions(VPU::VerticalFusionOp vfOp, ArrayRef<int64_t> tilingStrategy,
                                                      Logger log, const TilingOperationStorage::UPtr& opStorage,
                                                      bool enableOutputTileAdjustmentForSW = false);

//
// Reduction tiling
//
// An operation declares reduction dims through VerticalFusionOpInterface::getReductionDims.
// A VF tiling strategy with more than one tile on such a dim of the output operation splits the
// reduction: each tile covers a slice of the first operand, and partial results are accumulated.

// Returns reduction dims of the operation which are tiled by the strategy
DimArr getTiledReductionDims(mlir::Operation* op, ArrayRef<int64_t> tilingStrategy);

// Checks whether the operation tiled by the strategy needs a temporary buffer for partial results, i.e. the strategy
// splits a reduction dim of the operation and the tiles accumulate into the result of the previous tile
bool requiresTemporaryBuffer(mlir::Operation* op, ArrayRef<int64_t> tilingStrategy);

// Checks whether the tile addresses a slice of a reduction dim of the operation
bool isReductionTile(mlir::Operation* op, const TileInfo& tile);

// Returns the output shape with reduction dims sized as in the first operand
Shape getReductionIterationShape(mlir::Operation* op);

// Collapses reduction dims of a reduction tile to the real output tile
TileInfo getReductionOutputTile(mlir::Operation* op, const TileInfo& reductionTile);

// Orders tiles so that all reduction tiles of one output tile are consecutive
void sortReductionTiles(OutputTiling& tiles, DimArrRef reductionDims);

// Divides the reduction space of the output operation according to the strategy
mlir::FailureOr<OutputTiling> fillReductionTiles(mlir::Operation* outputOp, ArrayRef<mlir::Operation*> operations,
                                                 ShapeRef strategy,
                                                 const std::function<bool(mlir::Operation*)>& isOpNeedDynAlignment);

// Checks whether the tile of the operation produces final output values. Tiles of a split reduction produce
// partial results of one output tile; only the last of them is final
bool isFinalOutputTile(mlir::Operation* op, const TilingOperationStorage::UPtr& storage, size_t tileIndex);

// Returns the tile which identifies the VF iteration of the operation: the reduced first operand tile when the
// operation is tiled on a reduction dim (its output tile is shared by the reduction tiles), otherwise the output tile
const TileInfo& getIterationTile(mlir::Operation* op, const VFOperationTiling& operationTiling);

// calculate limit for number of tiles for set of operations
int64_t getTilingLimit(Dim axis, ArrayRef<mlir::Operation*> operations, bool tilingOnHW = false);

// get the tiling dimension according to the tiling strategy
// return nullopt if there is no tiling
std::optional<Dim> getVFTilingDim(ArrayRef<int64_t> tilingStrategy);

// get dim for tiling from strategy. in case there is no particular dimension,
// get it from available dimensions of all operations in the subgraph
mlir::FailureOr<Dim> getVFTilingDim(ArrayRef<int64_t> tilingStrategy, ArrayRef<mlir::Operation*> operations);

// get allowed dims for tiling
DimArr getAllowedDims(ArrayRef<mlir::Operation*> operations, Logger log, bool backInferNCEWeights = false);

// check if previous operation will be early scheduled
bool isPrevOperationEarlyScheduled(mlir::Operation* prevOp, mlir::Operation* nextOp);

// get parent operation with pure view like operations bypassed
mlir::Operation* findParent(mlir::Value operand);

// get producer value with pure view like operations bypassed
mlir::OpResult findProducerValue(mlir::Value operand);

// get users of operation with pure view like operations bypassed
SmallVector<mlir::OpOperand*> findUses(mlir::Operation* operation);

// check if tiling is spatial
bool isSpatialTiling(ArrayRef<int64_t> strategy);

// function merges operations to VF and returns the created subgraph
VPU::VerticalFusionOp fuseOpsInBlock(mlir::OpBuilder& rewriter, VPU::VerticalFusionOp vfOp, mlir::Operation* prevOp,
                                     mlir::ArrayAttr tilingInfo = nullptr, bool isManualConfigured = false);

// function merges a chain of VF ops and returns the created subgraph
// ops order is from the farthest VF producer to the final VF consumer.
VPU::VerticalFusionOp fuseOpsInBlock(mlir::RewriterBase& rewriter, ArrayRef<VPU::VerticalFusionOp> ops,
                                     mlir::ArrayAttr tilingInfo = nullptr, bool isManualConfigured = false);

// function merges a single producer chain of operations to VF in one step.
// prevOpChain order is from the op closest to vfOp to the farthest producer.
VPU::VerticalFusionOp fuseSingleViewOpsChainInBlock(mlir::OpBuilder& rewriter, VPU::VerticalFusionOp vfOp,
                                                    ArrayRef<mlir::Operation*> prevOpChain,
                                                    mlir::ArrayAttr tilingInfo = nullptr,
                                                    bool isManualConfigured = false);

template <typename VFConfigType>
mlir::FailureOr<SmallVector<SmallVector<int64_t>>> backInferVFTilingStrategy(
        VFConfigType& config, ArrayRef<int64_t> tilingStrategy,
        std::unordered_map<mlir::Operation*, SmallVector<int64_t>>& opStrategyMap);

template <typename VFConfigType>
mlir::FailureOr<SmallVector<vpux::Dim>> backInferVFTilingDim(VFConfigType& config, vpux::Dim outputDim,
                                                             std::unordered_map<mlir::Operation*, vpux::Dim>& opDimMap);

template <typename ArgType, typename ResultType>
ResultType backInfer(VPU::TilingViewLikeOpInterface opIf, ArgType tiling, VPU::BackInferStrategy strategy);

template <typename ArgType, typename ResultType, typename VFConfigType>
mlir::FailureOr<SmallVector<ResultType>> backInferVFTiling(
        VFConfigType& vfConfig, ArgType outputTiling, BackInferStrategy strategy,
        std::unordered_map<mlir::Operation*, ResultType>& opTilingMap);

// Check if spilling read and write operations can be overlapped
// For DMA ops with different source memory kind, if the HW supports VPUIP.ChannelType, the spilling read and write ops
// can be overlapped
bool spillingCopyOpsCanBeOverlapped(config::ArchKind arch);

// Select the objective of VF merging from the module-level power-optimized configuration
VFMergeCostMode getVFMergeCostMode(mlir::Operation* op);

// Check if the op is tiled or not
bool isOpTiled(mlir::Operation* op);

// Check if the tiling view op does not support tiling on all possible dimensions
bool onlySupportPartialTilingDims(vpux::VPU::TilingViewLikeOpInterface viewOp);

SmallVector<mlir::Operation*> getParentViewLikeOpsInVF(mlir::Operation* operation);

// Infer the casted distributed tensor type through a series of view-like operations
VPU::DistributedTensorType inferDistributedTypeThroughViewOps(VPU::DistributedTensorType srcType,
                                                              ArrayRef<mlir::Operation*> viewOps);

// Get the linked argument between two VF ops
SmallVector<mlir::BlockArgument> getLinkedArgumentsBetweenVFOps(VPU::VerticalFusionOp currentOp,
                                                                VPU::VerticalFusionOp prevOp);
}  // namespace VPU
}  // namespace vpux
