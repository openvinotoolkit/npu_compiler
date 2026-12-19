//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/dialect/VPU/IR/ops/internal.hpp"
#include "vpux/compiler/dialect/VPU/utils/strategy_manager/operation_strategies.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_cache.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_utils.hpp"
#include "vpux/compiler/utils/thread_safe_hash_map.hpp"

#include <llvm/ADT/DenseMap.h>

#include <functional>
#include <optional>

namespace vpux::VPU::VF::v2 {

class VFConfig final {
public:
    using ReservedMemoryCalculator = std::function<Byte(VFConfig&, const TilingOperationStorage::UPtr& tilingInfo)>;

    VFConfig(VPU::VerticalFusionOp vfOp, VFCacheAnalysis& cache, bool enableVFPipelining = true,
             bool firstVFNeedsTiling = true, bool secondVFNeedsTiling = true);
    ~VFConfig() = default;

    VFConfig(const llvm::SetVector<mlir::Operation*>& operations, VFCacheAnalysis& cache);

    VFConfig(const VFConfig& other);

    VFConfig(VFConfig&& other);

    VFConfig& operator=(const VFConfig& other);

    VFConfig& operator=(VFConfig&& other);

    // Init vf ops, input/output ops and largest ops
    void init();

    // get original subgraph
    VPU::VerticalFusionOp getSubgraph() const;

    // Get the largest configured memory operation, or the largest operation in the subgraph when none are configured.
    mlir::Operation* getLargestOp() const;

    // get all inputs
    const SmallVector<mlir::Operation*>& getInputs() const;

    // get all outputs
    const SmallVector<mlir::Operation*>& getOutputs() const;

    // get all operations in the subgraph
    const llvm::SetVector<mlir::Operation*>& getVFOperations() const;

    // get all operations in the subgraph
    const SmallVector<mlir::Operation*>& getOperationsForTiling() const;

    // check if subgraph might be pipelined
    bool isPipelined() const;

    // Get cached types for operation in VF
    const SmallVector<NDTypeInterface>& getOperationTypes(mlir::Operation* operation, const TileInfo& outTile,
                                                          const ArrayRef<TileInfo> inputTiles);
    const SmallVector<NDTypeInterface>& getOperationTypes(mlir::Operation* operation);

    Byte getOperationRequiredCMX(mlir::Operation* operation, const TileInfo& outTile,
                                 const ArrayRef<TileInfo> inputTiles);

    std::optional<StrategyCost> getCachedStrategyCost(llvm::hash_code hash) const;
    void cacheStrategyCost(llvm::hash_code hash, StrategyCost cost);

    // returns if first VF needs tiling
    bool firstVFNeedTiling() const;

    // returns if second VF needs tiling
    bool secondVFNeedTiling() const;

    // Calculates reserved memory for the given tiling, returning zero if no calculator is configured.
    Byte getReservedMemory(const TilingOperationStorage::UPtr& tilingInfo);

    // Returns whether a reserved-memory calculator is configured.
    bool hasReservedMemoryCalculator() const;

    // Returns the operations used for memory calculation, or the tiling operations if none are configured.
    const SmallVector<mlir::Operation*>& getOperationsForMemoryCalculation() const;

    // Sets the operations used for memory calculation and an optional reserved-memory calculator.
    // The operation list must be non-empty and contain only operations from this VF subgraph.
    void setMemoryCalculation(SmallVector<mlir::Operation*> operations,
                              ReservedMemoryCalculator reservedMemoryCalculator = nullptr);

private:
    const SmallVector<NDTypeInterface>& getOperationTypes(mlir::Operation* operation, const TileInfo& outTile,
                                                          ArrayRef<TileInfo> inputTiles, llvm::hash_code hash);
    bool isVFPipelinePattern() const;
    void validateConfig() const;
    llvm::hash_code computeOperationHash(mlir::Operation* operation) const;
    llvm::hash_code computeOpShapeHash(mlir::Operation* operation, ShapeRef outShape) const;
    llvm::hash_code computeRequiredCMXHash(mlir::Operation* operation, const TileInfo& outTile,
                                           const ArrayRef<TileInfo> inputTiles) const;

    VPU::VerticalFusionOp _subgraph;
    mlir::Operation* _largestOp = nullptr;
    SmallVector<mlir::Operation*> _inputOps;
    SmallVector<mlir::Operation*> _outputOps;
    SmallVector<mlir::Operation*> _tilingOps;
    llvm::SetVector<mlir::Operation*> _vfOps;

    // the pass-level cache
    std::reference_wrapper<VFCacheAnalysis> _cache;
    bool _isVFPipelineCandidate = false;
    bool _isPipelineEnabled = false;
    bool _firstVFNeedsTiling = true;
    bool _secondVFNeedsTiling = true;
    SmallVector<mlir::Operation*> _memoryCalculationOps;
    ReservedMemoryCalculator _reservedMemoryCalculator;
    // Candidate-local distribution memoization; copies start empty and assignment clears pointer-based keys.
    mutable ThreadSafeHashMap<llvm::hash_code, llvm::hash_code> _operationHashes;
};
}  // namespace vpux::VPU::VF::v2
