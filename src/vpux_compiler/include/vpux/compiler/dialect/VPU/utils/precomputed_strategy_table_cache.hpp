//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/utils/core/array_ref.hpp"
#include "vpux/utils/core/string_ref.hpp"
#include "vpux/utils/logger/logger.hpp"

#include <llvm/ADT/StringMap.h>
#include <llvm/Support/JSON.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/Operation.h>

#include <cstdint>
#include <mutex>
#include <string>

namespace vpux::VPU {

/// Attribute name (UnitAttr) set on every op whose strategy was explicitly pinned by the
/// precomputed strategy table.  Pass skip-guards key on this marker rather than on the
/// functional strategy attributes so that any later pass that default-initialises
/// multiClusterStrategy or tilingStrategy does not accidentally suppress assignment.
constexpr StringLiteral pinnedStrategy = "pinnedStrategy";

/// IntegerAttr set by EnsureNCEOpsSizeRequirements when it applies an IC strategy table entry, holding the entry's
/// ic_tiling: the chunk count on each IC chunk the entry creates, 1 on a convolution the entry keeps unsplit. It pins
/// the IC split chosen by the table: later EnsureNCEOpsSizeRequirements runs and ConvolutionSplitOverInputChannel do
/// not re-split such convolutions with their heuristics (hardware dimension legalization still applies).
constexpr StringLiteral ptcICTilingAttr = "ptc_ic_tiling";

/// Per-context holder for the architecture-specific binary strategy table and binary IC strategy table.
///
/// One instance lives inside SingletonCache (a per-MLIRContext dialect interface),
/// so concurrent compilations for different architectures each have their own isolated
/// copy and cannot overwrite each other's builtin table.
class PrecomputedStrategyTable {
public:
    // Defined out-of-line so Coverity recognises it as user-provided (C.21).
    PrecomputedStrategyTable() = default;
    ~PrecomputedStrategyTable();
    PrecomputedStrategyTable(const PrecomputedStrategyTable&) = delete;
    PrecomputedStrategyTable& operator=(const PrecomputedStrategyTable&) = delete;
    PrecomputedStrategyTable(PrecomputedStrategyTable&&) = delete;
    PrecomputedStrategyTable& operator=(PrecomputedStrategyTable&&) = delete;

    /// Registers an architecture-specific built-in binary precomputed strategy table that
    /// is embedded into the binary at build time.  Called once per context from the
    /// pipeline builder before any pass runs.
    void setBuiltinTable(const uint8_t* data, std::size_t size);

    /// Returns the built-in table registered via setBuiltinTable(), or an empty ArrayRef if
    /// none has been registered.  The returned ArrayRef is valid for the lifetime of the process.
    ArrayRef<uint8_t> getBuiltinTable() const;

    /// Non-owning view into the architecture's embedded binary IC strategy table (same format as the builtin table;
    /// only the ic_tiling field of its records is used).
    void setBuiltinICTable(const uint8_t* data, std::size_t size);
    ArrayRef<uint8_t> getBuiltinICTable() const;

    /// IC chunk counts, parsed on first use; thread-safe for concurrent function passes.
    const llvm::StringMap<int64_t>& getICTable();

private:
    // Non-owning view into the embedded static blob set by setBuiltinTable().
    // Empty when no builtin table has been registered.
    ArrayRef<uint8_t> _builtinTable;
    ArrayRef<uint8_t> _builtinICTable;
    std::once_flag _icTableOnce;
    llvm::StringMap<int64_t> _icTable;
};

// Keys used in the precomputed strategy table JSON schema.
constexpr StringLiteral ptcSpatialTiling = "spatial_tiling";
constexpr StringLiteral ptcTemporalTiling = "temporal_tiling";
constexpr StringLiteral ptcPipelineMode = "pipeline_mode";

/// Uses the same architecture/tensor/engine/tile-count descriptor as the binary PTC.
std::string getOpStrategyHashKey(mlir::Operation* op);

/// IC strategy table: descriptor key -> IC chunk count (ic_tiling) for large projection convolutions, tuned for
/// NPU5010 and embedded from artifacts/precomputed_strategy_cache/npu50xx_precomputed_ic_strategy.ptc, which is
/// generated from the JSON next to it by tools/precomputed-strategy-table/convert_precomputed_strategy_table.py.
/// Loads IC chunk counts only; no spatial, temporal, or VF strategies are applied.
/// In developer builds VPUX_IC_PTC_LOCATION names a JSON table that replaces the embedded one.
/// The table is decoded once per MLIRContext.
const llvm::StringMap<int64_t>& loadICStrategyTable(mlir::func::FuncOp func);

/// Applies strategies from a binary PTC table to all NCE/SW ops in func.
void applyPrecomputedStrategyTableBinary(ArrayRef<uint8_t> buf, mlir::func::FuncOp func, Logger log);

/// Populates json with one entry per NCE/SW op in func that was decided to need temporal tiling
/// (i.e. has a tilingStrategy attribute). Each entry key is the 16-character hex FNV-1a descriptor
/// hash; the value holds the full descriptor (shapes, layout, element type, strides, padding) plus
/// spatial_tiling, temporal_tiling, and pipeline_mode fields.  Merges into any existing entries
/// already present in json so incremental population across multiple functions is supported.
void createPrecomputedStrategyTableJSON(llvm::json::Value& json, mlir::func::FuncOp func);

/// Reads the existing JSON file at path (if any), merges entries from func, and writes the
/// result back.  No-op unless built with VPUX_DEVELOPER_BUILD.
/// Reads the output path from VPUX_PTC_WRITE_LOCATION (default: "precomputed_strategy_table.json")
/// and only runs if VPUX_PTC_WRITE_ENABLED=1.
void writePrecomputedStrategyTableJSON(mlir::func::FuncOp func);

}  // namespace vpux::VPU
