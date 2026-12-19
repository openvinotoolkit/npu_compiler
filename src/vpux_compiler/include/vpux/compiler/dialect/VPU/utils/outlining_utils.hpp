//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/utils/function_outlining_splitter.hpp"
#include "vpux/utils/logger/logger.hpp"

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Operation.h>

namespace vpux {
namespace VPU {

bool isConstOperandOp(mlir::Operation* op);

bool isConstantLikeOp(mlir::Operation* op);

// Slice or metadata-only view whose producer chain ends at function arguments, that is not returned directly,
// and that is safe to duplicate into each outlined function using it instead of being passed across the
// function boundary (which would force a DDR2DDR copy of the whole view).
// A view value read by two or more compute operations is excluded: after duplication every consumer instance
// would reload the same data from DDR instead of sharing one copy, so such views must stay shared.
bool isDuplicableFunctionArgumentViewOp(mlir::Operation* op);

// Optimize outlined functions by removing unused constant outputs.
// During outlining, constants (Const::DeclareOp) and constant-like operations (SE tables, DP tables, ZP tables)
// are duplicated into each outlined function body. By default, the outlining process conservatively includes
// these as function outputs. However, many of them are only needed internally within the outlined function
// (e.g., DP tables and ZP tables are consumed by NCE operations inside the function) and have no consumers
// at the call site in the main function. This function removes such unused constant outputs from:
// - The outlined function's signature and return operation
// - The corresponding call operation in the main function
// This reduces unnecessary data transfers and simplifies the IR without affecting correctness, as these
// operations remain duplicated inside each outlined function where they are actually needed.
void removeUnusedConstantOutputs(mlir::ModuleOp moduleOp, ArrayRef<SmallVector<FuncInfo>> funcsInfo,
                                 ArrayRef<OutliningInstance> outliningInstances, const Logger& log);

}  // namespace VPU
}  // namespace vpux
