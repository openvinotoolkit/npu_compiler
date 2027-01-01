//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-translate --platform=%platform% --mlir-print-debuginfo --import-IE %S/IR/floor_div_mod_i32_dynamic_batch_scalar.xml | vpux-opt --platform=%platform% --reference-sw-mode | FileCheck %s --implicit-check-not=@builtin_Less --implicit-check-not=@builtin_Greater --implicit-check-not=@builtin_LogicalOr --implicit-check-not=@builtin_And --implicit-check-not=@builtin_Multiply
// RUN: vpux-translate --platform=%platform% --mlir-print-debuginfo --import-IE %S/IR/floor_div_mod_i32_dynamic_batch_scalar.xml | vpux-opt --platform=%platform% --default-hw-mode | FileCheck %s --implicit-check-not=@builtin_Less --implicit-check-not=@builtin_Greater --implicit-check-not=@builtin_LogicalOr --implicit-check-not=@builtin_And --implicit-check-not=@builtin_Multiply
// RUN: vpux-translate --platform=%platform% --mlir-print-debuginfo --import-IE %S/IR/floor_div_mod_i32_dynamic_both.xml | vpux-opt --platform=%platform% --reference-sw-mode | FileCheck %s --implicit-check-not=@builtin_Less --implicit-check-not=@builtin_Greater --implicit-check-not=@builtin_LogicalOr --implicit-check-not=@builtin_And --implicit-check-not=@builtin_Multiply
// RUN: vpux-translate --platform=%platform% --mlir-print-debuginfo --import-IE %S/IR/floor_div_mod_i32_dynamic_both.xml | vpux-opt --platform=%platform% --default-hw-mode | FileCheck %s --implicit-check-not=@builtin_Less --implicit-check-not=@builtin_Greater --implicit-check-not=@builtin_LogicalOr --implicit-check-not=@builtin_And --implicit-check-not=@builtin_Multiply
// RUN: vpux-translate --platform=%platform% --mlir-print-debuginfo --import-IE %S/IR/floor_div_mod_i32_dynamic_static.xml | vpux-opt --platform=%platform% --reference-sw-mode | FileCheck %s --implicit-check-not=@builtin_Less --implicit-check-not=@builtin_Greater --implicit-check-not=@builtin_LogicalOr --implicit-check-not=@builtin_And --implicit-check-not=@builtin_Multiply
// RUN: vpux-translate --platform=%platform% --mlir-print-debuginfo --import-IE %S/IR/floor_div_mod_i32_dynamic_static.xml | vpux-opt --platform=%platform% --default-hw-mode | FileCheck %s --implicit-check-not=@builtin_Less --implicit-check-not=@builtin_Greater --implicit-check-not=@builtin_LogicalOr --implicit-check-not=@builtin_And --implicit-check-not=@builtin_Multiply
// RUN: vpux-translate --platform=%platform% --mlir-print-debuginfo --import-IE %S/IR/floor_div_mod_i64_dynamic_both.xml | vpux-opt --platform=%platform% --reference-sw-mode | FileCheck %s --implicit-check-not=@builtin_Less --implicit-check-not=@builtin_Greater --implicit-check-not=@builtin_LogicalOr --implicit-check-not=@builtin_And --implicit-check-not=@builtin_Multiply
// RUN: vpux-translate --platform=%platform% --mlir-print-debuginfo --import-IE %S/IR/floor_div_mod_i64_dynamic_both.xml | vpux-opt --platform=%platform% --default-hw-mode | FileCheck %s --implicit-check-not=@builtin_Less --implicit-check-not=@builtin_Greater --implicit-check-not=@builtin_LogicalOr --implicit-check-not=@builtin_And --implicit-check-not=@builtin_Multiply
// REQUIRES: platform-NPU3720 || platform-NPU4000 || platform-NPU5010

// Input: Divide (pythondiv=true) and FloorMod of signed integers with bounded dynamic shapes:
//        a bounded batch [1..4, 2, 3, 4] divided by a scalar, both operands dynamic (broadcast
//        [1..10, 1] x [1..10, 4]), one dynamic and one static operand, and i64
// Case : the rounding correction is applied to static shapes only. With a dynamic operand the operation keeps the
//        lowering it had before the correction existed (its result still rounds toward zero), because the extra
//        Subtract / Multiply / Add do not compile for all dynamic shapes: in default hardware mode
//        ConvertBatchedLayerTo1N fails on the IE.ShapeCast they need for a bounded batch.
//        The whole pipeline has to compile and must not contain the kernels of the correction.

// CHECK-DAG: @VPU.SW::@builtin_Divide
// CHECK-DAG: @VPU.SW::@builtin_FloorMod
