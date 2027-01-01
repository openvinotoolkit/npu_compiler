//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-translate --platform=%platform% --import-IE %S/IR/floor_div_mod_i32.xml -o %t.i32
// RUN: FileCheck %s --check-prefix=CHECK-I32 --input-file %t.i32
// RUN: vpux-translate --platform=%platform% --import-IE %S/IR/floor_div_mod_i64_broadcast.xml -o %t.i64
// RUN: FileCheck %s --check-prefix=CHECK-I64 --input-file %t.i64
// RUN: vpux-translate --platform=%platform% --import-IE %S/IR/floor_div_mod_i32_dynamic.xml -o %t.dynamic
// RUN: FileCheck %s --check-prefix=CHECK-DYNAMIC --input-file %t.dynamic
// RUN: vpux-translate --platform=%platform% --import-IE %S/IR/floor_div_mod_unchanged_types.xml -o %t.unchanged
// RUN: FileCheck %s --check-prefix=CHECK-UNCHANGED --input-file %t.unchanged
// RUN: vpux-translate --platform=%platform% --import-IE %S/IR/floor_div_mod_empty.xml -o %t.empty
// RUN: FileCheck %s --check-prefix=CHECK-NOELEMS --input-file %t.empty
// RUN: vpux-translate --platform=%platform% --mlir-print-debuginfo --import-IE %S/IR/floor_div_mod_i32.xml | vpux-opt --platform=%platform% --reference-sw-mode | FileCheck %s --check-prefix=CHECK-SW
// RUN: vpux-translate --platform=%platform% --mlir-print-debuginfo --import-IE %S/IR/floor_div_mod_i64_broadcast.xml | vpux-opt --platform=%platform% --reference-sw-mode | FileCheck %s --check-prefix=CHECK-SW
// REQUIRES: platform-NPU3720 || platform-NPU4000 || platform-NPU5010

// Input: Divide (pythondiv=true and false) and FloorMod of signed integers
// Case : the NPU kernels for integer Divide and Mod round toward zero, but OpenVINO FloorMod and Divide with
//        pythondiv=true round down, so they are imported as the truncating operation plus a correction:
//          rem = Mod(x, y), fix = (rem < 0 && y > 0) || (rem > 0 && y < 0)
//          floor_div = Divide(x, y) - Convert(fix), floor_mod = rem + Convert(fix) * y
//        Divide with pythondiv=false, all other types and all operands with dynamic shapes keep the operation unchanged.

// -----
// si32 with equal shapes

// CHECK-I32-LABEL: func.func @main
// CHECK-I32-SAME:      ([[DIVIDEND:%.+]]: tensor<2x3xsi32>, [[DIVISOR:%.+]]: tensor<2x3xsi32>)

// FloorMod
// CHECK-I32:       [[MOD:%.+]] = IE.Mod([[DIVIDEND]], [[DIVISOR]]) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<2x3xsi32>, tensor<2x3xsi32> -> tensor<2x3xsi32>
// CHECK-I32-DAG:   [[ZERO_0:%.+]] = const.Declare tensor<1x1xsi32> = dense<0> : tensor<1x1xsi32>
// CHECK-I32-DAG:   [[ZERO_1:%.+]] = const.Declare tensor<1x1xsi32> = dense<0> : tensor<1x1xsi32>
// CHECK-I32:       [[MOD_LESS:%.+]] = IE.Less([[MOD]], [[ZERO_0]]) {{.*}} -> tensor<2x3xi8>
// CHECK-I32:       [[MOD_GREATER:%.+]] = IE.Greater([[MOD]], [[ZERO_0]]) {{.*}} -> tensor<2x3xi8>
// CHECK-I32:       [[DIV_LESS:%.+]] = IE.Less([[DIVISOR]], [[ZERO_1]]) {{.*}} -> tensor<2x3xi8>
// CHECK-I32:       [[DIV_GREATER:%.+]] = IE.Greater([[DIVISOR]], [[ZERO_1]]) {{.*}} -> tensor<2x3xi8>
// CHECK-I32:       [[AND_0:%.+]] = IE.And([[MOD_LESS]], [[DIV_GREATER]]) {{.*}} -> tensor<2x3xi8>
// CHECK-I32:       [[AND_1:%.+]] = IE.And([[MOD_GREATER]], [[DIV_LESS]]) {{.*}} -> tensor<2x3xi8>
// CHECK-I32:       [[FIX:%.+]] = IE.LogicalOr([[AND_0]], [[AND_1]]) {{.*}} -> tensor<2x3xi8>
// CHECK-I32:       [[FIX_INT:%.+]] = IE.Convert([[FIX]]) {dstElemType = si32} : tensor<2x3xi8> -> tensor<2x3xsi32>
// CHECK-I32:       [[FIX_DIVISOR:%.+]] = IE.Multiply([[FIX_INT]], [[DIVISOR]]) {{.*}} -> tensor<2x3xsi32>
// CHECK-I32:       [[FLOOR_MOD:%.+]] = IE.Add([[MOD]], [[FIX_DIVISOR]]) {{.*}} -> tensor<2x3xsi32>

// Divide with pythondiv=false is not corrected
// CHECK-I32:       [[TRUNC_DIV:%.+]] = IE.Divide([[DIVIDEND]], [[DIVISOR]]) {{.*}} -> tensor<2x3xsi32>

// Divide with pythondiv=true
// CHECK-I32:       [[QUOTIENT:%.+]] = IE.Divide([[DIVIDEND]], [[DIVISOR]]) {{.*}} -> tensor<2x3xsi32>
// CHECK-I32:       [[REMAINDER:%.+]] = IE.Mod([[DIVIDEND]], [[DIVISOR]]) {{.*}} -> tensor<2x3xsi32>
// CHECK-I32:       IE.Less([[REMAINDER]], {{%.+}})
// CHECK-I32:       IE.Greater([[REMAINDER]], {{%.+}})
// CHECK-I32:       [[FIX_2:%.+]] = IE.LogicalOr
// CHECK-I32:       [[FIX_2_INT:%.+]] = IE.Convert([[FIX_2]]) {dstElemType = si32} : tensor<2x3xi8> -> tensor<2x3xsi32>
// CHECK-I32:       [[FLOOR_DIV:%.+]] = IE.Subtract([[QUOTIENT]], [[FIX_2_INT]]) {{.*}} -> tensor<2x3xsi32>

// CHECK-I32:       return [[FLOOR_DIV]], [[TRUNC_DIV]], [[FLOOR_MOD]]

// -----
// si64 with the divisor broadcast to the dividend shape

// CHECK-I64-LABEL: func.func @main
// CHECK-I64-SAME:      ([[DIVIDEND:%.+]]: tensor<2x3x4xsi64>, [[DIVISOR:%.+]]: tensor<3x1xsi64>)

// CHECK-I64:       [[MOD:%.+]] = IE.Mod([[DIVIDEND]], [[DIVISOR]]) {{.*}} : tensor<2x3x4xsi64>, tensor<3x1xsi64> -> tensor<2x3x4xsi64>
// CHECK-I64-DAG:   [[ZERO_0:%.+]] = const.Declare tensor<1x1x1xsi64> = dense<0> : tensor<1x1x1xsi64>
// CHECK-I64-DAG:   [[ZERO_1:%.+]] = const.Declare tensor<1x1xsi64> = dense<0> : tensor<1x1xsi64>
// CHECK-I64:       [[MOD_LESS:%.+]] = IE.Less([[MOD]], [[ZERO_0]]) {{.*}} -> tensor<2x3x4xi8>
// CHECK-I64:       [[MOD_GREATER:%.+]] = IE.Greater([[MOD]], [[ZERO_0]]) {{.*}} -> tensor<2x3x4xi8>
// CHECK-I64:       [[DIV_LESS:%.+]] = IE.Less([[DIVISOR]], [[ZERO_1]]) {{.*}} -> tensor<3x1xi8>
// CHECK-I64:       [[DIV_GREATER:%.+]] = IE.Greater([[DIVISOR]], [[ZERO_1]]) {{.*}} -> tensor<3x1xi8>
// CHECK-I64:       [[AND_0:%.+]] = IE.And([[MOD_LESS]], [[DIV_GREATER]]) {{.*}} : tensor<2x3x4xi8>, tensor<3x1xi8> -> tensor<2x3x4xi8>
// CHECK-I64:       [[AND_1:%.+]] = IE.And([[MOD_GREATER]], [[DIV_LESS]]) {{.*}} : tensor<2x3x4xi8>, tensor<3x1xi8> -> tensor<2x3x4xi8>
// CHECK-I64:       [[FIX:%.+]] = IE.LogicalOr([[AND_0]], [[AND_1]]) {{.*}} -> tensor<2x3x4xi8>
// CHECK-I64:       [[FIX_INT:%.+]] = IE.Convert([[FIX]]) {dstElemType = si64} : tensor<2x3x4xi8> -> tensor<2x3x4xsi64>
// CHECK-I64:       [[FIX_DIVISOR:%.+]] = IE.Multiply([[FIX_INT]], [[DIVISOR]]) {{.*}} : tensor<2x3x4xsi64>, tensor<3x1xsi64> -> tensor<2x3x4xsi64>
// CHECK-I64:       [[FLOOR_MOD:%.+]] = IE.Add([[MOD]], [[FIX_DIVISOR]]) {{.*}} -> tensor<2x3x4xsi64>

// CHECK-I64:       [[QUOTIENT:%.+]] = IE.Divide([[DIVIDEND]], [[DIVISOR]]) {{.*}} : tensor<2x3x4xsi64>, tensor<3x1xsi64> -> tensor<2x3x4xsi64>
// CHECK-I64:       IE.Mod([[DIVIDEND]], [[DIVISOR]])
// CHECK-I64:       [[FIX_2:%.+]] = IE.LogicalOr
// CHECK-I64:       [[FIX_2_INT:%.+]] = IE.Convert([[FIX_2]]) {dstElemType = si64} : tensor<2x3x4xi8> -> tensor<2x3x4xsi64>
// CHECK-I64:       [[FLOOR_DIV:%.+]] = IE.Subtract([[QUOTIENT]], [[FIX_2_INT]]) {{.*}} -> tensor<2x3x4xsi64>

// CHECK-I64:       return [[FLOOR_DIV]], [[FLOOR_MOD]]

// -----
// si32 with a bounded dynamic dimension: the rounding correction is not applied, the operations keep their lowering
// (their result still rounds toward zero)

// CHECK-DYNAMIC-LABEL: func.func @main
// CHECK-DYNAMIC-SAME:      ([[DIVIDEND:%.+]]: [[DYN_TYPE:tensor<1x1x1x\?xsi32, \{bounds = #const.OpaqueI64Elements<\[1, 1, 1, 10\]> : tensor<4xsi64>, order = #NCHW\}>]], [[DIVISOR:%.+]]: tensor<1x1x1x1xsi32>)

// CHECK-DYNAMIC-NOT:   IE.Mod
// CHECK-DYNAMIC:       [[FLOOR_MOD:%.+]] = IE.FloorMod([[DIVIDEND]], [[DIVISOR]]) {{.*}} -> [[DYN_TYPE]]
// CHECK-DYNAMIC-NOT:   IE.Mod
// CHECK-DYNAMIC:       [[FLOOR_DIV:%.+]] = IE.Divide([[DIVIDEND]], [[DIVISOR]]) {{.*}} -> [[DYN_TYPE]]
// CHECK-DYNAMIC-NOT:   IE.Mod
// CHECK-DYNAMIC-NOT:   IE.Subtract
// CHECK-DYNAMIC-NOT:   IE.Add

// CHECK-DYNAMIC:       return [[FLOOR_DIV]], [[FLOOR_MOD]]

// -----
// Types that are not corrected: f32 and ui32 Divide and FloorMod, and si16 FloorMod

// CHECK-UNCHANGED-LABEL: func.func @main
// CHECK-UNCHANGED-SAME:      ([[F32_DIVIDEND:%.+]]: tensor<2x3xf32>, [[F32_DIVISOR:%.+]]: tensor<2x3xf32>, [[U32_DIVIDEND:%.+]]: tensor<2x3xui32>, [[U32_DIVISOR:%.+]]: tensor<2x3xui32>, [[I16_DIVIDEND:%.+]]: tensor<2x3xsi16>, [[I16_DIVISOR:%.+]]: tensor<2x3xsi16>)

// CHECK-UNCHANGED:     [[I16_FLOOR_MOD:%.+]] = IE.FloorMod([[I16_DIVIDEND]], [[I16_DIVISOR]]) {{.*}} -> tensor<2x3xsi16>
// CHECK-UNCHANGED:     [[U32_FLOOR_MOD:%.+]] = IE.FloorMod([[U32_DIVIDEND]], [[U32_DIVISOR]]) {{.*}} -> tensor<2x3xui32>
// CHECK-UNCHANGED:     [[U32_DIV:%.+]] = IE.Divide([[U32_DIVIDEND]], [[U32_DIVISOR]]) {{.*}} -> tensor<2x3xui32>
// CHECK-UNCHANGED:     [[F32_FLOOR_MOD:%.+]] = IE.FloorMod([[F32_DIVIDEND]], [[F32_DIVISOR]]) {{.*}} -> tensor<2x3xf32>
// CHECK-UNCHANGED:     [[F32_DIV:%.+]] = IE.Divide([[F32_DIVIDEND]], [[F32_DIVISOR]]) {{.*}} -> tensor<2x3xf32>
// CHECK-UNCHANGED-NOT: IE.Mod
// CHECK-UNCHANGED:     return [[F32_DIV]], [[F32_FLOOR_MOD]], [[U32_DIV]], [[U32_FLOOR_MOD]], [[I16_FLOOR_MOD]]

// -----
// si32 and si64 operands without elements: there is nothing to round, and the correction would turn the zero extent
// of the result into 1 (shape 1x3 instead of 0x3), so the operations are not corrected

// CHECK-NOELEMS-LABEL: func.func @main
// CHECK-NOELEMS-SAME:      ([[I32_DIVIDEND:%.+]]: tensor<0x3xsi32>, [[I32_DIVISOR:%.+]]: tensor<0x3xsi32>, [[I64_DIVIDEND:%.+]]: tensor<0x3xsi64>, [[I64_DIVISOR:%.+]]: tensor<0x3xsi64>)
// CHECK-NOELEMS-SAME:      -> (tensor<0x3xsi32>, tensor<0x3xsi32>, tensor<0x3xsi64>, tensor<0x3xsi64>)

// CHECK-NOELEMS:         IE.FloorMod([[I64_DIVIDEND]], [[I64_DIVISOR]]) {{.*}} -> tensor<0x3xsi64>
// CHECK-NOELEMS:         IE.Divide([[I64_DIVIDEND]], [[I64_DIVISOR]]) {{.*}} -> tensor<0x3xsi64>
// CHECK-NOELEMS:         IE.FloorMod([[I32_DIVIDEND]], [[I32_DIVISOR]]) {{.*}} -> tensor<0x3xsi32>
// CHECK-NOELEMS:         IE.Divide([[I32_DIVIDEND]], [[I32_DIVISOR]]) {{.*}} -> tensor<0x3xsi32>
// CHECK-NOELEMS-NOT:     IE.Mod

// -----
// The corrected operations are lowered to SW kernels in reference SW mode, si64 (converted to si32 inside the network)
// as well as si32

// CHECK-SW-DAG: @VPU.SW::@builtin_Mod
// CHECK-SW-DAG: @VPU.SW::@builtin_Divide
// CHECK-SW-DAG: @VPU.SW::@builtin_Less
// CHECK-SW-DAG: @VPU.SW::@builtin_Greater
// CHECK-SW-DAG: @VPU.SW::@builtin_And
// CHECK-SW-DAG: @VPU.SW::@builtin_LogicalOr
// CHECK-SW-DAG: @VPU.SW::@builtin_Multiply
// CHECK-SW-DAG: @VPU.SW::@builtin_Add
// CHECK-SW-DAG: @VPU.SW::@builtin_Subtract
