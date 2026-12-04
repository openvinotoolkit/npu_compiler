//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform%" --swap-operations-with-gather-and-slice="enable-loop-allocation=true" %s | FileCheck %s
// REQUIRES: platform-NPU5010 || platform-NPU6010

// CHECK-LABEL: @MoveScalarSelectAfterGatherAxisOne
func.func @MoveScalarSelectAfterGatherAxisOne(%condition: tensor<1xi1>, %true_value: tensor<1x1152x96xf16>, %false_value: tensor<1x1152x96xf16>, %indices: tensor<1x1xsi32>) -> tensor<1x1x1x96xf16> {
    %selected = IE.Select(%condition, %true_value, %false_value) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1xi1>, tensor<1x1152x96xf16>, tensor<1x1152x96xf16> -> tensor<1x1152x96xf16>
    %gathered = IE.Gather(%selected, %indices) {axis_value = 1 : i64, batch_dims = 0 : i64, indices_rank = 2 : i64} : tensor<1x1152x96xf16>, tensor<1x1xsi32> -> tensor<1x1x1x96xf16>
    return %gathered : tensor<1x1x1x96xf16>

    // CHECK: [[TRUE:%.+]] = IE.Gather(%arg1, %arg3) {axis_value = 1 : i64, batch_dims = 0 : i64, indices_rank = 2 : i64}
    // CHECK-NEXT: [[FALSE:%.+]] = IE.Gather(%arg2, %arg3) {axis_value = 1 : i64, batch_dims = 0 : i64, indices_rank = 2 : i64}
    // CHECK-NEXT: [[SELECT:%.+]] = IE.Select(%arg0, [[TRUE]], [[FALSE]]) {{.*}} -> tensor<1x1x1x96xf16>
    // CHECK-NEXT: return [[SELECT]] : tensor<1x1x1x96xf16>
}

// -----

// CHECK-LABEL: @MoveScalarSelectAfterGatherAxisZero
func.func @MoveScalarSelectAfterGatherAxisZero(%condition: tensor<1xi1>, %true_value: tensor<64x8xf16>, %false_value: tensor<64x8xf16>, %indices: tensor<1xsi32>) -> tensor<1x8xf16> {
    %selected = IE.Select(%condition, %true_value, %false_value) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1xi1>, tensor<64x8xf16>, tensor<64x8xf16> -> tensor<64x8xf16>
    %gathered = IE.Gather(%selected, %indices) {axis_value = 0 : i64, batch_dims = 0 : i64, indices_rank = 1 : i64} : tensor<64x8xf16>, tensor<1xsi32> -> tensor<1x8xf16>
    return %gathered : tensor<1x8xf16>

    // CHECK: [[TRUE:%.+]] = IE.Gather(%arg1, %arg3)
    // CHECK-NEXT: [[FALSE:%.+]] = IE.Gather(%arg2, %arg3)
    // CHECK-NEXT: [[SELECT:%.+]] = IE.Select(%arg0, [[TRUE]], [[FALSE]]) {{.*}} -> tensor<1x8xf16>
    // CHECK-NEXT: return [[SELECT]] : tensor<1x8xf16>
}

// -----

// CHECK-LABEL: @KeepSelectWithNonScalarCondition
func.func @KeepSelectWithNonScalarCondition(%condition: tensor<1x64x1xi1>, %true_value: tensor<1x64x8xf16>, %false_value: tensor<1x64x8xf16>, %indices: tensor<1xsi32>) -> tensor<1x1x8xf16> {
    %selected = IE.Select(%condition, %true_value, %false_value) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x64x1xi1>, tensor<1x64x8xf16>, tensor<1x64x8xf16> -> tensor<1x64x8xf16>
    %gathered = IE.Gather(%selected, %indices) {axis_value = 1 : i64, batch_dims = 0 : i64, indices_rank = 1 : i64} : tensor<1x64x8xf16>, tensor<1xsi32> -> tensor<1x1x8xf16>
    return %gathered : tensor<1x1x8xf16>

    // CHECK: [[SELECT:%.+]] = IE.Select
    // CHECK-NEXT: [[GATHER:%.+]] = IE.Gather([[SELECT]],
    // CHECK-NEXT: return [[GATHER]]
}

// -----

// CHECK-LABEL: @KeepSelectWithBroadcastBranch
func.func @KeepSelectWithBroadcastBranch(%condition: tensor<1xi1>, %true_value: tensor<1x64x8xf16>, %false_value: tensor<1x1x8xf16>, %indices: tensor<1xsi32>) -> tensor<1x1x8xf16> {
    %selected = IE.Select(%condition, %true_value, %false_value) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1xi1>, tensor<1x64x8xf16>, tensor<1x1x8xf16> -> tensor<1x64x8xf16>
    %gathered = IE.Gather(%selected, %indices) {axis_value = 1 : i64, batch_dims = 0 : i64, indices_rank = 1 : i64} : tensor<1x64x8xf16>, tensor<1xsi32> -> tensor<1x1x8xf16>
    return %gathered : tensor<1x1x8xf16>

    // CHECK: [[SELECT:%.+]] = IE.Select
    // CHECK-NEXT: [[GATHER:%.+]] = IE.Gather([[SELECT]],
    // CHECK-NEXT: return [[GATHER]]
}

// -----

// CHECK-LABEL: @KeepSelectWithMultipleConsumers
func.func @KeepSelectWithMultipleConsumers(%condition: tensor<1xi1>, %true_value: tensor<1x64x8xf16>, %false_value: tensor<1x64x8xf16>, %indices: tensor<1xsi32>) -> (tensor<1x64x8xf16>, tensor<1x1x8xf16>) {
    %selected = IE.Select(%condition, %true_value, %false_value) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1xi1>, tensor<1x64x8xf16>, tensor<1x64x8xf16> -> tensor<1x64x8xf16>
    %gathered = IE.Gather(%selected, %indices) {axis_value = 1 : i64, batch_dims = 0 : i64, indices_rank = 1 : i64} : tensor<1x64x8xf16>, tensor<1xsi32> -> tensor<1x1x8xf16>
    return %selected, %gathered : tensor<1x64x8xf16>, tensor<1x1x8xf16>

    // CHECK: [[SELECT:%.+]] = IE.Select
    // CHECK-NEXT: [[GATHER:%.+]] = IE.Gather([[SELECT]],
    // CHECK-NEXT: return [[SELECT]], [[GATHER]]
}

// -----

// CHECK-LABEL: @KeepSelectWithSmallReduction
func.func @KeepSelectWithSmallReduction(%condition: tensor<1xi1>, %true_value: tensor<1x8x8xf16>, %false_value: tensor<1x8x8xf16>, %indices: tensor<1xsi32>) -> tensor<1x1x8xf16> {
    %selected = IE.Select(%condition, %true_value, %false_value) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1xi1>, tensor<1x8x8xf16>, tensor<1x8x8xf16> -> tensor<1x8x8xf16>
    %gathered = IE.Gather(%selected, %indices) {axis_value = 1 : i64, batch_dims = 0 : i64, indices_rank = 1 : i64} : tensor<1x8x8xf16>, tensor<1xsi32> -> tensor<1x1x8xf16>
    return %gathered : tensor<1x1x8xf16>

    // CHECK: [[SELECT:%.+]] = IE.Select
    // CHECK-NEXT: [[GATHER:%.+]] = IE.Gather([[SELECT]],
    // CHECK-NEXT: return [[GATHER]]
}

// -----

// CHECK-LABEL: @KeepSelectWithBatchedGather
func.func @KeepSelectWithBatchedGather(%condition: tensor<1xi1>, %true_value: tensor<2x64x8xf16>, %false_value: tensor<2x64x8xf16>, %indices: tensor<2x1xsi32>) -> tensor<2x1x8xf16> {
    %selected = IE.Select(%condition, %true_value, %false_value) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1xi1>, tensor<2x64x8xf16>, tensor<2x64x8xf16> -> tensor<2x64x8xf16>
    %gathered = IE.Gather(%selected, %indices) {axis_value = 1 : i64, batch_dims = 1 : i64, indices_rank = 2 : i64} : tensor<2x64x8xf16>, tensor<2x1xsi32> -> tensor<2x1x8xf16>
    return %gathered : tensor<2x1x8xf16>

    // CHECK: [[SELECT:%.+]] = IE.Select
    // CHECK-NEXT: [[GATHER:%.+]] = IE.Gather([[SELECT]],
    // CHECK-NEXT: return [[GATHER]]
}

// -----

// CHECK-LABEL: @KeepSelectWhenConditionRankExceedsGatherResult
func.func @KeepSelectWhenConditionRankExceedsGatherResult(%condition: tensor<1x1x1xi1>, %true_value: tensor<1x64x8xf16>, %false_value: tensor<1x64x8xf16>, %indices: tensor<si32>) -> tensor<1x8xf16> {
    %selected = IE.Select(%condition, %true_value, %false_value) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x1xi1>, tensor<1x64x8xf16>, tensor<1x64x8xf16> -> tensor<1x64x8xf16>
    %gathered = IE.Gather(%selected, %indices) {axis_value = 1 : i64, batch_dims = 0 : i64, indices_rank = 0 : i64} : tensor<1x64x8xf16>, tensor<si32> -> tensor<1x8xf16>
    return %gathered : tensor<1x8xf16>

    // CHECK: [[SELECT:%.+]] = IE.Select
    // CHECK-NEXT: [[GATHER:%.+]] = IE.Gather([[SELECT]],
    // CHECK-NEXT: return [[GATHER]]
}
