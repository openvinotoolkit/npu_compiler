//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform%" --apply-tiling %s | FileCheck %s
// REQUIRES: platform-NPU3720 || platform-NPU4000 || platform-NPU5010 || platform-NPU6010

// The product 2*2 is below 5; both pre-tiled layers keep the shared loop ID.
// CHECK-LABEL: @BelowThreshold
func.func @BelowThreshold(%arg0: tensor<1x16x10x12xf32>) -> (tensor<1x16x10x12xf16>, tensor<1x16x10x12xf16>) {
    %0 = VPU.Convert(%arg0) {dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 1>}, tilingStrategy = [1, 1, 2, 2], tiling_loop_index = 7 : i64} : tensor<1x16x10x12xf32> -> tensor<1x16x10x12xf16>
    %1 = VPU.Convert(%arg0) {dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 2>}, tilingStrategy = [1, 1, 2, 2], tiling_loop_index = 7 : i64} : tensor<1x16x10x12xf32> -> tensor<1x16x10x12xf16>
    return %0, %1 : tensor<1x16x10x12xf16>, tensor<1x16x10x12xf16>
    // CHECK-COUNT-4: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1, 2, 3>, indices = array<i64: 1, {{[01]}}, {{[01]}}>}{{.*}}tiling_loop_index = 7 : i64
    // CHECK-COUNT-4: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1, 2, 3>, indices = array<i64: 2, {{[01]}}, {{[01]}}>}{{.*}}tiling_loop_index = 7 : i64
}

// -----

// CHECK-LABEL: @PreserveExistingTilingRegionOnSameAxis
func.func @PreserveExistingTilingRegionOnSameAxis(%arg0: tensor<1x16x8x8xf32>) -> (tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>) {
    %0 = VPU.Convert(%arg0) {dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 0>}, tilingStrategy = [1, 2, 1, 1], tiling_loop_index = 7 : i64} : tensor<1x16x8x8xf32> -> tensor<1x16x8x8xf16>
    %1 = VPU.Convert(%arg0) {dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 1>}, tilingStrategy = [1, 2, 1, 1], tiling_loop_index = 7 : i64} : tensor<1x16x8x8xf32> -> tensor<1x16x8x8xf16>
    return %0, %1 : tensor<1x16x8x8xf16>, tensor<1x16x8x8xf16>

    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 0>}{{.*}}tiling_loop_index = 7 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 2>}{{.*}}tiling_loop_index = 7 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 1>}{{.*}}tiling_loop_index = 7 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 4>}{{.*}}tiling_loop_index = 7 : i64
}

// -----

// Exactly 5 further tiles give each pre-tiled layer a distinct new loop ID.
// Re-tiling the same C axis must start at zero, not combine with the existing C index.
// CHECK-LABEL: @EqualThresholdFreshSameAxis
func.func @EqualThresholdFreshSameAxis(%arg0: tensor<1x20x10x12xf32>) -> (tensor<1x20x10x12xf16>, tensor<1x20x10x12xf16>) {
    %0 = VPU.Convert(%arg0) {dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 1>}, tilingStrategy = [1, 5, 1, 1], tiling_loop_index = 7 : i64} : tensor<1x20x10x12xf32> -> tensor<1x20x10x12xf16>
    %1 = VPU.Convert(%arg0) {dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 2>}, tilingStrategy = [1, 5, 1, 1], tiling_loop_index = 7 : i64} : tensor<1x20x10x12xf32> -> tensor<1x20x10x12xf16>
    return %0, %1 : tensor<1x20x10x12xf16>, tensor<1x20x10x12xf16>
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 0>}{{.*}}tiling_loop_index = 8 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 1>}{{.*}}tiling_loop_index = 8 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 2>}{{.*}}tiling_loop_index = 8 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 3>}{{.*}}tiling_loop_index = 8 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 4>}{{.*}}tiling_loop_index = 8 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 0>}{{.*}}tiling_loop_index = 9 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 1>}{{.*}}tiling_loop_index = 9 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 2>}{{.*}}tiling_loop_index = 9 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 3>}{{.*}}tiling_loop_index = 9 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 4>}{{.*}}tiling_loop_index = 9 : i64
}

// -----

// Neither strategy dimension reaches 5, but their product 2*3 does.
// Each pre-tiled layer gets a new loop ID and drops its existing C coordinate.
// CHECK-LABEL: @AboveThresholdProduct
func.func @AboveThresholdProduct(%arg0: tensor<1x16x10x12xf32>) -> (tensor<1x16x10x12xf16>, tensor<1x16x10x12xf16>) {
    %0 = VPU.Convert(%arg0) {dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 0>}, tilingStrategy = [1, 1, 2, 3], tiling_loop_index = 7 : i64} : tensor<1x16x10x12xf32> -> tensor<1x16x10x12xf16>
    %1 = VPU.Convert(%arg0) {dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 1>}, tilingStrategy = [1, 1, 2, 3], tiling_loop_index = 7 : i64} : tensor<1x16x10x12xf32> -> tensor<1x16x10x12xf16>
    return %0, %1 : tensor<1x16x10x12xf16>, tensor<1x16x10x12xf16>
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 2, 3>, indices = array<i64: 0, 0>}{{.*}}tiling_loop_index = 8 : i64
    // CHECK-COUNT-4: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 2, 3>, indices = array<i64: {{[01]}}, {{[012]}}>}{{.*}}tiling_loop_index = 8 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 2, 3>, indices = array<i64: 1, 2>}{{.*}}tiling_loop_index = 8 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 2, 3>, indices = array<i64: 0, 0>}{{.*}}tiling_loop_index = 9 : i64
    // CHECK-COUNT-4: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 2, 3>, indices = array<i64: {{[01]}}, {{[012]}}>}{{.*}}tiling_loop_index = 9 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 2, 3>, indices = array<i64: 1, 2>}{{.*}}tiling_loop_index = 9 : i64
}

// -----

// An absent strategy and an all-ones strategy preserve existing grouping and coordinates.
// CHECK-LABEL: @NoFurtherTiling
func.func @NoFurtherTiling(%arg0: tensor<1x16x10x12xf32>) -> (tensor<1x16x10x12xf16>, tensor<1x16x10x12xf16>) {
    %0 = VPU.Convert(%arg0) {dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 0>}, tiling_loop_index = 7 : i64} : tensor<1x16x10x12xf32> -> tensor<1x16x10x12xf16>
    %1 = VPU.Convert(%arg0) {dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 1>}, tilingStrategy = [1, 1, 1, 1], tiling_loop_index = 7 : i64} : tensor<1x16x10x12xf32> -> tensor<1x16x10x12xf16>
    return %0, %1 : tensor<1x16x10x12xf16>, tensor<1x16x10x12xf16>
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 0>}{{.*}}tiling_loop_index = 7 : i64
    // CHECK: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 1>}{{.*}}tiling_loop_index = 7 : i64
}

// -----

// Below-threshold strategies without an inherited index still allocate distinct groups.
// CHECK-LABEL: @BelowThresholdMissingIndex
func.func @BelowThresholdMissingIndex(%arg0: tensor<1x16x10x12xf32>) -> (tensor<1x16x10x12xf16>, tensor<1x16x10x12xf16>) {
    %0 = VPU.Convert(%arg0) {dstElemType = f16, tilingStrategy = [1, 1, 2, 2]} : tensor<1x16x10x12xf32> -> tensor<1x16x10x12xf16>
    %1 = VPU.Convert(%arg0) {dstElemType = f16, tilingStrategy = [1, 1, 2, 2]} : tensor<1x16x10x12xf32> -> tensor<1x16x10x12xf16>
    return %0, %1 : tensor<1x16x10x12xf16>, tensor<1x16x10x12xf16>
    // CHECK-COUNT-4: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 2, 3>, indices = array<i64: {{[01]}}, {{[01]}}>}{{.*}}tiling_loop_index = 0 : i64
    // CHECK-COUNT-4: VPU.Convert{{.*}}loop_tile_coord = {axes = array<i64: 2, 3>, indices = array<i64: {{[01]}}, {{[01]}}>}{{.*}}tiling_loop_index = 1 : i64
}

// -----

// VF operations without a tiling strategy keep coordinates and VF loop/tile IDs.
// CHECK-LABEL: @NoFurtherTilingVF
func.func @NoFurtherTilingVF(%arg0: tensor<1x16x10x12xf32>) -> tensor<1x16x10x12xf16> {
    %0 = VPU.Convert(%arg0) {dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 2>}, vf_loop_index = 3 : i64, vf_loop_tile_index = 2 : i64} : tensor<1x16x10x12xf32> -> tensor<1x16x10x12xf16>
    return %0 : tensor<1x16x10x12xf16>
    // CHECK: VPU.Convert{{.*}}{dstElemType = f16, loop_tile_coord = {axes = array<i64: 1>, indices = array<i64: 2>}, vf_loop_index = 3 : i64, vf_loop_tile_index = 2 : i64}
}
