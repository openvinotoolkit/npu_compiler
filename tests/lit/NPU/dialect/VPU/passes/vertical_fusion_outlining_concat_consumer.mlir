//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW" --vertical-fusion-outlining="vf-outlining-tile-threshold=1 vf-outlining-instance-threshold=1" %s | FileCheck %s --implicit-check-not="VPU.Concat" --implicit-check-not="func.func nested" --implicit-check-not="call @main_vf"
// REQUIRES: platform-NPU3720 || platform-NPU4000 || platform-NPU5010 || platform-NPU6010

// Outline the concat and both reshapes with the only VF that consumes the cache.
// Keep the unrelated VF in a separate function. Return the token reshape from the consumer function
// so the token remains a network output without passing the full cache between functions.
!old = tensor<1x40x128x1151xf16>
!token = tensor<1x5120x1x1xf16>
!small = tensor<1x40x128x1xf16>
!cache = tensor<1x40x128x1152xf16>
!view = tensor<40x128x1152x1xf16>
module @ConsumerPlacement {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
      DataInfo "old" : !old
      DataInfo "token" : !token
    }
    outputsInfo : {
      DataInfo "token" : !small
      DataInfo "other" : !token
      DataInfo "result" : !view
    }
  func.func @main(%old: !old, %token: !token) -> (!small, !token, !view) {
    %small = VPU.Reshape(%token) {shape_value = [1, 40, 128, 1]} : !token -> !small
    %cache = VPU.Concat(%old, %small) {static_offsets = [[0, 0, 0, 0], [0, 0, 0, 1151]]} : !old, !small -> !cache
    %other = VPU.VerticalFusion (%token as %arg: !token) attributes {tilingStrategy = [1, 2, 1, 1]} -> !token {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !token -> !token
      VPU.Yield %r
    }
    %view = VPU.Reshape(%cache) {shape_value = [40, 128, 1152, 1]} : !cache -> !view
    %result = VPU.VerticalFusion (%view as %arg: !view) attributes {tilingStrategy = [2, 1, 1, 1]} -> !view {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !view -> !view
      VPU.Yield %r
    }
    return %small, %other, %result : !small, !token, !view
  }
}
// CHECK-LABEL: module @ConsumerPlacement
// CHECK: func.func nested @main_vf1(
// CHECK-NOT: VPU.Concat
// CHECK: VPU.VerticalFusion
// CHECK: return
// CHECK: func.func nested @main_vf2(
// CHECK-SAME: tensor<1x40x128x1151xf16>
// CHECK-SAME: tensor<1x5120x1x1xf16>
// CHECK: [[SMALL:%.+]] = VPU.Reshape
// CHECK: [[CACHE:%.+]] = VPU.Concat({{.*}}, [[SMALL]])
// CHECK: [[VIEW:%.+]] = VPU.Reshape([[CACHE]])
// CHECK: [[VF:%.+]] = VPU.VerticalFusion ([[VIEW]] as
// CHECK: return [[SMALL]], [[VF]]
// CHECK-NOT: func.func nested
// CHECK: func.func @main(
// CHECK: [[OTHER:%.+]] = call @main_vf1
// CHECK-NEXT: [[RESULT:%.+]]:2 = call @main_vf2
// CHECK-NEXT: return [[RESULT]]#0, [[OTHER]], [[RESULT]]#1

// -----

// Keep the concat in a separate helper because the full cache is also a network output.
// Return the helper result directly and pass the same result to the VF consumer.
!half = tensor<1x16x4x4xf16>
!full = tensor<1x32x4x4xf16>
module @ReturnedCache {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !half }
    outputsInfo : {
      DataInfo "cache" : !full
      DataInfo "result" : !full
    }
  func.func @main(%input: !half) -> (!full, !full) {
    %cache = VPU.Concat(%input, %input) {static_offsets = [[0, 0, 0, 0], [0, 16, 0, 0]]} : !half, !half -> !full
    %result = VPU.VerticalFusion (%cache as %arg: !full) attributes {tilingStrategy = [1, 1, 2, 1]} -> !full {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !full -> !full
      VPU.Yield %r
    }
    return %cache, %result : !full, !full
  }
}
// CHECK-LABEL: module @ReturnedCache
// CHECK: func.func nested @main_vf1
// CHECK: [[CACHE:%.+]] = VPU.Concat
// CHECK-NEXT: return [[CACHE]]
// CHECK: func.func nested @main_vf2
// CHECK-NOT: VPU.Concat
// CHECK: VPU.VerticalFusion
// CHECK: func.func @main
// CHECK: [[CACHECALL:%.+]] = call @main_vf1
// CHECK-NEXT: [[CONSUMER:%.+]] = call @main_vf2([[CACHECALL]])
// CHECK-NEXT: return [[CACHECALL]], [[CONSUMER]]

// -----

// Keep the concat in one helper because two different VFs consume the cache.
// Pass the same helper result to both VF functions; do not duplicate the concat or merge the VFs.
!half = tensor<1x16x4x4xf16>
!full = tensor<1x32x4x4xf16>
module @MultipleConsumers {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !half }
    outputsInfo : {
      DataInfo "first" : !full
      DataInfo "second" : !full
    }
  func.func @main(%input: !half) -> (!full, !full) {
    %cache = VPU.Concat(%input, %input) {static_offsets = [[0, 0, 0, 0], [0, 16, 0, 0]]} : !half, !half -> !full
    %first = VPU.VerticalFusion (%cache as %arg: !full) attributes {tilingStrategy = [1, 1, 2, 1]} -> !full {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !full -> !full
      VPU.Yield %r
    }
    %second = VPU.VerticalFusion (%cache as %arg: !full) attributes {tilingStrategy = [1, 1, 2, 1]} -> !full {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !full -> !full
      VPU.Yield %r
    }
    return %first, %second : !full, !full
  }
}
// CHECK-LABEL: module @MultipleConsumers
// CHECK: func.func nested @main_vf1
// CHECK: [[CACHE:%.+]] = VPU.Concat
// CHECK-NEXT: return [[CACHE]]
// CHECK: func.func nested @main_vf2
// CHECK-NOT: VPU.Concat
// CHECK: VPU.VerticalFusion
// CHECK: func.func nested @main_vf3
// CHECK-NOT: VPU.Concat
// CHECK: VPU.VerticalFusion
// CHECK: func.func @main
// CHECK: [[CACHECALL:%.+]] = call @main_vf1
// CHECK-NEXT: [[FIRST:%.+]] = call @main_vf2([[CACHECALL]])
// CHECK-NEXT: [[SECOND:%.+]] = call @main_vf3([[CACHECALL]])
// CHECK-NEXT: return [[FIRST]], [[SECOND]]

// -----

// Keep the reshape and concat in a helper called before both VF functions.
// The reshape feeds two compute consumers, so it is not duplicated and stays shared.
!token = tensor<1x64x1x1xf16>
!half = tensor<1x16x4x1xf16>
!full = tensor<1x32x4x1xf16>
module @EarlierTokenConsumer {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !token }
    outputsInfo : {
      DataInfo "first" : !half
      DataInfo "second" : !full
    }
  func.func @main(%input: !token) -> (!half, !full) {
    %small = VPU.Reshape(%input) {shape_value = [1, 16, 4, 1]} : !token -> !half
    %cache = VPU.Concat(%small, %small) {static_offsets = [[0, 0, 0, 0], [0, 16, 0, 0]]} : !half, !half -> !full
    %first = VPU.VerticalFusion (%small as %arg: !half) attributes {tilingStrategy = [1, 1, 2, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !half -> !half
      VPU.Yield %r
    }
    %second = VPU.VerticalFusion (%cache as %arg: !full) attributes {tilingStrategy = [1, 1, 2, 1]} -> !full {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !full -> !full
      VPU.Yield %r
    }
    return %first, %second : !half, !full
  }
}
// CHECK-LABEL: module @EarlierTokenConsumer
// CHECK: func.func nested @main_vf1
// CHECK: [[SMALL:%.+]] = VPU.Reshape
// CHECK: [[CACHE:%.+]] = VPU.Concat([[SMALL]], [[SMALL]])
// CHECK-NEXT: return [[SMALL]], [[CACHE]]
// CHECK: func.func nested @main_vf2
// CHECK: VPU.VerticalFusion
// CHECK: func.func nested @main_vf3
// CHECK-NOT: VPU.Concat
// CHECK: VPU.VerticalFusion
// CHECK: func.func @main
// CHECK: [[HELPER:%.+]]:2 = call @main_vf1
// CHECK-NEXT: [[FIRST:%.+]] = call @main_vf2([[HELPER]]#0)
// CHECK-NEXT: [[SECOND:%.+]] = call @main_vf3([[HELPER]]#1)
// CHECK-NEXT: return [[FIRST]], [[SECOND]]

// -----

// Outline the concat and its input/output casts and reshapes with the cache-consuming VF.
// Keep the token-producing VF and unrelated VF in separate functions. Only the new token, not the
// full concat result, passes between functions. Preserve all three network outputs in their original order.
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NCDHW = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
module @CacheConcatConsumer {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
      DataInfo "cache" : tensor<1x40x128x1151xf16>
      DataInfo "token" : tensor<1x5120x1x1xf16>
      DataInfo "other" : tensor<1x16x8x1xf16>
    }
    outputsInfo : {
      DataInfo "result" : tensor<40x128x1152x1x1xf16>
      DataInfo "new_token" : tensor<1x40x128x1xf16>
      DataInfo "other_result" : tensor<1x16x8x1xf16>
    }
  func.func @main(%cache: tensor<1x40x128x1151xf16>, %token: tensor<1x5120x1x1xf16, {order = #NHWC}>, %other: tensor<1x16x8x1xf16>) -> (tensor<40x128x1152x1x1xf16>, tensor<1x40x128x1xf16>, tensor<1x16x8x1xf16>) {
    %new = VPU.VerticalFusion (%token as %input: tensor<1x5120x1x1xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 2, 1, 1]} -> tensor<1x5120x1x1xf16, {order = #NHWC}> {
      %value = VPU.SoftMax(%input) {axisInd = 1 : i64} : tensor<1x5120x1x1xf16, {order = #NHWC}> -> tensor<1x5120x1x1xf16, {order = #NHWC}>
      VPU.Yield %value
    }
    %cast = VPU.PermuteCast(%new) {dst_order = #NCHW, mem_perm = #NCHW} : tensor<1x5120x1x1xf16, {order = #NHWC}> -> tensor<1x1x1x5120xf16>
    %view = VPU.Reshape(%cast) {shape_value = [1, 40, 128, 1]} : tensor<1x1x1x5120xf16> -> tensor<1x40x128x1xf16>
    %concat = VPU.Concat(%cache, %view) {static_offsets = [[0, 0, 0, 0], [0, 0, 0, 1151]]} : tensor<1x40x128x1151xf16>, tensor<1x40x128x1xf16> -> tensor<1x40x128x1152xf16>
    %unrelated = VPU.VerticalFusion (%other as %input: tensor<1x16x8x1xf16>) attributes {tilingStrategy = [1, 1, 2, 1]} -> tensor<1x16x8x1xf16> {
      %value = VPU.SoftMax(%input) {axisInd = 1 : i64} : tensor<1x16x8x1xf16> -> tensor<1x16x8x1xf16>
      VPU.Yield %value
    }
    %reshape = VPU.Reshape(%concat) {shape_value = [40, 128, 1152, 1, 1]} : tensor<1x40x128x1152xf16> -> tensor<40x128x1152x1x1xf16>
    %permuted = VPU.PermuteCast(%reshape) {dst_order = #NCDHW, mem_perm = #NCDHW} : tensor<40x128x1152x1x1xf16> -> tensor<40x128x1152x1x1xf16>
    %result = VPU.VerticalFusion (%permuted as %input: tensor<40x128x1152x1x1xf16>) attributes {tilingStrategy = [4, 1, 1, 1, 1]} -> tensor<40x128x1152x1x1xf16> {
      %value = VPU.SoftMax(%input) {axisInd = 2 : i64} : tensor<40x128x1152x1x1xf16> -> tensor<40x128x1152x1x1xf16>
      VPU.Yield %value
    }
    return %result, %view, %unrelated : tensor<40x128x1152x1x1xf16>, tensor<1x40x128x1xf16>, tensor<1x16x8x1xf16>
  }
}

// CHECK-LABEL: module @CacheConcatConsumer
// CHECK-LABEL: func.func nested @main_vf1(
// CHECK-NOT: VPU.Concat
// CHECK: VPU.VerticalFusion
// CHECK-NOT: VPU.Concat
// CHECK-LABEL: func.func nested @main_vf2(
// CHECK-SAME: tensor<1x16x8x1xf16>
// CHECK-NOT: VPU.Concat
// CHECK: VPU.VerticalFusion
// CHECK-NOT: VPU.Concat
// CHECK-LABEL: func.func nested @main_vf3(
// CHECK-SAME: [[CACHE:%[^:]+]]: tensor<1x40x128x1151xf16>, [[TOKEN:%[^:]+]]: tensor<1x5120x1x1xf16, {order = #NHWC}>
// CHECK: [[CAST:%.+]] = VPU.PermuteCast([[TOKEN]])
// CHECK: [[VIEW:%.+]] = VPU.Reshape([[CAST]])
// CHECK: [[CONCAT:%.+]] = VPU.Concat([[CACHE]], [[VIEW]])
// CHECK: [[RESHAPE:%.+]] = VPU.Reshape([[CONCAT]])
// CHECK: [[PERMUTED:%.+]] = VPU.PermuteCast([[RESHAPE]])
// CHECK: [[RESULT:%.+]] = VPU.VerticalFusion ([[PERMUTED]] as
// CHECK: return [[VIEW]], [[RESULT]] : tensor<1x40x128x1xf16>, tensor<40x128x1152x1x1xf16>
// CHECK-LABEL: func.func @main(
// CHECK: [[NEW:%.+]] = call @main_vf1(
// CHECK-NEXT: [[OTHER:%.+]] = call @main_vf2(
// CHECK-NEXT: [[CONSUMER:%.+]]:2 = call @main_vf3({{%.+}}, [[NEW]])
// CHECK-NEXT: return [[CONSUMER]]#1, [[CONSUMER]]#0, [[OTHER]]
// CHECK-NOT: call @main_vf4

// -----

// Keep each concat and its output reshape in a separate helper because the two concats share inputs.
// Each VF receives its own helper result; having one VF consumer per concat must not trigger placement.
!old = tensor<1x2x4x7xf16>
!token = tensor<1x2x4x1xf16>
!cache = tensor<1x2x4x8xf16>
!view = tensor<1x8x2x4xf16>
module @ParallelConcatHelpers {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
      DataInfo "old" : !old
      DataInfo "token" : !token
    }
    outputsInfo : {
      DataInfo "first" : !view
      DataInfo "second" : !view
    }
  func.func @main(%old: !old, %token: !token) -> (!view, !view) {
    %first_cache = VPU.Concat(%old, %token) {static_offsets = [[0, 0, 0, 0], [0, 0, 0, 7]]} : !old, !token -> !cache
    %first_view = VPU.Reshape(%first_cache) {shape_value = [1, 8, 2, 4]} : !cache -> !view
    %first = VPU.VerticalFusion (%first_view as %input: !view) attributes {tilingStrategy = [1, 1, 2, 1]} -> !view {
      %value = VPU.SoftMax(%input) {axisInd = 1 : i64} : !view -> !view
      VPU.Yield %value
    }
    %second_cache = VPU.Concat(%old, %token) {static_offsets = [[0, 0, 0, 0], [0, 0, 0, 7]]} : !old, !token -> !cache
    %second_view = VPU.Reshape(%second_cache) {shape_value = [1, 8, 2, 4]} : !cache -> !view
    %second = VPU.VerticalFusion (%second_view as %input: !view) attributes {tilingStrategy = [1, 1, 2, 1]} -> !view {
      %value = VPU.SoftMax(%input) {axisInd = 1 : i64} : !view -> !view
      VPU.Yield %value
    }
    return %first, %second : !view, !view
  }
}
// CHECK-LABEL: module @ParallelConcatHelpers
// CHECK: func.func nested @main_vf1(
// CHECK: [[FIRST_CACHE:%.+]] = VPU.Concat
// CHECK-NEXT: [[FIRST_VIEW:%.+]] = VPU.Reshape([[FIRST_CACHE]])
// CHECK-NEXT: return [[FIRST_VIEW]]
// CHECK: func.func nested @main_vf2(
// CHECK-NOT: VPU.Concat
// CHECK: [[FIRST_VF:%.+]] = VPU.VerticalFusion
// CHECK: return [[FIRST_VF]]
// CHECK-NEXT: }
// CHECK-NEXT: func.func nested @main_vf3(
// CHECK: [[SECOND_CACHE:%.+]] = VPU.Concat
// CHECK-NEXT: [[SECOND_VIEW:%.+]] = VPU.Reshape([[SECOND_CACHE]])
// CHECK-NEXT: return [[SECOND_VIEW]]
// CHECK: func.func nested @main_vf4(
// CHECK-NOT: VPU.Concat
// CHECK: [[SECOND_VF:%.+]] = VPU.VerticalFusion
// CHECK: return [[SECOND_VF]]
// CHECK-NEXT: }
// CHECK-NEXT: func.func @main([[OLD:%[^:]+]]: tensor<1x2x4x7xf16>, [[TOKEN:%[^:]+]]: tensor<1x2x4x1xf16>)
// CHECK-NEXT: [[FIRST_HELPER:%.+]] = call @main_vf1([[OLD]], [[TOKEN]])
// CHECK-NEXT: [[FIRST:%.+]] = call @main_vf2([[FIRST_HELPER]])
// CHECK-NEXT: [[SECOND_HELPER:%.+]] = call @main_vf3([[OLD]], [[TOKEN]])
// CHECK-NEXT: [[SECOND:%.+]] = call @main_vf4([[SECOND_HELPER]])
// CHECK-NEXT: return [[FIRST]], [[SECOND]]
