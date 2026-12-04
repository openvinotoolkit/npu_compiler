// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW weights-table-reuse-mode=VF_ENABLED" --vertical-fusion-outlining="vf-outlining-tile-threshold=10 vf-outlining-instance-threshold=1" %s | FileCheck %s
// REQUIRES: platform-NPU3720 || platform-NPU4000 || platform-NPU5010 || platform-NPU6010

// The full source already crosses the boundary. Moving the slice must not charge it twice.
!full = tensor<1x16x32x4xf16>
!half = tensor<1x8x32x4xf16>
module @UniqueSliceConsumer {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !full }
    outputsInfo : { DataInfo "full" : !full DataInfo "result" : !half }
  func.func @main(%input: !full) -> (!full, !half) {
    %full = VPU.SoftMax(%input) {axisInd = 1 : i64} : !full -> !full
    %slice = VPU.Slice %full [0, 0, 0, 0] [1, 8, 32, 4] : !full to !half
    %result = VPU.VerticalFusion (%slice as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !half -> !half
      VPU.Yield %r
    }
    return %full, %result : !full, !half
  }
}
// CHECK-LABEL: module @UniqueSliceConsumer
// CHECK: func.func nested @main_vf1
// CHECK: [[FULL:%.+]] = VPU.SoftMax
// CHECK-NEXT: return [[FULL]]
// CHECK: func.func nested @main_vf2
// CHECK-SAME: attributes {pure_vertical_fusion_region}
// CHECK: [[SLICE:%.+]] = VPU.Slice
// CHECK-NEXT: [[VF:%.+]] = VPU.VerticalFusion ([[SLICE]] as
// CHECK: return [[VF]]
// CHECK-NOT: func.func nested
// CHECK: func.func @main
// CHECK: [[SOURCE:%.+]] = call @main_vf1
// CHECK-NEXT: [[RESULT:%.+]] = call @main_vf2([[SOURCE]])
// CHECK-NEXT: return [[SOURCE]], [[RESULT]]

// -----

// Repeated operands count as one consumer instance, not as multiple users to reject.
!full = tensor<1x16x32x4xf16>
!half = tensor<1x8x32x4xf16>
module @MultipleSliceUsesInOneInstance {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !full }
    outputsInfo : { DataInfo "full" : !full DataInfo "result" : !half }
  func.func @main(%input: !full) -> (!full, !half) {
    %full = VPU.SoftMax(%input) {axisInd = 1 : i64} : !full -> !full
    %slice = VPU.Slice %full [0, 0, 0, 0] [1, 8, 32, 4] : !full to !half
    %result = VPU.VerticalFusion (%slice as %a: !half, %slice as %b: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.Add(%a, %b) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : !half, !half -> !half
      VPU.Yield %r
    }
    return %full, %result : !full, !half
  }
}
// CHECK-LABEL: module @MultipleSliceUsesInOneInstance
// CHECK: func.func nested @main_vf1
// CHECK: [[FULL:%.+]] = VPU.SoftMax
// CHECK-NEXT: return [[FULL]]
// CHECK: func.func nested @main_vf2
// CHECK: [[SLICE:%.+]] = VPU.Slice
// CHECK-NEXT: VPU.VerticalFusion ([[SLICE]] as {{[^,]+}}, [[SLICE]] as
// CHECK: func.func @main

// -----

// Both metadata-only output branches must move with the slice.
!full = tensor<1x16x32x4xf16>
!half = tensor<1x8x32x4xf16>
!view = tensor<1x8x16x8xf16>
module @SliceOutputViewChain {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !full }
    outputsInfo : { DataInfo "full" : !full DataInfo "result" : !view }
  func.func @main(%input: !full) -> (!full, !view) {
    %full = VPU.SoftMax(%input) {axisInd = 1 : i64} : !full -> !full
    %slice = VPU.Slice %full [0, 0, 0, 0] [1, 8, 32, 4] : !full to !half
    %view = VPU.ShapeCast {shape = [1, 8, 16, 8]} inputs(%slice : !half) -> !view
    %other = VPU.Reshape(%slice) {shape_value = [1, 8, 16, 8]} : !half -> !view
    %result = VPU.VerticalFusion (%view as %a: !view, %other as %b: !view) attributes {tilingStrategy = [1, 1, 16, 1]} -> !view {
      %r = VPU.Add(%a, %b) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : !view, !view -> !view
      VPU.Yield %r
    }
    return %full, %result : !full, !view
  }
}
// CHECK-LABEL: module @SliceOutputViewChain
// CHECK: func.func nested @main_vf1
// CHECK: [[FULL:%.+]] = VPU.SoftMax
// CHECK-NEXT: return [[FULL]]
// CHECK: func.func nested @main_vf2
// CHECK: [[SLICE:%.+]] = VPU.Slice
// CHECK-NEXT: [[VIEW:%.+]] = VPU.ShapeCast {{.*}} inputs([[SLICE]]
// CHECK-NEXT: [[OTHER:%.+]] = VPU.Reshape([[SLICE]])
// CHECK-NEXT: VPU.VerticalFusion ([[VIEW]] as
// CHECK: func.func @main

// -----

// Removing a view/slice-only helper must preserve outlining eligibility and leave no empty function.
!input = tensor<1x32x8x8xf16>
!reshaped = tensor<1x16x16x8xf16>
!full = tensor<1x16x32x4xf16>
!half = tensor<1x8x32x4xf16>
module @SliceInputViewChain {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !input }
    outputsInfo : { DataInfo "result" : !half }
  func.func @main(%input: !input) -> !half {
    %reshape = VPU.Reshape(%input) {shape_value = [1, 16, 16, 8]} : !input -> !reshaped
    %view = VPU.ShapeCast {shape = [1, 16, 32, 4]} inputs(%reshape : !reshaped) -> !full
    %first = VPU.Slice %view [0, 0, 0, 0] [1, 8, 32, 4] : !full to !half
    %second = VPU.Slice %view [0, 8, 0, 0] [1, 8, 32, 4] : !full to !half
    %result = VPU.VerticalFusion (%first as %a: !half, %second as %b: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.Add(%a, %b) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : !half, !half -> !half
      VPU.Yield %r
    }
    return %result : !half
  }
}
// CHECK-LABEL: module @SliceInputViewChain
// CHECK: func.func nested @main_vf1
// CHECK: [[RESHAPE:%.+]] = VPU.Reshape
// CHECK-NEXT: [[VIEW:%.+]] = VPU.ShapeCast {{.*}} inputs([[RESHAPE]]
// CHECK-NEXT: [[FIRST:%.+]] = VPU.Slice [[VIEW]]
// CHECK-NEXT: [[SECOND:%.+]] = VPU.Slice [[VIEW]]
// CHECK-NEXT: [[VF:%.+]] = VPU.VerticalFusion ([[FIRST]] as {{[^,]+}}, [[SECOND]] as
// CHECK: return [[VF]]
// CHECK: func.func @main
// CHECK: [[SOURCE:%.+]] = call @main_vf1
// CHECK: return [[SOURCE]]

// -----

// Assess both slices together: each is half the source, and their VF functions must stay separate.
!full = tensor<1x16x32x4xf16>
!half = tensor<1x8x32x4xf16>
module @SharedSourceBySeparateConsumers {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !full }
    outputsInfo : { DataInfo "first" : !half DataInfo "second" : !half }
  func.func @main(%input: !full) -> (!half, !half) {
    %full = VPU.SoftMax(%input) {axisInd = 1 : i64} : !full -> !full
    %a = VPU.Slice %full [0, 0, 0, 0] [1, 8, 32, 4] : !full to !half
    %b = VPU.Slice %full [0, 8, 0, 0] [1, 8, 32, 4] : !full to !half
    %first = VPU.VerticalFusion (%a as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !half -> !half
      VPU.Yield %r
    }
    %second = VPU.VerticalFusion (%b as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !half -> !half
      VPU.Yield %r
    }
    return %first, %second : !half, !half
  }
}
// CHECK-LABEL: module @SharedSourceBySeparateConsumers
// CHECK: func.func nested @main_vf1
// CHECK: [[FULL:%.+]] = VPU.SoftMax
// CHECK-NEXT: return [[FULL]]
// CHECK: func.func nested @main_vf2
// CHECK-SAME: attributes {pure_vertical_fusion_region}
// CHECK: VPU.Slice {{.*}} [0, 0, 0, 0] [1, 8, 32, 4]
// CHECK-NEXT: [[VF:%.+]] = VPU.VerticalFusion
// CHECK: return [[VF]]
// CHECK: func.func nested @main_vf3
// CHECK-SAME: attributes {pure_vertical_fusion_region}
// CHECK: VPU.Slice {{.*}} [0, 8, 0, 0] [1, 8, 32, 4]
// CHECK-NEXT: [[VF:%.+]] = VPU.VerticalFusion
// CHECK: return [[VF]]
// CHECK-NOT: func.func nested
// CHECK: func.func @main
// CHECK: [[SOURCE:%.+]] = call @main_vf1
// CHECK-NEXT: [[FIRST:%.+]] = call @main_vf2([[SOURCE]])
// CHECK-NEXT: [[SECOND:%.+]] = call @main_vf3([[SOURCE]])
// CHECK-NEXT: return [[FIRST]], [[SECOND]]

// -----

// An argument view shared by Slices for separate instances is duplicated into each consumer function.
// Returning the view or the Slices from a helper would force DDR2DDR copies of the network input.
!input = tensor<1x16x16x8xf16>
!full = tensor<1x16x32x4xf16>
!half = tensor<1x8x32x4xf16>
module @SharedArgumentViewBySeparateConsumers {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !input }
    outputsInfo : { DataInfo "first" : !half DataInfo "second" : !half }
  func.func @main(%input: !input) -> (!half, !half) {
    %view = VPU.ShapeCast {shape = [1, 16, 32, 4]} inputs(%input : !input) -> !full
    %a = VPU.Slice %view [0, 0, 0, 0] [1, 8, 32, 4] : !full to !half
    %b = VPU.Slice %view [0, 8, 0, 0] [1, 8, 32, 4] : !full to !half
    %first = VPU.VerticalFusion (%a as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !half -> !half
      VPU.Yield %r
    }
    %second = VPU.VerticalFusion (%b as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !half -> !half
      VPU.Yield %r
    }
    return %first, %second : !half, !half
  }
}
// CHECK-LABEL: module @SharedArgumentViewBySeparateConsumers
// CHECK: func.func nested @main_vf1
// CHECK: [[VIEW:%.+]] = VPU.ShapeCast
// CHECK-NEXT: [[FIRST:%.+]] = VPU.Slice [[VIEW]] [0, 0, 0, 0] [1, 8, 32, 4]
// CHECK-NEXT: [[VF:%.+]] = VPU.VerticalFusion ([[FIRST]] as
// CHECK: return [[VF]]
// CHECK: func.func nested @main_vf2
// CHECK: [[VIEW:%.+]] = VPU.ShapeCast
// CHECK-NEXT: [[SECOND:%.+]] = VPU.Slice [[VIEW]] [0, 8, 0, 0] [1, 8, 32, 4]
// CHECK-NEXT: [[VF:%.+]] = VPU.VerticalFusion ([[SECOND]] as
// CHECK: return [[VF]]
// CHECK-NOT: func.func nested
// CHECK: func.func @main([[INPUT:%.+]]: tensor
// CHECK: [[FIRST:%.+]] = call @main_vf1([[INPUT]])
// CHECK-NEXT: [[SECOND:%.+]] = call @main_vf2([[INPUT]])
// CHECK-NEXT: return [[FIRST]], [[SECOND]]

// -----

// Quantized weights passed as a network input: the whole view chain is duplicated into each VF function.
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!qElemType = !quant.uniform<i4:f16, 1.000000e+00>
!raw = tensor<64x16xsi4>
!full = tensor<64x16x1x1x!qElemType, {order = #NHWC}>
!half = tensor<32x16x1x1x!qElemType, {order = #NHWC}>
!output = tensor<32x16x1x1xf16, {order = #NHWC}>
module @SharedArgumentWeightsViewChain {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "weights" : !raw }
    outputsInfo : { DataInfo "first" : !output DataInfo "second" : !output }
  func.func @main(%weights: !raw) -> (!output, !output) {
    %cast = VPU.QuantizeCast(%weights) {dstElemType = !qElemType} : !raw -> tensor<64x16x!qElemType>
    %reshape = VPU.AffineReshape(%cast) {dim_mapping = [[0], [1, 2, 3]], shape_value = [64, 16, 1, 1]} : tensor<64x16x!qElemType> -> tensor<64x16x1x1x!qElemType>
    %permute = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<64x16x1x1x!qElemType> -> !full
    %w0 = VPU.Slice %permute [0, 0, 0, 0] [32, 16, 1, 1] : !full to !half
    %w1 = VPU.Slice %permute [32, 0, 0, 0] [32, 16, 1, 1] : !full to !half
    %first = VPU.VerticalFusion (%w0 as %arg: !half) attributes {tilingStrategy = [16, 1, 1, 1]} -> !output {
      %r = VPU.Dequantize(%arg) {dstElemType = f16} : !half -> !output
      VPU.Yield %r
    }
    %second = VPU.VerticalFusion (%w1 as %arg: !half) attributes {tilingStrategy = [16, 1, 1, 1]} -> !output {
      %r = VPU.Dequantize(%arg) {dstElemType = f16} : !half -> !output
      VPU.Yield %r
    }
    return %first, %second : !output, !output
  }
}
// CHECK-LABEL: module @SharedArgumentWeightsViewChain
// CHECK: func.func nested @main_vf1
// CHECK: VPU.QuantizeCast
// CHECK-NEXT: VPU.AffineReshape
// CHECK-NEXT: [[PERMUTE:%.+]] = VPU.PermuteCast
// CHECK-NEXT: [[W0:%.+]] = VPU.Slice [[PERMUTE]] [0, 0, 0, 0] [32, 16, 1, 1]
// CHECK-NEXT: [[VF:%.+]] = VPU.VerticalFusion ([[W0]] as
// CHECK: return [[VF]] :
// CHECK: func.func nested @main_vf2
// CHECK: VPU.QuantizeCast
// CHECK-NEXT: VPU.AffineReshape
// CHECK-NEXT: [[PERMUTE:%.+]] = VPU.PermuteCast
// CHECK-NEXT: [[W1:%.+]] = VPU.Slice [[PERMUTE]] [32, 0, 0, 0] [32, 16, 1, 1]
// CHECK-NEXT: [[VF:%.+]] = VPU.VerticalFusion ([[W1]] as
// CHECK: return [[VF]] :
// CHECK-NOT: func.func nested
// CHECK: func.func @main([[WEIGHTS:%.+]]: tensor<64x16xsi4>)
// CHECK: [[FIRST:%.+]] = call @main_vf1([[WEIGHTS]])
// CHECK-NEXT: [[SECOND:%.+]] = call @main_vf2([[WEIGHTS]])
// CHECK-NEXT: return [[FIRST]], [[SECOND]]

// -----

// An argument view slice read by several VF consumers must not be duplicated: each outlined function
// would reload the same slice data from DDR. Keep each shared slice with its consumers via instance merging.
!input = tensor<1x16x16x8xf16>
!full = tensor<1x16x32x4xf16>
!half = tensor<1x8x32x4xf16>
module @ArgumentViewSliceSharedByMultipleConsumers {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !input }
    outputsInfo : {
      DataInfo "first" : !half DataInfo "second" : !half
      DataInfo "third" : !half DataInfo "fourth" : !half
    }
  func.func @main(%input: !input) -> (!half, !half, !half, !half) {
    %view = VPU.ShapeCast {shape = [1, 16, 32, 4]} inputs(%input : !input) -> !full
    %a = VPU.Slice %view [0, 0, 0, 0] [1, 8, 32, 4] : !full to !half
    %b = VPU.Slice %view [0, 8, 0, 0] [1, 8, 32, 4] : !full to !half
    %first = VPU.VerticalFusion (%a as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !half -> !half
      VPU.Yield %r
    }
    %second = VPU.VerticalFusion (%a as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 2 : i64} : !half -> !half
      VPU.Yield %r
    }
    %third = VPU.VerticalFusion (%b as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !half -> !half
      VPU.Yield %r
    }
    %fourth = VPU.VerticalFusion (%b as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 2 : i64} : !half -> !half
      VPU.Yield %r
    }
    return %first, %second, %third, %fourth : !half, !half, !half, !half
  }
}
// CHECK-LABEL: module @ArgumentViewSliceSharedByMultipleConsumers
// CHECK: func.func nested @main_vf1
// CHECK: [[VIEW:%.+]] = VPU.ShapeCast
// CHECK-NEXT: return [[VIEW]]
// CHECK: func.func nested @main_vf2
// CHECK: [[A:%.+]] = VPU.Slice {{[^ ]+}} [0, 0, 0, 0] [1, 8, 32, 4]
// CHECK: VPU.VerticalFusion ([[A]] as
// CHECK: VPU.VerticalFusion ([[A]] as
// CHECK: func.func nested @main_vf3
// CHECK: [[B:%.+]] = VPU.Slice {{[^ ]+}} [0, 8, 0, 0] [1, 8, 32, 4]
// CHECK: VPU.VerticalFusion ([[B]] as
// CHECK: VPU.VerticalFusion ([[B]] as
// CHECK-NOT: func.func nested
// CHECK: func.func @main([[INPUT:%.+]]: tensor<1x16x16x8xf16>)
// CHECK: [[VIEWCALL:%.+]] = call @main_vf1([[INPUT]])
// CHECK-NEXT: [[FIRSTGROUP:%.+]]:2 = call @main_vf2([[VIEWCALL]])
// CHECK-NEXT: [[SECONDGROUP:%.+]]:2 = call @main_vf3([[VIEWCALL]])
// CHECK-NEXT: return [[FIRSTGROUP]]#0, [[FIRSTGROUP]]#1, [[SECONDGROUP]]#0, [[SECONDGROUP]]#1

// -----

!full = tensor<1x16x32x4xf16>
!half = tensor<1x8x32x4xf16>
module @OneSliceTwoUsersInstances {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !full }
    outputsInfo : { DataInfo "first" : !half DataInfo "second" : !half }
  func.func @main(%input: !full) -> (!half, !half) {
    %full = VPU.SoftMax(%input) {axisInd = 1 : i64} : !full -> !full
    %slice = VPU.Slice %full [0, 0, 0, 0] [1, 8, 32, 4] : !full to !half
    %first = VPU.VerticalFusion (%slice as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !half -> !half
      VPU.Yield %r
    }
    %second = VPU.VerticalFusion (%slice as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !half -> !half
      VPU.Yield %r
    }
    return %first, %second : !half, !half
  }
}
// CHECK-LABEL: module @OneSliceTwoUsersInstances
// CHECK: func.func nested @main_vf1
// CHECK: VPU.SoftMax
// CHECK-NEXT: [[SLICE:%.+]] = VPU.Slice
// CHECK-NEXT: return [[SLICE]]
// CHECK: func.func nested @main_vf2
// CHECK-NOT: VPU.Slice
// CHECK: VPU.VerticalFusion
// CHECK: func.func nested @main_vf3
// CHECK-NOT: VPU.Slice
// CHECK: VPU.VerticalFusion
// CHECK: func.func @main

// -----

!full = tensor<1x16x32x4xf16>
!half = tensor<1x8x32x4xf16>
module @ReturnedSlice {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !full }
    outputsInfo : { DataInfo "slice" : !half DataInfo "result" : !half }
  func.func @main(%input: !full) -> (!half, !half) {
    %full = VPU.SoftMax(%input) {axisInd = 1 : i64} : !full -> !full
    %slice = VPU.Slice %full [0, 0, 0, 0] [1, 8, 32, 4] : !full to !half
    %result = VPU.VerticalFusion (%slice as %arg: !half) attributes {tilingStrategy = [1, 1, 16, 1]} -> !half {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !half -> !half
      VPU.Yield %r
    }
    return %slice, %result : !half, !half
  }
}
// CHECK-LABEL: module @ReturnedSlice
// CHECK: func.func nested @main_vf1
// CHECK: [[SLICE:%.+]] = VPU.Slice
// CHECK-NEXT: return [[SLICE]]
// CHECK: func.func nested @main_vf2
// CHECK-NOT: VPU.Slice
// CHECK: VPU.VerticalFusion
// CHECK: func.func @main

// -----

!full = tensor<1x16x32x4xf16>
!half = tensor<1x8x32x4xf16>
!view = tensor<1x8x16x8xf16>
module @ReturnedOutputView {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !full }
    outputsInfo : { DataInfo "view" : !view DataInfo "result" : !view }
  func.func @main(%input: !full) -> (!view, !view) {
    %full = VPU.SoftMax(%input) {axisInd = 1 : i64} : !full -> !full
    %slice = VPU.Slice %full [0, 0, 0, 0] [1, 8, 32, 4] : !full to !half
    %view = VPU.ShapeCast {shape = [1, 8, 16, 8]} inputs(%slice : !half) -> !view
    %result = VPU.VerticalFusion (%view as %arg: !view) attributes {tilingStrategy = [1, 1, 16, 1]} -> !view {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !view -> !view
      VPU.Yield %r
    }
    return %view, %result : !view, !view
  }
}
// CHECK-LABEL: module @ReturnedOutputView
// CHECK: func.func nested @main_vf1
// CHECK: [[SLICE:%.+]] = VPU.Slice
// CHECK-NEXT: [[VIEW:%.+]] = VPU.ShapeCast {{.*}} inputs([[SLICE]]
// CHECK-NEXT: return [[VIEW]]
// CHECK: func.func nested @main_vf2
// CHECK-NOT: VPU.Slice
// CHECK: VPU.VerticalFusion
// CHECK: func.func @main

// -----

// A unique consumer alone does not justify materializing a larger source.
!full = tensor<1x128x32x4xf16>
!small = tensor<1x8x32x4xf16>
module @RejectLargerSourceBoundary {
  net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : !full }
    outputsInfo : { DataInfo "result" : !small }
  func.func @main(%input: !full) -> !small {
    %full = VPU.SoftMax(%input) {axisInd = 1 : i64} : !full -> !full
    %slice = VPU.Slice %full [0, 0, 0, 0] [1, 8, 32, 4] : !full to !small
    %result = VPU.VerticalFusion (%slice as %arg: !small) attributes {tilingStrategy = [1, 1, 16, 1]} -> !small {
      %r = VPU.SoftMax(%arg) {axisInd = 1 : i64} : !small -> !small
      VPU.Yield %r
    }
    return %result : !small
  }
}
// CHECK-LABEL: module @RejectLargerSourceBoundary
// CHECK: func.func nested @main_vf1
// CHECK: VPU.SoftMax
// CHECK-NEXT: [[SLICE:%.+]] = VPU.Slice
// CHECK-NEXT: return [[SLICE]]
// CHECK: func.func nested @main_vf2
// CHECK-NOT: VPU.Slice
// CHECK: VPU.VerticalFusion
// CHECK: func.func @main
