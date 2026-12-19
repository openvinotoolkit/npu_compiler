//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//


// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW weights-table-reuse-mode=VF_ENABLED" --vertical-fusion-outlining="vf-outlining-tile-threshold=1 vf-outlining-instance-threshold=1" %s | FileCheck %s
// REQUIRES: platform-NPU3720 || platform-NPU4000 || platform-NPU5010 || platform-NPU6010

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
module @MultipleOpsInVF {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
        DataInfo "input1" : tensor<1x48x1024x4xf16>
        DataInfo "input2" : tensor<4096x48x1x1xf16>
        DataInfo "input3" : tensor<48x4096x1x1xf16>
    }
    outputsInfo : {
        DataInfo "output" : tensor<1x48x1024x4xf16>
    }

  func.func @main(%arg0: tensor<1x48x1024x4xf16, {order = #NHWC}>, %arg1: tensor<4096x48x1x1xf16, {order = #NHWC}>, %arg2: tensor<48x4096x1x1xf16, {order = #NHWC}>) -> tensor<1x48x1024x4xf16, {order = #NHWC}> {
    %0 = VPU.VerticalFusion (%arg0 as %arg3: tensor<1x48x1024x4xf16, {order = #NHWC}>, %arg1 as %arg4: tensor<4096x48x1x1xf16, {order = #NHWC}>, %arg2 as %arg6: tensor<48x4096x1x1xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 19, 1]} -> tensor<1x48x1024x4xf16, {order = #NHWC}> {
      %1 = VPU.NCE.Convolution(%arg3, %arg4) rawFilterShape [4096, 48, 1, 1] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>,  strides = [1, 1]} : tensor<1x48x1024x4xf16, {order = #NHWC}>, tensor<4096x48x1x1xf16, {order = #NHWC}> -> tensor<1x4096x1024x4xf16, {order = #NHWC}>
      %2 = VPU.SoftMax(%1) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x4096x1024x4xf16, {order = #NHWC}> -> tensor<1x4096x1024x4xf16, {order = #NHWC}>
      %3 = VPU.NCE.Convolution(%2, %arg6) rawFilterShape [48, 4096, 1, 1] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>,  strides = [1, 1]} : tensor<1x4096x1024x4xf16, {order = #NHWC}>, tensor<48x4096x1x1xf16, {order = #NHWC}> -> tensor<1x48x1024x4xf16, {order = #NHWC}>
      VPU.Yield %3
    }
    return %0 : tensor<1x48x1024x4xf16, {order = #NHWC}>
  }
}

// CHECK-LABEL: @MultipleOpsInVF

// CHECK: DataInfo "input1" : tensor<1x48x1024x4xf16>
// CHECK: DataInfo "input2" : tensor<4096x48x1x1xf16>
// CHECK: DataInfo "input3" : tensor<48x4096x1x1xf16>
// CHECK: DataInfo "output" : tensor<1x48x1024x4xf16>

// CHECK: func.func nested @main_vf1([[ARG0:%.+]]: tensor<1x48x1024x4xf16, {order = #NHWC}>, [[ARG1:%.+]]: tensor<4096x48x1x1xf16, {order = #NHWC}>, [[ARG2:%.+]]: tensor<48x4096x1x1xf16, {order = #NHWC}>) -> tensor<1x48x1024x4xf16, {order = #NHWC}> attributes {pure_vertical_fusion_region} {
// CHECK:  [[VF:%.+]] = VPU.VerticalFusion ([[ARG0]] as {{[^:]+}}: tensor<1x48x1024x4xf16, {order = #NHWC}>, [[ARG1]] as {{[^:]+}}: tensor<4096x48x1x1xf16, {order = #NHWC}>, [[ARG2]] as {{[^:]+}}: tensor<48x4096x1x1xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 19, 1]} -> tensor<1x48x1024x4xf16, {order = #NHWC}> {
// CHECK:    [[OP1:%.+]] = VPU.NCE.Convolution({{[^:]+}}, {{[^:]+}}) rawFilterShape [4096, 48, 1, 1] {multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>,
// CHECK-SAME: strides = [1, 1]}
// CHECK-SAME:    -> tensor<1x4096x1024x4xf16, {order = #NHWC}>
// CHECK:    [[OP2:%.+]] = VPU.SoftMax([[OP1]]) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x4096x1024x4xf16, {order = #NHWC}> -> tensor<1x4096x1024x4xf16, {order = #NHWC}>
// CHECK:    [[OP3:%.+]] = VPU.NCE.Convolution([[OP2]], {{[^:]+}}) rawFilterShape [48, 4096, 1, 1] {multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>,
// CHECK-SAME: strides = [1, 1]}
// CHECK-SAME:    -> tensor<1x48x1024x4xf16, {order = #NHWC}>
// CHECK:                  VPU.Yield [[OP3]]
// CHECK:               }
// CHECK:  return [[VF]] : tensor<1x48x1024x4xf16, {order = #NHWC}>

// CHECK: func.func @main([[INPUT1:%.+]]: tensor<1x48x1024x4xf16, {order = #NHWC}>, [[INPUT2:%.+]]: tensor<4096x48x1x1xf16, {order = #NHWC}>, [[INPUT3:%.+]]: tensor<48x4096x1x1xf16, {order = #NHWC}>) -> tensor<1x48x1024x4xf16, {order = #NHWC}> {
// CHECK:  [[CALL:%.+]] = call @main_vf1([[INPUT1]], [[INPUT2]], [[INPUT3]]) : (tensor<1x48x1024x4xf16, {order = #NHWC}>, tensor<4096x48x1x1xf16, {order = #NHWC}>, tensor<48x4096x1x1xf16, {order = #NHWC}>) -> tensor<1x48x1024x4xf16, {order = #NHWC}>
// CHECK-NEXT:  return [[CALL]] : tensor<1x48x1024x4xf16, {order = #NHWC}>

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
module @ParallelConcatInput {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
        DataInfo "input" : tensor<1x32x256x256xf16>
    }
    outputsInfo : {
        DataInfo "output0" : tensor<1x64x256x256xf16>
        DataInfo "output1" : tensor<1x64x256x256xf16>
    }

  func.func @main(%arg0: tensor<1x32x256x256xf16, {order = #NHWC}>) -> (tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>) {
      %cst_0 = const.Declare tensor<32x32x3x3xf16, {order = #NHWC}> = dense<1.0> : tensor<32x32x3x3xf16, {order = #NHWC}>
      %cst_2 = const.Declare tensor<32x32x3x3xf16, {order = #NHWC}> = dense<1.0> : tensor<32x32x3x3xf16, {order = #NHWC}>
      %cst_3 = const.Declare tensor<32x1x1x4xsi32> = dense<1> : tensor<32x1x1x4xsi32>

      %0 = VPU.NCE.Convolution(%arg0, %cst_0) rawFilterShape [32, 32, 3, 3] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
        ppe = #VPU.PPEStub<>,
        pad = #VPU.Padding<left = 1 : i64, right = 1 : i64, top = 1 : i64, bottom = 1 : i64>,
         strides = [1, 1],
        tilingStrategy = [1, 1, 2, 1]}
          : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<32x32x3x3xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>

      %1 = VPU.NCE.Convolution(%arg0, %cst_0) rawFilterShape [32, 32, 3, 3] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
        ppe = #VPU.PPEStub<>,
        pad = #VPU.Padding<left = 1 : i64, right = 1 : i64, top = 1 : i64, bottom = 1 : i64>,
         strides = [1, 1],
        tilingStrategy = [1, 1, 2, 1]}
          : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<32x32x3x3xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>

      %2 = VPU.Concat(%0, %1) {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]} : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>

      %3 = VPU.VerticalFusion (%2 as %arg1: tensor<1x64x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 1]} -> tensor<1x64x256x256xf16, {order = #NHWC}> {
        %6 = VPU.SoftMax(%arg1) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x64x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>
        VPU.Yield %6
      }

      %4 = VPU.Concat(%0, %1) {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]} : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>

      %5 = VPU.VerticalFusion (%4 as %arg1: tensor<1x64x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 1]} -> tensor<1x64x256x256xf16, {order = #NHWC}> {
        %6 = VPU.SoftMax(%arg1) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x64x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>
        VPU.Yield %6
      }

      return %3, %5 : tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>
  }
}

// CHECK-LABEL: @ParallelConcatInput

// CHECK: DataInfo "input" : tensor<1x32x256x256xf16>
// CHECK: DataInfo "output0" : tensor<1x64x256x256xf16>
// CHECK: DataInfo "output1" : tensor<1x64x256x256xf16>

// CHECK: func.func nested @main_vf1([[ARG:%.+]]: tensor<1x32x256x256xf16, {order = #NHWC}>) -> (tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>) {
// CHECK:  [[CST0:%.+]] = const.Declare tensor<32x32x3x3xf16, {order = #NHWC}> = dense<1.000000e+00> : tensor<32x32x3x3xf16, {order = #NHWC}>
// CHECK:  [[OP0:%.+]] = VPU.NCE.Convolution([[ARG]], [[CST0]]) rawFilterShape [32, 32, 3, 3] {multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 1 : i64, right = 1 : i64, top = 1 : i64, bottom = 1 : i64>, ppe = #VPU.PPEStub<>,
// CHECK-SAME: strides = [1, 1], tilingStrategy = [1, 1, 2, 1]}
// CHECK-SAME:  -> tensor<1x32x256x256xf16, {order = #NHWC}>
// CHECK:  [[OP1:%.+]] = VPU.NCE.Convolution([[ARG]], [[CST0]]) rawFilterShape [32, 32, 3, 3] {multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 1 : i64, right = 1 : i64, top = 1 : i64, bottom = 1 : i64>, ppe = #VPU.PPEStub<>,
// CHECK-SAME:  strides = [1, 1], tilingStrategy = [1, 1, 2, 1]}
// CHECK-SAME:  -> tensor<1x32x256x256xf16, {order = #NHWC}>
// CHECK:  [[OP2:%.+]] = VPU.Concat([[OP0]], [[OP1]])
// CHECK-SAME{LITERAL}:      {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]}
// CHECK-SAME:               : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>
// CHECK:  [[VF:%.+]] = VPU.VerticalFusion ([[OP2]] as {{[^:]+}}: tensor<1x64x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 1]} -> tensor<1x64x256x256xf16, {order = #NHWC}> {
// CHECK:                [[VFOP:%.+]] = VPU.SoftMax({{[^:]+}}) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x64x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>
// CHECK:                VPU.Yield [[VFOP]]
// CHECK:               }
// CHECK:  [[OP4:%.+]] = VPU.Concat([[OP0]], [[OP1]])
// CHECK-SAME{LITERAL}:      {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]}
// CHECK-SAME:               : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>
// CHECK:  return [[VF]], [[OP4]] : tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>

// CHECK: func.func nested @main_vf2({{[^:]+}}: tensor<1x64x256x256xf16, {order = #NHWC}>) -> tensor<1x64x256x256xf16, {order = #NHWC}> attributes {pure_vertical_fusion_region} {
// CHECK:  [[VF:%.+]] = VPU.VerticalFusion ({{[^:]+}} as {{[^:]+}}: tensor<1x64x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 1]} -> tensor<1x64x256x256xf16, {order = #NHWC}> {
// CHECK:                [[VFOP:%.+]] = VPU.SoftMax({{[^:]+}}) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x64x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>
// CHECK:                VPU.Yield [[VFOP]]
// CHECK:               }
// CHECK:  return [[VF]] : tensor<1x64x256x256xf16, {order = #NHWC}>

// CHECK: func.func @main([[INPUT:%.+]]: tensor<1x32x256x256xf16, {order = #NHWC}>) -> (tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>) {
// CHECK:  [[CALL0:%.+]]:2 = call @main_vf1([[INPUT]]) : (tensor<1x32x256x256xf16, {order = #NHWC}>) -> (tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>)
// CHECK-NEXT:  [[CALL1:%.+]] = call @main_vf2([[CALL0]]#1) : (tensor<1x64x256x256xf16, {order = #NHWC}>) -> tensor<1x64x256x256xf16, {order = #NHWC}>
// CHECK-NEXT:  return [[CALL0]]#0, [[CALL1]] : tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
module @ParallelConcatInputWithMultiTilingDim {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
        DataInfo "input" : tensor<1x32x256x256xf16>
    }
    outputsInfo : {
        DataInfo "output0" : tensor<1x64x256x256xf16>
        DataInfo "output1" : tensor<1x64x256x256xf16>
    }

  func.func @main(%arg0: tensor<1x32x256x256xf16, {order = #NHWC}>) -> (tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>) {
      %cst_0 = const.Declare tensor<32x32x3x3xf16, {order = #NHWC}> = dense<1.0> : tensor<32x32x3x3xf16, {order = #NHWC}>
      %cst_2 = const.Declare tensor<32x32x3x3xf16, {order = #NHWC}> = dense<1.0> : tensor<32x32x3x3xf16, {order = #NHWC}>
      %cst_3 = const.Declare tensor<32x1x1x4xsi32> = dense<1> : tensor<32x1x1x4xsi32>

      %0 = VPU.NCE.Convolution(%arg0, %cst_0) rawFilterShape [32, 32, 3, 3] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
        ppe = #VPU.PPEStub<>,
        pad = #VPU.Padding<left = 1 : i64, right = 1 : i64, top = 1 : i64, bottom = 1 : i64>,
         strides = [1, 1],
        tilingStrategy = [1, 1, 2, 1]}
          : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<32x32x3x3xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>

      %1 = VPU.NCE.Convolution(%arg0, %cst_0) rawFilterShape [32, 32, 3, 3] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
        ppe = #VPU.PPEStub<>,
        pad = #VPU.Padding<left = 1 : i64, right = 1 : i64, top = 1 : i64, bottom = 1 : i64>,
         strides = [1, 1],
        tilingStrategy = [1, 1, 2, 1]}
          : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<32x32x3x3xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>

      %2 = VPU.Concat(%0, %1) {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]} : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>

      %3 = VPU.VerticalFusion (%2 as %arg1: tensor<1x64x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 4]} -> tensor<1x64x256x256xf16, {order = #NHWC}> {
        %6 = VPU.SoftMax(%arg1) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x64x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>
        VPU.Yield %6
      }

      %4 = VPU.Concat(%0, %1) {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]} : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>

      %5 = VPU.VerticalFusion (%4 as %arg1: tensor<1x64x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 4]} -> tensor<1x64x256x256xf16, {order = #NHWC}> {
        %6 = VPU.SoftMax(%arg1) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x64x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>
        VPU.Yield %6
      }

      return %3, %5 : tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>
  }
}

// CHECK-LABEL: @ParallelConcatInputWithMultiTilingDim

// CHECK: DataInfo "input" : tensor<1x32x256x256xf16>
// CHECK: DataInfo "output0" : tensor<1x64x256x256xf16>
// CHECK: DataInfo "output1" : tensor<1x64x256x256xf16>

// CHECK: func.func nested @main_vf1([[ARG:%.+]]: tensor<1x32x256x256xf16, {order = #NHWC}>) -> (tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>) {
// CHECK:  [[CST0:%.+]] = const.Declare tensor<32x32x3x3xf16, {order = #NHWC}> = dense<1.000000e+00> : tensor<32x32x3x3xf16, {order = #NHWC}>
// CHECK:  [[OP0:%.+]] = VPU.NCE.Convolution([[ARG]], [[CST0]]) rawFilterShape [32, 32, 3, 3] {multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 1 : i64, right = 1 : i64, top = 1 : i64, bottom = 1 : i64>, ppe = #VPU.PPEStub<>,
// CHECK-SAME: strides = [1, 1], tilingStrategy = [1, 1, 2, 1]}
// CHECK-SAME:  -> tensor<1x32x256x256xf16, {order = #NHWC}>
// CHECK:  [[OP1:%.+]] = VPU.NCE.Convolution([[ARG]], [[CST0]]) rawFilterShape [32, 32, 3, 3] {multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 1 : i64, right = 1 : i64, top = 1 : i64, bottom = 1 : i64>, ppe = #VPU.PPEStub<>,
// CHECK-SAME:  strides = [1, 1], tilingStrategy = [1, 1, 2, 1]}
// CHECK-SAME:  -> tensor<1x32x256x256xf16, {order = #NHWC}>
// CHECK:  [[OP2:%.+]] = VPU.Concat([[OP0]], [[OP1]])
// CHECK-SAME{LITERAL}:      {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]}
// CHECK-SAME:               : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>
// CHECK:  [[VF0:%.+]] = VPU.VerticalFusion ([[OP2]] as {{[^:]+}}: tensor<1x64x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 4]} -> tensor<1x64x256x256xf16, {order = #NHWC}> {
// CHECK:                [[VFOP0:%.+]] = VPU.SoftMax({{[^:]+}}) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x64x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>
// CHECK:                VPU.Yield [[VFOP0]]
// CHECK:               }
// CHECK:  [[OP4:%.+]] = VPU.Concat([[OP0]], [[OP1]])
// CHECK-SAME{LITERAL}:      {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]}
// CHECK:  [[VF1:%.+]] = VPU.VerticalFusion ([[OP4]] as {{[^:]+}}: tensor<1x64x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 4]} -> tensor<1x64x256x256xf16, {order = #NHWC}> {
// CHECK:                [[VFOP1:%.+]] = VPU.SoftMax({{[^:]+}}) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x64x256x256xf16, {order = #NHWC}> -> tensor<1x64x256x256xf16, {order = #NHWC}>
// CHECK:                VPU.Yield [[VFOP1]]
// CHECK:               }
// CHECK:  return [[VF0]], [[VF1]] : tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>

// CHECK: func.func @main([[INPUT:%.+]]: tensor<1x32x256x256xf16, {order = #NHWC}>) -> (tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>) {
// CHECK:  [[CALL0:%.+]]:2 = call @main_vf1([[INPUT]]) : (tensor<1x32x256x256xf16, {order = #NHWC}>) -> (tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>)
// CHECK-NEXT:  return [[CALL0]]#0, [[CALL0]]#1 : tensor<1x64x256x256xf16, {order = #NHWC}>, tensor<1x64x256x256xf16, {order = #NHWC}>

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
module @ConcatSliceUsers {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
        DataInfo "input" : tensor<1x32x256x256xf16>
    }
    outputsInfo : {
        DataInfo "output" : tensor<1x48x256x256xf16>
    }

  func.func @main(%arg0: tensor<1x32x256x256xf16, {order = #NHWC}>) -> tensor<1x48x256x256xf16, {order = #NHWC}> {
      %0 = VPU.VerticalFusion (%arg0 as %arg1: tensor<1x32x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 1]} -> tensor<1x32x256x256xf16, {order = #NHWC}> {
        %9 = VPU.SoftMax(%arg1) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>
        VPU.Yield %9
      }
      %1 = VPU.Slice %0 [0, 16, 0, 0] [1, 16, 256, 256] : tensor<1x32x256x256xf16, {order = #NHWC}> to tensor<1x16x256x256xf16, {order = #NHWC}>

      %2 = VPU.Concat(%0, %1) {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]} : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<1x16x256x256xf16, {order = #NHWC}> -> tensor<1x48x256x256xf16, {order = #NHWC}>

      %3 = VPU.Slice %2 [0, 0, 0, 0] [1, 32, 256, 256] : tensor<1x48x256x256xf16, {order = #NHWC}> to tensor<1x32x256x256xf16, {order = #NHWC}>
      %4 = VPU.Slice %2 [0, 32, 0, 0] [1, 16, 256, 256] : tensor<1x48x256x256xf16, {order = #NHWC}> to tensor<1x16x256x256xf16, {order = #NHWC}>

      %5 = VPU.SoftMax(%3) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, tilingStrategy = [1, 1, 4, 1]} : tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>
      %6 = VPU.SoftMax(%4) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, tilingStrategy = [1, 1, 4, 1]} : tensor<1x16x256x256xf16, {order = #NHWC}> -> tensor<1x16x256x256xf16, {order = #NHWC}>

      %7 = VPU.Concat(%5, %6) {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]} : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<1x16x256x256xf16, {order = #NHWC}> -> tensor<1x48x256x256xf16, {order = #NHWC}>
      return %7 : tensor<1x48x256x256xf16, {order = #NHWC}>
  }
}

// CHECK-LABEL: @ConcatSliceUsers

// CHECK: DataInfo "input" : tensor<1x32x256x256xf16>
// CHECK: DataInfo "output" : tensor<1x48x256x256xf16>

// CHECK: func.func nested @main_vf1([[ARG:%.+]]: tensor<1x32x256x256xf16, {order = #NHWC}>) -> tensor<1x48x256x256xf16, {order = #NHWC}> {
// CHECK:  [[VF:%.+]] = VPU.VerticalFusion ([[ARG]] as {{[^:]+}}: tensor<1x32x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 1]} -> tensor<1x32x256x256xf16, {order = #NHWC}> {
// CHECK:                [[VFOP:%.+]] = VPU.SoftMax({{[^:]+}}) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>
// CHECK:                VPU.Yield [[VFOP]]
// CHECK:               }
// CHECK:  [[SLICE:%.+]] = VPU.Slice [[VF]] [0, 16, 0, 0] [1, 16, 256, 256] : tensor<1x32x256x256xf16, {order = #NHWC}> to tensor<1x16x256x256xf16, {order = #NHWC}>
// CHECK:  [[CONCAT:%.+]] = VPU.Concat([[VF]], [[SLICE]])
// CHECK:  return [[CONCAT]] : tensor<1x48x256x256xf16, {order = #NHWC}>

// CHECK: func.func nested @main_vf2([[ARG0:%.+]]: tensor<1x48x256x256xf16, {order = #NHWC}>) -> tensor<1x48x256x256xf16, {order = #NHWC}> {
// CHECK:  [[SLICE1:%.+]] = VPU.Slice [[ARG0]] [0, 0, 0, 0] [1, 32, 256, 256] : tensor<1x48x256x256xf16, {order = #NHWC}> to tensor<1x32x256x256xf16, {order = #NHWC}>
// CHECK:  [[SLICE2:%.+]] = VPU.Slice [[ARG0]] [0, 32, 0, 0] [1, 16, 256, 256] : tensor<1x48x256x256xf16, {order = #NHWC}> to tensor<1x16x256x256xf16, {order = #NHWC}>
// CHECK:  [[SM0:%.+]] = VPU.SoftMax([[SLICE1]]) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, tilingStrategy = [1, 1, 4, 1]} : tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>
// CHECK:  [[SM1:%.+]] = VPU.SoftMax([[SLICE2]]) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, tilingStrategy = [1, 1, 4, 1]} : tensor<1x16x256x256xf16, {order = #NHWC}> -> tensor<1x16x256x256xf16, {order = #NHWC}>
// CHECK:  [[CONCAT:%.+]] = VPU.Concat([[SM0]], [[SM1]])
// CHECK:  return [[CONCAT]] : tensor<1x48x256x256xf16, {order = #NHWC}>

// CHECK: func.func @main([[ARG0:%.+]]: tensor<1x32x256x256xf16, {order = #NHWC}>) -> tensor<1x48x256x256xf16, {order = #NHWC}> {
// CHECK:  [[CALL0:%.+]] = call @main_vf1([[ARG0]]) : (tensor<1x32x256x256xf16, {order = #NHWC}>) -> tensor<1x48x256x256xf16, {order = #NHWC}>
// CHECK-NEXT:  [[CALL1:%.+]] = call @main_vf2([[CALL0]]) : (tensor<1x48x256x256xf16, {order = #NHWC}>) -> tensor<1x48x256x256xf16, {order = #NHWC}>
// CHECK-NEXT:  return [[CALL1]] : tensor<1x48x256x256xf16, {order = #NHWC}>

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
module @ConcatMultiUsers {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
        DataInfo "input" : tensor<1x32x256x256xf16>
    }
    outputsInfo : {
        DataInfo "output" : tensor<1x80x256x256xf16>
    }

  func.func @main(%arg0: tensor<1x32x256x256xf16, {order = #NHWC}>) -> tensor<1x80x256x256xf16, {order = #NHWC}> {
      %0 = VPU.VerticalFusion (%arg0 as %arg1: tensor<1x32x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 1]} -> tensor<1x32x256x256xf16, {order = #NHWC}> {
        %9 = VPU.SoftMax(%arg1) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>
        VPU.Yield %9
      }
      %1 = VPU.Slice %0 [0, 16, 0, 0] [1, 16, 256, 256] : tensor<1x32x256x256xf16, {order = #NHWC}> to tensor<1x16x256x256xf16, {order = #NHWC}>

      %2 = VPU.Concat(%0, %1) {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]} : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<1x16x256x256xf16, {order = #NHWC}> -> tensor<1x48x256x256xf16, {order = #NHWC}>

      %3 = VPU.Slice %2 [0, 0, 0, 0] [1, 32, 256, 256] : tensor<1x48x256x256xf16, {order = #NHWC}> to tensor<1x32x256x256xf16, {order = #NHWC}>

      %4 = VPU.SoftMax(%3) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, tilingStrategy = [1, 1, 4, 1]} : tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>
      %5 = VPU.SoftMax(%2) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, tilingStrategy = [1, 1, 4, 1]} : tensor<1x48x256x256xf16, {order = #NHWC}> -> tensor<1x48x256x256xf16, {order = #NHWC}>

      %6 = VPU.Concat(%4, %5) {static_offsets = [[0, 0, 0, 0], [0, 32, 0, 0]]} : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<1x48x256x256xf16, {order = #NHWC}> -> tensor<1x80x256x256xf16, {order = #NHWC}>
      return %6 : tensor<1x80x256x256xf16, {order = #NHWC}>
  }
}

// CHECK-LABEL: @ConcatMultiUsers

// CHECK: DataInfo "input" : tensor<1x32x256x256xf16>
// CHECK: DataInfo "output" : tensor<1x80x256x256xf16>

// CHECK: func.func nested @main_vf1([[ARG:%.+]]: tensor<1x32x256x256xf16, {order = #NHWC}>) -> tensor<1x48x256x256xf16, {order = #NHWC}> {
// CHECK:  [[VF:%.+]] = VPU.VerticalFusion ([[ARG]] as {{[^:]+}}: tensor<1x32x256x256xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 4, 1]} -> tensor<1x32x256x256xf16, {order = #NHWC}> {
// CHECK:                [[VFOP:%.+]] = VPU.SoftMax({{[^:]+}}) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>
// CHECK:                VPU.Yield [[VFOP]]
// CHECK:               }
// CHECK:  [[SLICE:%.+]] = VPU.Slice [[VF]] [0, 16, 0, 0] [1, 16, 256, 256] : tensor<1x32x256x256xf16, {order = #NHWC}> to tensor<1x16x256x256xf16, {order = #NHWC}>
// CHECK:  [[CONCAT:%.+]] = VPU.Concat([[VF]], [[SLICE]])
// CHECK:  return [[CONCAT]] : tensor<1x48x256x256xf16, {order = #NHWC}>

// CHECK: func.func nested @main_vf2([[ARG:%.+]]: tensor<1x48x256x256xf16, {order = #NHWC}>) -> tensor<1x80x256x256xf16, {order = #NHWC}> {
// CHECK:  [[SLICE:%.+]] = VPU.Slice [[ARG]] [0, 0, 0, 0] [1, 32, 256, 256] : tensor<1x48x256x256xf16, {order = #NHWC}> to tensor<1x32x256x256xf16, {order = #NHWC}>
// CHECK:  [[SM0:%.+]] = VPU.SoftMax([[SLICE]]) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, tilingStrategy = [1, 1, 4, 1]} : tensor<1x32x256x256xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>
// CHECK:  [[SM1:%.+]] = VPU.SoftMax([[ARG]]) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, tilingStrategy = [1, 1, 4, 1]} : tensor<1x48x256x256xf16, {order = #NHWC}> -> tensor<1x48x256x256xf16, {order = #NHWC}>
// CHECK:  [[CONCAT:%.+]] = VPU.Concat([[SM0]], [[SM1]])
// CHECK:  return [[CONCAT]] : tensor<1x80x256x256xf16, {order = #NHWC}>

// CHECK: func.func @main([[ARG0:%.+]]: tensor<1x32x256x256xf16, {order = #NHWC}>) -> tensor<1x80x256x256xf16, {order = #NHWC}> {
// CHECK:  [[CALL0:%.+]] = call @main_vf1([[ARG0]]) : (tensor<1x32x256x256xf16, {order = #NHWC}>) -> tensor<1x48x256x256xf16, {order = #NHWC}>
// CHECK-NEXT:  [[CALL1:%.+]] = call @main_vf2([[CALL0]]) : (tensor<1x48x256x256xf16, {order = #NHWC}>) -> tensor<1x80x256x256xf16, {order = #NHWC}>
// CHECK-NEXT:  return [[CALL1]] : tensor<1x80x256x256xf16, {order = #NHWC}>

// -----

!qElemType = !quant.uniform<u8:f16, 0.013744638480392157:128>
!qElemType1 = !quant.uniform<u8:f16, 0.013744638480392158:128>

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
module @OutliningWithQuantizeCast {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
        DataInfo "input1" : tensor<1x48x1024x4xui8>
        DataInfo "input2" : tensor<4096x48x1x1xui8>
        DataInfo "input3" : tensor<48x4096x1x1xui8>
    }
    outputsInfo : {
        DataInfo "output" : tensor<1x48x1024x4xui8>
    }

  func.func @main(%arg0: tensor<1x48x1024x4x!qElemType1, {order = #NHWC}>, %arg1: tensor<4096x48x1x1x!qElemType, {order = #NHWC}>, %arg2: tensor<48x4096x1x1x!qElemType, {order = #NHWC}>) -> tensor<1x48x1024x4x!qElemType, {order = #NHWC}> {
    %0 = VPU.QuantizeCast(%arg0) {dstElemType = !qElemType} : tensor<1x48x1024x4x!qElemType1, {order = #NHWC}> -> tensor<1x48x1024x4x!qElemType, {order = #NHWC}>

    %1 = VPU.VerticalFusion (%0 as %arg3: tensor<1x48x1024x4x!qElemType, {order = #NHWC}>, %arg1 as %arg4: tensor<4096x48x1x1x!qElemType, {order = #NHWC}>, %arg2 as %arg6: tensor<48x4096x1x1x!qElemType, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 19, 1]} -> tensor<1x48x1024x4x!qElemType, {order = #NHWC}> {
      %1 = VPU.NCE.Convolution(%arg3, %arg4) rawFilterShape [4096, 48, 1, 1] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>,  strides = [1, 1]} : tensor<1x48x1024x4x!qElemType, {order = #NHWC}>, tensor<4096x48x1x1x!qElemType, {order = #NHWC}> -> tensor<1x4096x1024x4x!qElemType, {order = #NHWC}>
      %2 = VPU.NCE.Convolution(%1, %arg6) rawFilterShape [48, 4096, 1, 1] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>,  strides = [1, 1]} : tensor<1x4096x1024x4x!qElemType, {order = #NHWC}>, tensor<48x4096x1x1x!qElemType, {order = #NHWC}> -> tensor<1x48x1024x4x!qElemType, {order = #NHWC}>
      VPU.Yield %2
    }
    return %1 : tensor<1x48x1024x4x!qElemType, {order = #NHWC}>
  }
}

// CHECK-LABEL: @OutliningWithQuantizeCast

// CHECK: func.func nested @main_vf1([[ARG0:%.+]]: tensor<1x48x1024x4x!qElemType, {order = #NHWC}>, [[ARG1:%.+]]: tensor<4096x48x1x1x!qElemType1, {order = #NHWC}>, [[ARG2:%.+]]: tensor<48x4096x1x1x!qElemType1, {order = #NHWC}>) -> tensor<1x48x1024x4x!qElemType1, {order = #NHWC}> attributes {pure_vertical_fusion_region} {
// CHECK:  [[CAST:%.+]] = VPU.QuantizeCast([[ARG0]]) {dstElemType = !qElemType1} : tensor<1x48x1024x4x!qElemType, {order = #NHWC}> -> tensor<1x48x1024x4x!qElemType1, {order = #NHWC}>
// CHECK:  [[VF:%.+]] = VPU.VerticalFusion ([[CAST]] as {{[^:]+}}: tensor<1x48x1024x4x!qElemType1, {order = #NHWC}>, [[ARG1]] as {{[^:]+}}: tensor<4096x48x1x1x!qElemType1, {order = #NHWC}>, [[ARG2]] as {{[^:]+}}: tensor<48x4096x1x1x!qElemType1, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 19, 1]} -> tensor<1x48x1024x4x!qElemType1, {order = #NHWC}> {
// CHECK:    [[OP1:%.+]] = VPU.NCE.Convolution({{[^:]+}}, {{[^:]+}}) rawFilterShape [4096, 48, 1, 1] {multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>,
// CHECK-SAME: strides = [1, 1]}
// CHECK-SAME:    -> tensor<1x4096x1024x4x!qElemType1, {order = #NHWC}>
// CHECK:    [[OP2:%.+]] = VPU.NCE.Convolution([[OP1]], {{[^:]+}}) rawFilterShape [48, 4096, 1, 1] {multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>,
// CHECK-SAME:    strides = [1, 1]}
// CHECK-SAME:    -> tensor<1x48x1024x4x!qElemType1, {order = #NHWC}>
// CHECK:                  VPU.Yield [[OP2]]
// CHECK:               }
// CHECK:  return [[VF]] : tensor<1x48x1024x4x!qElemType1, {order = #NHWC}>

// CHECK: func.func @main([[INPUT1:%.+]]: tensor<1x48x1024x4x!qElemType, {order = #NHWC}>, [[INPUT2:%.+]]: tensor<4096x48x1x1x!qElemType1, {order = #NHWC}>, [[INPUT3:%.+]]: tensor<48x4096x1x1x!qElemType1, {order = #NHWC}>) -> tensor<1x48x1024x4x!qElemType1, {order = #NHWC}> {
// CHECK:  [[CALL:%.+]] = call @main_vf1([[INPUT1]], [[INPUT2]], [[INPUT3]]) : (tensor<1x48x1024x4x!qElemType, {order = #NHWC}>, tensor<4096x48x1x1x!qElemType1, {order = #NHWC}>, tensor<48x4096x1x1x!qElemType1, {order = #NHWC}>) -> tensor<1x48x1024x4x!qElemType1, {order = #NHWC}>

// CHECK:  return [[CALL]] : tensor<1x48x1024x4x!qElemType1, {order = #NHWC}>

// -----

!qElemType = !quant.uniform<i8:f16, 0.006920521633297789>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

!SparseTensorType = !VPU.SparseTensor<
  data=tensor<16x16x11x11x!qElemType, {order = #NHWC}>,
  sparsity_map=tensor<16x1x1x2048xi1>,
  is_weights,
  #VPU.SparsityCompression<
    axis = 0 : i64,
    numElems = dense<[121, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<16xi64>,
    alignment = 16 : i64>>

module @OutliningWithGroupSparseTensor {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
        DataInfo "input1" : tensor<1x16x1034x2058xf16>
        DataInfo "input2" : tensor<1x16x1024x2048xf16>
        DataInfo "input3" : tensor<1x16x1024x2048xf16>
        DataInfo "input4" : tensor<1x16x1034x2058xf16>
    }
    outputsInfo : {
        DataInfo "output" : tensor<1x16x1024x2048xf16>
    }

  func.func @main(%arg0: tensor<1x16x1034x2058xf16, {order = #NHWC}>, %arg1: tensor<1x16x1024x2048xf16, {order = #NHWC}>, %arg2: tensor<1x16x1024x2048xf16, {order = #NHWC}>, %arg3: tensor<1x16x1034x2058xf16, {order = #NHWC}>) -> tensor<1x16x1024x2048xf16, {order = #NHWC}> {
    %cst_0 = const.Declare tensor<16x1x1x2048xi1> = dense<1> : tensor<16x16x11x11xsi8, {order = #NHWC}>, [#const.CastElemType<!qElemType>, #const.GetSparsityMap]
    %cst_1 = const.Declare tensor<16x16x11x11x!qElemType, {order = #NHWC}> = dense<1> : tensor<16x16x11x11xsi8, {order = #NHWC}>, [#const.CastElemType<!qElemType>, #const.Sparsify<false>]
    %0 = VPU.GroupSparseTensor(%cst_1, %cst_0) {is_weights, sparsity_compression = #VPU.SparsityCompression<axis = 0 : i64, numElems = dense<[121, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<16xi64>, alignment = 16 : i64>} -> !SparseTensorType
    %1 = VPU.GroupSparseTensor(%cst_1, %cst_0) {is_weights, sparsity_compression = #VPU.SparsityCompression<axis = 0 : i64, numElems = dense<[121, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<16xi64>, alignment = 16 : i64>} -> !SparseTensorType

    %2 = VPU.NCE.Convolution(%arg0, %1) rawFilterShape [16, 16, 11, 11] {resultSegmentSizes = array<i32: 1, 0, 0, 0>,
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
      pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
      ppe = #VPU.PPEInt<mode = <NOOP>, clamp_low = -2147483648 : i64, clamp_high = 2147483647 : i64, lrelu_mult = 1 : i64, lrelu_shift = 0 : i64, fp_prelu_alpha = 0.0069205216132104397 : f64>,
       strides = [1, 1], tilingStrategy = [1, 1, 47, 1]
      } : tensor<1x16x1034x2058xf16, {order = #NHWC}>, !SparseTensorType -> tensor<1x16x1024x2048xf16, {order = #NHWC}>

    %3 = VPU.VerticalFusion (%2 as %arg4: tensor<1x16x1024x2048xf16, {order = #NHWC}>, %arg1 as %arg5: tensor<1x16x1024x2048xf16, {order = #NHWC}>, %arg2 as %arg6: tensor<1x16x1024x2048xf16, {order = #NHWC}>) attributes {scenario = #VPU.vf_scenario<FULL_PREFETCHING>, tilingStrategy = [1, 1, 1, 98]} -> tensor<1x16x1024x2048xf16, {order = #NHWC}> {
      %4 = VPU.NCE.Eltwise(%arg4, %arg5) {resultSegmentSizes = array<i32: 1, 0, 0, 0>, is_inplace = true, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, op_type = #VPU.eltwise_type<ADD>, ppe = #VPU.PPEInt<mode = <NOOP>, clamp_low = -2147483648 : i64, clamp_high = 2147483647 : i64, lrelu_mult = 1 : i64, lrelu_shift = 0 : i64, quant_scale = [1.000000e+00], fp_prelu_alpha = 1.000000e+00 : f64>} -> tensor<1x16x1024x2048xf16, {order = #NHWC}>
      %5 = VPU.NCE.Eltwise(%4, %arg6) {resultSegmentSizes = array<i32: 1, 0, 0, 0>, is_inplace = true, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, op_type = #VPU.eltwise_type<ADD>, ppe = #VPU.PPEInt<mode = <NOOP>, clamp_low = -2147483648 : i64, clamp_high = 2147483647 : i64, lrelu_mult = 1 : i64, lrelu_shift = 0 : i64, quant_scale = [1.000000e+00], fp_prelu_alpha = 1.000000e+00 : f64>} -> tensor<1x16x1024x2048xf16, {order = #NHWC}>
      VPU.Yield %5
    }

    %6 = VPU.NCE.Convolution(%arg3, %0) rawFilterShape [16, 16, 11, 11] {resultSegmentSizes = array<i32: 1, 0, 0, 0>,
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
      pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
      ppe = #VPU.PPEInt<mode = <NOOP>, clamp_low = -2147483648 : i64, clamp_high = 2147483647 : i64, lrelu_mult = 1 : i64, lrelu_shift = 0 : i64, fp_prelu_alpha = 0.0069205216132104397 : f64>,
       strides = [1, 1], tilingStrategy = [1, 1, 47, 1]
      } : tensor<1x16x1034x2058xf16, {order = #NHWC}>, !SparseTensorType -> tensor<1x16x1024x2048xf16, {order = #NHWC}>

    %7 = VPU.NCE.Eltwise(%6, %3) {resultSegmentSizes = array<i32: 1, 0, 0, 0>, is_inplace = true, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, op_type = #VPU.eltwise_type<ADD>, ppe = #VPU.PPEInt<mode = <NOOP>, clamp_low = -2147483648 : i64, clamp_high = 2147483647 : i64, lrelu_mult = 1 : i64, lrelu_shift = 0 : i64, quant_scale = [1.000000e+00], fp_prelu_alpha = 1.000000e+00 : f64>} -> tensor<1x16x1024x2048xf16, {order = #NHWC}>
    return %7 : tensor<1x16x1024x2048xf16, {order = #NHWC}>
  }
}

// CHECK-LABEL: @OutliningWithGroupSparseTensor

// CHECK: func.func nested @main_vf1([[ARG0:%.+]]: tensor<1x16x1034x2058xf16, {order = #NHWC}>, [[ARG1:%.+]]: tensor<1x16x1024x2048xf16, {order = #NHWC}>, [[ARG2:%.+]]: tensor<1x16x1024x2048xf16, {order = #NHWC}>, [[ARG3:%.+]]: tensor<1x16x1034x2058xf16, {order = #NHWC}>) -> tensor<1x16x1024x2048xf16, {order = #NHWC}> {
// CHECK:  [[CST0:%.+]] = const.Declare tensor<16x1x1x2048xi1>
// CHECK:  [[CST1:%.+]] = const.Declare tensor<16x16x11x11x!qElemType, {order = #NHWC}>
// CHECK:  [[GROUP_SPARSE1:%.+]] = VPU.GroupSparseTensor([[CST1]], [[CST0]])
// CHECK:  [[GROUP_SPARSE2:%.+]] = VPU.GroupSparseTensor([[CST1]], [[CST0]])
// CHECK:  [[CONV1:%.+]] = VPU.NCE.Convolution([[ARG0]], [[GROUP_SPARSE2]])
// CHECK:  [[VF:%.+]] = VPU.VerticalFusion ([[CONV1]] as {{[^:]+}}: tensor<1x16x1024x2048xf16, {order = #NHWC}>, [[ARG1]] as {{[^:]+}}: tensor<1x16x1024x2048xf16, {order = #NHWC}>, [[ARG2]] as {{[^:]+}}: tensor<1x16x1024x2048xf16, {order = #NHWC}>)
// CHECK:    [[ELTWISE1:%.+]] = VPU.NCE.Eltwise({{[^:]+}}, {{[^:]+}})
// CHECK:    [[ELTWISE2:%.+]] = VPU.NCE.Eltwise([[ELTWISE1]], {{[^:]+}})
// CHECK:    VPU.Yield [[ELTWISE2]]
// CHECK:  [[CONV2:%.+]] = VPU.NCE.Convolution([[ARG3]], [[GROUP_SPARSE1]])
// CHECK:  [[ELTWISE3:%.+]] = VPU.NCE.Eltwise([[CONV2]], [[VF]])
// CHECK:  return [[ELTWISE3]]

// CHECK-NOT:  func.func nested @main_vf2

// CHECK: func.func @main([[INPUT1:%.+]]: tensor<1x16x1034x2058xf16, {order = #NHWC}>, [[INPUT2:%.+]]: tensor<1x16x1024x2048xf16, {order = #NHWC}>, [[INPUT3:%.+]]: tensor<1x16x1024x2048xf16, {order = #NHWC}>, [[INPUT4:%.+]]: tensor<1x16x1034x2058xf16, {order = #NHWC}>) -> tensor<1x16x1024x2048xf16, {order = #NHWC}> {
// CHECK:  [[CALL:%.+]] = call @main_vf1([[INPUT1]], [[INPUT2]], [[INPUT3]], [[INPUT4]])

// CHECK:  return [[CALL]]


// -----
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!qElemType = !quant.uniform<!quant.quantile<ui4:f16, {0.000000e+00,1.000000e+00,2.000000e+00,3.000000e+00,4.000000e+00,5.000000e+00,6.000000e+00,7.000000e+00,-8.000000e+00,-7.000000e+00,-6.000000e+00,-5.000000e+00,-4.000000e+00,-3.000000e+00,-2.000000e+00,-1.000000e+00}>:f16, 1.000000e+00>

module @NotOutliningPotentiallyOptimizableDDR2DDRCopy {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
        DataInfo "input1" : tensor<1x5120x256x4xf16>
        DataInfo "input2" : tensor<7168x5120x1x1xui4>
        DataInfo "input3" : tensor<1x17920x1x1xf16>
    }
    outputsInfo : {
        DataInfo "output" : tensor<1x17920x1024x1xf16>
    }

  func.func @main(
    %arg0: tensor<1x5120x256x4xf16, {order = #NHWC}>, %arg1: tensor<7168x5120x1x1x!qElemType, {order = #NHWC}>,
    %arg2: tensor<1x17920x1x1xf16, {order = #NHWC}>)
        -> tensor<1x17920x1024x1xf16, {order = #NHWC}> {

    %conv = VPU.NCE.Convolution(%arg0, %arg1)  rawFilterShape [7168, 5120, 1, 1] {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
      pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
      ppe = #VPU.PPEStub<>,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>,
      strides = [1, 1], tilingStrategy = [1, 7, 32, 1]
    } : tensor<1x5120x256x4xf16, {order = #NHWC}>, tensor<7168x5120x1x1x!qElemType, {order = #NHWC}>
    -> tensor<1x7168x256x4xf16, {order = #NHWC}>


    // Concat (starting point)
    %0 = VPU.Concat(%conv, %conv, %conv, %conv, %conv) {
        static_offsets = [[0, 0, 0, 0], [0, 7168, 0, 0], [0, 14336, 0, 0], [0, 21504, 0, 0], [0, 28672, 0, 0]]
    } : tensor<1x7168x256x4xf16, {order = #NHWC}>,
        tensor<1x7168x256x4xf16, {order = #NHWC}>,
        tensor<1x7168x256x4xf16, {order = #NHWC}>,
        tensor<1x7168x256x4xf16, {order = #NHWC}>,
        tensor<1x7168x256x4xf16, {order = #NHWC}>
          -> tensor<1x35840x256x4xf16, {order = #NHWC}>

    // VF input 1: Slice from Concat
    %1 = VPU.Slice %0 [0, 0, 0, 0] [1, 17920, 256, 4]
      : tensor<1x35840x256x4xf16, {order = #NHWC}> to tensor<1x17920x256x4xf16, {order = #NHWC}>

    // VF block: Swish -> AffineReshape -> Multiply
    %2 = VPU.VerticalFusion (%1 as %arg3: tensor<1x17920x256x4xf16, {order = #NHWC}>, %arg2 as %arg4: tensor<1x17920x1x1xf16, {order = #NHWC}>)
          attributes {scenario = #VPU.vf_scenario<WEIGHTS_PREFETCHING>, tilingStrategy = [1, 19, 1, 1]}
      -> tensor<1x17920x1024x1xf16, {order = #NHWC}> {
        %3 = VPU.Swish(%arg3) {beta_value = 1.000000e+00 : f64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>}
          : tensor<1x17920x256x4xf16, {order = #NHWC}> -> tensor<1x17920x256x4xf16, {order = #NHWC}>
        %4 = VPU.AffineReshape(%3) {dim_mapping = [[0], [1], [2], [2, 3]], shape_value = [1, 17920, 1024, 1]}
          : tensor<1x17920x256x4xf16, {order = #NHWC}> -> tensor<1x17920x1024x1xf16, {order = #NHWC}>
        %5 = VPU.Multiply(%4, %arg4) {
          auto_broadcast = #IE.auto_broadcast_type<NUMPY>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>
        } : tensor<1x17920x1024x1xf16, {order = #NHWC}>, tensor<1x17920x1x1xf16, {order = #NHWC}>
          -> tensor<1x17920x1024x1xf16, {order = #NHWC}>
        VPU.Yield %5
    }

    return %2: tensor<1x17920x1024x1xf16, {order = #NHWC}>
  }

// Outlining is not splitting the graph due to Concat -> Slice pattern

// CHECK: func.func nested @main_vf1
// CHECK:   [[CONV:%.+]] = VPU.NCE.Convolution
// CHECK:   [[CONCAT:%.+]] = VPU.Concat([[CONV]], [[CONV]], [[CONV]], [[CONV]], [[CONV]])
// CHECK:   [[SLICE:%.+]] = VPU.Slice [[CONCAT]] [0, 0, 0, 0] [1, 17920, 256, 4]
// CHECK:   [[VF:%.+]] = VPU.VerticalFusion ([[SLICE]] as [[INNER_ARG:%.+]]: tensor<1x17920x256x4xf16, {order = #NHWC}>, {{.+}} as [[INNER_ARG1:%.+]]: tensor<1x17920x1x1xf16, {order = #NHWC}>)
// CHECK:     [[SWISH:%.+]] = VPU.Swish([[INNER_ARG]])
// CHECK:     [[RESHAPE:%.+]] = VPU.AffineReshape([[SWISH]])
// CHECK:     [[MULTIPLY:%.+]] = VPU.Multiply([[RESHAPE]], [[INNER_ARG1]])
// CHECK:   return [[VF]]

// CHECK: func.func @main
// CHECK:   [[OUTLINE:%.+]] = call @main_vf1
// CHECK:  return [[OUTLINE]]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
module @TiledConvolutionSlicesWithInterveningVF {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
      DataInfo "input1" : tensor<1x3072x576x8xf16>
      DataInfo "input2" : tensor<27648x3072x1x1xf16>
    }
    outputsInfo : {
      DataInfo "output1" : tensor<1x3072x576x8xf16>
      DataInfo "output2" : tensor<1x9216x576x8xf16>
    }

  func.func @main(%input1: tensor<1x3072x576x8xf16, {order = #NHWC}>, %input2: tensor<27648x3072x1x1xf16, {order = #NHWC}>) -> (tensor<1x3072x576x8xf16, {order = #NHWC}>, tensor<1x9216x576x8xf16, {order = #NHWC}>) {
    %conv = VPU.NCE.Convolution(%input1, %input2) rawFilterShape [27648, 3072, 1, 1] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>, strides = [1, 1], tilingStrategy = [1, 432, 6, 1]} : tensor<1x3072x576x8xf16, {order = #NHWC}>, tensor<27648x3072x1x1xf16, {order = #NHWC}> -> tensor<1x27648x576x8xf16, {order = #NHWC}>
    %0 = VPU.Slice %conv [0, 18432, 0, 0] [1, 9216, 576, 8] : tensor<1x27648x576x8xf16, {order = #NHWC}> to tensor<1x9216x576x8xf16, {order = #NHWC}>
    %1 = VPU.Slice %conv [0, 9216, 0, 0] [1, 9216, 576, 8] : tensor<1x27648x576x8xf16, {order = #NHWC}> to tensor<1x9216x576x8xf16, {order = #NHWC}>
    %2 = VPU.Slice %conv [0, 0, 0, 0] [1, 3072, 576, 8] : tensor<1x27648x576x8xf16, {order = #NHWC}> to tensor<1x3072x576x8xf16, {order = #NHWC}>
    %3 = VPU.VerticalFusion (%2 as %arg0: tensor<1x3072x576x8xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 1, 18, 1]} -> tensor<1x3072x576x8xf16, {order = #NHWC}> {
      %4 = VPU.Swish(%arg0) {beta_value = 1.0 : f64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x3072x576x8xf16, {order = #NHWC}> -> tensor<1x3072x576x8xf16, {order = #NHWC}>
      VPU.Yield %4
    }
    %5 = VPU.VerticalFusion (%1 as %arg0: tensor<1x9216x576x8xf16, {order = #NHWC}>, %0 as %arg1: tensor<1x9216x576x8xf16, {order = #NHWC}>) attributes {tilingStrategy = [1, 45, 1, 1]} -> tensor<1x9216x576x8xf16, {order = #NHWC}> {
      %6 = VPU.Swish(%arg0) {beta_value = 1.0 : f64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x9216x576x8xf16, {order = #NHWC}> -> tensor<1x9216x576x8xf16, {order = #NHWC}>
      %7 = VPU.NCE.Eltwise(%6, %arg1) {resultSegmentSizes = array<i32: 1, 0, 0, 0>, is_inplace = true, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, op_type = #VPU.eltwise_type<MULTIPLY>, ppe = #VPU.PPEStub<>} -> tensor<1x9216x576x8xf16, {order = #NHWC}>
      VPU.Yield %7
    }
    return %3, %5 : tensor<1x3072x576x8xf16, {order = #NHWC}>, tensor<1x9216x576x8xf16, {order = #NHWC}>
  }
}

// CHECK-LABEL: module @TiledConvolutionSlicesWithInterveningVF

// CHECK:     func.func nested @main_vf1
// CHECK:       [[CONV:%.+]] = VPU.NCE.Convolution
// CHECK:       [[SLICE0:%.+]] = VPU.Slice [[CONV]] [0, 18432, 0, 0] [1, 9216, 576, 8]
// CHECK:       [[SLICE1:%.+]] = VPU.Slice [[CONV]] [0, 9216, 0, 0] [1, 9216, 576, 8]
// CHECK:       [[SLICE2:%.+]] = VPU.Slice [[CONV]] [0, 0, 0, 0] [1, 3072, 576, 8]
// CHECK-NOT:   return
// CHECK-NOT: func.func nested
// CHECK:       [[VF0:%.+]] = VPU.VerticalFusion
// CHECK-SAME:    [[SLICE2]] as %arg{{[0-9]+}}
// CHECK-NOT:   return
// CHECK-NOT: func.func nested
// CHECK:       [[VF1:%.+]] = VPU.VerticalFusion
// CHECK-SAME:    [[SLICE1]] as %arg{{[0-9]+}}
// CHECK-SAME:    [[SLICE0]] as %arg{{[0-9]+}}
// CHECK:       return [[VF0]], [[VF1]]
// CHECK:     func.func @main
// CHECK:       [[OUTLINE:%[0-9]+]]:2 = call @main_vf1
// CHECK:       return [[OUTLINE]]#0, [[OUTLINE]]#1

// -----

module @SharedSmallActivation {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
      DataInfo "input" : tensor<1x16x4x4xf16>
      DataInfo "other" : tensor<1x16x4x4xf16>
    }
    outputsInfo : {
      DataInfo "other" : tensor<1x16x4x4xf16>
      DataInfo "first" : tensor<1x16x4x4xf16>
      DataInfo "second" : tensor<1x16x4x4xf16>
    }
  func.func @main(%input: tensor<1x16x4x4xf16>, %other: tensor<1x16x4x4xf16>) -> (tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) {
    %independent = VPU.VerticalFusion (%other as %arg: tensor<1x16x4x4xf16>) attributes {tilingStrategy = [1, 1, 2, 1]} -> tensor<1x16x4x4xf16> {
      %value = VPU.SoftMax(%arg) {axisInd = 1 : i64} : tensor<1x16x4x4xf16> -> tensor<1x16x4x4xf16>
      VPU.Yield %value
    }
    %shared = VPU.SoftMax(%input) {axisInd = 1 : i64} : tensor<1x16x4x4xf16> -> tensor<1x16x4x4xf16>
    %first = VPU.VerticalFusion (%shared as %arg: tensor<1x16x4x4xf16>) attributes {tilingStrategy = [1, 1, 2, 1]} -> tensor<1x16x4x4xf16> {
      %value = VPU.SoftMax(%arg) {axisInd = 1 : i64} : tensor<1x16x4x4xf16> -> tensor<1x16x4x4xf16>
      VPU.Yield %value
    }
    %second = VPU.VerticalFusion (%shared as %arg: tensor<1x16x4x4xf16>) attributes {tilingStrategy = [1, 1, 2, 1]} -> tensor<1x16x4x4xf16> {
      %value = VPU.SoftMax(%arg) {axisInd = 1 : i64} : tensor<1x16x4x4xf16> -> tensor<1x16x4x4xf16>
      VPU.Yield %value
    }
    return %independent, %first, %second : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>
  }
}

// CHECK-LABEL: module @SharedSmallActivation
// CHECK: func.func nested @main_vf1
// CHECK: VPU.VerticalFusion
// CHECK: return
// CHECK: func.func nested @main_vf2
// CHECK: [[SHARED:%.+]] = VPU.SoftMax
// CHECK: [[FIRST:%.+]] = VPU.VerticalFusion ([[SHARED]] as
// CHECK: [[SECOND:%.+]] = VPU.VerticalFusion ([[SHARED]] as
// CHECK: return [[FIRST]], [[SECOND]]
// CHECK-NOT: func.func nested
// CHECK: func.func @main
// CHECK: call @main_vf1
// CHECK: call @main_vf2
// CHECK-NOT: call
// CHECK: return

// -----

module @SharedActivationWithInterveningCompute {
  net.NetworkInfo entryPoint : @main
    inputsInfo : {
      DataInfo "input" : tensor<1x16x4x4xf16>
      DataInfo "other" : tensor<1x16x4x4xf16>
    }
    outputsInfo : {
      DataInfo "first" : tensor<1x16x4x4xf16>
      DataInfo "other" : tensor<1x16x4x4xf16>
      DataInfo "second" : tensor<1x16x4x4xf16>
    }
  func.func @main(%input: tensor<1x16x4x4xf16>, %other: tensor<1x16x4x4xf16>) -> (tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>) {
    %shared = VPU.SoftMax(%input) {axisInd = 1 : i64} : tensor<1x16x4x4xf16> -> tensor<1x16x4x4xf16>
    %first = VPU.VerticalFusion (%shared as %arg: tensor<1x16x4x4xf16>) attributes {tilingStrategy = [1, 1, 2, 1]} -> tensor<1x16x4x4xf16> {
      %value = VPU.SoftMax(%arg) {axisInd = 1 : i64} : tensor<1x16x4x4xf16> -> tensor<1x16x4x4xf16>
      VPU.Yield %value
    }
    %independent = VPU.VerticalFusion (%other as %arg: tensor<1x16x4x4xf16>) attributes {tilingStrategy = [1, 1, 2, 1]} -> tensor<1x16x4x4xf16> {
      %value = VPU.SoftMax(%arg) {axisInd = 1 : i64} : tensor<1x16x4x4xf16> -> tensor<1x16x4x4xf16>
      VPU.Yield %value
    }
    %second = VPU.VerticalFusion (%shared as %arg: tensor<1x16x4x4xf16>) attributes {tilingStrategy = [1, 1, 2, 1]} -> tensor<1x16x4x4xf16> {
      %value = VPU.SoftMax(%arg) {axisInd = 1 : i64} : tensor<1x16x4x4xf16> -> tensor<1x16x4x4xf16>
      VPU.Yield %value
    }
    return %first, %independent, %second : tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>, tensor<1x16x4x4xf16>
  }
}

// CHECK-LABEL: module @SharedActivationWithInterveningCompute
// CHECK: func.func nested @main_vf1
// CHECK: VPU.SoftMax
// CHECK: return
// CHECK: func.func nested @main_vf2
// CHECK: VPU.VerticalFusion
// CHECK: return
// CHECK: func.func nested @main_vf3
// CHECK: VPU.VerticalFusion
// CHECK: return
// CHECK: func.func nested @main_vf4
// CHECK: VPU.VerticalFusion
// CHECK: return
// CHECK-NOT: func.func nested
// CHECK: func.func @main
// CHECK: [[SHARED:%.+]] = call @main_vf1
// CHECK: call @main_vf2([[SHARED]])
// CHECK: call @main_vf3
// CHECK: call @main_vf4([[SHARED]])
// CHECK-NOT: call
// CHECK: return
