//
// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW" --vertical-fusion-tiling="enable-vertical-fusion-pipelining=true workload-management-mode=FWLM_V1_PAGES" %s | FileCheck %s
// REQUIRES: platform-NPU3720 || platform-NPU4000 || platform-NPU5010 || platform-NPU6010

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// CHECK-LABEL: @ReorderVFPipelinePattern
// CHECK-SAME: ([[ARG_0:%[^:]+]]: tensor<1x48x256x16xf16, {order = #NHWC}>,
// CHECK-SAME: [[ARG_1:%[^:]+]]: tensor<256x48x1x1xf16, {order = #NHWC}>,
// CHECK-SAME: [[ARG_2:%[^:]+]]: tensor<48x256x1x1xf16, {order = #NHWC}>)
func.func @ReorderVFPipelinePattern(
    %arg0: tensor<1x48x256x16xf16, {order = #NHWC}>,
    %arg1: tensor<256x48x1x1xf16, {order = #NHWC}>,
    %arg2: tensor<48x256x1x1xf16, {order = #NHWC}>) -> tensor<1x48x256x16xf16, {order = #NHWC}> {
    %0 = VPU.VerticalFusion (
            %arg0 as %arg3: tensor<1x48x256x16xf16, {order = #NHWC}>,
            %arg1 as %arg4: tensor<256x48x1x1xf16, {order = #NHWC}>,
            %arg2 as %arg6: tensor<48x256x1x1xf16, {order = #NHWC}>
            ) attributes {scenario = #VPU.vf_scenario<VF_PIPELINING>, tilingStrategy = [1, 1, 2, 1], vf_loop_index = 0}
                -> tensor<1x48x256x16xf16, {order = #NHWC}> {
      %1 = VPU.NCE.Convolution(%arg3, %arg4) rawFilterShape [256, 48, 1, 1] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
      ppe = #VPU.PPEStub<>,
       strides = [1, 1]} : tensor<1x48x256x16xf16, {order = #NHWC}>, tensor<256x48x1x1xf16, {order = #NHWC}> -> tensor<1x256x256x16xf16, {order = #NHWC}>
      %2 = VPU.SoftMax(%1) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x256x256x16xf16, {order = #NHWC}> -> tensor<1x256x256x16xf16, {order = #NHWC}>
      %3 = VPU.NCE.Convolution(%2, %arg6) rawFilterShape [48, 256, 1, 1] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEStub<>,
             strides = [1, 1]} : tensor<1x256x256x16xf16, {order = #NHWC}>, tensor<48x256x1x1xf16, {order = #NHWC}> -> tensor<1x48x256x16xf16, {order = #NHWC}>
      VPU.Yield %3
   }

   return %0: tensor<1x48x256x16xf16, {order = #NHWC}>

   // CHECK: [[SLICE_TILE0:%.+]] = VPU.Slice [[ARG_0]]
   //CHECK-SAME{LITERAL}: [0, 0, 0, 0] [1, 48, 128, 16]
   // CHECK: [[CONV_0_TILE0:%.+]] = VPU.NCE.Convolution([[SLICE_TILE0]], [[ARG_1]])
   // CHECK: [[SOFTMAX_TILE0:%.+]] = VPU.SoftMax([[CONV_0_TILE0]])

   // CHECK: [[SLICE_TILE1:%.+]] = VPU.Slice [[ARG_0]]
   //CHECK-SAME{LITERAL}: [0, 0, 128, 0] [1, 48, 128, 16]
   // CHECK: [[CONV_0_TILE1:%.+]] = VPU.NCE.Convolution([[SLICE_TILE1]], [[ARG_1]])
   // CHECK: [[CONV_1_TILE0:%.+]] = VPU.NCE.Convolution([[SOFTMAX_TILE0]], [[ARG_2]])
   // CHECK: [[SOFTMAX_TILE1:%.+]] = VPU.SoftMax([[CONV_0_TILE1]])
   // CHECK: [[CONV_1_TILE1:%.+]] = VPU.NCE.Convolution([[SOFTMAX_TILE1]], [[ARG_2]])
   // CHECK: [[CONCAT:%.+]] = VPU.Concat([[CONV_1_TILE0]], [[CONV_1_TILE1]])

   // CHECK: return [[CONCAT]] : tensor<1x48x256x16xf16, {order = #NHWC}>
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// CHECK-LABEL: @VfTilingWithAbs
// CHECK-SAME:      [[INPUT:%.+]]: tensor<1x32x48x48xf16, {order = #NHWC}>
func.func @VfTilingWithAbs(%arg0: tensor<1x32x48x48xf16, {order = #NHWC}>) -> tensor<1x32x48x48xf16, {order = #NHWC}> {
   %0 = VPU.VerticalFusion (%arg0 as %arg1: tensor<1x32x48x48xf16, {order = #NHWC}>) attributes {scenario = #VPU.vf_scenario<FULL_PREFETCHING>, tilingStrategy = [1, 1, 2, 1], vf_loop_index = 0} -> tensor<1x32x48x48xf16, {order = #NHWC}> {
      %1 = VPU.Abs(%arg1) {multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x32x48x48xf16, {order = #NHWC}> -> tensor<1x32x48x48xf16, {order = #NHWC}>
      %2 = VPU.NCE.Eltwise(%1, %1)
         {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, op_type = #VPU.eltwise_type<ADD>, ppe = #VPU.PPEStub<>} -> tensor<1x32x48x48xf16, {order = #NHWC}>
      VPU.Yield %2
   }
   return %0 : tensor<1x32x48x48xf16, {order = #NHWC}>

   // CHECK:         [[SLICE_ARG_0:%.+]] = VPU.Slice [[INPUT]] [0, 0, 0, 0] [1, 32, 24, 48]
   // CHECK:         [[ABS_0:%.+]] = VPU.Abs([[SLICE_ARG_0]]) {loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 0>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, vf_loop_index = 1 : i64, vf_loop_tile_index = 0 : i64}
   // CHECK-SAME:        tensor<1x32x24x48xf16, {order = #NHWC}> -> tensor<1x32x24x48xf16, {order = #NHWC}>
   // CHECK:         [[ELTWISE_0:%.+]] = VPU.NCE.Eltwise([[ABS_0]], [[ABS_0]]){{.*}} {loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 0>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, op_type = #VPU.eltwise_type<ADD>, ppe = #VPU.PPEStub<>, resultSegmentSizes = array<i32: 1, 0, 0, 0>, vf_loop_index = 1 : i64, vf_loop_tile_index = 0 : i64}
   // CHECK-SAME:        tensor<1x32x24x48xf16, {order = #NHWC}>
   // CHECK:         [[SLICE_ARG_1:%.+]] = VPU.Slice [[INPUT]] [0, 0, 24, 0] [1, 32, 24, 48]
   // CHECK:         [[ABS_1:%.+]] = VPU.Abs([[SLICE_ARG_1]]) {loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 1>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, vf_loop_index = 1 : i64, vf_loop_tile_index = 1 : i64}
   // CHECK-SAME:        tensor<1x32x24x48xf16, {order = #NHWC}> -> tensor<1x32x24x48xf16, {order = #NHWC}>
   // CHECK:         [[ELTWISE_1:%.+]] = VPU.NCE.Eltwise([[ABS_1]], [[ABS_1]]){{.*}} {loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 1>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, op_type = #VPU.eltwise_type<ADD>, ppe = #VPU.PPEStub<>, resultSegmentSizes = array<i32: 1, 0, 0, 0>, vf_loop_index = 1 : i64, vf_loop_tile_index = 1 : i64}
   // CHECK-SAME:        tensor<1x32x24x48xf16, {order = #NHWC}>
   // CHECK:         [[CONCAT:%.+]] = VPU.Concat([[ELTWISE_0]], [[ELTWISE_1]])
   // CHECK-SAME{LITERAL}:  {static_offsets = [[0, 0, 0, 0], [0, 0, 24, 0]]}
   // CHECK-SAME:        tensor<1x32x24x48xf16, {order = #NHWC}>, tensor<1x32x24x48xf16, {order = #NHWC}> -> tensor<1x32x48x48xf16, {order = #NHWC}>
   // CHECK:         return [[CONCAT]] : tensor<1x32x48x48xf16, {order = #NHWC}>
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// CHECK-LABEL: @VfTilingWithPRelu
// CHECK-SAME:      [[INPUT:%.+]]: tensor<1x32x48x48xf16, {order = #NHWC}>
func.func @VfTilingWithPRelu(%arg0: tensor<1x32x48x48xf16, {order = #NHWC}>) -> tensor<1x32x48x48xf16, {order = #NHWC}> {
   %cst = const.Declare tensor<1x32x1x1xf16, {order = #NHWC}> = dense<[1.0, 2.0, 3.0, 4.0, 5.0]> : tensor<5xf16>, [#const.Reshape<[1, 5, 1, 1]>, #const.Reorder<#NHWC>, #const.PadWithZero<[0, 0, 0, 0], [0, 27, 0, 0]>]

   %0 = VPU.VerticalFusion (%arg0 as %arg1: tensor<1x32x48x48xf16, {order = #NHWC}>, %cst as %arg2: tensor<1x32x1x1xf16, {order = #NHWC}>) attributes {scenario = #VPU.vf_scenario<FULL_PREFETCHING>, tilingStrategy = [1, 1, 2, 1], vf_loop_index = 0} -> tensor<1x32x48x48xf16, {order = #NHWC}> {
      %1 = VPU.PRelu(%arg1, %arg2) {multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x32x48x48xf16, {order = #NHWC}>, tensor<1x32x1x1xf16, {order = #NHWC}> -> tensor<1x32x48x48xf16, {order = #NHWC}>
      %2 = VPU.NCE.Eltwise(%1, %1)
         {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, op_type = #VPU.eltwise_type<ADD>, ppe = #VPU.PPEStub<>} -> tensor<1x32x48x48xf16, {order = #NHWC}>
      VPU.Yield %2
   }
   return %0 : tensor<1x32x48x48xf16, {order = #NHWC}>

   // CHECK-DAG: [[CST:%.+]] = const.Declare
   // CHECK-SAME:       tensor<1x32x1x1xf16, {order = #NHWC}> = dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00]> : tensor<5xf16>, [#const.Reshape<[1, 5, 1, 1]>, #const.Reorder<#NHWC>, #const.PadWithZero<[0, 0, 0, 0], [0, 27, 0, 0]>]
   // CHECK:         [[SLICE_ARG_0:%.+]] = VPU.Slice [[INPUT]] [0, 0, 0, 0] [1, 32, 24, 48]
   // CHECK:         [[PRELU_0:%.+]] = VPU.PRelu([[SLICE_ARG_0]], [[CST]]) {loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 0>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, vf_loop_index = 1 : i64, vf_loop_tile_index = 0 : i64}
   // CHECK-SAME:        tensor<1x32x24x48xf16, {order = #NHWC}>, tensor<1x32x1x1xf16, {order = #NHWC}> -> tensor<1x32x24x48xf16, {order = #NHWC}>
   // CHECK:         [[ELTWISE_0:%.+]] = VPU.NCE.Eltwise([[PRELU_0]], [[PRELU_0]]){{.*}} {loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 0>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, op_type = #VPU.eltwise_type<ADD>, ppe = #VPU.PPEStub<>, resultSegmentSizes = array<i32: 1, 0, 0, 0>, vf_loop_index = 1 : i64, vf_loop_tile_index = 0 : i64}
   // CHECK-SAME:        tensor<1x32x24x48xf16, {order = #NHWC}>
   // CHECK:         [[SLICE_ARG_1:%.+]] = VPU.Slice [[INPUT]] [0, 0, 24, 0] [1, 32, 24, 48]
   // CHECK:         [[PRELU_1:%.+]] = VPU.PRelu([[SLICE_ARG_1]], [[CST]]) {loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 1>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, vf_loop_index = 1 : i64, vf_loop_tile_index = 1 : i64}
   // CHECK-SAME:        tensor<1x32x24x48xf16, {order = #NHWC}>, tensor<1x32x1x1xf16, {order = #NHWC}> -> tensor<1x32x24x48xf16, {order = #NHWC}>
   // CHECK:         [[ELTWISE_1:%.+]] = VPU.NCE.Eltwise([[PRELU_1]], [[PRELU_1]]){{.*}} {loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 1>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, op_type = #VPU.eltwise_type<ADD>, ppe = #VPU.PPEStub<>, resultSegmentSizes = array<i32: 1, 0, 0, 0>, vf_loop_index = 1 : i64, vf_loop_tile_index = 1 : i64}
   // CHECK-SAME:        tensor<1x32x24x48xf16, {order = #NHWC}>
   // CHECK:         [[CONCAT:%.+]] = VPU.Concat([[ELTWISE_0]], [[ELTWISE_1]])
   // CHECK-SAME{LITERAL}:  {static_offsets = [[0, 0, 0, 0], [0, 0, 24, 0]]}
   // CHECK-SAME:        tensor<1x32x24x48xf16, {order = #NHWC}>, tensor<1x32x24x48xf16, {order = #NHWC}> -> tensor<1x32x48x48xf16, {order = #NHWC}>
   // CHECK:         return [[CONCAT]] : tensor<1x32x48x48xf16, {order = #NHWC}>
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

!qElemType = !quant.uniform<u8:f16, 0.00565029593075023:128>
!qElemType1 = !quant.uniform<u8:f16, 0.013744638480392157:128>
!qElemType2 = !quant.uniform<u8:f16, 0.04372939495922859:128>

// CHECK-LABEL: @VfTilingWithQuantizeCast
// CHECK-SAME:      [[INPUT_0:%.+]]: tensor<1x48x48x4x!qElemType, {order = #NHWC}>
// CHECK-SAME:      [[INPUT_1:%.+]]: tensor<4096x48x1x1x!qElemType1, {order = #NHWC}>

func.func @VfTilingWithQuantizeCast(%arg0: tensor<1x48x48x4x!qElemType, {order = #NHWC}>, %arg1: tensor<4096x48x1x1x!qElemType1, {order = #NHWC}>) -> tensor<1x4096x48x4xf16, {order = #NHWC}> {
   %0 = VPU.VerticalFusion (%arg0 as %arg2: tensor<1x48x48x4x!qElemType, {order = #NHWC}>, %arg1 as %arg3: tensor<4096x48x1x1x!qElemType1, {order = #NHWC}>) attributes {scenario = #VPU.vf_scenario<VF_PIPELINING>, tilingStrategy = [1, 1, 2, 1], vf_loop_index = 0} -> tensor<1x4096x48x4xf16, {order = #NHWC}> {
     %1 = VPU.QuantizeCast(%arg2) {dstElemType = !qElemType2} : tensor<1x48x48x4x!qElemType, {order = #NHWC}> -> tensor<1x48x48x4x!qElemType2, {order = #NHWC}>
     %2 = VPU.NCE.Convolution(%1, %arg3) rawFilterShape [4096, 48, 1, 1] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>,  strides = [1, 1]} : tensor<1x48x48x4x!qElemType2, {order = #NHWC}>, tensor<4096x48x1x1x!qElemType1, {order = #NHWC}> -> tensor<1x4096x48x4xf16, {order = #NHWC}>
     %3 = VPU.SoftMax(%2) {axisInd = 1 : i64, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>} : tensor<1x4096x48x4xf16, {order = #NHWC}> -> tensor<1x4096x48x4xf16, {order = #NHWC}>
     VPU.Yield %3
   }
   return %0 : tensor<1x4096x48x4xf16, {order = #NHWC}>

   // CHECK:         [[SLICE_ARG_0:%.+]] = VPU.Slice [[INPUT_0]] [0, 0, 0, 0] [1, 48, 24, 4]
   // CHECK:         [[CAST_0:%.+]] = VPU.QuantizeCast([[SLICE_ARG_0]])
   // CHECK-SAME:             {dstElemType = !qElemType2, loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 0>}, vf_loop_index = 1 : i64, vf_loop_tile_index = 0 : i64} : tensor<1x48x24x4x!qElemType, {order = #NHWC}> -> tensor<1x48x24x4x!qElemType2, {order = #NHWC}>
   // CHECK:         [[CONV_0:%.+]] = VPU.NCE.Convolution([[CAST_0]], [[INPUT_1]]) rawFilterShape [4096, 48, 1, 1] {loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 0>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>,
    // CHECK-SAME:    strides = [1, 1], vf_loop_index = 1 : i64, vf_loop_tile_index = 0 : i64} : tensor<1x48x24x4x!qElemType2, {order = #NHWC}>, tensor<4096x48x1x1x!qElemType1, {order = #NHWC}> -> tensor<1x4096x24x4xf16, {order = #NHWC}>
   // CHECK:         [[SOFTMAX_0:%.+]] = VPU.SoftMax([[CONV_0]])
   // CHECK-SAME:             {axisInd = 1 : i64, loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 0>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, vf_loop_index = 1 : i64, vf_loop_tile_index = 0 : i64} : tensor<1x4096x24x4xf16, {order = #NHWC}> -> tensor<1x4096x24x4xf16, {order = #NHWC}>
   // CHECK:         [[SLICE_ARG_1:%.+]] = VPU.Slice [[INPUT_0]] [0, 0, 24, 0] [1, 48, 24, 4]
   // CHECK:         [[CAST_1:%.+]] = VPU.QuantizeCast([[SLICE_ARG_1]])
   // CHECK-SAME:             {dstElemType = !qElemType2, loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 1>}, vf_loop_index = 1 : i64, vf_loop_tile_index = 1 : i64} : tensor<1x48x24x4x!qElemType, {order = #NHWC}> -> tensor<1x48x24x4x!qElemType2, {order = #NHWC}>
   // CHECK:         [[CONV_1:%.+]] = VPU.NCE.Convolution([[CAST_1]], [[INPUT_1]]) rawFilterShape [4096, 48, 1, 1] {loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 1>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>, ppe = #VPU.PPEStub<>,
    // CHECK-SAME:    strides = [1, 1], vf_loop_index = 1 : i64, vf_loop_tile_index = 1 : i64} : tensor<1x48x24x4x!qElemType2, {order = #NHWC}>, tensor<4096x48x1x1x!qElemType1, {order = #NHWC}> -> tensor<1x4096x24x4xf16, {order = #NHWC}>
   // CHECK:         [[SOFTMAX_1:%.+]] = VPU.SoftMax([[CONV_1]])
   // CHECK-SAME:             {axisInd = 1 : i64, loop_tile_coord = {axes = array<i64: 2>, indices = array<i64: 1>}, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>, vf_loop_index = 1 : i64, vf_loop_tile_index = 1 : i64} : tensor<1x4096x24x4xf16, {order = #NHWC}> -> tensor<1x4096x24x4xf16, {order = #NHWC}>
   // CHECK:         [[CONCAT:%.+]] = VPU.Concat([[SOFTMAX_0]], [[SOFTMAX_1]])
   // CHECK:         return [[CONCAT]] : tensor<1x4096x48x4xf16, {order = #NHWC}>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

!qElemType = !quant.uniform<u2:f16, 1.000000e+00>

// DynamicDequantize is tiled over channels only, Convolution over channels and height. The DynamicDequantize of the
// next channel tile is placed right after the first Convolution of the current one, so it is executed on SHAVE in
// parallel with the rest of the Convolutions on DPU. The producer keeps the index of the first tile which uses it.

// CHECK-LABEL: @DynamicDequantConvPipelinedOrder
// CHECK-SAME:      [[WEIGHTS:%[^:]+]]: tensor<1x2x288x64x!qElemType>
// CHECK-SAME:      [[SCALE:%[^:]+]]: tensor<1x288x2x1xf16>
// CHECK-SAME:      [[ZP:%[^:]+]]: tensor<1x288x2x1xui2>
// CHECK-SAME:      [[INPUT:%[^:]+]]: tensor<1x128x4x8xf16, {order = #NHWC}>
func.func @DynamicDequantConvPipelinedOrder(
        %weights: tensor<1x2x288x64x!qElemType>,
        %scale: tensor<1x288x2x1xf16>,
        %zp: tensor<1x288x2x1xui2>,
        %input: tensor<1x128x4x8xf16, {order = #NHWC}>) -> tensor<1x288x4x8xf16, {order = #NHWC}> {
    %0 = VPU.VerticalFusion (
            %weights as %arg0: tensor<1x2x288x64x!qElemType>,
            %scale as %arg1: tensor<1x288x2x1xf16>,
            %zp as %arg2: tensor<1x288x2x1xui2>,
            %input as %arg3: tensor<1x128x4x8xf16, {order = #NHWC}>)
            attributes {scenario = #VPU.vf_scenario<VF_DPU_SHV_DOUBLE_BUFFERING>, tilingStrategy = [1, 3, 2, 1], vf_loop_index = 0}
            -> tensor<1x288x4x8xf16, {order = #NHWC}> {
        %1 = VPU.MemPermute(%arg0) {dst_order = #NCHW, mem_perm = #NHCW, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>}
                : tensor<1x2x288x64x!qElemType> -> tensor<1x288x2x64x!qElemType>
        %2 = VPU.DynamicDequantize(%1, %arg1, %arg2) {dstElemType = f16, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>}
                : tensor<1x288x2x64x!qElemType>, tensor<1x288x2x1xf16>, tensor<1x288x2x1xui2> -> tensor<1x288x2x64xf16>
        %3 = VPU.AffineReshape(%2) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [288, 128, 1, 1]}
                : tensor<1x288x2x64xf16> -> tensor<288x128x1x1xf16>
        %4 = VPU.PermuteCast(%3) {dst_order = #NHWC, mem_perm = #NHWC}
                : tensor<288x128x1x1xf16> -> tensor<288x128x1x1xf16, {order = #NHWC}>
        %5 = VPU.NCE.Convolution(%arg3, %4) rawFilterShape [288, 128, 1, 1] {
                multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
                pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
                ppe = #VPU.PPEStub<>,
                resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]}
                : tensor<1x128x4x8xf16, {order = #NHWC}>, tensor<288x128x1x1xf16, {order = #NHWC}>
                -> tensor<1x288x4x8xf16, {order = #NHWC}>
        VPU.Yield %5
    }
    return %0 : tensor<1x288x4x8xf16, {order = #NHWC}>

    // Channel tile 0
    // CHECK:       [[W_SLICE_0:%.+]] = VPU.Slice [[WEIGHTS]] [0, 0, 0, 0] [1, 2, 96, 64]
    // CHECK:       [[PERMUTE_0:%.+]] = VPU.MemPermute([[W_SLICE_0]])
    // CHECK-SAME:      vf_loop_tile_index = 0
    // CHECK:       [[DQ_0:%.+]] = VPU.DynamicDequantize([[PERMUTE_0]],
    // CHECK-SAME:      vf_loop_tile_index = 0
    // CHECK:       [[RESHAPE_0:%.+]] = VPU.AffineReshape([[DQ_0]])
    // CHECK:       [[CONV_W_0:%.+]] = VPU.PermuteCast([[RESHAPE_0]])
    // CHECK:       [[IN_00:%.+]] = VPU.Slice [[INPUT]] [0, 0, 0, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_00:%.+]] = VPU.NCE.Convolution([[IN_00]], [[CONV_W_0]])
    // CHECK-SAME:      vf_loop_tile_index = 0

    // Channel tile 1 weights are dequantized in parallel with Convolution of tile [0, 1]
    // CHECK:       [[W_SLICE_1:%.+]] = VPU.Slice [[WEIGHTS]] [0, 0, 96, 0] [1, 2, 96, 64]
    // CHECK:       [[PERMUTE_1:%.+]] = VPU.MemPermute([[W_SLICE_1]])
    // CHECK-SAME:      vf_loop_tile_index = 2
    // CHECK:       [[DQ_1:%.+]] = VPU.DynamicDequantize([[PERMUTE_1]],
    // CHECK-SAME:      vf_loop_tile_index = 2
    // CHECK:       [[IN_01:%.+]] = VPU.Slice [[INPUT]] [0, 0, 2, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_01:%.+]] = VPU.NCE.Convolution([[IN_01]], [[CONV_W_0]])
    // CHECK-SAME:      vf_loop_tile_index = 1

    // Channel tile 1
    // CHECK:       [[RESHAPE_1:%.+]] = VPU.AffineReshape([[DQ_1]])
    // CHECK:       [[CONV_W_1:%.+]] = VPU.PermuteCast([[RESHAPE_1]])
    // CHECK:       [[IN_10:%.+]] = VPU.Slice [[INPUT]] [0, 0, 0, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_10:%.+]] = VPU.NCE.Convolution([[IN_10]], [[CONV_W_1]])
    // CHECK-SAME:      vf_loop_tile_index = 2

    // Channel tile 2 weights are dequantized in parallel with Convolution of tile [1, 1]
    // CHECK:       [[W_SLICE_2:%.+]] = VPU.Slice [[WEIGHTS]] [0, 0, 192, 0] [1, 2, 96, 64]
    // CHECK:       [[PERMUTE_2:%.+]] = VPU.MemPermute([[W_SLICE_2]])
    // CHECK-SAME:      vf_loop_tile_index = 4
    // CHECK:       [[DQ_2:%.+]] = VPU.DynamicDequantize([[PERMUTE_2]],
    // CHECK-SAME:      vf_loop_tile_index = 4
    // CHECK:       [[IN_11:%.+]] = VPU.Slice [[INPUT]] [0, 0, 2, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_11:%.+]] = VPU.NCE.Convolution([[IN_11]], [[CONV_W_1]])
    // CHECK-SAME:      vf_loop_tile_index = 3

    // Channel tile 2
    // CHECK:       [[RESHAPE_2:%.+]] = VPU.AffineReshape([[DQ_2]])
    // CHECK:       [[CONV_W_2:%.+]] = VPU.PermuteCast([[RESHAPE_2]])
    // CHECK:       [[IN_20:%.+]] = VPU.Slice [[INPUT]] [0, 0, 0, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_20:%.+]] = VPU.NCE.Convolution([[IN_20]], [[CONV_W_2]])
    // CHECK:       [[IN_21:%.+]] = VPU.Slice [[INPUT]] [0, 0, 2, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_21:%.+]] = VPU.NCE.Convolution([[IN_21]], [[CONV_W_2]])

    // CHECK:       [[CONCAT:%.+]] = VPU.Concat([[CONV_00]], [[CONV_01]], [[CONV_10]], [[CONV_11]], [[CONV_20]], [[CONV_21]])
    // CHECK-SAME{LITERAL}: {static_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 96, 0, 0], [0, 96, 2, 0], [0, 192, 0, 0], [0, 192, 2, 0]]}
    // CHECK:       return [[CONCAT]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

!qElemType = !quant.uniform<u2:f16, 1.000000e+00>

// Two DynamicDequantize -> Convolution chains accumulated by Eltwise are executed chain by chain inside the channel
// tile. The DynamicDequantize of the next chain is placed right after the first Convolution of the previous one.

// CHECK-LABEL: @DynamicDequantConvChainsPipelinedOrder
// CHECK-SAME:      [[WEIGHTS_A:%[^:]+]]: tensor<1x2x192x64x!qElemType>
// CHECK-SAME:      [[SCALE_A:%[^:]+]]: tensor<1x192x2x1xf16>
// CHECK-SAME:      [[ZP_A:%[^:]+]]: tensor<1x192x2x1xui2>
// CHECK-SAME:      [[INPUT_A:%[^:]+]]: tensor<1x128x4x8xf16, {order = #NHWC}>
// CHECK-SAME:      [[WEIGHTS_B:%[^:]+]]: tensor<1x2x192x64x!qElemType>
// CHECK-SAME:      [[SCALE_B:%[^:]+]]: tensor<1x192x2x1xf16>
// CHECK-SAME:      [[ZP_B:%[^:]+]]: tensor<1x192x2x1xui2>
// CHECK-SAME:      [[INPUT_B:%[^:]+]]: tensor<1x128x4x8xf16, {order = #NHWC}>
func.func @DynamicDequantConvChainsPipelinedOrder(
        %weights0: tensor<1x2x192x64x!qElemType>, %scale0: tensor<1x192x2x1xf16>, %zp0: tensor<1x192x2x1xui2>,
        %input0: tensor<1x128x4x8xf16, {order = #NHWC}>,
        %weights1: tensor<1x2x192x64x!qElemType>, %scale1: tensor<1x192x2x1xf16>, %zp1: tensor<1x192x2x1xui2>,
        %input1: tensor<1x128x4x8xf16, {order = #NHWC}>) -> tensor<1x192x4x8xf16, {order = #NHWC}> {
    %0 = VPU.VerticalFusion (
            %weights0 as %arg0: tensor<1x2x192x64x!qElemType>,
            %scale0 as %arg1: tensor<1x192x2x1xf16>,
            %zp0 as %arg2: tensor<1x192x2x1xui2>,
            %input0 as %arg3: tensor<1x128x4x8xf16, {order = #NHWC}>,
            %weights1 as %arg4: tensor<1x2x192x64x!qElemType>,
            %scale1 as %arg5: tensor<1x192x2x1xf16>,
            %zp1 as %arg6: tensor<1x192x2x1xui2>,
            %input1 as %arg7: tensor<1x128x4x8xf16, {order = #NHWC}>)
            attributes {scenario = #VPU.vf_scenario<VF_DPU_SHV_DOUBLE_BUFFERING>, tilingStrategy = [1, 2, 2, 1], vf_loop_index = 0}
            -> tensor<1x192x4x8xf16, {order = #NHWC}> {
        %1 = VPU.MemPermute(%arg0) {dst_order = #NCHW, mem_perm = #NHCW, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>}
                : tensor<1x2x192x64x!qElemType> -> tensor<1x192x2x64x!qElemType>
        %2 = VPU.DynamicDequantize(%1, %arg1, %arg2) {dstElemType = f16, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>}
                : tensor<1x192x2x64x!qElemType>, tensor<1x192x2x1xf16>, tensor<1x192x2x1xui2> -> tensor<1x192x2x64xf16>
        %3 = VPU.AffineReshape(%2) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [192, 128, 1, 1]}
                : tensor<1x192x2x64xf16> -> tensor<192x128x1x1xf16>
        %4 = VPU.PermuteCast(%3) {dst_order = #NHWC, mem_perm = #NHWC}
                : tensor<192x128x1x1xf16> -> tensor<192x128x1x1xf16, {order = #NHWC}>
        %5 = VPU.NCE.Convolution(%arg3, %4) rawFilterShape [192, 128, 1, 1] {
                multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
                pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
                ppe = #VPU.PPEStub<>,
                resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]}
                : tensor<1x128x4x8xf16, {order = #NHWC}>, tensor<192x128x1x1xf16, {order = #NHWC}>
                -> tensor<1x192x4x8xf16, {order = #NHWC}>
        %6 = VPU.MemPermute(%arg4) {dst_order = #NCHW, mem_perm = #NHCW, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>}
                : tensor<1x2x192x64x!qElemType> -> tensor<1x192x2x64x!qElemType>
        %7 = VPU.DynamicDequantize(%6, %arg5, %arg6) {dstElemType = f16, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>}
                : tensor<1x192x2x64x!qElemType>, tensor<1x192x2x1xf16>, tensor<1x192x2x1xui2> -> tensor<1x192x2x64xf16>
        %8 = VPU.AffineReshape(%7) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [192, 128, 1, 1]}
                : tensor<1x192x2x64xf16> -> tensor<192x128x1x1xf16>
        %9 = VPU.PermuteCast(%8) {dst_order = #NHWC, mem_perm = #NHWC}
                : tensor<192x128x1x1xf16> -> tensor<192x128x1x1xf16, {order = #NHWC}>
        %10 = VPU.NCE.Convolution(%arg7, %9) rawFilterShape [192, 128, 1, 1] {
                multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
                pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
                ppe = #VPU.PPEStub<>,
                resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]}
                : tensor<1x128x4x8xf16, {order = #NHWC}>, tensor<192x128x1x1xf16, {order = #NHWC}>
                -> tensor<1x192x4x8xf16, {order = #NHWC}>
        %11 = VPU.NCE.Eltwise(%5, %10) {
                is_inplace = true,
                multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
                op_type = #VPU.eltwise_type<ADD>,
                ppe = #VPU.PPEStub<>,
                resultSegmentSizes = array<i32: 1, 0, 0, 0>}
                -> tensor<1x192x4x8xf16, {order = #NHWC}>
        VPU.Yield %11
    }
    return %0 : tensor<1x192x4x8xf16, {order = #NHWC}>

    // Channel tile 0, chain A
    // CHECK:       [[W_SLICE_A0:%.+]] = VPU.Slice [[WEIGHTS_A]] [0, 0, 0, 0] [1, 2, 96, 64]
    // CHECK:       [[PERMUTE_A0:%.+]] = VPU.MemPermute([[W_SLICE_A0]])
    // CHECK:       [[DQ_A0:%.+]] = VPU.DynamicDequantize([[PERMUTE_A0]],
    // CHECK-SAME:      vf_loop_tile_index = 0
    // CHECK:       [[RESHAPE_A0:%.+]] = VPU.AffineReshape([[DQ_A0]])
    // CHECK:       [[CONV_W_A0:%.+]] = VPU.PermuteCast([[RESHAPE_A0]])
    // CHECK:       [[IN_A00:%.+]] = VPU.Slice [[INPUT_A]] [0, 0, 0, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_A00:%.+]] = VPU.NCE.Convolution([[IN_A00]], [[CONV_W_A0]])

    // Chain B weights are dequantized in parallel with Convolution A of tile [0, 1]
    // CHECK:       [[W_SLICE_B0:%.+]] = VPU.Slice [[WEIGHTS_B]] [0, 0, 0, 0] [1, 2, 96, 64]
    // CHECK:       [[PERMUTE_B0:%.+]] = VPU.MemPermute([[W_SLICE_B0]])
    // CHECK:       [[DQ_B0:%.+]] = VPU.DynamicDequantize([[PERMUTE_B0]],
    // CHECK-SAME:      vf_loop_tile_index = 0
    // CHECK:       [[IN_A01:%.+]] = VPU.Slice [[INPUT_A]] [0, 0, 2, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_A01:%.+]] = VPU.NCE.Convolution([[IN_A01]], [[CONV_W_A0]])

    // Channel tile 0, chain B
    // CHECK:       [[RESHAPE_B0:%.+]] = VPU.AffineReshape([[DQ_B0]])
    // CHECK:       [[CONV_W_B0:%.+]] = VPU.PermuteCast([[RESHAPE_B0]])
    // CHECK:       [[IN_B00:%.+]] = VPU.Slice [[INPUT_B]] [0, 0, 0, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_B00:%.+]] = VPU.NCE.Convolution([[IN_B00]], [[CONV_W_B0]])
    // CHECK:       [[ADD_00:%.+]] = VPU.NCE.Eltwise([[CONV_A00]], [[CONV_B00]])

    // Channel tile 1 chain A weights are dequantized in parallel with Convolution B of tile [0, 1]
    // CHECK:       [[W_SLICE_A1:%.+]] = VPU.Slice [[WEIGHTS_A]] [0, 0, 96, 0] [1, 2, 96, 64]
    // CHECK:       [[PERMUTE_A1:%.+]] = VPU.MemPermute([[W_SLICE_A1]])
    // CHECK:       [[DQ_A1:%.+]] = VPU.DynamicDequantize([[PERMUTE_A1]],
    // CHECK-SAME:      vf_loop_tile_index = 2
    // CHECK:       [[IN_B01:%.+]] = VPU.Slice [[INPUT_B]] [0, 0, 2, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_B01:%.+]] = VPU.NCE.Convolution([[IN_B01]], [[CONV_W_B0]])
    // CHECK:       [[ADD_01:%.+]] = VPU.NCE.Eltwise([[CONV_A01]], [[CONV_B01]])

    // Channel tile 1, chain A
    // CHECK:       [[RESHAPE_A1:%.+]] = VPU.AffineReshape([[DQ_A1]])
    // CHECK:       [[CONV_W_A1:%.+]] = VPU.PermuteCast([[RESHAPE_A1]])
    // CHECK:       [[IN_A10:%.+]] = VPU.Slice [[INPUT_A]] [0, 0, 0, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_A10:%.+]] = VPU.NCE.Convolution([[IN_A10]], [[CONV_W_A1]])

    // Channel tile 1 chain B weights are dequantized in parallel with Convolution A of tile [1, 1]
    // CHECK:       [[W_SLICE_B1:%.+]] = VPU.Slice [[WEIGHTS_B]] [0, 0, 96, 0] [1, 2, 96, 64]
    // CHECK:       [[PERMUTE_B1:%.+]] = VPU.MemPermute([[W_SLICE_B1]])
    // CHECK:       [[DQ_B1:%.+]] = VPU.DynamicDequantize([[PERMUTE_B1]],
    // CHECK-SAME:      vf_loop_tile_index = 2
    // CHECK:       [[IN_A11:%.+]] = VPU.Slice [[INPUT_A]] [0, 0, 2, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_A11:%.+]] = VPU.NCE.Convolution([[IN_A11]], [[CONV_W_A1]])

    // Channel tile 1, chain B
    // CHECK:       [[RESHAPE_B1:%.+]] = VPU.AffineReshape([[DQ_B1]])
    // CHECK:       [[CONV_W_B1:%.+]] = VPU.PermuteCast([[RESHAPE_B1]])
    // CHECK:       [[IN_B10:%.+]] = VPU.Slice [[INPUT_B]] [0, 0, 0, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_B10:%.+]] = VPU.NCE.Convolution([[IN_B10]], [[CONV_W_B1]])
    // CHECK:       [[ADD_10:%.+]] = VPU.NCE.Eltwise([[CONV_A10]], [[CONV_B10]])
    // CHECK:       [[IN_B11:%.+]] = VPU.Slice [[INPUT_B]] [0, 0, 2, 0] [1, 128, 2, 8]
    // CHECK:       [[CONV_B11:%.+]] = VPU.NCE.Convolution([[IN_B11]], [[CONV_W_B1]])
    // CHECK:       [[ADD_11:%.+]] = VPU.NCE.Eltwise([[CONV_A11]], [[CONV_B11]])

    // CHECK:       [[CONCAT:%.+]] = VPU.Concat([[ADD_00]], [[ADD_01]], [[ADD_10]], [[ADD_11]])
    // CHECK-SAME{LITERAL}: {static_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 96, 0, 0], [0, 96, 2, 0]]}
    // CHECK:       return [[CONCAT]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// MemPermute of the weights is tiled over channels only, Convolution over channels and height. The MemPermute of the
// next channel tile does not fit into CMX together with the double buffered Convolution tiles, so it is placed after
// the last Convolution of the current channel tile instead of being executed in parallel with them.

// CHECK-LABEL: @MemPermuteConvPostponedOrder
// CHECK-SAME:      [[WEIGHTS:%[^:]+]]: tensor<1x8x512x128xf16>
// CHECK-SAME:      [[INPUT:%[^:]+]]: tensor<1x1024x8x32xf16, {order = #NHWC}>
func.func @MemPermuteConvPostponedOrder(
        %weights: tensor<1x8x512x128xf16>,
        %input: tensor<1x1024x8x32xf16, {order = #NHWC}>) -> tensor<1x512x8x32xf16, {order = #NHWC}> {
    %0 = VPU.VerticalFusion (
            %weights as %arg0: tensor<1x8x512x128xf16>,
            %input as %arg1: tensor<1x1024x8x32xf16, {order = #NHWC}>)
            attributes {scenario = #VPU.vf_scenario<VF_DPU_SHV_DOUBLE_BUFFERING>, tilingStrategy = [1, 2, 2, 1], vf_loop_index = 0}
            -> tensor<1x512x8x32xf16, {order = #NHWC}> {
        %1 = VPU.MemPermute(%arg0) {dst_order = #NCHW, mem_perm = #NHCW}
                : tensor<1x8x512x128xf16> -> tensor<1x512x8x128xf16>
        %2 = VPU.AffineReshape(%1) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [512, 1024, 1, 1]}
                : tensor<1x512x8x128xf16> -> tensor<512x1024x1x1xf16>
        %3 = VPU.PermuteCast(%2) {dst_order = #NHWC, mem_perm = #NHWC}
                : tensor<512x1024x1x1xf16> -> tensor<512x1024x1x1xf16, {order = #NHWC}>
        %4 = VPU.NCE.Convolution(%arg1, %3) rawFilterShape [512, 1024, 1, 1] {
                pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
                ppe = #VPU.PPEStub<>,
                resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]}
                : tensor<1x1024x8x32xf16, {order = #NHWC}>, tensor<512x1024x1x1xf16, {order = #NHWC}>
                -> tensor<1x512x8x32xf16, {order = #NHWC}>
        VPU.Yield %4
    }
    return %0 : tensor<1x512x8x32xf16, {order = #NHWC}>

    // Channel tile 0
    // CHECK:       [[W_SLICE_0:%.+]] = VPU.Slice [[WEIGHTS]] [0, 0, 0, 0] [1, 8, 256, 128]
    // CHECK:       [[PERMUTE_0:%.+]] = VPU.MemPermute([[W_SLICE_0]])
    // CHECK-SAME:      vf_loop_tile_index = 0
    // CHECK:       [[RESHAPE_0:%.+]] = VPU.AffineReshape([[PERMUTE_0]])
    // CHECK:       [[CONV_W_0:%.+]] = VPU.PermuteCast([[RESHAPE_0]])
    // CHECK:       [[IN_00:%.+]] = VPU.Slice [[INPUT]] [0, 0, 0, 0] [1, 1024, 4, 32]
    // CHECK:       [[CONV_00:%.+]] = VPU.NCE.Convolution([[IN_00]], [[CONV_W_0]])
    // CHECK-SAME:      vf_loop_tile_index = 0
    // CHECK-NOT:   VPU.MemPermute
    // CHECK:       [[IN_01:%.+]] = VPU.Slice [[INPUT]] [0, 0, 4, 0] [1, 1024, 4, 32]
    // CHECK:       [[CONV_01:%.+]] = VPU.NCE.Convolution([[IN_01]], [[CONV_W_0]])
    // CHECK-SAME:      vf_loop_tile_index = 1

    // Channel tile 1 weights are permuted after the Convolutions of channel tile 0
    // CHECK:       [[W_SLICE_1:%.+]] = VPU.Slice [[WEIGHTS]] [0, 0, 256, 0] [1, 8, 256, 128]
    // CHECK:       [[PERMUTE_1:%.+]] = VPU.MemPermute([[W_SLICE_1]])
    // CHECK-SAME:      vf_loop_tile_index = 2
    // CHECK:       [[RESHAPE_1:%.+]] = VPU.AffineReshape([[PERMUTE_1]])
    // CHECK:       [[CONV_W_1:%.+]] = VPU.PermuteCast([[RESHAPE_1]])
    // CHECK:       [[IN_10:%.+]] = VPU.Slice [[INPUT]] [0, 0, 0, 0] [1, 1024, 4, 32]
    // CHECK:       [[CONV_10:%.+]] = VPU.NCE.Convolution([[IN_10]], [[CONV_W_1]])
    // CHECK-SAME:      vf_loop_tile_index = 2
    // CHECK:       [[IN_11:%.+]] = VPU.Slice [[INPUT]] [0, 0, 4, 0] [1, 1024, 4, 32]
    // CHECK:       [[CONV_11:%.+]] = VPU.NCE.Convolution([[IN_11]], [[CONV_W_1]])
    // CHECK-SAME:      vf_loop_tile_index = 3

    // CHECK:       [[CONCAT:%.+]] = VPU.Concat([[CONV_00]], [[CONV_01]], [[CONV_10]], [[CONV_11]])
    // CHECK-SAME{LITERAL}: {static_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 256, 0, 0], [0, 256, 4, 0]]}
    // CHECK:       return [[CONCAT]]
}
