//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --init-compiler="platform=%platform% compilation-mode=DefaultHW allow-custom-values=true" --cmx-stack-frames-reserve-mem --cmx-metadata-reserve-mem --merge-vertical-fusion-subgraphs="enable-vertical-fusion-pipelining=true workload-management-mode=FWLM_V1_PAGES" %s | FileCheck %s
// REQUIRES: platform-NPU4000

config.PipelineOptions @Options {
  config.Option @config.OptimizationLevel : 3 : i64
}

#GNHWC = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4, d2)>
#GNCHW = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
#toGNCHW = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1, d3)>

// CHECK-LABEL: @MergeMatMulWithGroupQuantCorrectionO3
func.func @MergeMatMulWithGroupQuantCorrectionO3(
    %activation: tensor<32x1x64x1x1xf16, {order = #GNHWC}>,
    %groupActivation: tensor<32x1x1x64xf16>, %scales: tensor<32x512x1x1xf32>,
    %zeroPoints: tensor<32x512x1x1xui2>) -> tensor<1x512x1x1xf32> {
  %weights = const.Declare tensor<32x512x64x1x1xf16, {order = #GNHWC}> = dense<1.0> : tensor<32x512x64x1x1xf16>, [#const.Reorder<#GNHWC>]
  %partials = VPU.VerticalFusion (
      %activation as %vfActivation: tensor<32x1x64x1x1xf16, {order = #GNHWC}>,
      %weights as %vfWeights: tensor<32x512x64x1x1xf16, {order = #GNHWC}>)
      attributes {tilingStrategy = [8, 1, 1, 1, 1]} -> tensor<32x1x512x1x1xf16, {order = #GNHWC}> {
    %matmul = VPU.NCE.MatMul(%vfActivation, %vfWeights) rawFilterShape [32, 512, 64, 1, 1] {
      resultSegmentSizes = array<i32: 1, 0, 0, 0>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
      pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
      ppe = #VPU.PPEStub<>, strides = [1, 1]
    } -> tensor<32x1x512x1x1xf16, {order = #GNHWC}>
    VPU.Yield %matmul : tensor<32x1x512x1x1xf16, {order = #GNHWC}>
  }
  %result = VPU.VerticalFusion (
      %partials as %vfPartials: tensor<32x1x512x1x1xf16, {order = #GNHWC}>,
      %groupActivation as %vfGroupActivation: tensor<32x1x1x64xf16>,
      %scales as %vfScales: tensor<32x512x1x1xf32>,
      %zeroPoints as %vfZeroPoints: tensor<32x512x1x1xui2>)
      attributes {tilingStrategy = [1, 2, 1, 1]} -> tensor<1x512x1x1xf32> {
    %cast = VPU.PermuteCast(%vfPartials) {dst_order = #GNCHW, mem_perm = #toGNCHW}
      : tensor<32x1x512x1x1xf16, {order = #GNHWC}> -> tensor<32x1x512x1x1xf16>
    %reshaped = VPU.AffineReshape(%cast) {dim_mapping = [[0, 1], [2], [3], [3], [3]], shape_value = [1, 32, 1, 512]}
      : tensor<32x1x512x1x1xf16> -> tensor<1x32x1x512xf16>
    %grouped = VPU.AffineReshape(%reshaped) {dim_mapping = [[0], [0], [0], [1, 2, 3]], shape_value = [32, 512, 1, 1]}
      : tensor<1x32x1x512xf16> -> tensor<32x512x1x1xf16>
    %correction = VPU.GroupQuantCorrection(%grouped, %vfGroupActivation, %vfScales, %vfZeroPoints)
      {multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>}
      : tensor<32x512x1x1xf16>, tensor<32x1x1x64xf16>, tensor<32x512x1x1xf32>, tensor<32x512x1x1xui2>
      -> tensor<1x512x1x1xf32>
    VPU.Yield %correction : tensor<1x512x1x1xf32>
  }
  return %result : tensor<1x512x1x1xf32>

  // CHECK: [[VF:%.+]] = VPU.VerticalFusion
  // CHECK-NEXT: [[MATMUL:%.+]] = VPU.NCE.MatMul
  // CHECK-NEXT: [[CAST:%.+]] = VPU.PermuteCast([[MATMUL]])
  // CHECK-NEXT: [[RESHAPED:%.+]] = VPU.AffineReshape([[CAST]])
  // CHECK-NEXT: [[GROUPED:%.+]] = VPU.AffineReshape([[RESHAPED]])
  // CHECK-NEXT: [[CORRECTION:%.+]] = VPU.GroupQuantCorrection([[GROUPED]],
  // CHECK-NEXT: VPU.Yield [[CORRECTION]]
  // CHECK-NEXT: }
  // CHECK: return [[VF]]
}
