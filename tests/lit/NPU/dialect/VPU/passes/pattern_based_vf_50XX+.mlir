//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW allow-custom-values=true" --pattern-based-vf="workload-management-mode=FWLM_V1_PAGES" %s | FileCheck %s --check-prefix=FWLM
// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW allow-custom-values=true" --pattern-based-vf="workload-management-mode=PWLM_V0_1_PAGES" %s | FileCheck %s --check-prefix=PWLM
// REQUIRES: platform-NPU5010 || platform-NPU6010

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!qElemType = !quant.uniform<i4:f16, 1.000000e+00>

config.Resources 1 of @NCE at 1.700000e+03 MHz {
  config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
}

// FWLM-LABEL: @MergeDynamicDequantConvSingleTileWithoutStrategy
// FWLM: [[VF:%.+]] = VPU.VerticalFusion
// FWLM-SAME: scenario = #VPU.vf_scenario<{{[A-Z_]+}}>
// FWLM-SAME: tilingStrategy = [1, 12, 32, 1]
// FWLM-NOT: VPU.VerticalFusion
// FWLM-NOT: multiClusterStrategy
// FWLM: [[DQ:%.+]] = VPU.DynamicDequantize
// FWLM-NOT: VPU.VerticalFusion
// FWLM-NOT: multiClusterStrategy
// FWLM: [[RESHAPED:%.+]] = VPU.AffineReshape([[DQ]])
// FWLM: [[FILTER:%.+]] = VPU.PermuteCast([[RESHAPED]])
// FWLM-NOT: VPU.VerticalFusion
// FWLM: [[CONV:%.+]] = VPU.NCE.Convolution({{%.+}}, [[FILTER]])
// FWLM-NOT: multiClusterStrategy
// FWLM: VPU.Yield [[CONV]]
// FWLM-NOT: VPU.VerticalFusion
// FWLM: return [[VF]]
// PWLM-LABEL: @MergeDynamicDequantConvSingleTileWithoutStrategy
// PWLM: [[DQ:%.+]] = VPU.VerticalFusion
// PWLM: VPU.DynamicDequantize
// PWLM: [[CONV:%.+]] = VPU.VerticalFusion ([[DQ]]
// PWLM: VPU.NCE.Convolution
// PWLM: return [[CONV]]

func.func @MergeDynamicDequantConvSingleTileWithoutStrategy(
    %activation: tensor<1x1536x256x4xf16, {order = #NHWC}>,
    %weights: tensor<1x1536x12x128x!qElemType>,
    %scale: tensor<1x1536x12x1xf16>) -> tensor<1x1536x256x4xf16, {order = #NHWC}> {
  %dequant = VPU.VerticalFusion (
      %weights as %weightsArg: tensor<1x1536x12x128x!qElemType>,
      %scale as %scaleArg: tensor<1x1536x12x1xf16>)
    attributes {tilingStrategy = [1, 12, 1, 1]} -> tensor<1x1536x12x128xf16> {
    %inner = VPU.DynamicDequantize(%weightsArg, %scaleArg) {dstElemType = f16}
      : tensor<1x1536x12x128x!qElemType>, tensor<1x1536x12x1xf16> -> tensor<1x1536x12x128xf16>
    VPU.Yield %inner
  }
  %conv = VPU.VerticalFusion (
      %dequant as %weightsArg: tensor<1x1536x12x128xf16>,
      %activation as %activationArg: tensor<1x1536x256x4xf16, {order = #NHWC}>)
    attributes {tilingStrategy = [1, 12, 32, 1]} -> tensor<1x1536x256x4xf16, {order = #NHWC}> {
    %reshapedFilter = VPU.AffineReshape(%weightsArg) {
      dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [1536, 1536, 1, 1]
    } : tensor<1x1536x12x128xf16> -> tensor<1536x1536x1x1xf16>
    %filter = VPU.PermuteCast(%reshapedFilter) {dst_order = #NHWC, mem_perm = #NHWC}
      : tensor<1536x1536x1x1xf16> -> tensor<1536x1536x1x1xf16, {order = #NHWC}>
    %output = VPU.NCE.Convolution(%activationArg, %filter) rawFilterShape [1536, 1536, 1, 1] {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
      ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
               clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
               prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]
    } : tensor<1x1536x256x4xf16, {order = #NHWC}>, tensor<1536x1536x1x1xf16, {order = #NHWC}>
      -> tensor<1x1536x256x4xf16, {order = #NHWC}>
    VPU.Yield %output
  }
  return %conv : tensor<1x1536x256x4xf16, {order = #NHWC}>
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!qElemType = !quant.uniform<i4:f16, 1.000000e+00>

config.Resources 3 of @NCE at 1.700000e+03 MHz {
  config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
}

// FWLM-LABEL: @DoNotMergeDynamicDequantConvMultiTileWithoutStrategy
// PWLM-LABEL: @DoNotMergeDynamicDequantConvMultiTileWithoutStrategy
// FWLM: [[DQ:%.+]] = VPU.VerticalFusion
// PWLM: [[DQ:%.+]] = VPU.VerticalFusion
// FWLM: VPU.DynamicDequantize
// PWLM: VPU.DynamicDequantize
// FWLM: [[CONV:%.+]] = VPU.VerticalFusion ([[DQ]]
// PWLM: [[CONV:%.+]] = VPU.VerticalFusion ([[DQ]]
// FWLM: VPU.NCE.Convolution
// PWLM: VPU.NCE.Convolution
// FWLM: return [[CONV]]
// PWLM: return [[CONV]]

func.func @DoNotMergeDynamicDequantConvMultiTileWithoutStrategy(
    %activation: tensor<1x1536x256x4xf16, {order = #NHWC}>,
    %weights: tensor<1x1536x12x128x!qElemType>,
    %scale: tensor<1x1536x12x1xf16>) -> tensor<1x1536x256x4xf16, {order = #NHWC}> {
  %dequant = VPU.VerticalFusion (
      %weights as %weightsArg: tensor<1x1536x12x128x!qElemType>,
      %scale as %scaleArg: tensor<1x1536x12x1xf16>)
    attributes {tilingStrategy = [1, 12, 1, 1]} -> tensor<1x1536x12x128xf16> {
    %inner = VPU.DynamicDequantize(%weightsArg, %scaleArg) {dstElemType = f16}
      : tensor<1x1536x12x128x!qElemType>, tensor<1x1536x12x1xf16> -> tensor<1x1536x12x128xf16>
    VPU.Yield %inner
  }
  %conv = VPU.VerticalFusion (
      %dequant as %weightsArg: tensor<1x1536x12x128xf16>,
      %activation as %activationArg: tensor<1x1536x256x4xf16, {order = #NHWC}>)
    attributes {tilingStrategy = [1, 12, 32, 1]} -> tensor<1x1536x256x4xf16, {order = #NHWC}> {
    %reshapedFilter = VPU.AffineReshape(%weightsArg) {
      dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [1536, 1536, 1, 1]
    } : tensor<1x1536x12x128xf16> -> tensor<1536x1536x1x1xf16>
    %filter = VPU.PermuteCast(%reshapedFilter) {dst_order = #NHWC, mem_perm = #NHWC}
      : tensor<1536x1536x1x1xf16> -> tensor<1536x1536x1x1xf16, {order = #NHWC}>
    %output = VPU.NCE.Convolution(%activationArg, %filter) rawFilterShape [1536, 1536, 1, 1] {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
      ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
               clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
               prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]
    } : tensor<1x1536x256x4xf16, {order = #NHWC}>, tensor<1536x1536x1x1xf16, {order = #NHWC}>
      -> tensor<1x1536x256x4xf16, {order = #NHWC}>
    VPU.Yield %output
  }
  return %conv : tensor<1x1536x256x4xf16, {order = #NHWC}>
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// CHECK-LABEL: @MergeSDPAPattern
// CHECK: [[VF:%.+]] = VPU.VerticalFusion
// CHECK: VPU.NCE.Convolution
// CHECK: VPU.NCE.Eltwise
// CHECK: VPU.SoftMax
// CHECK: VPU.NCE.Convolution
// CHECK-NOT: VPU.VerticalFusion
// CHECK: return [[VF]]

func.func @MergeSDPAPattern(
    %arg0: tensor<1x96x256x4xf16, {order = #NHWC}>,
    %mask: tensor<1x1024x256x4xf16, {order = #NHWC}>
) -> tensor<1x96x256x4xf16, {order = #NHWC}> {
    %cst_qk_weight = const.Declare tensor<1024x96x1x1xf16, {order = #NHWC}> = dense<1.0> : tensor<1024x96x1x1xf16>, [#const.Reorder<#NHWC>]
    %cst_out_weight = const.Declare tensor<96x1024x1x1xf16, {order = #NHWC}> = dense<2.0> : tensor<96x1024x1x1xf16>, [#const.Reorder<#NHWC>]

    // VF Block 1: qk_matmul
    %vf1 = VPU.VerticalFusion (%arg0 as %arg1: tensor<1x96x256x4xf16, {order = #NHWC}>,
                               %cst_qk_weight as %arg2: tensor<1024x96x1x1xf16, {order = #NHWC}>)
        attributes {tilingStrategy = [1, 1, 1, 1]} -> tensor<1x1024x256x4xf16, {order = #NHWC}> {
        %output = VPU.NCE.Convolution(%arg1, %arg2) rawFilterShape [1024, 96, 1, 1] {
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                           clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                           prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>,
            resultSegmentSizes = array<i32: 1, 0, 0, 0>,
            strides = [1, 1]
        } : tensor<1x96x256x4xf16, {order = #NHWC}>, tensor<1024x96x1x1xf16, {order = #NHWC}> -> tensor<1x1024x256x4xf16, {order = #NHWC}>
        VPU.Yield %output
    }

    // VF Block 2: mask_add
    %vf2 = VPU.VerticalFusion (%vf1 as %arg1: tensor<1x1024x256x4xf16, {order = #NHWC}>,
                               %mask as %arg2: tensor<1x1024x256x4xf16, {order = #NHWC}>)
        attributes {tilingStrategy = [1, 1, 1, 1]} -> tensor<1x1024x256x4xf16, {order = #NHWC}> {
        %eltwise = VPU.NCE.Eltwise(%arg1, %arg2) {resultSegmentSizes = array<i32: 1, 0, 0, 0>,
            is_inplace = true,
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
            op_type = #VPU.eltwise_type<ADD>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                           clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                           prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>
        } -> tensor<1x1024x256x4xf16, {order = #NHWC}>
        VPU.Yield %eltwise
    }

    // VF Block 3: softmax
    %vf3 = VPU.VerticalFusion (%vf2 as %arg1: tensor<1x1024x256x4xf16, {order = #NHWC}>)
        attributes {tilingStrategy = [1, 1, 1, 1]} -> tensor<1x1024x256x4xf16, {order = #NHWC}> {
        %softmax = VPU.SoftMax(%arg1) {
            axisInd = 1 : i64,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>
        } : tensor<1x1024x256x4xf16, {order = #NHWC}> -> tensor<1x1024x256x4xf16, {order = #NHWC}>
        VPU.Yield %softmax
    }

    // VF Block 4: output_matmul
    %vf4 = VPU.VerticalFusion (%vf3 as %arg1: tensor<1x1024x256x4xf16, {order = #NHWC}>,
                               %cst_out_weight as %arg2: tensor<96x1024x1x1xf16, {order = #NHWC}>)
        attributes {tilingStrategy = [1, 1, 1, 1]} -> tensor<1x96x256x4xf16, {order = #NHWC}> {
        %output = VPU.NCE.Convolution(%arg1, %arg2) rawFilterShape [96, 1024, 1, 1] {
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                           clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                           prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>,
            resultSegmentSizes = array<i32: 1, 0, 0, 0>,
            strides = [1, 1]
        } : tensor<1x1024x256x4xf16, {order = #NHWC}>, tensor<96x1024x1x1xf16, {order = #NHWC}> -> tensor<1x96x256x4xf16, {order = #NHWC}>
        VPU.Yield %output
    }

    return %vf4 : tensor<1x96x256x4xf16, {order = #NHWC}>
}

//
// -----
//

// CHECK-LABEL: @MergeSDPAPatternWithDifferentMCStrategy
// CHECK: [[VF:%.+]] = VPU.VerticalFusion
// CHECK: VPU.NCE.Convolution
// CHECK-SAME: multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>
// CHECK: VPU.NCE.Eltwise
// CHECK-SAME: multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>
// CHECK: VPU.SoftMax
// CHECK-SAME: multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>
// CHECK: VPU.NCE.Convolution
// CHECK-SAME: multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>
// CHECK-NOT: VPU.VerticalFusion
// CHECK: return [[VF]]

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

func.func @MergeSDPAPatternWithDifferentMCStrategy(
    %arg0: tensor<1x96x256x4xf16, {order = #NHWC}>,
    %mask: tensor<1x1024x256x4xf16, {order = #NHWC}>
) -> tensor<1x96x256x4xf16, {order = #NHWC}> {
    %cst_qk_weight = const.Declare tensor<1024x96x1x1xf16, {order = #NHWC}> = dense<1.0> : tensor<1024x96x1x1xf16>, [#const.Reorder<#NHWC>]
    %cst_out_weight = const.Declare tensor<96x1024x1x1xf16, {order = #NHWC}> = dense<2.0> : tensor<96x1024x1x1xf16>, [#const.Reorder<#NHWC>]

    // VF Block 1: qk_matmul
    %vf1 = VPU.VerticalFusion (%arg0 as %arg1: tensor<1x96x256x4xf16, {order = #NHWC}>,
                               %cst_qk_weight as %arg2: tensor<1024x96x1x1xf16, {order = #NHWC}>)
        attributes {tilingStrategy = [1, 1, 1, 1]} -> tensor<1x1024x256x4xf16, {order = #NHWC}> {
        %output = VPU.NCE.Convolution(%arg1, %arg2) rawFilterShape [1024, 96, 1, 1] {
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                           clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                           prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>,
            resultSegmentSizes = array<i32: 1, 0, 0, 0>,
            strides = [1, 1]
        } : tensor<1x96x256x4xf16, {order = #NHWC}>, tensor<1024x96x1x1xf16, {order = #NHWC}> -> tensor<1x1024x256x4xf16, {order = #NHWC}>
        VPU.Yield %output
    }

    // VF Block 2: mask_add
    %vf2 = VPU.VerticalFusion (%vf1 as %arg1: tensor<1x1024x256x4xf16, {order = #NHWC}>,
                               %mask as %arg2: tensor<1x1024x256x4xf16, {order = #NHWC}>)
        attributes {tilingStrategy = [1, 1, 1, 1]} -> tensor<1x1024x256x4xf16, {order = #NHWC}> {
        %eltwise = VPU.NCE.Eltwise(%arg1, %arg2) {resultSegmentSizes = array<i32: 1, 0, 0, 0>,
            is_inplace = true,
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
            op_type = #VPU.eltwise_type<ADD>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                           clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                           prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>
        } -> tensor<1x1024x256x4xf16, {order = #NHWC}>
        VPU.Yield %eltwise
    }

    // VF Block 3: softmax
    %vf3 = VPU.VerticalFusion (%vf2 as %arg1: tensor<1x1024x256x4xf16, {order = #NHWC}>)
        attributes {tilingStrategy = [1, 1, 1, 1]} -> tensor<1x1024x256x4xf16, {order = #NHWC}> {
        %softmax = VPU.SoftMax(%arg1) {
            axisInd = 1 : i64,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>
        } : tensor<1x1024x256x4xf16, {order = #NHWC}> -> tensor<1x1024x256x4xf16, {order = #NHWC}>
        VPU.Yield %softmax
    }

    // VF Block 4: output_matmul
    %vf4 = VPU.VerticalFusion (%vf3 as %arg1: tensor<1x1024x256x4xf16, {order = #NHWC}>,
                               %cst_out_weight as %arg2: tensor<96x1024x1x1xf16, {order = #NHWC}>)
        attributes {tilingStrategy = [1, 1, 1, 1]} -> tensor<1x96x256x4xf16, {order = #NHWC}> {
        %output = VPU.NCE.Convolution(%arg1, %arg2) rawFilterShape [96, 1024, 1, 1] {
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                           clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                           prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>,
            resultSegmentSizes = array<i32: 1, 0, 0, 0>,
            strides = [1, 1]
        } : tensor<1x1024x256x4xf16, {order = #NHWC}>, tensor<96x1024x1x1xf16, {order = #NHWC}> -> tensor<1x96x256x4xf16, {order = #NHWC}>
        VPU.Yield %output
    }

    return %vf4 : tensor<1x96x256x4xf16, {order = #NHWC}>
}
// -----

config.Resources 3 of @NCE at 1.700000e+03 MHz {
  config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
}

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>

!qElemType = !quant.uniform<i4:f16, 1.000000e+00>

// CHECK-LABEL: @MergeDynamicDequantConvPattern
// CHECK: [[VF:%.+]] = VPU.VerticalFusion
// CHECK-SAME: scenario = #VPU.vf_scenario<VF_PIPELINING>
// CHECK-SAME: tilingStrategy = [1, {{2|3|4}}, 32, 1]
// CHECK: VPU.MemPermute
// CHECK: VPU.DynamicDequantize
// CHECK: VPU.AffineReshape
// CHECK: VPU.PermuteCast
// CHECK: VPU.NCE.Convolution
// CHECK: multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
// CHECK-NOT: VPU.VerticalFusion
// CHECK: return [[VF]]

func.func @MergeDynamicDequantConvPattern(
        %activation: tensor<1x1536x256x4xf16, {order = #NHWC}>,
        %weights: tensor<1x12x1536x128x!qElemType>,
    %scale: tensor<1x1536x12x1xf16>) -> tensor<1x1536x256x4xf16, {order = #NHWC}> {
    %permute = VPU.VerticalFusion (%weights as %weightsArg: tensor<1x12x1536x128x!qElemType>)
        attributes {tilingStrategy = [1, 3, 1, 1]} -> tensor<1x1536x12x128x!qElemType> {
        %inner = VPU.MemPermute(%weightsArg) {
            dst_order = #NCHW,
            mem_perm = #NHCW,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
        } : tensor<1x12x1536x128x!qElemType> -> tensor<1x1536x12x128x!qElemType>
        VPU.Yield %inner
    }

    %dequant = VPU.VerticalFusion (
            %permute as %weightsArg: tensor<1x1536x12x128x!qElemType>,
            %scale as %scaleArg: tensor<1x1536x12x1xf16>)
        attributes {tilingStrategy = [1, 11, 1, 1]} -> tensor<1x1536x12x128xf16> {
        %inner = VPU.DynamicDequantize(%weightsArg, %scaleArg) {
            dstElemType = f16,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
        } : tensor<1x1536x12x128x!qElemType>, tensor<1x1536x12x1xf16> -> tensor<1x1536x12x128xf16>
        VPU.Yield %inner
    }

    %conv = VPU.VerticalFusion (
            %dequant as %weightsArg: tensor<1x1536x12x128xf16>,
            %activation as %activationArg: tensor<1x1536x256x4xf16, {order = #NHWC}>)
        attributes {tilingStrategy = [1, 1, 32, 1]} -> tensor<1x1536x256x4xf16, {order = #NHWC}> {
        %reshapedFilter = VPU.AffineReshape(%weightsArg) {
            dim_mapping = [[0], [0], [1], [1, 2, 3]],
            shape_value = [1536, 1536, 1, 1]
        } : tensor<1x1536x12x128xf16> -> tensor<1536x1536x1x1xf16>
        %filter = VPU.PermuteCast(%reshapedFilter) {
            dst_order = #NHWC,
            mem_perm = #NHWC
        } : tensor<1536x1536x1x1xf16> -> tensor<1536x1536x1x1xf16, {order = #NHWC}>
        %output = VPU.NCE.Convolution(%activationArg, %filter) rawFilterShape [1536, 1536, 1, 1] {
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                           clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                           prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>,
            resultSegmentSizes = array<i32: 1, 0, 0, 0>,
            strides = [1, 1]
        } : tensor<1x1536x256x4xf16, {order = #NHWC}>, tensor<1536x1536x1x1xf16, {order = #NHWC}> -> tensor<1x1536x256x4xf16, {order = #NHWC}>
        VPU.Yield %output
    }

    return %conv : tensor<1x1536x256x4xf16, {order = #NHWC}>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>
#HNWC = affine_map<(d0, d1, d2, d3) -> (d2, d0, d3, d1)>

!qElemType = !quant.uniform<i4:f16, 1.000000e+00>

config.Resources 3 of @NCE at 1.700000e+03 MHz {
  config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
}

// FWLM-LABEL: @MergeDynamicDequantConvPatternWithActivationViews
// FWLM: [[CONV_VF:%.+]] = VPU.VerticalFusion
// FWLM-SAME: scenario = #VPU.vf_scenario<LASTOP_PREFETCHING>
// FWLM-SAME: tilingStrategy = [1, 57, 16, 1]
// FWLM: VPU.MemPermute
// FWLM: VPU.DynamicDequantize
// FWLM: VPU.AffineReshape
// FWLM-SAME: shape_value = [16384, 3072, 1, 1]
// FWLM: VPU.PermuteCast
// FWLM: VPU.AffineReshape
// FWLM-SAME: shape_value = [1024, 3072, 1, 1]
// FWLM: VPU.PermuteCast
// FWLM: VPU.AffineReshape
// FWLM-SAME: shape_value = [1, 3072, 128, 8]
// FWLM: VPU.NCE.Convolution
// FWLM-SAME: multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
// FWLM-NOT: VPU.VerticalFusion
// FWLM: return [[CONV_VF]]

func.func @MergeDynamicDequantConvPatternWithActivationViews(
        %activation: tensor<1x1x1024x3072xf16>,
        %weights: tensor<1x24x16384x128x!qElemType>,
        %scale: tensor<1x16384x24x1xf16>) -> tensor<1x16384x128x8xf16, {order = #NHWC}> {
    %permute = VPU.VerticalFusion (%weights as %weightsArg: tensor<1x24x16384x128x!qElemType>)
        attributes {tilingStrategy = [1, 7, 1, 1]} -> tensor<1x16384x24x128x!qElemType> {
        %inner = VPU.MemPermute(%weightsArg) {
            dst_order = #NCHW,
            mem_perm = #NHCW,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
        } : tensor<1x24x16384x128x!qElemType> -> tensor<1x16384x24x128x!qElemType>
        VPU.Yield %inner
    }

    %dequant = VPU.VerticalFusion (
            %permute as %weightsArg: tensor<1x16384x24x128x!qElemType>,
            %scale as %scaleArg: tensor<1x16384x24x1xf16>)
        attributes {tilingStrategy = [1, 32, 1, 1]} -> tensor<1x16384x24x128xf16> {
        %inner = VPU.DynamicDequantize(%weightsArg, %scaleArg) {
            dstElemType = f16,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
        } : tensor<1x16384x24x128x!qElemType>, tensor<1x16384x24x1xf16> -> tensor<1x16384x24x128xf16>
        VPU.Yield %inner
    }

    %conv = VPU.VerticalFusion (
            %dequant as %weightsArg: tensor<1x16384x24x128xf16>,
            %activation as %activationArg: tensor<1x1x1024x3072xf16>)
        attributes {tilingStrategy = [1, 32, 16, 1]} -> tensor<1x16384x128x8xf16, {order = #NHWC}> {
        %reshapedFilter = VPU.AffineReshape(%weightsArg) {
            dim_mapping = [[0], [0], [1], [1, 2, 3]],
            shape_value = [16384, 3072, 1, 1]
        } : tensor<1x16384x24x128xf16> -> tensor<16384x3072x1x1xf16>
        %filter = VPU.PermuteCast(%reshapedFilter) {
            dst_order = #NHWC,
            mem_perm = #NHWC
        } : tensor<16384x3072x1x1xf16> -> tensor<16384x3072x1x1xf16, {order = #NHWC}>
        %inputReshape = VPU.AffineReshape(%activationArg) {
            dim_mapping = [[0], [0], [0], [1, 2, 3]],
            shape_value = [1024, 3072, 1, 1]
        } : tensor<1x1x1024x3072xf16> -> tensor<1024x3072x1x1xf16>
        %inputPermute = VPU.PermuteCast(%inputReshape) {
            dst_order = #NHWC,
            mem_perm = #HNWC
        } : tensor<1024x3072x1x1xf16> -> tensor<1x3072x1024x1xf16, {order = #NHWC}>
        %input = VPU.AffineReshape(%inputPermute) {
            dim_mapping = [[0], [1], [2, 3], [3]],
            shape_value = [1, 3072, 128, 8]
        } : tensor<1x3072x1024x1xf16, {order = #NHWC}> -> tensor<1x3072x128x8xf16, {order = #NHWC}>
        %output = VPU.NCE.Convolution(%input, %filter) rawFilterShape [16384, 3072, 1, 1] {
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                           clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                           prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>,
            resultSegmentSizes = array<i32: 1, 0, 0, 0>,
            strides = [1, 1]
        } : tensor<1x3072x128x8xf16, {order = #NHWC}>, tensor<16384x3072x1x1xf16, {order = #NHWC}> -> tensor<1x16384x128x8xf16, {order = #NHWC}>
        VPU.Yield %output
    }

    return %conv : tensor<1x16384x128x8xf16, {order = #NHWC}>
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

!qElemType2 = !quant.uniform<i4:f16, 1.000000e+00>

module @DynamicDequantVFWithConvInputPrefetching {
    config.Resources 3 of @NCE at 1.700000e+03 MHz {
        config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
    }

    func.func @main(%arg0: tensor<1x8x3072x128x!qElemType2>, %arg1: tensor<1x3072x8x1xf16>, %arg2: tensor<1x1024x128x8xf16, {order = #NHWC}>, %arg3: tensor<3072x1x1x4xsi32>) -> tensor<1x3072x128x8xf16, {order = #NHWC}> {
        %permute = VPU.VerticalFusion (%arg0 as %weightQ: tensor<1x8x3072x128x!qElemType2>)
            attributes {tilingStrategy = [1, 1, 1, 1]} -> tensor<1x3072x8x128x!qElemType2> {
            %inner = VPU.MemPermute(%weightQ) {
                dst_order = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                mem_perm = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>,
                multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
            } : tensor<1x8x3072x128x!qElemType2> -> tensor<1x3072x8x128x!qElemType2>
            VPU.Yield %inner
        }

        %dequant = VPU.VerticalFusion (
                %permute as %weightQ: tensor<1x3072x8x128x!qElemType2>,
                %arg1 as %weightScale: tensor<1x3072x8x1xf16>)
            attributes {tilingStrategy = [1, 4, 1, 1]} -> tensor<1x3072x8x128xf16> {
            %inner = VPU.DynamicDequantize(%weightQ, %weightScale) {
                dstElemType = f16,
                multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
            } : tensor<1x3072x8x128x!qElemType2>, tensor<1x3072x8x1xf16> -> tensor<1x3072x8x128xf16>
            VPU.Yield %inner
        }

        %conv = VPU.VerticalFusion (
                %dequant as %weightF16: tensor<1x3072x8x128xf16>,
                %arg2 as %activation: tensor<1x1024x128x8xf16, {order = #NHWC}>)
            attributes {tilingStrategy = [1, 16, 3, 1]} -> tensor<1x3072x128x8xf16, {order = #NHWC}> {
            %reshapedFilter = VPU.AffineReshape(%weightF16) {
                dim_mapping = [[0], [0], [1], [1, 2, 3]],
                shape_value = [3072, 1024, 1, 1]
            } : tensor<1x3072x8x128xf16> -> tensor<3072x1024x1x1xf16>
            %filter = VPU.PermuteCast(%reshapedFilter) {
                dst_order = #NHWC,
                mem_perm = #NHWC
            } : tensor<3072x1024x1x1xf16> -> tensor<3072x1024x1x1xf16, {order = #NHWC}>
            %output = VPU.NCE.Convolution(%activation, %filter) rawFilterShape [3072, 1024, 1, 1] {
                mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
                multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
                pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
                ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                               clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                               prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>,
                pinnedStrategy,
                resultSegmentSizes = array<i32: 1, 0, 0, 0>,
                strides = [1, 1]
            } : tensor<1x1024x128x8xf16, {order = #NHWC}>, tensor<3072x1024x1x1xf16, {order = #NHWC}> -> tensor<1x3072x128x8xf16, {order = #NHWC}>
            VPU.Yield %output
        }

        return %conv : tensor<1x3072x128x8xf16, {order = #NHWC}>
    }

// FWLM-LABEL: @DynamicDequantVFWithConvInputPrefetching
// FWLM:      [[VF:%.+]] = VPU.VerticalFusion
// FWLM-SAME: tilingStrategy = [1, 16, 6, 1]
// FWLM:      VPU.MemPermute
// FWLM:      VPU.DynamicDequantize
// FWLM:      VPU.AffineReshape
// FWLM:      VPU.PermuteCast
// FWLM:      [[CONV:%.+]] = VPU.NCE.Convolution
// FWLM:      VPU.Yield [[CONV]]
// FWLM:      return [[VF]]

}

// -----

// Limited CMX selects LASTOP_PREFETCHING for accumulation. Reject the non-pipelined merge
// and fall back to two independent DQ+Conv VF regions, leaving the accumulation separate.
config.Resources 3 of @NCE at 2.100000e+03 MHz {
    config.MemoryResource 900000 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
    config.ExecutorResource 2 of @SHAVE_ACT
    config.ExecutorResource 1 of @DPU
}

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
#pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>
#ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                 clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                 prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>

!QuantWeights = tensor<1x2560x20x64x!quant.uniform<u2:f16, 1.000000e+00>>
!Scale = tensor<1x2560x20x1xf16>
!ZeroPoint = tensor<1x2560x20x1xui2>
!DequantWeights = tensor<1x2560x20x64xf16>
!FlatWeights = tensor<2560x1280x1x1xf16>
!Filter = tensor<2560x1280x1x1xf16, {order = #NHWC}>
!Activation = tensor<1x1280x128x8xf16, {order = #NHWC}>
!Output = tensor<1x2560x128x8xf16, {order = #NHWC}>

func.func @AccumulationFallsBackToDequantConv(
    %input0: !QuantWeights, %input1: !Scale, %input2: !ZeroPoint, %input3: !Activation,
    %input4: !QuantWeights, %input5: !Scale, %input6: !ZeroPoint, %input7: !Activation) -> !Output {
  %dequant0 = VPU.VerticalFusion (
      %input0 as %weightsArg: !QuantWeights, %input1 as %scaleArg: !Scale,
      %input2 as %zeroPointArg: !ZeroPoint)
      attributes {tilingStrategy = [1, 8, 1, 1]} -> !DequantWeights {
    %inner = VPU.DynamicDequantize(%weightsArg, %scaleArg, %zeroPointArg) {
      dstElemType = f16, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
    } : !QuantWeights, !Scale, !ZeroPoint -> !DequantWeights
    VPU.Yield %inner
  }
  %conv0 = VPU.VerticalFusion (
      %dequant0 as %weightsArg: !DequantWeights, %input3 as %activationArg: !Activation)
      attributes {tilingStrategy = [1, 8, 16, 1]} -> !Output {
    %reshape = VPU.AffineReshape(%weightsArg) {
      dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [2560, 1280, 1, 1]
    } : !DequantWeights -> !FlatWeights
    %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC}
        : !FlatWeights -> !Filter
    %inner = VPU.NCE.Convolution(%activationArg, %filter)
        rawFilterShape [2560, 1280, 1, 1] {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>, pad = #pad, ppe = #ppe,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]
    } : !Activation, !Filter -> !Output
    VPU.Yield %inner
  }
  %dequant1 = VPU.VerticalFusion (
      %input4 as %weightsArg: !QuantWeights, %input5 as %scaleArg: !Scale,
      %input6 as %zeroPointArg: !ZeroPoint)
      attributes {tilingStrategy = [1, 8, 1, 1]} -> !DequantWeights {
    %inner = VPU.DynamicDequantize(%weightsArg, %scaleArg, %zeroPointArg) {
      dstElemType = f16, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
    } : !QuantWeights, !Scale, !ZeroPoint -> !DequantWeights
    VPU.Yield %inner
  }
  %conv1 = VPU.VerticalFusion (
      %dequant1 as %weightsArg: !DequantWeights, %input7 as %activationArg: !Activation)
      attributes {tilingStrategy = [1, 8, 16, 1]} -> !Output {
    %reshape = VPU.AffineReshape(%weightsArg) {
      dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [2560, 1280, 1, 1]
    } : !DequantWeights -> !FlatWeights
    %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC}
        : !FlatWeights -> !Filter
    %inner = VPU.NCE.Convolution(%activationArg, %filter)
        rawFilterShape [2560, 1280, 1, 1] {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>, pad = #pad, ppe = #ppe,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]
    } : !Activation, !Filter -> !Output
    VPU.Yield %inner
  }
  %acc = VPU.VerticalFusion (%conv0 as %lhs: !Output, %conv1 as %rhs: !Output)
      attributes {tilingStrategy = [1, 8, 1, 1]} -> !Output {
    %inner = VPU.NCE.Eltwise(%lhs, %rhs) {
      is_inplace = true,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
      op_type = #VPU.eltwise_type<ADD>, ppe = #ppe, resultSegmentSizes = array<i32: 1, 0, 0, 0>
    } -> !Output
    VPU.Yield %inner
  }
  return %acc : !Output

// FWLM-LABEL: @AccumulationFallsBackToDequantConv
// FWLM: [[BRANCH_0:%.+]] = VPU.VerticalFusion
// FWLM-SAME: scenario = #VPU.vf_scenario<FULL_PREFETCHING>
// FWLM-SAME: tilingStrategy = [1, 8, 16, 1]
// FWLM-NEXT: VPU.DynamicDequantize
// FWLM-NEXT: VPU.AffineReshape
// FWLM-NEXT: VPU.PermuteCast
// FWLM-NEXT: VPU.NCE.Convolution
// FWLM-NEXT: VPU.Yield
// FWLM-NEXT: }
// FWLM-NEXT: [[BRANCH_1:%.+]] = VPU.VerticalFusion
// FWLM-SAME: scenario = #VPU.vf_scenario<FULL_PREFETCHING>
// FWLM-SAME: tilingStrategy = [1, 8, 16, 1]
// FWLM-NEXT: VPU.DynamicDequantize
// FWLM-NEXT: VPU.AffineReshape
// FWLM-NEXT: VPU.PermuteCast
// FWLM-NEXT: VPU.NCE.Convolution
// FWLM-NEXT: VPU.Yield
// FWLM-NEXT: }
// FWLM-NEXT: [[ACCUMULATION:%.+]] = VPU.VerticalFusion ([[BRANCH_0]] as
// FWLM-SAME: [[BRANCH_1]] as
// FWLM-SAME: attributes {tilingStrategy = [1, 8, 1, 1]}
// FWLM-NEXT: VPU.NCE.Eltwise
// FWLM-NEXT: VPU.Yield
// FWLM-NEXT: }
// FWLM-NOT: VPU.VerticalFusion
// FWLM: return [[ACCUMULATION]]

// PWLM-LABEL: @AccumulationFallsBackToDequantConv
// PWLM-COUNT-5: VPU.VerticalFusion
// PWLM-NOT: VPU.VerticalFusion
// PWLM: return
}

// -----

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d1, d4, d2)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1, d3)>
#GNHWC = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4, d2)>
#NCDHW = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// FWLM-LABEL: @MergeSDPAWithMatMul
// PWLM-LABEL: @MergeSDPAWithMatMul
func.func @MergeSDPAWithMatMul(
  %query: tensor<1x32x1x96xf16>,
    %key: tensor<32x1152x96x1x1xf16, {order = #GNHWC}>,
    %mask: tensor<1x1152x32x1xf16, {order = #NHWC}>,
    %value: tensor<32x96x1152x1x1xf16, {order = #GNHWC}>,
    %qkScale: tensor<1x1152x1x1x1xf32>,
    %qkBias: tensor<1x1152x1x1x1xf32>,
    %outScale: tensor<1x96x1x1x1xf32>,
    %outBias: tensor<1x96x1x1x1xf32>)
    -> tensor<32x1x96x1x1xf16, {order = #GNHWC}> {
  %qkVF = VPU.VerticalFusion (
      %query as %queryArg: tensor<1x32x1x96xf16>,
      %key as %keyArg: tensor<32x1152x96x1x1xf16, {order = #GNHWC}>)
      attributes {tilingStrategy = [4, 1, 1, 1, 1]}
      -> tensor<32x1x1152x1x1xf16, {order = #GNHWC}> {
    %queryToNcdhw = VPU.AffineReshape(%queryArg) {
      dim_mapping = [[0], [0], [1], [2, 3, 4]], shape_value = [32, 1, 96, 1, 1]
    } : tensor<1x32x1x96xf16> -> tensor<32x1x96x1x1xf16>
    %queryToGnhwc = VPU.PermuteCast(%queryToNcdhw) {dst_order = #GNHWC, mem_perm = #map}
        : tensor<32x1x96x1x1xf16> -> tensor<32x1x96x1x1xf16, {order = #GNHWC}>
    %qk = VPU.NCE.MatMul(%queryToGnhwc, %keyArg)
        rawFilterShape [32, 1152, 96, 1, 1] {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverGroup>,
      pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
      ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                       clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                       prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64,
                       adder = 0.000000e+00 : f64>,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>,
      strides = [1, 1]
    } -> tensor<32x1x1152x1x1xf16, {order = #GNHWC}>
    VPU.Yield %qk
  }

  %addVF = VPU.VerticalFusion (
      %qkVF as %qkArg: tensor<32x1x1152x1x1xf16, {order = #GNHWC}>,
      %mask as %maskArg: tensor<1x1152x32x1xf16, {order = #NHWC}>)
      attributes {tilingStrategy = [1, 1, 1, 1]}
      -> tensor<1x1152x32x1xf16, {order = #NHWC}> {
    %qkToNcdhw = VPU.PermuteCast(%qkArg) {dst_order = #NCDHW, mem_perm = #map1}
        : tensor<32x1x1152x1x1xf16, {order = #GNHWC}> -> tensor<32x1x1152x1x1xf16>
    %qkTo4d = VPU.AffineReshape(%qkToNcdhw) {
      dim_mapping = [[0, 1], [2], [3], [3], [3]], shape_value = [1, 32, 1, 1152]
    } : tensor<32x1x1152x1x1xf16> -> tensor<1x32x1x1152xf16>
    %qkToNhwc = VPU.PermuteCast(%qkTo4d) {dst_order = #NHWC, mem_perm = #NCHW}
        : tensor<1x32x1x1152xf16> -> tensor<1x1152x32x1xf16, {order = #NHWC}>
    %add = VPU.NCE.Eltwise(%qkToNhwc, %maskArg) {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
      op_type = #VPU.eltwise_type<ADD>,
      ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                       clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                       prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64,
                       adder = 0.000000e+00 : f64>,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>
    } -> tensor<1x1152x32x1xf16, {order = #NHWC}>
    VPU.Yield %add
  }

  %softmaxVF = VPU.VerticalFusion (
      %addVF as %addArg: tensor<1x1152x32x1xf16, {order = #NHWC}>)
      attributes {tilingStrategy = [1, 1, 1, 1]}
      -> tensor<1x1152x32x1xf16, {order = #NHWC}> {
    %softmax = VPU.SoftMax(%addArg) {
      axisInd = 1 : i64,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>
    } : tensor<1x1152x32x1xf16, {order = #NHWC}> -> tensor<1x1152x32x1xf16, {order = #NHWC}>
    VPU.Yield %softmax
  }

  %outputVF = VPU.VerticalFusion (
      %softmaxVF as %softmaxArg: tensor<1x1152x32x1xf16, {order = #NHWC}>,
      %value as %valueArg: tensor<32x96x1152x1x1xf16, {order = #GNHWC}>)
      attributes {tilingStrategy = [4, 1, 1, 1, 1]}
      -> tensor<32x1x96x1x1xf16, {order = #GNHWC}> {
    %softmaxToNchw = VPU.PermuteCast(%softmaxArg) {dst_order = #NCHW, mem_perm = #NCHW}
      : tensor<1x1152x32x1xf16, {order = #NHWC}> -> tensor<1x32x1x1152xf16>
    %softmaxToNcdhw = VPU.AffineReshape(%softmaxToNchw) {
      dim_mapping = [[0], [0], [1], [2, 3, 4]], shape_value = [32, 1, 1152, 1, 1]
    } : tensor<1x32x1x1152xf16> -> tensor<32x1x1152x1x1xf16>
    %softmaxToGnhwc = VPU.PermuteCast(%softmaxToNcdhw) {dst_order = #GNHWC, mem_perm = #map}
      : tensor<32x1x1152x1x1xf16> -> tensor<32x1x1152x1x1xf16, {order = #GNHWC}>
    %output = VPU.NCE.MatMul(%softmaxToGnhwc, %valueArg)
        rawFilterShape [32, 96, 1152, 1, 1] {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverGroup>,
      pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
      ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                       clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                       prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64,
                       adder = 0.000000e+00 : f64>,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>,
      strides = [1, 1]
    } -> tensor<32x1x96x1x1xf16, {order = #GNHWC}>
    VPU.Yield %output
  }
  return %outputVF : tensor<32x1x96x1x1xf16, {order = #GNHWC}>
    // FWLM: [[VF:%.+]] = VPU.VerticalFusion
    // FWLM-SAME: scenario = #VPU.vf_scenario<VF_PIPELINING>
    // FWLM-SAME: tilingStrategy = [4, 1, 1, 1, 1]
    // FWLM: VPU.NCE.MatMul
    // FWLM: VPU.PermuteCast
    // FWLM: VPU.AffineReshape
    // FWLM: VPU.PermuteCast
    // FWLM: VPU.NCE.Eltwise
    // FWLM: VPU.SoftMax
    // FWLM: VPU.PermuteCast
    // FWLM: VPU.AffineReshape
    // FWLM: VPU.PermuteCast
    // FWLM: VPU.NCE.MatMul
    // FWLM: return [[VF]]

    // PWLM: [[QK_VF:%.+]] = VPU.VerticalFusion
    // PWLM-SAME: tilingStrategy = [4, 1, 1, 1, 1]
    // PWLM: VPU.AffineReshape
    // PWLM: VPU.PermuteCast
    // PWLM: VPU.NCE.MatMul
    // PWLM: [[ADD_VF:%.+]] = VPU.VerticalFusion
    // PWLM-SAME: tilingStrategy = [1, 1, 1, 1]
    // PWLM: VPU.PermuteCast
    // PWLM: VPU.AffineReshape
    // PWLM: VPU.PermuteCast
    // PWLM: VPU.NCE.Eltwise
    // PWLM: [[SOFTMAX_VF:%.+]] = VPU.VerticalFusion
    // PWLM-SAME: tilingStrategy = [1, 1, 1, 1]
    // PWLM: VPU.SoftMax
    // PWLM: [[OUTPUT_VF:%.+]] = VPU.VerticalFusion
    // PWLM-SAME: tilingStrategy = [4, 1, 1, 1, 1]
    // PWLM: VPU.PermuteCast
    // PWLM: VPU.AffineReshape
    // PWLM: VPU.PermuteCast
    // PWLM: VPU.NCE.MatMul
    // PWLM: return [[OUTPUT_VF]]
}

// -----

config.Resources 3 of @NCE at 2.100000e+03 MHz {
    config.MemoryResource 1571840 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
    config.ExecutorResource 2 of @SHAVE_ACT
    config.ExecutorResource 1 of @DPU
}

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>
#pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>
#ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                 clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                 prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>

!QuantWeights = tensor<1x20x2560x64x!quant.uniform<u2:f16, 1.000000e+00>>
!PermutedWeights = tensor<1x2560x20x64x!quant.uniform<u2:f16, 1.000000e+00>>
!Scale = tensor<1x2560x20x1xf16>
!ZeroPoint = tensor<1x2560x20x1xui2>
!DequantWeights = tensor<1x2560x20x64xf16>
!FlatWeights = tensor<2560x1280x1x1xf16>
!Filter = tensor<2560x1280x1x1xf16, {order = #NHWC}>
!Activation = tensor<1x1280x128x8xf16, {order = #NHWC}>
!Output = tensor<1x2560x128x8xf16, {order = #NHWC}>


func.func @DynamicDequantConvAccumulation(
    %input0: !QuantWeights,
    %input1: !Scale,
    %input2: !ZeroPoint,
    %input3: !Activation,
    %input4: !QuantWeights,
    %input5: !Scale,
    %input6: !ZeroPoint,
    %input7: !Activation,
    %input8: !QuantWeights,
    %input9: !Scale,
    %input10: !ZeroPoint,
    %input11: !Activation,
    %input12: !QuantWeights,
    %input13: !Scale,
    %input14: !ZeroPoint,
    %input15: !Activation) -> !Output {
  %permute0 = VPU.VerticalFusion (%input0 as %weightsArg: !QuantWeights)
      attributes {tilingStrategy = [1, 1, 1, 1]} -> !PermutedWeights {
    %inner = VPU.MemPermute(%weightsArg) {
      dst_order = #NCHW, mem_perm = #NHCW,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
    } : !QuantWeights -> !PermutedWeights
    VPU.Yield %inner
  }
  %dequant0 = VPU.VerticalFusion (
      %permute0 as %weightsArg: !PermutedWeights, %input1 as %scaleArg: !Scale,
      %input2 as %zeroPointArg: !ZeroPoint)
      attributes {tilingStrategy = [1, 8, 1, 1]} -> !DequantWeights {
    %inner = VPU.DynamicDequantize(%weightsArg, %scaleArg, %zeroPointArg) {
      dstElemType = f16, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
    } : !PermutedWeights, !Scale, !ZeroPoint -> !DequantWeights
    VPU.Yield %inner
  }
  %conv0 = VPU.VerticalFusion (
      %dequant0 as %weightsArg: !DequantWeights, %input3 as %activationArg: !Activation)
      attributes {tilingStrategy = [1, 8, 16, 1]} -> !Output {
    %reshape = VPU.AffineReshape(%weightsArg) {
      dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [2560, 1280, 1, 1]
    } : !DequantWeights -> !FlatWeights
    %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC}
        : !FlatWeights -> !Filter
    %inner = VPU.NCE.Convolution(%activationArg, %filter)
        rawFilterShape [2560, 1280, 1, 1] {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>, pad = #pad, ppe = #ppe,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]
    } : !Activation, !Filter -> !Output
    VPU.Yield %inner
  }
  %permute1 = VPU.VerticalFusion (%input4 as %weightsArg: !QuantWeights)
      attributes {tilingStrategy = [1, 1, 1, 1]} -> !PermutedWeights {
    %inner = VPU.MemPermute(%weightsArg) {
      dst_order = #NCHW, mem_perm = #NHCW,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
    } : !QuantWeights -> !PermutedWeights
    VPU.Yield %inner
  }
  %dequant1 = VPU.VerticalFusion (
      %permute1 as %weightsArg: !PermutedWeights, %input5 as %scaleArg: !Scale,
      %input6 as %zeroPointArg: !ZeroPoint)
      attributes {tilingStrategy = [1, 8, 1, 1]} -> !DequantWeights {
    %inner = VPU.DynamicDequantize(%weightsArg, %scaleArg, %zeroPointArg) {
      dstElemType = f16, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
    } : !PermutedWeights, !Scale, !ZeroPoint -> !DequantWeights
    VPU.Yield %inner
  }
  %conv1 = VPU.VerticalFusion (
      %dequant1 as %weightsArg: !DequantWeights, %input7 as %activationArg: !Activation)
      attributes {tilingStrategy = [1, 8, 16, 1]} -> !Output {
    %reshape = VPU.AffineReshape(%weightsArg) {
      dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [2560, 1280, 1, 1]
    } : !DequantWeights -> !FlatWeights
    %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC}
        : !FlatWeights -> !Filter
    %inner = VPU.NCE.Convolution(%activationArg, %filter)
        rawFilterShape [2560, 1280, 1, 1] {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>, pad = #pad, ppe = #ppe,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]
    } : !Activation, !Filter -> !Output
    VPU.Yield %inner
  }
  %permute2 = VPU.VerticalFusion (%input8 as %weightsArg: !QuantWeights)
      attributes {tilingStrategy = [1, 1, 1, 1]} -> !PermutedWeights {
    %inner = VPU.MemPermute(%weightsArg) {
      dst_order = #NCHW, mem_perm = #NHCW,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
    } : !QuantWeights -> !PermutedWeights
    VPU.Yield %inner
  }
  %dequant2 = VPU.VerticalFusion (
      %permute2 as %weightsArg: !PermutedWeights, %input9 as %scaleArg: !Scale,
      %input10 as %zeroPointArg: !ZeroPoint)
      attributes {tilingStrategy = [1, 8, 1, 1]} -> !DequantWeights {
    %inner = VPU.DynamicDequantize(%weightsArg, %scaleArg, %zeroPointArg) {
      dstElemType = f16, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
    } : !PermutedWeights, !Scale, !ZeroPoint -> !DequantWeights
    VPU.Yield %inner
  }
  %conv2 = VPU.VerticalFusion (
      %dequant2 as %weightsArg: !DequantWeights, %input11 as %activationArg: !Activation)
      attributes {tilingStrategy = [1, 8, 16, 1]} -> !Output {
    %reshape = VPU.AffineReshape(%weightsArg) {
      dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [2560, 1280, 1, 1]
    } : !DequantWeights -> !FlatWeights
    %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC}
        : !FlatWeights -> !Filter
    %inner = VPU.NCE.Convolution(%activationArg, %filter)
        rawFilterShape [2560, 1280, 1, 1] {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>, pad = #pad, ppe = #ppe,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]
    } : !Activation, !Filter -> !Output
    VPU.Yield %inner
  }
  %permute3 = VPU.VerticalFusion (%input12 as %weightsArg: !QuantWeights)
      attributes {tilingStrategy = [1, 1, 1, 1]} -> !PermutedWeights {
    %inner = VPU.MemPermute(%weightsArg) {
      dst_order = #NCHW, mem_perm = #NHCW,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
    } : !QuantWeights -> !PermutedWeights
    VPU.Yield %inner
  }
  %dequant3 = VPU.VerticalFusion (
      %permute3 as %weightsArg: !PermutedWeights, %input13 as %scaleArg: !Scale,
      %input14 as %zeroPointArg: !ZeroPoint)
      attributes {tilingStrategy = [1, 8, 1, 1]} -> !DequantWeights {
    %inner = VPU.DynamicDequantize(%weightsArg, %scaleArg, %zeroPointArg) {
      dstElemType = f16, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
    } : !PermutedWeights, !Scale, !ZeroPoint -> !DequantWeights
    VPU.Yield %inner
  }
  %conv3 = VPU.VerticalFusion (
      %dequant3 as %weightsArg: !DequantWeights, %input15 as %activationArg: !Activation)
      attributes {tilingStrategy = [1, 8, 16, 1]} -> !Output {
    %reshape = VPU.AffineReshape(%weightsArg) {
      dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [2560, 1280, 1, 1]
    } : !DequantWeights -> !FlatWeights
    %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC}
        : !FlatWeights -> !Filter
    %inner = VPU.NCE.Convolution(%activationArg, %filter)
        rawFilterShape [2560, 1280, 1, 1] {
      mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>, pad = #pad, ppe = #ppe,
      resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]
    } : !Activation, !Filter -> !Output
    VPU.Yield %inner
  }
  %acc0 = VPU.VerticalFusion (%conv0 as %lhs: !Output, %conv1 as %rhs: !Output)
      attributes {tilingStrategy = [1, 5, 1, 1]} -> !Output {
    %inner = VPU.NCE.Eltwise(%lhs, %rhs) {
      is_inplace = true,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
      op_type = #VPU.eltwise_type<ADD>, ppe = #ppe, resultSegmentSizes = array<i32: 1, 0, 0, 0>
    } -> !Output
    VPU.Yield %inner
  }
  %acc1 = VPU.VerticalFusion (%acc0 as %lhs: !Output, %conv2 as %rhs: !Output)
      attributes {tilingStrategy = [1, 5, 1, 1]} -> !Output {
    %inner = VPU.NCE.Eltwise(%lhs, %rhs) {
      is_inplace = true,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
      op_type = #VPU.eltwise_type<ADD>, ppe = #ppe, resultSegmentSizes = array<i32: 1, 0, 0, 0>
    } -> !Output
    VPU.Yield %inner
  }
  %acc2 = VPU.VerticalFusion (%acc1 as %lhs: !Output, %conv3 as %rhs: !Output)
      attributes {tilingStrategy = [1, 5, 1, 1]} -> !Output {
    %inner = VPU.NCE.Eltwise(%lhs, %rhs) {
      is_inplace = true,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
      op_type = #VPU.eltwise_type<ADD>, ppe = #ppe, resultSegmentSizes = array<i32: 1, 0, 0, 0>
    } -> !Output
    VPU.Yield %inner
  }
  return %acc2 : !Output

// Verify full accumulation fusion with segmented SOK convolution outputs.
// FWLM-LABEL: @DynamicDequantConvAccumulation
// FWLM: [[ACCUMULATION:%.+]] = VPU.VerticalFusion
// FWLM-SAME: scenario = #VPU.vf_scenario<VF_DPU_SHV_DOUBLE_BUFFERING>
// FWLM-SAME: tilingStrategy = [1, 8, 16, 1]
// FWLM-DAG: [[PERMUTE_0:%.+]] = VPU.MemPermute
// FWLM-DAG: [[DQ_0:%.+]] = VPU.DynamicDequantize([[PERMUTE_0]],
// FWLM-DAG: [[RESHAPE_0:%.+]] = VPU.AffineReshape([[DQ_0]])
// FWLM-DAG: [[FILTER_0:%.+]] = VPU.PermuteCast([[RESHAPE_0]])
// FWLM-DAG: [[CONV_0:%.+]] = VPU.NCE.Convolution({{.*}}, [[FILTER_0]])
// FWLM-DAG: [[PERMUTE_1:%.+]] = VPU.MemPermute
// FWLM-DAG: [[DQ_1:%.+]] = VPU.DynamicDequantize([[PERMUTE_1]],
// FWLM-DAG: [[RESHAPE_1:%.+]] = VPU.AffineReshape([[DQ_1]])
// FWLM-DAG: [[FILTER_1:%.+]] = VPU.PermuteCast([[RESHAPE_1]])
// FWLM-DAG: [[CONV_1:%.+]] = VPU.NCE.Convolution({{.*}}, [[FILTER_1]])
// FWLM-DAG: [[PERMUTE_2:%.+]] = VPU.MemPermute
// FWLM-DAG: [[DQ_2:%.+]] = VPU.DynamicDequantize([[PERMUTE_2]],
// FWLM-DAG: [[RESHAPE_2:%.+]] = VPU.AffineReshape([[DQ_2]])
// FWLM-DAG: [[FILTER_2:%.+]] = VPU.PermuteCast([[RESHAPE_2]])
// FWLM-DAG: [[CONV_2:%.+]] = VPU.NCE.Convolution({{.*}}, [[FILTER_2]])
// FWLM-DAG: [[PERMUTE_3:%.+]] = VPU.MemPermute
// FWLM-DAG: [[DQ_3:%.+]] = VPU.DynamicDequantize([[PERMUTE_3]],
// FWLM-DAG: [[RESHAPE_3:%.+]] = VPU.AffineReshape([[DQ_3]])
// FWLM-DAG: [[FILTER_3:%.+]] = VPU.PermuteCast([[RESHAPE_3]])
// FWLM-DAG: [[CONV_3:%.+]] = VPU.NCE.Convolution({{.*}}, [[FILTER_3]])
// FWLM-DAG: [[ADD_0:%.+]] = VPU.NCE.Eltwise([[CONV_0]], [[CONV_1]]) {{.*}}is_inplace = true{{.*}}op_type = #VPU.eltwise_type<ADD>
// FWLM-DAG: [[ADD_1:%.+]] = VPU.NCE.Eltwise([[ADD_0]], [[CONV_2]]) {{.*}}is_inplace = true{{.*}}op_type = #VPU.eltwise_type<ADD>
// FWLM-DAG: [[ADD_2:%.+]] = VPU.NCE.Eltwise([[ADD_1]], [[CONV_3]]) {{.*}}is_inplace = true{{.*}}op_type = #VPU.eltwise_type<ADD>
// FWLM-NEXT: VPU.Yield [[ADD_2]]
// FWLM-NEXT: }
// FWLM-NEXT: return [[ACCUMULATION]]

// PWLM-LABEL: @DynamicDequantConvAccumulation
// PWLM-COUNT-15: VPU.VerticalFusion
// PWLM-NOT: VPU.VerticalFusion
// PWLM: return
}

// -----

#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3, d1, d4, d2)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1, d3)>
#GNHWC = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4, d2)>
#NCDHW = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>


func.func @MergeSDPAWithAdjustedSoftMaxMCStrategy(
        %query: tensor<1x32x1x96xf16>,
        %key: tensor<32x1152x96x1x1xf16, {order = #GNHWC}>,
        %mask: tensor<1x1152x32x1xf16, {order = #NHWC}>,
        %value: tensor<32x96x1152x1x1xf16, {order = #GNHWC}>)
        -> tensor<32x1x96x1x1xf16, {order = #GNHWC}> {
    %qkVF = VPU.VerticalFusion (
            %query as %queryArg: tensor<1x32x1x96xf16>,
            %key as %keyArg: tensor<32x1152x96x1x1xf16, {order = #GNHWC}>)
            attributes {tilingStrategy = [4, 1, 1, 1, 1]}
            -> tensor<32x1x1152x1x1xf16, {order = #GNHWC}> {
        %queryToNcdhw = VPU.AffineReshape(%queryArg) {
            dim_mapping = [[0], [0], [1], [2, 3, 4]], shape_value = [32, 1, 96, 1, 1]
        } : tensor<1x32x1x96xf16> -> tensor<32x1x96x1x1xf16>
        %queryToGnhwc = VPU.PermuteCast(%queryToNcdhw) {dst_order = #GNHWC, mem_perm = #map}
                : tensor<32x1x96x1x1xf16> -> tensor<32x1x96x1x1xf16, {order = #GNHWC}>
        %qk = VPU.NCE.MatMul(%queryToGnhwc, %keyArg)
                rawFilterShape [32, 1152, 96, 1, 1] {
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverGroup>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                                             clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                                             prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64,
                                             adder = 0.000000e+00 : f64>,
            resultSegmentSizes = array<i32: 1, 0, 0, 0>,
            strides = [1, 1]
        } -> tensor<32x1x1152x1x1xf16, {order = #GNHWC}>
        VPU.Yield %qk
    }

    %addVF = VPU.VerticalFusion (
            %qkVF as %qkArg: tensor<32x1x1152x1x1xf16, {order = #GNHWC}>,
            %mask as %maskArg: tensor<1x1152x32x1xf16, {order = #NHWC}>)
            attributes {tilingStrategy = [1, 1, 1, 1]}
            -> tensor<1x1152x32x1xf16, {order = #NHWC}> {
        %qkToNcdhw = VPU.PermuteCast(%qkArg) {dst_order = #NCDHW, mem_perm = #map1}
                : tensor<32x1x1152x1x1xf16, {order = #GNHWC}> -> tensor<32x1x1152x1x1xf16>
        %qkTo4d = VPU.AffineReshape(%qkToNcdhw) {
            dim_mapping = [[0, 1], [2], [3], [3], [3]], shape_value = [1, 32, 1, 1152]
        } : tensor<32x1x1152x1x1xf16> -> tensor<1x32x1x1152xf16>
        %qkToNhwc = VPU.PermuteCast(%qkTo4d) {dst_order = #NHWC, mem_perm = #NCHW}
                : tensor<1x32x1x1152xf16> -> tensor<1x1152x32x1xf16, {order = #NHWC}>
        %add = VPU.NCE.Eltwise(%qkToNhwc, %maskArg) {
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
            op_type = #VPU.eltwise_type<ADD>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                                             clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                                             prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64,
                                             adder = 0.000000e+00 : f64>,
            resultSegmentSizes = array<i32: 1, 0, 0, 0>
        } -> tensor<1x1152x32x1xf16, {order = #NHWC}>
        VPU.Yield %add
    }

    %softmaxVF = VPU.VerticalFusion (
            %addVF as %addArg: tensor<1x1152x32x1xf16, {order = #NHWC}>)
            attributes {tilingStrategy = [1, 1, 1, 1]}
            -> tensor<1x1152x32x1xf16, {order = #NHWC}> {
        %softmax = VPU.SoftMax(%addArg) {
            axisInd = 1 : i64,
            multiClusterStrategy = #VPU.multi_cluster_strategy<Clustering>
        } : tensor<1x1152x32x1xf16, {order = #NHWC}> -> tensor<1x1152x32x1xf16, {order = #NHWC}>
        VPU.Yield %softmax
    }

    %outputVF = VPU.VerticalFusion (
            %softmaxVF as %softmaxArg: tensor<1x1152x32x1xf16, {order = #NHWC}>,
            %value as %valueArg: tensor<32x96x1152x1x1xf16, {order = #GNHWC}>)
            attributes {tilingStrategy = [4, 1, 1, 1, 1]}
            -> tensor<32x1x96x1x1xf16, {order = #GNHWC}> {
        %softmaxToNchw = VPU.PermuteCast(%softmaxArg) {dst_order = #NCHW, mem_perm = #NCHW}
            : tensor<1x1152x32x1xf16, {order = #NHWC}> -> tensor<1x32x1x1152xf16>
        %softmaxToNcdhw = VPU.AffineReshape(%softmaxToNchw) {
            dim_mapping = [[0], [0], [1], [2, 3, 4]], shape_value = [32, 1, 1152, 1, 1]
        } : tensor<1x32x1x1152xf16> -> tensor<32x1x1152x1x1xf16>
        %softmaxToGnhwc = VPU.PermuteCast(%softmaxToNcdhw) {dst_order = #GNHWC, mem_perm = #map}
            : tensor<32x1x1152x1x1xf16> -> tensor<32x1x1152x1x1xf16, {order = #GNHWC}>
        %output = VPU.NCE.MatMul(%softmaxToGnhwc, %valueArg)
                rawFilterShape [32, 96, 1152, 1, 1] {
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverGroup>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                                             clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                                             prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64,
                                             adder = 0.000000e+00 : f64>,
            resultSegmentSizes = array<i32: 1, 0, 0, 0>,
            strides = [1, 1]
        } -> tensor<32x1x96x1x1xf16, {order = #GNHWC}>
        VPU.Yield %output
    }
    return %outputVF : tensor<32x1x96x1x1xf16, {order = #GNHWC}>

// FWLM-LABEL: @MergeSDPAWithAdjustedSoftMaxMCStrategy
// FWLM: [[VF:%.+]] = VPU.VerticalFusion
// FWLM-SAME: scenario = #VPU.vf_scenario<VF_PIPELINING>
// FWLM-SAME: tilingStrategy = [4, 1, 1, 1, 1]
// FWLM: VPU.NCE.MatMul
// FWLM-SAME: multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverGroup>
// FWLM: VPU.NCE.Eltwise
// FWLM-SAME: multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>
// FWLM: VPU.SoftMax
// FWLM-SAME: multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>
// FWLM: VPU.NCE.MatMul
// FWLM-SAME: multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverGroup>
// FWLM-NOT: VPU.VerticalFusion
// FWLM: return [[VF]]

// PWLM-LABEL: @MergeSDPAWithAdjustedSoftMaxMCStrategy
// PWLM: [[QK_VF:%.+]] = VPU.VerticalFusion
// PWLM: VPU.NCE.MatMul
// PWLM: [[ADD_VF:%.+]] = VPU.VerticalFusion
// PWLM: VPU.NCE.Eltwise
// PWLM: [[SOFTMAX_VF:%.+]] = VPU.VerticalFusion
// PWLM: VPU.SoftMax
// PWLM-SAME: multiClusterStrategy = #VPU.multi_cluster_strategy<Clustering>
// PWLM: [[OUTPUT_VF:%.+]] = VPU.VerticalFusion
// PWLM: VPU.NCE.MatMul
// PWLM: return [[OUTPUT_VF]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>

!qElemType = !quant.uniform<i4:f16, 1.000000e+00>

// Channel-only chain: merged C tiling starts from the max over all VFs (DynamicDequantize 48), not Conv 24.

// FWLM-LABEL: @MergeSingleTokenDynamicDequantConvKeepMaxChannelTiling
// FWLM: [[VF:%.+]] = VPU.VerticalFusion
// FWLM-SAME: scenario = #VPU.vf_scenario<VF_PIPELINING>
// FWLM-SAME: tilingStrategy = [1, 48, 1, 1]
// FWLM: VPU.MemPermute
// FWLM-NOT: VPU.VerticalFusion
// FWLM: VPU.DynamicDequantize
// FWLM-NOT: VPU.VerticalFusion
// FWLM: VPU.NCE.Convolution
// FWLM-NOT: VPU.VerticalFusion
// FWLM: return [[VF]]

// PWLM-LABEL: @MergeSingleTokenDynamicDequantConvKeepMaxChannelTiling
// PWLM: [[MEM_PERMUTE_VF:%.+]] = VPU.VerticalFusion
// PWLM: VPU.MemPermute
// PWLM: [[DEQUANT_VF:%.+]] = VPU.VerticalFusion
// PWLM: VPU.DynamicDequantize
// PWLM: [[CONV_VF:%.+]] = VPU.VerticalFusion
// PWLM: VPU.NCE.Convolution
// PWLM: return [[CONV_VF]]

func.func @MergeSingleTokenDynamicDequantConvKeepMaxChannelTiling(
        %activation: tensor<1x2048x1x1xf16, {order = #NHWC}>,
        %weights: tensor<1x16x6144x128x!qElemType>,
        %scale: tensor<1x6144x16x1xf16>) -> tensor<1x6144x1x1xf16, {order = #NHWC}> {
    %permute = VPU.VerticalFusion (%weights as %weightsArg: tensor<1x16x6144x128x!qElemType>)
        attributes {tilingStrategy = [1, 3, 1, 1]} -> tensor<1x6144x16x128x!qElemType> {
        %inner = VPU.MemPermute(%weightsArg) {
            dst_order = #NCHW,
            mem_perm = #NHCW,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
        } : tensor<1x16x6144x128x!qElemType> -> tensor<1x6144x16x128x!qElemType>
        VPU.Yield %inner
    }

    %dequant = VPU.VerticalFusion (
            %permute as %weightsArg: tensor<1x6144x16x128x!qElemType>,
            %scale as %scaleArg: tensor<1x6144x16x1xf16>)
        attributes {tilingStrategy = [1, 48, 1, 1]} -> tensor<1x6144x16x128xf16> {
        %inner = VPU.DynamicDequantize(%weightsArg, %scaleArg) {
            dstElemType = f16,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
        } : tensor<1x6144x16x128x!qElemType>, tensor<1x6144x16x1xf16> -> tensor<1x6144x16x128xf16>
        VPU.Yield %inner
    }

    %conv = VPU.VerticalFusion (
            %dequant as %weightsArg: tensor<1x6144x16x128xf16>,
            %activation as %activationArg: tensor<1x2048x1x1xf16, {order = #NHWC}>)
        attributes {tilingStrategy = [1, 24, 1, 1]} -> tensor<1x6144x1x1xf16, {order = #NHWC}> {
        %reshapedFilter = VPU.AffineReshape(%weightsArg) {
            dim_mapping = [[0], [0], [1], [1, 2, 3]],
            shape_value = [6144, 2048, 1, 1]
        } : tensor<1x6144x16x128xf16> -> tensor<6144x2048x1x1xf16>
        %filter = VPU.PermuteCast(%reshapedFilter) {
            dst_order = #NHWC,
            mem_perm = #NHWC
        } : tensor<6144x2048x1x1xf16> -> tensor<6144x2048x1x1xf16, {order = #NHWC}>
        %output = VPU.NCE.Convolution(%activationArg, %filter) rawFilterShape [6144, 2048, 1, 1] {
            mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                           clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                           prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>,
            resultSegmentSizes = array<i32: 1, 0, 0, 0>,
            strides = [1, 1]
        } : tensor<1x2048x1x1xf16, {order = #NHWC}>, tensor<6144x2048x1x1xf16, {order = #NHWC}> -> tensor<1x6144x1x1xf16, {order = #NHWC}>
        VPU.Yield %output
    }

    return %conv : tensor<1x6144x1x1xf16, {order = #NHWC}>
}
