//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% allow-custom-values=true enable-vpunn-pre-split=false" --split-NCE-ops-onto-workloads %s | FileCheck %s
// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% allow-custom-values=true enable-vpunn-pre-split=true" --split-NCE-ops-onto-workloads %s | FileCheck %s
// REQUIRES: platform-NPU6010

// Verify engine-specific MPE mode selection for convolutions and grouped matmuls.

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

!qElemType = !quant.uniform<u8:f16, 1.000000e+00:128>

// CHECK-LABEL: @ConvolutionSelectsDCIMIC128
func.func @ConvolutionSelectsDCIMIC128(
        %input: tensor<1x256x16x12x!qElemType, {order = #NHWC}>,
        %weights: tensor<256x256x1x1x!qElemType, {order = #NHWC}>)
        -> tensor<1x256x16x12x!qElemType, {order = #NHWC}> {
    %0 = VPU.NCE.Convolution(%input, %weights) rawFilterShape [256, 256, 1, 1] {
        resultSegmentSizes = array<i32: 1, 0, 0, 0>,
        mpe_engine = #VPU.MPEEngine60XX<mode = <DCIM>, weight_zp = 128 : i64, activation_zp = 128 : i64>,
        ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64, clamp_high = 3.4028234663852886E+38 : f64, prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
        pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
        strides = [1, 1]
    } : tensor<1x256x16x12x!qElemType, {order = #NHWC}>, tensor<256x256x1x1x!qElemType, {order = #NHWC}> -> tensor<1x256x16x12x!qElemType, {order = #NHWC}>
    return %0 : tensor<1x256x16x12x!qElemType, {order = #NHWC}>

    // CHECK:       VPU.NCE.Convolution
    // CHECK-SAME:  minimumHardwareExecutionCost = {{[1-9][0-9]{0,5} }}: i64
    // CHECK-SAME:  mpe_engine = #VPU.MPEEngine60XX<mode = <DCIM>
    // CHECK:       VPU.DPU.Workload outOffsets [0, 0, 0, 0] outSizes [1, 256, 16, 12] pad [0, 0, 0, 0] <DCIM_IC128>
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

!qElemType = !quant.uniform<u8:f16, 1.000000e+00:128>

// CHECK-LABEL: @ConvolutionUsesCuboidHeuristicForSCL
func.func @ConvolutionUsesCuboidHeuristicForSCL(
        %input: tensor<1x256x16x12x!qElemType, {order = #NHWC}>,
        %weights: tensor<256x256x1x1x!qElemType, {order = #NHWC}>)
        -> tensor<1x256x16x12x!qElemType, {order = #NHWC}> {
    %0 = VPU.NCE.Convolution(%input, %weights) rawFilterShape [256, 256, 1, 1] {
        resultSegmentSizes = array<i32: 1, 0, 0, 0>,
        mpe_engine = #VPU.MPEEngine60XX<mode = <SCL>, weight_zp = 128 : i64, activation_zp = 128 : i64>,
        ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64, clamp_high = 3.4028234663852886E+38 : f64, prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
        pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
        strides = [1, 1]
    } : tensor<1x256x16x12x!qElemType, {order = #NHWC}>, tensor<256x256x1x1x!qElemType, {order = #NHWC}> -> tensor<1x256x16x12x!qElemType, {order = #NHWC}>
    return %0 : tensor<1x256x16x12x!qElemType, {order = #NHWC}>

    // CHECK:       VPU.NCE.Convolution
    // CHECK-SAME:  minimumHardwareExecutionCost = {{[1-9][0-9]{0,5} }}: i64
    // CHECK-SAME:  mpe_engine = #VPU.MPEEngine60XX<mode = <SCL>
    // CHECK:       VPU.DPU.Workload outOffsets [0, 0, 0, 0] outSizes [1, 256, 16, 12] pad [0, 0, 0, 0] <CUBOID_8x16>
}

// -----

// Exercise per-cluster mode recomputation in the distributed path.
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

!qElemType = !quant.uniform<u8:f16, 1.000000e+00:128>
!Activation = !VPU.DistributedTensor<1x256x16x12x!qElemType, #NHWC, @CMX_NN, {
    mode = "DUPLICATED", num_clusters = 2 : i64}>
!Weights = !VPU.DistributedTensor<256x256x1x1x!qElemType, #NHWC, @CMX_NN, {
    mode = "DUPLICATED", num_clusters = 2 : i64}>

// CHECK-LABEL: @DistributedConvolutionSelectsDCIMIC128
func.func @DistributedConvolutionSelectsDCIMIC128(
        %input: !Activation,
        %weights: !Weights)
        -> !Activation {
    %0 = VPU.NCE.Convolution(%input, %weights) rawFilterShape [256, 256, 1, 1] {
        resultSegmentSizes = array<i32: 1, 0, 0, 0>,
        mpe_engine = #VPU.MPEEngine60XX<mode = <DCIM>, weight_zp = 128 : i64, activation_zp = 128 : i64>,
        ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64, clamp_high = 3.4028234663852886E+38 : f64, prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
        pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
        strides = [1, 1]
    } : !Activation, !Weights -> !Activation
    return %0 : !Activation

    // CHECK:       VPU.NCE.Convolution
    // CHECK-SAME:  minimumHardwareExecutionCost = {{[1-9][0-9]{0,5} }}: i64
    // CHECK:       VPU.DPU.Workload outOffsets [0, 0, 0, 0] outSizes [1, 256, 16, 12] pad [0, 0, 0, 0] <DCIM_IC128> attributes {cluster_id = 0 : i64}
    // CHECK:       VPU.DPU.Workload outOffsets [0, 0, 0, 0] outSizes [1, 256, 16, 12] pad [0, 0, 0, 0] <DCIM_IC128> attributes {cluster_id = 1 : i64}
}

// -----

#GNHWC = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4, d2)>

!qElemType = !quant.uniform<u8:f16, 1.000000e+00:128>

// CHECK-LABEL: @GroupedMatMulPreservesDCIMIC128
func.func @GroupedMatMulPreservesDCIMIC128(
        %input: tensor<2x1x256x16x1x!qElemType, {order = #GNHWC}>,
        %weights: tensor<2x256x256x1x1x!qElemType, {order = #GNHWC}>)
        -> tensor<2x1x256x16x1x!qElemType, {order = #GNHWC}> {
    %0 = VPU.NCE.MatMul(%input, %weights) rawFilterShape [2, 256, 256, 1, 1] {
        resultSegmentSizes = array<i32: 1, 0, 0, 0>,
        mpe_engine = #VPU.MPEEngine60XX<mode = <DCIM>, weight_zp = 128 : i64, activation_zp = 128 : i64>,
        ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64, clamp_high = 3.4028234663852886E+38 : f64, prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
        pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
        strides = [1, 1]
    } : tensor<2x1x256x16x1x!qElemType, {order = #GNHWC}>, tensor<2x256x256x1x1x!qElemType, {order = #GNHWC}> -> tensor<2x1x256x16x1x!qElemType, {order = #GNHWC}>
    return %0 : tensor<2x1x256x16x1x!qElemType, {order = #GNHWC}>

    // CHECK:       VPU.NCE.MatMul
    // CHECK-SAME:  mpe_engine = #VPU.MPEEngine60XX<mode = <DCIM>
    // CHECK:       VPU.DPU.Workload outOffsets [0, 0, 0, 0, 0] outSizes [2, 1, 256, 16, 1] pad [0, 0, 0, 0] <DCIM_IC128>
}

// -----

#GNHWC = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4, d2)>

!qElemType = !quant.uniform<u8:f16, 1.000000e+00:128>

// CHECK-LABEL: @GroupedMatMulPreservesCuboidFallbackForSCL
func.func @GroupedMatMulPreservesCuboidFallbackForSCL(
        %input: tensor<2x1x256x16x1x!qElemType, {order = #GNHWC}>,
        %weights: tensor<2x256x256x1x1x!qElemType, {order = #GNHWC}>)
        -> tensor<2x1x256x16x1x!qElemType, {order = #GNHWC}> {
    %0 = VPU.NCE.MatMul(%input, %weights) rawFilterShape [2, 256, 256, 1, 1] {
        resultSegmentSizes = array<i32: 1, 0, 0, 0>,
        mpe_engine = #VPU.MPEEngine60XX<mode = <SCL>, weight_zp = 128 : i64, activation_zp = 128 : i64>,
        ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64, clamp_high = 3.4028234663852886E+38 : f64, prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
        pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
        strides = [1, 1]
    } : tensor<2x1x256x16x1x!qElemType, {order = #GNHWC}>, tensor<2x256x256x1x1x!qElemType, {order = #GNHWC}> -> tensor<2x1x256x16x1x!qElemType, {order = #GNHWC}>
    return %0 : tensor<2x1x256x16x1x!qElemType, {order = #GNHWC}>

    // CHECK:       VPU.NCE.MatMul
    // CHECK-SAME:  mpe_engine = #VPU.MPEEngine60XX<mode = <SCL>
    // CHECK:       VPU.DPU.Workload outOffsets [0, 0, 0, 0, 0] outSizes [2, 1, 256, 16, 1] pad [0, 0, 0, 0] <CUBOID_16x16>
}

// -----

#GNHWC = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4, d2)>

// CHECK-LABEL: @GroupedMatMulSelectsFourBySixteenForSinglePosition
func.func @GroupedMatMulSelectsFourBySixteenForSinglePosition(
        %input: tensor<280x1x64x1x1xf16, {order = #GNHWC}>,
        %weights: tensor<280x5120x64x1x1xf16, {order = #GNHWC}>)
        -> tensor<280x1x5120x1x1xf16, {order = #GNHWC}> {
    %0 = VPU.NCE.MatMul(%input, %weights) rawFilterShape [280, 5120, 64, 1, 1] {
        resultSegmentSizes = array<i32: 1, 0, 0, 0>,
        mpe_engine = #VPU.MPEEngine60XX<mode = <SCL>>,
        ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64, clamp_high = 3.4028234663852886E+38 : f64, prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
        pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
        strides = [1, 1]
    } : tensor<280x1x64x1x1xf16, {order = #GNHWC}>, tensor<280x5120x64x1x1xf16, {order = #GNHWC}> -> tensor<280x1x5120x1x1xf16, {order = #GNHWC}>
    return %0 : tensor<280x1x5120x1x1xf16, {order = #GNHWC}>

    // CHECK:       VPU.NCE.MatMul
    // CHECK-SAME:  mpe_engine = #VPU.MPEEngine60XX<mode = <SCL>
    // CHECK: VPU.DPU.Workload outOffsets [0, 0, 0, 0, 0] outSizes [280, 1, 5120, 1, 1] pad [0, 0, 0, 0] <CUBOID_4x16>
}

// -----

#GNHWC = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4, d2)>

// CHECK-LABEL: @GroupedMatMulPreservesSixteenBySixteenForMultipleColumns
func.func @GroupedMatMulPreservesSixteenBySixteenForMultipleColumns(
        %input: tensor<2x1x64x1x2xf16, {order = #GNHWC}>,
        %weights: tensor<2x480x64x1x1xf16, {order = #GNHWC}>)
        -> tensor<2x1x480x1x2xf16, {order = #GNHWC}> {
    %0 = VPU.NCE.MatMul(%input, %weights) rawFilterShape [2, 480, 64, 1, 1] {
        resultSegmentSizes = array<i32: 1, 0, 0, 0>,
        mpe_engine = #VPU.MPEEngine60XX<mode = <SCL>>,
        ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64, clamp_high = 3.4028234663852886E+38 : f64, prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
        pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
        strides = [1, 1]
    } : tensor<2x1x64x1x2xf16, {order = #GNHWC}>, tensor<2x480x64x1x1xf16, {order = #GNHWC}> -> tensor<2x1x480x1x2xf16, {order = #GNHWC}>
    return %0 : tensor<2x1x480x1x2xf16, {order = #GNHWC}>

    // CHECK:       VPU.NCE.MatMul
    // CHECK-SAME:  mpe_engine = #VPU.MPEEngine60XX<mode = <SCL>
    // CHECK: VPU.DPU.Workload outOffsets [0, 0, 0, 0, 0] outSizes [2, 1, 480, 1, 2] pad [0, 0, 0, 0] <CUBOID_16x16>
}

// -----

#GNHWC = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4, d2)>

// CHECK-LABEL: @EncoderGroupedMatMulPreservesSixteenBySixteen
func.func @EncoderGroupedMatMulPreservesSixteenBySixteen(
        %input: tensor<2x1x64x5x5xf16, {order = #GNHWC}>,
        %weights: tensor<2x480x64x1x1xf16, {order = #GNHWC}>)
        -> tensor<2x1x480x5x5xf16, {order = #GNHWC}> {
    %0 = VPU.NCE.MatMul(%input, %weights) rawFilterShape [2, 480, 64, 1, 1] {
        resultSegmentSizes = array<i32: 1, 0, 0, 0>,
        mpe_engine = #VPU.MPEEngine60XX<mode = <SCL>>,
        ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64, clamp_high = 3.4028234663852886E+38 : f64, prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
        pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
        strides = [1, 1]
    } : tensor<2x1x64x5x5xf16, {order = #GNHWC}>, tensor<2x480x64x1x1xf16, {order = #GNHWC}> -> tensor<2x1x480x5x5xf16, {order = #GNHWC}>
    return %0 : tensor<2x1x480x5x5xf16, {order = #GNHWC}>

    // CHECK:       VPU.NCE.MatMul
    // CHECK-SAME:  mpe_engine = #VPU.MPEEngine60XX<mode = <SCL>
    // CHECK: VPU.DPU.Workload outOffsets [0, 0, 0, 0, 0] outSizes [2, 1, 480, 5, 5] pad [0, 0, 0, 0] <CUBOID_16x16>
}
