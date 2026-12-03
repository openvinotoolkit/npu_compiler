//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW" --wrap-in-vertical-fusion="workload-management-mode=FWLM_V1_PAGES"  %s | FileCheck %s
// REQUIRES: platform-NPU3720 || platform-NPU4000 || platform-NPU5010 || platform-NPU6010

// CHECK-LABEL: func.func @WrapGroupQuantCorrection
// CHECK-SAME: [[PARTIALS:%[^:]+]]: tensor<4x16384x1x1xf16>
// CHECK-SAME: [[ACTIVATION:%[^:]+]]: tensor<4x1x1x64xf16>
// CHECK-SAME: [[SCALES:%[^:]+]]: tensor<4x16384x1x1xf16>
// CHECK-SAME: [[ZERO_POINTS:%[^:]+]]: tensor<4x16384x1x1xui2>
// CHECK: [[VF:%.+]] = VPU.VerticalFusion ([[PARTIALS]] as [[VF_PARTIALS:%[^:]+]]:
// CHECK-SAME: [[ACTIVATION]] as [[VF_ACTIVATION:%[^:]+]]:
// CHECK-SAME: [[SCALES]] as [[VF_SCALES:%[^:]+]]:
// CHECK-SAME: [[ZERO_POINTS]] as [[VF_ZERO_POINTS:%[^:]+]]:
// CHECK-SAME: tilingStrategy = [1, 2, 1, 1]
// CHECK: [[CORRECTION:%.+]] = VPU.GroupQuantCorrection([[VF_PARTIALS]], [[VF_ACTIVATION]], [[VF_SCALES]], [[VF_ZERO_POINTS]])
// CHECK-SAME: tensor<4x16384x1x1xf16>, tensor<4x1x1x64xf16>, tensor<4x16384x1x1xf16>, tensor<4x16384x1x1xui2> -> tensor<1x16384x1x1xf32>
// CHECK: VPU.Yield [[CORRECTION]]
// CHECK: return [[VF]]
func.func @WrapGroupQuantCorrection(%partials: tensor<4x16384x1x1xf16>, %activation: tensor<4x1x1x64xf16>,
                                   %scales: tensor<4x16384x1x1xf16>, %zeroPoints: tensor<4x16384x1x1xui2>)
        -> tensor<1x16384x1x1xf32> {
    %result = VPU.GroupQuantCorrection(%partials, %activation, %scales, %zeroPoints)
        {tilingStrategy = [1, 2, 1, 1]}
        : tensor<4x16384x1x1xf16>, tensor<4x1x1x64xf16>, tensor<4x16384x1x1xf16>, tensor<4x16384x1x1xui2>
        -> tensor<1x16384x1x1xf32>
    return %result : tensor<1x16384x1x1xf32>
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>


// CHECK-LABEL: @WrapNCETiledTaskWith2dTiling
// CHECK-SAME:      [[INPUT0:%.+]]: tensor<1x32x256x256xf16, {order = #NHWC}>
// CHECK-SAME:      [[WEIGHTS:%.+]]: tensor<32x32x3x3xf16, {order = #NHWC}>
func.func @WrapNCETiledTaskWith2dTiling(%arg0: tensor<1x32x256x256xf16, {order = #NHWC}>, %weights: tensor<32x32x3x3xf16, {order = #NHWC}>) -> tensor<1x32x256x256xf16, {order = #NHWC}> {
       %0 = VPU.NCE.Convolution(%arg0, %weights) rawFilterShape [32, 32, 3, 3] {resultSegmentSizes = array<i32: 1, 0, 0, 0>, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
                pad = #VPU.Padding<left = 1 : i64, right = 1 : i64, top = 1 : i64, bottom = 1 : i64>,
                ppe = #VPU.PPEStub<>,
                
                strides = [1, 1],
                tilingStrategy = [1, 1, 2, 2]} : tensor<1x32x256x256xf16, {order = #NHWC}>, tensor<32x32x3x3xf16, {order = #NHWC}> -> tensor<1x32x256x256xf16, {order = #NHWC}>
    return %0 : tensor<1x32x256x256xf16, {order = #NHWC}>

    //CHECK:  VPU.VerticalFusion ([[INPUT0]] as [[ARG0:%.+]]: tensor<1x32x256x256xf16, {order = #NHWC}>, [[WEIGHTS]] as [[ARG1:%.+]]: tensor<32x32x3x3xf16, {order = #NHWC}>)
    //CHECK-SAME:  attributes {tilingStrategy = [1, 1, 2, 2]} -> tensor<1x32x256x256xf16, {order = #NHWC}> {
    //CHECK:  VPU.NCE.Convolution([[ARG0]], [[ARG1]]) rawFilterShape [32, 32, 3, 3] {
    // CHECK-SAME:  multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
    //CHECK-SAME:   pad = #VPU.Padding<left = 1 : i64, right = 1 : i64, top = 1 : i64, bottom = 1 : i64>,
    // CHECK-SAME:  strides = [1, 1]}
    //CHECK-SAME:  -> tensor<1x32x256x256xf16, {order = #NHWC}>
    //CHECK:    VPU.Yield
}
