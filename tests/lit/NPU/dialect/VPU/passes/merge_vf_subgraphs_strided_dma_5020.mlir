//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW allow-custom-values=true" --merge-vertical-fusion-subgraphs="enable-vertical-fusion-pipelining=true tiling-mode=PREFETCHING workload-management-mode=FWLM_V1_PAGES" %s | FileCheck %s
// REQUIRES: platform-NPU5020

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// Splitting channels of a channel-innermost tensor into 96 tiles makes every DDR DMA row 64 B long.
// The merged region must keep channel tiles wide and add a spatial split instead.

// CHECK-LABEL: @AvoidNarrowChannelSplitOnNHWC
// CHECK-SAME:      [[INPUT:%.+]]: tensor<1x1x4096x3072xf32>
// CHECK-SAME:      [[WEIGHTS:%.+]]: tensor<3072x16x1x1xf16, {order = #NHWC}>
func.func @AvoidNarrowChannelSplitOnNHWC(%arg0: tensor<1x1x4096x3072xf32>,
                                         %arg1: tensor<3072x16x1x1xf16, {order = #NHWC}>)
                                         -> tensor<1x3072x512x8xf16, {order = #NHWC}> {
    %cst = const.Declare tensor<3072x1x1x4xsi32> = dense<1> : tensor<3072x1x1x4xsi32>
    %0 = VPU.VerticalFusion (%arg0 as %arg2: tensor<1x1x4096x3072xf32>)
            attributes {tilingStrategy = [1, 1, 38, 1]} -> tensor<1x1x4096x3072xf16> {
        %2 = VPU.Convert(%arg2) {dstElemType = f16} : tensor<1x1x4096x3072xf32> -> tensor<1x1x4096x3072xf16>
        VPU.Yield %2
    }
    %1 = VPU.VerticalFusion (%0 as %arg2: tensor<1x1x4096x3072xf16>,
                             %arg1 as %arg3: tensor<3072x16x1x1xf16, {order = #NHWC}>,
                             %cst as %arg4: tensor<3072x1x1x4xsi32>)
            attributes {tilingStrategy = [1, 48, 1, 1]} -> tensor<1x3072x512x8xf16, {order = #NHWC}> {
        %2 = VPU.AffineReshape(%arg2) {dim_mapping = [[0], [0], [1, 2], [3]], shape_value = [1, 4096, 1, 3072]}
                : tensor<1x1x4096x3072xf16> -> tensor<1x4096x1x3072xf16>
        %3 = VPU.PermuteCast(%2) {dst_order = #NHWC, mem_perm = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>}
                : tensor<1x4096x1x3072xf16> -> tensor<1x3072x4096x1xf16, {order = #NHWC}>
        %4 = VPU.AffineReshape(%3) {dim_mapping = [[0], [1], [2, 3], [3]], shape_value = [1, 3072, 512, 8]}
                : tensor<1x3072x4096x1xf16, {order = #NHWC}> -> tensor<1x3072x512x8xf16, {order = #NHWC}>
        %5 = VPU.NCE.DepthConvolution(%4, %arg3, %arg4) rawFilterShape [3072, 1, 1, 1] {
                pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
                ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                                 clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                                 prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64,
                                 adder = 0.000000e+00 : f64>,
                resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]}
                -> tensor<1x3072x512x8xf16, {order = #NHWC}>
        VPU.Yield %5
    }
    return %1 : tensor<1x3072x512x8xf16, {order = #NHWC}>

    // CHECK:       [[VF:%.+]] = VPU.VerticalFusion ([[INPUT]] as {{[^:]+}}: tensor<1x1x4096x3072xf32>,
    // CHECK-SAME:                                   [[WEIGHTS]] as {{[^:]+}}: tensor<3072x16x1x1xf16, {order = #NHWC}>
    // CHECK-SAME:      attributes {scenario = #VPU.vf_scenario<FULL_PREFETCHING>, tilingStrategy = [1, 12, 7, 1]}
    // CHECK:         VPU.Convert
    // CHECK:         VPU.NCE.DepthConvolution
    // CHECK:       return [[VF]]
}
