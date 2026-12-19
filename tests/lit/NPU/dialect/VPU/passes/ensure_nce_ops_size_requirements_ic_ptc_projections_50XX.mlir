//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="skip-conv-oc=SKIP_LARGE_SPATIAL skip-eltwise-oc=SKIP_ALL enable-split-channel-for-dynamic-dequantize=true enable-ic-strategy-table=true" %s 2>&1 | FileCheck %s --implicit-check-not="cannot be applied"
// REQUIRES: platform-NPU5010

// Each function is a projection covered by the embedded IC strategy table, with its u2/ui2
// DynamicDequantize weight chain: the entry must match and its chunk count must be applicable.
// The pass options mirror the first EnsureNCEOpsSizeRequirements instance of the NPU50XX pipeline.

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!qElemType = !quant.uniform<u2:f16, 1.000000e+00>

module @ICTableProjections {
    config.ExecutorResource 2 of @DMA_NN
    config.Resources 3 of @NCE at 2.100000e+03 MHz {
        config.MemoryResource 1571840 bytes of @CMX_NN
        config.ExecutorResource 1 of @DPU
        config.ExecutorResource 2 of @SHAVE_ACT
    }

    // CHECK-LABEL: func.func @QKVProjectionH128(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [7680, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @QKVProjectionH128(%input: tensor<1x5120x128x8xf16, {order = #NHWC}>, %weights: tensor<1x7680x80x64x!qElemType>,
            %scales: tensor<1x7680x80x1xf16>, %zp: tensor<1x7680x80x1xui2>) -> tensor<1x7680x128x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<7680x1x1x4xsi32> = dense<0> : tensor<7680x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x7680x80x64x!qElemType>, tensor<1x7680x80x1xf16>, tensor<1x7680x80x1xui2> -> tensor<1x7680x80x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [7680, 5120, 1, 1]} :
            tensor<1x7680x80x64xf16> -> tensor<7680x5120x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<7680x5120x1x1xf16> -> tensor<7680x5120x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [7680, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x5120x128x8xf16, {order = #NHWC}>, tensor<7680x5120x1x1xf16, {order = #NHWC}>, tensor<7680x1x1x4xsi32> -> tensor<1x7680x128x8xf16, {order = #NHWC}>
        return %conv : tensor<1x7680x128x8xf16, {order = #NHWC}>
    }

    // CHECK-LABEL: func.func @OutProjectionH128(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @OutProjectionH128(%input: tensor<1x5120x128x8xf16, {order = #NHWC}>, %weights: tensor<1x5120x80x64x!qElemType>,
            %scales: tensor<1x5120x80x1xf16>, %zp: tensor<1x5120x80x1xui2>) -> tensor<1x5120x128x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<5120x1x1x4xsi32> = dense<0> : tensor<5120x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x5120x80x64x!qElemType>, tensor<1x5120x80x1xf16>, tensor<1x5120x80x1xui2> -> tensor<1x5120x80x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [5120, 5120, 1, 1]} :
            tensor<1x5120x80x64xf16> -> tensor<5120x5120x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<5120x5120x1x1xf16> -> tensor<5120x5120x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [5120, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x5120x128x8xf16, {order = #NHWC}>, tensor<5120x5120x1x1xf16, {order = #NHWC}>, tensor<5120x1x1x4xsi32> -> tensor<1x5120x128x8xf16, {order = #NHWC}>
        return %conv : tensor<1x5120x128x8xf16, {order = #NHWC}>
    }

    // CHECK-LABEL: func.func @GateUpProjectionH128(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [17920, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @GateUpProjectionH128(%input: tensor<1x5120x128x8xf16, {order = #NHWC}>, %weights: tensor<1x17920x80x64x!qElemType>,
            %scales: tensor<1x17920x80x1xf16>, %zp: tensor<1x17920x80x1xui2>) -> tensor<1x17920x128x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<17920x1x1x4xsi32> = dense<0> : tensor<17920x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x17920x80x64x!qElemType>, tensor<1x17920x80x1xf16>, tensor<1x17920x80x1xui2> -> tensor<1x17920x80x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [17920, 5120, 1, 1]} :
            tensor<1x17920x80x64xf16> -> tensor<17920x5120x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<17920x5120x1x1xf16> -> tensor<17920x5120x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [17920, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x5120x128x8xf16, {order = #NHWC}>, tensor<17920x5120x1x1xf16, {order = #NHWC}>, tensor<17920x1x1x4xsi32> -> tensor<1x17920x128x8xf16, {order = #NHWC}>
        return %conv : tensor<1x17920x128x8xf16, {order = #NHWC}>
    }

    // CHECK-LABEL: func.func @DownProjectionH128(
    // CHECK-COUNT-14: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 1280, 1, 1] {{.*}}ptc_ic_tiling = 14 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-13: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @DownProjectionH128(%input: tensor<1x17920x128x8xf16, {order = #NHWC}>, %weights: tensor<1x5120x280x64x!qElemType>,
            %scales: tensor<1x5120x280x1xf16>, %zp: tensor<1x5120x280x1xui2>) -> tensor<1x5120x128x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<5120x1x1x4xsi32> = dense<0> : tensor<5120x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x5120x280x64x!qElemType>, tensor<1x5120x280x1xf16>, tensor<1x5120x280x1xui2> -> tensor<1x5120x280x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [5120, 17920, 1, 1]} :
            tensor<1x5120x280x64xf16> -> tensor<5120x17920x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<5120x17920x1x1xf16> -> tensor<5120x17920x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [5120, 17920, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x17920x128x8xf16, {order = #NHWC}>, tensor<5120x17920x1x1xf16, {order = #NHWC}>, tensor<5120x1x1x4xsi32> -> tensor<1x5120x128x8xf16, {order = #NHWC}>
        return %conv : tensor<1x5120x128x8xf16, {order = #NHWC}>
    }

    // CHECK-LABEL: func.func @QKVProjectionH64(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [7680, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @QKVProjectionH64(%input: tensor<1x5120x64x8xf16, {order = #NHWC}>, %weights: tensor<1x7680x80x64x!qElemType>,
            %scales: tensor<1x7680x80x1xf16>, %zp: tensor<1x7680x80x1xui2>) -> tensor<1x7680x64x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<7680x1x1x4xsi32> = dense<0> : tensor<7680x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x7680x80x64x!qElemType>, tensor<1x7680x80x1xf16>, tensor<1x7680x80x1xui2> -> tensor<1x7680x80x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [7680, 5120, 1, 1]} :
            tensor<1x7680x80x64xf16> -> tensor<7680x5120x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<7680x5120x1x1xf16> -> tensor<7680x5120x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [7680, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x5120x64x8xf16, {order = #NHWC}>, tensor<7680x5120x1x1xf16, {order = #NHWC}>, tensor<7680x1x1x4xsi32> -> tensor<1x7680x64x8xf16, {order = #NHWC}>
        return %conv : tensor<1x7680x64x8xf16, {order = #NHWC}>
    }

    // CHECK-LABEL: func.func @OutProjectionH64(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @OutProjectionH64(%input: tensor<1x5120x64x8xf16, {order = #NHWC}>, %weights: tensor<1x5120x80x64x!qElemType>,
            %scales: tensor<1x5120x80x1xf16>, %zp: tensor<1x5120x80x1xui2>) -> tensor<1x5120x64x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<5120x1x1x4xsi32> = dense<0> : tensor<5120x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x5120x80x64x!qElemType>, tensor<1x5120x80x1xf16>, tensor<1x5120x80x1xui2> -> tensor<1x5120x80x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [5120, 5120, 1, 1]} :
            tensor<1x5120x80x64xf16> -> tensor<5120x5120x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<5120x5120x1x1xf16> -> tensor<5120x5120x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [5120, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x5120x64x8xf16, {order = #NHWC}>, tensor<5120x5120x1x1xf16, {order = #NHWC}>, tensor<5120x1x1x4xsi32> -> tensor<1x5120x64x8xf16, {order = #NHWC}>
        return %conv : tensor<1x5120x64x8xf16, {order = #NHWC}>
    }

    // CHECK-LABEL: func.func @GateUpProjectionH64(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [17920, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @GateUpProjectionH64(%input: tensor<1x5120x64x8xf16, {order = #NHWC}>, %weights: tensor<1x17920x80x64x!qElemType>,
            %scales: tensor<1x17920x80x1xf16>, %zp: tensor<1x17920x80x1xui2>) -> tensor<1x17920x64x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<17920x1x1x4xsi32> = dense<0> : tensor<17920x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x17920x80x64x!qElemType>, tensor<1x17920x80x1xf16>, tensor<1x17920x80x1xui2> -> tensor<1x17920x80x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [17920, 5120, 1, 1]} :
            tensor<1x17920x80x64xf16> -> tensor<17920x5120x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<17920x5120x1x1xf16> -> tensor<17920x5120x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [17920, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x5120x64x8xf16, {order = #NHWC}>, tensor<17920x5120x1x1xf16, {order = #NHWC}>, tensor<17920x1x1x4xsi32> -> tensor<1x17920x64x8xf16, {order = #NHWC}>
        return %conv : tensor<1x17920x64x8xf16, {order = #NHWC}>
    }

    // CHECK-LABEL: func.func @DownProjectionH64(
    // CHECK-COUNT-14: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 1280, 1, 1] {{.*}}ptc_ic_tiling = 14 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-13: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @DownProjectionH64(%input: tensor<1x17920x64x8xf16, {order = #NHWC}>, %weights: tensor<1x5120x280x64x!qElemType>,
            %scales: tensor<1x5120x280x1xf16>, %zp: tensor<1x5120x280x1xui2>) -> tensor<1x5120x64x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<5120x1x1x4xsi32> = dense<0> : tensor<5120x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x5120x280x64x!qElemType>, tensor<1x5120x280x1xf16>, tensor<1x5120x280x1xui2> -> tensor<1x5120x280x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [5120, 17920, 1, 1]} :
            tensor<1x5120x280x64xf16> -> tensor<5120x17920x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<5120x17920x1x1xf16> -> tensor<5120x17920x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [5120, 17920, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x17920x64x8xf16, {order = #NHWC}>, tensor<5120x17920x1x1xf16, {order = #NHWC}>, tensor<5120x1x1x4xsi32> -> tensor<1x5120x64x8xf16, {order = #NHWC}>
        return %conv : tensor<1x5120x64x8xf16, {order = #NHWC}>
    }

    // CHECK-LABEL: func.func @QKVProjection7168H128(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [7168, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @QKVProjection7168H128(%input: tensor<1x5120x128x8xf16, {order = #NHWC}>, %weights: tensor<1x7168x80x64x!qElemType>,
            %scales: tensor<1x7168x80x1xf16>, %zp: tensor<1x7168x80x1xui2>) -> tensor<1x7168x128x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<7168x1x1x4xsi32> = dense<0> : tensor<7168x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x7168x80x64x!qElemType>, tensor<1x7168x80x1xf16>, tensor<1x7168x80x1xui2> -> tensor<1x7168x80x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [7168, 5120, 1, 1]} :
            tensor<1x7168x80x64xf16> -> tensor<7168x5120x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<7168x5120x1x1xf16> -> tensor<7168x5120x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [7168, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x5120x128x8xf16, {order = #NHWC}>, tensor<7168x5120x1x1xf16, {order = #NHWC}>, tensor<7168x1x1x4xsi32> -> tensor<1x7168x128x8xf16, {order = #NHWC}>
        return %conv : tensor<1x7168x128x8xf16, {order = #NHWC}>
    }

    // CHECK-LABEL: func.func @GateUpProjection13696H128(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [13696, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @GateUpProjection13696H128(%input: tensor<1x5120x128x8xf16, {order = #NHWC}>, %weights: tensor<1x13696x80x64x!qElemType>,
            %scales: tensor<1x13696x80x1xf16>, %zp: tensor<1x13696x80x1xui2>) -> tensor<1x13696x128x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<13696x1x1x4xsi32> = dense<0> : tensor<13696x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x13696x80x64x!qElemType>, tensor<1x13696x80x1xf16>, tensor<1x13696x80x1xui2> -> tensor<1x13696x80x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [13696, 5120, 1, 1]} :
            tensor<1x13696x80x64xf16> -> tensor<13696x5120x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<13696x5120x1x1xf16> -> tensor<13696x5120x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [13696, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x5120x128x8xf16, {order = #NHWC}>, tensor<13696x5120x1x1xf16, {order = #NHWC}>, tensor<13696x1x1x4xsi32> -> tensor<1x13696x128x8xf16, {order = #NHWC}>
        return %conv : tensor<1x13696x128x8xf16, {order = #NHWC}>
    }

    // In the model this projection's filter may come through an f16 MaxPool transpose; the entry matches either way.
    // CHECK-LABEL: func.func @DownProjection13696H128(
    // CHECK-COUNT-10: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 1280, 1, 1] {{.*}}ptc_ic_tiling = 11 : i64
    // CHECK: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 896, 1, 1] {{.*}}ptc_ic_tiling = 11 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-10: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @DownProjection13696H128(%input: tensor<1x13696x128x8xf16, {order = #NHWC}>, %weights: tensor<1x5120x214x64x!qElemType>,
            %scales: tensor<1x5120x214x1xf16>, %zp: tensor<1x5120x214x1xui2>) -> tensor<1x5120x128x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<5120x1x1x4xsi32> = dense<0> : tensor<5120x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x5120x214x64x!qElemType>, tensor<1x5120x214x1xf16>, tensor<1x5120x214x1xui2> -> tensor<1x5120x214x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [5120, 13696, 1, 1]} :
            tensor<1x5120x214x64xf16> -> tensor<5120x13696x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<5120x13696x1x1xf16> -> tensor<5120x13696x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [5120, 13696, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x13696x128x8xf16, {order = #NHWC}>, tensor<5120x13696x1x1xf16, {order = #NHWC}>, tensor<5120x1x1x4xsi32> -> tensor<1x5120x128x8xf16, {order = #NHWC}>
        return %conv : tensor<1x5120x128x8xf16, {order = #NHWC}>
    }

    // CHECK-LABEL: func.func @QKVProjection7168H64(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [7168, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @QKVProjection7168H64(%input: tensor<1x5120x64x8xf16, {order = #NHWC}>, %weights: tensor<1x7168x80x64x!qElemType>,
            %scales: tensor<1x7168x80x1xf16>, %zp: tensor<1x7168x80x1xui2>) -> tensor<1x7168x64x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<7168x1x1x4xsi32> = dense<0> : tensor<7168x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x7168x80x64x!qElemType>, tensor<1x7168x80x1xf16>, tensor<1x7168x80x1xui2> -> tensor<1x7168x80x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [7168, 5120, 1, 1]} :
            tensor<1x7168x80x64xf16> -> tensor<7168x5120x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<7168x5120x1x1xf16> -> tensor<7168x5120x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [7168, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x5120x64x8xf16, {order = #NHWC}>, tensor<7168x5120x1x1xf16, {order = #NHWC}>, tensor<7168x1x1x4xsi32> -> tensor<1x7168x64x8xf16, {order = #NHWC}>
        return %conv : tensor<1x7168x64x8xf16, {order = #NHWC}>
    }

    // CHECK-LABEL: func.func @GateUpProjection13696H64(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [13696, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @GateUpProjection13696H64(%input: tensor<1x5120x64x8xf16, {order = #NHWC}>, %weights: tensor<1x13696x80x64x!qElemType>,
            %scales: tensor<1x13696x80x1xf16>, %zp: tensor<1x13696x80x1xui2>) -> tensor<1x13696x64x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<13696x1x1x4xsi32> = dense<0> : tensor<13696x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x13696x80x64x!qElemType>, tensor<1x13696x80x1xf16>, tensor<1x13696x80x1xui2> -> tensor<1x13696x80x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [13696, 5120, 1, 1]} :
            tensor<1x13696x80x64xf16> -> tensor<13696x5120x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<13696x5120x1x1xf16> -> tensor<13696x5120x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [13696, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x5120x64x8xf16, {order = #NHWC}>, tensor<13696x5120x1x1xf16, {order = #NHWC}>, tensor<13696x1x1x4xsi32> -> tensor<1x13696x64x8xf16, {order = #NHWC}>
        return %conv : tensor<1x13696x64x8xf16, {order = #NHWC}>
    }

    // In the model this projection's filter may come through an f16 MaxPool transpose; the entry matches either way.
    // CHECK-LABEL: func.func @DownProjection13696H64(
    // CHECK-COUNT-10: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 1280, 1, 1] {{.*}}ptc_ic_tiling = 11 : i64
    // CHECK: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 896, 1, 1] {{.*}}ptc_ic_tiling = 11 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-10: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @DownProjection13696H64(%input: tensor<1x13696x64x8xf16, {order = #NHWC}>, %weights: tensor<1x5120x214x64x!qElemType>,
            %scales: tensor<1x5120x214x1xf16>, %zp: tensor<1x5120x214x1xui2>) -> tensor<1x5120x64x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<5120x1x1x4xsi32> = dense<0> : tensor<5120x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x5120x214x64x!qElemType>, tensor<1x5120x214x1xf16>, tensor<1x5120x214x1xui2> -> tensor<1x5120x214x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [5120, 13696, 1, 1]} :
            tensor<1x5120x214x64xf16> -> tensor<5120x13696x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<5120x13696x1x1xf16> -> tensor<5120x13696x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [5120, 13696, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x13696x64x8xf16, {order = #NHWC}>, tensor<5120x13696x1x1xf16, {order = #NHWC}>, tensor<5120x1x1x4xsi32> -> tensor<1x5120x64x8xf16, {order = #NHWC}>
        return %conv : tensor<1x5120x64x8xf16, {order = #NHWC}>
    }

    // The filter chain of this projection in ORCA v1.1.0 prefill, as it reaches the first pass instance: the
    // DynamicDequantize output is transposed in f16 by an NCE.MaxPool. The entry matches, and the IC alignment
    // comes from the activation and weights only, as in the model.
    // CHECK-LABEL: func.func @DownProjection13696H64ViaF16Transpose(
    // CHECK: VPU.NCE.MaxPool
    // CHECK-COUNT-10: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 1248, 1, 1] {{.*}}ptc_ic_tiling = 11 : i64
    // CHECK: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 1216, 1, 1] {{.*}}ptc_ic_tiling = 11 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-10: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @DownProjection13696H64ViaF16Transpose(%input: tensor<1x13696x64x8xf16, {order = #NHWC}>,
            %weights: tensor<1x214x5120x64x!qElemType>, %scales: tensor<1x214x5120x1xf16>,
            %zp: tensor<1x214x5120x1xui2>) -> tensor<1x5120x64x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<5120x1x1x4xsi32> = dense<0> : tensor<5120x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x214x5120x64x!qElemType>, tensor<1x214x5120x1xf16>, tensor<1x214x5120x1xui2> -> tensor<1x214x5120x64xf16>
        %transpose_in = VPU.PermuteCast(%dequant) {dst_order = #NHWC, mem_perm = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>} :
            tensor<1x214x5120x64xf16> -> tensor<1x64x214x5120xf16, {order = #NHWC}>
        %transpose = VPU.NCE.MaxPool(%transpose_in) {kernel_size = [1, 1], mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64, scale = 1.000000e+00 : f64,
                              prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 0.000000e+00 : f64>,
             resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]}
            -> tensor<1x64x214x5120xf16, {order = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2, d1)>}>
        %transpose_out = VPU.PermuteCast(%transpose) {dst_order = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                                                      mem_perm = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>} :
            tensor<1x64x214x5120xf16, {order = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2, d1)>}> -> tensor<1x5120x214x64xf16>
        %reshape = VPU.AffineReshape(%transpose_out) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [5120, 13696, 1, 1]} :
            tensor<1x5120x214x64xf16> -> tensor<5120x13696x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<5120x13696x1x1xf16> -> tensor<5120x13696x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input, %filter, %weights_table) rawFilterShape [5120, 13696, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x13696x64x8xf16, {order = #NHWC}>, tensor<5120x13696x1x1xf16, {order = #NHWC}>, tensor<5120x1x1x4xsi32> -> tensor<1x5120x64x8xf16, {order = #NHWC}>
        return %conv : tensor<1x5120x64x8xf16, {order = #NHWC}>
    }
}
