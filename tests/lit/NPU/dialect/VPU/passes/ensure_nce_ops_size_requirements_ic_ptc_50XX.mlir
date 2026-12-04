//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-split-channel-for-dynamic-dequantize=true enable-ic-strategy-table=true" %s > %t.mlir
// RUN: FileCheck %s --input-file=%t.mlir --implicit-check-not=VPU.VerticalFusion --implicit-check-not=multiClusterStrategy --implicit-check-not=tilingStrategy
// RUN: vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-split-channel-for-dynamic-dequantize=true enable-ic-strategy-table=true" %t.mlir | FileCheck %s --implicit-check-not=VPU.VerticalFusion --implicit-check-not=multiClusterStrategy --implicit-check-not=tilingStrategy
// RUN: vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-split-channel-for-dynamic-dequantize=true" %s | FileCheck %s --check-prefix=NO-TABLE --implicit-check-not=ptc_ic_tiling
// REQUIRES: platform-NPU5010

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!qElemType = !quant.uniform<u2:f16, 1.000000e+00>
!input = tensor<1x5120x128x8xf16, {order = #NHWC}>
!filter = tensor<5120x5120x1x1xf16, {order = #NHWC}>
!output = tensor<1x5120x128x8xf16, {order = #NHWC}>

module @ICOnlyPTC {
    config.ExecutorResource 2 of @DMA_NN
    config.Resources 3 of @NCE at 2.100000e+03 MHz {
        config.MemoryResource 1571840 bytes of @CMX_NN
        config.ExecutorResource 1 of @DPU
        config.ExecutorResource 2 of @SHAVE_ACT
    }

    // The descriptor matches the o_proj 5120x5120 (1024 tokens) entry, independent of location.
    // CHECK-LABEL: func.func @ICOnlyPTC(
    // CHECK-SAME: [[INPUT:%[^:]+]]:
    // CHECK-SAME: [[WEIGHTS:%[^:]+]]:
    // CHECK: VPU.Slice [[INPUT]] [0, 0, 0, 0] [1, 1280, 128, 8]
    // CHECK: VPU.Slice [[WEIGHTS]] [0, 0, 0, 0] [1, 5120, 20, 64]
    // CHECK: VPU.DynamicDequantize
    // CHECK: [[CONV0:%.+]] = VPU.NCE.Convolution
    // CHECK-SAME: ptc_ic_tiling = 4 : i64
    // CHECK: [[CONV1:%.+]] = VPU.NCE.Convolution
    // CHECK-SAME: ptc_ic_tiling = 4 : i64
    // CHECK: [[CONV2:%.+]] = VPU.NCE.Convolution
    // CHECK-SAME: ptc_ic_tiling = 4 : i64
    // CHECK: [[CONV3:%.+]] = VPU.NCE.Convolution
    // CHECK-SAME: ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK: [[ADD0:%.+]] = VPU.NCE.Eltwise([[CONV0]], [[CONV1]])
    // CHECK: [[ADD1:%.+]] = VPU.NCE.Eltwise([[ADD0]], [[CONV2]])
    // CHECK: [[ADD2:%.+]] = VPU.NCE.Eltwise([[ADD1]], [[CONV3]])
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return [[ADD2]]
    func.func @ICOnlyPTC(%input0: !input, %weights: tensor<1x5120x80x64x!qElemType>,
                         %scales: tensor<1x5120x80x1xf16>, %zp: tensor<1x5120x80x1xui2>) -> !output {
        %weights_table = const.Declare tensor<5120x1x1x4xsi32> = dense<0> : tensor<5120x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x5120x80x64x!qElemType>, tensor<1x5120x80x1xf16>, tensor<1x5120x80x1xui2> -> tensor<1x5120x80x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [5120, 5120, 1, 1]} :
            tensor<1x5120x80x64xf16> -> tensor<5120x5120x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<5120x5120x1x1xf16> -> !filter
        %conv = VPU.NCE.Convolution(%input0, %filter, %weights_table)
            rawFilterShape [5120, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            !input, !filter, tensor<5120x1x1x4xsi32> -> !output
        return %conv : !output
    }

    // CHECK-LABEL: func.func @DownProjectionICOnly(
    // CHECK-SAME: [[INPUT:%[^:]+]]:
    // CHECK-SAME: [[WEIGHTS:%[^:]+]]:
    // CHECK: VPU.Slice [[INPUT]] [0, 0, 0, 0] [1, 1280, 128, 8]
    // CHECK: VPU.Slice [[WEIGHTS]] [0, 0, 0, 0] [1, 5120, 20, 64]
    // CHECK-COUNT-14: VPU.NCE.Convolution
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-13: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @DownProjectionICOnly(
            %input0: tensor<1x17920x128x8xf16, {order = #NHWC}>, %weights: tensor<1x5120x280x64x!qElemType>,
            %scales: tensor<1x5120x280x1xf16>, %zp: tensor<1x5120x280x1xui2>)
            -> tensor<1x5120x128x8xf16, {order = #NHWC}> {
        %weights_table = const.Declare tensor<5120x1x1x4xsi32> = dense<0> : tensor<5120x1x1x4xsi32>
        %dequant = VPU.DynamicDequantize(%weights, %scales, %zp) {dstElemType = f16} :
            tensor<1x5120x280x64x!qElemType>, tensor<1x5120x280x1xf16>, tensor<1x5120x280x1xui2> -> tensor<1x5120x280x64xf16>
        %reshape = VPU.AffineReshape(%dequant) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [5120, 17920, 1, 1]} :
            tensor<1x5120x280x64xf16> -> tensor<5120x17920x1x1xf16>
        %filter = VPU.PermuteCast(%reshape) {dst_order = #NHWC, mem_perm = #NHWC} :
            tensor<5120x17920x1x1xf16> -> tensor<5120x17920x1x1xf16, {order = #NHWC}>
        %conv = VPU.NCE.Convolution(%input0, %filter, %weights_table)
            rawFilterShape [5120, 17920, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            tensor<1x17920x128x8xf16, {order = #NHWC}>,
            tensor<5120x17920x1x1xf16, {order = #NHWC}>, tensor<5120x1x1x4xsi32>
            -> tensor<1x5120x128x8xf16, {order = #NHWC}>
        return %conv : tensor<1x5120x128x8xf16, {order = #NHWC}>
    }

    // Same descriptor as @ICOnlyPTC with a filter that is not produced by DynamicDequantize: the entry still matches.
    // CHECK-LABEL: func.func @PlainFilterMatched(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @PlainFilterMatched(%input0: !input, %input1: !filter) -> !output {
        %weights_table = const.Declare tensor<5120x1x1x4xsi32> = dense<0> : tensor<5120x1x1x4xsi32>
        %conv = VPU.NCE.Convolution(%input0, %input1, %weights_table)
            rawFilterShape [5120, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            !input, !filter, tensor<5120x1x1x4xsi32> -> !output
        return %conv : !output
    }
}

// Without enable-ic-strategy-table the table is ignored and the default IC split applies.
// NO-TABLE-LABEL: func.func @ICOnlyPTC(
// NO-TABLE-COUNT-2: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 2560, 1, 1]
// NO-TABLE-NOT: VPU.NCE.Convolution
// NO-TABLE-COUNT-1: VPU.NCE.Eltwise
// NO-TABLE-NOT: VPU.NCE.Eltwise
// NO-TABLE: return
// NO-TABLE-LABEL: func.func @DownProjectionICOnly(
// NO-TABLE-COUNT-5: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 3584, 1, 1]
// NO-TABLE-NOT: VPU.NCE.Convolution
// NO-TABLE-COUNT-4: VPU.NCE.Eltwise
// NO-TABLE-NOT: VPU.NCE.Eltwise
// NO-TABLE: return
// NO-TABLE-LABEL: func.func @PlainFilterMatched(
// NO-TABLE-COUNT-2: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 2560, 1, 1]
// NO-TABLE-NOT: VPU.NCE.Convolution
// NO-TABLE-COUNT-1: VPU.NCE.Eltwise
// NO-TABLE-NOT: VPU.NCE.Eltwise
// NO-TABLE: return
