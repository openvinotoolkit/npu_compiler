//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --mlir-disable-threading --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-output-ensurance=false enable-ic-strategy-table=true" %s 2>&1 | FileCheck %s
// RUN: vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-output-ensurance=false" %s | FileCheck %s --check-prefix=NO-TABLE --implicit-check-not=ptc_ic_tiling
// REQUIRES: platform-NPU5010

// Convolutions matching the o_proj 5120x5120 entry whose operands the IC split cannot rewrite fall back to the
// default IC decision. The CMX size keeps the default pipelining-aware split from splitting these convolutions,
// so a split can only come from the table.

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!input = tensor<1x5120x128x8xf16, {order = #NHWC}>
!sparseInput = !VPU.SparseTensor<data=tensor<1x5120x128x8xf16, {order = #NHWC}>,
                                 sparsity_map=tensor<1x5120x128x8xi1, {order = #NHWC}>>
!filter = tensor<5120x5120x1x1xf16, {order = #NHWC}>
!output = tensor<1x5120x128x8xf16, {order = #NHWC}>

// CHECK-DAG: IC strategy table entry 9297e99e995b9bc3 (ic_tiling=4) cannot be applied to {{.*}}RuntimeWeightsTable
// CHECK-DAG: IC strategy table entry 9297e99e995b9bc3 (ic_tiling=4) cannot be applied to {{.*}}SparseInput

module @ICTableIneligible {
    config.ExecutorResource 2 of @DMA_NN
    config.Resources 3 of @NCE at 2.100000e+03 MHz {
        config.MemoryResource 4194304 bytes of @CMX_NN
        config.ExecutorResource 1 of @DPU
        config.ExecutorResource 2 of @SHAVE_ACT
    }

    // CHECK-LABEL: func.func @RuntimeWeightsTable(
    // CHECK: [[CONV:%.+]] = VPU.NCE.Convolution
    // CHECK-NOT: ptc_ic_tiling
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK: return [[CONV]]
    func.func @RuntimeWeightsTable(%input0: !input, %input1: !filter, %weights_table: tensor<5120x1x1x4xsi32>)
            -> !output {
        %conv = VPU.NCE.Convolution(%input0, %input1, %weights_table)
            rawFilterShape [5120, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            !input, !filter, tensor<5120x1x1x4xsi32> -> !output loc("RuntimeWeightsTable")
        return %conv : !output
    }

    // CHECK-LABEL: func.func @SparseInput(
    // CHECK: [[CONV:%.+]] = VPU.NCE.Convolution
    // CHECK-NOT: ptc_ic_tiling
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK: return [[CONV]]
    func.func @SparseInput(%input0: !sparseInput, %input1: !filter) -> !output {
        %weights_table = const.Declare tensor<5120x1x1x4xsi32> = dense<0> : tensor<5120x1x1x4xsi32>
        %conv = VPU.NCE.Convolution(%input0, %input1, %weights_table)
            rawFilterShape [5120, 5120, 1, 1]
            {resultSegmentSizes = array<i32: 1, 0, 0, 0>,
             ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -3.4028234663852886E+38 : f64,
                              clamp_high = 3.4028234663852886E+38 : f64,
                              prelu_alpha = [1.000000e+00], adder = 0.000000e+00 : f64>,
             pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
             strides = [1, 1]} :
            !sparseInput, !filter, tensor<5120x1x1x4xsi32> -> !output loc("SparseInput")
        return %conv : !output
    }

    // Same descriptor with supported operands: the entry applies.
    // CHECK-LABEL: func.func @SupportedOperands(
    // CHECK-COUNT-4: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 1280, 1, 1] {{.*}}ptc_ic_tiling = 4 : i64
    // CHECK-NOT: VPU.NCE.Convolution
    // CHECK-COUNT-3: VPU.NCE.Eltwise
    // CHECK-NOT: VPU.NCE.Eltwise
    // CHECK: return
    func.func @SupportedOperands(%input0: !input, %input1: !filter) -> !output {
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

// Without the table no convolution is split.
// NO-TABLE-LABEL: func.func @RuntimeWeightsTable(
// NO-TABLE-COUNT-1: VPU.NCE.Convolution
// NO-TABLE-NOT: VPU.NCE.Convolution
// NO-TABLE-LABEL: func.func @SparseInput(
// NO-TABLE-COUNT-1: VPU.NCE.Convolution
// NO-TABLE-NOT: VPU.NCE.Convolution
// NO-TABLE-LABEL: func.func @SupportedOperands(
// NO-TABLE-COUNT-1: VPU.NCE.Convolution
// NO-TABLE-NOT: VPU.NCE.Convolution
// NO-TABLE: return
