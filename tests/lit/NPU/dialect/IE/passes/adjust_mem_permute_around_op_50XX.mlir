//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform%" --adjust-mem-permute-around-op %s | FileCheck %s
// REQUIRES: platform-NPU5010

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>

// CHECK-LABEL: @AdjustForDynamicDequantizeFuseZpPermute
// CHECK-SAME:  [[INPUT:%.+]]: tensor<1x14x5120x64xui2>, [[SCALE:%.+]]: tensor<14x5120xf16>, [[ZP:%.+]]: tensor<14x5120x1xui2>
func.func @AdjustForDynamicDequantizeFuseZpPermute(%arg0: tensor<1x14x5120x64xui2>, %arg1: tensor<14x5120xf16>, %arg2: tensor<14x5120x1xui2>) -> tensor<1x5120x14x64xf16> {
    %0 = IE.QuantizeCast(%arg0) {dstElemType = !quant.uniform<u2:f16, 1.000000e+00>} : tensor<1x14x5120x64xui2> -> tensor<1x14x5120x64x!quant.uniform<u2:f16, 1.000000e+00>>
    %1 = IE.AffineReshape(%arg1) {dim_mapping = [[0, 1], [2, 3]], shape_value = [1, 14, 5120, 1]} : tensor<14x5120xf16> -> tensor<1x14x5120x1xf16>
    %2 = IE.AffineReshape(%arg2) {dim_mapping = [[0, 1], [2], [3]], shape_value = [1, 14, 5120, 1]} : tensor<14x5120x1xui2> -> tensor<1x14x5120x1xui2>
    %3 = IE.DynamicDequantize(%0, %1, %2) {dstElemType = f16} : tensor<1x14x5120x64x!quant.uniform<u2:f16, 1.000000e+00>>, tensor<1x14x5120x1xf16>, tensor<1x14x5120x1xui2> -> tensor<1x14x5120x64xf16>
    %4 = IE.MemPermute(%3) {dst_order = #NCHW, mem_perm = #NHCW} : tensor<1x14x5120x64xf16> -> tensor<1x5120x14x64xf16>
    return %4 : tensor<1x5120x14x64xf16>

    // CHECK:        [[QUANTIZE_CAST:%.+]] = IE.QuantizeCast([[INPUT]])
    // CHECK:        [[SCALE_RESHAPE:%.+]] = IE.AffineReshape([[SCALE]])
    // CHECK:        [[ZP_RESHAPE:%.+]] = IE.AffineReshape([[ZP]])
    // CHECK:        [[INPUT_PERMUTE:%.+]] = IE.MemPermute([[QUANTIZE_CAST]])
    // CHECK:        [[SCALE_PERMUTE:%.+]] = IE.MemPermute([[SCALE_RESHAPE]])
    // CHECK-NOT:    IE.MemPermute([[ZP_RESHAPE]])
    // CHECK:        [[DYNAMIC_DEQUANT:%.+]] = IE.DynamicDequantize([[INPUT_PERMUTE]], [[SCALE_PERMUTE]], [[ZP_RESHAPE]]) {dstElemType = f16, transposeZp}
    // CHECK:        return [[DYNAMIC_DEQUANT]] : tensor<1x5120x14x64xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// CHECK-LABEL: @DynamicDequantizeTransposeZpWithScaleConvert
// CHECK-SAME: [[WEIGHTS:%.+]]: tensor<214x5120x64xui2>, [[ZP:%.+]]: tensor<214x5120x1xui2>, [[SCALE:%.+]]: tensor<214x5120xf32>, [[ACTIVATION:%.+]]: tensor<1x1024x13696xf16>
func.func @DynamicDequantizeTransposeZpWithScaleConvert(%weights: tensor<214x5120x64xui2>, %zp: tensor<214x5120x1xui2>, %scale: tensor<214x5120xf32>, %activation: tensor<1x1024x13696xf16>) -> tensor<1x1024x5120xf16> {
    %zp_reshape = IE.AffineReshape(%zp) {dim_mapping = [[0, 1], [2], [3]], shape_value = [1, 214, 5120, 1]} : tensor<214x5120x1xui2> -> tensor<1x214x5120x1xui2>
    %scale_reshape = IE.AffineReshape(%scale) {dim_mapping = [[0, 1, 2], [3]], shape_value = [1, 1, 214, 5120]} : tensor<214x5120xf32> -> tensor<1x1x214x5120xf32>
    %scale_f16 = IE.Convert(%scale_reshape) {dstElemType = f16} : tensor<1x1x214x5120xf32> -> tensor<1x1x214x5120xf16>
    %scale_groups = IE.AffineReshape(%scale_f16) {dim_mapping = [[0], [0], [1], [2, 3]], shape_value = [1, 214, 5120, 1]} : tensor<1x1x214x5120xf16> -> tensor<1x214x5120x1xf16>
    %weights_cast = IE.QuantizeCast(%weights) {dstElemType = !quant.uniform<u2:f16, 1.000000e+00>} : tensor<214x5120x64xui2> -> tensor<214x5120x64x!quant.uniform<u2:f16, 1.000000e+00>>
    %weights_groups = IE.AffineReshape(%weights_cast) {dim_mapping = [[0, 1], [2], [3]], shape_value = [1, 214, 5120, 64]} : tensor<214x5120x64x!quant.uniform<u2:f16, 1.000000e+00>> -> tensor<1x214x5120x64x!quant.uniform<u2:f16, 1.000000e+00>>
    %dequant = IE.DynamicDequantize(%weights_groups, %scale_groups, %zp_reshape) {dstElemType = f16} : tensor<1x214x5120x64x!quant.uniform<u2:f16, 1.000000e+00>>, tensor<1x214x5120x1xf16>, tensor<1x214x5120x1xui2> -> tensor<1x214x5120x64xf16>
    %permuted = IE.MemPermute(%dequant) {dst_order = #NCHW, mem_perm = #NHCW} : tensor<1x214x5120x64xf16> -> tensor<1x5120x214x64xf16>
    %activation_reshape = IE.AffineReshape(%activation) {dim_mapping = [[0], [0], [1, 2, 3]], shape_value = [1024, 13696, 1, 1]} : tensor<1x1024x13696xf16> -> tensor<1024x13696x1x1xf16>
    %filter_reshape = IE.AffineReshape(%permuted) {dim_mapping = [[0], [0], [1], [1, 2, 3]], shape_value = [5120, 13696, 1, 1]} : tensor<1x5120x214x64xf16> -> tensor<5120x13696x1x1xf16>
    %activation_nhwc = IE.PermuteCast(%activation_reshape) {dst_order = #NHWC, mem_perm = affine_map<(d0, d1, d2, d3) -> (d2, d0, d3, d1)>} : tensor<1024x13696x1x1xf16> -> tensor<1x13696x1024x1xf16, {order = #NHWC}>
    %filter_nhwc = IE.PermuteCast(%filter_reshape) {dst_order = #NHWC, mem_perm = #NHWC} : tensor<5120x13696x1x1xf16> -> tensor<5120x13696x1x1xf16, {order = #NHWC}>
    %conv = IE.Convolution(%activation_nhwc, %filter_nhwc) {dilations = [1, 1], pads_begin = [0, 0], pads_end = [0, 0], strides = [1, 1]} : tensor<1x13696x1024x1xf16, {order = #NHWC}>, tensor<5120x13696x1x1xf16, {order = #NHWC}> -> tensor<1x5120x1024x1xf16, {order = #NHWC}>
    %output_cast = IE.PermuteCast(%conv) {dst_order = #NCHW, mem_perm = affine_map<(d0, d1, d2, d3) -> (d1, d3, d0, d2)>} : tensor<1x5120x1024x1xf16, {order = #NHWC}> -> tensor<1024x5120x1x1xf16>
    %output = IE.AffineReshape(%output_cast) {dim_mapping = [[0, 1], [2], [2], [2]], shape_value = [1, 1024, 5120]} : tensor<1024x5120x1x1xf16> -> tensor<1x1024x5120xf16>
    return %output : tensor<1x1024x5120xf16>

    // CHECK: [[ZP_RESHAPE:%.+]] = IE.AffineReshape([[ZP]])
    // CHECK-DAG: [[SCALE_RESHAPE:%.+]] = IE.AffineReshape([[SCALE]])
    // CHECK-DAG: [[SCALE_F16:%.+]] = IE.Convert([[SCALE_RESHAPE]]) {dstElemType = f16}
    // CHECK-DAG: [[SCALE_GROUPS:%.+]] = IE.AffineReshape([[SCALE_F16]])
    // CHECK-DAG: [[WEIGHTS_CAST:%.+]] = IE.QuantizeCast([[WEIGHTS]])
    // CHECK-DAG: [[WEIGHTS_GROUPS:%.+]] = IE.AffineReshape([[WEIGHTS_CAST]])
    // CHECK-DAG: [[WEIGHTS_PERMUTE:%.+]] = IE.MemPermute([[WEIGHTS_GROUPS]])
    // CHECK-DAG: [[SCALE_PERMUTE:%.+]] = IE.MemPermute([[SCALE_GROUPS]])
    // CHECK-NOT: IE.MemPermute([[ZP_RESHAPE]])
    // CHECK: [[DEQUANT:%.+]] = IE.DynamicDequantize([[WEIGHTS_PERMUTE]], [[SCALE_PERMUTE]], [[ZP_RESHAPE]]) {dstElemType = f16, transposeZp} : tensor<1x5120x214x64x{{.*}}>, tensor<1x5120x214x1xf16>, tensor<1x214x5120x1xui2> -> tensor<1x5120x214x64xf16>
    // CHECK-NOT: IE.MemPermute
    // CHECK: [[FILTER:%.+]] = IE.AffineReshape([[DEQUANT]]) {{.*}}shape_value = [5120, 13696, 1, 1]
    // CHECK: [[FILTER_NHWC:%.+]] = IE.PermuteCast([[FILTER]])
    // CHECK: [[CONV:%.+]] = IE.Convolution({{%.+}}, [[FILTER_NHWC]])
    // CHECK: [[OUTPUT_CAST:%.+]] = IE.PermuteCast([[CONV]])
    // CHECK: [[OUTPUT:%.+]] = IE.AffineReshape([[OUTPUT_CAST]])
    // CHECK: return [[OUTPUT]] : tensor<1x1024x5120xf16>
}
