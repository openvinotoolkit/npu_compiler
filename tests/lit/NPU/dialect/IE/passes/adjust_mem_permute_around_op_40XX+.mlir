//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform%" --adjust-mem-permute-around-op %s | FileCheck %s
// REQUIRES: platform-NPU4000 || platform-NPU5010 || platform-NPU6010

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>

// CHECK-LABEL: @AdjustForDynamicDequantize
// CHECK-SAME:  [[INPUT1:%.+]]: tensor<1x16x256x128xsi4>, [[INPUT2:%.+]]: tensor<16x256x1xf16>
func.func @AdjustForDynamicDequantize(%arg0: tensor<1x16x256x128xsi4>, %arg1: tensor<16x256x1xf16>) -> tensor<1x256x16x128xf16> {
    %0 = IE.QuantizeCast(%arg0) {dstElemType = !quant.uniform<i4:f16, 1.000000e+00>} : tensor<1x16x256x128xsi4> -> tensor<1x16x256x128x!quant.uniform<i4:f16, 1.000000e+00>>
    %1 = IE.AffineReshape(%arg1) {dim_mapping = [[0, 1], [2], [3]], shape_value = [1, 16, 256, 1]} : tensor<16x256x1xf16> -> tensor<1x16x256x1xf16>
    %2 = IE.DynamicDequantize(%0, %1) {dstElemType = f16} : tensor<1x16x256x128x!quant.uniform<i4:f16, 1.000000e+00>>, tensor<1x16x256x1xf16> -> tensor<1x16x256x128xf16>
    %3 = IE.MemPermute(%2) {dst_order = #NCHW, mem_perm = #NHCW} : tensor<1x16x256x128xf16> -> tensor<1x256x16x128xf16>
    return %3 : tensor<1x256x16x128xf16>

    // CHECK:        [[QUANTIZE_CAST:%.+]] = IE.QuantizeCast([[INPUT1]])
    // CHECK:        [[AFFINE_RESHAPE:%.+]] = IE.AffineReshape([[INPUT2]])
    // CHECK:        [[MEM_PERMUTE_0:%.+]] = IE.MemPermute([[QUANTIZE_CAST]])
    // CHECK:        [[MEM_PERMUTE_1:%.+]] = IE.MemPermute([[AFFINE_RESHAPE]])
    // CHECK:        [[DYNAMIC_DEQUANT:%.+]] = IE.DynamicDequantize([[MEM_PERMUTE_0]], [[MEM_PERMUTE_1]])
    // CHECK:        return [[DYNAMIC_DEQUANT]] : tensor<1x256x16x128xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NWHC = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2, d1)>

// The NWHC mem_perm on a [1,C,H,W]=[1,16,256,128] sub-byte (I4) DynamicDequantize output
// produces an effective 3D permutation {2,1,0} (C,H,W -> W,H,C), which is NOT the only
// DMA-supported {1,0,2} (H,W,C -> W,H,C).

// CHECK-LABEL: @AdjustForDynamicDequantize_UnsupportedPermute
// CHECK-SAME:  [[INPUT1:%.+]]: tensor<1x16x256x128xsi4>, [[INPUT2:%.+]]: tensor<16x256x1xf16>
func.func @AdjustForDynamicDequantize_UnsupportedPermute(%arg0: tensor<1x16x256x128xsi4>, %arg1: tensor<16x256x1xf16>) -> tensor<1x128x256x16xf16> {
    %0 = IE.QuantizeCast(%arg0) {dstElemType = !quant.uniform<i4:f16, 1.000000e+00>} : tensor<1x16x256x128xsi4> -> tensor<1x16x256x128x!quant.uniform<i4:f16, 1.000000e+00>>
    %1 = IE.AffineReshape(%arg1) {dim_mapping = [[0, 1], [2], [3]], shape_value = [1, 16, 256, 1]} : tensor<16x256x1xf16> -> tensor<1x16x256x1xf16>
    %2 = IE.DynamicDequantize(%0, %1) {dstElemType = f16} : tensor<1x16x256x128x!quant.uniform<i4:f16, 1.000000e+00>>, tensor<1x16x256x1xf16> -> tensor<1x16x256x128xf16>
    %3 = IE.MemPermute(%2) {dst_order = #NCHW, mem_perm = #NWHC} : tensor<1x16x256x128xf16> -> tensor<1x128x256x16xf16>
    return %3 : tensor<1x128x256x16xf16>

    // CHECK:        [[QUANTIZE_CAST:%.+]] = IE.QuantizeCast([[INPUT1]])
    // CHECK:        [[AFFINE_RESHAPE:%.+]] = IE.AffineReshape([[INPUT2]])
    // CHECK:        [[DYNAMIC_DEQUANT:%.+]] = IE.DynamicDequantize([[QUANTIZE_CAST]], [[AFFINE_RESHAPE]])
    // CHECK-NOT:    IE.MemPermute([[QUANTIZE_CAST]])
    // CHECK:        [[MEM_PERMUTE:%.+]] = IE.MemPermute([[DYNAMIC_DEQUANT]])
    // CHECK:        return [[MEM_PERMUTE]] : tensor<1x128x256x16xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>

// CHECK-LABEL: @AdjustForByteAlignedSubByteDynamicDequantize
// CHECK-SAME:  [[INPUT1:%.+]]: tensor<1x16x255x128xsi4>, [[INPUT2:%.+]]: tensor<16x255x1xf16>
func.func @AdjustForByteAlignedSubByteDynamicDequantize(%arg0: tensor<1x16x255x128xsi4>, %arg1: tensor<16x255x1xf16>) -> tensor<1x255x16x128xf16> {
    %0 = IE.QuantizeCast(%arg0) {dstElemType = !quant.uniform<i4:f16, 1.000000e+00>} : tensor<1x16x255x128xsi4> -> tensor<1x16x255x128x!quant.uniform<i4:f16, 1.000000e+00>>
    %1 = IE.AffineReshape(%arg1) {dim_mapping = [[0, 1], [2], [3]], shape_value = [1, 16, 255, 1]} : tensor<16x255x1xf16> -> tensor<1x16x255x1xf16>
    %2 = IE.DynamicDequantize(%0, %1) {dstElemType = f16} : tensor<1x16x255x128x!quant.uniform<i4:f16, 1.000000e+00>>, tensor<1x16x255x1xf16> -> tensor<1x16x255x128xf16>
    %3 = IE.MemPermute(%2) {dst_order = #NCHW, mem_perm = #NHCW} : tensor<1x16x255x128xf16> -> tensor<1x255x16x128xf16>
    return %3 : tensor<1x255x16x128xf16>

    // CHECK:        [[QUANTIZE_CAST:%.+]] = IE.QuantizeCast([[INPUT1]])
    // CHECK:        [[AFFINE_RESHAPE:%.+]] = IE.AffineReshape([[INPUT2]])
    // CHECK:        [[INPUT_PERMUTE:%.+]] = IE.MemPermute([[QUANTIZE_CAST]]) {dst_order = #NCHW, mem_perm = #NHCW}
    // CHECK:        [[SCALE_PERMUTE:%.+]] = IE.MemPermute([[AFFINE_RESHAPE]]) {dst_order = #NCHW, mem_perm = #NHCW}
    // CHECK:        [[DYNAMIC_DEQUANT:%.+]] = IE.DynamicDequantize([[INPUT_PERMUTE]], [[SCALE_PERMUTE]])
    // CHECK-NOT:    IE.MemPermute([[DYNAMIC_DEQUANT]])
    // CHECK:        return [[DYNAMIC_DEQUANT]] : tensor<1x255x16x128xf16>
}
