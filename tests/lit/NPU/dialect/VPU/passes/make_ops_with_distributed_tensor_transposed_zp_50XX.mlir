//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW allow-custom-values=true" --make-ops-with-distributed-tensor="enable-explicit-distributed-attr=true" %s | FileCheck %s
// REQUIRES: platform-NPU5010

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!qElemType = !quant.uniform<u2:f16, 1.000000e+00>

module @executors {
    config.Resources 3 of @NCE at 1.700000e+03 MHz

    // CHECK-LABEL: @TransposeZpConsumerChannelAlignment
    // CHECK: [[ZP_DISTRIBUTED:%.+]] = VPU.UnrolledType([[ZP:%.+]] : tensor<1x14x80x1xui2>)
    // CHECK-SAME{LITERAL}: !VPU.DistributedTensor<1x14x80x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 16, 1],
    // CHECK-SAME{LITERAL}: compute_shapes = [[1, 14, 32, 1], [1, 14, 32, 1], [1, 14, 16, 1]]
    // CHECK: [[DEQUANT:%.+]] = VPU.DynamicDequantize
    // CHECK-SAME{LITERAL}: -> !VPU.DistributedTensor<1x80x14x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1],
    // CHECK-SAME{LITERAL}: compute_shapes = [[1, 32, 14, 64], [1, 32, 14, 64], [1, 16, 14, 64]]
    func.func @TransposeZpConsumerChannelAlignment(%weights: tensor<1x80x14x64x!qElemType>,
                                                   %scale: tensor<1x80x14x1xf16>,
                                                   %zp: tensor<1x14x80x1xui2>) -> tensor<1x80x14x64xf16, {order = #NHWC}> {
        %dequant = VPU.DynamicDequantize(%weights, %scale, %zp) {dstElemType = f16, transposeZp, multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>}
            : tensor<1x80x14x64x!qElemType>, tensor<1x80x14x1xf16>, tensor<1x14x80x1xui2> -> tensor<1x80x14x64xf16>
        %permute = VPU.NCE.Permute(%dequant) {
            dstElemType = f16,
            dstOrder = #NHWC,
            expandedChannels = 80 : i64,
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
            ppe = #VPU.PPEStub<>
        } -> tensor<1x80x14x64xf16, {order = #NHWC}>
        return %permute : tensor<1x80x14x64xf16, {order = #NHWC}>
    }
}
