//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW allow-custom-values=true" --tile-act-shave-kernel-task %s | FileCheck %s
// REQUIRES: platform-NPU5010

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
!qElemType = !quant.uniform<u2:f16, 1.000000e+00>

!Weights = !VPUIP.DistributedBuffer<
  1x4x14x64x!qElemType, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64,
  compute_shapes = [[1, 4, 5, 64], [1, 4, 5, 64], [1, 4, 4, 64]],
  compute_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]],
  memory_shapes = [[1, 4, 5, 64], [1, 4, 5, 64], [1, 4, 4, 64]],
  memory_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]]}>

// OVERLAPPED input forces the pass to create explicit distributed tile buffers.
!Scale = !VPUIP.DistributedBuffer<
  1x4x14x1xf16, #NCHW, @CMX_NN, {mode = "OVERLAPPED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64,
  compute_shapes = [[1, 4, 5, 1], [1, 4, 5, 1], [1, 4, 4, 1]],
  compute_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]],
  memory_shapes = [[1, 4, 5, 1], [1, 4, 5, 1], [1, 4, 4, 1]],
  memory_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]]}>

!ZeroPoint = !VPUIP.DistributedBuffer<
  1x14x4x1x!qElemType, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64,
  compute_shapes = [[1, 5, 4, 1], [1, 5, 4, 1], [1, 4, 4, 1]],
  compute_offsets = [[0, 0, 0, 0], [0, 5, 0, 0], [0, 10, 0, 0]],
  memory_shapes = [[1, 5, 4, 1], [1, 5, 4, 1], [1, 4, 4, 1]],
  memory_offsets = [[0, 0, 0, 0], [0, 5, 0, 0], [0, 10, 0, 0]]}>

!Output = !VPUIP.DistributedBuffer<
  1x4x14x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64,
  compute_shapes = [[1, 4, 5, 64], [1, 4, 5, 64], [1, 4, 4, 64]],
  compute_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]],
  memory_shapes = [[1, 4, 5, 64], [1, 4, 5, 64], [1, 4, 4, 64]],
  memory_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]]}>

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
    config.ExecutorResource 2 of @SHAVE_ACT
}

module @VPU.SW {
    func.func nested @builtin_DynamicDequantizeP00(memref<*x!qElemType, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*x!qElemType, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "dynamic_dequantize_p00.cpp", VPU.kernel_entry = "dynamic_dequantize_p00"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// The output is tiled on H (14), which maps to the zero-point C axis. That axis has
// a byte-aligned stride because each C step spans 4 packed U2 values.
// CHECK-LABEL: @TileTransposedZeroPointOnOutputHeight
// CHECK: [[ZP_TILE:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x6x4x1x!qElemType, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, compute_shapes =
// CHECK: [[P00:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_DynamicDequantizeP00
func.func @TileTransposedZeroPointOnOutputHeight(%weights: !Weights, %scale: !Scale, %zeroPoint: !ZeroPoint) -> !Output {
    %output = VPURT.AllocDistributed -> !Output
    %dequantized = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_DynamicDequantizeP00
        inputs(%weights as %arg0: !Weights, %scale as %arg1: !Scale, %zeroPoint as %arg2: !ZeroPoint)
        outputs(%output as %arg3: !Output) on tile 0
        -> !Output {
        VPUIP.SW.Kernel.run {attrs = [9223372036854775807]}(%arg0, %arg1, %arg2, %arg3) : !Weights, !Scale, !ZeroPoint, !Output
    }
    return %dequantized : !Output
}
