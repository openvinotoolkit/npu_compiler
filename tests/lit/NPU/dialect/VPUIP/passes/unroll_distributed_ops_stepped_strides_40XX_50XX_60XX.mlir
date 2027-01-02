//
// Copyright (C) 2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform%" --unroll-distributed-ops %s | FileCheck %s
// REQUIRES: platform-NPU4000 || platform-NPU5010 || platform-NPU6010

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!Stepped = !VPUIP.DistributedBuffer<
    1x3x8x4xf16, {order = #NCHW, strides = [192, 64, 8, 2]}, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 2, 1],
    num_clusters = 2 : i64,
    uniform_distributed_segments
}>
!Result = memref<1x3x8x4xf16, {order = #NCHW}, @DDR>

// Splitting height changes the outer strides. Each read must still skip every other element.
// CHECK-LABEL: @SteppedWidth
func.func @SteppedWidth() -> !Result {
    %src = VPURT.DeclareBuffer <CMX_NN> <0> -> !Stepped
    %dst = VPURT.DeclareBuffer <DDR> <0> -> !Result
    %bar = VPURT.DeclareVirtualBarrier -> !VPURT.Barrier

    VPURT.Task updates(%bar : !VPURT.Barrier) {
        %dma = VPUIP.NNDMA <{port = 0 : i64}> inputs(%src : !Stepped) outputs(%dst : !Result) -> !Result
    }

    return %dst : !Result
}

// CHECK: [[SRC0:%.+]] = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<1x3x4x4xf16, {order = #NCHW, strides = [96, 32, 8, 2]}, [@CMX_NN, 0]>
// CHECK: [[SRC1:%.+]] = VPURT.DeclareBuffer <CMX_NN> [1] <0> -> memref<1x3x4x4xf16, {order = #NCHW, strides = [96, 32, 8, 2]}, [@CMX_NN, 1]>
// CHECK: VPUIP.NNDMA {{.*}} inputs([[SRC0]] :
// CHECK: VPUIP.NNDMA {{.*}} inputs([[SRC1]] :

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!Stepped = !VPUIP.DistributedBuffer<
    1x3x2x5xf16, {order = #NCHW, strides = [45, 15, 10, 1]}, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 1, 2],
    num_clusters = 2 : i64,
    uniform_distributed_segments
}>
!Result = memref<1x3x2x5xf16, {order = #NCHW}, @DDR>

// Reading two of three rows makes the channel stride one and a half times the row stride.
// CHECK-LABEL: @SteppedHeightSplitWidth
func.func @SteppedHeightSplitWidth() -> !Result {
    %src = VPURT.DeclareBuffer <CMX_NN> <0> -> !Stepped
    %dst = VPURT.DeclareBuffer <DDR> <0> -> !Result
    %bar = VPURT.DeclareVirtualBarrier -> !VPURT.Barrier

    VPURT.Task updates(%bar : !VPURT.Barrier) {
        %dma = VPUIP.NNDMA <{port = 0 : i64}> inputs(%src : !Stepped) outputs(%dst : !Result) -> !Result
    }

    return %dst : !Result
}

// CHECK: [[SRC0:%.+]] = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<1x3x2x3xf16, {order = #NCHW, strides = [27, 9, 6, 1]}, [@CMX_NN, 0]>
// CHECK: [[SRC1:%.+]] = VPURT.DeclareBuffer <CMX_NN> [1] <0> -> memref<1x3x2x2xf16, {order = #NCHW, strides = [18, 6, 4, 1]}, [@CMX_NN, 1]>
// CHECK: VPUIP.NNDMA {{.*}} inputs([[SRC0]] :
// CHECK: VPUIP.NNDMA {{.*}} inputs([[SRC1]] :
