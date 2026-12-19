//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --verify-diagnostics --init-compiler="platform=%platform%" %s
// REQUIRES: platform-NPU4000 || platform-NPU5010 || platform-NPU6010

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

!SegmentedBuffer = !VPUIP.DistributedBuffer<
    1x16x92x16xf16, #NHWC, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]],
    memory_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]]
}>

!SliceBuffer = !VPUIP.DistributedBuffer<
    1x16x91x16xf16, {order = #NHWC, strides = [23552, 1, 256, 16]}, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]],
    memory_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]]
}>

// The per-cluster offsets are only honoured for the input of a DMA, so a SubView with per_cluster_offsets cannot be
// the output buffer of a DMA.

func.func @PerClusterOffsetsSubViewAsNNDMAOutputRejected(%arg0: memref<1x16x91x16xf16, #NHWC, @DDR>) -> !SliceBuffer {
    %buf = VPURT.DeclareBuffer <CMX_NN> <2048> -> !SegmentedBuffer
    // expected-error@+1 {{per_cluster_offsets SubView can only be used as a DMA input}}
    %sub = VPUIP.SubView %buf [0, 0, 1, 0] [1, 16, 91, 16] {
            explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]],
            explicit_output_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
            per_cluster_offsets} : !SegmentedBuffer to !SliceBuffer
    %0 = VPUIP.NNDMA inputs(%arg0 : memref<1x16x91x16xf16, #NHWC, @DDR>) outputs(%sub : !SliceBuffer) -> !SliceBuffer
    return %0 : !SliceBuffer
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

!SegmentedBuffer = !VPUIP.DistributedBuffer<
    1x16x92x16xf16, #NHWC, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]],
    memory_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]]
}>

!SliceBuffer = !VPUIP.DistributedBuffer<
    1x16x91x16xf16, {order = #NHWC, strides = [23552, 1, 256, 16]}, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]],
    memory_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]]
}>

func.func @PerClusterOffsetsSubViewAsCopyOutputRejected(%arg0: memref<1x16x91x16xf16, #NHWC, @DDR>) -> !SliceBuffer {
    %buf = VPURT.DeclareBuffer <CMX_NN> <2048> -> !SegmentedBuffer
    // expected-error@+1 {{per_cluster_offsets SubView can only be used as a DMA input}}
    %sub = VPUIP.SubView %buf [0, 0, 1, 0] [1, 16, 91, 16] {
            explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]],
            explicit_output_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
            per_cluster_offsets} : !SegmentedBuffer to !SliceBuffer
    %0 = VPUIP.Copy inputs(%arg0 : memref<1x16x91x16xf16, #NHWC, @DDR>) outputs(%sub : !SliceBuffer) -> !SliceBuffer
    return %0 : !SliceBuffer
}
