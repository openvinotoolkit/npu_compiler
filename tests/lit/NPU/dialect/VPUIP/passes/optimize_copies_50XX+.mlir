//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% allow-custom-values=true" --optimize-copies %s | FileCheck %s
// REQUIRES: platform-NPU5010 || platform-NPU6010

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
  }

!qElemType = !quant.uniform<u8:f16, 0.012266390931372549:116>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!InputDistributedType = !VPUIP.DistributedBuffer<
    1x32x800x32x!qElemType, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 32, 267, 32], [1, 32, 267, 32], [1, 32, 266, 32]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 267, 0], [0, 0, 534, 0]],
    memory_shapes = [[1, 32, 268, 32], [1, 32, 269, 32], [1, 32, 267, 32]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 266, 0], [0, 0, 533, 0]]
}>

!SubviewDistributedType = !VPUIP.DistributedBuffer<
    1x32x800x31x!qElemType, {order = #NHWC, strides = [819200, 1, 1024, 32]}, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 32, 267, 31], [1, 32, 267, 31], [1, 32, 266, 31]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 267, 0], [0, 0, 534, 0]],
    memory_shapes = [[1, 32, 268, 31], [1, 32, 269, 31], [1, 32, 267, 31]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 266, 0], [0, 0, 533, 0]]
}>

!OutputDistributedType = !VPUIP.DistributedBuffer<
    1x32x800x31x!qElemType, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 32, 267, 31], [1, 32, 267, 31], [1, 32, 266, 31]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 267, 0], [0, 0, 534, 0]],
    memory_shapes = [[1, 32, 268, 31], [1, 32, 269, 31], [1, 32, 267, 31]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 266, 0], [0, 0, 533, 0]]
}>

!InputDDRType = memref<1x32x800x32x!qElemType, {order = #NHWC}, @DDR>
!OutputDDRType = memref<1x32x800x31x!qElemType, {order = #NHWC, strides = [819200, 1, 1024, 32]}, @DDR>

// CHECK-LABEL: func.func @OptimizeCopyOpSequence
func.func @OptimizeCopyOpSequence(%arg0: !InputDistributedType, %arg1: !InputDistributedType) -> !OutputDistributedType {
    %0 = VPURT.AllocDistributed -> !InputDistributedType
    %1 = VPUIP.NCEClusterTask <{resultSegmentSizes = array<i32: 1, 0, 0, 0, 0, 0>, eltwise_type = #VPU.eltwise_type<ADD>, is_inplace = true, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>, task_type = #VPUIP.nce_task_type<ELTWISE>}>
        input(%arg0 : !InputDistributedType)
        weights(%arg1 : !InputDistributedType)
        parent_input(%arg0 : !InputDistributedType)
        parent_output(%0 : !InputDistributedType)
        outputs(%0 : !InputDistributedType)
        -> !InputDistributedType variants : {
        DPUTask {cluster_id = 0 : i64, inEnd = [31, 266, 31], inStart = [0, 0, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 266, 31], outStart = [0, 0, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 1 : i64, inEnd = [31, 267, 31], inStart = [0, 1, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 267, 31], outStart = [0, 1, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 2 : i64, inEnd = [31, 266, 31], inStart = [0, 1, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 266, 31], outStart = [0, 1, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
    } PPE : {
        PPETask {ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -1.130000e+02 : f64, clamp_high = 1.420000e+02 : f64, scale = 2.5052577257156372E-5 : f64, prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 1.130000e+02 : f64, in1_mult = [2.572400e+04], in2_mult = [1.985700e+04]>}
    }
    %2 = memref.alloc() : !OutputDDRType
    %3 = VPUIP.SubView %1 [0, 0, 0, 0] [1, 32, 800, 31] : !InputDistributedType to !SubviewDistributedType
    %4 = VPUIP.Copy inputs(%3 : !SubviewDistributedType) outputs(%2 : !OutputDDRType) -> !OutputDDRType
    %5 = VPURT.AllocDistributed -> !OutputDistributedType
    %6 = VPUIP.Copy inputs(%4 : !OutputDDRType) outputs(%5 : !OutputDistributedType) -> !OutputDistributedType

    return %6 : !OutputDistributedType

    // CHECK:      [[NCE_TASK:%.+]] = VPUIP.NCEClusterTask

    // CHECK:      [[SUBVIEW:%.+]] = VPUIP.SubView [[NCE_TASK:%.+]] [0, 0, 0, 0] [1, 32, 800, 31]
    // CHECK:      [[ALLOC:%.+]] = VPURT.AllocDistributed
    // CHECK:      [[COPY1:%.+]] = VPUIP.Copy inputs([[SUBVIEW]]
    // CHECK-NOT:  [[COPY2:%.+]] = VPUIP.Copy inputs([[COPY1]]
    // CHECK:      return [[COPY1]]
}

// -----

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
  }

!qElemType = !quant.uniform<u8:f16, 0.012266390931372549:116>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!InputDistributedType = !VPUIP.DistributedBuffer<
    1x32x800x32x!qElemType, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 32, 267, 32], [1, 32, 267, 32], [1, 32, 266, 32]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 267, 0], [0, 0, 534, 0]],
    memory_shapes = [[1, 32, 268, 32], [1, 32, 269, 32], [1, 32, 267, 32]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 266, 0], [0, 0, 533, 0]]
}>

!OutputDistributedType = !VPUIP.DistributedBuffer<
    1x32x800x31x!qElemType, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 32, 267, 31], [1, 32, 267, 31], [1, 32, 266, 31]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 267, 0], [0, 0, 534, 0]],
    memory_shapes = [[1, 32, 268, 31], [1, 32, 269, 31], [1, 32, 267, 31]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 266, 0], [0, 0, 533, 0]]
}>

!InputDDRType = memref<1x32x800x32x!qElemType, {order = #NHWC}, @DDR>
!OutputDDRType = memref<1x32x800x31x!qElemType, {order = #NHWC, strides = [819200, 1, 1024, 32]}, @DDR>

// CHECK-LABEL: func.func @OptimizeCopyOpSequenceWithSubview
func.func @OptimizeCopyOpSequenceWithSubview(%arg0: !InputDistributedType, %arg1: !InputDistributedType) -> !OutputDistributedType {
    %0 = VPURT.AllocDistributed -> !InputDistributedType
    %1 = VPUIP.NCEClusterTask <{resultSegmentSizes = array<i32: 1, 0, 0, 0, 0, 0>, eltwise_type = #VPU.eltwise_type<ADD>, is_inplace = true, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>, task_type = #VPUIP.nce_task_type<ELTWISE>}>
        input(%arg0 : !InputDistributedType)
        weights(%arg1 : !InputDistributedType)
        parent_input(%arg0 : !InputDistributedType)
        parent_output(%0 : !InputDistributedType)
        outputs(%0 : !InputDistributedType)
        -> !InputDistributedType variants : {
        DPUTask {cluster_id = 0 : i64, inEnd = [31, 266, 31], inStart = [0, 0, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 266, 31], outStart = [0, 0, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 1 : i64, inEnd = [31, 267, 31], inStart = [0, 1, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 267, 31], outStart = [0, 1, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 2 : i64, inEnd = [31, 266, 31], inStart = [0, 1, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 266, 31], outStart = [0, 1, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
    } PPE : {
        PPETask {ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -1.130000e+02 : f64, clamp_high = 1.420000e+02 : f64, scale = 2.5052577257156372E-5 : f64, prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 1.130000e+02 : f64, in1_mult = [2.572400e+04], in2_mult = [1.985700e+04]>}
    }
    %2 = memref.alloc() : !InputDDRType
    %3 = VPUIP.Copy inputs(%1 : !InputDistributedType) outputs(%2 : !InputDDRType) -> !InputDDRType
    %4 = VPUIP.SubView %3 [0, 0, 0, 0] [1, 32, 800, 31] : !InputDDRType to !OutputDDRType
    %5 = VPURT.AllocDistributed -> !OutputDistributedType
    %6 = VPUIP.Copy inputs(%4 : !OutputDDRType) outputs(%5 : !OutputDistributedType) -> !OutputDistributedType

    return %6 : !OutputDistributedType

    // CHECK:      [[NCE_TASK:%.+]] = VPUIP.NCEClusterTask
    // CHECK:      [[ALLOC:%.+]] = VPURT.AllocDistributed

    // CHECK-NOT:  [[COPY:%.+]] = VPUIP.Copy inputs([[NCE_TASK]]
    // CHECK:      [[SUBVIEW:%.+]] = VPUIP.SubView [[NCE_TASK:%.+]] [0, 0, 0, 0] [1, 32, 800, 31]
    // CHECK:      [[COPY:%.+]] = VPUIP.Copy inputs([[SUBVIEW]]
    // CHECK:      return [[COPY]]
}

// -----

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
  }

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!InputDistributedType = !VPUIP.DistributedBuffer<
    1x32x800x32xf16, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 32, 267, 32], [1, 32, 267, 32], [1, 32, 266, 32]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 267, 0], [0, 0, 534, 0]],
    memory_shapes = [[1, 32, 268, 32], [1, 32, 269, 32], [1, 32, 267, 32]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 266, 0], [0, 0, 533, 0]]
}>

!OutputDistributedType = !VPUIP.DistributedBuffer<
    1x32x800x31xf16, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 32, 267, 31], [1, 32, 267, 31], [1, 32, 266, 31]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 267, 0], [0, 0, 534, 0]],
    memory_shapes = [[1, 32, 268, 31], [1, 32, 269, 31], [1, 32, 267, 31]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 266, 0], [0, 0, 533, 0]]
}>

!InputDDRType = memref<1x32x800x32xf16, {order = #NHWC}, @DDR>
!OutputDDRType = memref<1x32x800x31xf16, {order = #NHWC, strides = [819200, 1, 1024, 32]}, @DDR>

// CHECK-LABEL: func.func @NotOptimizeCopyOpSequenceWithSubviewDueToLongSpilling
func.func @NotOptimizeCopyOpSequenceWithSubviewDueToLongSpilling(%arg0: !InputDistributedType, %arg1: !InputDistributedType) {
    // parent op
    %0 = VPURT.AllocDistributed -> !InputDistributedType
    %1 = VPUIP.NCEClusterTask <{resultSegmentSizes = array<i32: 1, 0, 0, 0, 0, 0>, eltwise_type = #VPU.eltwise_type<ADD>, is_inplace = true, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>, task_type = #VPUIP.nce_task_type<ELTWISE>}>
        input(%arg0 : !InputDistributedType)
        weights(%arg1 : !InputDistributedType)
        parent_input(%arg0 : !InputDistributedType)
        parent_output(%0 : !InputDistributedType)
        outputs(%0 : !InputDistributedType)
        -> !InputDistributedType variants : {
        DPUTask {cluster_id = 0 : i64, inEnd = [31, 266, 31], inStart = [0, 0, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 266, 31], outStart = [0, 0, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 1 : i64, inEnd = [31, 267, 31], inStart = [0, 1, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 267, 31], outStart = [0, 1, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 2 : i64, inEnd = [31, 266, 31], inStart = [0, 1, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 266, 31], outStart = [0, 1, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
    } PPE : {
        PPETask {ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -1.130000e+02 : f64, clamp_high = 1.420000e+02 : f64, scale = 2.5052577257156372E-5 : f64, prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 1.130000e+02 : f64, in1_mult = [2.572400e+04], in2_mult = [1.985700e+04]>}
    }
    %2 = memref.alloc() : !InputDDRType
    %3 = VPUIP.Copy inputs(%1 : !InputDistributedType) outputs(%2 : !InputDDRType) -> !InputDDRType
    %4 = VPUIP.SubView %3 [0, 0, 0, 0] [1, 32, 800, 31] : !InputDDRType to !OutputDDRType
    %5 = VPURT.AllocDistributed -> !OutputDistributedType
    %6 = VPUIP.Copy inputs(%4 : !OutputDDRType) outputs(%5 : !OutputDistributedType) -> !OutputDistributedType

    // middle op
    %7 = VPURT.AllocDistributed -> !OutputDistributedType
    %8 = VPURT.AllocDistributed -> !OutputDistributedType
    %9 = VPUIP.NCEClusterTask <{resultSegmentSizes = array<i32: 1, 0, 0, 0, 0, 0>, eltwise_type = #VPU.eltwise_type<ADD>, is_inplace = true, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>, task_type = #VPUIP.nce_task_type<ELTWISE>}>
        input(%7 : !OutputDistributedType)
        weights(%8 : !OutputDistributedType)
        parent_input(%7 : !OutputDistributedType)
        parent_output(%8 : !OutputDistributedType)
        outputs(%8 : !OutputDistributedType)
        -> !OutputDistributedType variants : {
        DPUTask {cluster_id = 0 : i64, inEnd = [30, 267, 31], inStart = [0, 0, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [30, 267, 31], outStart = [0, 0, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 1 : i64, inEnd = [30, 268, 31], inStart = [0, 0, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [30, 268, 31], outStart = [0, 0, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 2 : i64, inEnd = [30, 266, 31], inStart = [0, 0, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [30, 266, 31], outStart = [0, 0, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
    } PPE : {
        PPETask {ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -1.130000e+02 : f64, clamp_high = 1.420000e+02 : f64, scale = 2.5052577257156372E-5 : f64, prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 1.130000e+02 : f64, in1_mult = [2.572400e+04], in2_mult = [1.985700e+04]>}
    }

    // user op
    %10 = VPUIP.NCEClusterTask <{resultSegmentSizes = array<i32: 1, 0, 0, 0, 0, 0>, eltwise_type = #VPU.eltwise_type<ADD>, is_inplace = true, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>, task_type = #VPUIP.nce_task_type<ELTWISE>}>
        input(%6 : !OutputDistributedType)
        weights(%9 : !OutputDistributedType)
        parent_input(%6 : !OutputDistributedType)
        parent_output(%9 : !OutputDistributedType)
        outputs(%9 : !OutputDistributedType)
        -> !OutputDistributedType variants : {
        DPUTask {cluster_id = 0 : i64, inEnd = [30, 267, 31], inStart = [0, 0, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [30, 267, 31], outStart = [0, 0, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 1 : i64, inEnd = [30, 268, 31], inStart = [0, 0, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [30, 268, 31], outStart = [0, 0, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 2 : i64, inEnd = [30, 266, 31], inStart = [0, 0, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [30, 266, 31], outStart = [0, 0, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
    } PPE : {
        PPETask {ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -1.130000e+02 : f64, clamp_high = 1.420000e+02 : f64, scale = 2.5052577257156372E-5 : f64, prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 1.130000e+02 : f64, in1_mult = [2.572400e+04], in2_mult = [1.985700e+04]>}
    }

    return

    // CHECK:      [[NCE_TASK:%.+]] = VPUIP.NCEClusterTask
    // CHECK-NOT:  [[SUBVIEW:%.+]] = VPUIP.SubView [[NCE_TASK:%.+]] [0, 0, 0, 0] [1, 32, 800, 31]
    // CHECK:      [[COPY_TO_DDR:%.+]] = VPUIP.Copy inputs([[NCE_TASK]]
    // CHECK:      [[SUBVIEW:%.+]] = VPUIP.SubView [[COPY_TO_DDR:%.+]] [0, 0, 0, 0] [1, 32, 800, 31]
    // CHECK:      [[COPY_TO_CMX:%.+]] = VPUIP.Copy inputs([[SUBVIEW]]
}

// -----

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
  }

!qElemType = !quant.uniform<u8:f16, 0.012266390931372549:116>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!InputDistributedType = !VPUIP.DistributedBuffer<
    1x32x800x32x!qElemType, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 32, 267, 32], [1, 32, 267, 32], [1, 32, 266, 32]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 267, 0], [0, 0, 534, 0]],
    memory_shapes = [[1, 32, 268, 32], [1, 32, 269, 32], [1, 32, 267, 32]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 266, 0], [0, 0, 533, 0]]
}>

!OutputDistributedType = !VPUIP.DistributedBuffer<
    1x32x800x31x!qElemType, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 32, 267, 31], [1, 32, 267, 31], [1, 32, 266, 31]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 267, 0], [0, 0, 534, 0]],
    memory_shapes = [[1, 32, 268, 31], [1, 32, 269, 31], [1, 32, 267, 31]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 266, 0], [0, 0, 533, 0]]
}>

!IncompatibleDistributedType = !VPUIP.DistributedBuffer<
    1x32x800x32x!qElemType, #NHWC, @CMX_NN, {
    mode = "DUPLICATED",
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 32, 800, 32], [1, 32, 800, 32], [1, 32, 800, 32]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    memory_shapes = [[1, 32, 800, 32], [1, 32, 800, 32], [1, 32, 800, 32]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
}>

!InputDDRType = memref<1x32x800x32x!qElemType, {order = #NHWC}, @DDR>
!OutputDDRType = memref<1x32x800x31x!qElemType, {order = #NHWC, strides = [819200, 1, 1024, 32]}, @DDR>

// CHECK-LABEL: func.func @NotOptimizeCopyOpSequenceWithSubviewDueToIncompatibleUsers
func.func @NotOptimizeCopyOpSequenceWithSubviewDueToIncompatibleUsers(%arg0: !InputDistributedType, %arg1: !InputDistributedType) -> (!OutputDistributedType, !IncompatibleDistributedType) {
    %0 = VPURT.AllocDistributed -> !InputDistributedType
    %1 = VPUIP.NCEClusterTask <{resultSegmentSizes = array<i32: 1, 0, 0, 0, 0, 0>, eltwise_type = #VPU.eltwise_type<ADD>, is_inplace = true, mpe_engine = #VPU.MPEEngine37XX<mode = <SCL>>, task_type = #VPUIP.nce_task_type<ELTWISE>}>
        input(%arg0 : !InputDistributedType)
        weights(%arg1 : !InputDistributedType)
        parent_input(%arg0 : !InputDistributedType)
        parent_output(%0 : !InputDistributedType)
        outputs(%0 : !InputDistributedType)
        -> !InputDistributedType variants : {
        DPUTask {cluster_id = 0 : i64, inEnd = [31, 266, 31], inStart = [0, 0, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 266, 31], outStart = [0, 0, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 1 : i64, inEnd = [31, 267, 31], inStart = [0, 1, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 267, 31], outStart = [0, 1, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
        DPUTask {cluster_id = 2 : i64, inEnd = [31, 266, 31], inStart = [0, 1, 0], mpe_mode = #VPU.mpe_mode<CUBOID_8x16>, outEnd = [31, 266, 31], outStart = [0, 1, 0], pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>}
    } PPE : {
        PPETask {ppe = #VPU.PPEFp<mode = <NOOP>, clamp_low = -1.130000e+02 : f64, clamp_high = 1.420000e+02 : f64, scale = 2.5052577257156372E-5 : f64, prelu_alpha = [1.000000e+00], bias = 0.000000e+00 : f64, adder = 1.130000e+02 : f64, in1_mult = [2.572400e+04], in2_mult = [1.985700e+04]>}
    }
    %2 = memref.alloc() : !InputDDRType
    %3 = VPUIP.Copy inputs(%1 : !InputDistributedType) outputs(%2 : !InputDDRType) -> !InputDDRType
    %4 = VPUIP.SubView %3 [0, 0, 0, 0] [1, 32, 800, 31] : !InputDDRType to !OutputDDRType
    %5 = VPURT.AllocDistributed -> !OutputDistributedType
    %6 = VPUIP.Copy inputs(%4 : !OutputDDRType) outputs(%5 : !OutputDistributedType) -> !OutputDistributedType
    %7 = VPURT.AllocDistributed -> !IncompatibleDistributedType
    %8 = VPUIP.Copy inputs(%3 : !InputDDRType) outputs(%7 : !IncompatibleDistributedType) -> !IncompatibleDistributedType

    return %6, %8 : !OutputDistributedType, !IncompatibleDistributedType

    // CHECK:      [[NCE_TASK:%.+]] = VPUIP.NCEClusterTask
    // CHECK-NOT:  [[SUBVIEW:%.+]] = VPUIP.SubView [[NCE_TASK:%.+]] [0, 0, 0, 0] [1, 32, 800, 31]
    // CHECK:      [[COPY_TO_DDR:%.+]] = VPUIP.Copy inputs([[NCE_TASK]]
    // CHECK:      [[SUBVIEW:%.+]] = VPUIP.SubView [[COPY_TO_DDR:%.+]] [0, 0, 0, 0] [1, 32, 800, 31]
    // CHECK:      [[COPY_TO_CMX1:%.+]] = VPUIP.Copy inputs([[SUBVIEW]]
    // CHECK:      [[COPY_TO_CMX2:%.+]] = VPUIP.Copy inputs([[COPY_TO_DDR]]
    // CHECK:      return [[COPY_TO_CMX1]], [[COPY_TO_CMX2]]
}

// -----

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
  }

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!InputDistributedType = !VPUIP.DistributedBuffer<
    1x16x92x16xf16, #NHWC, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    alignment = [1, 1, 2, 1],
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]],
    memory_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]]
}>

!OutputDistributedType = !VPUIP.DistributedBuffer<
    1x16x91x16xf16, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]],
    memory_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]]
}>

!InputDDRType = memref<1x16x92x16xf16, {order = #NHWC}, @DDR>
!OutputDDRType = memref<1x16x91x16xf16, {order = #NHWC, strides = [23552, 1, 256, 16]}, @DDR>

// Each cluster holds the rows it needs after the H offset 1 (cluster 0: rows 1..31 of 0..31, cluster 1: 32..61,
// cluster 2: 62..91), but the rows start at local row 1 in cluster 0 and at local row 0 in clusters 1 and 2.
// The CMX2CMX SubView is marked with per_cluster_offsets, so it is lowered with a per-cluster start instead of
// one base offset shared by all clusters.

// CHECK-LABEL: func.func @OptimizeCopyOpSequenceWithSubviewWithPerClusterOffsets
func.func @OptimizeCopyOpSequenceWithSubviewWithPerClusterOffsets() -> !OutputDistributedType {
    %0 = VPURT.AllocDistributed -> !InputDistributedType
    %1 = memref.alloc() : !InputDDRType
    %2 = VPUIP.Copy inputs(%0 : !InputDistributedType) outputs(%1 : !InputDDRType) -> !InputDDRType
    %3 = VPUIP.SubView %2 [0, 0, 1, 0] [1, 16, 91, 16] : !InputDDRType to !OutputDDRType
    %4 = VPURT.AllocDistributed -> !OutputDistributedType
    %5 = VPUIP.Copy inputs(%3 : !OutputDDRType) outputs(%4 : !OutputDistributedType) -> !OutputDistributedType

    return %5 : !OutputDistributedType

    // CHECK:      [[SRC:%.+]] = VPURT.AllocDistributed
    // CHECK:      [[DST:%.+]] = VPURT.AllocDistributed
    // CHECK:      [[SUBVIEW:%.+]] = VPUIP.SubView [[SRC]] [0, 0, 1, 0] [1, 16, 91, 16]
    // CHECK-SAME:     explicit_output_offsets = {{\[\[}}0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]]
    // CHECK-SAME:     explicit_output_shapes = {{\[\[}}1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]]
    // CHECK-SAME:     per_cluster_offsets
    // CHECK:      [[COPY:%.+]] = VPUIP.Copy inputs([[SUBVIEW]]
    // CHECK-SAME:     outputs([[DST]]
    // CHECK-NOT:  @DDR
    // CHECK:      return [[COPY]]
}
// -----

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
  }

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!InputDistributedType = !VPUIP.DistributedBuffer<
    1x16x92x16xf16, #NHWC, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    alignment = [1, 1, 2, 1],
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]],
    memory_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]]
}>

!MidDistributedType = !VPUIP.DistributedBuffer<
    1x16x91x16xf16, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]],
    memory_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]]
}>

!OutputDistributedType = !VPUIP.DistributedBuffer<
    1x16x91x15xf16, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 31, 15], [1, 16, 30, 15], [1, 16, 30, 15]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]],
    memory_shapes = [[1, 16, 31, 15], [1, 16, 30, 15], [1, 16, 30, 15]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]]
}>

!InputDDRType = memref<1x16x92x16xf16, {order = #NHWC}, @DDR>
!HCropDDRType = memref<1x16x91x16xf16, {order = #NHWC, strides = [23552, 1, 256, 16]}, @DDR>
!MidDDRType = memref<1x16x91x16xf16, {order = #NHWC}, @DDR>
!WCropDDRType = memref<1x16x91x15xf16, {order = #NHWC, strides = [23296, 1, 256, 16]}, @DDR>

// The H crop is fused into a SubView with per_cluster_offsets. The W crop of its result is then fused into a SubView
// of the CMX2CMX copy, and must not be moved onto the per_cluster_offsets SubView.

// CHECK-LABEL: func.func @OptimizeChainedCopyOpSequenceWithSubviewWithPerClusterOffsets
func.func @OptimizeChainedCopyOpSequenceWithSubviewWithPerClusterOffsets() -> !OutputDistributedType {
    %0 = VPURT.AllocDistributed -> !InputDistributedType
    %1 = memref.alloc() : !InputDDRType
    %2 = VPUIP.Copy inputs(%0 : !InputDistributedType) outputs(%1 : !InputDDRType) -> !InputDDRType
    %3 = VPUIP.SubView %2 [0, 0, 1, 0] [1, 16, 91, 16] : !InputDDRType to !HCropDDRType
    %4 = VPURT.AllocDistributed -> !MidDistributedType
    %5 = VPUIP.Copy inputs(%3 : !HCropDDRType) outputs(%4 : !MidDistributedType) -> !MidDistributedType
    %6 = memref.alloc() : !MidDDRType
    %7 = VPUIP.Copy inputs(%5 : !MidDistributedType) outputs(%6 : !MidDDRType) -> !MidDDRType
    %8 = VPUIP.SubView %7 [0, 0, 0, 0] [1, 16, 91, 15] : !MidDDRType to !WCropDDRType
    %9 = VPURT.AllocDistributed -> !OutputDistributedType
    %10 = VPUIP.Copy inputs(%8 : !WCropDDRType) outputs(%9 : !OutputDistributedType) -> !OutputDistributedType

    return %10 : !OutputDistributedType

    // CHECK:      [[SRC:%.+]] = VPURT.AllocDistributed
    // CHECK:      [[MID:%.+]] = VPURT.AllocDistributed
    // CHECK:      [[SUBVIEW_H:%.+]] = VPUIP.SubView [[SRC]] [0, 0, 1, 0] [1, 16, 91, 16]
    // CHECK-SAME:     per_cluster_offsets
    // CHECK:      [[COPY_H:%.+]] = VPUIP.Copy inputs([[SUBVIEW_H]]
    // CHECK-SAME:     outputs([[MID]]
    // CHECK:      [[DST:%.+]] = VPURT.AllocDistributed
    // CHECK:      [[SUBVIEW_W:%.+]] = VPUIP.SubView [[COPY_H]] [0, 0, 0, 0] [1, 16, 91, 15]
    // CHECK-NOT:      per_cluster_offsets
    // CHECK:      [[COPY_W:%.+]] = VPUIP.Copy inputs([[SUBVIEW_W]]
    // CHECK-SAME:     outputs([[DST]]
    // CHECK-NOT:  @DDR
    // CHECK:      return [[COPY_W]]
}

// -----

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
  }

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!InputDistributedType = !VPUIP.DistributedBuffer<
    1x16x92x16xf16, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]],
    memory_shapes = [[1, 16, 32, 16], [1, 16, 31, 16], [1, 16, 31, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]]
}>

!OutputDistributedType = !VPUIP.DistributedBuffer<
    1x16x91x16xf16, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]],
    memory_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]]
}>

!InputDDRType = memref<1x16x92x16xf16, {order = #NHWC}, @DDR>
!OutputDDRType = memref<1x16x91x16xf16, {order = #NHWC, strides = [23552, 1, 256, 16]}, @DDR>

// The source keeps one halo row above clusters 1 and 2, so after the H offset 1 the needed rows start at
// local row 1 in every cluster: a single base offset is correct and the copies are fused into CMX2CMX.

// CHECK-LABEL: func.func @OptimizeCopyOpSequenceWithSubviewWithUniformPerClusterOffset
func.func @OptimizeCopyOpSequenceWithSubviewWithUniformPerClusterOffset() -> !OutputDistributedType {
    %0 = VPURT.AllocDistributed -> !InputDistributedType
    %1 = memref.alloc() : !InputDDRType
    %2 = VPUIP.Copy inputs(%0 : !InputDistributedType) outputs(%1 : !InputDDRType) -> !InputDDRType
    %3 = VPUIP.SubView %2 [0, 0, 1, 0] [1, 16, 91, 16] : !InputDDRType to !OutputDDRType
    %4 = VPURT.AllocDistributed -> !OutputDistributedType
    %5 = VPUIP.Copy inputs(%3 : !OutputDDRType) outputs(%4 : !OutputDistributedType) -> !OutputDistributedType

    return %5 : !OutputDistributedType

    // CHECK:      [[SRC:%.+]] = VPURT.AllocDistributed
    // CHECK:      [[SUBVIEW:%.+]] = VPUIP.SubView [[SRC]] [0, 0, 1, 0] [1, 16, 91, 16]
    // CHECK:      [[COPY:%.+]] = VPUIP.Copy inputs([[SUBVIEW]]
    // CHECK-NOT:  @DDR
    // CHECK:      return [[COPY]]
}

// -----

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
  }

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!InputDistributedType = !VPUIP.DistributedBuffer<
    1x16x92x16xf16, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]],
    memory_shapes = [[1, 16, 32, 16], [1, 16, 31, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 62, 0]]
}>

!OutputDistributedType = !VPUIP.DistributedBuffer<
    1x16x91x16xf16, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]],
    memory_shapes = [[1, 16, 31, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]]
}>

!InputDDRType = memref<1x16x92x16xf16, {order = #NHWC}, @DDR>
!OutputDDRType = memref<1x16x91x16xf16, {order = #NHWC, strides = [23552, 1, 256, 16]}, @DDR>

// After the H offset 1 the needed rows start at local rows [1, 1, 0]. An OVERLAPPED source gets per-cluster
// buffer offsets when the SubView is lowered, so the copies are still fused into CMX2CMX.

// CHECK-LABEL: func.func @OptimizeCopyOpSequenceWithSubviewOverlappedNonUniformPerClusterOffset
func.func @OptimizeCopyOpSequenceWithSubviewOverlappedNonUniformPerClusterOffset() -> !OutputDistributedType {
    %0 = VPURT.AllocDistributed -> !InputDistributedType
    %1 = memref.alloc() : !InputDDRType
    %2 = VPUIP.Copy inputs(%0 : !InputDistributedType) outputs(%1 : !InputDDRType) -> !InputDDRType
    %3 = VPUIP.SubView %2 [0, 0, 1, 0] [1, 16, 91, 16] : !InputDDRType to !OutputDDRType
    %4 = VPURT.AllocDistributed -> !OutputDistributedType
    %5 = VPUIP.Copy inputs(%3 : !OutputDDRType) outputs(%4 : !OutputDistributedType) -> !OutputDistributedType

    return %5 : !OutputDistributedType

    // CHECK:      [[SRC:%.+]] = VPURT.AllocDistributed
    // CHECK:      [[SUBVIEW:%.+]] = VPUIP.SubView [[SRC]] [0, 0, 1, 0] [1, 16, 91, 16]
    // CHECK-SAME{LITERAL}: {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]]
    // CHECK:      [[COPY:%.+]] = VPUIP.Copy inputs([[SUBVIEW]]
    // CHECK-NOT:  @DDR
    // CHECK:      return [[COPY]]
}

// -----

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
  }

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!InputDistributedType = !VPUIP.DistributedBuffer<
    1x96x4x4xf16, #NHWC, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 3, 1, 1],
    num_clusters = 3 : i64,
    alignment = [1, 16, 1, 1],
    uniform_distributed_segments,
    compute_shapes = [[1, 32, 4, 4], [1, 32, 4, 4], [1, 32, 4, 4]],
    compute_offsets = [[0, 0, 0, 0], [0, 32, 0, 0], [0, 64, 0, 0]],
    memory_shapes = [[1, 32, 4, 4], [1, 32, 4, 4], [1, 32, 4, 4]],
    memory_offsets = [[0, 0, 0, 0], [0, 32, 0, 0], [0, 64, 0, 0]]
}>

!OutputDistributedType = !VPUIP.DistributedBuffer<
    1x80x4x4xf16, #NHWC, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 3, 1, 1],
    num_clusters = 3 : i64,
    alignment = [1, 16, 1, 1],
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 4, 4], [1, 32, 4, 4], [1, 32, 4, 4]],
    compute_offsets = [[0, 0, 0, 0], [0, 16, 0, 0], [0, 48, 0, 0]],
    memory_shapes = [[1, 16, 4, 4], [1, 32, 4, 4], [1, 32, 4, 4]],
    memory_offsets = [[0, 0, 0, 0], [0, 16, 0, 0], [0, 48, 0, 0]]
}>

!InputDDRType = memref<1x96x4x4xf16, {order = #NHWC}, @DDR>
!OutputDDRType = memref<1x80x4x4xf16, {order = #NHWC, strides = [1536, 1, 384, 96]}, @DDR>

// Cropping the clustering axis C by 16 gives local starts [16, 0, 0], so the SubView needs per-cluster offsets. They
// are turned into bytes with the strides of the whole buffer, which are only the strides of a cluster's segment when
// the clustering axis is the outermost one in memory order (H of NHWC, not C). So the SubView is not marked, the
// uniform local offset check rejects the CMX2CMX copy and the DDR round trip is kept.

// CHECK-LABEL: func.func @NotOptimizeCopyOpSequenceWithSubviewSegmentedOverChannels
func.func @NotOptimizeCopyOpSequenceWithSubviewSegmentedOverChannels() -> !OutputDistributedType {
    %0 = VPURT.AllocDistributed -> !InputDistributedType
    %1 = memref.alloc() : !InputDDRType
    %2 = VPUIP.Copy inputs(%0 : !InputDistributedType) outputs(%1 : !InputDDRType) -> !InputDDRType
    %3 = VPUIP.SubView %2 [0, 16, 0, 0] [1, 80, 4, 4] : !InputDDRType to !OutputDDRType
    %4 = VPURT.AllocDistributed -> !OutputDistributedType
    %5 = VPUIP.Copy inputs(%3 : !OutputDDRType) outputs(%4 : !OutputDistributedType) -> !OutputDistributedType

    return %5 : !OutputDistributedType

    // CHECK:      [[SRC:%.+]] = VPURT.AllocDistributed
    // CHECK-NOT:  VPUIP.SubView [[SRC]]
    // CHECK:      [[COPY_TO_DDR:%.+]] = VPUIP.Copy inputs([[SRC]]
    // CHECK:      [[SUBVIEW:%.+]] = VPUIP.SubView [[COPY_TO_DDR]] [0, 16, 0, 0] [1, 80, 4, 4]
    // CHECK:      [[COPY_TO_CMX:%.+]] = VPUIP.Copy inputs([[SUBVIEW]]
    // CHECK:      return [[COPY_TO_CMX]]
}

// -----

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
  }

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
!InputDistributedType = !VPUIP.DistributedBuffer<
    1x16x92x16xf16, #NHWC, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    alignment = [1, 1, 2, 1],
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]],
    memory_shapes = [[1, 16, 32, 16], [1, 16, 30, 16], [1, 16, 30, 16]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 32, 0], [0, 0, 62, 0]]
}>

!OutputDistributedType = !VPUIP.DistributedBuffer<
    1x16x91x8xf16, #NHWC, @CMX_NN, {
    mode = "OVERLAPPED",
    num_tiles = [1, 1, 3, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 16, 31, 8], [1, 16, 30, 8], [1, 16, 30, 8]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]],
    memory_shapes = [[1, 16, 31, 8], [1, 16, 30, 8], [1, 16, 30, 8]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 31, 0], [0, 0, 61, 0]]
}>

!InputDDRType = memref<1x16x92x16xf16, {order = #NHWC}, @DDR>
!OutputDDRType = memref<1x16x91x8xf16, {order = #NHWC, strides = [23552, 1, 256, 32]}, @DDR>

// Same H crop as above, plus every second column starting at column 1. The per-cluster offsets are in source
// coordinates but are converted to bytes with the result strides, which already include the step of 2, so the W offset
// would be doubled. The SubView is not marked with per_cluster_offsets, the uniform local offset check rejects the
// fusion and the DDR round trip is kept.

// CHECK-LABEL: func.func @NotOptimizeCopyOpSequenceWithSubviewWithNonUnitStrides
func.func @NotOptimizeCopyOpSequenceWithSubviewWithNonUnitStrides() -> !OutputDistributedType {
    %0 = VPURT.AllocDistributed -> !InputDistributedType
    %1 = memref.alloc() : !InputDDRType
    %2 = VPUIP.Copy inputs(%0 : !InputDistributedType) outputs(%1 : !InputDDRType) -> !InputDDRType
    %3 = VPUIP.SubView %2 [0, 0, 1, 1] [1, 16, 91, 8] [1, 1, 1, 2] : !InputDDRType to !OutputDDRType
    %4 = VPURT.AllocDistributed -> !OutputDistributedType
    %5 = VPUIP.Copy inputs(%3 : !OutputDDRType) outputs(%4 : !OutputDistributedType) -> !OutputDistributedType

    return %5 : !OutputDistributedType

    // CHECK:      [[SRC:%.+]] = VPURT.AllocDistributed
    // CHECK-NOT:  VPUIP.SubView [[SRC]]
    // CHECK:      [[COPY_TO_DDR:%.+]] = VPUIP.Copy inputs([[SRC]]
    // CHECK:      [[SUBVIEW:%.+]] = VPUIP.SubView [[COPY_TO_DDR]] [0, 0, 1, 1] [1, 16, 91, 8] [1, 1, 1, 2]
    // CHECK:      [[COPY_TO_CMX:%.+]] = VPUIP.Copy inputs([[SUBVIEW]]
    // CHECK:      return [[COPY_TO_CMX]]
}
