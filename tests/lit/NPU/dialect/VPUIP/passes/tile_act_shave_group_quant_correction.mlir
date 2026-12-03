//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW allow-custom-values=true" --cmx-stack-frames-reserve-mem --cmx-metadata-reserve-mem --tile-act-shave-kernel-task %s | FileCheck %s --implicit-check-not=VPUIP.Copy --implicit-check-not=VPURT.AllocDistributed --implicit-check-not=memref.alloc
// REQUIRES: platform-NPU4000 || platform-NPU5010 || platform-NPU6010

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
!actOut = !VPUIP.DistributedBuffer<5x17920x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[5, 5984, 1, 1], [5, 5968, 1, 1], [5, 5968, 1, 1]], compute_offsets = [[0, 0, 0, 0], [0, 5984, 0, 0], [0, 11952, 0, 0]], memory_shapes = [[5, 5984, 1, 1], [5, 5968, 1, 1], [5, 5968, 1, 1]], memory_offsets = [[0, 0, 0, 0], [0, 5984, 0, 0], [0, 11952, 0, 0]]}>
!actIn = !VPUIP.DistributedBuffer<5x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 3 : i64}>
!scale = !VPUIP.DistributedBuffer<5x17920x1x1xf32, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[5, 5984, 1, 1], [5, 5968, 1, 1], [5, 5968, 1, 1]], compute_offsets = [[0, 0, 0, 0], [0, 5984, 0, 0], [0, 11952, 0, 0]], memory_shapes = [[5, 5984, 1, 1], [5, 5968, 1, 1], [5, 5968, 1, 1]], memory_offsets = [[0, 0, 0, 0], [0, 5984, 0, 0], [0, 11952, 0, 0]]}>
!zp = !VPUIP.DistributedBuffer<5x17920x1x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[5, 5984, 1, 1], [5, 5968, 1, 1], [5, 5968, 1, 1]], compute_offsets = [[0, 0, 0, 0], [0, 5984, 0, 0], [0, 11952, 0, 0]], memory_shapes = [[5, 5984, 1, 1], [5, 5968, 1, 1], [5, 5968, 1, 1]], memory_offsets = [[0, 0, 0, 0], [0, 5984, 0, 0], [0, 11952, 0, 0]]}>
!acc = !VPUIP.DistributedBuffer<1x17920x1x1xf32, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[1, 5984, 1, 1], [1, 5968, 1, 1], [1, 5968, 1, 1]], compute_offsets = [[0, 0, 0, 0], [0, 5984, 0, 0], [0, 11952, 0, 0]], memory_shapes = [[1, 5984, 1, 1], [1, 5968, 1, 1], [1, 5968, 1, 1]], memory_offsets = [[0, 0, 0, 0], [0, 5984, 0, 0], [0, 11952, 0, 0]]}>

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_GroupQuantCorrection(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf32, @CMX_NN>, memref<*xui2, @CMX_NN>, memref<*xf32, @CMX_NN>, memref<*xf32, @CMX_NN>, i64) attributes {VPU.kernel_code = "group_quant_correction.cpp", VPU.kernel_entry = "group_quant_correction"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// Initializer and continuation must both split channels within every cluster.
// Continuations read and write matching channel slices of separate allocations.
// CHECK-LABEL: @GroupQuantCorrectionDistributedRecurrence
func.func @GroupQuantCorrectionDistributedRecurrence(%input0: !actOut, %input1: !actIn, %input2: !scale, %input3: !zp) -> !acc {
    %output = VPURT.AllocDistributed -> !acc
    %initialized = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_GroupQuantCorrection
        inputs(%input0 as %actOut: !actOut, %input1 as %actIn: !actIn, %input2 as %scale: !scale, %input3 as %zp: !zp)
        outputs(%output as %out: !acc) on tile 0 -> !acc {
        VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 47]]}(%actOut, %actIn, %scale, %zp, %out) : !actOut, !actIn, !scale, !zp, !acc
    }
    %nextOutput = VPURT.AllocDistributed -> !acc
    %continued = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_GroupQuantCorrection
        inputs(%input0 as %actOut: !actOut, %input1 as %actIn: !actIn, %input2 as %scale: !scale, %input3 as %zp: !zp, %initialized as %accumulator: !acc)
        outputs(%nextOutput as %out: !acc) on tile 0 -> !acc {
        VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 63]]}(%actOut, %actIn, %scale, %zp, %accumulator, %out) : !actOut, !actIn, !scale, !zp, !acc, !acc
    }
    return %continued : !acc
}

// CHECK: [[OUTPUT:%[^ ]+]] = VPURT.AllocDistributed
// CHECK-DAG: [[INIT_ACC_1:%[^ ]+]] = VPUIP.SubView [[OUTPUT]] [0, 8976, 0, 0] [1, 8944, 1, 1]
// CHECK-DAG: [[INIT_ACC_0:%[^ ]+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 0, 0] [1, 8976, 1, 1]
// CHECK: [[INIT:%[^ :]+]]:2 = VPUIP.SW.Kernel
// CHECK-SAME: outputs([[INIT_ACC_0]] as [[INIT_OUT_0:%[^:]+]]:
// CHECK-SAME: [[INIT_ACC_1]] as [[INIT_OUT_1:%[^:]+]]:
// CHECK: VPUIP.SW.Kernel.run {attrs = {{\[\[}}-9223372036854775808, 47{{\]\]}}}({{[^)]*}}, [[INIT_OUT_0]])
// CHECK-NEXT: VPUIP.SW.Kernel.run {attrs = {{\[\[}}-9223372036854775808, 47{{\]\]}}}({{[^)]*}}, [[INIT_OUT_1]])
// CHECK: [[INITIALIZED:%[^ ]+]] = VPUIP.ConcatView inputs([[INIT]]#0, [[INIT]]#1
// CHECK-SAME: outputs([[OUTPUT]] :
// CHECK-DAG: [[CONT_ACC_1:%[^ ]+]] = VPUIP.SubView [[INITIALIZED]] [0, 8976, 0, 0] [1, 8944, 1, 1]
// CHECK-DAG: [[CONT_ACC_0:%[^ ]+]] = VPUIP.SubView [[INITIALIZED]] [0, 0, 0, 0] [1, 8976, 1, 1]
// CHECK: [[NEXT_OUTPUT:%[^ ]+]] = VPURT.AllocDistributed
// CHECK-DAG: [[CONT_OUTPUT_1:%[^ ]+]] = VPUIP.SubView [[NEXT_OUTPUT]] [0, 8976, 0, 0] [1, 8944, 1, 1]
// CHECK-DAG: [[CONT_OUTPUT_0:%[^ ]+]] = VPUIP.SubView [[NEXT_OUTPUT]] [0, 0, 0, 0] [1, 8976, 1, 1]
// CHECK: [[CONT:%[^ :]+]]:2 = VPUIP.SW.Kernel
// CHECK-SAME: [[CONT_ACC_0]] as [[CONT_IN_0:%[^:]+]]:
// CHECK-SAME: [[CONT_ACC_1]] as [[CONT_IN_1:%[^:]+]]:
// CHECK-SAME: outputs([[CONT_OUTPUT_0]] as [[CONT_OUT_0:%[^:]+]]:
// CHECK-SAME: [[CONT_OUTPUT_1]] as [[CONT_OUT_1:%[^:]+]]:
// CHECK: VPUIP.SW.Kernel.run {attrs = {{\[\[}}-9223372036854775808, 63{{\]\]}}}({{[^)]*}}, [[CONT_IN_0]], [[CONT_OUT_0]])
// CHECK-NEXT: VPUIP.SW.Kernel.run {attrs = {{\[\[}}-9223372036854775808, 63{{\]\]}}}({{[^)]*}}, [[CONT_IN_1]], [[CONT_OUT_1]])
// CHECK: [[CONTINUED:%[^ ]+]] = VPUIP.ConcatView inputs([[CONT]]#0, [[CONT]]#1
// CHECK-SAME: outputs([[NEXT_OUTPUT]] :
// CHECK: return [[CONTINUED]]

// -----

config.Resources 1 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_GroupQuantCorrection(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf32, @CMX_NN>, memref<*xui2, @CMX_NN>, memref<*xf32, @CMX_NN>, memref<*xf32, @CMX_NN>, i64) attributes {VPU.kernel_code = "group_quant_correction.cpp", VPU.kernel_entry = "group_quant_correction"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @GroupQuantCorrectionPlainContinuation
// CHECK-SAME: [[ACT_OUT:%[^:]+]]: memref<5x64x1x1xf16
// CHECK-SAME: [[ACT_IN:%[^:]+]]: memref<5x1x1x64xf16
// CHECK-SAME: [[SCALE:%[^:]+]]: memref<5x64x1x1xf32
// CHECK-SAME: [[ZP:%[^:]+]]: memref<5x64x1x1xui2
// CHECK-SAME: [[ACC:%[^:]+]]: memref<1x64x1x1xf32
// CHECK-SAME: [[OUTPUT:%[^:]+]]: memref<1x64x1x1xf32
func.func @GroupQuantCorrectionPlainContinuation(
    %input0: memref<5x64x1x1xf16, [@CMX_NN, 0]>,
    %input1: memref<5x1x1x64xf16, [@CMX_NN, 0]>,
    %input2: memref<5x64x1x1xf32, [@CMX_NN, 0]>,
    %input3: memref<5x64x1x1xui2, [@CMX_NN, 0]>,
    %input4: memref<1x64x1x1xf32, [@CMX_NN, 0]>,
    %output: memref<1x64x1x1xf32, [@CMX_NN, 0]>)
    -> memref<1x64x1x1xf32, [@CMX_NN, 0]> {
    %continued = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_GroupQuantCorrection
        inputs(%input0 as %actOut: memref<5x64x1x1xf16, [@CMX_NN, 0]>, %input1 as %actIn: memref<5x1x1x64xf16, [@CMX_NN, 0]>, %input2 as %scale: memref<5x64x1x1xf32, [@CMX_NN, 0]>, %input3 as %zp: memref<5x64x1x1xui2, [@CMX_NN, 0]>, %input4 as %accumulator: memref<1x64x1x1xf32, [@CMX_NN, 0]>)
        outputs(%output as %out: memref<1x64x1x1xf32, [@CMX_NN, 0]>) on tile 0 -> memref<1x64x1x1xf32, [@CMX_NN, 0]> {
        VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 63]]}(%actOut, %actIn, %scale, %zp, %accumulator, %out) : memref<5x64x1x1xf16, [@CMX_NN, 0]>, memref<5x1x1x64xf16, [@CMX_NN, 0]>, memref<5x64x1x1xf32, [@CMX_NN, 0]>, memref<5x64x1x1xui2, [@CMX_NN, 0]>, memref<1x64x1x1xf32, [@CMX_NN, 0]>, memref<1x64x1x1xf32, [@CMX_NN, 0]>
    }
    return %continued : memref<1x64x1x1xf32, [@CMX_NN, 0]>
}

// CHECK: VPUIP.SubView [[ACT_OUT]] [0, 0, 0, 0] [5, 32, 1, 1]
// CHECK: VPUIP.SubView [[SCALE]] [0, 0, 0, 0] [5, 32, 1, 1]
// CHECK: VPUIP.SubView [[ZP]] [0, 0, 0, 0] [5, 32, 1, 1]
// CHECK-DAG: [[ACC_0:%[^ ]+]] = VPUIP.SubView [[ACC]] [0, 0, 0, 0] [1, 32, 1, 1]
// CHECK-DAG: [[ACC_1:%[^ ]+]] = VPUIP.SubView [[ACC]] [0, 32, 0, 0] [1, 32, 1, 1]
// CHECK-DAG: [[OUTPUT_0:%[^ ]+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 0, 0] [1, 32, 1, 1]
// CHECK-DAG: [[OUTPUT_1:%[^ ]+]] = VPUIP.SubView [[OUTPUT]] [0, 32, 0, 0] [1, 32, 1, 1]
// CHECK: [[CONT:%[^ :]+]]:2 = VPUIP.SW.Kernel
// CHECK-SAME: [[ACT_IN]] as
// CHECK-SAME: [[ACC_0]] as [[CONT_IN_0:%[^:]+]]:
// CHECK-SAME: [[ACT_IN]] as
// CHECK-SAME: [[ACC_1]] as [[CONT_IN_1:%[^:]+]]:
// CHECK-SAME: outputs([[OUTPUT_0]] as [[CONT_OUT_0:%[^:]+]]:
// CHECK-SAME: [[OUTPUT_1]] as [[CONT_OUT_1:%[^:]+]]:
// CHECK: VPUIP.SW.Kernel.run {attrs = {{\[\[}}-9223372036854775808, 63{{\]\]}}}({{[^)]*}}, [[CONT_IN_0]], [[CONT_OUT_0]])
// CHECK-NEXT: VPUIP.SW.Kernel.run {attrs = {{\[\[}}-9223372036854775808, 63{{\]\]}}}({{[^)]*}}, [[CONT_IN_1]], [[CONT_OUT_1]])
// CHECK: VPUIP.ConcatView inputs([[CONT]]#0, [[CONT]]#1
// CHECK-SAME: outputs([[OUTPUT]] :
