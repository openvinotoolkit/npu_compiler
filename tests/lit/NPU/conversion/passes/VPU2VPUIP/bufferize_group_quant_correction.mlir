//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform%" --one-shot-bufferize-VPU-to-VPUIP %s | FileCheck %s
// REQUIRES: platform-NPU4000 || platform-NPU5010 || platform-NPU6010

// CHECK-LABEL: @AccumulatorChain
func.func @AccumulatorChain(%input0: tensor<2x96x1x1xf16, {mem_space = [@CMX_NN, 0]}>,
                            %input1: tensor<2x1x1x64xf16, {mem_space = [@CMX_NN, 0]}>,
                            %input2: tensor<2x96x1x1xf16, {mem_space = [@CMX_NN, 0]}>,
                            %input3: tensor<2x96x1x1xui2, {mem_space = [@CMX_NN, 0]}>)
        -> (tensor<1x96x1x1xf32, {mem_space = [@CMX_NN, 0]}>,
            tensor<1x96x1x1xf32, {mem_space = [@CMX_NN, 0]}>) {
    %initial = VPU.GroupQuantCorrection(%input0, %input1, %input2, %input3)
        : tensor<2x96x1x1xf16, {mem_space = [@CMX_NN, 0]}>, tensor<2x1x1x64xf16, {mem_space = [@CMX_NN, 0]}>,
          tensor<2x96x1x1xf16, {mem_space = [@CMX_NN, 0]}>, tensor<2x96x1x1xui2, {mem_space = [@CMX_NN, 0]}>
        -> tensor<1x96x1x1xf32, {mem_space = [@CMX_NN, 0]}>
    %next = VPU.GroupQuantCorrection(%input0, %input1, %input2, %input3, %initial)
        : tensor<2x96x1x1xf16, {mem_space = [@CMX_NN, 0]}>, tensor<2x1x1x64xf16, {mem_space = [@CMX_NN, 0]}>,
          tensor<2x96x1x1xf16, {mem_space = [@CMX_NN, 0]}>, tensor<2x96x1x1xui2, {mem_space = [@CMX_NN, 0]}>,
                    tensor<1x96x1x1xf32, {mem_space = [@CMX_NN, 0]}>
                -> tensor<1x96x1x1xf32, {mem_space = [@CMX_NN, 0]}>
        return %initial, %next : tensor<1x96x1x1xf32, {mem_space = [@CMX_NN, 0]}>,
                                                        tensor<1x96x1x1xf32, {mem_space = [@CMX_NN, 0]}>

        // CHECK: [[ACCUMULATOR:%.+]] = memref.alloc() : memref<1x96x1x1xf32, [@CMX_NN, 0]>
    // CHECK-NOT: memref.alloc
    // CHECK: [[INITIAL:%.+]] = VPUIP.SW.Kernel
    // CHECK-SAME: outputs([[ACCUMULATOR]]
    // CHECK: VPUIP.SW.Kernel.run
    // CHECK-SAME: [-9223372036854775808, 47]
    // CHECK: [[OUTPUT:%.+]] = memref.alloc() : memref<1x96x1x1xf32, [@CMX_NN, 0]>
    // CHECK: [[NEXT:%.+]] = VPUIP.SW.Kernel
    // CHECK-SAME: inputs({{.*}}, [[INITIAL]] as
    // CHECK-SAME: outputs([[OUTPUT]]
    // CHECK: VPUIP.SW.Kernel.run
    // CHECK-SAME: [-9223372036854775808, 63]
    // CHECK-NOT: VPUIP.Copy
    // CHECK: return [[INITIAL]], [[NEXT]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
!Grouped = !VPU.DistributedTensor<2x96x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>
!Activation = !VPU.DistributedTensor<2x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 3 : i64}>
!ZeroPoints = !VPU.DistributedTensor<2x96x1x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>
!Accumulator = !VPU.DistributedTensor<1x96x1x1xf32, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>

// CHECK-LABEL: @DistributedAccumulatorChain
func.func @DistributedAccumulatorChain(%input0: !Grouped, %input1: !Activation,
                                       %input2: !Grouped, %input3: !ZeroPoints) -> !Accumulator {
    %initial = VPU.GroupQuantCorrection(%input0, %input1, %input2, %input3)
        : !Grouped, !Activation, !Grouped, !ZeroPoints -> !Accumulator
    %next = VPU.GroupQuantCorrection(%input0, %input1, %input2, %input3, %initial)
        : !Grouped, !Activation, !Grouped, !ZeroPoints, !Accumulator -> !Accumulator
    return %next : !Accumulator

    // CHECK: [[ACCUMULATOR:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x96x1x1xf32
    // CHECK-NOT: VPURT.AllocDistributed
    // CHECK: [[INITIAL:%.+]] = VPUIP.SW.Kernel
    // CHECK-SAME: outputs([[ACCUMULATOR]]
    // CHECK: VPUIP.SW.Kernel.run {attrs = {{\[\[}}-9223372036854775808, 47{{\]\]}}}
    // CHECK: [[OUTPUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x96x1x1xf32
    // CHECK: [[NEXT:%.+]] = VPUIP.SW.Kernel
    // CHECK-SAME: inputs({{.*}}, [[INITIAL]] as
    // CHECK-SAME: outputs([[OUTPUT]]
    // CHECK: VPUIP.SW.Kernel.run {attrs = {{\[\[}}-9223372036854775808, 63{{\]\]}}}
    // CHECK-NOT: VPUIP.Copy
    // CHECK: return [[NEXT]]
}
