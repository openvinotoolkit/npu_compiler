//
// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW allow-custom-values=true" --cmx-stack-frames-reserve-mem --cmx-metadata-reserve-mem --tile-act-shave-kernel-task %s | FileCheck %s
// REQUIRES: platform-NPU4000 || platform-NPU5010 || platform-NPU6010

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MVN(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i1, i1, f64) attributes {VPU.kernel_code = "mvn1.cpp", VPU.kernel_entry = "mvn1"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileSegmentedShaveWithCAlignment
// CHECK-SAME: ([[ARG_0:%[^:]+]]: memref<1x128x64x32xf16>)
func.func @TileSegmentedShaveWithCAlignment(%arg0: memref<1x128x64x32xf16>) -> memref<1x128x64x32xf16> {
    %0 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x128x64x32xf16>)
        outputs(%0 : !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)  ->  !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>

    %3 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], alignment = [1, 16, 1, 1]}>
    %4 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN
                inputs(%1 as %arg1: !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)
                outputs(%3 as %arg2: !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], alignment = [1, 16, 1, 1]}>) on tile 0
                -> !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>{
        VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}(%arg1, %arg2) : !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>, !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
      }

    %5 = memref.alloc() : memref<1x128x64x32xf16>
    %6 = VPUIP.Copy
        inputs(%4 : !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)
        outputs(%5 : memref<1x128x64x32xf16>)  ->  memref<1x128x64x32xf16>

    return %6: memref<1x128x64x32xf16>

    // CHECK:    [[INPUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[COPY0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[ARG_0]] : memref<1x128x64x32xf16>)
    // CHECK-SAME:     outputs([[INPUT_CMX]] : !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)  ->  !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[SUBVIEW0:%.+]] = VPUIP.SubView [[COPY0]] [0, 64, 0, 0] [1, 64, 64, 32] : !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[SUBVIEW1:%.+]] = VPUIP.SubView [[COPY0]] [0, 0, 0, 0] [1, 64, 64, 32] : !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[OUTPUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[SUBVIEW2:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [0, 64, 0, 0] [1, 64, 64, 32] : !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[SUBVIEW3:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [0, 0, 0, 0] [1, 64, 64, 32] : !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[MVN:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN
    // CHECK:                   inputs([[SUBVIEW1]] as [[IN_0:[^:]+]]: !VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]},
    // CHECK:                           [[SUBVIEW0]] as [[IN_1:[^:]+]]: !VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]},
    // CHECK:                   outputs([[SUBVIEW3]] as [[OUT_0:[^:]+]]: !VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]},
    // CHECK:                   [[SUBVIEW2]] as [[OUT_1:[^:]+]]: !VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]},
    // CHECK:                   -> (!VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>,
    // CHECK:                       !VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>){
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}([[IN_0]], [[OUT_0]]) :
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}([[IN_1]], [[OUT_1]]) :
    // CHECK:               }
    // CHECK:    }
    // CHECK:    [[CONCAT:%.+]]  = VPUIP.ConcatView inputs([[MVN]]#0, [[MVN]]#1 : !VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>, !VPUIP.DistributedBuffer<1x64x64x32xf16, {order = #NCHW, strides = [262144, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>) outputs([[OUTPUT_CMX]] : !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>) -> !VPUIP.DistributedBuffer<1x128x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[OUTPUT_DDR:%.+]] = memref.alloc() : memref<1x128x64x32xf16>
    // CHECK:    [[COPY1:%.+]] = VPUIP.Copy inputs([[CONCAT]]
    // CHECK:                       outputs([[OUTPUT_DDR]] : memref<1x128x64x32xf16>) -> memref<1x128x64x32xf16>
    // CHECK:    return [[COPY1]] : memref<1x128x64x32xf16>
}

// -----

module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xsi32>, memref<*xui8, @CMX_NN>, memref<*xf16>, memref<*xsi32>, memref<*xui8, @CMX_NN>, i64) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileAtanDma
// CHECK-SAME:   [[IN_DATA:%.+]]: memref<1x1x1x4194304xf16>,
// CHECK-SAME:   [[IN_SHAPE:%.+]]: memref<4xsi32>
func.func @TileAtanDma(%arg0: memref<1x1x1x4194304xf16>, %arg1: memref<4xsi32>) -> (memref<1x1x1x4194304xf16>, memref<4xsi32>) {
    %aux_buff = memref.alloc() : memref<1x1x1x524288xui8, [@CMX_NN, 0]>
    %out_data = memref.alloc() : memref<1x1x1x4194304xf16>
    %out_shape = memref.alloc() : memref<4xsi32>

    %results:2, %res_shape = VPUIP.SW.Kernel
        {dynamicInputShapesMap = array<i32: 0, -1>, dynamicOutputShapesMap = array<i32: 0, -1>, resultSegmentSizes = array<i32: 2, 1, 0>}
        @VPU.SW::@builtin_AtanDma
        inputs(%arg0 as %arg4: memref<1x1x1x4194304xf16>, %aux_buff as %arg5: memref<1x1x1x524288xui8, [@CMX_NN, 0]>)
        dynamicInputShapes(%arg1 : memref<4xsi32>)
        outputs(%out_data as %arg6: memref<1x1x1x4194304xf16>, %aux_buff as %arg7: memref<1x1x1x524288xui8, [@CMX_NN, 0]>)
        dynamicOutputShapes(%out_shape : memref<4xsi32>)
        on tile 0 -> (memref<1x1x1x4194304xf16>, memref<1x1x1x524288xui8, [@CMX_NN, 0]>, memref<4xsi32>)
    {
        VPUIP.SW.Kernel.run {attrs = [8589934593]}(%arg4, %arg5, %arg6, %arg7)
            : memref<1x1x1x4194304xf16>, memref<1x1x1x524288xui8, [@CMX_NN, 0]>,
              memref<1x1x1x4194304xf16>, memref<1x1x1x524288xui8, [@CMX_NN, 0]>
    }

    return %results#0, %res_shape : memref<1x1x1x4194304xf16>, memref<4xsi32>


    // CHECK:   [[CMX_AUX:%.+]] = memref.alloc() : memref<1x1x1x524288xui8, [@CMX_NN, 0]>
    // CHECK:   [[OUT_DATA:%.+]] = memref.alloc() : memref<1x1x1x4194304xf16>
    // CHECK:   [[OUT_SHAPE:%.+]] = memref.alloc() : memref<4xsi32>

    // CHECK:   [[RESULTS:%.+]]:4, [[RES_SHAPE:%.+]] = VPUIP.SW.Kernel
    // CHECK-SAME:  {dynamicInputShapesMap = array<i32: 0, -1>, dynamicOutputShapesMap = array<i32: 0, -1>, resultSegmentSizes = array<i32: 4, 1, 0>}
    // CHECK-SAME:  @VPU.SW::@builtin_AtanDma
    // CHECK-SAME:      inputs([[IN_DATA]]  as [[IN_1:[^:]+]]: memref<1x1x1x4194304xf16>,
    // CHECK-SAME:             [[CMX_AUX]]   as [[CMX_1:[^:]+]]: memref<1x1x1x524288xui8, [@CMX_NN, 0]>,
    // CHECK-SAME:             [[IN_DATA]]  as [[IN_2:[^:]+]]: memref<1x1x1x4194304xf16>,
    // CHECK-SAME:             [[CMX_AUX]]   as [[CMX_2:[^:]+]]: memref<1x1x1x524288xui8, [@CMX_NN, 0]>)
    // CHECK-SAME:     dynamicInputShapes([[IN_SHAPE]]
    // CHECK-SAME:     outputs([[OUT_DATA]] as [[OUT_1:[^:]+]]: memref<1x1x1x4194304xf16>,
    // CHECK-SAME:             [[CMX_AUX]]   as [[CMX_3:[^:]+]]: memref<1x1x1x524288xui8, [@CMX_NN, 0]>,
    // CHECK-SAME:             [[OUT_DATA]] as [[OUT_2:[^:]+]]: memref<1x1x1x4194304xf16>,
    // CHECK-SAME:             [[CMX_AUX]]   as [[CMX_4:[^:]+]]: memref<1x1x1x524288xui8, [@CMX_NN, 0]>)
    // CHECK-SAME:     dynamicOutputShapes([[OUT_SHAPE]]
    // CHECK:          {
    // CHECK:              VPUIP.SW.Kernel.run {attrs = [8589934593]}([[IN_1]], [[CMX_1]], [[OUT_1]], [[CMX_3]])
    // CHECK:              VPUIP.SW.Kernel.run {attrs = [8589934593]}([[IN_2]], [[CMX_2]], [[OUT_2]], [[CMX_4]])
    // CHECK:          }

    // CHECK:  return [[RESULTS]]#0, [[RES_SHAPE]]
}

// -----

module @VPU.SW {
    func.func nested @builtin_GroupQuantCorrection(memref<*xf32, @CMX_NN>, memref<*xf32, @CMX_NN>, memref<*xf32, @CMX_NN>, memref<*xui2, @CMX_NN>, memref<*xf32, @CMX_NN>) attributes {VPU.kernel_code = "group_quant_correction.cpp", VPU.kernel_entry = "group_quant_correction", VPU.kernel_name = "group_quant_correction", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileGroupQuantCorrection
func.func @TileGroupQuantCorrection(%arg0: memref<1x32x1x1xf32, [@CMX_NN, 0]>,
                                    %arg1: memref<1x1x1x64xf32, [@CMX_NN, 0]>,
                                    %arg2: memref<1x32x1x1xf32, [@CMX_NN, 0]>,
                                    %arg3: memref<1x32x1x1xui2, [@CMX_NN, 0]>)
        -> memref<1x32x1x1xf32, [@CMX_NN, 0]> {
    %output = memref.alloc() : memref<1x32x1x1xf32, [@CMX_NN, 0]>
    %result = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_GroupQuantCorrection
        inputs(%arg0 as %actOut: memref<1x32x1x1xf32, [@CMX_NN, 0]>,
               %arg1 as %actIn: memref<1x1x1x64xf32, [@CMX_NN, 0]>,
               %arg2 as %scale: memref<1x32x1x1xf32, [@CMX_NN, 0]>,
               %arg3 as %zeroPoint: memref<1x32x1x1xui2, [@CMX_NN, 0]>)
        outputs(%output as %out: memref<1x32x1x1xf32, [@CMX_NN, 0]>) on tile 0
        -> memref<1x32x1x1xf32, [@CMX_NN, 0]> {
        VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 47]]}(%actOut, %actIn, %scale, %zeroPoint, %out)
            : memref<1x32x1x1xf32, [@CMX_NN, 0]>, memref<1x1x1x64xf32, [@CMX_NN, 0]>,
              memref<1x32x1x1xf32, [@CMX_NN, 0]>, memref<1x32x1x1xui2, [@CMX_NN, 0]>,
              memref<1x32x1x1xf32, [@CMX_NN, 0]>
    }
    return %result : memref<1x32x1x1xf32, [@CMX_NN, 0]>

    // CHECK: [[ACT_OUT_0:%.+]] = VPUIP.SubView {{.+}} [0, 0, 0, 0] [1, 16, 1, 1]
    // CHECK: [[SCALE_0:%.+]] = VPUIP.SubView {{.+}} [0, 0, 0, 0] [1, 16, 1, 1]
    // CHECK: [[ZERO_POINT_0:%.+]] = VPUIP.SubView {{.+}} [0, 0, 0, 0] [1, 16, 1, 1]
    // CHECK: [[OUTPUT_0:%.+]] = VPUIP.SubView {{.+}} [0, 0, 0, 0] [1, 16, 1, 1]
    // CHECK: [[ACT_OUT_1:%.+]] = VPUIP.SubView {{.+}} [0, 16, 0, 0] [1, 16, 1, 1]
    // CHECK: [[SCALE_1:%.+]] = VPUIP.SubView {{.+}} [0, 16, 0, 0] [1, 16, 1, 1]
    // CHECK: [[ZERO_POINT_1:%.+]] = VPUIP.SubView {{.+}} [0, 16, 0, 0] [1, 16, 1, 1]
    // CHECK: [[OUTPUT_1:%.+]] = VPUIP.SubView {{.+}} [0, 16, 0, 0] [1, 16, 1, 1]
    // CHECK: [[GQC:%.+]]:2 = VPUIP.SW.Kernel
    // CHECK-SAME: @VPU.SW::@builtin_GroupQuantCorrection
    // CHECK: VPUIP.SW.Kernel.run
    // CHECK: VPUIP.SW.Kernel.run
    // CHECK: VPUIP.ConcatView inputs([[GQC]]#0, [[GQC]]#1
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_GroupQuantCorrection(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf32, @CMX_NN>, memref<*xui2, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "group_quant_correction.cpp", VPU.kernel_entry = "group_quant_correction", VPU.kernel_name = "group_quant_correction", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileGroupQuantCorrectionUnevenChannels
func.func @TileGroupQuantCorrectionUnevenChannels(%actOut: memref<4x168x1x1xf16>, %actIn: memref<4x1x1x64xf16>, %scale: memref<4x168x1x1xf32>, %zeroPoint: memref<4x168x1x1xui2>) -> !VPUIP.DistributedBuffer<1x168x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}> {
    %actOutBuf = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<4x168x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>
    %actOutCmx = VPUIP.Copy inputs(%actOut : memref<4x168x1x1xf16>) outputs(%actOutBuf : !VPUIP.DistributedBuffer<4x168x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>) -> !VPUIP.DistributedBuffer<4x168x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>
    %actInBuf = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<4x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 3 : i64}>
    %actInCmx = VPUIP.Copy inputs(%actIn : memref<4x1x1x64xf16>) outputs(%actInBuf : !VPUIP.DistributedBuffer<4x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 3 : i64}>) -> !VPUIP.DistributedBuffer<4x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 3 : i64}>
    %scaleBuf = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<4x168x1x1xf32, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>
    %scaleCmx = VPUIP.Copy inputs(%scale : memref<4x168x1x1xf32>) outputs(%scaleBuf : !VPUIP.DistributedBuffer<4x168x1x1xf32, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>) -> !VPUIP.DistributedBuffer<4x168x1x1xf32, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>
    %zeroPointBuf = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<4x168x1x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>
    %zeroPointCmx = VPUIP.Copy inputs(%zeroPoint : memref<4x168x1x1xui2>) outputs(%zeroPointBuf : !VPUIP.DistributedBuffer<4x168x1x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>) -> !VPUIP.DistributedBuffer<4x168x1x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>
    %output = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x168x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>
    %result = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_GroupQuantCorrection
        inputs(%actOutCmx as %arg0: !VPUIP.DistributedBuffer<4x168x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>,
               %actInCmx as %arg1: !VPUIP.DistributedBuffer<4x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 3 : i64}>,
             %scaleCmx as %arg2: !VPUIP.DistributedBuffer<4x168x1x1xf32, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>,
             %zeroPointCmx as %arg3: !VPUIP.DistributedBuffer<4x168x1x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>)
         outputs(%output as %arg4: !VPUIP.DistributedBuffer<1x168x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>) on tile 0
         -> !VPUIP.DistributedBuffer<1x168x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}> {
         VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 47]]}(%arg0, %arg1, %arg2, %arg3, %arg4) : !VPUIP.DistributedBuffer<4x168x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>, !VPUIP.DistributedBuffer<4x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 3 : i64}>, !VPUIP.DistributedBuffer<4x168x1x1xf32, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>, !VPUIP.DistributedBuffer<4x168x1x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>, !VPUIP.DistributedBuffer<1x168x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>
    }
    return %result : !VPUIP.DistributedBuffer<1x168x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1]}>

    // CHECK: [[ACT_OUT:%.+]] = VPUIP.Copy
    // CHECK: [[ACT_OUT_1:%.+]] = VPUIP.SubView [[ACT_OUT]] [0, 96, 0, 0] [4, 72, 1, 1] {{.*}}explicit_output_shapes = {{.*}}4, 32, 1, 1{{.*}}4, 8, 1, 1
    // CHECK: [[ACT_OUT_0:%.+]] = VPUIP.SubView [[ACT_OUT]] [0, 0, 0, 0] [4, 96, 1, 1]
    // CHECK: [[ACT_IN:%.+]] = VPUIP.Copy
    // CHECK: [[SCALE:%.+]] = VPUIP.Copy
    // CHECK: [[SCALE_1:%.+]] = VPUIP.SubView [[SCALE]] [0, 96, 0, 0] [4, 72, 1, 1]
    // CHECK: [[SCALE_0:%.+]] = VPUIP.SubView [[SCALE]] [0, 0, 0, 0] [4, 96, 1, 1]
    // CHECK: [[ZP:%.+]] = VPUIP.Copy
    // CHECK-NOT: VPUIP.Copy
    // CHECK: [[ZP_1:%.+]] = VPUIP.SubView [[ZP]] [0, 96, 0, 0] [4, 72, 1, 1]
    // CHECK: [[ZP_0:%.+]] = VPUIP.SubView [[ZP]] [0, 0, 0, 0] [4, 96, 1, 1]
    // CHECK: [[OUTPUT:%.+]] = VPURT.AllocDistributed
    // CHECK: [[OUTPUT_1:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 96, 0, 0] [1, 72, 1, 1]
    // CHECK: [[OUTPUT_0:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 0, 0] [1, 96, 1, 1]
    // CHECK-NOT: VPUIP.Copy
    // CHECK: [[GQC:%.+]]:2 = VPUIP.SW.Kernel
    // CHECK-SAME: @VPU.SW::@builtin_GroupQuantCorrection inputs([[ACT_OUT_0]] as
    // CHECK-SAME: [[ACT_IN]] as
    // CHECK-SAME: [[SCALE_0]] as
    // CHECK-SAME: [[ZP_0]] as
    // CHECK-SAME: [[ACT_OUT_1]] as
    // CHECK-SAME: [[ACT_IN]] as
    // CHECK-SAME: [[SCALE_1]] as
    // CHECK-SAME: [[ZP_1]] as
    // CHECK-SAME: outputs([[OUTPUT_0]] as
    // CHECK-SAME: [[OUTPUT_1]] as
    // CHECK: VPUIP.SW.Kernel.run
    // CHECK: VPUIP.SW.Kernel.run
    // CHECK-NOT: VPUIP.Copy
    // CHECK: VPUIP.ConcatView inputs([[GQC]]#0, [[GQC]]#1
}

// -----

// CHECK-LABEL: @TileGather

#CHW = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#NC = affine_map<(d0, d1) -> (d0, d1)>

module @VPU.SW {
  func.func nested @builtin_Gather(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i64, i64, i64) attributes {VPU.kernel_code = "gather.cpp", VPU.kernel_entry = "gather"}
  func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

func.func @TileGather(%arg0: memref<387072x1xf16>, %arg1: memref<1x96768xsi32>)
        -> memref<1x96768x1xf16> {
    %0 = memref.alloc() : memref<387072x1xf16, [@CMX_NN, 0]>
    %1 = VPUIP.Copy inputs(%arg0 : memref<387072x1xf16>) outputs(%0 : memref<387072x1xf16, [@CMX_NN, 0]>) -> memref<387072x1xf16, [@CMX_NN, 0]>
    %2 = memref.alloc() : memref<1x96768xsi32, [@CMX_NN, 0]>
    %3 = VPUIP.Copy inputs(%arg1 : memref<1x96768xsi32>) outputs(%2 : memref<1x96768xsi32, [@CMX_NN, 0]>) -> memref<1x96768xsi32, [@CMX_NN, 0]>
    %4 = memref.alloc() : memref<1x96768x1xf16, [@CMX_NN, 0]>
    %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Gather inputs(%1 as %arg2: memref<387072x1xf16, [@CMX_NN, 0]>, %3 as %arg3: memref<1x96768xsi32, [@CMX_NN, 0]>) outputs(%4 as %arg4: memref<1x96768x1xf16, [@CMX_NN, 0]>) on tile 0 -> memref<1x96768x1xf16, [@CMX_NN, 0]>{
      VPUIP.SW.Kernel.run {attrs = [1, 0, 2]}(%arg2, %arg3, %arg4) : memref<387072x1xf16, [@CMX_NN, 0]>, memref<1x96768xsi32, [@CMX_NN, 0]>, memref<1x96768x1xf16, [@CMX_NN, 0]>
    }
    %5 = memref.alloc() : memref<1x96768x1xf16>
    %6 = VPUIP.Copy inputs(%results : memref<1x96768x1xf16, [@CMX_NN, 0]>) outputs(%5 : memref<1x96768x1xf16>) -> memref<1x96768x1xf16>
    return %6: memref<1x96768x1xf16>

    // CHECK:    [[ALLOC0:%.+]] = memref.alloc() : memref<387072x1xf16, [@CMX_NN, 0]>
    // CHECK:    [[COPY0:%.+]] = VPUIP.Copy inputs({{[^:]+}} : memref<387072x1xf16>) outputs([[ALLOC0]] : memref<387072x1xf16, [@CMX_NN, 0]>) -> memref<387072x1xf16, [@CMX_NN, 0]>
    // CHECK:    [[ALLOC1:%.+]] = memref.alloc() : memref<1x96768xsi32, [@CMX_NN, 0]>
    // CHECK:    [[COPY1:%.+]] = VPUIP.Copy inputs({{[^:]+}} : memref<1x96768xsi32>) outputs([[ALLOC1]] : memref<1x96768xsi32, [@CMX_NN, 0]>) -> memref<1x96768xsi32, [@CMX_NN, 0]>
    // CHECK:    [[ALLOC2:%.+]] = memref.alloc() : memref<1x96768x1xf16, [@CMX_NN, 0]>

    // CHECK:    [[SUBVIEW0:%.+]] = VPUIP.SubView [[COPY1]] [0, 0] [1, 48384] : memref<1x96768xsi32, [@CMX_NN, 0]> to memref<1x48384xsi32, {order = #NC, strides = [96768, 1]}, [@CMX_NN, 0]>
    // CHECK:    [[SUBVIEW1:%.+]] = VPUIP.SubView [[ALLOC2]] [0, 0, 0] [1, 48384, 1] : memref<1x96768x1xf16, [@CMX_NN, 0]> to memref<1x48384x1xf16, {order = #CHW, strides = [96768, 1, 1]}, [@CMX_NN, 0]>
    // CHECK:    [[SUBVIEW2:%.+]] = VPUIP.SubView [[COPY1]] [0, 48384] [1, 48384] : memref<1x96768xsi32, [@CMX_NN, 0]> to memref<1x48384xsi32, {order = #NC, strides = [96768, 1]}, [@CMX_NN, 0]>
    // CHECK:    [[SUBVIEW3:%.+]] = VPUIP.SubView [[ALLOC2]] [0, 48384, 0] [1, 48384, 1] : memref<1x96768x1xf16, [@CMX_NN, 0]> to memref<1x48384x1xf16, {order = #CHW, strides = [96768, 1, 1]}, [@CMX_NN, 0]>

    // CHECK:    [[GATHER:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_Gather
    // CHECK-SAME:  inputs([[COPY0]] as {{[^:]+}}:  memref<387072x1xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:  [[SUBVIEW0]] as {{[^:]+}}: memref<1x48384xsi32, {order = #NC, strides = [96768, 1]}, [@CMX_NN, 0]>,
    // CHECK-SAME:  [[COPY0]] as {{[^:]+}}:  memref<387072x1xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:  [[SUBVIEW2]] as {{[^:]+}}: memref<1x48384xsi32, {order = #NC, strides = [96768, 1]}, [@CMX_NN, 0]>)
    // CHECK-SAME:  outputs([[SUBVIEW1]] as {{[^:]+}}: memref<1x48384x1xf16, {order = #CHW, strides = [96768, 1, 1]}, [@CMX_NN, 0]>,
    // CHECK-SAME:  memref<1x48384x1xf16, {order = #CHW, strides = [96768, 1, 1]}, [@CMX_NN, 0]>) on tile 0 ->
    // CHECK-SAME:  (memref<1x48384x1xf16, {order = #CHW, strides = [96768, 1, 1]}, [@CMX_NN, 0]>, memref<1x48384x1xf16, {order = #CHW, strides = [96768, 1, 1]}, [@CMX_NN, 0]>){
    // CHECK:      VPUIP.SW.Kernel.run {attrs = [1, 0, 2]}({{[^:]+}}, {{[^:]+}}, {{[^:]+}}) : memref<387072x1xf16, [@CMX_NN, 0]>, memref<1x48384xsi32, {order = #NC, strides = [96768, 1]}, [@CMX_NN, 0]>,
    // CHECK-SAME:  memref<1x48384x1xf16, {order = #CHW, strides = [96768, 1, 1]}, [@CMX_NN, 0]>
    // CHECK:      VPUIP.SW.Kernel.run {attrs = [1, 0, 2]}({{[^:]+}}, {{[^:]+}}, {{[^:]+}}) : memref<387072x1xf16, [@CMX_NN, 0]>, memref<1x48384xsi32, {order = #NC, strides = [96768, 1]}, [@CMX_NN, 0]>,
    // CHECK-SAME:  memref<1x48384x1xf16, {order = #CHW, strides = [96768, 1, 1]}, [@CMX_NN, 0]>
    // CHECK:    }

    // CHECK:    [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[GATHER]]#0, [[GATHER]]#1 : memref<1x48384x1xf16, {order = #CHW, strides = [96768, 1, 1]}, [@CMX_NN, 0]>,
    // CHECK-SAME:  memref<1x48384x1xf16, {order = #CHW, strides = [96768, 1, 1]}, [@CMX_NN, 0]>)  outputs([[ALLOC2]] : memref<1x96768x1xf16, [@CMX_NN, 0]>) -> memref<1x96768x1xf16, [@CMX_NN, 0]>
    // CHECK:    [[ALLOC3:%.+]] = memref.alloc() : memref<1x96768x1xf16>
    // CHECK:    [[COPY03:%.+]] = VPUIP.Copy inputs([[CONCAT]] : memref<1x96768x1xf16, [@CMX_NN, 0]>) outputs([[ALLOC3]] : memref<1x96768x1xf16>) -> memref<1x96768x1xf16>

    // CHECK:    return [[COPY03]] : memref<1x96768x1xf16>

}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MVN(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i1, i1, f64) attributes {VPU.kernel_code = "mvn1.cpp", VPU.kernel_entry = "mvn1"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileSegmentedShaveWithProperCAlignment
// CHECK-SAME: ([[ARG_0:%[^:]+]]: memref<1x64x64x32xf16>)
func.func @TileSegmentedShaveWithProperCAlignment(%arg0: memref<1x64x64x32xf16>) -> memref<1x64x64x32xf16> {
    %0 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x64x64x32xf16>)
        outputs(%0 : !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)  ->  !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>

    %3 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    %4 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN
                inputs(%1 as %arg1: !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)
                outputs(%3 as %arg2: !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>) on tile 0
                -> !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>{
        VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}(%arg1, %arg2) : !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>, !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
      }


    %5 = memref.alloc() : memref<1x64x64x32xf16>
    %6 = VPUIP.Copy
        inputs(%4 : !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)
        outputs(%5 : memref<1x64x64x32xf16>)  ->  memref<1x64x64x32xf16>

    return %6: memref<1x64x64x32xf16>

    // CHECK:    [[INPUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[COPY0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[ARG_0]] : memref<1x64x64x32xf16>)
    // CHECK-SAME:     outputs([[INPUT_CMX]] : !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)  ->  !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[SUBVIEW0:%.+]] = VPUIP.SubView [[COPY0]] [0, 32, 0, 0] [1, 32, 64, 32] : !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[SUBVIEW1:%.+]] = VPUIP.SubView [[COPY0]] [0, 0, 0, 0] [1, 32, 64, 32] : !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[OUTPUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[SUBVIEW2:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [0, 32, 0, 0] [1, 32, 64, 32] : !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[SUBVIEW3:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [0, 0, 0, 0] [1, 32, 64, 32] : !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[MVN:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN
    // CHECK-SAME:              inputs([[SUBVIEW1]] as [[IN_0:[^:]+]]: !VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN,
    // CHECK-SAME:                     [[SUBVIEW0]] as [[IN_1:[^:]+]]: !VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN,
    // CHECK-SAME:              outputs([[SUBVIEW3]] as [[OUT_0:[^:]+]]: !VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN,
    // CHECK-SAME:                      [[SUBVIEW2]] as [[OUT_1:[^:]+]]: !VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN,
    // CHECK-SAME:              -> (!VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>,
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>){
    // CHECK:                 VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}([[IN_0]], [[OUT_0]])
    // CHECK:                 VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}([[IN_1]], [[OUT_1]])
    // CHECK:               }
    // CHECK:    [[CONCAT:%.+]]  = VPUIP.ConcatView inputs([[MVN]]#0, [[MVN]]#1 : !VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>, !VPUIP.DistributedBuffer<1x32x64x32xf16, {order = #NCHW, strides = [131072, 2048, 32, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>) outputs([[OUTPUT_CMX]] : !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>) -> !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[OUTPUT_DDR:%.+]] = memref.alloc() : memref<1x64x64x32xf16>
    // CHECK:    [[COPY1:%.+]] = VPUIP.Copy inputs([[CONCAT]] : !VPUIP.DistributedBuffer<1x64x64x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)
    // CHECK-SAME:                          outputs([[OUTPUT_DDR]] : memref<1x64x64x32xf16>) -> memref<1x64x64x32xf16>
    // CHECK:    return [[COPY1]] : memref<1x64x64x32xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MVN(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i1, i1, f64) attributes {VPU.kernel_code = "mvn1.cpp", VPU.kernel_entry = "mvn1"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileDuplicatedShaveWithCAlignment
// CHECK-SAME: ([[ARG_0:%[^:]+]]: memref<1x32x64x32xf16>)
func.func @TileDuplicatedShaveWithCAlignment(%arg0: memref<1x32x64x32xf16>) -> memref<1x32x64x32xf16> {
    %0 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x32x64x32xf16>)
        outputs(%0 : !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)  -> !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>

    %3 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    %4 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN
                inputs(%1 as %arg1: !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)
                outputs(%3 as %arg2: !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>) on tile 0
                -> !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>{
        VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}(%arg1, %arg2) : !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>, !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
      }

    %5 = memref.alloc() : memref<1x32x64x32xf16>
    %6 = VPUIP.Copy
        inputs(%4 : !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)
        outputs(%5 : memref<1x32x64x32xf16>)  ->  memref<1x32x64x32xf16>

    return %6: memref<1x32x64x32xf16>

    // CHECK:    [[INPUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[COPY0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[ARG_0]] : memref<1x32x64x32xf16>)
    // CHECK-SAME:     outputs([[INPUT_CMX]] : !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)  ->  !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[SUBVIEW0:%.+]] = VPUIP.SubView [[COPY0]] [0, 16, 0, 0] [1, 16, 64, 32] : !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x16x64x32xf16, {order = #NCHW, strides = [65536, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[SUBVIEW1:%.+]] = VPUIP.SubView [[COPY0]] [0, 0, 0, 0] [1, 16, 64, 32] : !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x16x64x32xf16, {order = #NCHW, strides = [65536, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[OUTPUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[SUBVIEW2:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [0, 16, 0, 0] [1, 16, 64, 32] : !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x16x64x32xf16, {order = #NCHW, strides = [65536, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[SUBVIEW3:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [0, 0, 0, 0] [1, 16, 64, 32] : !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x16x64x32xf16, {order = #NCHW, strides = [65536, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[MVN:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN
    // CHECK-SAME:                    inputs([[SUBVIEW1]] as [[INN_0:[^:]+]]: !VPUIP.DistributedBuffer<1x16x64x32xf16,
    // CHECK-SAME:                           [[SUBVIEW0]] as [[INN_1:[^:]+]]: !VPUIP.DistributedBuffer<1x16x64x32xf16,
    // CHECK-SAME:                   outputs([[SUBVIEW3]] as [[OUT_0:[^:]+]]: !VPUIP.DistributedBuffer<1x16x64x32xf16,
    // CHECK-SAME:                           [[SUBVIEW2]] as [[OUT_1:[^:]+]]: !VPUIP.DistributedBuffer<1x16x64x32xf16,
    // CHECK-SAME:                   -> (!VPUIP.DistributedBuffer<1x16x64x32xf16, {order = #NCHW, strides = [65536, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>,
    // CHECK-SAME:                   !VPUIP.DistributedBuffer<1x16x64x32xf16, {order = #NCHW, strides = [65536, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>){
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}([[INN_0]], [[OUT_0]])
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}([[INN_1]], [[OUT_1]])
    // CHECK:               }
    // CHECK:    [[CONCAT:%.+]]  = VPUIP.ConcatView inputs([[MVN]]#0, [[MVN]]#1 : !VPUIP.DistributedBuffer<1x16x64x32xf16, {order = #NCHW, strides = [65536, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>, !VPUIP.DistributedBuffer<1x16x64x32xf16, {order = #NCHW, strides = [65536, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>) outputs([[OUTPUT_CMX]] : !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>) -> !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[OUTPUT_DDR:%.+]] = memref.alloc() : memref<1x32x64x32xf16>
    // CHECK:    [[COPY1:%.+]] = VPUIP.Copy inputs([[CONCAT]] : !VPUIP.DistributedBuffer<1x32x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)
    // CHECK-SAME:                outputs([[OUTPUT_DDR]] : memref<1x32x64x32xf16>) -> memref<1x32x64x32xf16>
    // CHECK:    return [[COPY1]] : memref<1x32x64x32xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MVN(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i1, i1, f64) attributes {VPU.kernel_code = "mvn1.cpp", VPU.kernel_entry = "mvn1"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileDuplicatedShaveWithProperCAlignment
// CHECK-SAME: ([[ARG_0:%[^:]+]]: memref<1x16x64x32xf16>)
func.func @TileDuplicatedShaveWithProperCAlignment(%arg0: memref<1x16x64x32xf16>) -> memref<1x16x64x32xf16> {
    %0 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x16x64x32xf16>)
        outputs(%0 : !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)  ->  !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>

    %3 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    %4 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN
                inputs(%1 as %arg1: !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)
                outputs(%3 as %arg2: !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>) on tile 0
                -> !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>{
        VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}(%arg1, %arg2) : !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>, !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
      }


    %5 = memref.alloc() : memref<1x16x64x32xf16>
    %6 = VPUIP.Copy
        inputs(%4 : !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)
        outputs(%5 : memref<1x16x64x32xf16>)  ->  memref<1x16x64x32xf16>

    return %6: memref<1x16x64x32xf16>

    // CHECK:    [[INPUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[COPY0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[ARG_0]] : memref<1x16x64x32xf16>)
    // CHECK-SAME:     outputs([[INPUT_CMX]] : !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)  ->  !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[SUBVIEW0:%.+]] = VPUIP.SubView [[COPY0]] [0, 8, 0, 0] [1, 8, 64, 32] : !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x8x64x32xf16, {order = #NCHW, strides = [32768, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[SUBVIEW1:%.+]] = VPUIP.SubView [[COPY0]] [0, 0, 0, 0] [1, 8, 64, 32] : !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x8x64x32xf16, {order = #NCHW, strides = [32768, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[OUTPUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[SUBVIEW2:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [0, 8, 0, 0] [1, 8, 64, 32] : !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x8x64x32xf16, {order = #NCHW, strides = [32768, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[SUBVIEW3:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [0, 0, 0, 0] [1, 8, 64, 32] : !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}> to !VPUIP.DistributedBuffer<1x8x64x32xf16, {order = #NCHW, strides = [32768, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>
    // CHECK:    [[MVN:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN
    // CHECK-SAME:                     inputs([[SUBVIEW1]] as  [[INN_0:[^:]+]]: !VPUIP.DistributedBuffer<1x8x64x32xf16,
    // CHECK-SAME:                            [[SUBVIEW0]] as  [[INN_1:[^:]+]]: !VPUIP.DistributedBuffer<1x8x64x32xf16,
    // CHECK-SAME:                     outputs([[SUBVIEW3]] as [[OUT_0:[^:]+]]: !VPUIP.DistributedBuffer<1x8x64x32xf16,
    // CHECK-SAME:                             [[SUBVIEW2]] as [[OUT_1:[^:]+]]: !VPUIP.DistributedBuffer<1x8x64x32xf16,
    // CHECK-SAME:                      -> (!VPUIP.DistributedBuffer<1x8x64x32xf16, {order = #NCHW, strides = [32768, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>,
    // CHECK-SAME:                      !VPUIP.DistributedBuffer<1x8x64x32xf16, {order = #NCHW, strides = [32768, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>){
    // CHECK:                 VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}([[INN_0]], [[OUT_0]])
    // CHECK:                 VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}([[INN_1]], [[OUT_1]])
    // CHECK:               }
    // CHECK:    [[CONCAT:%.+]]  = VPUIP.ConcatView inputs([[MVN]]#0, [[MVN]]#1 : !VPUIP.DistributedBuffer<1x8x64x32xf16, {order = #NCHW, strides = [32768, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>, !VPUIP.DistributedBuffer<1x8x64x32xf16, {order = #NCHW, strides = [32768, 2048, 32, 1]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 8, 1, 1]}>) outputs([[OUTPUT_CMX]] : !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>) -> !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>
    // CHECK:    [[OUTPUT_DDR:%.+]] = memref.alloc() : memref<1x16x64x32xf16>
    // CHECK:    [[COPY1:%.+]] = VPUIP.Copy inputs([[CONCAT]] : !VPUIP.DistributedBuffer<1x16x64x32xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, alignment = [1, 16, 1, 1]}>)
    // CHECK-SAME:                  outputs([[OUTPUT_DDR]] : memref<1x16x64x32xf16>) -> memref<1x16x64x32xf16>
    // CHECK:    return [[COPY1]] : memref<1x16x64x32xf16>
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_DepthToSpace(memref<*xui8, [@CMX_NN, 0]>, memref<*xui8, [@CMX_NN, 0]>, i64, i64, i64, i64) attributes {VPU.kernel_code = "depth_to_space.cpp", VPU.kernel_entry = "depth_to_space", VPU.kernel_name = "depth_to_space", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK: @TileOutPaddedDepthToSpace
// CHECK-SAME:    ([[INPUT:%.+]]: memref<1x12x17x41xui8, {order = #NHWC}, [@CMX_NN, 0]>)
func.func @TileOutPaddedDepthToSpace(%input: memref<1x12x17x41xui8, {order = #NHWC}, [@CMX_NN, 0]>) -> memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]> {
    %output = memref.alloc() : memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]>

    %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>}
           @VPU.SW::@builtin_DepthToSpace
              inputs(%input as %arg2: memref<1x12x17x41xui8, {order = #NHWC}, [@CMX_NN, 0]>)
              outputs(%output as %arg3: memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]>) on tile 0 -> memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]>{
       VPUIP.SW.Kernel.run {attrs = [2, 1, 0, 13]}(%arg2, %arg3) : memref<1x12x17x41xui8, {order = #NHWC}, [@CMX_NN, 0]>, memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]>
    }

    return %results: memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]>

    // CHECK:  [[OUTPUT:%.+]] = memref.alloc() : memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]>

    // CHECK:  [[IN_SUBVIEW_0:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 0] [1, 12, 9, 41] : memref<1x12x17x41xui8, {order = #NHWC}, [@CMX_NN, 0]> to memref<1x12x9x41xui8, {order = #NHWC, strides = [8364, 1, 492, 12]}, [@CMX_NN, 0]>
    // CHECK:  [[OUT_SUBVIEW_0:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 0, 0] [1, 16, 18, 82] : memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]> to memref<1x16x18x82xui8, {order = #NHWC, strides = [44608, 1, 1312, 16]}, [@CMX_NN, 0]>

    // CHECK:  [[IN_SUBVIEW_1:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 9, 0] [1, 12, 8, 41] : memref<1x12x17x41xui8, {order = #NHWC}, [@CMX_NN, 0]> to memref<1x12x8x41xui8, {order = #NHWC, strides = [8364, 1, 492, 12]}, [@CMX_NN, 0]>
    // CHECK:  [[OUT_SUBVIEW_1:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 18, 0] [1, 16, 16, 82] : memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]> to memref<1x16x16x82xui8, {order = #NHWC, strides = [44608, 1, 1312, 16]}, [@CMX_NN, 0]>

    // CHECK:  [[D2S:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_DepthToSpace
    // CHECK:                    inputs([[IN_SUBVIEW_0]] as [[IN_0:[^:]+]]: memref<1x12x9x41xui8, {order = #NHWC, strides = [8364, 1, 492, 12]}, [@CMX_NN, 0]>,
    // CHECK:                           [[IN_SUBVIEW_1]] as [[IN_1:[^:]+]]: memref<1x12x8x41xui8, {order = #NHWC, strides = [8364, 1, 492, 12]}, [@CMX_NN, 0]>)
    // CHECK:                    outputs([[OUT_SUBVIEW_0]] as [[OUT_0:[^:]+]]: memref<1x16x18x82xui8, {order = #NHWC, strides = [44608, 1, 1312, 16]}, [@CMX_NN, 0]>,
    // CHECK:                            [[OUT_SUBVIEW_1]] as [[OUT_1:[^:]+]]: memref<1x16x16x82xui8, {order = #NHWC, strides = [44608, 1, 1312, 16]}, [@CMX_NN, 0]>) on tile 0
    // CHECK:                    -> (memref<1x16x18x82xui8, {order = #NHWC, strides = [44608, 1, 1312, 16]}, [@CMX_NN, 0]>,
    // CHECK:                        memref<1x16x16x82xui8, {order = #NHWC, strides = [44608, 1, 1312, 16]}, [@CMX_NN, 0]>){
    // CHECK:                     VPUIP.SW.Kernel.run {attrs = [2, 1, 0, 13]}([[IN_0]], [[OUT_0]]) :
    // CHECK:                     VPUIP.SW.Kernel.run {attrs = [2, 1, 0, 13]}([[IN_1]], [[OUT_1]]) :
    // CHECK:                 }

    // CHECK:  [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:                     inputs([[D2S]]#0, [[D2S]]#1 : memref<1x16x18x82xui8, {order = #NHWC, strides = [44608, 1, 1312, 16]}, [@CMX_NN, 0]>,
    // CHECK:                                                   memref<1x16x16x82xui8, {order = #NHWC, strides = [44608, 1, 1312, 16]}, [@CMX_NN, 0]>)
    // CHECK:                     outputs([[OUTPUT]] : memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]>) -> memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]>
    // CHECK:  return [[CONCAT]] : memref<1x16x34x82xui8, {order = #NHWC}, [@CMX_NN, 0]>
}

// -----

config.Resources 6 of @NCE at 1.300000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

module @VPU.SW {
  func.func nested @builtin_MVN(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i1, i1, f64) attributes {VPU.kernel_code = "mvn1.cpp", VPU.kernel_entry = "mvn1"}
  func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileUnevenClusterMVNWithAlignment
// CHECK-SAME: ([[ARG_0:%[^:]+]]: memref<1x128x16x1xf16>)
func.func @TileUnevenClusterMVNWithAlignment(%arg0: memref<1x128x16x1xf16>)
        -> memref<1x128x16x1xf16> {
    %0 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x128x16x1xf16>)
        outputs(%0 : !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>)  ->  !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    %3 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    %4 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN
                inputs(%1 as %arg1: !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>)
                outputs(%3 as %arg2: !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>) on tile 0
                -> !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>{
        VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}(%arg1, %arg2) : !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>, !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
      }
    %5 = memref.alloc() : memref<1x128x16x1xf16>
    %6 = VPUIP.Copy
        inputs(%4 : !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>)
        outputs(%5 : memref<1x128x16x1xf16>)  ->  memref<1x128x16x1xf16>
    return %6: memref<1x128x16x1xf16>
    // CHECK:    [[ALLOC_INPUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    // CHECK:    [[COPY_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[ARG_0]] : memref<1x128x16x1xf16>)
    // CHECK-SAME:     outputs([[ALLOC_INPUT]] : !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>)  ->  !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    // CHECK:    [[SUBVIEW_0:%.+]] = VPUIP.SubView [[COPY_0]] [0, 48, 0, 0] [1, 80, 16, 1]
    // CHECK-SAME{LITERAL}:                       {explicit_output_offsets = [[0, 0, 0, 0], [0, 24, 0, 0], [0, 48, 0, 0], [0, 56, 0, 0], [0, 64, 0, 0], [0, 72, 0, 0]], explicit_output_shapes = [[1, 24, 16, 1], [1, 24, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1]]} :
    // CHECK-SAME:                   !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    // CHECK-SAME:                   to !VPUIP.DistributedBuffer<1x80x16x1xf16, {order = #NCHW, strides = [2048, 16, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 24, 16, 1], [1, 24, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 24, 0, 0], [0, 48, 0, 0], [0, 56, 0, 0], [0, 64, 0, 0], [0, 72, 0, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 24, 16, 1], [1, 24, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 24, 0, 0], [0, 48, 0, 0], [0, 56, 0, 0], [0, 64, 0, 0], [0, 72, 0, 0]]
    // CHECK:    [[SUBVIEW_1:%.+]] = VPUIP.SubView [[COPY_0]] [0, 0, 0, 0] [1, 48, 16, 1]
    // CHECK-SAME:                     !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    // CHECK-SAME:                     to !VPUIP.DistributedBuffer<1x48x16x1xf16, {order = #NCHW, strides = [2048, 16, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, uniform_distributed_segments}>
    // CHECK:    [[ALLOC_OUTPUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    // CHECK:    [[SUBVIEW_2:%.+]] = VPUIP.SubView [[ALLOC_OUTPUT]] [0, 48, 0, 0] [1, 80, 16, 1]
    // CHECK-SAME{LITERAL}:                       {explicit_output_offsets = [[0, 0, 0, 0], [0, 24, 0, 0], [0, 48, 0, 0], [0, 56, 0, 0], [0, 64, 0, 0], [0, 72, 0, 0]], explicit_output_shapes = [[1, 24, 16, 1], [1, 24, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1]]} :
    // CHECK-SAME:                    !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    // CHECK-SAME:                    to !VPUIP.DistributedBuffer<1x80x16x1xf16, {order = #NCHW, strides = [2048, 16, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 24, 16, 1], [1, 24, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 24, 0, 0], [0, 48, 0, 0], [0, 56, 0, 0], [0, 64, 0, 0], [0, 72, 0, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 24, 16, 1], [1, 24, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 24, 0, 0], [0, 48, 0, 0], [0, 56, 0, 0], [0, 64, 0, 0], [0, 72, 0, 0]]
    // CHECK:    [[SUBVIEW_3:%.+]] = VPUIP.SubView [[ALLOC_OUTPUT]] [0, 0, 0, 0] [1, 48, 16, 1]
    // CHECK-SAME:                    !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    // CHECK-SAME:                     to !VPUIP.DistributedBuffer<1x48x16x1xf16, {order = #NCHW, strides = [2048, 16, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, uniform_distributed_segments}>
    // CHECK:    [[CLUSTER_MVN:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN
    // CHECK-SAME:                          inputs([[SUBVIEW_1]] as  [[INN_0:[^:]+]]: !VPUIP.DistributedBuffer<1x48x16x1xf16,
    // CHECK-SAME:                                 [[SUBVIEW_0]] as  [[INN_1:[^:]+]]: !VPUIP.DistributedBuffer<1x80x16x1xf16,
    // CHECK-SAME:                          outputs([[SUBVIEW_3]] as [[OUT_0:[^:]+]]: !VPUIP.DistributedBuffer<1x48x16x1xf16,
    // CHECK-SAME:                                  [[SUBVIEW_2]] as [[OUT_1:[^:]+]]: !VPUIP.DistributedBuffer<1x80x16x1xf16,
    // CHECK-SAME:                    -> (!VPUIP.DistributedBuffer<1x48x16x1xf16, {order = #NCHW, strides = [2048, 16, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, uniform_distributed_segments}>
    // CHECK-SAME{LITERAL}:               !VPUIP.DistributedBuffer<1x80x16x1xf16, {order = #NCHW, strides = [2048, 16, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 24, 16, 1], [1, 24, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 24, 0, 0], [0, 48, 0, 0], [0, 56, 0, 0], [0, 64, 0, 0], [0, 72, 0, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 24, 16, 1], [1, 24, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1], [1, 8, 16, 1]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 24, 0, 0], [0, 48, 0, 0], [0, 56, 0, 0], [0, 64, 0, 0], [0, 72, 0, 0]]
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}([[INN_0]], [[OUT_0]])
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [false, true, 6.0892105102539063E-4]}([[INN_1]], [[OUT_1]])
    // CHECK:               }
    // CHECK:    [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[CLUSTER_MVN]]#0, [[CLUSTER_MVN]]#1 :
    // CHECK-SAME:    outputs([[ALLOC_OUTPUT]] : !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>) -> !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    // CHECK:    [[ALLOC_DDR:%.+]] = memref.alloc() : memref<1x128x16x1xf16>
    // CHECK:    [[COPY_1:%.+]] = VPUIP.Copy inputs([[CONCAT]] : !VPUIP.DistributedBuffer<1x128x16x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>) outputs([[ALLOC_DDR]] : memref<1x128x16x1xf16>) -> memref<1x128x16x1xf16>
    // CHECK:    return [[COPY_1]] : memref<1x128x16x1xf16>

}

// -----

config.Resources 4 of @NCE at 1.300000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

module @VPU.SW  {
    func.func nested @builtin_TanhOp(memref<*xf16>, memref<*xf16>, i64) attributes {VPU.kernel_code = "activation_tanh.cpp", VPU.kernel_entry = "activation_tanh"}
}

func.func @TileClusterTanHWithDifferentDims(%arg0: memref<1x16x64x128xf16>)
        -> memref<1x16x64x128xf16> {
    %0 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x16x64x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x16x64x128xf16>)
        outputs(%0 : !VPUIP.DistributedBuffer<1x16x64x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>) -> !VPUIP.DistributedBuffer<1x16x64x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    %3 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x16x64x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
    %4 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_TanhOp
                inputs(%1 as %arg1: !VPUIP.DistributedBuffer<1x16x64x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>)
                outputs(%3 as %arg2: !VPUIP.DistributedBuffer<1x16x64x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>) on tile 0
                -> !VPUIP.DistributedBuffer<1x16x64x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>{
               VPUIP.SW.Kernel.run(%arg1, %arg2) : !VPUIP.DistributedBuffer<1x16x64x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>, !VPUIP.DistributedBuffer<1x16x64x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>
          }

    %5 = memref.alloc() : memref<1x16x64x128xf16>
    %6 = VPUIP.Copy
        inputs(%4 : !VPUIP.DistributedBuffer<1x16x64x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments}>)
        outputs(%5 : memref<1x16x64x128xf16>)  ->  memref<1x16x64x128xf16>
    return %6: memref<1x16x64x128xf16>

}

// -----

config.Resources 4 of @NCE at 1.300000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!Distributed = !VPUIP.DistributedBuffer<
    4x10x5x17xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 4, 1],
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[4, 10, 2, 17], [4, 10, 1, 17], [4, 10, 1, 17], [4, 10, 1, 17]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]],
    memory_shapes = [[4, 10, 2, 17], [4, 10, 1, 17], [4, 10, 1, 17], [4, 10, 1, 17]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]]
}>

module @VPU.SW {
    func.func nested @builtin_MVN6(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i1, i64, f64, i64, none) attributes {VPU.kernel_code = "mvn6.cpp", VPU.kernel_entry = "mvn6", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL:  func.func @TileMVN6OnDimCAndDistributedOnDimH
// CHECK-SAME:    ([[INPUT:%.+]]: memref<4x10x5x17xf16>)
func.func @TileMVN6OnDimCAndDistributedOnDimH(%arg0: memref<4x10x5x17xf16>) -> memref<4x10x5x17xf16> {
    %0 = VPURT.AllocDistributed -> !Distributed
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<4x10x5x17xf16>)
        outputs(%0 : !Distributed)  ->  !Distributed
    %2 = VPURT.AllocDistributed -> !Distributed
    %3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN6
                inputs(%1 as %arg2: !Distributed)
                outputs(%2 as %arg3: !Distributed) on tile 0
                -> !Distributed{
        VPUIP.SW.Kernel.run {attrs = [[-1, 9], true, 0, 5.000000e-01, 1, [3]]}(%arg2, %arg3) : !Distributed, !Distributed
      }

    %alloc = memref.alloc() : memref<4x10x5x17xf16>
    %4 = VPUIP.Copy
        inputs(%3 : !Distributed)
        outputs(%alloc : memref<4x10x5x17xf16>)  ->  memref<4x10x5x17xf16>

    return %4 : memref<4x10x5x17xf16>

  // CHECK:       [[SUBVIEW0:%.+]] = VPUIP.SubView [[INPUT]] [0, 5, 0, 0] [4, 5, 5, 17] : memref<4x10x5x17xf16> to memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>
  // CHECK:       [[ALLOC_INPUT0:%.+]] = VPURT.AllocDistributed ->
  // CHECK-SAME:                        !VPUIP.DistributedBuffer<
  // CHECK-SAME:                          4x5x5x17xf16, #NCHW, @CMX_NN, {
  // CHECK-SAME:                          mode = "SEGMENTED",
  // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
  // CHECK-SAME:                          num_clusters = 4 : i64,
  // CHECK-SAME:                          uniform_distributed_segments,
  // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]],
  // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]]}>
  // CHECK:       [[COPY_INPUT0:%.+]] = VPUIP.Copy
  // CHECK-SAME:                          inputs([[SUBVIEW0]] : memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>)
  // CHECK-SAME:                          outputs([[ALLOC_INPUT0]]
  // CHECK-SAME:                       -> !VPUIP.DistributedBuffer<
  // CHECK-SAME:                          4x5x5x17xf16, #NCHW, @CMX_NN, {
  // CHECK-SAME:                          mode = "SEGMENTED",
  // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
  // CHECK-SAME:                          num_clusters = 4 : i64,
  // CHECK-SAME:                          uniform_distributed_segments,
  // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]],
  // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]]}>
  // CHECK:       [[SUBVIEW1:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 0] [4, 5, 5, 17] : memref<4x10x5x17xf16> to memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>
  // CHECK:       [[ALLOC_INPUT1:%.+]] = VPURT.AllocDistributed ->
  // CHECK-SAME:                        !VPUIP.DistributedBuffer<
  // CHECK-SAME:                          4x5x5x17xf16, #NCHW, @CMX_NN, {
  // CHECK-SAME:                          mode = "SEGMENTED",
  // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
  // CHECK-SAME:                          num_clusters = 4 : i64,
  // CHECK-SAME:                          uniform_distributed_segments,
  // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]],
  // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]]}>
  // CHECK:       [[COPY_INPUT1:%.+]] = VPUIP.Copy
  // CHECK-SAME:                          inputs([[SUBVIEW1]] : memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>)
  // CHECK-SAME:                          outputs([[ALLOC_INPUT1]]
  // CHECK-SAME:                     -> !VPUIP.DistributedBuffer<
  // CHECK-SAME:                          4x5x5x17xf16, #NCHW, @CMX_NN, {
  // CHECK-SAME:                          mode = "SEGMENTED",
  // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
  // CHECK-SAME:                          num_clusters = 4 : i64,
  // CHECK-SAME:                          uniform_distributed_segments,
  // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]],
  // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]]}>
  // CHECK:       [[ALLOC_OUTPUT0:%.+]] = VPURT.AllocDistributed ->
  // CHECK-SAME:                        !VPUIP.DistributedBuffer<
  // CHECK-SAME:                          4x5x5x17xf16, #NCHW, @CMX_NN, {
  // CHECK-SAME:                          mode = "SEGMENTED",
  // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
  // CHECK-SAME:                          num_clusters = 4 : i64,
  // CHECK-SAME:                          uniform_distributed_segments,
  // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]],
  // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]]}>
  // CHECK:       [[ALLOC_OUTPUT1:%.+]] = VPURT.AllocDistributed ->
  // CHECK-SAME:                        !VPUIP.DistributedBuffer<
  // CHECK-SAME:                          4x5x5x17xf16, #NCHW, @CMX_NN, {
  // CHECK-SAME:                          mode = "SEGMENTED",
  // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
  // CHECK-SAME:                          num_clusters = 4 : i64,
  // CHECK-SAME:                          uniform_distributed_segments,
  // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]],
  // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]]}>

  // CHECK:       [[MVN:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN6
  // CHECK-SAME:                          inputs([[COPY_INPUT1]] as [[ARG4:%[^:]+]]: !VPUIP.DistributedBuffer<4x5x5x17xf16,
  // CHECK-SAME:                          [[COPY_INPUT0]] as [[ARG5:%[^:]+]]: !VPUIP.DistributedBuffer<4x5x5x17xf16,
  // CHECK-SAME:                          outputs([[ALLOC_OUTPUT1]] as [[ARG6:%[^:]+]]: !VPUIP.DistributedBuffer<4x5x5x17xf16,
  // CHECK-SAME:                           [[ALLOC_OUTPUT0]] as [[ARG7:%[^:]+]]: !VPUIP.DistributedBuffer<4x5x5x17xf16,
  // CHECK-SAME:                      -> (!VPUIP.DistributedBuffer<
  // CHECK-SAME:                          4x5x5x17xf16, #NCHW, @CMX_NN, {
  // CHECK-SAME:                          mode = "SEGMENTED",
  // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
  // CHECK-SAME:                          num_clusters = 4 : i64,
  // CHECK-SAME:                          uniform_distributed_segments,
  // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]],
  // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]]}>,
  // CHECK-SAME:                        !VPUIP.DistributedBuffer<
  // CHECK-SAME:                          4x5x5x17xf16, #NCHW, @CMX_NN, {
  // CHECK-SAME:                          mode = "SEGMENTED",
  // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
  // CHECK-SAME:                          num_clusters = 4 : i64,
  // CHECK-SAME:                          uniform_distributed_segments,
  // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]],
  // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 5, 2, 17], [4, 5, 1, 17], [4, 5, 1, 17], [4, 5, 1, 17]],
  // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 3, 0], [0, 0, 4, 0]]}>){
  // CHECK:                                               VPUIP.SW.Kernel.run {attrs = {{\[\[}}-1, 9], true, 0, 5.000000e-01, 1, [3]]}([[ARG4]], [[ARG6]])
  // CHECK:                                               VPUIP.SW.Kernel.run {attrs = {{\[\[}}-1, 9], true, 0, 5.000000e-01, 1, [3]]}([[ARG5]], [[ARG7]])
  // CHECK:                                       }

  // CHECK:       [[ALLOC:%.+]] = memref.alloc() : memref<4x10x5x17xf16>
  // CHECK:       [[SUBVIEW2:%.+]] = VPUIP.SubView [[ALLOC]] [0, 0, 0, 0] [4, 5, 5, 17] : memref<4x10x5x17xf16> to memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>
  // CHECK:       [[COPY_OUT_0:%.+]] = VPUIP.Copy
  // CHECK-SAME:                          inputs([[MVN]]#0 : !VPUIP.DistributedBuffer<4x5x5x17xf16
  // CHECK-SAME:                          outputs([[SUBVIEW2]] : memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>) -> memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>
  // CHECK:       [[SUBVIEW3:%.+]] = VPUIP.SubView [[ALLOC]] [0, 5, 0, 0] [4, 5, 5, 17] : memref<4x10x5x17xf16> to memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>
  // CHECK:       [[COPY_OUT_1:%.+]] = VPUIP.Copy
  // CHECK-SAME:                          inputs([[MVN]]#1 : !VPUIP.DistributedBuffer<4x5x5x17xf16,
  // CHECK-SAME:                          outputs([[SUBVIEW3]] : memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>) -> memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>
  // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
  // CHECK-SAME:                          inputs([[COPY_OUT_0]], [[COPY_OUT_1]] : memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>, memref<4x5x5x17xf16, {order = #NCHW, strides = [850, 85, 17, 1]}>)
  // CHECK-SAME:                          outputs([[ALLOC]] : memref<4x10x5x17xf16>) -> memref<4x10x5x17xf16>
  // CHECK:       return [[CONCAT:%.+]] : memref<4x10x5x17xf16>
}

// -----

config.Resources 4 of @NCE at 1.300000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!Distributed = !VPUIP.DistributedBuffer<
    4x1x10x17xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 4, 1],
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[4, 1, 3, 17], [4, 1, 3, 17], [4, 1, 2, 17], [4, 1, 2, 17]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 3, 0], [0, 0, 6, 0], [0, 0, 8, 0]],
    memory_shapes = [[4, 1, 3, 17], [4, 1, 3, 17], [4, 1, 2, 17], [4, 1, 2, 17]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 3, 0], [0, 0, 6, 0], [0, 0, 8, 0]]
}>

module @VPU.SW {
    func.func nested @builtin_MVN6(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i1, i64, f64, i64, none) attributes {VPU.kernel_code = "mvn6.cpp", VPU.kernel_entry = "mvn6", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL:  func.func @TileMVN6OnDimHAndDistributedOnDimH
// CHECK-SAME:    ([[INPUT:%.+]]: memref<4x1x10x17xf16>)
func.func @TileMVN6OnDimHAndDistributedOnDimH(%arg0: memref<4x1x10x17xf16>) -> memref<4x1x10x17xf16> {
    %0 = VPURT.AllocDistributed -> !Distributed
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<4x1x10x17xf16>)
        outputs(%0 : !Distributed) -> !Distributed
    %2 = VPURT.AllocDistributed -> !Distributed
    %3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN6
                inputs(%1 as %arg2: !Distributed)
                outputs(%2 as %arg3: !Distributed) on tile 0
                -> !Distributed{
        VPUIP.SW.Kernel.run {attrs = [[-1, 9], true, 0, 5.000000e-01, 1, [3]]}(%arg2, %arg3) : !Distributed, !Distributed
      }

    %alloc = memref.alloc() : memref<4x1x10x17xf16>
    %4 = VPUIP.Copy
        inputs(%3 : !Distributed)
        outputs(%alloc : memref<4x1x10x17xf16>)  ->  memref<4x1x10x17xf16>
    return %4 : memref<4x1x10x17xf16>

    // CHECK:       [[SUBVIEW0:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 6, 0] [4, 1, 4, 17] : memref<4x1x10x17xf16> to memref<4x1x4x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>
    // CHECK:       [[ALLOC_INPUT0:%.+]] = VPURT.AllocDistributed ->
    // CHECK-SAME:                        !VPUIP.DistributedBuffer<
    // CHECK-SAME:                          4x1x4x17xf16, #NCHW, @CMX_NN, {
    // CHECK-SAME:                          mode = "SEGMENTED",
    // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
    // CHECK-SAME:                          num_clusters = 4 : i64,
    // CHECK-SAME:                          uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]],
    // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]]}>
    // CHECK:       [[COPY_INPUT0:%.+]] = VPUIP.Copy
    // CHECK-SAME:                          inputs([[SUBVIEW0]] : memref<4x1x4x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>)
    // CHECK-SAME:                          outputs([[ALLOC_INPUT0]] : !VPUIP.DistributedBuffer<4x1x4x17xf16,
    // CHECK-SAME:                     -> !VPUIP.DistributedBuffer<
    // CHECK-SAME:                          4x1x4x17xf16, #NCHW, @CMX_NN, {
    // CHECK-SAME:                          mode = "SEGMENTED",
    // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
    // CHECK-SAME:                          num_clusters = 4 : i64,
    // CHECK-SAME:                          uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]],
    // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]]}>
    // CHECK:       [[SUBVIEW1:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 0] [4, 1, 6, 17] : memref<4x1x10x17xf16> to memref<4x1x6x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>
    // CHECK:       [[ALLOC_INPUT1:%.+]] = VPURT.AllocDistributed ->
    // CHECK-SAME:                        !VPUIP.DistributedBuffer<
    // CHECK-SAME:                          4x1x6x17xf16, #NCHW, @CMX_NN, {
    // CHECK-SAME:                          mode = "SEGMENTED",
    // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
    // CHECK-SAME:                          num_clusters = 4 : i64,
    // CHECK-SAME:                          uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 1, 2, 17], [4, 1, 2, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 5, 0]],
    // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 1, 2, 17], [4, 1, 2, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 5, 0]]}>
    // CHECK:       [[COPY_INPUT1:%.+]] = VPUIP.Copy
    // CHECK-SAME:                          inputs([[SUBVIEW1]] : memref<4x1x6x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>)
    // CHECK-SAME:                          outputs([[ALLOC_INPUT1]] : !VPUIP.DistributedBuffer<4x1x6x17xf16,
    // CHECK-SAME:                       -> !VPUIP.DistributedBuffer<
    // CHECK-SAME:                          4x1x6x17xf16, #NCHW, @CMX_NN, {
    // CHECK-SAME:                          mode = "SEGMENTED",
    // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
    // CHECK-SAME:                          num_clusters = 4 : i64,
    // CHECK-SAME:                          uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 1, 2, 17], [4, 1, 2, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 5, 0]],
    // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 1, 2, 17], [4, 1, 2, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 5, 0]]}>

    // CHECK:       [[ALLOC_OUTPUT0:%.+]] = VPURT.AllocDistributed ->
    // CHECK-SAME:                        !VPUIP.DistributedBuffer<
    // CHECK-SAME:                          4x1x4x17xf16, #NCHW, @CMX_NN, {
    // CHECK-SAME:                          mode = "SEGMENTED",
    // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
    // CHECK-SAME:                          num_clusters = 4 : i64,
    // CHECK-SAME:                          uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]],
    // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]]}>
    // CHECK:       [[ALLOC_OUTPUT1:%.+]] = VPURT.AllocDistributed ->
    // CHECK-SAME:                        !VPUIP.DistributedBuffer<
    // CHECK-SAME:                          4x1x6x17xf16, #NCHW, @CMX_NN, {
    // CHECK-SAME:                          mode = "SEGMENTED",
    // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
    // CHECK-SAME:                          num_clusters = 4 : i64,
    // CHECK-SAME:                          uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 1, 2, 17], [4, 1, 2, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 5, 0]],
    // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 1, 2, 17], [4, 1, 2, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 5, 0]]}>

    // CHECK:       [[MVN:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN6
    // CHECK-SAME:                          inputs([[COPY_INPUT1]] as [[ARG4:%[^:]+]]: !VPUIP.DistributedBuffer<4x1x6x17xf16,
    // CHECK-SAME:                                 [[COPY_INPUT0]] as [[ARG5:%[^:]+]]: !VPUIP.DistributedBuffer<4x1x4x17xf16,
    // CHECK-SAME:                          outputs([[ALLOC_OUTPUT1]] as [[ARG6:%[^:]+]]: !VPUIP.DistributedBuffer<4x1x6x17xf16,
    // CHECK-SAME:                                  [[ALLOC_OUTPUT0]] as [[ARG7:%[^:]+]]: !VPUIP.DistributedBuffer<4x1x4x17xf16,
    // CHECK-SAME:                      -> (!VPUIP.DistributedBuffer<
    // CHECK-SAME:                          4x1x6x17xf16, #NCHW, @CMX_NN, {
    // CHECK-SAME:                          mode = "SEGMENTED",
    // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
    // CHECK-SAME:                          num_clusters = 4 : i64,
    // CHECK-SAME:                          uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 1, 2, 17], [4, 1, 2, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 5, 0]],
    // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 1, 2, 17], [4, 1, 2, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 5, 0]]}>,
    // CHECK-SAME:                        !VPUIP.DistributedBuffer<
    // CHECK-SAME:                          4x1x4x17xf16, #NCHW, @CMX_NN, {
    // CHECK-SAME:                          mode = "SEGMENTED",
    // CHECK-SAME:                          num_tiles = [1, 1, 4, 1],
    // CHECK-SAME:                          num_clusters = 4 : i64,
    // CHECK-SAME:                          uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                 compute_shapes = [[4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 compute_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]],
    // CHECK-SAME{LITERAL}:                 memory_shapes = [[4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17], [4, 1, 1, 17]],
    // CHECK-SAME{LITERAL}:                 memory_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]]}>){
    // CHECK:                                               VPUIP.SW.Kernel.run {attrs = {{\[\[}}-1, 9], true, 0, 5.000000e-01, 1, [3]]}([[ARG4]], [[ARG6]])
    // CHECK:                                               VPUIP.SW.Kernel.run {attrs = {{\[\[}}-1, 9], true, 0, 5.000000e-01, 1, [3]]}([[ARG5]], [[ARG7]])
    // CHECK:       }

    // CHECK:       [[ALLOC:%.+]] = memref.alloc() : memref<4x1x10x17xf16>
    // CHECK:       [[SUBVIEW2:%.+]] = VPUIP.SubView [[ALLOC]] [0, 0, 0, 0] [4, 1, 6, 17] : memref<4x1x10x17xf16> to memref<4x1x6x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>
    // CHECK:       [[COPY_OUT_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:                          inputs([[MVN]]#0 : !VPUIP.DistributedBuffer<4x1x6x17xf16,
    // CHECK-SAME:                          outputs([[SUBVIEW2]] : memref<4x1x6x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>) -> memref<4x1x6x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>
    // CHECK:       [[SUBVIEW3:%.+]] = VPUIP.SubView [[ALLOC]] [0, 0, 6, 0] [4, 1, 4, 17] : memref<4x1x10x17xf16> to memref<4x1x4x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>
    // CHECK:       [[COPY_OUT_1:%.+]] = VPUIP.Copy
    // CHECK-SAME:                          inputs([[MVN]]#1 : !VPUIP.DistributedBuffer<4x1x4x17xf16,
    // CHECK-SAME:                          outputs([[SUBVIEW3]] : memref<4x1x4x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>) -> memref<4x1x4x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>
    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK-SAME:                          inputs([[COPY_OUT_0]], [[COPY_OUT_1]] : memref<4x1x6x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>, memref<4x1x4x17xf16, {order = #NCHW, strides = [170, 170, 17, 1]}>)
    // CHECK-SAME:                          outputs([[ALLOC]] : memref<4x1x10x17xf16>) -> memref<4x1x10x17xf16>
    // CHECK:       return [[CONCAT]] : memref<4x1x10x17xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

module @VPU.SW {
  func.func nested @builtin_SoftMax(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i1, i1, f64) attributes {VPU.kernel_code = "softmax.cpp", VPU.kernel_entry = "softmax"}
  func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL:  func.func @TileClusterSoftmaxWithAlignment
// CHECK-SAME:     ([[INPUT:%.+]]: memref<1x30x12x1xf16>)
func.func @TileClusterSoftmaxWithAlignment(%arg0: memref<1x30x12x1xf16>)
        -> memref<1x30x12x1xf16> {
    %0 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x30x12x1xf16>)
        outputs(%0 : !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>)  ->  !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>
    %3 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>
    %4 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_SoftMax
                inputs(%1 as %arg1: !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>)
                outputs(%3 as %arg2: !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>) on tile 0
                -> !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>{
        VPUIP.SW.Kernel.run {attrs = [0]}(%arg1, %arg2) : !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>, !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>
      }

    %5 = memref.alloc() : memref<1x30x12x1xf16>
    %6 = VPUIP.Copy
        inputs(%4 : !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>)
        outputs(%5 : memref<1x30x12x1xf16>)  ->  memref<1x30x12x1xf16>
    return %6: memref<1x30x12x1xf16>

    // CHECK:     [[INPUT_BUFFER:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>
    // CHECK:     [[INPUT_COPY:%.+]] = VPUIP.Copy inputs([[INPUT]] : memref<1x30x12x1xf16>) outputs([[INPUT_BUFFER]] : !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>) -> !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>
    // CHECK:     [[INPUT_SUBVIEW0:%.+]] = VPUIP.SubView [[INPUT_COPY]] [0, 16, 0, 0] [1, 14, 12, 1] : !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}> to !VPUIP.DistributedBuffer<1x14x12x1xf16, {order = #NCHW, strides = [360, 12, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>
    // CHECK:     [[INPUT_SUBVIEW1:%.+]] = VPUIP.SubView [[INPUT_COPY]] [0, 0, 0, 0] [1, 16, 12, 1] : !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}> to !VPUIP.DistributedBuffer<1x16x12x1xf16, {order = #NCHW, strides = [360, 12, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>

    // CHECK:     [[OUTPUT_BUFFER:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>
    // CHECK:     [[OUTPUT_SUBVIEW0:%.+]] = VPUIP.SubView [[OUTPUT_BUFFER]] [0, 16, 0, 0] [1, 14, 12, 1] : !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}> to !VPUIP.DistributedBuffer<1x14x12x1xf16, {order = #NCHW, strides = [360, 12, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>
    // CHECK:     [[OUTPUT_SUBVIEW1:%.+]] = VPUIP.SubView [[OUTPUT_BUFFER]] [0, 0, 0, 0] [1, 16, 12, 1] : !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}> to !VPUIP.DistributedBuffer<1x16x12x1xf16, {order = #NCHW, strides = [360, 12, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>

    // CHECK:     [[SOFTMAX:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_SoftMax
    // CHECK-SAME:                  inputs([[INPUT_SUBVIEW1]] as   [[INN_0:[^:]+]]: !VPUIP.DistributedBuffer<1x16x12x1xf16,
    // CHECK-SAME:                          [[INPUT_SUBVIEW0]] as  [[INN_1:[^:]+]]: !VPUIP.DistributedBuffer<1x14x12x1xf16,
    // CHECK-SAME:                  outputs([[OUTPUT_SUBVIEW1]] as [[OUT_0:[^:]+]]: !VPUIP.DistributedBuffer<1x16x12x1xf16,
    // CHECK-SAME:                          [[OUTPUT_SUBVIEW0]] as [[OUT_1:[^:]+]]: !VPUIP.DistributedBuffer<1x14x12x1xf16,
    // CHECK-SAME:                  -> (!VPUIP.DistributedBuffer<1x16x12x1xf16, {order = #NCHW, strides = [360, 12, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>, !VPUIP.DistributedBuffer<1x14x12x1xf16, {order = #NCHW, strides = [360, 12, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>){
    // CHECK:                               VPUIP.SW.Kernel.run {attrs = [0]}([[INN_0]], [[OUT_0]])
    // CHECK:                               VPUIP.SW.Kernel.run {attrs = [0]}([[INN_1]], [[OUT_1]])
    // CHECK:                          }
    // CHECK:     [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[SOFTMAX]]#0, [[SOFTMAX]]#1 : !VPUIP.DistributedBuffer<1x16x12x1xf16, {order = #NCHW, strides = [360, 12, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>, !VPUIP.DistributedBuffer<1x14x12x1xf16, {order = #NCHW, strides = [360, 12, 1, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>) outputs([[OUTPUT_BUFFER]] : !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>) -> !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 2, 1], num_clusters = 2 : i64}>
    // CHECK:     [[OUTPUT_BUFFER_DDR:%.+]] = memref.alloc() : memref<1x30x12x1xf16>
    // CHECK:     [[OUTPUT_COPY:%.+]] = VPUIP.Copy inputs([[CONCAT]] : !VPUIP.DistributedBuffer<1x30x12x1xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:                      outputs([[OUTPUT_BUFFER_DDR]] : memref<1x30x12x1xf16>) -> memref<1x30x12x1xf16>
    // CHECK:     return [[OUTPUT_COPY]] : memref<1x30x12x1xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module @VPU.SW {
    func.func nested @builtin_Multiply(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_mul.cpp", VPU.kernel_entry = "eltwise_mul", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!origDistType = !VPUIP.DistributedBuffer<1x12x128x512xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
                                memory_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>
!origDistType1 = !VPUIP.DistributedBuffer<1x12x128x1xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1]],
                                compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
                                memory_shapes = [[1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1]],
                                memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>

func.func @BalanceTileMultiply(%input0: !origDistType1, %input1: !origDistType)
        -> !origDistType {

    %0 = VPURT.AllocDistributed -> !origDistType
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Multiply inputs(
        %input0 as %arg0: !origDistType1,
        %input1 as %arg1: !origDistType)
        outputs(%0 as %arg2: !origDistType) on tile 0
            -> !origDistType{
        VPUIP.SW.Kernel.run(%arg0, %arg1, %arg2) : !origDistType1, !origDistType, !origDistType
      }

    return %1: !origDistType

    // CHECK:       [[IN_SHAPECAST_0:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 384, 0, 0], [0, 768, 0, 0], [0, 1152, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 384, 1, 1], [1, 384, 1, 1], [1, 384, 1, 1], [1, 384, 1, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 1536, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 768, 0, 0] [1, 768, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 0, 0, 0] [1, 768, 1, 1]

    // CHECK:       [[IN_SHAPECAST_1:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 384, 0, 0], [0, 768, 0, 0], [0, 1152, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 384, 1, 512], [1, 384, 1, 512], [1, 384, 1, 512], [1, 384, 1, 512]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 1536, 1, 512]
    // CHECK-DAG:   [[SUBVIEW_1_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 768, 0, 0] [1, 768, 1, 512]
    // CHECK-DAG:   [[SUBVIEW_1_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 0, 0, 0] [1, 768, 1, 512]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 768, 0, 0] [1, 768, 1, 512]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 768, 1, 512]

    // CHECK:       [[NCECluster:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 192, 1, 512], [1, 192, 1, 512], [1, 192, 1, 512], [1, 192, 1, 512]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 192, 0, 0], [0, 384, 0, 0], [0, 576, 0, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 192, 1, 512], [1, 192, 1, 512], [1, 192, 1, 512], [1, 192, 1, 512]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 192, 0, 0], [0, 384, 0, 0], [0, 576, 0, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x1xf16, {order = #NCHW, strides = [1536, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x512xf16, {order = #NCHW, strides = [786432, 512, 512, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x512xf16, {order = #NCHW, strides = [786432, 512, 512, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x1xf16, {order = #NCHW, strides = [1536, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x512xf16, {order = #NCHW, strides = [786432, 512, 512, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x512xf16, {order = #NCHW, strides = [786432, 512, 512, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 12, 128, 512]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module @VPU.SW {
    func.func nested @builtin_Divide(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_div.cpp", VPU.kernel_entry = "eltwise_div", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!origDistType = !VPUIP.DistributedBuffer<1x12x128x512xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
                                memory_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>
!origDistType1 = !VPUIP.DistributedBuffer<1x12x128x1xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1]],
                                compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
                                memory_shapes = [[1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1]],
                                memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>

func.func @BalanceTileDivide(%input0: !origDistType1, %input1: !origDistType)
        -> !origDistType {

    %0 = VPURT.AllocDistributed -> !origDistType
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Divide inputs(
        %input0 as %arg0: !origDistType1,
        %input1 as %arg1: !origDistType)
        outputs(%0 as %arg2: !origDistType) on tile 0
            -> !origDistType{
        VPUIP.SW.Kernel.run(%arg0, %arg1, %arg2) : !origDistType1, !origDistType, !origDistType
      }

    return %1: !origDistType

    // CHECK:       [[IN_SHAPECAST_0:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 384, 0, 0], [0, 768, 0, 0], [0, 1152, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 384, 1, 1], [1, 384, 1, 1], [1, 384, 1, 1], [1, 384, 1, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 1536, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 768, 0, 0] [1, 768, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 0, 0, 0] [1, 768, 1, 1]

    // CHECK:       [[IN_SHAPECAST_1:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 384, 0, 0], [0, 768, 0, 0], [0, 1152, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 384, 1, 512], [1, 384, 1, 512], [1, 384, 1, 512], [1, 384, 1, 512]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 1536, 1, 512]
    // CHECK-DAG:   [[SUBVIEW_1_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 768, 0, 0] [1, 768, 1, 512]
    // CHECK-DAG:   [[SUBVIEW_1_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 0, 0, 0] [1, 768, 1, 512]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 768, 0, 0] [1, 768, 1, 512]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 768, 1, 512]

    // CHECK:       [[NCECluster:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 192, 1, 512], [1, 192, 1, 512], [1, 192, 1, 512], [1, 192, 1, 512]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 192, 0, 0], [0, 384, 0, 0], [0, 576, 0, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 192, 1, 512], [1, 192, 1, 512], [1, 192, 1, 512], [1, 192, 1, 512]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 192, 0, 0], [0, 384, 0, 0], [0, 576, 0, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x1xf16, {order = #NCHW, strides = [1536, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x512xf16, {order = #NCHW, strides = [786432, 512, 512, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x512xf16, {order = #NCHW, strides = [786432, 512, 512, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x1xf16, {order = #NCHW, strides = [1536, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x512xf16, {order = #NCHW, strides = [786432, 512, 512, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x768x1x512xf16, {order = #NCHW, strides = [786432, 512, 512, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 12, 128, 512]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
module @VPU.SW {
    func.func nested @builtin_SoftMax(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i64, i64) attributes {VPU.kernel_code = "softmax.cpp", VPU.kernel_entry = "softmax", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!origDistType = !VPUIP.DistributedBuffer<1x4096x30x4xf16, #NHWC, @CMX_NN, {
                    mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
                    compute_shapes = [[1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4]],
                    compute_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0], [0, 0, 15, 0], [0, 0, 20, 0], [0, 0, 25, 0]],
                    memory_shapes = [[1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4]],
                    memory_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0], [0, 0, 15, 0], [0, 0, 20, 0], [0, 0, 25, 0]]}>

func.func @BalanceTileSoftmax(%input: !origDistType)
        -> !origDistType {

    %0 = VPURT.AllocDistributed -> !origDistType

    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_SoftMax
            inputs(%input as %arg4: !origDistType)
            outputs(%0 as %arg5: !origDistType) on tile 0
            -> !origDistType{
        VPUIP.SW.Kernel.run {attrs = [0, 0]}(%arg4, %arg5) : !origDistType, !origDistType
      }

    return %1: !origDistType

    // CHECK:       [[IN_SHAPECAST_0:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 20, 0], [0, 0, 40, 0], [0, 0, 60, 0], [0, 0, 80, 0], [0, 0, 100, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 4096, 20, 1], [1, 4096, 20, 1], [1, 4096, 20, 1], [1, 4096, 20, 1], [1, 4096, 20, 1], [1, 4096, 20, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 4096, 120, 1]
    // CHECK-DAG:   [[SUBVIEW_0_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 0, 60, 0] [1, 4096, 60, 1]
    // CHECK-DAG:   [[SUBVIEW_0_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 0, 0, 0] [1, 4096, 60, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 60, 0] [1, 4096, 60, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 4096, 60, 1]

    // CHECK:       [[NCECluster:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 4096, 10, 1], [1, 4096, 10, 1], [1, 4096, 10, 1], [1, 4096, 10, 1], [1, 4096, 10, 1], [1, 4096, 10, 1]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 0, 10, 0], [0, 0, 20, 0], [0, 0, 30, 0], [0, 0, 40, 0], [0, 0, 50, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 4096, 10, 1], [1, 4096, 10, 1], [1, 4096, 10, 1], [1, 4096, 10, 1], [1, 4096, 10, 1], [1, 4096, 10, 1]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 0, 10, 0], [0, 0, 20, 0], [0, 0, 30, 0], [0, 0, 40, 0], [0, 0, 50, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x4096x60x1xf16, {order = #NHWC, strides = [491520, 1, 4096, 4096]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x4096x60x1xf16, {order = #NHWC, strides = [491520, 1, 4096, 4096]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x4096x60x1xf16, {order = #NHWC, strides = [491520, 1, 4096, 4096]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x4096x60x1xf16, {order = #NHWC, strides = [491520, 1, 4096, 4096]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0], [0, 0, 15, 0], [0, 0, 20, 0], [0, 0, 25, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 4096, 30, 4]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Sin(memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "activation_sin.cpp", VPU.kernel_entry = "activation_sin"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x4x12x481xf16, #NHWC, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 4, 3, 481], [1, 4, 3, 481], [1, 4, 3, 481], [1, 4, 3, 481]],
                                compute_offsets = [[0, 0, 0, 0], [0, 0, 3, 0], [0, 0, 6, 0], [0, 0, 9, 0]],
                                memory_shapes = [[1, 4, 3, 481], [1, 4, 3, 481], [1, 4, 3, 481], [1, 4, 3, 481]],
                                memory_offsets = [[0, 0, 0, 0], [0, 0, 3, 0], [0, 0, 6, 0], [0, 0, 9, 0]]}>

// CHECK-LABEL:   @BalanceTileSinOp
func.func @BalanceTileSinOp(%input: !Distributed) -> !Distributed {

    %0 = VPURT.AllocDistributed -> !Distributed
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32 : 1, 0, 0>} @VPU.SW::@builtin_Sin
        inputs(%input as %arg2: !Distributed)
        outputs(%0 as %arg3: !Distributed) on tile 0
        -> !Distributed{
        VPUIP.SW.Kernel.run(%arg2, %arg3): !Distributed, !Distributed
    }
    return %1: !Distributed

    // CHECK:       [[IN_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 5772, 0], [0, 0, 11544, 0], [0, 0, 17316, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 1, 5772, 1], [1, 1, 5772, 1], [1, 1, 5772, 1], [1, 1, 5772, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 23088, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 11584, 0] [1, 1, 11504, 1]
    // CHECK-DAG:   [[SUBVIEW_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 0, 0] [1, 1, 11584, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 11584, 0] [1, 1, 11504, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 1, 11584, 1]

    // CHECK:       [[NCECluster:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 1, 2896, 1], [1, 1, 2896, 1], [1, 1, 2896, 1], [1, 1, 2896, 1]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 0, 2896, 0], [0, 0, 5792, 0], [0, 0, 8688, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 1, 2896, 1], [1, 1, 2896, 1], [1, 1, 2896, 1], [1, 1, 2896, 1]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 0, 2896, 0], [0, 0, 5792, 0], [0, 0, 8688, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x11584x1xf16, {order = #NHWC, strides = [23088, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x11584x1xf16, {order = #NHWC, strides = [23088, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x11504x1xf16, {order = #NHWC, strides = [23088, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x11504x1xf16, {order = #NHWC, strides = [23088, 1, 1, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 4, 3, 481], [1, 4, 3, 481], [1, 4, 3, 481], [1, 4, 3, 481]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 4, 12, 481]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Cos(memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "activation_cos.cpp", VPU.kernel_entry = "activation_cos"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x32x12x1xf16, #NHWC, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 32, 3, 1], [1, 32, 3, 1], [1, 32, 3, 1], [1, 32, 3, 1]],
                                compute_offsets = [[0, 0, 0, 0], [0, 0, 3, 0], [0, 0, 6, 0], [0, 0, 9, 0]],
                                memory_shapes = [[1, 32, 3, 1], [1, 32, 3, 1], [1, 32, 3, 1], [1, 32, 3, 1]],
                                memory_offsets = [[0, 0, 0, 0], [0, 0, 3, 0], [0, 0, 6, 0], [0, 0, 9, 0]]}>

// CHECK-LABEL:   @BalanceTileCosOp
func.func @BalanceTileCosOp(%input: !Distributed) -> !Distributed {

    %0 = VPURT.AllocDistributed -> !Distributed
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32 : 1, 0, 0>} @VPU.SW::@builtin_Cos
        inputs(%input as %arg2: !Distributed)
        outputs(%0 as %arg3: !Distributed) on tile 0
        -> !Distributed{
        VPUIP.SW.Kernel.run(%arg2, %arg3): !Distributed, !Distributed
        }

    return %1: !Distributed

    // CHECK:       [[IN_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 96, 0], [0, 0, 192, 0], [0, 0, 288, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 1, 96, 1], [1, 1, 96, 1], [1, 1, 96, 1], [1, 1, 96, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 1, 384, 1]
    // CHECK-DAG:   [[SUBVIEW_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 192, 0] [1, 1, 192, 1]
    // CHECK-DAG:   [[SUBVIEW_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 0, 0] [1, 1, 192, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 192, 0] [1, 1, 192, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 1, 192, 1]

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 1, 48, 1], [1, 1, 48, 1], [1, 1, 48, 1], [1, 1, 48, 1]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 0, 48, 0], [0, 0, 96, 0], [0, 0, 144, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 1, 48, 1], [1, 1, 48, 1], [1, 1, 48, 1], [1, 1, 48, 1]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 0, 48, 0], [0, 0, 96, 0], [0, 0, 144, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x192x1xf16, {order = #NHWC, strides = [384, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x192x1xf16, {order = #NHWC, strides = [384, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x192x1xf16, {order = #NHWC, strides = [384, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x192x1xf16, {order = #NHWC, strides = [384, 1, 1, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 32, 3, 1], [1, 32, 3, 1], [1, 32, 3, 1], [1, 32, 3, 1]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 32, 12, 1]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module @VPU.SW {
    func.func nested @builtin_Less(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_less.cpp", VPU.kernel_entry = "eltwise_less", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!origDistTypeLess = !VPUIP.DistributedBuffer<1x12x128x512xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
                                memory_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>

// CHECK-LABEL:   @BalanceTileLess
func.func @BalanceTileLess(%input0: !origDistTypeLess, %input1: !origDistTypeLess)
        -> !origDistTypeLess {

    %0 = VPURT.AllocDistributed -> !origDistTypeLess
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Less inputs(
        %input0 as %arg0: !origDistTypeLess,
        %input1 as %arg1: !origDistTypeLess)
        outputs(%0 as %arg2: !origDistTypeLess) on tile 0
            -> !origDistTypeLess{
        VPUIP.SW.Kernel.run(%arg0, %arg1, %arg2) : !origDistTypeLess, !origDistTypeLess, !origDistTypeLess
      }

    return %1: !origDistTypeLess

    // CHECK:       [[IN_SHAPECAST_0:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 786432, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]]
    // CHECK-DAG:   [[SUBVIEW_0_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 0, 0, 0] [1, 393216, 1, 1]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]]

    // CHECK:       [[IN_SHAPECAST_1:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 786432, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_1_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]]
    // CHECK-DAG:   [[SUBVIEW_1_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 0, 0, 0] [1, 393216, 1, 1]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]]
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 393216, 1, 1]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]]

    // CHECK:       [[NCECluster:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 98304, 0, 0], [0, 196608, 0, 0], [0, 294912, 0, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 98304, 0, 0], [0, 196608, 0, 0], [0, 294912, 0, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 12, 128, 512]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Swish(memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "activation_swish.cpp", VPU.kernel_entry = "activation_swish"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x320x64x64xf16, #NHWC, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]],
                                compute_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]],
                                memory_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]],
                                memory_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]]}>

// CHECK-LABEL:   @BalanceTileSwishOp
func.func @BalanceTileSwishOp(%input: !Distributed) -> !Distributed {

    %0 = VPURT.AllocDistributed -> !Distributed
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32 : 1, 0, 0>} @VPU.SW::@builtin_Swish
        inputs(%input as %arg2: !Distributed)
        outputs(%0 as %arg3: !Distributed) on tile 0
        -> !Distributed{
            VPUIP.SW.Kernel.run(%arg2, %arg3): !Distributed, !Distributed
            }

    return %1: !Distributed

    // CHECK:       [[IN_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 225280, 0], [0, 0, 450560, 0], [0, 0, 675840, 0], [0, 0, 901120, 0], [0, 0, 1105920, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 204800, 1], [1, 1, 204800, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 1, 1310720, 1]
    // CHECK-DAG:   [[SUBVIEW_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 675840, 0] [1, 1, 634880, 1]
    // CHECK-DAG:   [[SUBVIEW_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 0, 0] [1, 1, 675840, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 675840, 0] [1, 1, 634880, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 1, 675840, 1]

    // CHECK:       [[SW_KERNEL:%.+]] = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 0, 112640, 0], [0, 0, 225280, 0], [0, 0, 337920, 0], [0, 0, 450560, 0], [0, 0, 563200, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 0, 112640, 0], [0, 0, 225280, 0], [0, 0, 337920, 0], [0, 0, 450560, 0], [0, 0, 563200, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x675840x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x675840x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x634880x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x634880x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 320, 64, 64]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
#NCWH = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3, d2)>

module @VPU.SW {
    func.func nested @builtin_Gelu(memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "activation_gelu.cpp", VPU.kernel_entry = "activation_gelu"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x352x3x4xf16, #NHWC, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                                compute_shapes = [[1, 96, 3, 4], [1, 96, 3, 4], [1, 80, 3, 4], [1, 80, 3, 4]],
                                compute_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 192, 0, 0], [0, 272, 0, 0]],
                                memory_shapes = [[1, 96, 3, 4], [1, 96, 3, 4], [1, 80, 3, 4], [1, 80, 3, 4]],
                                memory_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 192, 0, 0], [0, 272, 0, 0]]}>

// CHECK-LABEL:   @AdjustGeluLayoutToInsertSubviewOnly
func.func @AdjustGeluLayoutToInsertSubviewOnly(%input: !Distributed) -> !Distributed {

    %0 = VPURT.AllocDistributed -> !Distributed
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32 : 1, 0, 0>} @VPU.SW::@builtin_Gelu
        inputs(%input as %arg2: !Distributed)
        outputs(%0 as %arg3:!Distributed) on tile 0
        -> !Distributed{
            VPUIP.SW.Kernel.run(%arg2, %arg3): !Distributed, !Distributed
        }

    return %1: !Distributed

    // CHECK:       [[IN_PERMUTECAST:%.+]] = VPUIP.PermuteCast {dst_order = #NCWH, mem_perm = #NCWH}
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x352x3x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x352x3x4xf16, #NCWH, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0:%.+]] = VPUIP.SubView [[IN_PERMUTECAST]] [0, 192, 0, 0] [1, 160, 3, 4]
    // CHECK-DAG:   [[SUBVIEW_1:%.+]] = VPUIP.SubView [[IN_PERMUTECAST]] [0, 0, 0, 0] [1, 192, 3, 4]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 192, 0, 0] [1, 160, 3, 4]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 192, 3, 4]

    // CHECK:           [[SW_KERNEL:%.+]] = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x192x3x4xf16, {order = #NCWH, strides = [4224, 12, 1, 3]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 48, 3, 4], [1, 48, 3, 4], [1, 48, 3, 4], [1, 48, 3, 4]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0], [0, 144, 0, 0]]
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x160x3x4xf16, {order = #NCWH, strides = [4224, 12, 1, 3]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 48, 3, 4], [1, 48, 3, 4], [1, 32, 3, 4], [1, 32, 3, 4]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0], [0, 128, 0, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x192x3x4xf16, {order = #NCWH, strides = [4224, 12, 1, 3]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x192x3x4xf16, {order = #NCWH, strides = [4224, 12, 1, 3]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x160x3x4xf16, {order = #NCWH, strides = [4224, 12, 1, 3]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x160x3x4xf16, {order = #NCWH, strides = [4224, 12, 1, 3]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_PERMUTECAST:%.+]] = VPUIP.PermuteCast {dst_order = #NHWC, mem_perm = #NHWC}
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x352x3x4xf16, #NCWH, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x352x3x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
#NCWH = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3, d2)>

module @VPU.SW {
    func.func nested @builtin_Multiply(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_mul.cpp", VPU.kernel_entry = "eltwise_mul", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                compute_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]],
                compute_offsets =  [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]],
                memory_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]],
                memory_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]}>

// CHECK-LABEL:   @AdjustMultiplyLayoutToInsertSubviewOnly
func.func @AdjustMultiplyLayoutToInsertSubviewOnly(%input1: !Distributed, %input2: !Distributed) -> !Distributed {
    %alloc = VPURT.AllocDistributed -> !Distributed
    %ncecluster = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Multiply
                        inputs(%input1 as %arg4: !Distributed, %input2 as %arg5: !Distributed)
                        outputs(%alloc as %arg6: !Distributed) on tile 0
                        -> !Distributed{
        VPUIP.SW.Kernel.run(%arg4, %arg5, %arg6) : !Distributed, !Distributed, !Distributed
      }
    return %ncecluster : !Distributed

    // CHECK:       [[IN_PERMUTECAST_0:%.+]] = VPUIP.PermuteCast {dst_order = #NCWH, mem_perm = #NCWH}
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1]
    // CHECK-SAME{LITERAL}:              compute_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              compute_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]
    // CHECK-SAME{LITERAL}:              memory_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              memory_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]
    // CHECK-SAME:              -> !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NCWH, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1]
    // CHECK-SAME{LITERAL}:              compute_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              compute_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]
    // CHECK-SAME{LITERAL}:              memory_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              memory_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]
    // CHECK-DAG:   [[SUBVIEW_0_0:%.+]] = VPUIP.SubView [[IN_PERMUTECAST_0]] [0, 672, 0, 0] [1, 608, 113, 4]
    // CHECK-DAG:   [[SUBVIEW_0_1:%.+]] = VPUIP.SubView [[IN_PERMUTECAST_0]] [0, 0, 0, 0] [1, 672, 113, 4]

    // CHECK:       [[IN_PERMUTECAST_1:%.+]] = VPUIP.PermuteCast {dst_order = #NCWH, mem_perm = #NCWH}
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1]
    // CHECK-SAME{LITERAL}:              compute_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              compute_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]
    // CHECK-SAME{LITERAL}:              memory_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              memory_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]
    // CHECK-SAME:              -> !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NCWH, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1]
    // CHECK-SAME{LITERAL}:              compute_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              compute_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]
    // CHECK-SAME{LITERAL}:              memory_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              memory_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]
    // CHECK-DAG:   [[SUBVIEW_1_0:%.+]] = VPUIP.SubView [[IN_PERMUTECAST_1]] [0, 672, 0, 0] [1, 608, 113, 4]
    // CHECK-DAG:   [[SUBVIEW_1_1:%.+]] = VPUIP.SubView [[IN_PERMUTECAST_1]] [0, 0, 0, 0] [1, 672, 113, 4]

    // CHECK:       [[ALLOC:%.+]] = VPURT.AllocDistributed
    // CHECK:       [[ALC_SUBVIEW_0:%.+]] VPUIP.SubView [[ALLOC]] [0, 672, 0, 0] [1, 608, 113, 4]
    // CHECK:       [[ALC_SUBVIEW_1:%.+]] VPUIP.SubView [[ALLOC]] [0, 0, 0, 0] [1, 672, 113, 4]

    // CHECK:           [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x672x113x4xf16, {order = #NCWH, strides = [578560, 452, 1, 113]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64,
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 112, 113, 4], [1, 112, 113, 4], [1, 112, 113, 4], [1, 112, 113, 4], [1, 112, 113, 4], [1, 112, 113, 4]],
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 112, 0, 0], [0, 224, 0, 0], [0, 336, 0, 0], [0, 448, 0, 0], [0, 560, 0, 0]],
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 112, 113, 4], [1, 112, 113, 4], [1, 112, 113, 4], [1, 112, 113, 4], [1, 112, 113, 4], [1, 112, 113, 4]],
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 112, 0, 0], [0, 224, 0, 0], [0, 336, 0, 0], [0, 448, 0, 0], [0, 560, 0, 0]]}>,
    // CHECK-SAME{LITERAL}:     !VPUIP.DistributedBuffer<1x608x113x4xf16, {order = #NCWH, strides = [578560, 452, 1, 113]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64,
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 112, 113, 4], [1, 112, 113, 4], [1, 96, 113, 4], [1, 96, 113, 4], [1, 96, 113, 4], [1, 96, 113, 4]],
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 112, 0, 0], [0, 224, 0, 0], [0, 320, 0, 0], [0, 416, 0, 0], [0, 512, 0, 0]],
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 112, 113, 4], [1, 112, 113, 4], [1, 96, 113, 4], [1, 96, 113, 4], [1, 96, 113, 4], [1, 96, 113, 4]],
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 112, 0, 0], [0, 224, 0, 0], [0, 320, 0, 0], [0, 416, 0, 0], [0, 512, 0, 0]]}>)
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x672x113x4xf16, {order = #NCWH, strides = [578560, 452, 1, 113]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x608x113x4xf16, {order = #NCWH, strides = [578560, 452, 1, 113]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[SW_KERNEL]]#0, [[SW_KERNEL]]#1
    // CHECK:       [[OUT_PERMUTECAST:%.+]] = VPUIP.PermuteCast {dst_order = #NHWC, mem_perm = #NHWC}
    // CHECK-SAME:              inputs([[CONCAT]] : !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NCWH, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1],
    // CHECK-SAME{LITERAL}:              compute_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              compute_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]
    // CHECK-SAME{LITERAL}:              memory_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              memory_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]
    // CHECK-SAME:              -> !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1]
    // CHECK-SAME{LITERAL}:              compute_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              compute_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]
    // CHECK-SAME{LITERAL}:              memory_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]]
    // CHECK-SAME{LITERAL}:              memory_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]

    // CHECK:       return [[OUT_PERMUTECAST]]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Multiply(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_mul.cpp", VPU.kernel_entry = "eltwise_mul", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                compute_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]],
                compute_offsets =  [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]],
                memory_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]],
                memory_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]}>

!Distributed1 = !VPUIP.DistributedBuffer<1x1280x113x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                compute_shapes = [[1, 224, 113, 1], [1, 224, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1]],
                compute_offsets =  [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]],
                memory_shapes = [[1, 224, 113, 1], [1, 224, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1]],
                memory_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]}>

// CHECK-LABEL:   @CantAdjustBroadcastMultiplyLayout
// CHECK-SAME:      [[INPUT_0:%.+]]: !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NHWC
// CHECK-SAME:      [[INPUT_1:%.+]]: !VPUIP.DistributedBuffer<1x1280x113x1xf16, #NHWC
func.func @CantAdjustBroadcastMultiplyLayout(%input1: !Distributed, %input2: !Distributed1) -> !Distributed {
    %alloc = VPURT.AllocDistributed -> !Distributed
    %ncecluster = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Multiply
        inputs(%input1 as %arg4: !Distributed, %input2 as %arg5: !Distributed1)
        outputs(%alloc as %arg6: !Distributed) on tile 0
        -> !Distributed{
        VPUIP.SW.Kernel.run(%arg4, %arg5, %arg6) : !Distributed, !Distributed1, !Distributed
      }
    return %ncecluster : !Distributed

    // Can't avoid spilling by layout change, because the broadcast dimension is between the tileDim and highest dim
    // CHECK-NOT:       VPUIP.PermuteCast
    // CHECK:           [[ALLOC_IN_0:%.+]] = memref.alloc() : memref<1x1280x113x1xf16, {order = #NHWC}, @DDR>
    // CHECK:    [[NCE_COPY_IN_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[INPUT_1]] : !VPUIP.DistributedBuffer<1x1280x113x1xf16, #NHWC
    // CHECK-SAME:     outputs([[ALLOC_IN_0]] : memref<1x1280x113x1xf16, {order = #NHWC}, @DDR>)
    // CHECK:           [[SUBVIEW_IN_0:%.+]] = VPUIP.SubView [[NCE_COPY_IN_0]] [0, 656, 0, 0] [1, 624, 113, 1]
    // CHECK:           [[ALLOC_IN_0_1:%.+]] = VPURT.AllocDistributed
    // CHECK:    [[NCE_COPY_IN_0_1:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[SUBVIEW_IN_0]]
    // CHECK-SAME:     outputs([[ALLOC_IN_0_1]]

    // CHECK:           [[ALLOC_IN_1:%.+]] = memref.alloc() : memref<1x1280x113x4xf16, {order = #NHWC}, @DDR>
    // CHECK:    [[NCE_COPY_IN_1:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[INPUT_0]] : !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NHWC
    // CHECK-SAME:     outputs([[ALLOC_IN_1]] : memref<1x1280x113x4xf16, {order = #NHWC}, @DDR>)
    // CHECK:           [[SUBVIEW_IN_1:%.+]] = VPUIP.SubView [[NCE_COPY_IN_1]] [0, 656, 0, 0] [1, 624, 113, 4]
    // CHECK:           [[ALLOC_IN_1_1:%.+]] = VPURT.AllocDistributed
    // CHECK:    [[NCE_COPY_IN_1_1:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[SUBVIEW_IN_1]]
    // CHECK-SAME:     outputs([[ALLOC_IN_1_1]]

    // CHECK:           [[ALLOC_IN_0_0:%.+]] = memref.alloc() : memref<1x1280x113x1xf16, {order = #NHWC}, @DDR>
    // CHECK:    [[NCE_COPY_IN_0_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[INPUT_1]] : !VPUIP.DistributedBuffer<1x1280x113x1xf16, #NHWC
    // CHECK-SAME:     outputs([[ALLOC_IN_0_0]] : memref<1x1280x113x1xf16, {order = #NHWC}, @DDR>)
    // CHECK:           [[SUBVIEW_IN_0_0:%.+]] = VPUIP.SubView [[NCE_COPY_IN_0_0]] [0, 0, 0, 0] [1, 656, 113, 1]
    // CHECK:           [[ALLOC_IN_0_1_0:%.+]] = VPURT.AllocDistributed
    // CHECK:    [[NCE_COPY_IN_0_1_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[SUBVIEW_IN_0_0]]
    // CHECK-SAME:     outputs([[ALLOC_IN_0_1_0]]

    // CHECK:           [[ALLOC_IN_1_0:%.+]] = memref.alloc() : memref<1x1280x113x4xf16, {order = #NHWC}, @DDR>
    // CHECK:    [[NCE_COPY_IN_1_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[INPUT_0]]
    // CHECK-SAME:     outputs([[ALLOC_IN_1_0]] : memref<1x1280x113x4xf16, {order = #NHWC}, @DDR>)
    // CHECK:           [[SUBVIEW_IN_1_0:%.+]] = VPUIP.SubView [[NCE_COPY_IN_1_0]] [0, 0, 0, 0] [1, 656, 113, 4]
    // CHECK:           [[ALLOC_IN_1_1_0:%.+]] = VPURT.AllocDistributed
    // CHECK:    [[NCE_COPY_IN_1_1_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[SUBVIEW_IN_1_0]]
    // CHECK-SAME:     outputs([[ALLOC_IN_1_1_0]]

    // CHECK:               [[SW_KERNEL:%.+]] = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_Multiply
    // CHECK:                   VPUIP.SW.Kernel.run
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x656x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x656x113x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x656x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"
    // CHECK:                   VPUIP.SW.Kernel.run
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x624x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x624x113x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x624x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"

    // CHECK:           [[SUBVIEW_OUT_0:%.+]] VPUIP.SubView
    // CHECK:           [[COPY_OUT_0:%.+]] = VPUIP.Copy
    // CHECK:           [[SUBVIEW_OUT_1:%.+]] VPUIP.SubView
    // CHECK:           [[COPY_OUT_1:%.+]] = VPUIP.Copy
    // CHECK:           [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[COPY_OUT_0]], [[COPY_OUT_1]]

    // CHECK:           [[COPY_OUT:%.+]] = VPUIP.Copy
    // CHECK:           return [[COPY_OUT]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

module @VPU.SW {
    func.func nested @builtin_Maximum(memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_max.cpp", VPU.kernel_entry = "eltwise_max"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!origDistType = !VPUIP.DistributedBuffer<1x12x128x512xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
                                memory_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>

// CHECK-LABEL:   @BalanceTileEltwiseMaxOp
func.func @BalanceTileEltwiseMaxOp(%input0: !origDistType, %input1: !origDistType)
        -> !origDistType {

    %0 = VPURT.AllocDistributed -> !origDistType
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Maximum inputs(
        %input0 as %arg0: !origDistType,
        %input1 as %arg1: !origDistType)
        outputs(%0 as %arg2: !origDistType) on tile 0
            -> !origDistType{
        VPUIP.SW.Kernel.run(%arg0, %arg1, %arg2) : !origDistType, !origDistType, !origDistType
      }

    return %1: !origDistType

    // CHECK:       [[IN_SHAPECAST_0:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      {explicit_output_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]], shape = [1, 786432, 1, 1]}
    // CHECK-SAME-DAG{LITERAL}:      !VPUIP.DistributedBuffer<1x12x128x512xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME-DAG{LITERAL}:             compute_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
    // CHECK-SAME-DAG{LITERAL}:             compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:             memory_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
    // CHECK-SAME-DAG{LITERAL}:             memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>)
    // CHECK-SAME-DAG{LITERAL}:      -> !VPUIP.DistributedBuffer<1x786432x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME-DAG{LITERAL}:             compute_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]],
    // CHECK-SAME-DAG{LITERAL}:             compute_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:             memory_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]],
    // CHECK-SAME-DAG{LITERAL}:             memory_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]]}>
    // CHECK-DAG:   [[SUBVIEW_0_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 0, 0, 0] [1, 393216, 1, 1]

    // CHECK:       [[IN_SHAPECAST_1:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      {explicit_output_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]], shape = [1, 786432, 1, 1]}
    // CHECK-SAME-DAG{LITERAL}:      !VPUIP.DistributedBuffer<1x12x128x512xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME-DAG{LITERAL}:             compute_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
    // CHECK-SAME-DAG{LITERAL}:             compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:             memory_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
    // CHECK-SAME-DAG{LITERAL}:             memory_of fsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>)
    // CHECK-SAME-DAG{LITERAL}:      -> !VPUIP.DistributedBuffer<1x786432x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME-DAG{LITERAL}:             compute_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]],
    // CHECK-SAME-DAG{LITERAL}:             compute_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:             memory_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]],
    // CHECK-SAME-DAG{LITERAL}:             memory_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]]}>
    // CHECK-DAG:   [[SUBVIEW_1_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_1_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 0, 0, 0] [1, 393216, 1, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed

    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]]  = VPUIP.SubView [[OUT_BUFF]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 393216, 1, 1]

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]],
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 98304, 0, 0], [0, 196608, 0, 0], [0, 294912, 0, 0]],
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]],
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 98304, 0, 0], [0, 196608, 0, 0], [0, 294912, 0, 0]]}>,
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[SW_KERNEL]]#0, [[SW_KERNEL]]#1
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 12, 128, 512]}

    // CHECK:           return [[OUT_SHAPECAST]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

module @VPU.SW {
    func.func nested @builtin_Minimum(memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_min.cpp", VPU.kernel_entry = "eltwise_min"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!origDistType = !VPUIP.DistributedBuffer<1x12x128x512xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
                                memory_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>

// CHECK-LABEL:   @BalanceTileEltwiseMinOp
func.func @BalanceTileEltwiseMinOp(%input0: !origDistType, %input1: !origDistType)
        -> !origDistType {

    %0 = VPURT.AllocDistributed -> !origDistType
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Minimum inputs(
        %input0 as %arg0: !origDistType,
        %input1 as %arg1: !origDistType)
        outputs(%0 as %arg2: !origDistType) on tile 0
            -> !origDistType{
        VPUIP.SW.Kernel.run(%arg0, %arg1, %arg2) : !origDistType, !origDistType, !origDistType
      }

    return %1: !origDistType

    // CHECK:       [[IN_SHAPECAST_0:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      {explicit_output_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]], shape = [1, 786432, 1, 1]}
    // CHECK-SAME-DAG{LITERAL}:      !VPUIP.DistributedBuffer<1x12x128x512xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME-DAG{LITERAL}:             compute_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
    // CHECK-SAME-DAG{LITERAL}:             compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:             memory_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
    // CHECK-SAME-DAG{LITERAL}:             memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>)
    // CHECK-SAME-DAG{LITERAL}:      -> !VPUIP.DistributedBuffer<1x786432x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME-DAG{LITERAL}:             compute_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]],
    // CHECK-SAME-DAG{LITERAL}:             compute_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:             memory_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]],
    // CHECK-SAME-DAG{LITERAL}:             memory_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]]}>
    // CHECK-DAG:   [[SUBVIEW_0_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 0, 0, 0] [1, 393216, 1, 1]

    // CHECK:       [[IN_SHAPECAST_1:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      {explicit_output_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]], shape = [1, 786432, 1, 1]}
    // CHECK-SAME-DAG{LITERAL}:      !VPUIP.DistributedBuffer<1x12x128x512xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME-DAG{LITERAL}:             compute_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
    // CHECK-SAME-DAG{LITERAL}:             compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:             memory_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
    // CHECK-SAME-DAG{LITERAL}:             memory_of fsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>)
    // CHECK-SAME-DAG{LITERAL}:      -> !VPUIP.DistributedBuffer<1x786432x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME-DAG{LITERAL}:             compute_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]],
    // CHECK-SAME-DAG{LITERAL}:             compute_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:             memory_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]],
    // CHECK-SAME-DAG{LITERAL}:             memory_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]]}>
    // CHECK-DAG:   [[SUBVIEW_1_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_1_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 0, 0, 0] [1, 393216, 1, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed

    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]]  = VPUIP.SubView [[OUT_BUFF]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 393216, 1, 1]

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]],
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 98304, 0, 0], [0, 196608, 0, 0], [0, 294912, 0, 0]],
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]],
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 98304, 0, 0], [0, 196608, 0, 0], [0, 294912, 0, 0]]}>,
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN,
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN,
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN,
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN,
    // CHECK:                   !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[SW_KERNEL]]#0, [[SW_KERNEL]]#1
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 12, 128, 512]}

    // CHECK:           return [[OUT_SHAPECAST]]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Round(memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "round_fp16.cpp", VPU.kernel_entry = "round_fp16"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x320x64x64xf16, #NHWC, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]],
                                compute_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]],
                                memory_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]],
                                memory_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]]}>

// CHECK-LABEL:   @BalanceTileRoundOp2
func.func @BalanceTileRoundOp2(%input: !Distributed) -> !Distributed {

    %0 = VPURT.AllocDistributed -> !Distributed
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32 : 1, 0, 0>} @VPU.SW::@builtin_Round
        inputs(%input as %arg2: !Distributed)
        outputs(%0 as %arg3:!Distributed) on tile 0
        -> !Distributed{
        VPUIP.SW.Kernel.run(%arg2, %arg3): !Distributed, !Distributed
        }

    return %1: !Distributed

    // CHECK:       [[IN_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 225280, 0], [0, 0, 450560, 0], [0, 0, 675840, 0], [0, 0, 901120, 0], [0, 0, 1105920, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 204800, 1], [1, 1, 204800, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 1, 1310720, 1]
    // CHECK-DAG:   [[SUBVIEW_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 675840, 0] [1, 1, 634880, 1]
    // CHECK-DAG:   [[SUBVIEW_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 0, 0] [1, 1, 675840, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 675840, 0] [1, 1, 634880, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 1, 675840, 1]

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 0, 112640, 0], [0, 0, 225280, 0], [0, 0, 337920, 0], [0, 0, 450560, 0], [0, 0, 563200, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 0, 112640, 0], [0, 0, 225280, 0], [0, 0, 337920, 0], [0, 0, 450560, 0], [0, 0, 563200, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x675840x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x675840x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x634880x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x634880x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 320, 64, 64]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Exp(memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "activation_exp.cpp", VPU.kernel_entry = "activation_exp"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x320x64x64xf16, #NHWC, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]],
                                compute_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]],
                                memory_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]],
                                memory_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]]}>

// CHECK-LABEL:   @BalanceTileExp
func.func @BalanceTileExp(%input: !Distributed) -> !Distributed {

    %0 = VPURT.AllocDistributed -> !Distributed
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32 : 1, 0, 0>} @VPU.SW::@builtin_Exp
        inputs(%input as %arg2: !Distributed)
        outputs(%0 as %arg3: !Distributed) on tile 0
        -> !Distributed{
        VPUIP.SW.Kernel.run(%arg2, %arg3): !Distributed, !Distributed
        }

    return %1: !Distributed

    // CHECK:       [[IN_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 225280, 0], [0, 0, 450560, 0], [0, 0, 675840, 0], [0, 0, 901120, 0], [0, 0, 1105920, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 204800, 1], [1, 1, 204800, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 1, 1310720, 1]
    // CHECK-DAG:   [[SUBVIEW_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 675840, 0] [1, 1, 634880, 1]
    // CHECK-DAG:   [[SUBVIEW_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 0, 0] [1, 1, 675840, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 675840, 0] [1, 1, 634880, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 1, 675840, 1]

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 0, 112640, 0], [0, 0, 225280, 0], [0, 0, 337920, 0], [0, 0, 450560, 0], [0, 0, 563200, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 0, 112640, 0], [0, 0, 225280, 0], [0, 0, 337920, 0], [0, 0, 450560, 0], [0, 0, 563200, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x675840x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x675840x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x634880x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x634880x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 320, 64, 64]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Multiply(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_mul.cpp", VPU.kernel_entry = "eltwise_mul", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x13x1280x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, alignment = [1, 1, 16, 1], uniform_distributed_segments,
                compute_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
                compute_offsets =  [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]],
                memory_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
                memory_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]]}>

!Distributed1 = !VPUIP.DistributedBuffer<1x13x1x1xf16, #NHWC, @CMX_NN, {mode = "DUPLICATED", num_clusters = 6 : i64, uniform_distributed_segments,
                  compute_shapes = [[1, 13, 1, 1], [1, 13, 1, 1], [1, 13, 1, 1], [1, 13, 1, 1], [1, 13, 1, 1], [1, 13, 1, 1]],
                  compute_offsets =  [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                  memory_shapes = [[1, 13, 1, 1], [1, 13, 1, 1], [1, 13, 1, 1], [1, 13, 1, 1], [1, 13, 1, 1], [1, 13, 1, 1]],
                  memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]}>

// CHECK-LABEL:   @SkipPermuteCastMultiplyWithBroadcastInput
// CHECK-SAME:      [[INPUT_0:%.+]]: !VPUIP.DistributedBuffer<1x13x1280x4xf16, #NHWC
// CHECK-SAME:      [[INPUT_1:%.+]]: !VPUIP.DistributedBuffer<1x13x1x1xf16, #NHWC
func.func @SkipPermuteCastMultiplyWithBroadcastInput(%input1: !Distributed, %input2: !Distributed1) -> !Distributed {
    %alloc = VPURT.AllocDistributed -> !Distributed
    %ncecluster = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Multiply
        inputs(%input1 as %arg4: !Distributed, %input2 as %arg5: !Distributed1)
        outputs(%alloc as %arg6: !Distributed) on tile 0
        -> !Distributed{
        VPUIP.SW.Kernel.run(%arg4, %arg5, %arg6) : !Distributed, !Distributed1, !Distributed
      }
    return %ncecluster : !Distributed

    // CHECK-NOT:       VPUIP.PermuteCast
    // CHECK:           [[SUBVIEW_IN_1:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 0, 672, 0] [1, 13, 608, 4]
    // CHECK-SAME{LITERAL}:                {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 320, 0], [0, 0, 416, 0], [0, 0, 512, 0]], explicit_output_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4]]} :
    // CHECK-SAME:                    !VPUIP.DistributedBuffer<1x13x1280x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, alignment = [1, 1, 16, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]]}>
    // CHECK-SAME:                    to !VPUIP.DistributedBuffer<1x13x608x4xf16, {order = #NHWC, strides = [66560, 1, 52, 13]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 320, 0], [0, 0, 416, 0], [0, 0, 512, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 320, 0], [0, 0, 416, 0], [0, 0, 512, 0]]}>

    // CHECK:           [[SUBVIEW_IN_3:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 0, 0, 0] [1, 13, 672, 4]
    // CHECK-SAME{LITERAL}:                {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 336, 0], [0, 0, 448, 0], [0, 0, 560, 0]], explicit_output_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4]]} :
    // CHECK-SAME:                    !VPUIP.DistributedBuffer<1x13x1280x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, alignment = [1, 1, 16, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]]}>
    // CHECK-SAME:                    to !VPUIP.DistributedBuffer<1x13x672x4xf16, {order = #NHWC, strides = [66560, 1, 52, 13]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 336, 0], [0, 0, 448, 0], [0, 0, 560, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 336, 0], [0, 0, 448, 0], [0, 0, 560, 0]]}>

    // CHECK:    [[BUF_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x13x1280x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, alignment = [1, 1, 16, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]]}>

    // CHECK:           [[SUBVIEW_IN_4:%.+]] = VPUIP.SubView [[BUF_1]] [0, 0, 672, 0] [1, 13, 608, 4]
    // CHECK-SAME{LITERAL}:                {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 320, 0], [0, 0, 416, 0], [0, 0, 512, 0]], explicit_output_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4]]} :
    // CHECK-SAME:                    !VPUIP.DistributedBuffer<1x13x1280x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, alignment = [1, 1, 16, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]]}> to
    // CHECK-SAME:                    !VPUIP.DistributedBuffer<1x13x608x4xf16, {order = #NHWC, strides = [66560, 1, 52, 13]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 320, 0], [0, 0, 416, 0], [0, 0, 512, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 320, 0], [0, 0, 416, 0], [0, 0, 512, 0]]}>

    // CHECK:           [[SUBVIEW_IN_5:%.+]] = VPUIP.SubView [[BUF_1]] [0, 0, 0, 0] [1, 13, 672, 4]
    // CHECK-SAME{LITERAL}:                {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 336, 0], [0, 0, 448, 0], [0, 0, 560, 0]], explicit_output_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4]]} :
    // CHECK-SAME:                    !VPUIP.DistributedBuffer<1x13x1280x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, alignment = [1, 1, 16, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]]}>
    // CHECK-SAME:                    to !VPUIP.DistributedBuffer<1x13x672x4xf16, {order = #NHWC, strides = [66560, 1, 52, 13]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 336, 0], [0, 0, 448, 0], [0, 0, 560, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 336, 0], [0, 0, 448, 0], [0, 0, 560, 0]]}>

    // CHECK:               [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_Multiply
    // CHECK:                   VPUIP.SW.Kernel.run
    // CHECK-SAME:                !VPUIP.DistributedBuffer<1x13x672x4xf16, {order = #NHWC, strides = [66560, 1, 52, 13]}, @CMX_NN
    // CHECK-SAME:                !VPUIP.DistributedBuffer<1x13x1x1xf16, #NHWC, @CMX_NN
    // CHECK-SAME:                !VPUIP.DistributedBuffer<1x13x672x4xf16, {order = #NHWC, strides = [66560, 1, 52, 13]}, @CMX_NN
    // CHECK:                   VPUIP.SW.Kernel.run
    // CHECK-SAME:                !VPUIP.DistributedBuffer<1x13x608x4xf16, {order = #NHWC, strides = [66560, 1, 52, 13]}, @CMX_NN
    // CHECK-SAME:                !VPUIP.DistributedBuffer<1x13x1x1xf16, #NHWC, @CMX_NN
    // CHECK-SAME:                !VPUIP.DistributedBuffer<1x13x608x4xf16, {order = #NHWC, strides = [66560, 1, 52, 13]}, @CMX_NN

    // CHECK:    [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[SW_KERNEL]]#0, [[SW_KERNEL]]#1 : !VPUIP.DistributedBuffer<1x13x672x4xf16, {order = #NHWC, strides = [66560, 1, 52, 13]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 336, 0], [0, 0, 448, 0], [0, 0, 560, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 112, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 336, 0], [0, 0, 448, 0], [0, 0, 560, 0]]}>,
    // CHECK-SAME:                    !VPUIP.DistributedBuffer<1x13x608x4xf16, {order = #NHWC, strides = [66560, 1, 52, 13]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 320, 0], [0, 0, 416, 0], [0, 0, 512, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 112, 4], [1, 13, 112, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4], [1, 13, 96, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 112, 0], [0, 0, 224, 0], [0, 0, 320, 0], [0, 0, 416, 0], [0, 0, 512, 0]]}>)
    // CHECK-SAME:                    outputs([[BUF_1]] : !VPUIP.DistributedBuffer<1x13x1280x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, alignment = [1, 1, 16, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]]}>)
    // CHECK-SAME:                    -> !VPUIP.DistributedBuffer<1x13x1280x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, alignment = [1, 1, 16, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]],
    // CHECK-SAME{LITERAL}:                memory_shapes = [[1, 13, 224, 4], [1, 13, 224, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4], [1, 13, 208, 4]],
    // CHECK-SAME{LITERAL}:                memory_offsets = [[0, 0, 0, 0], [0, 0, 224, 0], [0, 0, 448, 0], [0, 0, 656, 0], [0, 0, 864, 0], [0, 0, 1072, 0]]}>
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
module @VPU.SW {
    func.func nested @builtin_Clamp(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i64, i64) attributes {VPU.kernel_code = "activation_clamp.cpp", VPU.kernel_entry = "activation_clamp", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!origDistType = !VPUIP.DistributedBuffer<1x4096x30x4xf16, #NHWC, @CMX_NN, {
                    mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
                    compute_shapes = [[1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4]],
                    compute_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0], [0, 0, 15, 0], [0, 0, 20, 0], [0, 0, 25, 0]],
                    memory_shapes = [[1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4]],
                    memory_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0], [0, 0, 15, 0], [0, 0, 20, 0], [0, 0, 25, 0]]}>

func.func @BalanceTileClamp(%input: !origDistType)
        -> !origDistType {

    %0 = VPURT.AllocDistributed -> !origDistType

    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Clamp
                inputs(%input as %arg4: !origDistType)
                outputs(%0 as %arg5: !origDistType) on tile 0
                -> !origDistType{
        VPUIP.SW.Kernel.run {attrs = [-1.000000e+00, 1.000000e+00]}(%arg4, %arg5) : !origDistType, !origDistType
      }

    return %1: !origDistType

    // CHECK:       [[IN_SHAPECAST_0:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 81920, 0], [0, 0, 163840, 0], [0, 0, 245760, 0], [0, 0, 327680, 0], [0, 0, 409600, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 1, 81920, 1], [1, 1, 81920, 1], [1, 1, 81920, 1], [1, 1, 81920, 1], [1, 1, 81920, 1], [1, 1, 81920, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 1, 491520, 1]

    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 0, 245760, 0] [1, 1, 245760, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 0, 0, 0] [1, 1, 245760, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed

    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 245760, 0] [1, 1, 245760, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 1, 245760, 1]

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 1, 40960, 1], [1, 1, 40960, 1], [1, 1, 40960, 1], [1, 1, 40960, 1], [1, 1, 40960, 1], [1, 1, 40960, 1]],
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 0, 40960, 0], [0, 0, 81920, 0], [0, 0, 122880, 0], [0, 0, 163840, 0], [0, 0, 204800, 0]],
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 1, 40960, 1], [1, 1, 40960, 1], [1, 1, 40960, 1], [1, 1, 40960, 1], [1, 1, 40960, 1], [1, 1, 40960, 1]],
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 0, 40960, 0], [0, 0, 81920, 0], [0, 0, 122880, 0], [0, 0, 163840, 0], [0, 0, 204800, 0]]}>
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK:                   !VPUIP.DistributedBuffer<1x1x245760x1xf16, {order = #NHWC, strides = [491520, 1, 1, 1]}, @CMX_NN
    // CHECK:                   !VPUIP.DistributedBuffer<1x1x245760x1xf16, {order = #NHWC, strides = [491520, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK:                   !VPUIP.DistributedBuffer<1x1x245760x1xf16, {order = #NHWC, strides = [491520, 1, 1, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[SW_KERNEL]]#0, [[SW_KERNEL]]#1

    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0], [0, 0, 15, 0], [0, 0, 20, 0], [0, 0, 25, 0]],
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4], [1, 4096, 5, 4]],
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 4096, 30, 4]}

    // CHECK:           return [[OUT_SHAPECAST]]
}


// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module @VPU.SW {
    func.func nested @builtin_Multiply(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_mul.cpp", VPU.kernel_entry = "eltwise_mul", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!origDistType = !VPUIP.DistributedBuffer<1x28x1x211xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 14, 1, 211], [1, 14, 1, 211]],
                                compute_offsets = [[0, 0, 0, 0], [0, 14, 0, 0]],
                                memory_shapes = [[1, 14, 1, 211], [1, 14, 1, 211]],
                                memory_offsets = [[0, 0, 0, 0], [0, 14, 0, 0]]}>

func.func @BalanceTileMultiplyForShaveAddressNotAligned(%input0: !origDistType, %input1: !origDistType)
        -> !origDistType {

    %0 = VPURT.AllocDistributed -> !origDistType
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Multiply inputs(
                %input0 as %arg0: !origDistType,
                %input1 as %arg1: !origDistType)
                outputs(%0 as %arg2: !origDistType) on tile 0
                -> !origDistType{
        VPUIP.SW.Kernel.run(%arg0, %arg1, %arg2) : !origDistType, !origDistType, !origDistType
      }

    return %1: !origDistType

    // CHECK:       [[IN_SHAPECAST_0:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 2954, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 2954, 1, 1], [1, 2954, 1, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 3108, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 2976, 0, 0] [1, 2932, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 0, 0, 0] [1, 2976, 1, 1]

    // CHECK:       [[IN_SHAPECAST_1:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 2954, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 2954, 1, 1], [1, 2954, 1, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 3108, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_1_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 2976, 0, 0] [1, 2932, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_1_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 0, 0, 0] [1, 2976, 1, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 2976, 0, 0] [1, 2932, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 2976, 1, 1]

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 1466, 1, 1], [1, 1466, 1, 1]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 1466, 0, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 1466, 1, 1], [1, 1466, 1, 1]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 1466, 0, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x2976x1x1xf16, {order = #NCHW, strides = [5908, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x2976x1x1xf16, {order = #NCHW, strides = [5908, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x2976x1x1xf16, {order = #NCHW, strides = [5908, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x2932x1x1xf16, {order = #NCHW, strides = [5908, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x2932x1x1xf16, {order = #NCHW, strides = [5908, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x2932x1x1xf16, {order = #NCHW, strides = [5908, 1, 1, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 14, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 14, 1, 211], [1, 14, 1, 211]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 28, 1, 211]

    // CHECK:       return  [[OUT_SHAPECAST]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MVN1SumOp(memref<*xf16, @CMX_NN>, memref<*xf32, @CMX_NN>, i1, i1) attributes {VPU.kernel_code = "mvn1_sum.cpp", VPU.kernel_entry = "mvn1_sum"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!InDistributed = !VPUIP.DistributedBuffer<1x62x21845x1xf16, #NCHW, @CMX_NN, {
                  mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                  compute_shapes = [[1, 16, 21845, 1], [1, 16, 21845, 1], [1, 15, 21845, 1], [1, 15, 21845, 1]],
                  compute_offsets =  [[0, 0, 0, 0], [0, 16, 0, 0], [0, 32, 0, 0], [0, 47, 0, 0]],
                  memory_shapes = [[1, 16, 21845, 1], [1, 16, 21845, 1], [1, 15, 21845, 1], [1, 15, 21845, 1]],
                  memory_offsets = [[0, 0, 0, 0], [0, 16, 0, 0], [0, 32, 0, 0], [0, 47, 0, 0]]}>

!OutDistributed = !VPUIP.DistributedBuffer<1x62x1x2xf32, #NCHW, @CMX_NN, {
                   mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                   compute_shapes = [[1, 16, 1, 2], [1, 16, 1, 2], [1, 15, 1, 2], [1, 15, 1, 2]],
                   compute_offsets =  [[0, 0, 0, 0], [0, 16, 0, 0], [0, 32, 0, 0], [0, 47, 0, 0]],
                   memory_shapes = [[1, 16, 1, 2], [1, 16, 1, 2], [1, 15, 1, 2], [1, 15, 1, 2]],
                   memory_offsets = [[0, 0, 0, 0], [0, 16, 0, 0], [0, 32, 0, 0], [0, 47, 0, 0]]}>

func.func @TileClusterMVN1SumWithSOK() -> !OutDistributed {
    %0 = VPURT.AllocDistributed -> !InDistributed
    %1 = VPURT.AllocDistributed -> !OutDistributed
    %2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN1SumOp
                inputs(%0 as %arg1: !InDistributed)
                outputs(%1 as %arg2: !OutDistributed) on tile 0
                -> !OutDistributed{
          VPUIP.SW.Kernel.run {attrs = [false, true]}(%arg1, %arg2) : !InDistributed, !OutDistributed
        }

    return %2: !OutDistributed

    // CHECK:     [[INPUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x62x21845x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 16, 21845, 1], [1, 16, 21845, 1], [1, 15, 21845, 1], [1, 15, 21845, 1]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 16, 0, 0], [0, 32, 0, 0], [0, 47, 0, 0]],

    // CHECK:     [[INPUT_0:%.+]] = VPUIP.SubView [[INPUT]] [0, 32, 0, 0] [1, 30, 21845, 1]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 8, 21845, 1], [1, 8, 21845, 1], [1, 7, 21845, 1], [1, 7, 21845, 1]]

    // CHECK:     [[INPUT_1:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 0] [1, 32, 21845, 1]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 8, 21845, 1], [1, 8, 21845, 1], [1, 8, 21845, 1], [1, 8, 21845, 1]]

    // CHECK:     [[OUTPUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x62x1x2xf32, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 16, 1, 2], [1, 16, 1, 2], [1, 15, 1, 2], [1, 15, 1, 2]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 16, 0, 0], [0, 32, 0, 0], [0, 47, 0, 0]],

    // CHECK:     [[OUTPUT_0:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 32, 0, 0] [1, 30, 1, 2]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 8, 1, 2], [1, 8, 1, 2], [1, 7, 1, 2], [1, 7, 1, 2]]

    // CHECK:     [[OUTPUT_1:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 0, 0] [1, 32, 1, 2]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 8, 1, 2], [1, 8, 1, 2], [1, 8, 1, 2], [1, 8, 1, 2]]

    // CHECK:     [[MVN1SUM:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN1SumOp
    // CHECK-SAME:    inputs([[INPUT_1]] as [[ARG_0:[^:]+]]: !VPUIP.DistributedBuffer<1x32x21845x1xf16, {order = #NCHW, strides = [1354390, 21845, 1, 1]}, @CMX_NN
    // CHECK-SAME:           [[INPUT_0]] as [[ARG_1:[^:]+]]: !VPUIP.DistributedBuffer<1x30x21845x1xf16, {order = #NCHW, strides = [1354390, 21845, 1, 1]}, @CMX_NN
    // CHECK-SAME:    outputs([[OUTPUT_1]] as [[ARG_2:[^:]+]]: !VPUIP.DistributedBuffer<1x32x1x2xf32, {order = #NCHW, strides = [124, 2, 2, 1]}, @CMX_NN
    // CHECK-SAME:            [[OUTPUT_0]] as [[ARG_3:[^:]+]]: !VPUIP.DistributedBuffer<1x30x1x2xf32, {order = #NCHW, strides = [124, 2, 2, 1]}, @CMX_NN
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [false, true]}([[ARG_0]], [[ARG_2]])
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [false, true]}([[ARG_1]], [[ARG_3]])
    // CHECK:     }

    // CHECK:     [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[MVN1SUM]]#0, [[MVN1SUM]]#1
    // CHECK:     return [[CONCAT]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MVN1SumOp(memref<*xf16, @CMX_NN>, memref<*xf32, @CMX_NN>, i1, i1) attributes {VPU.kernel_code = "mvn1_sum.cpp", VPU.kernel_entry = "mvn1_sum"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!InDistributed = !VPUIP.DistributedBuffer<1x62x21845x1xf16, #NHWC, @CMX_NN, {
                  mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                  compute_shapes = [[1, 62, 5462, 1], [1, 62, 5461, 1], [1, 62, 5461, 1], [1, 62, 5461, 1]],
                  compute_offsets =  [[0, 0, 0, 0], [0, 0, 5462, 0], [0, 0, 10923, 0], [0, 0, 16384, 0]],
                  memory_shapes = [[1, 62, 5462, 1], [1, 62, 5461, 1], [1, 62, 5461, 1], [1, 62, 5461, 1]],
                  memory_offsets = [[0, 0, 0, 0], [0, 0, 5462, 0], [0, 0, 10923, 0], [0, 0, 16384, 0]]}>

!OutDistributed = !VPUIP.DistributedBuffer<1x62x8x2xf32, #NHWC, @CMX_NN, {
                   mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                   compute_shapes = [[1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2]],
                   compute_offsets =  [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 6, 0]],
                   memory_shapes = [[1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2]],
                   memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 6, 0]]}>

func.func @TileClusterMVN1SumWithSOH() -> !OutDistributed {
    %0 = VPURT.AllocDistributed -> !InDistributed
    %1 = VPURT.AllocDistributed -> !OutDistributed
    %2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN1SumOp
                inputs(%0 as %arg1: !InDistributed)
                outputs(%1 as %arg2: !OutDistributed) on tile 0
                -> !OutDistributed{
          VPUIP.SW.Kernel.run {attrs = [false, true]}(%arg1, %arg2) : !InDistributed, !OutDistributed
          }
    return %2: !OutDistributed

    // CHECK:     [[INPUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x62x21845x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 62, 5462, 1], [1, 62, 5461, 1], [1, 62, 5461, 1], [1, 62, 5461, 1]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 5462, 0], [0, 0, 10923, 0], [0, 0, 16384, 0]],

    // CHECK:     [[INPUT_0:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 10924, 0] [1, 62, 10921, 1]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 62, 2731, 1], [1, 62, 2730, 1], [1, 62, 2730, 1], [1, 62, 2730, 1]]

    // CHECK:     [[INPUT_1:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 0] [1, 62, 10924, 1]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 62, 2731, 1], [1, 62, 2731, 1], [1, 62, 2731, 1], [1, 62, 2731, 1]]

    // CHECK:     [[OUTPUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x62x8x2xf32, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 6, 0]],

    // CHECK:     [[OUTPUT_0:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 4, 0] [1, 62, 4, 2]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2]]

    // CHECK:     [[OUTPUT_1:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 0, 0] [1, 62, 4, 2]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2]]

    // CHECK:     [[MVN1SUM:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN1SumOp
    // CHECK-SAME:    inputs([[INPUT_1]] as [[ARG_0:[^:]+]]: !VPUIP.DistributedBuffer<1x62x10924x1xf16, {order = #NHWC, strides = [1354390, 1, 62, 62]}, @CMX_NN
    // CHECK-SAME:           [[INPUT_0]] as [[ARG_1:[^:]+]]: !VPUIP.DistributedBuffer<1x62x10921x1xf16, {order = #NHWC, strides = [1354390, 1, 62, 62]}, @CMX_NN
    // CHECK-SAME:    outputs([[OUTPUT_1]] as [[ARG_2:[^:]+]]: !VPUIP.DistributedBuffer<1x62x4x2xf32, {order = #NHWC, strides = [992, 1, 124, 62]}, @CMX_NN
    // CHECK-SAME:            [[OUTPUT_0]] as [[ARG_3:[^:]+]]: !VPUIP.DistributedBuffer<1x62x4x2xf32, {order = #NHWC, strides = [992, 1, 124, 62]}, @CMX_NN
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [false, true]}([[ARG_0]], [[ARG_2]])
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [false, true]}([[ARG_1]], [[ARG_3]])
    // CHECK:     }

    // CHECK:     [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[MVN1SUM]]#0, [[MVN1SUM]]#1
    // CHECK:     return [[CONCAT]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MVN1SumOp(memref<*xf16, @CMX_NN>, memref<*xf32, @CMX_NN>, i1, i1) attributes {VPU.kernel_code = "mvn1_sum.cpp", VPU.kernel_entry = "mvn1_sum"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!InDistributed = !VPUIP.DistributedBuffer<1x62x21843x1xf16, #NHWC, @CMX_NN, {
                  mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                  compute_shapes = [[1, 62, 5461, 1], [1, 62, 5461, 1], [1, 62, 5461, 1], [1, 62, 5460, 1]],
                  compute_offsets =  [[0, 0, 0, 0], [0, 0, 5461, 0], [0, 0, 10922, 0], [0, 0, 16383, 0]],
                  memory_shapes = [[1, 62, 5461, 1], [1, 62, 5461, 1], [1, 62, 5461, 1], [1, 62, 5460, 1]],
                  memory_offsets = [[0, 0, 0, 0], [0, 0, 5461, 0], [0, 0, 10922, 0], [0, 0, 16383, 0]]}>

!OutDistributed = !VPUIP.DistributedBuffer<1x62x8x2xf32, #NHWC, @CMX_NN, {
                   mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                   compute_shapes = [[1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2]],
                   compute_offsets =  [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 6, 0]],
                   memory_shapes = [[1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2]],
                   memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 6, 0]]}>

func.func @TileClusterMVN1SumWithSOHSmallRemVal() -> !OutDistributed {
    %0 = VPURT.AllocDistributed -> !InDistributed
    %1 = VPURT.AllocDistributed -> !OutDistributed
    %2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN1SumOp
                inputs(%0 as %arg1: !InDistributed)
                outputs(%1 as %arg2: !OutDistributed) on tile 0
                -> !OutDistributed{
          VPUIP.SW.Kernel.run {attrs = [false, true]}(%arg1, %arg2) : !InDistributed, !OutDistributed
          }

    return %2: !OutDistributed

    // CHECK:     [[INPUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x62x21843x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 62, 5461, 1], [1, 62, 5461, 1], [1, 62, 5461, 1], [1, 62, 5460, 1]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 5461, 0], [0, 0, 10922, 0], [0, 0, 16383, 0]],

    // CHECK:     [[INPUT_0:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 10920, 0] [1, 62, 10923, 1]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 62, 2731, 1], [1, 62, 2731, 1], [1, 62, 2731, 1], [1, 62, 2730, 1]]

    // CHECK:     [[INPUT_1:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 0] [1, 62, 10920, 1]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 62, 2730, 1], [1, 62, 2730, 1], [1, 62, 2730, 1], [1, 62, 2730, 1]]

    // CHECK:     [[OUTPUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x62x8x2xf32, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 6, 0]],

    // CHECK:     [[OUTPUT_0:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 4, 0] [1, 62, 4, 2]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2]]

    // CHECK:     [[OUTPUT_1:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 0, 0] [1, 62, 4, 2]
    // CHECK-SAME{LITERAL}:                explicit_output_shapes = [[1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2]]

    // CHECK:     [[MVN1SUM:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN1SumOp
    // CHECK-SAME:    inputs([[INPUT_1]] as [[ARG_0:[^:]+]]: !VPUIP.DistributedBuffer<1x62x10920x1xf16, {order = #NHWC, strides = [1354266, 1, 62, 62]}, @CMX_NN
    // CHECK-SAME:           [[INPUT_0]] as [[ARG_1:[^:]+]]: !VPUIP.DistributedBuffer<1x62x10923x1xf16, {order = #NHWC, strides = [1354266, 1, 62, 62]}, @CMX_NN
    // CHECK-SAME:    outputs([[OUTPUT_1]] as [[ARG_2:[^:]+]]: !VPUIP.DistributedBuffer<1x62x4x2xf32, {order = #NHWC, strides = [992, 1, 124, 62]}, @CMX_NN
    // CHECK-SAME:            [[OUTPUT_0]] as [[ARG_3:[^:]+]]: !VPUIP.DistributedBuffer<1x62x4x2xf32, {order = #NHWC, strides = [992, 1, 124, 62]}, @CMX_NN
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [false, true]}([[ARG_0]], [[ARG_2]])
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [false, true]}([[ARG_1]], [[ARG_3]])
    // CHECK:     }

    // CHECK:     [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[MVN1SUM]]#0, [[MVN1SUM]]#1
    // CHECK:     return [[CONCAT]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MVN1SumOp(memref<*xf16, @CMX_NN>, memref<*xf32, @CMX_NN>, i1, i1) attributes {VPU.kernel_code = "mvn1_sum.cpp", VPU.kernel_entry = "mvn1_sum"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!InDistributed = !VPUIP.DistributedBuffer<1x62x21845x1xf16, #NHWC, @CMX_NN, {
                  mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
                  compute_shapes = [[1, 62, 21845, 1], [1, 62, 21845, 1], [1, 62, 21845, 1], [1, 62, 21845, 1]],
                  compute_offsets =  [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                  memory_shapes = [[1, 62, 21845, 1], [1, 62, 21845, 1], [1, 62, 21845, 1], [1, 62, 21845, 1]],
                  memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]}>

!OutDistributed = !VPUIP.DistributedBuffer<1x62x2x2xf32, #NHWC, @CMX_NN, {
                   mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
                   compute_shapes = [[1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2]],
                   compute_offsets =  [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                   memory_shapes = [[1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2]],
                   memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]}>

func.func @TileClusterMVN1SumWithClustering() -> !OutDistributed {
    %0 = VPURT.AllocDistributed -> !InDistributed
    %1 = VPURT.AllocDistributed -> !OutDistributed
    %2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN1SumOp
                inputs(%0 as %arg1: !InDistributed)
                outputs(%1 as %arg2: !OutDistributed) on tile 0
                -> !OutDistributed{
          VPUIP.SW.Kernel.run {attrs = [false, true]}(%arg1, %arg2) : !InDistributed, !OutDistributed
          }

    return %2: !OutDistributed

    // CHECK:     [[INPUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x62x21845x1xf16, #NHWC, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 62, 21845, 1], [1, 62, 21845, 1], [1, 62, 21845, 1], [1, 62, 21845, 1]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]

    // CHECK:     [[INPUT_0:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 10922, 0] [1, 62, 10923, 1]
    // CHECK-SAME:                    to !VPUIP.DistributedBuffer<1x62x10923x1xf16, {order = #NHWC, strides = [1354390, 1, 62, 62]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 62, 10923, 1], [1, 62, 10923, 1], [1, 62, 10923, 1], [1, 62, 10923, 1]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]

    // CHECK:     [[INPUT_1:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 0] [1, 62, 10922, 1]
    // CHECK-SAME:                    to !VPUIP.DistributedBuffer<1x62x10922x1xf16, {order = #NHWC, strides = [1354390, 1, 62, 62]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 62, 10922, 1], [1, 62, 10922, 1], [1, 62, 10922, 1], [1, 62, 10922, 1]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]

    // CHECK:     [[OUTPUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x62x2x2xf32, #NHWC, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2], [1, 62, 2, 2]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],

    // CHECK:     [[OUTPUT_0:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 1, 0] [1, 62, 1, 2]
    // CHECK-SAME:                    to !VPUIP.DistributedBuffer<1x62x1x2xf32, {order = #NHWC, strides = [248, 1, 124, 62]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]

    // CHECK:     [[OUTPUT_1:%.+]] = VPUIP.SubView [[OUTPUT]] [0, 0, 0, 0] [1, 62, 1, 2]
    // CHECK-SAME:                    to !VPUIP.DistributedBuffer<1x62x1x2xf32, {order = #NHWC, strides = [248, 1, 124, 62]}, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                compute_shapes = [[1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2], [1, 62, 1, 2]],
    // CHECK-SAME{LITERAL}:                compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]

    // CHECK:     [[MVN1SUM:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN1SumOp
    // CHECK-SAME:    inputs([[INPUT_1]] as [[ARG_0:[^:]+]]: !VPUIP.DistributedBuffer<1x62x10922x1xf16, {order = #NHWC, strides = [1354390, 1, 62, 62]}, @CMX_NN
    // CHECK-SAME:           [[INPUT_0]] as [[ARG_1:[^:]+]]: !VPUIP.DistributedBuffer<1x62x10923x1xf16, {order = #NHWC, strides = [1354390, 1, 62, 62]}, @CMX_NN
    // CHECK-SAME:    outputs([[OUTPUT_1]] as [[ARG_2:[^:]+]]: !VPUIP.DistributedBuffer<1x62x1x2xf32, {order = #NHWC, strides = [248, 1, 124, 62]}, @CMX_NN
    // CHECK-SAME:            [[OUTPUT_0]] as [[ARG_3:[^:]+]]: !VPUIP.DistributedBuffer<1x62x1x2xf32, {order = #NHWC, strides = [248, 1, 124, 62]}, @CMX_NN
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [false, true]}([[ARG_0]], [[ARG_2]])
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [false, true]}([[ARG_1]], [[ARG_3]])
    // CHECK:     }

    // CHECK:     [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[MVN1SUM]]#0, [[MVN1SUM]]#1
    // CHECK:     return [[CONCAT]]
}


// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MVN1SumOp(memref<*xf16, @CMX_NN>, memref<*xf32, @CMX_NN>, i1, i1) attributes {VPU.kernel_code = "mvn1_sum.cpp", VPU.kernel_entry = "mvn1_sum"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @NotTileDimWMVN1Sum
// CHECK-SAME:    [[INPUT:%.+]]: memref<1x512x683x1xf16, {order = #NHWC}, @CMX_NN>
func.func @NotTileDimWMVN1Sum(%arg0 : memref<1x512x683x1xf16, {order = #NHWC}, @CMX_NN>) -> memref<1x512x1x2xf32, {order = #NHWC}, @CMX_NN> {
    %alloc = memref.alloc() : memref<1x512x1x2xf32, {order = #NHWC}, @CMX_NN>
    %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MVN1SumOp inputs(%arg0 as %arg2: memref<1x512x683x1xf16, {order = #NHWC}, @CMX_NN>) outputs(%alloc as %arg3: memref<1x512x1x2xf32, {order = #NHWC}, @CMX_NN>) on tile 0 -> memref<1x512x1x2xf32, {order = #NHWC}, @CMX_NN>{
      VPUIP.SW.Kernel.run {attrs = [false, true]}(%arg2, %arg3) : memref<1x512x683x1xf16, {order = #NHWC}, @CMX_NN>, memref<1x512x1x2xf32, {order = #NHWC}, @CMX_NN>
    }

    return %results : memref<1x512x1x2xf32, {order = #NHWC}, @CMX_NN>

    // CHECK: [[SUBVIEW_0:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 0] [1, 256, 683, 1] : memref<1x512x683x1xf16, {order = #NHWC}, @CMX_NN> to memref<1x256x683x1xf16, {order = #NHWC, strides = [349696, 1, 512, 512]}, @CMX_NN>
    // CHECK: [[ALLOC_0:%.+]] = memref.alloc() : memref<1x256x683x1xf16, {order = #NHWC}, @CMX_NN>
    // CHECK: [[COPY_0:%.+]] = VPUIP.Copy inputs([[SUBVIEW_0]] : memref<1x256x683x1xf16, {order = #NHWC, strides = [349696, 1, 512, 512]}, @CMX_NN>) outputs([[ALLOC_0]] : memref<1x256x683x1xf16, {order = #NHWC}, @CMX_NN>) -> memref<1x256x683x1xf16, {order = #NHWC}, @CMX_NN>
    // CHECK: [[ALLOC_1:%.+]] = memref.alloc() : memref<1x256x1x2xf32, {order = #NHWC}, @CMX_NN>
    // CHECK: [[SUBVIEW_1:%.+]] = VPUIP.SubView [[INPUT]] [0, 256, 0, 0] [1, 256, 683, 1] : memref<1x512x683x1xf16, {order = #NHWC}, @CMX_NN> to memref<1x256x683x1xf16, {order = #NHWC, strides = [349696, 1, 512, 512]}, @CMX_NN>
    // CHECK: [[ALLOC_2:%.+]] = memref.alloc() : memref<1x256x683x1xf16, {order = #NHWC}, @CMX_NN>
    // CHECK: [[COPY_1:%.+]] = VPUIP.Copy inputs([[SUBVIEW_1]] : memref<1x256x683x1xf16, {order = #NHWC, strides = [349696, 1, 512, 512]}, @CMX_NN>) outputs([[ALLOC_2]] : memref<1x256x683x1xf16, {order = #NHWC}, @CMX_NN>) -> memref<1x256x683x1xf16, {order = #NHWC}, @CMX_NN>
    // CHECK: [[ALLOC_3:%.+]] = memref.alloc() : memref<1x256x1x2xf32, {order = #NHWC}, @CMX_NN>

    // CHECK: [[MVN1SUM:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MVN1SumOp inputs([[COPY_0]] as [[ARG_1:[^:]+]]: memref<1x256x683x1xf16, {order = #NHWC}, @CMX_NN>, [[COPY_1]] as [[ARG_2:[^:]+]]: memref<1x256x683x1xf16, {order = #NHWC}, @CMX_NN>) outputs([[ALLOC_1]] as [[ARG_3:[^:]+]]: memref<1x256x1x2xf32, {order = #NHWC}, @CMX_NN>, [[ALLOC_3:%.+]] as [[ARG_4:[^:]+]]: memref<1x256x1x2xf32, {order = #NHWC}, @CMX_NN>) on tile 0 -> (memref<1x256x1x2xf32, {order = #NHWC}, @CMX_NN>, memref<1x256x1x2xf32, {order = #NHWC}, @CMX_NN>){
    // CHECK:   VPUIP.SW.Kernel.run {attrs = [false, true]}([[ARG_1]], [[ARG_3]]) : memref<1x256x683x1xf16, {order = #NHWC}, @CMX_NN>, memref<1x256x1x2xf32, {order = #NHWC}, @CMX_NN>
    // CHECK:   VPUIP.SW.Kernel.run {attrs = [false, true]}([[ARG_2]], [[ARG_4]]) : memref<1x256x683x1xf16, {order = #NHWC}, @CMX_NN>, memref<1x256x1x2xf32, {order = #NHWC}, @CMX_NN>
    // CHECK: }

    // CHECK: [[ALLOC_4:%.+]] = memref.alloc() : memref<1x512x1x2xf32, {order = #NHWC}, @CMX_NN>
    // CHECK: [[SUBVIEW_2:%.+]] = VPUIP.SubView [[ALLOC_4]] [0, 0, 0, 0] [1, 256, 1, 2] : memref<1x512x1x2xf32, {order = #NHWC}, @CMX_NN> to memref<1x256x1x2xf32, {order = #NHWC, strides = [1024, 1, 1024, 512]}, @CMX_NN>
    // CHECK: [[COPY_2:%.+]] = VPUIP.Copy inputs([[MVN1SUM]]#0 : memref<1x256x1x2xf32, {order = #NHWC}, @CMX_NN>) outputs([[SUBVIEW_2]] : memref<1x256x1x2xf32, {order = #NHWC, strides = [1024, 1, 1024, 512]}, @CMX_NN>) -> memref<1x256x1x2xf32, {order = #NHWC, strides = [1024, 1, 1024, 512]}, @CMX_NN>
    // CHECK: [[SUBVIEW_3:%.+]] = VPUIP.SubView [[ALLOC_4]] [0, 256, 0, 0] [1, 256, 1, 2] : memref<1x512x1x2xf32, {order = #NHWC}, @CMX_NN> to memref<1x256x1x2xf32, {order = #NHWC, strides = [1024, 1, 1024, 512]}, @CMX_NN>
    // CHECK: [[COPY_3:%.+]] = VPUIP.Copy inputs([[MVN1SUM]]#1 : memref<1x256x1x2xf32, {order = #NHWC}, @CMX_NN>) outputs([[SUBVIEW_3]] : memref<1x256x1x2xf32, {order = #NHWC, strides = [1024, 1, 1024, 512]}, @CMX_NN>) -> memref<1x256x1x2xf32, {order = #NHWC, strides = [1024, 1, 1024, 512]}, @CMX_NN>
    // CHECK: [[RES:%.+]] = VPUIP.ConcatView inputs([[COPY_2]], [[COPY_3]] : memref<1x256x1x2xf32, {order = #NHWC, strides = [1024, 1, 1024, 512]}, @CMX_NN>, memref<1x256x1x2xf32, {order = #NHWC, strides = [1024, 1, 1024, 512]}, @CMX_NN>) outputs([[ALLOC_4]] : memref<1x512x1x2xf32, {order = #NHWC}, @CMX_NN>) -> memref<1x512x1x2xf32, {order = #NHWC}, @CMX_NN>

    // return [[RES]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module @VPU.SW {
    func.func nested @builtin_RMS(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf32, @CMX_NN>, memref<*xf16, @CMX_NN>, f64, i64) attributes {VPU.kernel_code = "rms_norm.cpp", VPU.kernel_entry = "rms_norm", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }

  !DistributedType = !VPUIP.DistributedBuffer<
  1x1x32x6xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 4, 1],
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 8, 6], [1, 1, 8, 6], [1, 1, 8, 6], [1, 1, 8, 6]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 8, 0], [0, 0, 16, 0], [0, 0, 24, 0]],
    memory_shapes = [[1, 1, 8, 6], [1, 1, 8, 6], [1, 1, 8, 6], [1, 1, 8, 6]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 8, 0], [0, 0, 16, 0], [0, 0, 24, 0]]
  }>

  !DistributedType1 = !VPUIP.DistributedBuffer<
  1x1x1x6xf16, #NCHW, @CMX_NN, {
    mode = "DUPLICATED",
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    memory_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
  }>

  // CHECK-LABEL: @TileRMSNorm
  // CHECK-SAME:    [[INPUT:%[^:]+]]: memref<1x1x32x6xf16>
  func.func @TileRMSNorm(%arg0: memref<1x1x32x6xf16>, %arg1: memref<1x1x32x6xf16>) -> memref<1x1x32x6xf16> {
    %cst = const.Declare memref<1x1x1x6xf16> = dense<[[[[2.900700e-02, 1.399990e-02, 3.000260e-03, 1.300050e-02, 1.499940e-02, 9.002680e-03]]]]> : tensor<1x1x1x6xf16>

    %0 = VPURT.AllocDistributed -> !DistributedType
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x1x32x6xf16>)
        outputs(%0 : !DistributedType)  ->  !DistributedType

    %2 = VPURT.AllocDistributed -> !DistributedType1
    %3 = VPUIP.Copy
        inputs(%cst : memref<1x1x1x6xf16>)
        outputs(%2 : !DistributedType1)  ->  !DistributedType1

    %6 = VPURT.AllocDistributed -> !DistributedType
    %7 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_RMS
                inputs(%1 as %arg2: !DistributedType, %3 as %arg3: !DistributedType1)
                outputs(%6 as %arg4: !DistributedType) on tile 0
                -> !DistributedType{
            VPUIP.SW.Kernel.run {attrs = [9.9999997473787516E-6, 0]}(%arg2, %arg3, %arg4) : !DistributedType, !DistributedType1, !DistributedType
      }

    %alloc = memref.alloc() : memref<1x1x32x6xf16>
    %8 = VPUIP.Copy
        inputs(%7 : !DistributedType)
        outputs(%alloc : memref<1x1x32x6xf16>)  ->  memref<1x1x32x6xf16>

    %9 = VPUIP.Copy inputs(%8 : memref<1x1x32x6xf16>) outputs(%arg1 : memref<1x1x32x6xf16>) -> memref<1x1x32x6xf16>
    return %9 : memref<1x1x32x6xf16>

    // CHECK: [[CST:%.+]] = const.Declare memref<1x1x1x6xf16>

    // CHECK: [[SUBVIEW0:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 16, 0] [1, 1, 16, 6] : memref<1x1x32x6xf16> to memref<1x1x16x6xf16, {order = #NCHW, strides = [192, 192, 6, 1]}>
    // CHECK: [[ALLOC0:%.+]] = VPURT.AllocDistributed ->
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x16x6xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:   compute_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:   compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:   memory_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:   memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>
    // CHECK:    [[COPY0:%.+]] = VPUIP.Copy
    // CHECK-SAME:              inputs([[SUBVIEW0]] : memref<1x1x16x6xf16, {order = #NCHW, strides = [192, 192, 6, 1]}>)
    // CHECK-SAME:              outputs([[ALLOC0]] : !VPUIP.DistributedBuffer<1x1x16x6xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:                                  {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                         compute_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:                         compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:                         memory_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:                         memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>)

    // CHECK: [[SUBVIEW1:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 0] [1, 1, 16, 6] : memref<1x1x32x6xf16> to memref<1x1x16x6xf16, {order = #NCHW, strides = [192, 192, 6, 1]}>
    // CHECK: [[ALLOC1:%.+]] = VPURT.AllocDistributed ->
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x16x6xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:   compute_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:   compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:   memory_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:   memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>
    // CHECK:    [[COPY1:%.+]] = VPUIP.Copy
    // CHECK-SAME:               inputs([[SUBVIEW1]] : memref<1x1x16x6xf16, {order = #NCHW, strides = [192, 192, 6, 1]}>)
    // CHECK-SAME:               outputs([[ALLOC1]] : !VPUIP.DistributedBuffer<1x1x16x6xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:                                    {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                           compute_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:                           compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:                           memory_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:                           memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>)

    // CHECK: [[ALLOC2:%.+]] = VPURT.AllocDistributed ->
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x1x6xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:   compute_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]],
    // CHECK-SAME{LITERAL}:   compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    // CHECK-SAME{LITERAL}:   memory_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]],
    // CHECK-SAME{LITERAL}:   memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]}>
    // CHECK:    [[COPY2:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[CST]] : memref<1x1x1x6xf16>)
    // CHECK-SAME:     outputs([[ALLOC2]] : !VPUIP.DistributedBuffer<1x1x1x6xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:                 compute_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]], compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], memory_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]], memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]}>)

    // CHECK: [[ALLOC3:%.+]] = VPURT.AllocDistributed ->
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x1x6xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:   compute_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]],
    // CHECK-SAME{LITERAL}:   compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    // CHECK-SAME{LITERAL}:   memory_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]],
    // CHECK-SAME{LITERAL}:   memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]}>
    // CHECK:    [[COPY3:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[CST]] : memref<1x1x1x6xf16>)
    // CHECK-SAME:     outputs([[ALLOC3]] : !VPUIP.DistributedBuffer<1x1x1x6xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]], compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], memory_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]], memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]}>)

    // CHECK: [[ALLOC6:%.+]] = VPURT.AllocDistributed ->
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x16x6xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:   compute_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:   compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:   memory_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:   memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>

    // CHECK: [[ALLOC7:%.+]] = VPURT.AllocDistributed ->
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x16x6xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:   compute_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:   compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:   memory_shapes = [[1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6], [1, 1, 4, 6]],
    // CHECK-SAME{LITERAL}:   memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>

    // CHECK: [[RMS:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_RMS
    // CHECK-SAME:    inputs([[COPY1]] as [[ARG_0:[^:]+]]: !VPUIP.DistributedBuffer<1x1x16x6xf16
    // CHECK-SAME:           [[COPY3]] as [[ARG_1:[^:]+]]: !VPUIP.DistributedBuffer<1x1x1x6xf16
    // CHECK-SAME:           [[COPY0]] as [[ARG_2:[^:]+]]: !VPUIP.DistributedBuffer<1x1x16x6xf16
    // CHECK-SAME:           [[COPY2]] as [[ARG_3:[^:]+]]: !VPUIP.DistributedBuffer<1x1x1x6xf16
    // CHECK-SAME:    outputs([[ALLOC7]] as [[ARG_4:[^:]+]]: !VPUIP.DistributedBuffer<1x1x16x6xf16
    // CHECK-SAME:            [[ALLOC6]] as [[ARG_5:[^:]+]]: !VPUIP.DistributedBuffer<1x1x16x6xf16
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [9.9999997473787516E-6, 0]}([[ARG_0]], [[ARG_1]], [[ARG_4]])
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [9.9999997473787516E-6, 0]}([[ARG_2]], [[ARG_3]], [[ARG_5]])
    // CHECK:   }
    // CHECK: }
  }

// -----

// RMS kernels belonging to a Vertical Fusion region (vf_loop_index attribute) take the
// subview-only tiling path: the input is copied to CMX once and split by SubView, and the
// tiled outputs are combined by a ConcatView instead of a copy per tile.

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module @VPU.SW {
    func.func nested @builtin_RMS(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf32, @CMX_NN>, memref<*xf16, @CMX_NN>, f64, i64) attributes {VPU.kernel_code = "rms_norm.cpp", VPU.kernel_entry = "rms_norm", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }

  !DistributedType = !VPUIP.DistributedBuffer<
  1x1x32x6xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 4, 1],
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 8, 6], [1, 1, 8, 6], [1, 1, 8, 6], [1, 1, 8, 6]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 8, 0], [0, 0, 16, 0], [0, 0, 24, 0]],
    memory_shapes = [[1, 1, 8, 6], [1, 1, 8, 6], [1, 1, 8, 6], [1, 1, 8, 6]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 8, 0], [0, 0, 16, 0], [0, 0, 24, 0]]
  }>

  !DistributedType1 = !VPUIP.DistributedBuffer<
  1x1x1x6xf16, #NCHW, @CMX_NN, {
    mode = "DUPLICATED",
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    memory_shapes = [[1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
  }>

  // CHECK-LABEL: @TileRMSNormWithVF
  // CHECK-SAME:    [[INPUT:%[^:]+]]: memref<1x1x32x6xf16>
  func.func @TileRMSNormWithVF(%arg0: memref<1x1x32x6xf16>, %arg1: memref<1x1x32x6xf16>) -> memref<1x1x32x6xf16> {
    %cst = const.Declare memref<1x1x1x6xf16> = dense<[[[[2.900700e-02, 1.399990e-02, 3.000260e-03, 1.300050e-02, 1.499940e-02, 9.002680e-03]]]]> : tensor<1x1x1x6xf16>

    %0 = VPURT.AllocDistributed -> !DistributedType
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x1x32x6xf16>)
        outputs(%0 : !DistributedType)  ->  !DistributedType

    %2 = VPURT.AllocDistributed -> !DistributedType1
    %3 = VPUIP.Copy
        inputs(%cst : memref<1x1x1x6xf16>)
        outputs(%2 : !DistributedType1)  ->  !DistributedType1

    %6 = VPURT.AllocDistributed -> !DistributedType
    %7 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>, vf_loop_index = 0 : i64} @VPU.SW::@builtin_RMS
                inputs(%1 as %arg2: !DistributedType, %3 as %arg3: !DistributedType1)
                outputs(%6 as %arg4: !DistributedType) on tile 0
                -> !DistributedType{
            VPUIP.SW.Kernel.run {attrs = [9.9999997473787516E-6, 0]}(%arg2, %arg3, %arg4) : !DistributedType, !DistributedType1, !DistributedType
      }

    %alloc = memref.alloc() : memref<1x1x32x6xf16>
    %8 = VPUIP.Copy
        inputs(%7 : !DistributedType)
        outputs(%alloc : memref<1x1x32x6xf16>)  ->  memref<1x1x32x6xf16>

    %9 = VPUIP.Copy inputs(%8 : memref<1x1x32x6xf16>) outputs(%arg1 : memref<1x1x32x6xf16>) -> memref<1x1x32x6xf16>
    return %9 : memref<1x1x32x6xf16>

    // CHECK: [[CST:%.+]] = const.Declare memref<1x1x1x6xf16>

    // CHECK: [[IN_CMX:%.+]] = VPURT.AllocDistributed
    // CHECK: [[IN_COPY:%.+]] = VPUIP.Copy inputs([[INPUT]] : memref<1x1x32x6xf16>) outputs([[IN_CMX]] :
    // CHECK: [[IN_SUBVIEW0:%.+]] = VPUIP.SubView [[IN_COPY]] [0, 0, 16, 0] [1, 1, 16, 6]
    // CHECK: [[IN_SUBVIEW1:%.+]] = VPUIP.SubView [[IN_COPY]] [0, 0, 0, 0] [1, 1, 16, 6]

    // CHECK: [[GAMMA_CMX:%.+]] = VPURT.AllocDistributed
    // CHECK: [[GAMMA_COPY:%.+]] = VPUIP.Copy inputs([[CST]] : memref<1x1x1x6xf16>) outputs([[GAMMA_CMX]] :

    // CHECK: [[OUT_CMX:%.+]] = VPURT.AllocDistributed
    // CHECK: [[OUT_SUBVIEW0:%.+]] = VPUIP.SubView [[OUT_CMX]] [0, 0, 16, 0] [1, 1, 16, 6]
    // CHECK: [[OUT_SUBVIEW1:%.+]] = VPUIP.SubView [[OUT_CMX]] [0, 0, 0, 0] [1, 1, 16, 6]

    // CHECK: [[RMS:%.+]]:2 = VPUIP.SW.Kernel {{.*}}@VPU.SW::@builtin_RMS
    // CHECK-SAME:    inputs([[IN_SUBVIEW1]] as [[ARG_0:[^:]+]]: !VPUIP.DistributedBuffer<1x1x16x6xf16
    // CHECK-SAME:           [[GAMMA_COPY]] as [[ARG_1:[^:]+]]: !VPUIP.DistributedBuffer<1x1x1x6xf16
    // CHECK-SAME:           [[IN_SUBVIEW0]] as [[ARG_2:[^:]+]]: !VPUIP.DistributedBuffer<1x1x16x6xf16
    // CHECK-SAME:           [[GAMMA_COPY]] as [[ARG_3:[^:]+]]: !VPUIP.DistributedBuffer<1x1x1x6xf16
    // CHECK-SAME:    outputs([[OUT_SUBVIEW1]] as [[ARG_4:[^:]+]]: !VPUIP.DistributedBuffer<1x1x16x6xf16
    // CHECK-SAME:            [[OUT_SUBVIEW0]] as [[ARG_5:[^:]+]]: !VPUIP.DistributedBuffer<1x1x16x6xf16
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [9.9999997473787516E-6, 0]}([[ARG_0]], [[ARG_1]], [[ARG_4]])
    // CHECK:       VPUIP.SW.Kernel.run {attrs = [9.9999997473787516E-6, 0]}([[ARG_2]], [[ARG_3]], [[ARG_5]])
    // CHECK:   }

    // CHECK: [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[RMS]]#0, [[RMS]]#1
    // CHECK-SAME:    outputs([[OUT_CMX]] :
    // CHECK: [[OUT_ALLOC:%.+]] = memref.alloc() : memref<1x1x32x6xf16>
    // CHECK: [[OUT_COPY:%.+]] = VPUIP.Copy inputs([[CONCAT]]
    // CHECK-SAME:    outputs([[OUT_ALLOC]] : memref<1x1x32x6xf16>)
  }

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Interpolate(memref<*xf16, [@CMX_NN, 0]>, memref<*xsi32, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, i64, i64, i64, i64, i64, none, none, none, none, f64, none, none, i64, none) attributes {VPU.kernel_code = "interpolate.cpp", VPU.kernel_entry = "interpolate"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }

// CHECK-LABEL: func.func @NotTileInterpolateAsCMXSizeRequirementForOutputTileCopy
// CHECK-SAME:   [[INPUT0:%.+]]: memref<1x41x33x33xf16, {order = #NHWC}, [@CMX_NN, 0]>
// CHECK-SAME:   [[INPUT1:%.+]]: memref<1x1x1x129xsi32, [@CMX_NN, 0]>
// CHECK-SAME:   [[INPUT2:%.+]]: memref<1x1x1x258xf16, [@CMX_NN, 0]>
func.func @NotTileInterpolateAsCMXSizeRequirementForOutputTileCopy(%arg0: memref<1x41x33x33xf16, {order = #NHWC}, [@CMX_NN, 0]>,
                                                                   %arg1: memref<1x1x1x129xsi32, [@CMX_NN, 0]>,
                                                                   %arg2: memref<1x1x1x258xf16, [@CMX_NN, 0]>)
                                                                   -> memref<1x41x129x129xf16, {order = #NHWC}, [@CMX_NN, 0]> {
    %0 = memref.alloc() : memref<1x41x129x129xf16, {order = #NHWC}, [@CMX_NN, 0]>

    %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Interpolate
        inputs(%arg0 as %arg3: memref<1x41x33x33xf16, {order = #NHWC}, [@CMX_NN, 0]>,
               %arg1 as %arg4: memref<1x1x1x129xsi32, [@CMX_NN, 0]>,
               %arg2 as %arg5: memref<1x1x1x258xf16, [@CMX_NN, 0]>)
        outputs(%0 as %arg6: memref<1x41x129x129xf16, {order = #NHWC}, [@CMX_NN, 0]>) on tile 0 -> memref<1x41x129x129xf16, {order = #NHWC}, [@CMX_NN, 0]>{
      VPUIP.SW.Kernel.run {attrs = [9223372036854775807, 2, 2, 0, 0, [0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00], [256, 33, 33, 1], [256, 129, 129, 1], [2, 3], -7.500000e-01, [0, 0, 0, 0], [0, 0, 0, 0], 0, [1.000000e+00, 1.000000e+00]]}(%arg3, %arg4, %arg5, %arg6) : memref<1x41x33x33xf16, {order = #NHWC}, [@CMX_NN, 0]>, memref<1x1x1x129xsi32, [@CMX_NN, 0]>, memref<1x1x1x258xf16, [@CMX_NN, 0]>, memref<1x41x129x129xf16, {order = #NHWC}, [@CMX_NN, 0]>
    }

    return %results : memref<1x41x129x129xf16, {order = #NHWC}, [@CMX_NN, 0]>

    // CHECK:    [[OUTPUT_BUF:%.+]] = memref.alloc() : memref<1x41x129x129xf16, {order = #NHWC}, [@CMX_NN, 0]>
    // CHECK:    [[INTERPOLATE:%.+]] = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Interpolate inputs([[INPUT0]] as [[INNER_ARG0:[^:]+]]: memref<1x41x33x33xf16, {order = #NHWC}, [@CMX_NN, 0]>, [[INPUT1]] as [[INNER_ARG1:[^:]+]]: memref<1x1x1x129xsi32, [@CMX_NN, 0]>, [[INPUT2]] as [[INNER_ARG2:[^:]+]]: memref<1x1x1x258xf16, [@CMX_NN, 0]>) outputs([[OUTPUT_BUF]] as [[INNER_ARG3:[^:]+]]: memref<1x41x129x129xf16, {order = #NHWC}, [@CMX_NN, 0]>) on tile 0 -> memref<1x41x129x129xf16, {order = #NHWC}, [@CMX_NN, 0]>{
    // CHECK:                         VPUIP.SW.Kernel.run
    // CHECK-NOT:                     VPUIP.SW.Kernel.run
    // CHECK:    }
    // CHECK:    return [[INTERPOLATE]] : memref<1x41x129x129xf16, {order = #NHWC}, [@CMX_NN, 0]>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!DistributedBuff0 = !VPUIP.DistributedBuffer<
    1x148x90x128xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 3, 1, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 50, 90, 128], [1, 49, 90, 128], [1, 49, 90, 128]],
    compute_offsets = [[0, 0, 0, 0], [0, 50, 0, 0], [0, 99, 0, 0]],
    memory_shapes = [[1, 50, 90, 128], [1, 49, 90, 128], [1, 49, 90, 128]],
    memory_offsets = [[0, 0, 0, 0], [0, 50, 0, 0], [0, 99, 0, 0]]
}>

!DistributedBuff1 = !VPUIP.DistributedBuffer<
    1x148x90x128xsi4, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 3, 1, 1],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 50, 90, 128], [1, 49, 90, 128], [1, 49, 90, 128]],
    compute_offsets = [[0, 0, 0, 0], [0, 50, 0, 0], [0, 99, 0, 0]],
    memory_shapes = [[1, 50, 90, 128], [1, 49, 90, 128], [1, 49, 90, 128]],
    memory_offsets = [[0, 0, 0, 0], [0, 50, 0, 0], [0, 99, 0, 0]]
}>

module @VPU.SW {
    func.func nested @builtin_Convert(memref<*xf16, @CMX_NN>, memref<*xsi4, @CMX_NN>) attributes {VPU.kernel_code = "convert.cpp", VPU.kernel_entry = "convert", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

  // CHECK-LABEL: @TileConvertWithI4Output
  // CHECK-SAME:    [[INPUT:%.+]]: memref<1x148x90x128xf16>
func.func @TileConvertWithI4Output(%arg0: memref<1x148x90x128xf16>) -> memref<1x148x90x128xsi4> {
    %0 = VPURT.AllocDistributed -> !DistributedBuff0
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x148x90x128xf16>)
        outputs(%0 : !DistributedBuff0) -> !DistributedBuff0

    %2 = VPURT.AllocDistributed -> !DistributedBuff1
    %3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Convert
                inputs(%1 as %arg5: !DistributedBuff0)
                outputs(%2 as %arg6: !DistributedBuff1) on tile 0
                -> !DistributedBuff1{
        VPUIP.SW.Kernel.run(%arg5, %arg6) : !DistributedBuff0, !DistributedBuff1
      }

    %4 = memref.alloc() : memref<1x148x90x128xsi4>
    %5 = VPUIP.Copy
        inputs(%3 : !DistributedBuff1)
        outputs(%4 : memref<1x148x90x128xsi4>) -> memref<1x148x90x128xsi4>
    return %5: memref<1x148x90x128xsi4>

    // CHECK: [[IN_COPY_OUT:%.+]] = VPURT.AllocDistributed
    // CHECK:   -> !VPUIP.DistributedBuffer<1x148x90x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 50, 90, 128], [1, 49, 90, 128], [1, 49, 90, 128]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 50, 0, 0], [0, 99, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 50, 90, 128], [1, 49, 90, 128], [1, 49, 90, 128]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 50, 0, 0], [0, 99, 0, 0]]}>

    // CHECK: [[IN_COPY:%.+]] = VPUIP.Copy
    // CHECK-SAME:    inputs([[INPUT]] : memref<1x148x90x128xf16>)
    // CHECK-SAME:    outputs([[IN_COPY_OUT]] : !VPUIP.DistributedBuffer<1x148x90x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 50, 90, 128], [1, 49, 90, 128], [1, 49, 90, 128]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 50, 0, 0], [0, 99, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 50, 90, 128], [1, 49, 90, 128], [1, 49, 90, 128]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 50, 0, 0], [0, 99, 0, 0]]}>)

    // CHECK:       [[IN_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 576000, 0, 0], [0, 1140480, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 576000, 1, 1], [1, 564480, 1, 1], [1, 564480, 1, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 1704960, 1, 1]

    // CHECK-DAG:   [[SUBVIEW_3:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 864000, 0, 0] [1, 840960, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_4:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 0, 0] [1, 864000, 1, 1]

    // CHECK: [[COPY_5:%.+]] = VPURT.AllocDistributed
    // CHECK:   -> !VPUIP.DistributedBuffer<1x1704960x1x1xsi4, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 576000, 1, 1], [1, 564480, 1, 1], [1, 564480, 1, 1]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 576000, 0, 0], [0, 1140480, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 576000, 1, 1], [1, 564480, 1, 1], [1, 564480, 1, 1]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 576000, 0, 0], [0, 1140480, 0, 0]]}>

    // CHECK-DAG:   [[SUBVIEW_6:%.+]] = VPUIP.SubView [[COPY_5]] [0, 864000, 0, 0] [1, 840960, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_7:%.+]] = VPUIP.SubView [[COPY_5]] [0, 0, 0, 0] [1, 864000, 1, 1]

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 288000, 1, 1], [1, 276480, 1, 1], [1, 276480, 1, 1]],
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 288000, 0, 0], [0, 564480, 0, 0]],
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 288000, 1, 1], [1, 276480, 1, 1], [1, 276480, 1, 1]],
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 288000, 0, 0], [0, 564480, 0, 0]]}>)
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x864000x1x1xf16, {order = #NCHW, strides = [1704960, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x864000x1x1xsi4, {order = #NCHW, strides = [1704960, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x840960x1x1xf16, {order = #NCHW, strides = [1704960, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x840960x1x1xsi4, {order = #NCHW, strides = [1704960, 1, 1, 1]}, @CMX_NN

    // CHECK-DAG:   [[CONCAT_8:%.+]] = VPUIP.ConcatView

    // CHECK:     [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 50, 0, 0], [0, 99, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 50, 90, 128], [1, 49, 90, 128], [1, 49, 90, 128]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 148, 90, 128]}

    // CHECK:    [[OUTPUT_DDR:%.+]] = memref.alloc() : memref<1x148x90x128xsi4>
    // CHECK:    [[OUT_COPY:%.+]] = VPUIP.Copy inputs([[OUT_SHAPECAST]] : !VPUIP.DistributedBuffer<1x148x90x128xsi4, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 50, 90, 128], [1, 49, 90, 128], [1, 49, 90, 128]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 50, 0, 0], [0, 99, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 50, 90, 128], [1, 49, 90, 128], [1, 49, 90, 128]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 50, 0, 0], [0, 99, 0, 0]]}>)

    // CHECK: return [[OUT_COPY]] : memref<1x148x90x128xsi4>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!InDistributed = !VPUIP.DistributedBuffer<
    1x2x4x2046xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 1, 3],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 2, 4, 682], [1, 2, 4, 682], [1, 2, 4, 682]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 682], [0, 0, 0, 1364]],
    memory_shapes = [[1, 2, 4, 682], [1, 2, 4, 682], [1, 2, 4, 682]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 682], [0, 0, 0, 1364]]
}>

!OutDistributed = !VPUIP.DistributedBuffer<
    1x2x4x2046xsi4, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 1, 3],
    num_clusters = 3 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 2, 4, 682], [1, 2, 4, 682], [1, 2, 4, 682]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 682], [0, 0, 0, 1364]],
    memory_shapes = [[1, 2, 4, 682], [1, 2, 4, 682], [1, 2, 4, 682]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 682], [0, 0, 0, 1364]]
}>

module @VPU.SW {
    func.func nested @builtin_Convert(memref<*xf16, @CMX_NN>, memref<*xsi4, @CMX_NN>) attributes {VPU.kernel_code = "convert.cpp", VPU.kernel_entry = "convert", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 2 of @SHAVE_ACT
    config.ExecutorResource 1 of @DPU
}

// CHECK-LABEL: @TileConvertWithI4OutputOddSize
// CHECK-SAME:    [[INPUT:%.+]]: memref<1x2x4x2046xf16>
func.func @TileConvertWithI4OutputOddSize(%arg0: memref<1x2x4x2046xf16>) -> memref<1x2x4x2046xsi4> {
    %0 = VPURT.AllocDistributed -> !InDistributed
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x2x4x2046xf16>)
        outputs(%0 : !InDistributed) -> !InDistributed

    %2 = VPURT.AllocDistributed -> !OutDistributed
    %3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Convert
                inputs(%1 as %arg5: !InDistributed)
                outputs(%2 as %arg6: !OutDistributed) on tile 0
                -> !OutDistributed{
        VPUIP.SW.Kernel.run(%arg5, %arg6) : !InDistributed, !OutDistributed
      }

    %4 = memref.alloc() : memref<1x2x4x2046xsi4>
    %5 = VPUIP.Copy
        inputs(%3 : !OutDistributed)
        outputs(%4 : memref<1x2x4x2046xsi4>) -> memref<1x2x4x2046xsi4>
    return %5: memref<1x2x4x2046xsi4>

    // CHECK:       [[SUBVIEW_0:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 1024] [1, 2, 4, 1022]

    // CHECK:       [[IN_ALLOC_0:%.+]] = VPURT.AllocDistributed
    // CHECK-SAME:    -> !VPUIP.DistributedBuffer<1x2x4x1022xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, alignment = [1, 1, 1, 2], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:  compute_shapes = [[1, 2, 4, 342], [1, 2, 4, 340], [1, 2, 4, 340]],
    // CHECK-SAME{LITERAL}:  compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 342], [0, 0, 0, 682]],
    // CHECK-SAME{LITERAL}:  memory_shapes = [[1, 2, 4, 342], [1, 2, 4, 340], [1, 2, 4, 340]],
    // CHECK-SAME{LITERAL}:  memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 342], [0, 0, 0, 682]]}>

    // CHECK:       [[IN_COPY_0:%.+]] = VPUIP.Copy inputs([[SUBVIEW_0]]
    // CHECK-SAME:      outputs([[IN_ALLOC_0]]

    // CHECK:       [[SUBVIEW_1:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 0] [1, 2, 4, 1024]

    // CHECK:       [[IN_ALLOC_1:%.+]] = VPURT.AllocDistributed
    // CHECK-SAME:    -> !VPUIP.DistributedBuffer<1x2x4x1024xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, alignment = [1, 1, 1, 2], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:  compute_shapes = [[1, 2, 4, 342], [1, 2, 4, 342], [1, 2, 4, 340]],
    // CHECK-SAME{LITERAL}:  compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 342], [0, 0, 0, 684]],
    // CHECK-SAME{LITERAL}:  memory_shapes = [[1, 2, 4, 342], [1, 2, 4, 342], [1, 2, 4, 340]],
    // CHECK-SAME{LITERAL}:  memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 342], [0, 0, 0, 684]]}>

    // CHECK:       [[IN_COPY_1:%.+]] = VPUIP.Copy inputs([[SUBVIEW_1]]
    // CHECK-SAME:      outputs([[IN_ALLOC_1]]

    // CHECK:       [[OUT_ALLOC_0:%.+]] = VPURT.AllocDistributed
    // CHECK-SAME:    -> !VPUIP.DistributedBuffer<1x2x4x1022xsi4, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, alignment = [1, 1, 1, 2], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:  compute_shapes = [[1, 2, 4, 342], [1, 2, 4, 340], [1, 2, 4, 340]],
    // CHECK-SAME{LITERAL}:  compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 342], [0, 0, 0, 682]],
    // CHECK-SAME{LITERAL}:  memory_shapes = [[1, 2, 4, 342], [1, 2, 4, 340], [1, 2, 4, 340]],
    // CHECK-SAME{LITERAL}:  memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 342], [0, 0, 0, 682]]}>

    // CHECK:       [[OUT_ALLOC_1:%.+]] = VPURT.AllocDistributed
    // CHECK-SAME:    -> !VPUIP.DistributedBuffer<1x2x4x1024xsi4, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, alignment = [1, 1, 1, 2], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:  compute_shapes = [[1, 2, 4, 342], [1, 2, 4, 342], [1, 2, 4, 340]],
    // CHECK-SAME{LITERAL}:  compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 342], [0, 0, 0, 684]],
    // CHECK-SAME{LITERAL}:  memory_shapes = [[1, 2, 4, 342], [1, 2, 4, 342], [1, 2, 4, 340]],
    // CHECK-SAME{LITERAL}:  memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 342], [0, 0, 0, 684]]}>

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_Convert
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK:               VPUIP.SW.Kernel.run

    // CHECK:       [[OUT_DDR:%.+]] = memref.alloc() : memref<1x2x4x2046xsi4>
    // CHECK:       [[OUT_SUBVIEW_0:%.+]] = VPUIP.SubView [[OUT_DDR]] [0, 0, 0, 0] [1, 2, 4, 1024]
    // CHECK:       [[OUT_COPY_0:%.+]] = VPUIP.Copy inputs([[SW_KERNEL]]#0
    // CHECK-SAME:      outputs([[OUT_SUBVIEW_0]]

    // CHECK:       [[OUT_SUBVIEW_1:%.+]] = VPUIP.SubView [[OUT_DDR]] [0, 0, 0, 1024] [1, 2, 4, 1022]
    // CHECK:       [[OUT_COPY_1:%.+]] = VPUIP.Copy inputs([[SW_KERNEL]]#1
    // CHECK-SAME:      outputs([[OUT_SUBVIEW_1]]

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[OUT_COPY_0]], [[OUT_COPY_1]]
    // CHECK-SAME:      outputs([[OUT_DDR]]
    // CHECK:       return [[CONCAT]] : memref<1x2x4x2046xsi4>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module @VPU.SW {
    func.func nested @builtin_PRelu(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "prelu_fp16.cpp", VPU.kernel_entry = "prelu_fp16", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!origDistType = !VPUIP.DistributedBuffer<1x12x128x512xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
                                memory_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>

func.func @BalanceTilePReLU(%input0: !origDistType, %input1: !origDistType)
        -> !origDistType {

    %0 = VPURT.AllocDistributed -> !origDistType
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_PRelu inputs(
        %input0 as %arg0: !origDistType,
        %input1 as %arg1: !origDistType)
        outputs(%0 as %arg2: !origDistType) on tile 0
            -> !origDistType{
        VPUIP.SW.Kernel.run(%arg0, %arg1, %arg2) : !origDistType, !origDistType, !origDistType
      }

    return %1: !origDistType

    // CHECK:       [[IN_SHAPECAST_0:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 786432, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_0]] [0, 0, 0, 0] [1, 393216, 1, 1]

    // CHECK:       [[IN_SHAPECAST_1:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 196608, 0, 0], [0, 393216, 0, 0], [0, 589824, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1], [1, 196608, 1, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 786432, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_1_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_1_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST_1]] [0, 0, 0, 0] [1, 393216, 1, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 393216, 0, 0] [1, 393216, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 393216, 1, 1]

    // CHECK:       [[NCECluster:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 98304, 0, 0], [0, 196608, 0, 0], [0, 294912, 0, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1], [1, 98304, 1, 1]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 98304, 0, 0], [0, 196608, 0, 0], [0, 294912, 0, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x393216x1x1xf16, {order = #NCHW, strides = [786432, 1, 1, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 12, 128, 512]
}
 // -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!DistributedBuff0 = !VPUIP.DistributedBuffer<
    1x32x1x64xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 4, 1, 1],
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]
}>

!DistributedBuff1 = !VPUIP.DistributedBuffer<
    1x1x1x64xf16, #NCHW, @CMX_NN, {
    mode = "DUPLICATED",
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 1, 64], [1, 1, 1, 64], [1, 1, 1, 64], [1, 1, 1, 64]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    memory_shapes = [[1, 1, 1, 64], [1, 1, 1, 64], [1, 1, 1, 64], [1, 1, 1, 64]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
}>

  module @VPU.SW {
    func.func nested @builtin_RoPE(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "rope.cpp", VPU.kernel_entry = "rope", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }

// CHECK: @TileRoPE
// CHECK-SAME:    ([[INPUT:%.+]]: memref<1x32x1x64xf16>, [[COS:%.+]]: memref<1x1x1x64xf16>, [[SIN:%.+]]: memref<1x1x1x64xf16>
func.func @TileRoPE(%arg0: memref<1x32x1x64xf16>, %arg1: memref<1x1x1x64xf16>, %arg2: memref<1x1x1x64xf16>, %arg3: memref<1x32x1x64xf16>) -> memref<1x32x1x64xf16> {
    %0 = VPURT.AllocDistributed -> !DistributedBuff0
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x32x1x64xf16>)
        outputs(%0 : !DistributedBuff0) -> !DistributedBuff0
    %2 = VPURT.AllocDistributed -> !DistributedBuff1
    %3 = VPUIP.Copy
        inputs(%arg1 : memref<1x1x1x64xf16>)
        outputs(%2 : !DistributedBuff1) -> !DistributedBuff1
    %4 = VPURT.AllocDistributed -> !DistributedBuff1
    %5 = VPUIP.Copy
        inputs(%arg2 : memref<1x1x1x64xf16>)
        outputs(%4 : !DistributedBuff1) -> !DistributedBuff1
    %6 = VPURT.AllocDistributed -> !DistributedBuff0
    %7 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_RoPE
                     inputs(%1 as %arg4: !DistributedBuff0,
                            %3 as %arg5: !DistributedBuff1,
                            %5 as %arg6: !DistributedBuff1)
                    outputs(%6 as %arg7: !DistributedBuff0) on tile 0
                    -> !DistributedBuff0{
        VPUIP.SW.Kernel.run(%arg4, %arg5, %arg6, %arg7) : !DistributedBuff0, !DistributedBuff1, !DistributedBuff1, !DistributedBuff0
      }
    %alloc = memref.alloc() : memref<1x32x1x64xf16>
    %8 = VPUIP.Copy
        inputs(%7 : !DistributedBuff0)
        outputs(%alloc : memref<1x32x1x64xf16>)  ->  memref<1x32x1x64xf16>
    %9 = VPUIP.Copy inputs(%8 : memref<1x32x1x64xf16>) outputs(%arg3 : memref<1x32x1x64xf16>) -> memref<1x32x1x64xf16>
    return %9 : memref<1x32x1x64xf16>

    // CHECK: [[ALLOC0:%.+]] = VPURT.AllocDistributed
    // CHECK:   -> !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>

    // CHECK: [[INPUT_COPY:%.+]] = VPUIP.Copy
    // CHECK-SAME:   inputs([[INPUT]] : memref<1x32x1x64xf16>)
    // CHECK-SAME:   outputs([[ALLOC0]]

    // CHECK: [[SUBVIEW0:%.+]] = VPUIP.SubView [[INPUT_COPY]] [0, 16, 0, 0] [1, 16, 1, 64]
    // CHECK-SAME{LITERAL}:        explicit_output_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]]
    // CHECK-SAME:  to !VPUIP.DistributedBuffer<1x16x1x64xf16, {order = #NCHW, strides = [2048, 64, 64, 1]}, @CMX_NN, {
    // CHECK-SAME:            mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:   compute_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]],
    // CHECK-SAME{LITERAL}:   compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]],
    // CHECK-SAME{LITERAL}:   memory_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]],
    // CHECK-SAME{LITERAL}:   memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>

    // CHECK: [[SUBVIEW1:%.+]] = VPUIP.SubView [[INPUT_COPY]] [0, 0, 0, 0] [1, 16, 1, 64]
    // CHECK-SAME{LITERAL}:        explicit_output_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]]
    // CHECK-SAME:  to !VPUIP.DistributedBuffer<1x16x1x64xf16, {order = #NCHW, strides = [2048, 64, 64, 1]}, @CMX_NN, {
    // CHECK-SAME:            mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:   compute_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]],
    // CHECK-SAME{LITERAL}:   compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]],
    // CHECK-SAME{LITERAL}:   memory_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]],
    // CHECK-SAME{LITERAL}:   memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>


    // CHECK: [[ALLOC_COS:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x1x64xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:     mode = "DUPLICATED", num_clusters = 4 : i64
    // CHECK: [[COPY_COS:%.+]] = VPUIP.Copy inputs([[COS]] : memref<1x1x1x64xf16>)
    // CHECK-SAME:                          outputs([[ALLOC_COS]] : !VPUIP.DistributedBuffer<1x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64

    // CHECK: [[ALLOC_SIN:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x1x64xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:     mode = "DUPLICATED", num_clusters = 4 : i64
    // CHECK: [[COPY_SIN:%.+]] = VPUIP.Copy inputs([[SIN]] : memref<1x1x1x64xf16>)
    // CHECK-SAME:                          outputs([[ALLOC_SIN]] : !VPUIP.DistributedBuffer<1x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64

    // CHECK: [[ALLOC_OUT:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {
    // CHECK-SAME:             mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:    compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:    compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:    memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:    memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>

    // CHECK: [[SUBVIEW_OUT0:%.+]] = VPUIP.SubView [[ALLOC_OUT]] [0, 16, 0, 0] [1, 16, 1, 64]
    // CHECK-SAME{LITERAL}:      explicit_output_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]]
    // CHECK: [[SUBVIEW_OUT1:%.+]] = VPUIP.SubView [[ALLOC_OUT]] [0, 0, 0, 0] [1, 16, 1, 64]
    // CHECK-SAME{LITERAL}:      explicit_output_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]]
    // CHECK: [[ROPE:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_RoPE
    // CHECK-SAME:    inputs([[SUBVIEW1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x1x64xf16
    // CHECK-SAME:           [[COPY_COS]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64
    // CHECK-SAME:           [[COPY_SIN]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64
    // CHECK-SAME:           [[SUBVIEW0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x1x64xf16
    // CHECK-SAME:           [[COPY_COS]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64
    // CHECK-SAME:           [[COPY_SIN]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1x1x64xf16, #NCHW, @CMX_NN, {mode = "DUPLICATED", num_clusters = 4 : i64
    // CHECK-SAME:     outputs([[SUBVIEW_OUT1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x1x64xf16
    // CHECK-SAME:             [[SUBVIEW_OUT0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x1x64xf16
    // CHECK:         VPUIP.SW.Kernel.run
    // CHECK:         VPUIP.SW.Kernel.run

    // CHECK: VPUIP.ConcatView inputs([[ROPE]]#0, [[ROPE]]#1
    // CHECK-SAME:  -> !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {
    // CHECK-SAME:       mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:    compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:    compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:    memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:    memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!DistributedBuff0 = !VPUIP.DistributedBuffer<
    1x32x16x64xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 4, 1, 1],
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    memory_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]
}>

!DistributedBuff1 = !VPUIP.DistributedBuffer<
    1x32x1x64xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 4, 1, 1],
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]
}>

module @VPU.SW {
    func.func nested @builtin_RoPE(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "rope.cpp", VPU.kernel_entry = "rope", VPU.kernel_name = "rope", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileRoPEOverC
// CHECK-SAME:    [[INPUT:%.+]]: memref<1x32x16x64xf16>
func.func @TileRoPEOverC(%arg0: memref<1x32x16x64xf16>, %arg1: memref<1x32x1x64xf16>, %arg2: memref<1x32x1x64xf16>, %arg3: memref<1x32x16x64xf16>) -> memref<1x32x16x64xf16> {
    %0 = VPURT.AllocDistributed -> !DistributedBuff0
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x32x16x64xf16>)
        outputs(%0 : !DistributedBuff0) -> !DistributedBuff0
    %2 = VPURT.AllocDistributed -> !DistributedBuff1
    %3 = VPUIP.Copy
        inputs(%arg1 : memref<1x32x1x64xf16>)
        outputs(%2 : !DistributedBuff1) -> !DistributedBuff1
    %4 = VPURT.AllocDistributed -> !DistributedBuff1
    %5 = VPUIP.Copy
        inputs(%arg2 : memref<1x32x1x64xf16>)
        outputs(%4 : !DistributedBuff1) -> !DistributedBuff1
    %6 = VPURT.AllocDistributed -> !DistributedBuff0
    %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_RoPE
                     inputs(%1 as %arg4: !DistributedBuff0,
                            %3 as %arg5: !DistributedBuff1,
                            %5 as %arg6: !DistributedBuff1)
                    outputs(%6 as %arg7: !DistributedBuff0) on tile 0
                    -> !DistributedBuff0{
        VPUIP.SW.Kernel.run(%arg4, %arg5, %arg6, %arg7) : !DistributedBuff0, !DistributedBuff1, !DistributedBuff1, !DistributedBuff0
      }
    %alloc = memref.alloc() : memref<1x32x16x64xf16>
    %7 = VPUIP.Copy
        inputs(%results : !DistributedBuff0)
        outputs(%alloc : memref<1x32x16x64xf16>)  ->  memref<1x32x16x64xf16>
    %8 = VPUIP.Copy inputs(%7 : memref<1x32x16x64xf16>) outputs(%arg3 : memref<1x32x16x64xf16>) -> memref<1x32x16x64xf16>
    return %8 : memref<1x32x16x64xf16>


    // CHECK: [[ALLOC0:%.+]] = VPURT.AllocDistributed
    // CHECK:   -> !VPUIP.DistributedBuffer<1x32x16x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>

    // CHECK: [[ROPE0:%.+]] = VPUIP.Copy
    // CHECK-SAME:   inputs({{[^:]+}}
    // CHECK-SAME:   outputs([[ALLOC0]] : !VPUIP.DistributedBuffer<1x32x16x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:          compute_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:          compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:          memory_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:          memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>) -> !VPUIP.DistributedBuffer<1x32x16x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]], compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]], memory_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]], memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>

    // CHECK: [[SUBVIEW0:%.+]] = VPUIP.SubView [[ROPE0]] [0, 16, 0, 0] [1, 16, 16, 64] {
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]]} :
    // CHECK-SAME:  !VPUIP.DistributedBuffer<1x32x16x64xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:                    {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:               compute_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:               compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:               memory_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:               memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>
    // CHECK-SAME:  to !VPUIP.DistributedBuffer<1x16x16x64xf16, {order = #NCHW, strides = [32768, 1024, 64, 1]}, @CMX_NN,
    // CHECK-SAME:                    {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:               compute_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]],
    // CHECK-SAME{LITERAL}:               compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]],
    // CHECK-SAME{LITERAL}:               memory_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]],
    // CHECK-SAME{LITERAL}:               memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>

    // CHECK: [[SUBVIEW1:%.+]] = VPUIP.SubView [[ROPE0]] [0, 0, 0, 0] [1, 16, 16, 64] {
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]]} :
    // CHECK-SAME:  !VPUIP.DistributedBuffer<1x32x16x64xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:                    {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:               compute_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:               compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:               memory_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:               memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>
    // CHECK-SAME:  to !VPUIP.DistributedBuffer<1x16x16x64xf16, {order = #NCHW, strides = [32768, 1024, 64, 1]}, @CMX_NN,
    // CHECK-SAME:                    {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:               compute_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]],
    // CHECK-SAME{LITERAL}:               compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]],
    // CHECK-SAME{LITERAL}:               memory_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]],
    // CHECK-SAME{LITERAL}:               memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>

    // CHECK: [[ALLOC1:%.+]] = VPURT.AllocDistributed
    // CHECK:   -> !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>

    // CHECK: [[ROPE1:%.+]] = VPUIP.Copy
    // CHECK-SAME:   inputs({{[^:]+}}
    // CHECK-SAME:   outputs([[ALLOC1]] : !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:          compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:          compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:          memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:          memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>)
    // CHECK:  -> !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:          compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:          compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:          memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:          memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>

    // CHECK: [[SUBVIEW2:%.+]] = VPUIP.SubView [[ROPE1]] [0, 16, 0, 0] [1, 16, 1, 64] {
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]]} : !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]], compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]], memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]], memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}> to !VPUIP.DistributedBuffer<1x16x1x64xf16, {order = #NCHW, strides = [2048, 64, 64, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]], compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]], memory_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]], memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>

    // CHECK: [[SUBVIEW3:%.+]] = VPUIP.SubView [[ROPE1]] [0, 0, 0, 0] [1, 16, 1, 64] {
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]]} : !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]], compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]], memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]], memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}> to !VPUIP.DistributedBuffer<1x16x1x64xf16, {order = #NCHW, strides = [2048, 64, 64, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]], compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]], memory_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]], memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>

    // CHECK: [[ALLOC2:%.+]] = VPURT.AllocDistributed
    // CHECK:   -> !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>

    // CHECK: [[ROPE2:%.+]]  = VPUIP.Copy
    // CHECK-SAME:   inputs({{[^:]+}}
    // CHECK-SAME:   outputs([[ALLOC2]] : !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>)
    // CHECK:   -> !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>

    // CHECK: [[SUBVIEW4:%.+]] = VPUIP.SubView [[ROPE2]] [0, 16, 0, 0] [1, 16, 1, 64] {
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]]} : !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]], compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]], memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]], memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}> to !VPUIP.DistributedBuffer<1x16x1x64xf16, {order = #NCHW, strides = [2048, 64, 64, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]], compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]], memory_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]], memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>

    // CHECK: [[SUBVIEW5:%.+]] = VPUIP.SubView [[ROPE2]] [0, 0, 0, 0] [1, 16, 1, 64] {
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]]} : !VPUIP.DistributedBuffer<1x32x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]], compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]], memory_shapes = [[1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64], [1, 8, 1, 64]], memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}> to !VPUIP.DistributedBuffer<1x16x1x64xf16, {order = #NCHW, strides = [2048, 64, 64, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]], compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]], memory_shapes = [[1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64], [1, 4, 1, 64]], memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>

    // CHECK: [[ALLOC3:%.+]] = VPURT.AllocDistributed
    // CHECK:   -> !VPUIP.DistributedBuffer<1x32x16x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>

    // CHECK: [[SUBVIEW6:%.+]] = VPUIP.SubView [[ALLOC3]] [0, 16, 0, 0] [1, 16, 16, 64] {
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]]} : !VPUIP.DistributedBuffer<1x32x16x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]], compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]], memory_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]], memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}> to !VPUIP.DistributedBuffer<1x16x16x64xf16, {order = #NCHW, strides = [32768, 1024, 64, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]], compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]], memory_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]], memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>

    // CHECK: [[SUBVIEW7:%.+]] = VPUIP.SubView [[ALLOC3]] [0, 0, 0, 0] [1, 16, 16, 64] {
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]]} : !VPUIP.DistributedBuffer<1x32x16x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]], compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]], memory_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]], memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}> to !VPUIP.DistributedBuffer<1x16x16x64xf16, {order = #NCHW, strides = [32768, 1024, 64, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]], compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]], memory_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]], memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>

    // CHECK: [[RESULTS:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_RoPE
    // CHECK-SAME:   inputs([[SUBVIEW1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x16x64xf16,
    // CHECK-SAME:          [[SUBVIEW3]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x1x64xf16,
    // CHECK-SAME:          [[SUBVIEW5]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x1x64xf16,
    // CHECK-SAME:          [[SUBVIEW0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x16x64xf16,
    // CHECK-SAME:          [[SUBVIEW2]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x1x64xf16,
    // CHECK-SAME:          [[SUBVIEW4]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x1x64xf16,
    // CHECK-SAME:  outputs([[SUBVIEW7]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x16x64xf16,
    // CHECK-SAME:          [[SUBVIEW6]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x16x16x64xf16,
    // CHECK:  -> (!VPUIP.DistributedBuffer<1x16x16x64xf16, {order = #NCHW, strides = [32768, 1024, 64, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>, !VPUIP.DistributedBuffer<1x16x16x64xf16, {order = #NCHW, strides = [32768, 1024, 64, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments, compute_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]], compute_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]], memory_shapes = [[1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64], [1, 4, 16, 64]], memory_offsets = [[0, 0, 0, 0], [0, 4, 0, 0], [0, 8, 0, 0], [0, 12, 0, 0]]}>){

    // CHECK: VPUIP.SW.Kernel.run {attrs = []}({{[^:]+}},{{[^:]+}}, {{[^:]+}},{{[^:]+}})
    // CHECK: VPUIP.SW.Kernel.run {attrs = []}({{[^:]+}}, {{[^:]+}}, {{[^:]+}}, {{[^:]+}})
    // CHECK: }

    // CHECK: [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[RESULTS]]#0, [[RESULTS]]#1

    // CHECK: [[ALLOC4:%.+]] = memref.alloc() : memref<1x32x16x64xf16>

    // CHECK: [[ROPE3:%.+]] = VPUIP.Copy
    // CHECK-SAME:   inputs([[CONCAT]] : !VPUIP.DistributedBuffer<1x32x16x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64], [1, 8, 16, 64]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]}>)
    // CHECK-SAME:   outputs([[ALLOC4]] : memref<1x32x16x64xf16>) -> memref<1x32x16x64xf16>

    // CHECK: [[ROPE4:%.+]] = VPUIP.Copy
    // CHECK-SAME:   inputs([[ROPE3]] : memref<1x32x16x64xf16>)
    // CHECK-SAME:   outputs({{[^:]+}} : memref<1x32x16x64xf16>) -> memref<1x32x16x64xf16>

    // CHECK: return [[ROPE4]] : memref<1x32x16x64xf16>
}

    // -----

    module @VPU.SW {
      func.func nested @builtin_RoPE(memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, i64) attributes {VPU.kernel_code = "rope_pairwise_ilv.cpp", VPU.kernel_entry = "rope_pairwise_ilv", VPU.kernel_name = "rope_pairwise_ilv", VPU.task_type = @COMPUTE}
      func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
    }

    // CHECK-LABEL: @DoNotTileRoPEPairwiseInterleavedOverW
    // CHECK-SAME:    ([[INPUT:%[^:]+]]: memref<1x1x1x256xf16>,
    // CHECK-SAME:     [[COS:%[^:]+]]: memref<1x1x1x128xf16>,
    // CHECK-SAME:     [[SIN:%[^:]+]]: memref<1x1x1x128xf16>,
    // CHECK-SAME:     [[OUTPUT:%[^:]+]]: memref<1x1x1x256xf16>)
    func.func @DoNotTileRoPEPairwiseInterleavedOverW(
            %arg0: memref<1x1x1x256xf16>,
            %arg1: memref<1x1x1x128xf16>,
            %arg2: memref<1x1x1x128xf16>,
            %arg3: memref<1x1x1x256xf16>) -> memref<1x1x1x256xf16> {
        %cmx_input = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
        %0 = VPUIP.Copy inputs(%arg0 : memref<1x1x1x256xf16>)
                        outputs(%cmx_input : memref<1x1x1x256xf16, [@CMX_NN, 0]>)
                        -> memref<1x1x1x256xf16, [@CMX_NN, 0]>

        %cmx_cos = memref.alloc() : memref<1x1x1x128xf16, [@CMX_NN, 0]>
        %1 = VPUIP.Copy inputs(%arg1 : memref<1x1x1x128xf16>)
                        outputs(%cmx_cos : memref<1x1x1x128xf16, [@CMX_NN, 0]>)
                        -> memref<1x1x1x128xf16, [@CMX_NN, 0]>

        %cmx_sin = memref.alloc() : memref<1x1x1x128xf16, [@CMX_NN, 0]>
        %2 = VPUIP.Copy inputs(%arg2 : memref<1x1x1x128xf16>)
                        outputs(%cmx_sin : memref<1x1x1x128xf16, [@CMX_NN, 0]>)
                        -> memref<1x1x1x128xf16, [@CMX_NN, 0]>

        %cmx_output = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
        %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_RoPE
                        inputs(%0 as %arg4: memref<1x1x1x256xf16, [@CMX_NN, 0]>,
                               %1 as %arg5: memref<1x1x1x128xf16, [@CMX_NN, 0]>,
                               %2 as %arg6: memref<1x1x1x128xf16, [@CMX_NN, 0]>)
                        outputs(%cmx_output as %arg7: memref<1x1x1x256xf16, [@CMX_NN, 0]>) on tile 0
                        -> memref<1x1x1x256xf16, [@CMX_NN, 0]> {
            VPUIP.SW.Kernel.run {attrs = [2]}(%arg4, %arg5, %arg6, %arg7)
                : memref<1x1x1x256xf16, [@CMX_NN, 0]>, memref<1x1x1x128xf16, [@CMX_NN, 0]>, memref<1x1x1x128xf16, [@CMX_NN, 0]>, memref<1x1x1x256xf16, [@CMX_NN, 0]>
        }

        %3 = VPUIP.Copy inputs(%results : memref<1x1x1x256xf16, [@CMX_NN, 0]>)
                        outputs(%arg3 : memref<1x1x1x256xf16>)
                        -> memref<1x1x1x256xf16>
        return %3 : memref<1x1x1x256xf16>
    }

        // CHECK: [[INPUT_CMX:%.+]] = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
        // CHECK: [[INPUT_COPY:%.+]] = VPUIP.Copy inputs([[INPUT]] : memref<1x1x1x256xf16>)
        // CHECK-SAME:   outputs([[INPUT_CMX]] : memref<1x1x1x256xf16, [@CMX_NN, 0]>) -> memref<1x1x1x256xf16, [@CMX_NN, 0]>
        // CHECK: [[COS_CMX:%.+]] = memref.alloc() : memref<1x1x1x128xf16, [@CMX_NN, 0]>
        // CHECK: [[COS_COPY:%.+]] = VPUIP.Copy inputs([[COS]] : memref<1x1x1x128xf16>)
        // CHECK-SAME:   outputs([[COS_CMX]] : memref<1x1x1x128xf16, [@CMX_NN, 0]>) -> memref<1x1x1x128xf16, [@CMX_NN, 0]>
        // CHECK: [[SIN_CMX:%.+]] = memref.alloc() : memref<1x1x1x128xf16, [@CMX_NN, 0]>
        // CHECK: [[SIN_COPY:%.+]] = VPUIP.Copy inputs([[SIN]] : memref<1x1x1x128xf16>)
        // CHECK-SAME:   outputs([[SIN_CMX]] : memref<1x1x1x128xf16, [@CMX_NN, 0]>) -> memref<1x1x1x128xf16, [@CMX_NN, 0]>
        // CHECK: [[OUTPUT_CMX:%.+]] = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
        // CHECK: [[RESULTS:%.+]] = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_RoPE
        // CHECK-SAME:   inputs([[INPUT_COPY]] as {{[^:]+}}: memref<1x1x1x256xf16, [@CMX_NN, 0]>,
        // CHECK-SAME:          [[COS_COPY]] as {{[^:]+}}: memref<1x1x1x128xf16, [@CMX_NN, 0]>,
        // CHECK-SAME:          [[SIN_COPY]] as {{[^:]+}}: memref<1x1x1x128xf16, [@CMX_NN, 0]>)
        // CHECK-SAME:   outputs([[OUTPUT_CMX]] as {{[^:]+}}: memref<1x1x1x256xf16, [@CMX_NN, 0]>) on tile 0
        // CHECK-SAME:   -> memref<1x1x1x256xf16, [@CMX_NN, 0]>
        // CHECK:     VPUIP.SW.Kernel.run {attrs = [2]}
        // CHECK-SAME:   : memref<1x1x1x256xf16, [@CMX_NN, 0]>, memref<1x1x1x128xf16, [@CMX_NN, 0]>, memref<1x1x1x128xf16, [@CMX_NN, 0]>, memref<1x1x1x256xf16, [@CMX_NN, 0]>
        // CHECK-NOT: VPUIP.SubView
        // CHECK: [[OUT_COPY:%.+]] = VPUIP.Copy inputs([[RESULTS]] : memref<1x1x1x256xf16, [@CMX_NN, 0]>)
        // CHECK-SAME:   outputs([[OUTPUT]] : memref<1x1x1x256xf16>) -> memref<1x1x1x256xf16>
        // CHECK: return [[OUT_COPY]] : memref<1x1x1x256xf16>
// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NWHC = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2, d1)>

module @VPU.SW {
  func.func nested @builtin_LSTMSequence(memref<*xf16, [@CMX_NN, 0]>, memref<*xsi32, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xsi32, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xsi32, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, i64) attributes {VPU.kernel_code = "lstm_sequence.cpp", VPU.kernel_entry = "lstm_sequence"}
  func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

config.Resources 4 of @NCE at 1.850000e+03 MHz {
  config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
  config.ExecutorResource 2 of @SHAVE_ACT
  config.ExecutorResource 1 of @DPU
}

// CHECK-LABEL:   func.func @TileDynamicLSTMSequence(
// CHECK-SAME:    [[VAL_1:%.+]]: memref<1x1x1x128xf16>, [[VAL_2:%.+]]: memref<1x1x1x128xf16>, [[VAL_3:%.+]]: memref<1x4x128x128xf16, {order = #NWHC}>, [[VAL_4:%.+]]: memref<1x1x1x2xsi32>, [[VAL_5:%.+]]: memref<1x1x1x512xf16>)
// CHECK-SAME:      -> (memref<1x1x35x128xf16>, memref<4xsi32>, memref<1x1x1x128xf16>, memref<1x1x1x128xf16>) {
func.func @TileDynamicLSTMSequence(
    %arg1: memref<1x1x1x128xf16>,
    %arg2: memref<1x1x1x128xf16>,
    %arg3: memref<1x4x128x128xf16, {order = #NWHC}>,
    %arg4: memref<1x1x1x2xsi32>,
    %arg44: memref<1x1x1x512xf16>
) -> (memref<1x1x35x128xf16>, memref<4xsi32>, memref<1x1x1x128xf16>, memref<1x1x1x128xf16>) {
    %alloc_0 = memref.alloc() : memref<1x1x35x512xf16>
    %alloc_1 = memref.alloc() : memref<4xsi32>

    %alloc_2 = memref.alloc() : memref<1x1x1x128xf16>
    %2 = VPUIP.Copy inputs(%arg1 : memref<1x1x1x128xf16>) outputs(%alloc_2 : memref<1x1x1x128xf16>) -> memref<1x1x1x128xf16>
    %alloc_3 = memref.alloc() : memref<1x1x1x128xf16>
    %3 = VPUIP.Copy inputs(%arg2 : memref<1x1x1x128xf16>) outputs(%alloc_3 : memref<1x1x1x128xf16>) -> memref<1x1x1x128xf16>
    %alloc_4 = memref.alloc() : memref<1x4x128x128xf16, {order = #NWHC}>
    %4 = VPUIP.Copy inputs(%arg3 : memref<1x4x128x128xf16, {order = #NWHC}>) outputs(%alloc_4 : memref<1x4x128x128xf16, {order = #NWHC}>) -> memref<1x4x128x128xf16, {order = #NWHC}>
    %alloc_5 = memref.alloc() : memref<1x1x1x2xsi32>
    %5 = VPUIP.Copy inputs(%arg4 : memref<1x1x1x2xsi32>) outputs(%alloc_5 : memref<1x1x1x2xsi32>) -> memref<1x1x1x2xsi32>

    %alloc_55 = memref.alloc() : memref<1x1x1x512xf16>
    %55 = VPUIP.Copy inputs(%arg44 : memref<1x1x1x512xf16>) outputs(%alloc_55 : memref<1x1x1x512xf16>) -> memref<1x1x1x512xf16>

    %alloc_6 = memref.alloc() : memref<1x1x35x128xf16>
    %alloc_7 = memref.alloc() : memref<4xsi32>
    %alloc_8 = memref.alloc() : memref<1x1x1x128xf16>
    %alloc_9 = memref.alloc() : memref<1x1x1x128xf16>

    %results:3, %dyn_shape = VPUIP.SW.Kernel
    {dynamicInputShapesMap = array<i32: 0, -1, -1, -1, -1, -1>, dynamicOutputShapesMap = array<i32: 0, -1, -1>, resultSegmentSizes = array<i32: 3, 1, 0>}
    @VPU.SW::@builtin_LSTMSequence
    inputs(
        %alloc_0 as %arg8: memref<1x1x35x512xf16>,
        %2 as %arg9: memref<1x1x1x128xf16>,
        %3 as %arg10: memref<1x1x1x128xf16>,
        %4 as %arg11: memref<1x4x128x128xf16, {order = #NWHC}>,
        %55 as %arg122: memref<1x1x1x512xf16>,
        %5 as %arg12: memref<1x1x1x2xsi32>
    ) dynamicInputShapes(
        %alloc_1: memref<4xsi32>
    ) outputs(
        %alloc_6 as %arg13: memref<1x1x35x128xf16>,
        %alloc_8 as %arg14: memref<1x1x1x128xf16>,
        %alloc_9 as %arg15: memref<1x1x1x128xf16>
    ) dynamicOutputShapes(
        %alloc_7: memref<4xsi32>
    ) on tile 0 -> (memref<1x1x35x128xf16>, memref<1x1x1x128xf16>, memref<1x1x1x128xf16>, memref<4xsi32>){
        VPUIP.SW.Kernel.run {attrs = [0]}(%arg8, %arg9, %arg10, %arg11,  %arg122, %arg12, %arg13, %arg14, %arg15) :
        memref<1x1x35x512xf16>,
        memref<1x1x1x128xf16>,
        memref<1x1x1x128xf16>,
        memref<1x4x128x128xf16, {order = #NWHC}>,
        memref<1x1x1x512xf16>,
        memref<1x1x1x2xsi32>,
        memref<1x1x35x128xf16>,
        memref<1x1x1x128xf16>,
        memref<1x1x1x128xf16>
    }

    %alloc_10 = memref.alloc() : memref<1x1x35x128xf16>
    %8 = VPUIP.Copy inputs(%results#0 : memref<1x1x35x128xf16>) outputs(%alloc_10 : memref<1x1x35x128xf16>) -> memref<1x1x35x128xf16>
    %alloc_11 = memref.alloc() : memref<4xsi32>
    %11 = VPUIP.Copy inputs(%dyn_shape : memref<4xsi32>) outputs(%alloc_11 : memref<4xsi32>) -> memref<4xsi32>
    %alloc_12 = memref.alloc() : memref<1x1x1x128xf16>
    %9 = VPUIP.Copy inputs(%results#1 : memref<1x1x1x128xf16>) outputs(%alloc_12 : memref<1x1x1x128xf16>) -> memref<1x1x1x128xf16>
    %alloc_13 = memref.alloc() : memref<1x1x1x128xf16>
    %10 = VPUIP.Copy inputs(%results#2 : memref<1x1x1x128xf16>) outputs(%alloc_13 : memref<1x1x1x128xf16>) -> memref<1x1x1x128xf16>

    return %8, %11, %9, %10 : memref<1x1x35x128xf16>, memref<4xsi32>, memref<1x1x1x128xf16>, memref<1x1x1x128xf16>

// CHECK:           [[VAL_6:%.+]] = memref.alloc() : memref<1x1x35x512xf16>
// CHECK:           [[VAL_7:%.+]] = memref.alloc() : memref<4xsi32>
// CHECK:           [[VAL_9:%.+]] = memref.alloc() : memref<1x1x1x128xf16>
// CHECK:           [[VAL_10:%.+]] = VPUIP.Copy inputs([[VAL_1]] : memref<1x1x1x128xf16>) outputs([[VAL_9]] : memref<1x1x1x128xf16>) -> memref<1x1x1x128xf16>
// CHECK:           [[VAL_11:%.+]] = memref.alloc() : memref<1x1x1x128xf16>
// CHECK:           [[VAL_12:%.+]] = VPUIP.Copy inputs([[VAL_2]] : memref<1x1x1x128xf16>) outputs([[VAL_11]] : memref<1x1x1x128xf16>) -> memref<1x1x1x128xf16>
// CHECK:           [[VAL_13:%.+]] = memref.alloc() : memref<1x4x128x128xf16, {order = #NWHC}>
// CHECK:           [[VAL_14:%.+]] = VPUIP.Copy inputs([[VAL_3]] : memref<1x4x128x128xf16, {order = #NWHC}>) outputs([[VAL_13]] : memref<1x4x128x128xf16, {order = #NWHC}>) -> memref<1x4x128x128xf16, {order = #NWHC}>
// CHECK:           [[VAL_15:%.+]] = memref.alloc() : memref<1x1x1x2xsi32>
// CHECK:           [[VAL_16:%.+]] = VPUIP.Copy inputs([[VAL_4]] : memref<1x1x1x2xsi32>) outputs([[VAL_15]] : memref<1x1x1x2xsi32>) -> memref<1x1x1x2xsi32>
// CHECK:           [[VAL_17:%.+]] = memref.alloc() : memref<1x1x1x512xf16>
// CHECK:           [[VAL_18:%.+]] = VPUIP.Copy inputs([[VAL_5]] : memref<1x1x1x512xf16>) outputs([[VAL_17]] : memref<1x1x1x512xf16>) -> memref<1x1x1x512xf16>
// CHECK:           [[VAL_19:%.+]] = memref.alloc() : memref<1x1x35x128xf16>
// CHECK:           [[VAL_20:%.+]] = memref.alloc() : memref<4xsi32>
// CHECK:           [[VAL_22:%.+]] = memref.alloc() : memref<1x1x1x128xf16>
// CHECK:           [[VAL_23:%.+]] = memref.alloc() : memref<1x1x1x128xf16>
// CHECK:           [[VAL_24:%.+]]:6, [[DYN_SHAPE:%.+]] = VPUIP.SW.Kernel
// CHECK-SAME:          {dynamicInputShapesMap = array<i32: 0, -1, -1, -1, -1, -1>, dynamicOutputShapesMap = array<i32: 0, -1, -1>, resultSegmentSizes = array<i32: 6, 1, 0>}
// CHECK-SAME:          @VPU.SW::@builtin_LSTMSequence
// CHECK-SAME:          inputs([[VAL_6]] as [[VAL_25:%.+]]: memref<1x1x35x512xf16>, [[VAL_10]] as [[VAL_26:%.+]]: memref<1x1x1x128xf16>, [[VAL_12]] as [[VAL_27:%.+]]: memref<1x1x1x128xf16>, [[VAL_14]] as [[VAL_28:%.+]]: memref<1x4x128x128xf16, {order = #NWHC}>, [[VAL_18]] as [[VAL_29:%.+]]: memref<1x1x1x512xf16>, [[VAL_16]] as [[VAL_30:%.+]]: memref<1x1x1x2xsi32>, [[VAL_6]] as [[VAL_31:%.+]]: memref<1x1x35x512xf16>, [[VAL_10]] as [[VAL_32:%.+]]: memref<1x1x1x128xf16>, [[VAL_12]] as [[VAL_33:%.+]]: memref<1x1x1x128xf16>, [[VAL_14]] as [[VAL_34:%.+]]: memref<1x4x128x128xf16, {order = #NWHC}>, [[VAL_18]] as [[VAL_35:%.+]]: memref<1x1x1x512xf16>, [[VAL_16]] as [[VAL_36:%.+]]: memref<1x1x1x2xsi32>)
// CHECK-SAME:          dynamicInputShapes([[VAL_7]]
// CHECK-SAME:          outputs([[VAL_19]] as [[VAL_37:%.+]]: memref<1x1x35x128xf16>, [[VAL_22]] as [[VAL_38:%.+]]: memref<1x1x1x128xf16>, [[VAL_23]] as [[VAL_39:%.+]]: memref<1x1x1x128xf16>, [[VAL_19]] as [[VAL_40:%.+]]: memref<1x1x35x128xf16>, [[VAL_22]] as [[VAL_41:%.+]]: memref<1x1x1x128xf16>, [[VAL_23]] as [[VAL_42:%.+]]: memref<1x1x1x128xf16>)
// CHECK-SAME:          dynamicOutputShapes([[VAL_20]]
// CHECK-SAME:          on tile 0 -> (memref<1x1x35x128xf16>, memref<1x1x1x128xf16>, memref<1x1x1x128xf16>, memref<1x1x35x128xf16>, memref<1x1x1x128xf16>, memref<1x1x1x128xf16>, memref<4xsi32>)
// CHECK-NEXT:              VPUIP.SW.Kernel.run {attrs = [0]}([[VAL_25]], [[VAL_26]], [[VAL_27]], [[VAL_28]], [[VAL_29]], [[VAL_30]], [[VAL_37]], [[VAL_38]], [[VAL_39]])
// CHECK-NEXT:              VPUIP.SW.Kernel.run {attrs = [0]}([[VAL_31]], [[VAL_32]], [[VAL_33]], [[VAL_34]], [[VAL_35]], [[VAL_36]], [[VAL_40]], [[VAL_41]], [[VAL_42]])
// CHECK:           }

// Note: somehow, these ConcatViews are NOT even concats...

// CHECK:           [[VAL_43:%.+]] = VPUIP.ConcatView inputs([[VAL_24]]#0, [[VAL_24]]#3 : memref<1x1x35x128xf16>, memref<1x1x35x128xf16>) outputs([[VAL_19]]
// CHECK:           [[VAL_45:%.+]] = VPUIP.ConcatView inputs([[VAL_24]]#1, [[VAL_24]]#4 : memref<1x1x1x128xf16>, memref<1x1x1x128xf16>) outputs([[VAL_22]]
// CHECK:           [[VAL_46:%.+]] = VPUIP.ConcatView inputs([[VAL_24]]#2, [[VAL_24]]#5 : memref<1x1x1x128xf16>, memref<1x1x1x128xf16>) outputs([[VAL_23]]

// CHECK:           [[VAL_47:%.+]] = memref.alloc() : memref<1x1x35x128xf16>
// CHECK:           [[VAL_48:%.+]] = VPUIP.Copy inputs([[VAL_43]] {{.*}} outputs([[VAL_47]]
// CHECK:           [[VAL_49:%.+]] = memref.alloc() : memref<4xsi32>
// CHECK:           [[VAL_50:%.+]] = VPUIP.Copy inputs([[DYN_SHAPE]] {{.*}} outputs([[VAL_49]]
// CHECK:           [[VAL_51:%.+]] = memref.alloc() : memref<1x1x1x128xf16>
// CHECK:           [[VAL_52:%.+]] = VPUIP.Copy inputs([[VAL_45]] {{.*}} outputs([[VAL_51]]
// CHECK:           [[VAL_53:%.+]] = memref.alloc() : memref<1x1x1x128xf16>
// CHECK:           [[VAL_54:%.+]] = VPUIP.Copy inputs([[VAL_46]] : memref<1x1x1x128xf16>) outputs([[VAL_53]] : memref<1x1x1x128xf16>) -> memref<1x1x1x128xf16>
// CHECK:           return [[VAL_48]], [[VAL_50]], [[VAL_52]], [[VAL_54]]

}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!DistributedBuff0 = !VPUIP.DistributedBuffer<
    128x1x5x5xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [4, 1, 1, 1],
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    compute_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]],
    memory_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    memory_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]]
}>

  module @VPU.SW {
    func.func nested @builtin_Reverse(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i64, i64, none) attributes {VPU.kernel_code = "reverse.cpp", VPU.kernel_entry = "reverse", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }

// CHECK-LABEL: @TileReverse
// CHECK-SAME:     [[INPUT_0:%.+]]: memref<128x1x5x5xf16>,
// CHECK-SAME:     [[INPUT_1:%.+]]: memref<128x1x5x5xf16>
func.func @TileReverse(%arg0: memref<128x1x5x5xf16>, %arg1: memref<128x1x5x5xf16>) -> memref<128x1x5x5xf16> {
    %0 = VPURT.AllocDistributed -> !DistributedBuff0
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<128x1x5x5xf16>)
        outputs(%0 : !DistributedBuff0) -> !DistributedBuff0
    %2 = VPURT.AllocDistributed -> !DistributedBuff0
    %3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Reverse
                inputs(%1 as %arg2: !DistributedBuff0)
                outputs(%2 as %arg3: !DistributedBuff0) on tile 0
                -> !DistributedBuff0{
        VPUIP.SW.Kernel.run {attrs = [3, 0, [1, 2, 3]]}(%arg2, %arg3) : !DistributedBuff0, !DistributedBuff0
      }
    %alloc = memref.alloc() : memref<128x1x5x5xf16>
    %4 = VPUIP.Copy
        inputs(%3 : !DistributedBuff0)
        outputs(%alloc : memref<128x1x5x5xf16>) -> memref<128x1x5x5xf16>
    %5 = VPUIP.Copy inputs(%4 : memref<128x1x5x5xf16>) outputs(%arg1 : memref<128x1x5x5xf16>) -> memref<128x1x5x5xf16>
    return %5 : memref<128x1x5x5xf16>

    // CHECK:    [[INPUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<128x1x5x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [4, 1, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]]}>
    // CHECK:    [[IN_COPY_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:                    inputs([[INPUT_0]] : memref<128x1x5x5xf16>)
    // CHECK-SAME:                    outputs([[INPUT_CMX]]
    // CHECK-SAME:                    -> !VPUIP.DistributedBuffer<128x1x5x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [4, 1, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]]}>

    // CHECK-DAG:   [[SUBVIEW_IN_0:%.+]] = VPUIP.SubView [[IN_COPY_0]] [64, 0, 0, 0] [64, 1, 5, 5]
    // CHECK-DAG:   [[SUBVIEW_IN_1:%.+]] = VPUIP.SubView [[IN_COPY_0]] [0, 0, 0, 0] [64, 1, 5, 5]

    // CHECK:    [[OUTPUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<128x1x5x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [4, 1, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]]}>

    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [64, 0, 0, 0] [64, 1, 5, 5]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [0, 0, 0, 0] [64, 1, 5, 5]

    // CHECK:    [[REVERSE:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_Reverse
    // CHECK-SAME:                   inputs([[SUBVIEW_IN_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<64x1x5x5xf16,
    // CHECK-SAME:                   [[SUBVIEW_IN_0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<64x1x5x5xf16,
    // CHECK-SAME:                   outputs([[SUBVIEW_OUT_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<64x1x5x5xf16,
    // CHECK-SAME:                   [[SUBVIEW_OUT_0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<64x1x5x5xf16,
    // CHECK-SAME:                   -> (!VPUIP.DistributedBuffer<64x1x5x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [4, 1, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [16, 0, 0, 0], [32, 0, 0, 0], [48, 0, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [16, 0, 0, 0], [32, 0, 0, 0], [48, 0, 0, 0]]}>,
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<64x1x5x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [4, 1, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:         compute_shapes = [[16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5]], compute_offsets = [[0, 0, 0, 0], [16, 0, 0, 0], [32, 0, 0, 0], [48, 0, 0, 0]], memory_shapes = [[16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5]], memory_offsets = [[0, 0, 0, 0], [16, 0, 0, 0], [32, 0, 0, 0], [48, 0, 0, 0]]}>){
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [3, 0, [1, 2, 3]]}({{[^:]+}}, {{[^:]+}})
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [3, 0, [1, 2, 3]]}({{[^:]+}}, {{[^:]+}})
    // CHECK:    }

    // CHECK:    [[CONCAT:%.+]]  = VPUIP.ConcatView inputs([[REVERSE]]#0, [[REVERSE]]#1 : !VPUIP.DistributedBuffer<64x1x5x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [4, 1, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [16, 0, 0, 0], [32, 0, 0, 0], [48, 0, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [16, 0, 0, 0], [32, 0, 0, 0], [48, 0, 0, 0]]}>, !VPUIP.DistributedBuffer<64x1x5x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [4, 1, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [16, 0, 0, 0], [32, 0, 0, 0], [48, 0, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5], [16, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [16, 0, 0, 0], [32, 0, 0, 0], [48, 0, 0, 0]]}>)
    // CHECK-SAME:           outputs({{%[^:]+}} : !VPUIP.DistributedBuffer<128x1x5x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [4, 1, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]]}>) -> !VPUIP.DistributedBuffer<128x1x5x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [4, 1, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5], [32, 1, 5, 5]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0], [96, 0, 0, 0]]}>

    // CHECK:    [[OUTPUT_DDR:%.+]] = memref.alloc() : memref<128x1x5x5xf16>
    // CHECK:    [[OUT_COPY_0:%.+]] = VPUIP.Copy inputs([[CONCAT]]
    // CHECK-SAME:                               outputs([[OUTPUT_DDR]] : memref<128x1x5x5xf16>) -> memref<128x1x5x5xf16>

    // CHECK:    [[RESULT:%.+]] = VPUIP.Copy inputs([[OUT_COPY_0]] : memref<128x1x5x5xf16>) outputs([[INPUT_1]] : memref<128x1x5x5xf16>) -> memref<128x1x5x5xf16>
    // CHECK: return [[RESULT]] : memref<128x1x5x5xf16>
  }

// -----

config.Resources 6 of @NCE at 1.300000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!DistributedBuff0 = !VPUIP.DistributedBuffer<
    1x2x32x56xf16, #NCHW, @CMX_NN, {
    mode = "DUPLICATED",
    num_clusters = 6 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 2, 32, 56], [1, 2, 32, 56], [1, 2, 32, 56], [1, 2, 32, 56], [1, 2, 32, 56], [1, 2, 32, 56]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    memory_shapes = [[1, 2, 32, 56], [1, 2, 32, 56], [1, 2, 32, 56], [1, 2, 32, 56], [1, 2, 32, 56], [1, 2, 32, 56]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
}>

!DistributedBuff1 = !VPUIP.DistributedBuffer<
    1x90x1x1xsi32, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 6, 1, 1],
    num_clusters = 6 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 15, 1, 1], [1, 15, 1, 1], [1, 15, 1, 1], [1, 15, 1, 1], [1, 15, 1, 1], [1, 15, 1, 1]],
    compute_offsets = [[0, 0, 0, 0], [0, 15, 0, 0], [0, 30, 0, 0], [0, 45, 0, 0], [0, 60, 0, 0], [0, 75, 0, 0]],
    memory_shapes = [[1, 15, 1, 1], [1, 15, 1, 1], [1, 15, 1, 1], [1, 15, 1, 1], [1, 15, 1, 1], [1, 15, 1, 1]],
    memory_offsets = [[0, 0, 0, 0], [0, 15, 0, 0], [0, 30, 0, 0], [0, 45, 0, 0], [0, 60, 0, 0], [0, 75, 0, 0]]
}>

!DistributedBuff2 = !VPUIP.DistributedBuffer<
    1x2x90x56xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 6, 1],
    num_clusters = 6 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 2, 15, 56], [1, 2, 15, 56], [1, 2, 15, 56], [1, 2, 15, 56], [1, 2, 15, 56], [1, 2, 15, 56]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 15, 0], [0, 0, 30, 0], [0, 0, 45, 0], [0, 0, 60, 0], [0, 0, 75, 0]],
    memory_shapes = [[1, 2, 15, 56], [1, 2, 15, 56], [1, 2, 15, 56], [1, 2, 15, 56], [1, 2, 15, 56], [1, 2, 15, 56]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 15, 0], [0, 0, 30, 0], [0, 0, 45, 0], [0, 0, 60, 0], [0, 0, 75, 0]]
}>

module @VPU.SW {
  func.func nested @builtin_Gather(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i64, i64, i64) attributes {VPU.kernel_code = "gather.cpp", VPU.kernel_entry = "gather"}
  func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

func.func @NotTileGatherInputAtHighestDimButNotOutput() -> memref<1x2x90x56xf16> {
    %0 = VPURT.AllocDistributed -> !DistributedBuff0
    %1 = VPURT.AllocDistributed -> !DistributedBuff1
    %2 = VPURT.AllocDistributed -> !DistributedBuff2
    %3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Gather
                inputs(%0 as %arg0: !DistributedBuff0,
                       %1 as %arg1: !DistributedBuff1)
                outputs(%2 as %arg2: !DistributedBuff2) on tile 0
          -> !DistributedBuff2{
                VPUIP.SW.Kernel.run {attrs = [1, 1, 2]}(%arg0, %arg1, %arg2) : !DistributedBuff0, !DistributedBuff1, !DistributedBuff2
          }

    %4 = memref.alloc() : memref<1x2x90x56xf16>
    %5 = VPUIP.Copy
        inputs(%3 : !DistributedBuff2)
        outputs(%4 : memref<1x2x90x56xf16>) -> memref<1x2x90x56xf16>

    return %5: memref<1x2x90x56xf16>

    // CHECK:    [[CLUSTER_GATHER:%.+]] = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Gather
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [1, 1, 2]}({{[^:]+}}, {{[^:]+}}, {{[^:]+}}) : !VPUIP.DistributedBuffer<1x2x32x56xf16,
    // CHECK-SAME:                                                                               , !VPUIP.DistributedBuffer<1x90x1x1xsi32,
    // CHECK-SAME:                                                                               , !VPUIP.DistributedBuffer<1x2x90x56xf16,

}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module @VPU.SW {
    func.func nested @builtin_PRelu(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "prelu_fp16.cpp", VPU.kernel_entry = "prelu_fp16", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!origDistType = !VPUIP.DistributedBuffer<1x64x1x41xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                                compute_shapes = [[1, 16, 1, 41], [1, 16, 1, 41], [1, 16, 1, 41], [1, 16, 1, 41]],
                                compute_offsets = [[0, 0, 0, 0], [0, 16, 0, 0], [0, 32, 0, 0], [0, 48, 0, 0]],
                                memory_shapes = [[1, 16, 1, 41], [1, 16, 1, 41], [1, 16, 1, 41], [1, 16, 1, 41]],
                                memory_offsets = [[0, 0, 0, 0], [0, 16, 0, 0], [0, 32, 0, 0], [0, 48, 0, 0]]}>

!origDistType1 = !VPUIP.DistributedBuffer<1x64x1x1xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                                compute_shapes = [[1, 16, 1, 1], [1, 16, 1, 1], [1, 16, 1, 1], [1, 16, 1, 1]],
                                compute_offsets = [[0, 0, 0, 0], [0, 16, 0, 0], [0, 32, 0, 0], [0, 48, 0, 0]],
                                memory_shapes = [[1, 16, 1, 1], [1, 16, 1, 1], [1, 16, 1, 1], [1, 16, 1, 1]],
                                memory_offsets = [[0, 0, 0, 0], [0, 16, 0, 0], [0, 32, 0, 0], [0, 48, 0, 0]]}>

// CHECK-LABEL:   @TilePReLU
// CHECK-SAME:    [[INPUT0:%.+]]: !VPUIP.DistributedBuffer<1x64x1x41xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64
// CHECK-SAME:    [[INPUT1:%.+]]: !VPUIP.DistributedBuffer<1x64x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64
func.func @TilePReLU(%input0: !origDistType, %input1: !origDistType1)
        -> !origDistType {
    %0 = VPURT.AllocDistributed -> !origDistType
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_PRelu inputs(
        %input0 as %arg0: !origDistType,
        %input1 as %arg1: !origDistType1)
        outputs(%0 as %arg2: !origDistType) on tile 0
            -> !origDistType{
        VPUIP.SW.Kernel.run(%arg0, %arg1, %arg2) : !origDistType, !origDistType1, !origDistType
      }

    return %1: !origDistType

    // CHECK-DAG:   [[SUBVIEW_0_0:%.+]] = VPUIP.SubView [[INPUT1]] [0, 32, 0, 0] [1, 32, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_0_1:%.+]] = VPUIP.SubView [[INPUT0]] [0, 32, 0, 0] [1, 32, 1, 41]
    // CHECK-DAG:   [[SUBVIEW_1_0:%.+]] = VPUIP.SubView [[INPUT1]] [0, 0, 0, 0] [1, 32, 1, 1]
    // CHECK-DAG:   [[SUBVIEW_1_1:%.+]] = VPUIP.SubView [[INPUT0]] [0, 0, 0, 0] [1, 32, 1, 41]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 32, 0, 0] [1, 32, 1, 41]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 32, 1, 41]

    // CHECK:       [[PRELU:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 8, 1, 41], [1, 8, 1, 41], [1, 8, 1, 41], [1, 8, 1, 41]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 8, 1, 41], [1, 8, 1, 41], [1, 8, 1, 41], [1, 8, 1, 41]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 16, 0, 0], [0, 24, 0, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x32x1x41xf16, {order = #NCHW, strides = [2624, 41, 41, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x32x1x1xf16, {order = #NCHW, strides = [64, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x32x1x41xf16, {order = #NCHW, strides = [2624, 41, 41, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x32x1x41xf16, {order = #NCHW, strides = [2624, 41, 41, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x32x1x1xf16, {order = #NCHW, strides = [64, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x32x1x41xf16, {order = #NCHW, strides = [2624, 41, 41, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
}

// -----
#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MemPermute(memref<*xui8, [@CMX_NN, 0]>, memref<*xui8, [@CMX_NN, 0]>, none) attributes {VPU.kernel_code = "reorder.cpp", VPU.kernel_entry = "reorder", VPU.kernel_name = "reorder", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: func.func @TileMemPermute
// CHECK-SAME:  ([[ARG0:%.+]]: memref<1x4x70x2560xui8, {order = #NHWC}, [@CMX_NN, 0]>) -> memref<1x4x70x2560xui8, [@CMX_NN, 0]> {
func.func @TileMemPermute(%arg0 : memref<1x4x70x2560xui8, {order = #NHWC}, [@CMX_NN, 0]>) -> memref<1x4x70x2560xui8, [@CMX_NN, 0]> {
    %alloc = memref.alloc() : memref<1x4x70x2560xui8, [@CMX_NN, 0]>
    %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MemPermute inputs(%arg0 as %arg2: memref<1x4x70x2560xui8, {order = #NHWC}, [@CMX_NN, 0]>) outputs(%alloc as %arg3: memref<1x4x70x2560xui8, [@CMX_NN, 0]>) on tile 0 -> memref<1x4x70x2560xui8, [@CMX_NN, 0]>{
      VPUIP.SW.Kernel.run {attrs = [[1, 2, 0, 3]]}(%arg2, %arg3) : memref<1x4x70x2560xui8, {order = #NHWC}, [@CMX_NN, 0]>, memref<1x4x70x2560xui8, [@CMX_NN, 0]>
    }

    // CHECK:       [[ALLOC:%.+]] = memref.alloc() : memref<1x4x70x2560xui8, [@CMX_NN, 0]>
    // CHECK:       [[SUBVIEW0:%.+]] = VPUIP.SubView [[ARG0]] [0, 0, 0, 0] [1, 4, 35, 2560] : memref<1x4x70x2560xui8, {order = #NHWC}, [@CMX_NN, 0]> to memref<1x4x35x2560xui8, {order = #NHWC, strides = [716800, 1, 10240, 4]}, [@CMX_NN, 0]>
    // CHECK:       [[SUBVIEW1:%.+]] = VPUIP.SubView [[ALLOC]] [0, 0, 0, 0] [1, 4, 35, 2560] : memref<1x4x70x2560xui8, [@CMX_NN, 0]> to memref<1x4x35x2560xui8, {order = #NCHW, strides = [716800, 179200, 2560, 1]}, [@CMX_NN, 0]>
    // CHECK:       [[SUBVIEW2:%.+]] = VPUIP.SubView [[ARG0]] [0, 0, 35, 0] [1, 4, 35, 2560] : memref<1x4x70x2560xui8, {order = #NHWC}, [@CMX_NN, 0]> to memref<1x4x35x2560xui8, {order = #NHWC, strides = [716800, 1, 10240, 4]}, [@CMX_NN, 0]>
    // CHECK:       [[SUBVIEW3:%.+]] = VPUIP.SubView [[ALLOC]] [0, 0, 35, 0] [1, 4, 35, 2560] : memref<1x4x70x2560xui8, [@CMX_NN, 0]> to memref<1x4x35x2560xui8, {order = #NCHW, strides = [716800, 179200, 2560, 1]}, [@CMX_NN, 0]>

    // CHECK:       [[RESULTS:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MemPermute
    // CHECK-SAME:    inputs([[SUBVIEW0]] as [[ARG1:%.+]]: memref<1x4x35x2560xui8, {order = #NHWC, strides = [716800, 1, 10240, 4]}, [@CMX_NN, 0]>,
    // CHECK-SAME:           [[SUBVIEW2]] as [[ARG2:%.+]]: memref<1x4x35x2560xui8, {order = #NHWC, strides = [716800, 1, 10240, 4]}, [@CMX_NN, 0]>)
    // CHECK-SAME:    outputs([[SUBVIEW1]] as [[ARG3:%.+]]: memref<1x4x35x2560xui8, {order = #NCHW, strides = [716800, 179200, 2560, 1]}, [@CMX_NN, 0]>,
    // CHECK-SAME:            [[SUBVIEW3]] as [[ARG4:%.+]]: memref<1x4x35x2560xui8, {order = #NCHW, strides = [716800, 179200, 2560, 1]}, [@CMX_NN, 0]>)
    // CHECK-SAME:    on tile 0
    // CHECK{LITERAL}:       VPUIP.SW.Kernel.run {attrs = [[1, 2, 0, 3]]}
    // CHECK-SAME:      ([[ARG1]], [[ARG3]]) : memref<1x4x35x2560xui8, {order = #NHWC, strides = [716800, 1, 10240, 4]}, [@CMX_NN, 0]>, memref<1x4x35x2560xui8, {order = #NCHW, strides = [716800, 179200, 2560, 1]}, [@CMX_NN, 0]>
    // CHECK{LITERAL}:   VPUIP.SW.Kernel.run {attrs = [[1, 2, 0, 3]]}
    // CHECK-SAME:      ([[ARG2]], [[ARG4]]) : memref<1x4x35x2560xui8, {order = #NHWC, strides = [716800, 1, 10240, 4]}, [@CMX_NN, 0]>, memref<1x4x35x2560xui8, {order = #NCHW, strides = [716800, 179200, 2560, 1]}, [@CMX_NN, 0]>

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[RESULTS]]#0, [[RESULTS]]#1 : memref<1x4x35x2560xui8, {order = #NCHW, strides = [716800, 179200, 2560, 1]}, [@CMX_NN, 0]>,
    // CHECK-SAME:  memref<1x4x35x2560xui8, {order = #NCHW, strides = [716800, 179200, 2560, 1]}, [@CMX_NN, 0]>) outputs([[ALLOC]] : memref<1x4x70x2560xui8, [@CMX_NN, 0]>) -> memref<1x4x70x2560xui8, [@CMX_NN, 0]>
    // CHECK:       return [[CONCAT]] : memref<1x4x70x2560xui8, [@CMX_NN, 0]>

    return %results : memref<1x4x70x2560xui8, [@CMX_NN, 0]>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MemPermute(memref<*xui8, [@CMX_NN, 0]>, memref<*xui8, [@CMX_NN, 0]>, none) attributes {VPU.kernel_code = "reorder.cpp", VPU.kernel_entry = "reorder", VPU.kernel_name = "reorder", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: func.func @DontTileMemPermuteDMA
// CHECK-SAME:  ([[ARG0:%.+]]: memref<1x4x70x128xui8, {order = #NHWC}, [@CMX_NN, 0]>) -> memref<1x4x70x128xui8, [@CMX_NN, 0]> {
func.func @DontTileMemPermuteDMA(%arg0 : memref<1x4x70x128xui8, {order = #NHWC}, [@CMX_NN, 0]>) -> memref<1x4x70x128xui8, [@CMX_NN, 0]> {
    %alloc = memref.alloc() : memref<1x4x70x128xui8, [@CMX_NN, 0]>
    %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MemPermute inputs(%arg0 as %arg2: memref<1x4x70x128xui8, {order = #NHWC}, [@CMX_NN, 0]>) outputs(%alloc as %arg3: memref<1x4x70x128xui8, [@CMX_NN, 0]>) on tile 0 -> memref<1x4x70x128xui8, [@CMX_NN, 0]>{
      VPUIP.SW.Kernel.run {attrs = [[1, 2, 0, 3]]}(%arg2, %arg3) : memref<1x4x70x128xui8, {order = #NHWC}, [@CMX_NN, 0]>, memref<1x4x70x128xui8, [@CMX_NN, 0]>
    }

    // CHECK:       [[ALLOC:%.+]] = memref.alloc() : memref<1x4x70x128xui8, [@CMX_NN, 0]>
    // CHECK:        VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MemPermute
    // CHECK:        VPUIP.SW.Kernel.run
    // CHECK-NOT:    VPUIP.SW.Kernel.run

    return %results : memref<1x4x70x128xui8, [@CMX_NN, 0]>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MemPermute(memref<*xui8, [@CMX_NN, 0]>, memref<*xui8, [@CMX_NN, 0]>, none) attributes {VPU.kernel_code = "reorder.cpp", VPU.kernel_entry = "reorder", VPU.kernel_name = "reorder", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: func.func @TileMemPermuteComplex
// CHECK-SAME:  ([[ARG0:%.+]]: memref<5x5x25x1xf16, {order = #NHWC}, [@CMX_NN, 0]>) -> memref<1x5x25x5xf16, [@CMX_NN, 0]> {
func.func @TileMemPermuteComplex(%arg0 : memref<5x5x25x1xf16, {order = #NHWC}, [@CMX_NN, 0]>) -> memref<1x5x25x5xf16, [@CMX_NN, 0]> {
    %alloc = memref.alloc() : memref<1x5x25x5xf16, [@CMX_NN, 0]>
    %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MemPermute inputs(%arg0 as %arg1: memref<5x5x25x1xf16, {order = #NHWC}, [@CMX_NN, 0]>) outputs(%alloc as %arg2: memref<1x5x25x5xf16, [@CMX_NN, 0]>) on tile 0 -> memref<1x5x25x5xf16, [@CMX_NN, 0]>{
      VPUIP.SW.Kernel.run {attrs = [[3, 2, 0, 1]]}(%arg1, %arg2) : memref<5x5x25x1xf16, {order = #NHWC}, [@CMX_NN, 0]>, memref<1x5x25x5xf16, [@CMX_NN, 0]>
    }

    // CHECK:       [[ALLOC:%.+]] = memref.alloc() : memref<1x5x25x5xf16, [@CMX_NN, 0]>
    // CHECK:       [[SUBVIEW0:%.+]] = VPUIP.SubView [[ARG0]] [0, 0, 0, 0] [5, 5, 13, 1] : memref<5x5x25x1xf16, {order = #NHWC}, [@CMX_NN, 0]> to memref<5x5x13x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, [@CMX_NN, 0]>
    // CHECK:       [[SUBVIEW1:%.+]] = VPUIP.SubView [[ALLOC]] [0, 0, 0, 0] [1, 5, 13, 5] : memref<1x5x25x5xf16, [@CMX_NN, 0]> to memref<1x5x13x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, [@CMX_NN, 0]>
    // CHECK:       [[SUBVIEW2:%.+]] = VPUIP.SubView [[ARG0]] [0, 0, 13, 0] [5, 5, 12, 1] : memref<5x5x25x1xf16, {order = #NHWC}, [@CMX_NN, 0]> to memref<5x5x12x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, [@CMX_NN, 0]>
    // CHECK:       [[SUBVIEW3:%.+]] = VPUIP.SubView [[ALLOC]] [0, 0, 13, 0] [1, 5, 12, 5] : memref<1x5x25x5xf16, [@CMX_NN, 0]> to memref<1x5x12x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, [@CMX_NN, 0]>

    // CHECK:       [[RESULTS:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MemPermute
    // CHECK-SAME:    inputs([[SUBVIEW0]] as [[ARG1:%.+]]: memref<5x5x13x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, [@CMX_NN, 0]>,
    // CHECK-SAME:           [[SUBVIEW2]] as [[ARG2:%.+]]: memref<5x5x12x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, [@CMX_NN, 0]>)
    // CHECK-SAME:    outputs([[SUBVIEW1]] as [[ARG3:%.+]]: memref<1x5x13x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, [@CMX_NN, 0]>,
    // CHECK-SAME:            [[SUBVIEW3]] as [[ARG4:%.+]]: memref<1x5x12x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, [@CMX_NN, 0]>)
    // CHECK-SAME:    on tile 0
    // CHECK{LITERAL}:       VPUIP.SW.Kernel.run {attrs = [[3, 2, 0, 1]]}
    // CHECK-SAME:      ([[ARG1]], [[ARG3]]) : memref<5x5x13x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, [@CMX_NN, 0]>, memref<1x5x13x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, [@CMX_NN, 0]>
    // CHECK{LITERAL}:   VPUIP.SW.Kernel.run {attrs = [[3, 2, 0, 1]]}
    // CHECK-SAME:      ([[ARG2]], [[ARG4]]) : memref<5x5x12x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, [@CMX_NN, 0]>, memref<1x5x12x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, [@CMX_NN, 0]>

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[RESULTS]]#0, [[RESULTS]]#1 : memref<1x5x13x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, [@CMX_NN, 0]>,
    // CHECK-SAME:  memref<1x5x12x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, [@CMX_NN, 0]>) outputs([[ALLOC]] : memref<1x5x25x5xf16, [@CMX_NN, 0]>) -> memref<1x5x25x5xf16, [@CMX_NN, 0]>
    // CHECK:       return [[CONCAT]] : memref<1x5x25x5xf16, [@CMX_NN, 0]>

    return %results : memref<1x5x25x5xf16, [@CMX_NN, 0]>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// Distributed buffer type aliases
!InputDistributedBuffer = !VPUIP.DistributedBuffer<
  5x5x25x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
  compute_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]],
  memory_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>

!OutputDistributedBuffer = !VPUIP.DistributedBuffer<
1x5x25x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
compute_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]],
 memory_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>



config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MemPermute(memref<*xui8, [@CMX_NN, 0]>, memref<*xui8, [@CMX_NN, 0]>, none) attributes {VPU.kernel_code = "reorder.cpp", VPU.kernel_entry = "reorder", VPU.kernel_name = "reorder", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: func.func @TileMemPermuteMultiClustered
// CHECK-SAME:  ([[ARG0:%.+]]: memref<5x5x25x1xf16, {order = #NHWC}, [@CMX_NN, 0]>) -> memref<1x5x25x5xf16> {
func.func @TileMemPermuteMultiClustered(%arg0 : memref<5x5x25x1xf16, {order = #NHWC}, [@CMX_NN, 0]>) -> memref<1x5x25x5xf16> {
  %0 = VPURT.AllocDistributed -> !InputDistributedBuffer
  %1 = VPUIP.Copy
      inputs(%arg0 : memref<5x5x25x1xf16, {order = #NHWC}, [@CMX_NN, 0]>)
      outputs(%0 : !InputDistributedBuffer)  ->  !InputDistributedBuffer

  %3 = VPURT.AllocDistributed -> !OutputDistributedBuffer
  %4 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MemPermute
              inputs(%1 as %arg1: !InputDistributedBuffer)
              outputs(%3 as %arg2: !OutputDistributedBuffer) on tile 0
              -> !OutputDistributedBuffer {
      VPUIP.SW.Kernel.run {attrs = [[3, 2, 0, 1]]}(%arg1, %arg2) : !InputDistributedBuffer, !OutputDistributedBuffer
    }

  %5= memref.alloc() : memref<1x5x25x5xf16>
  %6 = VPUIP.Copy
        inputs(%4 : !OutputDistributedBuffer)
        outputs(%5 : memref<1x5x25x5xf16>) -> memref<1x5x25x5xf16>



    // CHECK:       [[ALLOC0:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<5x5x25x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}: compute_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]], memory_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>
    // CHECK:       [[COPY0:%.+]] = VPUIP.Copy inputs([[ARG0]] : memref<5x5x25x1xf16, {order = #NHWC}, [@CMX_NN, 0]>) outputs([[ALLOC0]] : !VPUIP.DistributedBuffer<5x5x25x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}: compute_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]], memory_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>) ->
    // CHECK-SAME{LITERAL}: !VPUIP.DistributedBuffer<5x5x25x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}: compute_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]], memory_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>

    // CHECK:       [[SUBVIEW1:%.+]] = VPUIP.SubView [[COPY0]] [0, 0, 15, 0] [5, 5, 10, 1]
    // CHECK{LITERAL}: {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 7, 0]], explicit_output_shapes = [[5, 5, 4, 1], [5, 5, 3, 1], [5, 5, 3, 1]]} : !VPUIP.DistributedBuffer<5x5x25x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]], memory_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>
    // CHECK-SAME{LITERAL}: to !VPUIP.DistributedBuffer<5x5x10x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[5, 5, 4, 1], [5, 5, 3, 1], [5, 5, 3, 1]], compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 7, 0]], memory_shapes = [[5, 5, 4, 1], [5, 5, 3, 1], [5, 5, 3, 1]], memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 7, 0]]}>

    // CHECK:           [[SUBVIEW0:%.+]] = VPUIP.SubView [[COPY0]] [0, 0, 0, 0] [5, 5, 15, 1]
    // CHECK{LITERAL}:  {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]], explicit_output_shapes = [[5, 5, 5, 1], [5, 5, 5, 1], [5, 5, 5, 1]]} : !VPUIP.DistributedBuffer<5x5x25x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]], memory_shapes = [[5, 5, 9, 1], [5, 5, 8, 1], [5, 5, 8, 1]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>
    // CHECK-SAME{LITERAL}: to !VPUIP.DistributedBuffer<5x5x15x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[5, 5, 5, 1], [5, 5, 5, 1], [5, 5, 5, 1]], compute_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]], memory_shapes = [[5, 5, 5, 1], [5, 5, 5, 1], [5, 5, 5, 1]], memory_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]]}>

    // CHECK:           [[ALLOC1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x5x25x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}: compute_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]], memory_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>

    // CHECK:           [[SUBVIEW3:%.+]] = VPUIP.SubView [[ALLOC1]] [0, 0, 15, 0] [1, 5, 10, 5]
    // CHECK{LITERAL}:  {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 7, 0]], explicit_output_shapes = [[1, 5, 4, 5], [1, 5, 3, 5], [1, 5, 3, 5]]} : !VPUIP.DistributedBuffer<1x5x25x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]], memory_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>
    // CHECK-SAME{LITERAL}: to !VPUIP.DistributedBuffer<1x5x10x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[1, 5, 4, 5], [1, 5, 3, 5], [1, 5, 3, 5]], compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 7, 0]], memory_shapes = [[1, 5, 4, 5], [1, 5, 3, 5], [1, 5, 3, 5]], memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 7, 0]]}>

    // CHECK:       [[SUBVIEW2:%.+]] = VPUIP.SubView [[ALLOC1]] [0, 0, 0, 0] [1, 5, 15, 5]
    // CHECK{LITERAL}: {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]], explicit_output_shapes = [[1, 5, 5, 5], [1, 5, 5, 5], [1, 5, 5, 5]]} : !VPUIP.DistributedBuffer<1x5x25x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]], memory_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>
    // CHECK-SAME{LITERAL}: to !VPUIP.DistributedBuffer<1x5x15x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[1, 5, 5, 5], [1, 5, 5, 5], [1, 5, 5, 5]], compute_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]], memory_shapes = [[1, 5, 5, 5], [1, 5, 5, 5], [1, 5, 5, 5]], memory_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]]}>

    // CHECK:       [[RESULTS:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>}
    // CHECK-SAME:  @VPU.SW::@builtin_MemPermute inputs([[SUBVIEW0]] as [[ARG1:%.+]]: !VPUIP.DistributedBuffer<5x5x15x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}: compute_shapes = [[5, 5, 5, 1], [5, 5, 5, 1], [5, 5, 5, 1]], compute_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]], memory_shapes = [[5, 5, 5, 1], [5, 5, 5, 1], [5, 5, 5, 1]], memory_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]]}>,
    // CHECK-SAME:  [[SUBVIEW1]] as [[ARG2:%.+]]: !VPUIP.DistributedBuffer<5x5x10x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}: compute_shapes = [[5, 5, 4, 1], [5, 5, 3, 1], [5, 5, 3, 1]], compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 7, 0]], memory_shapes = [[5, 5, 4, 1], [5, 5, 3, 1], [5, 5, 3, 1]], memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 7, 0]]}>)
    // CHECK-SAME:  outputs([[SUBVIEW2]] as [[ARG3:%.+]]: !VPUIP.DistributedBuffer<1x5x15x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}: compute_shapes = [[1, 5, 5, 5], [1, 5, 5, 5], [1, 5, 5, 5]], compute_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]], memory_shapes = [[1, 5, 5, 5], [1, 5, 5, 5], [1, 5, 5, 5]], memory_offsets = [[0, 0, 0, 0], [0, 0, 5, 0], [0, 0, 10, 0]]}>,
    // CHECK-SAME:  [[SUBVIEW3]] as [[ARG4:%.+]]: !VPUIP.DistributedBuffer<1x5x10x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}: compute_shapes = [[1, 5, 4, 5], [1, 5, 3, 5], [1, 5, 3, 5]], compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 7, 0]], memory_shapes = [[1, 5, 4, 5], [1, 5, 3, 5], [1, 5, 3, 5]], memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 7, 0]]}>)

    // CHECK-SAME{LITERAL}:  inputStrides([[45, 1, 5, 5], [40, 1, 5, 5], [40, 1, 5, 5]]) outputStrides([[225, 45, 5, 1], [200, 40, 5, 1], [200, 40, 5, 1]]) on tile 0

    // CHECK{LITERAL}:  VPUIP.SW.Kernel.run {attrs = [[3, 2, 0, 1]]}
    // CHECK-SAME:      ([[ARG1]], [[ARG3]]) : !VPUIP.DistributedBuffer<5x5x15x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,

    // CHECK{LITERAL}: VPUIP.SW.Kernel.run {attrs = [[3, 2, 0, 1]]}
    // CHECK-SAME:      ([[ARG2]], [[ARG4]]) : !VPUIP.DistributedBuffer<5x5x10x1xf16, {order = #NHWC, strides = [125, 1, 5, 5]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[RESULTS]]#0, [[RESULTS]]#1 : !VPUIP.DistributedBuffer<1x5x15x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME:  !VPUIP.DistributedBuffer<1x5x10x5xf16, {order = #NCHW, strides = [625, 125, 5, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME: outputs([[ALLOC1]] : !VPUIP.DistributedBuffer<1x5x25x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}: compute_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]], memory_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>)
    // CHECK-SAME:  -> !VPUIP.DistributedBuffer<1x5x25x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}: compute_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]], memory_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>
    // CHECK:       [[ALLOC:%.+]] = memref.alloc() : memref<1x5x25x5xf16>
    // CHECK:       [[COPY1:%.+]] = VPUIP.Copy inputs([[CONCAT]] : !VPUIP.DistributedBuffer<1x5x25x5xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}: compute_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], compute_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]], memory_shapes = [[1, 5, 9, 5], [1, 5, 8, 5], [1, 5, 8, 5]], memory_offsets = [[0, 0, 0, 0], [0, 0, 9, 0], [0, 0, 17, 0]]}>)
    // CHECK: outputs([[ALLOC]] : memref<1x5x25x5xf16>) -> memref<1x5x25x5xf16>
    // CHECK:       return [[COPY1]] : memref<1x5x25x5xf16>

    return %6: memref<1x5x25x5xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// Distributed buffer type aliases
!InputDistributedBuffer = !VPUIP.DistributedBuffer<
  128x2x36x68xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, uniform_distributed_segments,
  compute_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]],
  memory_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]]}>

!OutputDistributedBuffer = !VPUIP.DistributedBuffer<
  36x2x68x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
  compute_shapes = [[36, 2, 23, 128], [36, 2, 23, 128], [36, 2, 22, 128]], compute_offsets = [[0, 0, 0, 0], [0, 0, 23, 0], [0, 0, 46, 0]],
  memory_shapes = [[36, 2, 23, 128], [36, 2, 23, 128], [36, 2, 22, 128]], memory_offsets = [[0, 0, 0, 0], [0, 0, 23, 0], [0, 0, 46, 0]]}>

config.Resources 4 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MemPermute(memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, none) attributes {VPU.kernel_code = "reorder.cpp", VPU.kernel_entry = "reorder", VPU.kernel_name = "reorder", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}


// CHECK-LABEL: func.func @TileMemPermuteWithNCHWInAndOutClustered
// CHECK-SAME:  ([[ARG0:%.+]]: memref<128x2x36x68xf16, [@CMX_NN, 0]>) -> memref<36x2x68x128xf16, [@CMX_NN, 0]> {
func.func @TileMemPermuteWithNCHWInAndOutClustered(%arg0 : memref<128x2x36x68xf16, [@CMX_NN, 0]>) -> memref<36x2x68x128xf16, [@CMX_NN, 0]> {
    %0 = VPURT.AllocDistributed -> !InputDistributedBuffer
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<128x2x36x68xf16, [@CMX_NN, 0]>)
        outputs(%0 : !InputDistributedBuffer)  ->  !InputDistributedBuffer
    %3 = VPURT.AllocDistributed -> !OutputDistributedBuffer

    %4 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MemPermute
                inputs(%0 as %arg1: !InputDistributedBuffer)
                outputs(%3 as %arg2: !OutputDistributedBuffer) on tile 0
                -> !OutputDistributedBuffer {
      VPUIP.SW.Kernel.run {attrs = [[3, 0, 2, 1]]}(%arg1, %arg2) : !InputDistributedBuffer, !OutputDistributedBuffer
    }
    %5= memref.alloc() : memref<36x2x68x128xf16, [@CMX_NN, 0]>
    %6 = VPUIP.Copy
            inputs(%4 : !OutputDistributedBuffer)
            outputs(%5 : memref<36x2x68x128xf16, [@CMX_NN, 0]>) -> memref<36x2x68x128xf16, [@CMX_NN, 0]>

    return %6 : memref<36x2x68x128xf16, [@CMX_NN, 0]>

    // CHECK:       [[ALLOC0:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<128x2x36x68xf16, #NCHW, @CMX_NN,
    // CHECK{LITERAL}:  {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]], memory_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]]}>
    // CHECK:       [[SUBVIEW1:%.+]] = VPUIP.SubView [[ALLOC0]] [0, 0, 0, 36] [128, 2, 36, 32]
    // CHECK{LITERAL}:  {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 0, 11], [0, 0, 0, 22]], explicit_output_shapes = [[128, 2, 36, 11], [128, 2, 36, 11], [128, 2, 36, 10]]} : !VPUIP.DistributedBuffer<128x2x36x68xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]], memory_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]]}>
    // CHECK{LITERAL}:  to !VPUIP.DistributedBuffer<128x2x36x32xf16, {order = #NCHW, strides = [4896, 2448, 68, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[128, 2, 36, 11], [128, 2, 36, 11], [128, 2, 36, 10]], compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 11], [0, 0, 0, 22]], memory_shapes = [[128, 2, 36, 11], [128, 2, 36, 11], [128, 2, 36, 10]], memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 11], [0, 0, 0, 22]]}>
    // CHECK:       [[SUBVIEW0:%.+]] = VPUIP.SubView [[ALLOC0]] [0, 0, 0, 0] [128, 2, 36, 36]
    // CHECK{LITERAL}:  {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 0, 12], [0, 0, 0, 24]], explicit_output_shapes = [[128, 2, 36, 12], [128, 2, 36, 12], [128, 2, 36, 12]]} : !VPUIP.DistributedBuffer<128x2x36x68xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]], memory_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]]}>
    // CHECK{LITERAL}:  to !VPUIP.DistributedBuffer<128x2x36x36xf16, {order = #NCHW, strides = [4896, 2448, 68, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[128, 2, 36, 12], [128, 2, 36, 12], [128, 2, 36, 12]], compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 12], [0, 0, 0, 24]], memory_shapes = [[128, 2, 36, 12], [128, 2, 36, 12], [128, 2, 36, 12]], memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 12], [0, 0, 0, 24]]}>
    // CHECK:       [[COPY0:%.+]] = VPUIP.Copy inputs([[ARG0]] : memref<128x2x36x68xf16, [@CMX_NN, 0]>) outputs([[ALLOC0]] : !VPUIP.DistributedBuffer<128x2x36x68xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK{LITERAL}:  compute_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]], memory_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]]}>) ->
    // CHECK{LITERAL}:  !VPUIP.DistributedBuffer<128x2x36x68xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]], memory_shapes = [[128, 2, 36, 23], [128, 2, 36, 23], [128, 2, 36, 22]], memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 23], [0, 0, 0, 46]]}>

    // CHECK:       [[ALLOC1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<36x2x68x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK{LITERAL}:  compute_shapes = [[36, 2, 23, 128], [36, 2, 23, 128], [36, 2, 22, 128]], compute_offsets = [[0, 0, 0, 0], [0, 0, 23, 0], [0, 0, 46, 0]], memory_shapes = [[36, 2, 23, 128], [36, 2, 23, 128], [36, 2, 22, 128]], memory_offsets = [[0, 0, 0, 0], [0, 0, 23, 0], [0, 0, 46, 0]]}>
    // CHECK:       [[SUBVIEW3:%.+]] = VPUIP.SubView [[ALLOC1]] [0, 0, 36, 0] [36, 2, 32, 128]
    // CHECK{LITERAL}:  {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0]], explicit_output_shapes = [[36, 2, 11, 128], [36, 2, 11, 128], [36, 2, 10, 128]]} : !VPUIP.DistributedBuffer<36x2x68x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[36, 2, 23, 128], [36, 2, 23, 128], [36, 2, 22, 128]], compute_offsets = [[0, 0, 0, 0], [0, 0, 23, 0], [0, 0, 46, 0]], memory_shapes = [[36, 2, 23, 128], [36, 2, 23, 128], [36, 2, 22, 128]], memory_offsets = [[0, 0, 0, 0], [0, 0, 23, 0], [0, 0, 46, 0]]}>
    // CHECK{LITERAL}:  to !VPUIP.DistributedBuffer<36x2x32x128xf16, {order = #NCHW, strides = [17408, 8704, 128, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[36, 2, 11, 128], [36, 2, 11, 128], [36, 2, 10, 128]], compute_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0]], memory_shapes = [[36, 2, 11, 128], [36, 2, 11, 128], [36, 2, 10, 128]], memory_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0]]}>
    // CHECK:       [[SUBVIEW2:%.+]] = VPUIP.SubView [[ALLOC1]] [0, 0, 0, 0] [36, 2, 36, 128]
    // CHECK{LITERAL}:  {explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 12, 0], [0, 0, 24, 0]], explicit_output_shapes = [[36, 2, 12, 128], [36, 2, 12, 128], [36, 2, 12, 128]]} : !VPUIP.DistributedBuffer<36x2x68x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[36, 2, 23, 128], [36, 2, 23, 128], [36, 2, 22, 128]], compute_offsets = [[0, 0, 0, 0], [0, 0, 23, 0], [0, 0, 46, 0]], memory_shapes = [[36, 2, 23, 128], [36, 2, 23, 128], [36, 2, 22, 128]], memory_offsets = [[0, 0, 0, 0], [0, 0, 23, 0], [0, 0, 46, 0]]}>
    // CHECK{LITERAL}:  to !VPUIP.DistributedBuffer<36x2x36x128xf16, {order = #NCHW, strides = [17408, 8704, 128, 1]}, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[36, 2, 12, 128], [36, 2, 12, 128], [36, 2, 12, 128]], compute_offsets = [[0, 0, 0, 0], [0, 0, 12, 0], [0, 0, 24, 0]], memory_shapes = [[36, 2, 12, 128], [36, 2, 12, 128], [36, 2, 12, 128]], memory_offsets = [[0, 0, 0, 0], [0, 0, 12, 0], [0, 0, 24, 0]]}>

    // CHECK:       [[RESULTS:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>}
    // CHECK-SAME:  @VPU.SW::@builtin_MemPermute
    // CHECK:       VPUIP.SW.Kernel.run
    // CHECK:       {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3],
    // CHECK:       VPUIP.SW.Kernel.run
    // CHECK:       {mode = "SEGMENTED", num_tiles = [1, 1, 1, 3],

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[RESULTS]]#0, [[RESULTS]]#1 : !VPUIP.DistributedBuffer<36x2x36x128xf16, {order = #NCHW, strides = [17408, 8704, 128, 1]}, @CMX_NN,
    // CHECK:       outputs([[ALLOC1]] : !VPUIP.DistributedBuffer<36x2x68x128xf16, #NCHW, @CMX_NN,

    // CHECK:       [[ALLOC:%.+]] = memref.alloc() : memref<36x2x68x128xf16, [@CMX_NN, 0]>
    // CHECK:       [[COPY1:%.+]] = VPUIP.Copy inputs([[CONCAT]] : !VPUIP.DistributedBuffer<36x2x68x128xf16, #NCHW, @CMX_NN,
    // CHECK:  outputs([[ALLOC]] : memref<36x2x68x128xf16, [@CMX_NN, 0]>) -> memref<36x2x68x128xf16, [@CMX_NN, 0]>
    // CHECK:       return [[COPY1]] : memref<36x2x68x128xf16, [@CMX_NN, 0]>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!DistributedBuff0 = !VPUIP.DistributedBuffer<
    1x6x32x32xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 4, 1],
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 6, 8, 32], [1, 6, 8, 32], [1, 6, 8, 32], [1, 6, 8, 32]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 8, 0], [0, 0, 16, 0], [0, 0, 24, 0]],
    memory_shapes = [[1, 6, 8, 32], [1, 6, 8, 32], [1, 6, 8, 32], [1, 6, 8, 32]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 8, 0], [0, 0, 16, 0], [0, 0, 24, 0]]
}>

  module @VPU.SW {
    func.func nested @builtin_CumSum(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i64, i64, i64) attributes {VPU.kernel_code = "cum_sum.cpp", VPU.kernel_entry = "cum_sum", VPU.kernel_name = "cum_sum", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }

// CHECK-LABEL: @TileCumSum
// CHECK-SAME:     [[INPUT_0:%.+]]: memref<1x6x32x32xf16>,
// CHECK-SAME:     [[INPUT_1:%.+]]: memref<1x6x32x32xf16>
func.func @TileCumSum(%arg0: memref<1x6x32x32xf16>, %arg1: memref<1x6x32x32xf16>) -> memref<1x6x32x32xf16> {
    %0 = VPURT.AllocDistributed -> !DistributedBuff0
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x6x32x32xf16>)
        outputs(%0 : !DistributedBuff0) -> !DistributedBuff0
    %2 = VPURT.AllocDistributed -> !DistributedBuff0
    %3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_CumSum
                inputs(%1 as %arg2: !DistributedBuff0)
                outputs(%2 as %arg3: !DistributedBuff0) on tile 0
                -> !DistributedBuff0{
        VPUIP.SW.Kernel.run {attrs = [2, 0, 0]}(%arg2, %arg3) : !DistributedBuff0, !DistributedBuff0
      }

    %alloc = memref.alloc() : memref<1x6x32x32xf16>
    %4 = VPUIP.Copy
        inputs(%3 : !DistributedBuff0)
        outputs(%alloc : memref<1x6x32x32xf16>) -> memref<1x6x32x32xf16>
    %5 = VPUIP.Copy inputs(%4 : memref<1x6x32x32xf16>) outputs(%arg1 : memref<1x6x32x32xf16>) -> memref<1x6x32x32xf16>
    return %5 : memref<1x6x32x32xf16>

    // CHECK:    [[SUBVIEW_IN_0:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 0, 16, 0] [1, 6, 16, 32]
    // CHECK:    [[INPUT_CMX_0:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x6x16x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>
    // CHECK:    [[IN_COPY_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:                    inputs([[SUBVIEW_IN_0]] : memref<1x6x16x32xf16, {order = #NCHW, strides = [6144, 1024, 32, 1]}>)
    // CHECK-SAME:                    outputs([[INPUT_CMX_0]]
    // CHECK-SAME:                    -> !VPUIP.DistributedBuffer<1x6x16x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>


    // CHECK:    [[SUBVIEW_IN_1:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 0, 0, 0] [1, 6, 16, 32]
    // CHECK:    [[INPUT_CMX_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x6x16x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>
    // CHECK:    [[IN_COPY_1:%.+]] = VPUIP.Copy
    // CHECK-SAME:                    inputs([[SUBVIEW_IN_1]] : memref<1x6x16x32xf16, {order = #NCHW, strides = [6144, 1024, 32, 1]}>)
    // CHECK-SAME:                    outputs([[INPUT_CMX_1]]
    // CHECK-SAME:                    -> !VPUIP.DistributedBuffer<1x6x16x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,

    // CHECK:    [[OUTPUT_CMX_0:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x6x16x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>
    // CHECK:    [[OUTPUT_CMX_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x6x16x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>

    // CHECK:    [[CUMSUM:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_CumSum
    // CHECK-SAME:                   inputs([[IN_COPY_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x6x16x32xf16,
    // CHECK-SAME:                   [[IN_COPY_0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x6x16x32xf16,
    // CHECK-SAME:                   outputs([[OUTPUT_CMX_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x6x16x32xf16,
    // CHECK-SAME:                   [[OUTPUT_CMX_0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x6x16x32xf16,
    // CHECK-SAME:                   -> (!VPUIP.DistributedBuffer<1x6x16x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>,
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x6x16x32xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]], compute_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]], memory_shapes = [[1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32], [1, 6, 4, 32]], memory_offsets = [[0, 0, 0, 0], [0, 0, 4, 0], [0, 0, 8, 0], [0, 0, 12, 0]]}>){
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [2, 0, 0]}({{[^:]+}}, {{[^:]+}})
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [2, 0, 0]}({{[^:]+}}, {{[^:]+}})
    // CHECK:    }

    // CHECK:    [[OUTPUT_DDR:%.+]] = memref.alloc() : memref<1x6x32x32xf16>
    // CHECK:    [[RESULT_COPY_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:                    inputs([[CUMSUM]]#0 : !VPUIP.DistributedBuffer<1x6x16x32xf16,
    // CHECK:    [[RESULT_COPY_1:%.+]] = VPUIP.Copy
    // CHECK-SAME:                    inputs([[CUMSUM]]#1 : !VPUIP.DistributedBuffer<1x6x16x32xf16,

    // CHECK:    [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[RESULT_COPY_0]], [[RESULT_COPY_1]]
    // CHECK-SAME:                outputs([[OUTPUT_DDR]]
    // CHECK:    [[RESULT:%.+]] = VPUIP.Copy inputs([[CONCAT]]
    // CHECK-SAME:                               outputs([[INPUT_1]] : memref<1x6x32x32xf16>) -> memref<1x6x32x32xf16>

    // CHECK: return [[RESULT]] : memref<1x6x32x32xf16>
  }

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NWHC = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2, d1)>
#C = affine_map<(d0) -> (d0)>

VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096, 4096, 4096]
module @VPU.SW {
    func.func nested @builtin_LSTMSequence(memref<*xf16, [@CMX_NN, 0]>, memref<*xsi32, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xsi32, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xsi32, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, none, i64, none) attributes {VPU.kernel_code = "lstm_sequence.cpp", VPU.kernel_entry = "lstm_sequence"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!InputDistributed = !VPUIP.DistributedBuffer<1x2x36x512xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments,
    compute_shapes = [[1, 1, 36, 512], [1, 1, 36, 512]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]],
    memory_shapes = [[1, 1, 36, 512], [1, 1, 36, 512]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>

!InputDistributed1 = !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments,
    compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]],
    memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>

!InputDistributed2 = !VPUIP.DistributedBuffer<2x4x128x128xf16, #NWHC, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [2, 1, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments,
    compute_shapes = [[1, 4, 128, 128], [1, 4, 128, 128]], compute_offsets = [[0, 0, 0, 0], [1, 0, 0, 0]],
    memory_shapes = [[1, 4, 128, 128], [1, 4, 128, 128]], memory_offsets = [[0, 0, 0, 0], [1, 0, 0, 0]]}>

!InputDistributed3 = !VPUIP.DistributedBuffer<1x2x4x128xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments,
    compute_shapes = [[1, 1, 4, 128], [1, 1, 4, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]],
    memory_shapes = [[1, 1, 4, 128], [1, 1, 4, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>

!InputDistributed4 = !VPUIP.DistributedBuffer<1x1x1x2xsi32, #NCHW, @CMX_NN, {
    mode = "DUPLICATED", num_clusters = 2 : i64, uniform_distributed_segments,
    compute_shapes = [[1, 1, 1, 2], [1, 1, 1, 2]], compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0]],
    memory_shapes = [[1, 1, 1, 2], [1, 1, 1, 2]], memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0]]}>

!ShapeDistributed = !VPUIP.DistributedBuffer<4xsi32, #C, @CMX_NN, {
    mode = "DUPLICATED", num_clusters = 2 : i64, uniform_distributed_segments}>

!OutputDistributed1 = !VPUIP.DistributedBuffer<1x2x36x128xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments,
    compute_shapes = [[1, 1, 36, 128], [1, 1, 36, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]],
    memory_shapes = [[1, 1, 36, 128], [1, 1, 36, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>

!OutputDistributed2 = !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments,
    compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]],
    memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>


func.func @LSTMSequence(
    %input : !InputDistributed, %input_shape: !ShapeDistributed,
    %output: !OutputDistributed1, %output_shape: !ShapeDistributed)
-> (!OutputDistributed1, !ShapeDistributed) {
    %input1 = VPURT.AllocDistributed -> !InputDistributed1
    %input2 = VPURT.AllocDistributed -> !InputDistributed1
    %input3 = VPURT.AllocDistributed -> !InputDistributed2
    %input4 = VPURT.AllocDistributed -> !InputDistributed3
    %input5 = VPURT.AllocDistributed -> !InputDistributed4

    %output1 = VPURT.AllocDistributed -> !OutputDistributed2
    %output2 = VPURT.AllocDistributed -> !OutputDistributed2
    %out:3, %result_shape = VPUIP.SW.Kernel
        {dynamicInputShapesMap = array<i32: 0, -1, -1, -1, -1, -1>, dynamicOutputShapesMap = array<i32: 0, -1, -1>, resultSegmentSizes = array<i32: 3, 1, 0>}
        @VPU.SW::@builtin_LSTMSequence
    inputs(
        %input as %arg16: !InputDistributed,
        %input1 as %arg17: !InputDistributed1,
        %input2 as %arg18: !InputDistributed1,
        %input3 as %arg19: !InputDistributed2,
        %input4 as %arg20: !InputDistributed3,
        %input5 as %arg21: !InputDistributed4)
    dynamicInputShapes(%input_shape: !ShapeDistributed)
    outputs(
        %output as %arg22: !OutputDistributed1,
        %output1 as %arg23: !OutputDistributed2,
        %output2 as %arg24: !OutputDistributed2)
    dynamicOutputShapes(%output_shape: !ShapeDistributed)
    on tile 0
    -> (!OutputDistributed1, !OutputDistributed2, !OutputDistributed2, !ShapeDistributed) {
          VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 1015], 2, [-1, -1]]}(%arg16, %arg17, %arg18, %arg19, %arg20, %arg21, %arg22, %arg23, %arg24)
          : !InputDistributed,
            !InputDistributed1,
            !InputDistributed1,
            !InputDistributed2,
            !InputDistributed3,
            !InputDistributed4,
            !OutputDistributed1, !OutputDistributed2, !OutputDistributed2
        }

    return %out#0, %result_shape : !OutputDistributed1, !ShapeDistributed

    // CHECK:   [[RES:%.+]]:6, [[DYN_SHAPE:%.+]] = VPUIP.SW.Kernel
    // CHECK-SAME:  {dynamicInputShapesMap = array<i32: 0, -1, -1, -1, -1, -1>, dynamicOutputShapesMap = array<i32: 0, -1, -1>, resultSegmentSizes = array<i32: 6, 1, 0>}
    // CHECK-SAME:  @VPU.SW::@builtin_LSTMSequence
    // CHECK-SAME:  dynamicInputShapes({{[^:]+}} : !VPUIP.DistributedBuffer<4xsi32
    // CHECK-SAME:  dynamicOutputShapes({{[^:]+}} : !VPUIP.DistributedBuffer<4xsi32
    // CHECK:         VPUIP.SW.Kernel.run
    // CHECK:         VPUIP.SW.Kernel.run

    // CHECK:   [[OUT:%.+]] = VPUIP.ConcatView inputs([[RES]]#0, [[RES]]#3
    // CHECK:   return [[OUT]], [[DYN_SHAPE]]
}

// -----

module @VPU.SW {
    func.func nested @builtin_LSTMSequence(memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xsi32, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, none, i64, none) attributes {VPU.kernel_code = "lstm_dpu.cpp", VPU.kernel_entry = "lstm_dpu", VPU.kernel_name = "lstm_dpu", VPU.task_type = @COMPUTE}
}
func.func @LSTMSequence(
    %X : memref<3x2x3x256xf16>,
    %initial_hidden_state  : memref<3x2x1x64xf16>,
    %initial_cell_state   : memref<3x2x1x64xf16>,
    %R  : memref<2x4x64x64xf16>,
    %B  : memref<1x2x4x64xf16>,
    %aux_buff  : memref<1x1x2x1280xsi32>)
-> (memref<3x2x3x64xf16, [@CMX_NN, 0]>, memref<3x2x1x64xf16, [@CMX_NN, 0]>, memref<3x2x1x64xf16, [@CMX_NN, 0]>) {
  %Y = memref.alloc() : memref<3x2x3x64xf16, [@CMX_NN, 0]>
  %Ho = memref.alloc() : memref<3x2x1x64xf16, [@CMX_NN, 0]>
  %Co = memref.alloc() : memref<3x2x1x64xf16, [@CMX_NN, 0]>
  %results_24:3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 3, 0, 0>} @VPU.SW::@builtin_LSTMSequence
    inputs(
        %X as %arg6: memref<3x2x3x256xf16, [@CMX_NN, 0]>,
        %initial_hidden_state as %arg7: memref<3x2x1x64xf16, [@CMX_NN, 0]>,
        %initial_cell_state as %arg8: memref<3x2x1x64xf16, [@CMX_NN, 0]>,
        %R as %arg9: memref<2x4x64x64xf16, [@CMX_NN, 0]>,
        %B as %arg10: memref<1x2x4x64xf16, [@CMX_NN, 0]>,
        %aux_buff as %arg11: memref<1x1x2x1280xsi32, [@CMX_NN, 0]>)
    outputs(
        %Y as %arg12: memref<3x2x3x64xf16, [@CMX_NN, 0]>,
        %Ho as %arg13: memref<3x2x1x64xf16, [@CMX_NN, 0]>,
        %Co as %arg14: memref<3x2x1x64xf16, [@CMX_NN, 0]>) on tile 0 ->
    (memref<3x2x3x64xf16, [@CMX_NN, 0]>, memref<3x2x1x64xf16, [@CMX_NN, 0]>, memref<3x2x1x64xf16, [@CMX_NN, 0]>){
        VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 1015], 2, [-1, -1]]}(%arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %arg12, %arg13, %arg14) :
            memref<3x2x3x256xf16, [@CMX_NN, 0]>, memref<3x2x1x64xf16, [@CMX_NN, 0]>, memref<3x2x1x64xf16, [@CMX_NN, 0]>, memref<2x4x64x64xf16, [@CMX_NN, 0]>, memref<1x2x4x64xf16, [@CMX_NN, 0]>, memref<1x1x2x1280xsi32, [@CMX_NN, 0]>,
            memref<3x2x3x64xf16, [@CMX_NN, 0]>, memref<3x2x1x64xf16, [@CMX_NN, 0]>, memref<3x2x1x64xf16, [@CMX_NN, 0]>
  }
  return %results_24#0, %results_24#1, %results_24#2 : memref<3x2x3x64xf16, [@CMX_NN, 0]>, memref<3x2x1x64xf16, [@CMX_NN, 0]>, memref<3x2x1x64xf16, [@CMX_NN, 0]>

    // CHECK:    VPUIP.SW.Kernel
    // CHECK:         VPUIP.SW.Kernel.run
    // CHECK:         VPUIP.SW.Kernel.run

    // CHECK:    VPUIP.ConcatView

}

// -----

module @VPU.SW {
    func.func nested @builtin_LSTMSequence(memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xsi32, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, none, i64, none) attributes {VPU.kernel_code = "lstm_dpu.cpp", VPU.kernel_entry = "lstm_dpu", VPU.kernel_name = "lstm_dpu", VPU.task_type = @COMPUTE}
}
func.func @LSTMSequence(
    %X : memref<1x2x3x256xf16>,
    %initial_hidden_state  : memref<1x2x1x64xf16>,
    %initial_cell_state   : memref<1x2x1x64xf16>,
    %R  : memref<2x4x64x64xf16>,
    %B  : memref<1x2x4x64xf16>,
    %aux_buff  : memref<1x1x2x1280xsi32>)
-> (memref<1x2x3x64xf16, [@CMX_NN, 0]>, memref<1x2x1x64xf16, [@CMX_NN, 0]>, memref<1x2x1x64xf16, [@CMX_NN, 0]>) {
  %Y = memref.alloc() : memref<1x2x3x64xf16, [@CMX_NN, 0]>
  %Ho = memref.alloc() : memref<1x2x1x64xf16, [@CMX_NN, 0]>
  %Co = memref.alloc() : memref<1x2x1x64xf16, [@CMX_NN, 0]>
  %results_24:3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 3, 0, 0>} @VPU.SW::@builtin_LSTMSequence
    inputs(
        %X as %arg6: memref<1x2x3x256xf16, [@CMX_NN, 0]>,
        %initial_hidden_state as %arg7: memref<1x2x1x64xf16, [@CMX_NN, 0]>,
        %initial_cell_state as %arg8: memref<1x2x1x64xf16, [@CMX_NN, 0]>,
        %R as %arg9: memref<2x4x64x64xf16, [@CMX_NN, 0]>,
        %B as %arg10: memref<1x2x4x64xf16, [@CMX_NN, 0]>,
        %aux_buff as %arg11: memref<1x1x2x1280xsi32, [@CMX_NN, 0]>)
    outputs(
        %Y as %arg12: memref<1x2x3x64xf16, [@CMX_NN, 0]>,
        %Ho as %arg13: memref<1x2x1x64xf16, [@CMX_NN, 0]>,
        %Co as %arg14: memref<1x2x1x64xf16, [@CMX_NN, 0]>) on tile 0 ->
    (memref<1x2x3x64xf16, [@CMX_NN, 0]>, memref<1x2x1x64xf16, [@CMX_NN, 0]>, memref<1x2x1x64xf16, [@CMX_NN, 0]>){
        VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 1015], 2, [-1, -1]]}(%arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %arg12, %arg13, %arg14) :
            memref<1x2x3x256xf16, [@CMX_NN, 0]>, memref<1x2x1x64xf16, [@CMX_NN, 0]>, memref<1x2x1x64xf16, [@CMX_NN, 0]>, memref<2x4x64x64xf16, [@CMX_NN, 0]>, memref<1x2x4x64xf16, [@CMX_NN, 0]>, memref<1x1x2x1280xsi32, [@CMX_NN, 0]>,
            memref<1x2x3x64xf16, [@CMX_NN, 0]>, memref<1x2x1x64xf16, [@CMX_NN, 0]>, memref<1x2x1x64xf16, [@CMX_NN, 0]>
  }
  return %results_24#0, %results_24#1, %results_24#2 : memref<1x2x3x64xf16, [@CMX_NN, 0]>, memref<1x2x1x64xf16, [@CMX_NN, 0]>, memref<1x2x1x64xf16, [@CMX_NN, 0]>

    // CHECK:    VPUIP.SW.Kernel
    // CHECK:         VPUIP.SW.Kernel.run
    // CHECK:         VPUIP.SW.Kernel.run

    // CHECK:    VPUIP.ConcatView

}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Convert(memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "convert.cpp", VPU.kernel_entry = "convert"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x320x64x64xf16, #NHWC, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]],
                                compute_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]],
                                memory_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]],
                                memory_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]]}>

!Distributed1 = !VPUIP.DistributedBuffer<1x320x64x64xf32, #NHWC, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 1, 6, 1], num_clusters = 6 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]],
                                compute_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]],
                                memory_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]],
                                memory_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]]}>

// CHECK-LABEL:   @BalanceTileAconvertOp
func.func @BalanceTileAconvertOp(%input: !Distributed) -> !Distributed1 {

    %0 = VPURT.AllocDistributed -> !Distributed1
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32 : 1, 0, 0>} @VPU.SW::@builtin_Convert
        inputs(%input as %arg2: !Distributed)
        outputs(%0 as %arg3:!Distributed1) on tile 0
        -> !Distributed1 {
        VPUIP.SW.Kernel.run(%arg2, %arg3): !Distributed, !Distributed1
        }

    return %1: !Distributed1

    // CHECK:       [[IN_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 225280, 0], [0, 0, 450560, 0], [0, 0, 675840, 0], [0, 0, 901120, 0], [0, 0, 1105920, 0]]
    // CHECK-SAME-DAG{LITERAL}:      explicit_output_shapes = [[1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 225280, 1], [1, 1, 204800, 1], [1, 1, 204800, 1]]
    // CHECK-SAME-DAG{LITERAL}:      shape = [1, 1, 1310720, 1]
    // CHECK-DAG:   [[SUBVIEW_0:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 675840, 0] [1, 1, 634880, 1]
    // CHECK-DAG:   [[SUBVIEW_1:%.+]] = VPUIP.SubView [[IN_SHAPECAST]] [0, 0, 0, 0] [1, 1, 675840, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 675840, 0] [1, 1, 634880, 1]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 1, 675840, 1]

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes
    // CHECK-SAME{LITERAL}:         compute_shapes = [[1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1]]
    // CHECK-SAME{LITERAL}:         compute_offsets = [[0, 0, 0, 0], [0, 0, 112640, 0], [0, 0, 225280, 0], [0, 0, 337920, 0], [0, 0, 450560, 0], [0, 0, 563200, 0]]
    // CHECK-SAME{LITERAL}:         memory_shapes = [[1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1], [1, 1, 112640, 1]]
    // CHECK-SAME{LITERAL}:         memory_offsets = [[0, 0, 0, 0], [0, 0, 112640, 0], [0, 0, 225280, 0], [0, 0, 337920, 0], [0, 0, 450560, 0], [0, 0, 563200, 0]]
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x675840x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x675840x1xf32, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x634880x1xf16, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x1x634880x1xf32, {order = #NHWC, strides = [1310720, 1, 1, 1]}, @CMX_NN

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView
    // CHECK:       [[OUT_SHAPECAST:%.+]] = VPUIP.ShapeCast
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_offsets = [[0, 0, 0, 0], [0, 0, 11, 0], [0, 0, 22, 0], [0, 0, 33, 0], [0, 0, 44, 0], [0, 0, 54, 0]]
    // CHECK-SAME-DAG{LITERAL}:       explicit_output_shapes = [[1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 11, 64], [1, 320, 10, 64], [1, 320, 10, 64]]
    // CHECK-SAME-DAG{LITERAL}:       shape = [1, 320, 64, 64]

    // CHECK: return [[OUT_SHAPECAST]]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW  {
    func.func nested @builtin_Convert(memref<*xf32>, memref<*xf16>) attributes {VPU.kernel_code = "convert.cpp", VPU.kernel_entry = "convert"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileConvertOpTest_AlignedShape
// CHECK-SAME: [[ARG_0:%[^:]+]]: memref<1x256x2x256xf16, {order = #NHWC}>
func.func @TileConvertOpTest_AlignedShape(%arg0: memref<1x256x2x256xf16, {order = #NHWC}>)
        -> memref<1x256x2x256xsi8, {order = #NHWC}> {
    %0 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x256x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]], memory_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]]}>
    %1 = VPUIP.Copy inputs(%arg0 : memref<1x256x2x256xf16, {order = #NHWC}>) outputs(%0 : !VPUIP.DistributedBuffer<1x256x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]], memory_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]]}>) -> !VPUIP.DistributedBuffer<1x256x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]], memory_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]]}>
    %2 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x256x2x256xsi8, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]], memory_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]]}>
    %3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Convert inputs(%1 as %arg35: !VPUIP.DistributedBuffer<1x256x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]], memory_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]]}>) outputs(%2 as %arg36: !VPUIP.DistributedBuffer<1x256x2x256xsi8, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]], memory_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]]}>) on tile 0 -> !VPUIP.DistributedBuffer<1x256x2x256xsi8, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]], memory_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]]}>{
        VPUIP.SW.Kernel.run(%arg35, %arg36) : !VPUIP.DistributedBuffer<1x256x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]], memory_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]]}>, !VPUIP.DistributedBuffer<1x256x2x256xsi8, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]], memory_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]]}>
    }
    %4 = memref.alloc() : memref<1x256x2x256xsi8, {order = #NHWC}>
    %5 = VPUIP.Copy inputs(%3 : !VPUIP.DistributedBuffer<1x256x2x256xsi8, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments, compute_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]], memory_shapes = [[1, 96, 2, 256], [1, 80, 2, 256], [1, 80, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 96, 0, 0], [0, 176, 0, 0]]}>) outputs(%4 : memref<1x256x2x256xsi8, {order = #NHWC}>) -> memref<1x256x2x256xsi8, {order = #NHWC}>
    return %5 : memref<1x256x2x256xsi8, {order = #NHWC}>

    // CHECK:   [[SUBVIEW1:%.+]] = VPUIP.SubView [[ARG_0]] [0, 136, 0, 0] [1, 120, 2, 256] : memref<1x256x2x256xf16, {order = #NHWC}> to memref<1x120x2x256xf16, {order = #NHWC, strides = [131072, 1, 65536, 256]}>
    // CHECK:   [[ALLOC_DSTR1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x120x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:     compute_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]], memory_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]]}>
    // CHECK:    [[TILING_COPY1:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[SUBVIEW1]] : memref<1x120x2x256xf16, {order = #NHWC, strides = [131072, 1, 65536, 256]}>)
    // CHECK-SAME:     outputs([[ALLOC_DSTR1]] : !VPUIP.DistributedBuffer<1x120x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:     compute_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]], memory_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]]}>) -> !VPUIP.DistributedBuffer<1x120x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]], memory_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]]}>
    // CHECK:   [[SUBVIEW2:%.+]] = VPUIP.SubView [[ARG_0]] [0, 0, 0, 0] [1, 136, 2, 256] : memref<1x256x2x256xf16, {order = #NHWC}> to memref<1x136x2x256xf16, {order = #NHWC, strides = [131072, 1, 65536, 256]}>
    // CHECK:   [[ALLOC_DSTR2:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x136x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:     compute_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]], memory_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]]}>
    // CHECK:    [[TILING_COPY2:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[SUBVIEW2]] : memref<1x136x2x256xf16, {order = #NHWC, strides = [131072, 1, 65536, 256]}>)
    // CHECK-SAME:     outputs([[ALLOC_DSTR2]] : !VPUIP.DistributedBuffer<1x136x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:     compute_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]], memory_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]]}>) -> !VPUIP.DistributedBuffer<1x136x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]], memory_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]]}>
    // CHECK:   [[ALLOC_DSTR3:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x120x2x256xsi8, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:     compute_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]], memory_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]]}>
    // CHECK:   [[ALLOC_DSTR4:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x136x2x256xsi8, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:     compute_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]], memory_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]]}>
    // CHECK:     inputs([[TILING_COPY2]] as [[INN_0:[^:]+]]: !VPUIP.DistributedBuffer<1x136x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:     compute_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]], memory_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]]}>,
    // CHECK:     [[TILING_COPY1]] as [[INN_1:[^:]+]]: !VPUIP.DistributedBuffer<1x120x2x256xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:     compute_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]], memory_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]]}>)
    // CHECK:     outputs([[ALLOC_DSTR4]] as [[OUT_0:[^:]+]]: !VPUIP.DistributedBuffer<1x136x2x256xsi8, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:     compute_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]], memory_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]]}>,
    // CHECK:     [[ALLOC_DSTR3]] as [[OUT_1:[^:]+]]: !VPUIP.DistributedBuffer<1x120x2x256xsi8, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:     compute_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]], memory_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]]}>) on tile 0 -> (!VPUIP.DistributedBuffer<1x136x2x256xsi8, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]], memory_shapes = [[1, 48, 2, 256], [1, 48, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 48, 0, 0], [0, 96, 0, 0]]}>, !VPUIP.DistributedBuffer<1x120x2x256xsi8, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, uniform_distributed_segments, compute_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], compute_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]], memory_shapes = [[1, 40, 2, 256], [1, 40, 2, 256], [1, 40, 2, 256]], memory_offsets = [[0, 0, 0, 0], [0, 40, 0, 0], [0, 80, 0, 0]]}>){
    // CHECK:        VPUIP.SW.Kernel.run {attrs = []}([[INN_0]], [[OUT_0]])
    // CHECK:        VPUIP.SW.Kernel.run {attrs = []}([[INN_1]], [[OUT_1]])
}

// -----

module @VPU.SW {
    func.func nested @builtin_YuvToRgb(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i64) attributes {VPU.kernel_code = "nv12_to_rgb.cpp", VPU.kernel_entry = "nv12_to_rgb", VPU.kernel_name = "nv12_to_rgb", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!DistributedRGB = !VPUIP.DistributedBuffer<1x3x368x432xf16, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 2, 1], uniform_distributed_segments,
    compute_shapes = [[1, 3, 124, 432], [1, 3, 122, 432], [1, 3, 122, 432]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 124, 0], [0, 0, 246, 0]],
    memory_shapes = [[1, 3, 124, 432], [1, 3, 122, 432], [1, 3, 122, 432]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 124, 0], [0, 0, 246, 0]]}>

!DistributedUV = !VPUIP.DistributedBuffer<1x2x184x216xf16, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 2, 1], uniform_distributed_segments,
    compute_shapes = [[1, 2, 62, 216], [1, 2, 62, 216], [1, 2, 60, 216]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 62, 0], [0, 0, 124, 0]],
    memory_shapes = [[1, 2, 62, 216], [1, 2, 62, 216], [1, 2, 60, 216]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 62, 0], [0, 0, 124, 0]]}>

!DistributedY = !VPUIP.DistributedBuffer<1x1x368x432xf16, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 2, 1], uniform_distributed_segments,
    compute_shapes = [[1, 1, 124, 432], [1, 1, 122, 432], [1, 1, 122, 432]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 124, 0], [0, 0, 246, 0]],
    memory_shapes = [[1, 1, 124, 432], [1, 1, 122, 432], [1, 1, 122, 432]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 124, 0], [0, 0, 246, 0]]}>

// CHECK-LABEL:   @YuvToRGB_nv12
// CHECK-SAME:      [[INPUT_Y:%.+]]: !VPUIP.DistributedBuffer<1x1x368x432xf16
// CHECK-SAME:      [[INPUT_UV:%.+]]: !VPUIP.DistributedBuffer<1x2x184x216xf16
func.func @YuvToRGB_nv12(%input1: !DistributedY, %input2: !DistributedUV) -> !DistributedRGB {
    %0 = VPURT.AllocDistributed -> !DistributedRGB
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32 : 1, 0, 0>} @VPU.SW::@builtin_YuvToRgb
        inputs(%input1 as %arg3: !DistributedY, %input2 as %arg4: !DistributedUV)
        outputs(%0 as %arg5:!DistributedRGB) on tile 0
        -> !DistributedRGB {
        VPUIP.SW.Kernel.run(%arg3, %arg4, %arg5): !DistributedY, !DistributedUV, !DistributedRGB
        }
    return %1: !DistributedRGB

    // CHECK:       [[ALLOC_UV_DDR:%.+]] = memref.alloc() : memref<1x2x184x216xf16, @DDR>
    // CHECK:       [[UV_COPY_TO_DDR:%.+]] = VPUIP.Copy inputs([[INPUT_UV]] : {{.+}}) outputs([[ALLOC_UV_DDR]] : {{.+}}) -> memref<1x2x184x216xf16, @DDR>
    // CHECK:       [[UV_SUBVIEW_1:%.+]] = VPUIP.SubView [[UV_COPY_TO_DDR]] [0, 0, 93, 0] [1, 2, 91, 216]
    // CHECK:       [[UV_ALLOC_CMX_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x2x91x216xf16, #NCHW, @CMX_NN
    // CHECK:       [[UV_COPY_TO_CMX_1:%.+]] = VPUIP.Copy inputs([[UV_SUBVIEW_1]] : {{.+}}) outputs([[UV_ALLOC_CMX_1]] : {{.+}})

    // CHECK:       [[ALLOC_Y_DDR:%.+]] = memref.alloc() : memref<1x1x368x432xf16, @DDR>
    // CHECK:       [[Y_COPY_TO_DDR:%.+]] = VPUIP.Copy inputs([[INPUT_Y]] : {{.+}}) outputs([[ALLOC_Y_DDR]] : {{.+}}) -> memref<1x1x368x432xf16, @DDR>
    // CHECK:       [[Y_SUBVIEW_1:%.+]] = VPUIP.SubView [[Y_COPY_TO_DDR]] [0, 0, 186, 0] [1, 1, 182, 432]
    // CHECK:       [[Y_ALLOC_CMX_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x182x432xf16, #NCHW, @CMX_NN
    // CHECK:       [[Y_COPY_TO_CMX_1:%.+]] = VPUIP.Copy inputs([[Y_SUBVIEW_1]] : {{.+}}) outputs([[Y_ALLOC_CMX_1]] : {{.+}})

    // CHECK:       [[ALLOC_UV_DDR_2:%.+]] = memref.alloc() : memref<1x2x184x216xf16, @DDR>
    // CHECK:       [[UV_COPY_TO_DDR_2:%.+]] = VPUIP.Copy inputs([[INPUT_UV]] : {{.+}}) outputs([[ALLOC_UV_DDR_2]] : {{.+}}) -> memref<1x2x184x216xf16, @DDR>
    // CHECK:       [[UV_SUBVIEW_2:%.+]] = VPUIP.SubView [[UV_COPY_TO_DDR_2]] [0, 0, 0, 0] [1, 2, 93, 216]
    // CHECK:       [[UV_ALLOC_CMX_2:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x2x93x216xf16, #NCHW, @CMX_NN
    // CHECK:       [[UV_COPY_TO_CMX_2:%.+]] = VPUIP.Copy inputs([[UV_SUBVIEW_2]] : {{.+}}) outputs([[UV_ALLOC_CMX_2]] : {{.+}})

    // CHECK:       [[ALLOC_Y_DDR_2:%.+]] = memref.alloc() : memref<1x1x368x432xf16, @DDR>
    // CHECK:       [[Y_COPY_TO_DDR_2:%.+]] = VPUIP.Copy inputs([[INPUT_Y]] : {{.+}}) outputs([[ALLOC_Y_DDR_2]] : {{.+}}) -> memref<1x1x368x432xf16, @DDR>
    // CHECK:       [[Y_SUBVIEW_2:%.+]] = VPUIP.SubView [[Y_COPY_TO_DDR_2]] [0, 0, 0, 0] [1, 1, 186, 432]
    // CHECK:       [[Y_ALLOC_CMX_2:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x186x432xf16, #NCHW, @CMX_NN
    // CHECK:       [[Y_COPY_TO_CMX_2:%.+]] = VPUIP.Copy inputs([[Y_SUBVIEW_2]] : {{.+}}) outputs([[Y_ALLOC_CMX_2]] : {{.+}})

    // CHECK:       [[OUTPUT_ALLOC_CMX_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x3x182x432xf16, #NCHW, @CMX_NN
    // CHECK:       [[OUTPUT_ALLOC_CMX_2:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x3x186x432xf16, #NCHW, @CMX_NN

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_YuvToRgb
    // CHECK:                            VPUIP.SW.Kernel.run {attrs = []}
    // CHECK-SAME:                       !VPUIP.DistributedBuffer<1x1x186x432xf16, #NCHW, @CMX_NN
    // CHECK-SAME:                       !VPUIP.DistributedBuffer<1x2x93x216xf16, #NCHW, @CMX_NN
    // CHECK-SAME:                       !VPUIP.DistributedBuffer<1x3x186x432xf16, #NCHW, @CMX_NN
    // CHECK:                            VPUIP.SW.Kernel.run {attrs = []}
    // CHECK-SAME:                       !VPUIP.DistributedBuffer<1x1x182x432xf16, #NCHW, @CMX_NN
    // CHECK-SAME:                       !VPUIP.DistributedBuffer<1x2x91x216xf16, #NCHW, @CMX_NN
    // CHECK-SAME:                       !VPUIP.DistributedBuffer<1x3x182x432xf16, #NCHW, @CMX_NN

    // CHECK:       [[OUTPUT_DDR:%.+]] = memref.alloc() : memref<1x3x368x432xf16, @DDR>
    // CHECK:       [[OUTPUT_SUBVIEW_1:%.+]] = VPUIP.SubView [[OUTPUT_DDR]] [0, 0, 0, 0] [1, 3, 186, 432]
    // CHECK:       [[OUTPUT_COPY_1:%.+]] = VPUIP.Copy inputs([[SW_KERNEL]]#0 : {{.+}}) outputs([[OUTPUT_SUBVIEW_1]] : {{.+}})
    // CHECK:       [[OUTPUT_SUBVIEW_2:%.+]] = VPUIP.SubView [[OUTPUT_DDR]] [0, 0, 186, 0] [1, 3, 182, 432]
    // CHECK:       [[OUTPUT_COPY_2:%.+]] = VPUIP.Copy inputs([[SW_KERNEL]]#1 : {{.+}}) outputs([[OUTPUT_SUBVIEW_2]] : {{.+}})
    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[OUTPUT_COPY_1]], [[OUTPUT_COPY_2]] : {{.+}}) outputs([[OUTPUT_DDR]] : {{.+}})
    // CHECK:       [[FINAL_ALLOC_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x3x368x432xf16, #NCHW, @CMX_NN
    // CHECK:       [[FINAL_COPY:%.+]] = VPUIP.Copy inputs([[CONCAT]] : {{.+}}) outputs([[FINAL_ALLOC_CMX]] : {{.+}})
    // CHECK:       return [[FINAL_COPY]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

module @VPU.SW {
    func.func nested @builtin_YuvToRgb(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, i64) attributes {VPU.kernel_code = "i420_to_rgb.cpp", VPU.kernel_entry = "i420_to_rgb", VPU.kernel_name = "i420_to_rgb", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!DistributedRGB_I420 = !VPUIP.DistributedBuffer<1x3x368x432xf16, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 2, 1], uniform_distributed_segments,
    compute_shapes = [[1, 3, 124, 432], [1, 3, 122, 432], [1, 3, 122, 432]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 124, 0], [0, 0, 246, 0]],
    memory_shapes = [[1, 3, 124, 432], [1, 3, 122, 432], [1, 3, 122, 432]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 124, 0], [0, 0, 246, 0]]}>

!DistributedV_I420 = !VPUIP.DistributedBuffer<1x1x184x216xf16, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 2, 1], uniform_distributed_segments,
    compute_shapes = [[1, 1, 62, 216], [1, 1, 62, 216], [1, 1, 60, 216]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 62, 0], [0, 0, 124, 0]],
    memory_shapes = [[1, 1, 62, 216], [1, 1, 62, 216], [1, 1, 60, 216]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 62, 0], [0, 0, 124, 0]]}>

!DistributedU_I420 = !VPUIP.DistributedBuffer<1x1x184x216xf16, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 2, 1], uniform_distributed_segments,
    compute_shapes = [[1, 1, 62, 216], [1, 1, 62, 216], [1, 1, 60, 216]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 62, 0], [0, 0, 124, 0]],
    memory_shapes = [[1, 1, 62, 216], [1, 1, 62, 216], [1, 1, 60, 216]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 62, 0], [0, 0, 124, 0]]}>

!DistributedY_I420 = !VPUIP.DistributedBuffer<1x1x368x432xf16, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, @CMX_NN, {
    mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 2, 1], uniform_distributed_segments,
    compute_shapes = [[1, 1, 124, 432], [1, 1, 122, 432], [1, 1, 122, 432]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 124, 0], [0, 0, 246, 0]],
    memory_shapes = [[1, 1, 124, 432], [1, 1, 122, 432], [1, 1, 122, 432]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 124, 0], [0, 0, 246, 0]]}>

// CHECK-LABEL:   @YuvToRGB_i420
// CHECK-SAME:      [[INPUT_Y:%.+]]: !VPUIP.DistributedBuffer<1x1x368x432xf16{{.+}}, [[INPUT_U:%.+]]: !VPUIP.DistributedBuffer<1x1x184x216xf16{{.+}}, [[INPUT_V:%.+]]: !VPUIP.DistributedBuffer<1x1x184x216xf16
func.func @YuvToRGB_i420(%input1: !DistributedY_I420, %input2: !DistributedU_I420, %input3: !DistributedV_I420) -> !DistributedRGB_I420 {
    %0 = VPURT.AllocDistributed -> !DistributedRGB_I420
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32 : 1, 0, 0>} @VPU.SW::@builtin_YuvToRgb
        inputs(%input1 as %arg3: !DistributedY_I420, %input2 as %arg4: !DistributedU_I420, %input3 as %arg5: !DistributedV_I420)
        outputs(%0 as %arg6: !DistributedRGB_I420) on tile 0
        -> !DistributedRGB_I420 {
        VPUIP.SW.Kernel.run(%arg3, %arg4, %arg5, %arg6): !DistributedY_I420, !DistributedU_I420, !DistributedV_I420, !DistributedRGB_I420
        }
    return %1: !DistributedRGB_I420

    // CHECK-DAG:   [[ALLOC_V_DDR:%.+]] = memref.alloc() : memref<1x1x184x216xf16, @DDR>
    // CHECK-DAG:   [[V_COPY_TO_DDR:%.+]] = VPUIP.Copy inputs([[INPUT_V]] : {{.+}}) outputs([[ALLOC_V_DDR]] : {{.+}}) -> memref<1x1x184x216xf16, @DDR>
    // CHECK-DAG:   [[V_SUBVIEW_1:%.+]] = VPUIP.SubView [[V_COPY_TO_DDR]] [0, 0, 93, 0] [1, 1, 91, 216]
    // CHECK-DAG:   [[V_ALLOC_CMX_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x91x216xf16, #NCHW, @CMX_NN
    // CHECK-DAG:   [[V_COPY_TO_CMX_1:%.+]] = VPUIP.Copy inputs([[V_SUBVIEW_1]] : {{.+}}) outputs([[V_ALLOC_CMX_1]] : {{.+}})

    // CHECK-DAG:   [[ALLOC_U_DDR:%.+]] = memref.alloc() : memref<1x1x184x216xf16, @DDR>
    // CHECK-DAG:   [[U_COPY_TO_DDR:%.+]] = VPUIP.Copy inputs([[INPUT_U]] : {{.+}}) outputs([[ALLOC_U_DDR]] : {{.+}}) -> memref<1x1x184x216xf16, @DDR>
    // CHECK-DAG:   [[U_SUBVIEW_1:%.+]] = VPUIP.SubView [[U_COPY_TO_DDR]] [0, 0, 93, 0] [1, 1, 91, 216]
    // CHECK-DAG:   [[U_ALLOC_CMX_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x91x216xf16, #NCHW, @CMX_NN
    // CHECK-DAG:   [[U_COPY_TO_CMX_1:%.+]] = VPUIP.Copy inputs([[U_SUBVIEW_1]] : {{.+}}) outputs([[U_ALLOC_CMX_1]] : {{.+}})

    // CHECK-DAG:   [[ALLOC_Y_DDR:%.+]] = memref.alloc() : memref<1x1x368x432xf16, @DDR>
    // CHECK-DAG:   [[Y_COPY_TO_DDR:%.+]] = VPUIP.Copy inputs([[INPUT_Y]] : {{.+}}) outputs([[ALLOC_Y_DDR]] : {{.+}}) -> memref<1x1x368x432xf16, @DDR>
    // CHECK-DAG:   [[Y_SUBVIEW_1:%.+]] = VPUIP.SubView [[Y_COPY_TO_DDR]] [0, 0, 186, 0] [1, 1, 182, 432]
    // CHECK-DAG:   [[Y_ALLOC_CMX_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x182x432xf16, #NCHW, @CMX_NN
    // CHECK-DAG:   [[Y_COPY_TO_CMX_1:%.+]] = VPUIP.Copy inputs([[Y_SUBVIEW_1]] : {{.+}}) outputs([[Y_ALLOC_CMX_1]] : {{.+}})

    // CHECK-DAG:   [[V_SUBVIEW_2:%.+]] = VPUIP.SubView {{%.+}} [0, 0, 0, 0] [1, 1, 93, 216]
    // CHECK-DAG:   [[V_ALLOC_CMX_2:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x93x216xf16, #NCHW, @CMX_NN
    // CHECK-DAG:   [[V_COPY_TO_CMX_2:%.+]] = VPUIP.Copy inputs([[V_SUBVIEW_2]] : {{.+}}) outputs([[V_ALLOC_CMX_2]] : {{.+}})

    // CHECK-DAG:   [[U_SUBVIEW_2:%.+]] = VPUIP.SubView {{%.+}} [0, 0, 0, 0] [1, 1, 93, 216]
    // CHECK-DAG:   [[U_ALLOC_CMX_2:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x93x216xf16, #NCHW, @CMX_NN
    // CHECK-DAG:   [[U_COPY_TO_CMX_2:%.+]] = VPUIP.Copy inputs([[U_SUBVIEW_2]] : {{.+}}) outputs([[U_ALLOC_CMX_2]] : {{.+}})

    // CHECK-DAG:   [[Y_SUBVIEW_2:%.+]] = VPUIP.SubView {{%.+}} [0, 0, 0, 0] [1, 1, 186, 432]
    // CHECK-DAG:   [[Y_ALLOC_CMX_2:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x186x432xf16, #NCHW, @CMX_NN
    // CHECK-DAG:   [[Y_COPY_TO_CMX_2:%.+]] = VPUIP.Copy inputs([[Y_SUBVIEW_2]] : {{.+}}) outputs([[Y_ALLOC_CMX_2]] : {{.+}})

    // CHECK-DAG:   [[OUTPUT_ALLOC_CMX_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x3x182x432xf16, #NCHW, @CMX_NN
    // CHECK-DAG:   [[OUTPUT_ALLOC_CMX_2:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x3x186x432xf16, #NCHW, @CMX_NN

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_YuvToRgb
    // CHECK:       VPUIP.SW.Kernel.run {attrs = []}({{%.+}}, {{%.+}}, {{%.+}}, {{%.+}}) :
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x186x432xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x93x216xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x93x216xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x3x186x432xf16, #NCHW, @CMX_NN,
    // CHECK:       VPUIP.SW.Kernel.run {attrs = []}({{%.+}}, {{%.+}}, {{%.+}}, {{%.+}}) :
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x182x432xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x91x216xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x1x91x216xf16, #NCHW, @CMX_NN,
    // CHECK-SAME:    !VPUIP.DistributedBuffer<1x3x182x432xf16, #NCHW, @CMX_NN,

    // CHECK:       [[OUTPUT_DDR:%.+]] = memref.alloc() : memref<1x3x368x432xf16, @DDR>
    // CHECK:       [[OUTPUT_SUBVIEW_1:%.+]] = VPUIP.SubView [[OUTPUT_DDR]] [0, 0, 0, 0] [1, 3, 186, 432]
    // CHECK:       [[OUTPUT_COPY_1:%.+]] = VPUIP.Copy inputs([[SW_KERNEL]]#0 : {{.+}}) outputs([[OUTPUT_SUBVIEW_1]] : {{.+}})
    // CHECK:       [[OUTPUT_SUBVIEW_2:%.+]] = VPUIP.SubView [[OUTPUT_DDR]] [0, 0, 186, 0] [1, 3, 182, 432]
    // CHECK:       [[OUTPUT_COPY_2:%.+]] = VPUIP.Copy inputs([[SW_KERNEL]]#1 : {{.+}}) outputs([[OUTPUT_SUBVIEW_2]] : {{.+}})
    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[OUTPUT_COPY_1]], [[OUTPUT_COPY_2]] : {{.+}}) outputs([[OUTPUT_DDR]] : {{.+}})
    // CHECK:       [[FINAL_ALLOC_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x3x368x432xf16, #NCHW, @CMX_NN
    // CHECK:       [[FINAL_COPY:%.+]] = VPUIP.Copy inputs([[CONCAT]] : {{.+}}) outputs([[FINAL_ALLOC_CMX]] : {{.+}})
    // CHECK:       return [[FINAL_COPY]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

module @VPU.SW {
    func.func nested @builtin_Convert(memref<*xsi64, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "convert.cpp", VPU.kernel_entry = "convert", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileConvertSI64ToF16
// CHECK-SAME:    [[INPUT:%.+]]: memref<1x1x1x512xsi64>
func.func @TileConvertSI64ToF16(%arg0: memref<1x1x1x512xsi64>) -> memref<1x1x1x512xf16> {
    %0 = memref.alloc() : memref<1x1x1x512xsi64, [@CMX_NN, 0]>
    %1 = VPUIP.Copy inputs(%arg0 : memref<1x1x1x512xsi64>) outputs(%0 : memref<1x1x1x512xsi64, [@CMX_NN, 0]>) -> memref<1x1x1x512xsi64, [@CMX_NN, 0]>

    %2 = memref.alloc() : memref<1x1x1x512xf16, [@CMX_NN, 0]>
    %3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Convert
                inputs(%1 as %arg1: memref<1x1x1x512xsi64, [@CMX_NN, 0]>)
                outputs(%2 as %arg2: memref<1x1x1x512xf16, [@CMX_NN, 0]>) on tile 0
                -> memref<1x1x1x512xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg1, %arg2) : memref<1x1x1x512xsi64, [@CMX_NN, 0]>, memref<1x1x1x512xf16, [@CMX_NN, 0]>
    }

    %4 = memref.alloc() : memref<1x1x1x512xf16>
    %5 = VPUIP.Copy inputs(%3 : memref<1x1x1x512xf16, [@CMX_NN, 0]>) outputs(%4 : memref<1x1x1x512xf16>) -> memref<1x1x1x512xf16>
    return %5: memref<1x1x1x512xf16>

    // CHECK:       [[ALLOC_IN:%.+]] = memref.alloc() : memref<1x1x1x512xsi64, [@CMX_NN, 0]>
    // CHECK:       [[COPY_IN:%.+]] = VPUIP.Copy inputs([[INPUT]] : memref<1x1x1x512xsi64>) outputs([[ALLOC_IN]] : memref<1x1x1x512xsi64, [@CMX_NN, 0]>)
    // CHECK:       [[ALLOC_OUT:%.+]] = memref.alloc() : memref<1x1x1x512xf16, [@CMX_NN, 0]>

    // CHECK:       [[SUBVIEW_IN_0:%.+]] = VPUIP.SubView [[COPY_IN]] [0, 0, 0, 0] [1, 1, 1, 256]
    // CHECK:       [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[ALLOC_OUT]] [0, 0, 0, 0] [1, 1, 1, 256]
    // CHECK:       [[SUBVIEW_IN_1:%.+]] = VPUIP.SubView [[COPY_IN]] [0, 0, 0, 256] [1, 1, 1, 256]
    // CHECK:       [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[ALLOC_OUT]] [0, 0, 0, 256] [1, 1, 1, 256]

    // CHECK:       [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_Convert
    // CHECK:           VPUIP.SW.Kernel.run {attrs = []}
    // CHECK:           VPUIP.SW.Kernel.run {attrs = []}

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView

    // CHECK:       [[ALLOC_DDR:%.+]] = memref.alloc() : memref<1x1x1x512xf16>
    // CHECK:       [[COPY_OUT:%.+]] = VPUIP.Copy inputs([[CONCAT]] : memref<1x1x1x512xf16, [@CMX_NN, 0]>) outputs([[ALLOC_DDR]] : memref<1x1x1x512xf16>)
    // CHECK:       return [[COPY_OUT]] : memref<1x1x1x512xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NCWH = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3, d2)>
#NWHC = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2, d1)>

module @VPU.SW {
    func.func nested @builtin_LSTMSequence(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xsi32, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xsi32, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, none, i64, none) attributes {VPU.kernel_code = "lstm_sequence.cpp", VPU.kernel_entry = "lstm_sequence", VPU.kernel_name = "lstm_sequence", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}
!DistBuffer0 = !VPUIP.DistributedBuffer<
    1x2x640x512xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 2, 1, 1],
    num_clusters = 2 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 640, 512], [1, 1, 640, 512]],
    compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]],
    memory_shapes = [[1, 1, 640, 512], [1, 1, 640, 512]],
    memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]
}>

!DistBuffer1 = !VPUIP.DistributedBuffer<
    1x2x1x128xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 2, 1, 1],
    num_clusters = 2 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]],
    compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]],
    memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]],
    memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]
}>

!DistBuffer2 = !VPUIP.DistributedBuffer<
    2x4x128x128xf16, #NWHC, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [2, 1, 1, 1],
    num_clusters = 2 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 4, 128, 128], [1, 4, 128, 128]],
    compute_offsets = [[0, 0, 0, 0], [1, 0, 0, 0]],
    memory_shapes = [[1, 4, 128, 128], [1, 4, 128, 128]],
    memory_offsets = [[0, 0, 0, 0], [1, 0, 0, 0]]
}>

!DistBuffer3 = !VPUIP.DistributedBuffer<
    1x1x1x2xsi32, #NCHW, @CMX_NN, {
    mode = "DUPLICATED",
    num_clusters = 2 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 1, 2], [1, 1, 1, 2]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0]],
    memory_shapes = [[1, 1, 1, 2], [1, 1, 1, 2]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0]]
}>

!DistBuffer33 = !VPUIP.DistributedBuffer<
    1x2x4x128xf16, #NCWH, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 2, 1, 1],
    num_clusters = 2 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 4, 128], [1, 1, 4, 128]],
    compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]],
    memory_shapes = [[1, 1, 4, 128], [1, 1, 4, 128]],
    memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]
}>

!DistBufferSeqLen = !VPUIP.DistributedBuffer<
    1x1x1x1xsi32, #NCHW, @CMX_NN, {
    mode = "DUPLICATED",
    num_clusters = 2 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 1, 1], [1, 1, 1, 1]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0]],
    memory_shapes = [[1, 1, 1, 1], [1, 1, 1, 1]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0]]
}>

!DistBuffer4 = !VPUIP.DistributedBuffer<
    1x2x640x128xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 2, 1, 1],
    num_clusters = 2 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]],
    compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]],
    memory_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]],
    memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]
}>

// CHECK-LABEL: func.func @TileLSTMSequenceSeqLenInputParam(
// CHECK-SAME:      [[VAL_0:%.+]]: memref<1x2x640x512xf16>) -> (memref<1x2x640x128xf16>, memref<1x2x1x128xf16>, memref<1x2x1x128xf16>) {
func.func @TileLSTMSequenceSeqLenInputParam(%arg0: memref<1x2x640x512xf16>) -> (memref<1x2x640x128xf16>, memref<1x2x1x128xf16>, memref<1x2x1x128xf16>) {
    //# -------------------- Input Buffers --------------------
    %0 = VPURT.AllocDistributed -> !DistBuffer0
    %1 = VPUIP.Copy inputs(%arg0 : memref<1x2x640x512xf16>) outputs(%0 : !DistBuffer0) -> !DistBuffer0

    %2 = VPURT.AllocDistributed -> !DistBuffer1
    %3 = VPURT.AllocDistributed -> !DistBuffer1
    %seqLen = VPURT.AllocDistributed -> !DistBufferSeqLen

    %4 = VPURT.AllocDistributed -> !DistBuffer2
    %5 = VPURT.AllocDistributed -> !DistBuffer3
    %55 = VPURT.AllocDistributed -> !DistBuffer33

    //# -------------------- Output Buffers --------------------
    %6 = VPURT.AllocDistributed -> !DistBuffer4
    %7 = VPURT.AllocDistributed -> !DistBuffer1
    %12 = VPURT.AllocDistributed -> !DistBuffer1

    //# -------------------- Kernel --------------------
    %8:3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 3, 0, 0>} @VPU.SW::@builtin_LSTMSequence inputs(%1 as %arg7: !DistBuffer0, %2 as %arg8: !DistBuffer1, %3 as %arg9: !DistBuffer1, %seqLen as %arg10: !DistBufferSeqLen, %4 as %arg11: !DistBuffer2, %55 as %arg12: !DistBuffer33, %5 as %arg13: !DistBuffer3) outputs(%6 as %arg14: !DistBuffer4, %7 as %arg15: !DistBuffer1, %12 as %arg16: !DistBuffer1) on tile 0 -> (!DistBuffer4, !DistBuffer1, !DistBuffer1){
        VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 1023], 2, [-1, -1]]}(%arg7, %arg8, %arg9, %arg10, %arg11, %arg12, %arg13, %arg14, %arg15, %arg16) : !DistBuffer0, !DistBuffer1, !DistBuffer1, !DistBufferSeqLen, !DistBuffer2, !DistBuffer33, !DistBuffer3, !DistBuffer4, !DistBuffer1, !DistBuffer1
    }

    //# -------------------- Results --------------------
    %alloc_1 = memref.alloc() : memref<1x2x640x128xf16>
    %resY = VPUIP.Copy inputs(%8#0: !DistBuffer4) outputs(%alloc_1: memref<1x2x640x128xf16>) -> memref<1x2x640x128xf16>

    %alloc_2 = memref.alloc() : memref<1x2x1x128xf16>
    %resHo = VPUIP.Copy inputs(%8#1: !DistBuffer1) outputs(%alloc_2: memref<1x2x1x128xf16>) -> memref<1x2x1x128xf16>

    %alloc_3 = memref.alloc() : memref<1x2x1x128xf16>
    %resCo = VPUIP.Copy inputs(%8#2: !DistBuffer1) outputs(%alloc_3: memref<1x2x1x128xf16>) -> memref<1x2x1x128xf16>
    return %resY, %resHo, %resCo : memref<1x2x640x128xf16>, memref<1x2x1x128xf16>, memref<1x2x1x128xf16>

    //# -------------------- Input Buffers --------------------
    // CHECK:   [[IN_DATA:%.+]] = VPUIP.Copy
    // CHECK:   [[HIDDEN_STATE:%.+]] = VPURT.AllocDistributed
    // CHECK:   [[CELL_STATE:%.+]] = VPURT.AllocDistributed
    // CHECK:   [[SEQUENCE_LENGTHS:%.+]] = VPURT.AllocDistributed
    // CHECK:   [[RECCURENCE_WEIGHTS:%.+]] = VPURT.AllocDistributed
    // CHECK:   [[SYNC_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK:   [[BIASES:%.+]] = VPURT.AllocDistributed

    //# -------------------- Output Buffers --------------------
    // CHECK:   [[OUT_HIDDEN_VAL:%.+]] = VPURT.AllocDistributed
    // CHECK:   [[OUT_HIDDEN_STATE:%.+]] = VPURT.AllocDistributed
    // CHECK:   [[OUT_CELL_STATE:%.+]] = VPURT.AllocDistributed


    //# -------------------- Kernel --------------------
    // CHECK:   [[LSTM_SEQUENCE:%.+]]:6 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 6, 0, 0>} @VPU.SW::@builtin_LSTMSequence
    // CHECK-SAME:                inputs([[IN_DATA]] as [[INNER_IN_DATA0:[^:]+]]: !VPUIP.DistributedBuffer<1x2x640x512xf16,
    // CHECK-SAME:                [[HIDDEN_STATE]] as [[INNER_HIDDEN_STATE0:[^:]+]]: !VPUIP.DistributedBuffer<1x2x1x128xf16,
    // CHECK-SAME:                [[CELL_STATE]] as [[INNER_CELL_STATE0:[^:]+]]: !VPUIP.DistributedBuffer<1x2x1x128xf16,
    // CHECK-SAME:                [[SEQUENCE_LENGTHS]] as [[INNER_SEQUENCE_LENGTHS0:[^:]+]]: !VPUIP.DistributedBuffer<1x1x1x1xsi32,
    // CHECK-SAME:                [[RECCURENCE_WEIGHTS]] as [[INNER_RECCURENCE_WEIGHTS0:[^:]+]]: !VPUIP.DistributedBuffer<2x4x128x128xf16,
    // CHECK-SAME:                [[BIASES]] as [[INNER_BIASES0:[^:]+]]: !VPUIP.DistributedBuffer<1x2x4x128xf16,
    // CHECK-SAME:                [[SYNC_BUFF]] as [[INNER_SYNC_BUFF0:[^:]+]]: !VPUIP.DistributedBuffer<1x1x1x2xsi32,
    // CHECK-SAME:                [[IN_DATA]] as [[INNER_IN_DATA1:[^:]+]]: !VPUIP.DistributedBuffer<1x2x640x512xf16,
    // CHECK-SAME:                [[HIDDEN_STATE]] as [[INNER_HIDDEN_STATE1:[^:]+]]: !VPUIP.DistributedBuffer<1x2x1x128xf16,
    // CHECK-SAME:                [[CELL_STATE]] as [[INNER_CELL_STATE1:[^:]+]]: !VPUIP.DistributedBuffer<1x2x1x128xf16,
    // CHECK-SAME:                [[SEQUENCE_LENGTHS]] as [[INNER_SEQUENCE_LENGTHS1:[^:]+]]: !VPUIP.DistributedBuffer<1x1x1x1xsi32,
    // CHECK-SAME:                [[RECCURENCE_WEIGHTS]] as [[INNER_RECCURENCE_WEIGHTS1:[^:]+]]: !VPUIP.DistributedBuffer<2x4x128x128xf16,
    // CHECK-SAME:                [[BIASES]] as [[INNER_BIASES1:[^:]+]]: !VPUIP.DistributedBuffer<1x2x4x128xf16,
    // CHECK-SAME:                [[SYNC_BUFF]] as [[INNER_SYNC_BUFF1:[^:]+]]: !VPUIP.DistributedBuffer<1x1x1x2xsi32,
    // CHECK-SAME:                outputs([[OUT_HIDDEN_VAL]] as [[INNER_OUT_HIDDEN_VAL0:[^:]+]]: !VPUIP.DistributedBuffer<1x2x640x128xf16,
    // CHECK-SAME:                [[OUT_HIDDEN_STATE]] as [[INNER_OUT_HIDDEN_STATE0:[^:]+]]: !VPUIP.DistributedBuffer<1x2x1x128xf16,
    // CHECK-SAME:                [[OUT_CELL_STATE]] as [[INNER_OUT_CELL_STATE0:[^:]+]]: !VPUIP.DistributedBuffer<1x2x1x128xf16,
    // CHECK-SAME:                [[OUT_HIDDEN_VAL]] as [[INNER_OUT_HIDDEN_VAL1:[^:]+]]: !VPUIP.DistributedBuffer<1x2x640x128xf16,
    // CHECK-SAME:                [[OUT_HIDDEN_STATE]] as [[INNER_OUT_HIDDEN_STATE1:[^:]+]]: !VPUIP.DistributedBuffer<1x2x1x128xf16,
    // CHECK-SAME:                [[OUT_CELL_STATE]] as [[INNER_OUT_CELL_STATE1:[^:]+]]: !VPUIP.DistributedBuffer<1x2x1x128xf16,
    // CHECK-SAME{LITERAL}:              -> (!VPUIP.DistributedBuffer<1x2x640x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>, !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>, !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>, !VPUIP.DistributedBuffer<1x2x640x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>, !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>, !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>){
    // CHECK{LITERAL}:       VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 1023], 2, [-1, -1]]}
    // CHECK-SAME:                ([[INNER_IN_DATA0]], [[INNER_HIDDEN_STATE0]], [[INNER_CELL_STATE0]], [[INNER_SEQUENCE_LENGTHS0]], [[INNER_RECCURENCE_WEIGHTS0]], [[INNER_BIASES0]], [[INNER_SYNC_BUFF0]], [[INNER_OUT_HIDDEN_VAL0]], [[INNER_OUT_HIDDEN_STATE0]], [[INNER_OUT_CELL_STATE0]]) :
    // CHECK{LITERAL}:       VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 1023], 2, [-1, -1]]}
    // CHECK-SAME:                ([[INNER_IN_DATA1]], [[INNER_HIDDEN_STATE1]], [[INNER_CELL_STATE1]], [[INNER_SEQUENCE_LENGTHS1]], [[INNER_RECCURENCE_WEIGHTS1]], [[INNER_BIASES1]], [[INNER_SYNC_BUFF1]], [[INNER_OUT_HIDDEN_VAL1]], [[INNER_OUT_HIDDEN_STATE1]], [[INNER_OUT_CELL_STATE1]]) :
    // CHECK:     }
    // CHECK:   }


    //# -------------------- Results --------------------
    // CHECK:       [[CONCAT_HIDDEN_VAL:%.+]] = VPUIP.ConcatView inputs([[LSTM_SEQUENCE]]#0, [[LSTM_SEQUENCE]]#3 :
    // CHECK-SAME{LITERAL}:     !VPUIP.DistributedBuffer<1x2x640x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>, !VPUIP.DistributedBuffer<1x2x640x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>)
    // CHECK-SAME:              outputs([[OUT_HIDDEN_VAL]] :
    // CHECK-SAME{LITERAL}:     !VPUIP.DistributedBuffer<1x2x640x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>) -> !VPUIP.DistributedBuffer<1x2x640x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 640, 128], [1, 1, 640, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>

    // CHECK:   [[CONCAT_HIDDEN_STATE:%.+]] = VPUIP.ConcatView inputs([[LSTM_SEQUENCE]]#1, [[LSTM_SEQUENCE]]#4 :
    // CHECK-SAME{LITERAL}:     !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>, !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>)
    // CHECK-SAME:              outputs([[OUT_HIDDEN_STATE]] :
    // CHECK-SAME{LITERAL}:     !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>) -> !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>

    // CHECK:   [[CONCAT_CELL_STATE:%.+]] = VPUIP.ConcatView inputs([[LSTM_SEQUENCE]]#2, [[LSTM_SEQUENCE]]#5 :
    // CHECK-SAME{LITERAL}:     !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>, !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>)
    // CHECK-SAME:              outputs([[OUT_CELL_STATE]] :
    // CHECK-SAME{LITERAL}:     !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>) -> !VPUIP.DistributedBuffer<1x2x1x128xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 2, 1, 1], num_clusters = 2 : i64, uniform_distributed_segments, compute_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], compute_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]], memory_shapes = [[1, 1, 1, 128], [1, 1, 1, 128]], memory_offsets = [[0, 0, 0, 0], [0, 1, 0, 0]]}>

    // CHECK:   [[HIDDEN_VAL_DDR_BUFF:%.+]] = memref.alloc() : memref<1x2x640x128xf16>
    // CHECK:   [[HIDDEN_VAL_DDR:%.+]] = VPUIP.Copy inputs([[CONCAT_HIDDEN_VAL]]
    // CHECK-SAME:               outputs([[HIDDEN_VAL_DDR_BUFF]] : memref<1x2x640x128xf16>) -> memref<1x2x640x128xf16>
    // CHECK:   [[HIDDEN_STATE_DDR_BUFF:%.+]] = memref.alloc() : memref<1x2x1x128xf16>
    // CHECK:   [[HIDDEN_STATE_DDR:%.+]] = VPUIP.Copy inputs([[CONCAT_HIDDEN_STATE]]
    // CHECK-SAME:               outputs([[HIDDEN_STATE_DDR_BUFF]] : memref<1x2x1x128xf16>) -> memref<1x2x1x128xf16>
    // CHECK:   [[CELL_STATE_DDR_BUFF:%.+]] = memref.alloc() : memref<1x2x1x128xf16>
    // CHECK:   [[CELL_STATE_DDR:%.+]] = VPUIP.Copy inputs([[CONCAT_CELL_STATE]]
    // CHECK-SAME:               outputs([[CELL_STATE_DDR_BUFF]] : memref<1x2x1x128xf16>) -> memref<1x2x1x128xf16>
    // CHECK:   return [[HIDDEN_VAL_DDR]], [[HIDDEN_STATE_DDR]], [[CELL_STATE_DDR]] : memref<1x2x640x128xf16>, memref<1x2x1x128xf16>, memref<1x2x1x128xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module @VPU.SW {
    func.func nested @builtin_Add(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_add.cpp", VPU.kernel_entry = "eltwise_add", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!addDistType = !VPUIP.DistributedBuffer<1x12x128x512xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
                                memory_shapes = [[1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512], [1, 3, 128, 512]],
                                memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>
!addDistTypeBroadcast = !VPUIP.DistributedBuffer<1x12x128x1xf16, #NCHW, @CMX_NN, {
                                mode = "SEGMENTED", num_tiles = [1, 4, 1, 1], num_clusters = 4 : i64, uniform_distributed_segments,
                                compute_shapes = [[1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1]],
                                compute_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]],
                                memory_shapes = [[1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1], [1, 3, 128, 1]],
                                memory_offsets = [[0, 0, 0, 0], [0, 3, 0, 0], [0, 6, 0, 0], [0, 9, 0, 0]]}>

// CHECK-LABEL:   @BalanceTileAddWithBroadcastInput
// CHECK-SAME:      [[INPUT_0:%.+]]: !VPUIP.DistributedBuffer<1x12x128x1xf16
// CHECK-SAME:      [[INPUT_1:%.+]]: !VPUIP.DistributedBuffer<1x12x128x512xf16
func.func @BalanceTileAddWithBroadcastInput(%input0: !addDistTypeBroadcast, %input1: !addDistType)
        -> !addDistType {

    %0 = VPURT.AllocDistributed -> !addDistType
    %1 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Add inputs(
        %input0 as %arg0: !addDistTypeBroadcast,
        %input1 as %arg1: !addDistType)
        outputs(%0 as %arg2: !addDistType) on tile 0
            -> !addDistType{
        VPUIP.SW.Kernel.run(%arg0, %arg1, %arg2) : !addDistTypeBroadcast, !addDistType, !addDistType
      }

    return %1: !addDistType

    // Verify tiling is done on C dimension (12->8+4), excluding broadcast dimension W
    // CHECK-DAG:   [[SUBVIEW_IN1_0:%.+]] = VPUIP.SubView [[INPUT_1]] [0, 8, 0, 0] [1, 4, 128, 512]
    // CHECK-DAG:   [[SUBVIEW_IN0_0:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 8, 0, 0] [1, 4, 128, 1]
    // CHECK-DAG:   [[SUBVIEW_IN1_1:%.+]] = VPUIP.SubView [[INPUT_1]] [0, 0, 0, 0] [1, 8, 128, 512]
    // CHECK-DAG:   [[SUBVIEW_IN0_1:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 0, 0, 0] [1, 8, 128, 1]

    // CHECK:       [[OUT_BUFF:%.+]] = VPURT.AllocDistributed
    // CHECK-DAG:   [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 8, 0, 0] [1, 4, 128, 512]
    // CHECK-DAG:   [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[OUT_BUFF]] [0, 0, 0, 0] [1, 8, 128, 512]

    // CHECK:       [[NCECluster:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_Add
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x8x128x1xf16
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x8x128x512xf16
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x8x128x512xf16
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x4x128x1xf16
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x4x128x512xf16
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x4x128x512xf16

    // CHECK:       [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[NCECluster]]#0, [[NCECluster]]#1
    // CHECK:       return [[CONCAT]]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Add(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_add.cpp", VPU.kernel_entry = "eltwise_add", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!addNHWCDistType = !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                compute_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]],
                compute_offsets =  [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]],
                memory_shapes = [[1, 224, 113, 4], [1, 224, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4], [1, 208, 113, 4]],
                memory_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]}>

!addNHWCDistTypeBroadcast = !VPUIP.DistributedBuffer<1x1280x113x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                compute_shapes = [[1, 224, 113, 1], [1, 224, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1]],
                compute_offsets =  [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]],
                memory_shapes = [[1, 224, 113, 1], [1, 224, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1], [1, 208, 113, 1]],
                memory_offsets = [[0, 0, 0, 0], [0, 224, 0, 0], [0, 448, 0, 0], [0, 656, 0, 0], [0, 864, 0, 0], [0, 1072, 0, 0]]}>

// CHECK-LABEL:   @CantAdjustBroadcastAddLayout
// CHECK-SAME:      [[INPUT_0:%.+]]: !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NHWC
// CHECK-SAME:      [[INPUT_1:%.+]]: !VPUIP.DistributedBuffer<1x1280x113x1xf16, #NHWC
func.func @CantAdjustBroadcastAddLayout(%input0: !addNHWCDistType, %input1: !addNHWCDistTypeBroadcast) -> !addNHWCDistType {
    %alloc = VPURT.AllocDistributed -> !addNHWCDistType
    %ncecluster = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Add
        inputs(%input0 as %arg4: !addNHWCDistType, %input1 as %arg5: !addNHWCDistTypeBroadcast)
        outputs(%alloc as %arg6: !addNHWCDistType) on tile 0
        -> !addNHWCDistType{
        VPUIP.SW.Kernel.run(%arg4, %arg5, %arg6) : !addNHWCDistType, !addNHWCDistTypeBroadcast, !addNHWCDistType
      }
    return %ncecluster : !addNHWCDistType

    // PermuteCast should NOT be inserted because broadcast would break it
    // CHECK-NOT:       VPUIP.PermuteCast

    // Verify tiling operations with Copy, SubView pattern for broadcast inputs
    // CHECK:           [[ALLOC_IN_0:%.+]] = memref.alloc() : memref<1x1280x113x1xf16, {order = #NHWC}, @DDR>
    // CHECK:    [[NCE_COPY_IN_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[INPUT_1]] : !VPUIP.DistributedBuffer<1x1280x113x1xf16, #NHWC
    // CHECK-SAME:     outputs([[ALLOC_IN_0]] : memref<1x1280x113x1xf16, {order = #NHWC}, @DDR>)
    // CHECK:           [[SUBVIEW_IN_0:%.+]] = VPUIP.SubView [[NCE_COPY_IN_0]] [0, 656, 0, 0] [1, 624, 113, 1]
    // CHECK:           [[ALLOC_IN_0_1:%.+]] = VPURT.AllocDistributed
    // CHECK:    [[NCE_COPY_IN_0_1:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[SUBVIEW_IN_0]]
    // CHECK-SAME:     outputs([[ALLOC_IN_0_1]]

    // CHECK:           [[ALLOC_IN_1:%.+]] = memref.alloc() : memref<1x1280x113x4xf16, {order = #NHWC}, @DDR>
    // CHECK:    [[NCE_COPY_IN_1:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[INPUT_0]] : !VPUIP.DistributedBuffer<1x1280x113x4xf16, #NHWC
    // CHECK-SAME:     outputs([[ALLOC_IN_1]] : memref<1x1280x113x4xf16, {order = #NHWC}, @DDR>)
    // CHECK:           [[SUBVIEW_IN_1:%.+]] = VPUIP.SubView [[NCE_COPY_IN_1]] [0, 656, 0, 0] [1, 624, 113, 4]
    // CHECK:           [[ALLOC_IN_1_1:%.+]] = VPURT.AllocDistributed
    // CHECK:    [[NCE_COPY_IN_1_1:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[SUBVIEW_IN_1]]
    // CHECK-SAME:     outputs([[ALLOC_IN_1_1]]

    // CHECK:           [[ALLOC_IN_0_0:%.+]] = memref.alloc() : memref<1x1280x113x1xf16, {order = #NHWC}, @DDR>
    // CHECK:    [[NCE_COPY_IN_0_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[INPUT_1]] : !VPUIP.DistributedBuffer<1x1280x113x1xf16, #NHWC
    // CHECK-SAME:     outputs([[ALLOC_IN_0_0]] : memref<1x1280x113x1xf16, {order = #NHWC}, @DDR>)
    // CHECK:           [[SUBVIEW_IN_0_0:%.+]] = VPUIP.SubView [[NCE_COPY_IN_0_0]] [0, 0, 0, 0] [1, 656, 113, 1]
    // CHECK:           [[ALLOC_IN_0_1_0:%.+]] = VPURT.AllocDistributed
    // CHECK:    [[NCE_COPY_IN_0_1_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[SUBVIEW_IN_0_0]]
    // CHECK-SAME:     outputs([[ALLOC_IN_0_1_0]]

    // CHECK:           [[ALLOC_IN_1_0:%.+]] = memref.alloc() : memref<1x1280x113x4xf16, {order = #NHWC}, @DDR>
    // CHECK:    [[NCE_COPY_IN_1_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[INPUT_0]]
    // CHECK-SAME:     outputs([[ALLOC_IN_1_0]] : memref<1x1280x113x4xf16, {order = #NHWC}, @DDR>)
    // CHECK:           [[SUBVIEW_IN_1_0:%.+]] = VPUIP.SubView [[NCE_COPY_IN_1_0]] [0, 0, 0, 0] [1, 656, 113, 4]
    // CHECK:           [[ALLOC_IN_1_1_0:%.+]] = VPURT.AllocDistributed
    // CHECK:    [[NCE_COPY_IN_1_1_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:     inputs([[SUBVIEW_IN_1_0]]
    // CHECK-SAME:     outputs([[ALLOC_IN_1_1_0]]

    // CHECK:               [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_Add
    // CHECK:                   VPUIP.SW.Kernel.run
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x656x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x656x113x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x656x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"
    // CHECK:                   VPUIP.SW.Kernel.run
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x624x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x624x113x1xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x624x113x4xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED"

    // CHECK:           [[SUBVIEW_OUT_0:%.+]] VPUIP.SubView
    // CHECK:           [[COPY_OUT_0:%.+]] = VPUIP.Copy
    // CHECK:           [[SUBVIEW_OUT_1:%.+]] VPUIP.SubView
    // CHECK:           [[COPY_OUT_1:%.+]] = VPUIP.Copy
    // CHECK:           [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[COPY_OUT_0]], [[COPY_OUT_1]]

    // CHECK:           [[COPY_OUT:%.+]] = VPUIP.Copy
    // CHECK:           return [[COPY_OUT]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!DistInput0 = !VPUIP.DistributedBuffer<
    1x3136x1x64xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 3, 1, 1],
    num_clusters = 3 : i64,
    alignment = [1, 16, 1, 1],
    uniform_distributed_segments,
    compute_shapes = [[1, 1056, 1, 64], [1, 1040, 1, 64], [1, 1040, 1, 64]],
    compute_offsets = [[0, 0, 0, 0], [0, 1056, 0, 0], [0, 2096, 0, 0]],
    memory_shapes = [[1, 1056, 1, 64], [1, 1040, 1, 64], [1, 1040, 1, 64]],
    memory_offsets = [[0, 0, 0, 0], [0, 1056, 0, 0], [0, 2096, 0, 0]]
}>

!DistInput1 = !VPUIP.DistributedBuffer<
    1x3136x1x1xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 3, 1, 1],
    num_clusters = 3 : i64,
    alignment = [1, 16, 1, 1],
    uniform_distributed_segments,
    compute_shapes = [[1, 1056, 1, 1], [1, 1040, 1, 1], [1, 1040, 1, 1]],
    compute_offsets = [[0, 0, 0, 0], [0, 1056, 0, 0], [0, 2096, 0, 0]],
    memory_shapes = [[1, 1056, 1, 1], [1, 1040, 1, 1], [1, 1040, 1, 1]],
    memory_offsets = [[0, 0, 0, 0], [0, 1056, 0, 0], [0, 2096, 0, 0]]
}>

  module @VPU.SW {
    func.func nested @builtin_SquaredDiff(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_squared_difference.cpp", VPU.kernel_entry = "eltwise_squared_difference", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }

// CHECK-LABEL: @TileClusterSquaredDiffSW
// CHECK-SAME:     [[INPUT_0:%.+]]: memref<1x3136x1x64xf16>,
// CHECK-SAME:     [[INPUT_1:%.+]]: memref<1x3136x1x1xf16>
func.func @TileClusterSquaredDiffSW(%arg0: memref<1x3136x1x64xf16>, %arg1: memref<1x3136x1x1xf16>) -> memref<1x3136x1x64xf16> {
    %0 = VPURT.AllocDistributed -> !DistInput0
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x3136x1x64xf16>)
        outputs(%0 : !DistInput0) -> !DistInput0
    %2 = VPURT.AllocDistributed -> !DistInput1
    %3 = VPUIP.Copy
        inputs(%arg1 : memref<1x3136x1x1xf16>)
        outputs(%2 : !DistInput1) -> !DistInput1
    %4 = VPURT.AllocDistributed -> !DistInput0
    %5 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_SquaredDiff
                inputs(%1 as %arg2: !DistInput0, %3 as %arg3: !DistInput1)
                outputs(%4 as %arg4: !DistInput0) on tile 0
                -> !DistInput0{
        VPUIP.SW.Kernel.run {attrs = []}(%arg2, %arg3, %arg4) : !DistInput0, !DistInput1, !DistInput0
      }
    %alloc = memref.alloc() : memref<1x3136x1x64xf16>
    %6 = VPUIP.Copy
        inputs(%5 : !DistInput0)
        outputs(%alloc : memref<1x3136x1x64xf16>) -> memref<1x3136x1x64xf16>
    return %6 : memref<1x3136x1x64xf16>

    // CHECK:     [[INPUT0_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x3136x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:   compute_shapes = [[1, 1056, 1, 64], [1, 1040, 1, 64], [1, 1040, 1, 64]],
    // CHECK-SAME{LITERAL}:   compute_offsets = [[0, 0, 0, 0], [0, 1056, 0, 0], [0, 2096, 0, 0]],
    // CHECK-SAME{LITERAL}:   memory_shapes = [[1, 1056, 1, 64], [1, 1040, 1, 64], [1, 1040, 1, 64]],
    // CHECK-SAME{LITERAL}:   memory_offsets = [[0, 0, 0, 0], [0, 1056, 0, 0], [0, 2096, 0, 0]]}>
    // CHECK:     [[IN0_COPY:%.+]] = VPUIP.Copy inputs([[INPUT_0]] : memref<1x3136x1x64xf16>) outputs([[INPUT0_CMX]]
    // CHECK:     [[IN0_SV0:%.+]] = VPUIP.SubView [[IN0_COPY]] [0, 1584, 0, 0] [1, 1552, 1, 64]
    // CHECK-SAME{LITERAL}:   {explicit_output_offsets = [[0, 0, 0, 0], [0, 528, 0, 0], [0, 1040, 0, 0]], explicit_output_shapes = [[1, 528, 1, 64], [1, 512, 1, 64], [1, 512, 1, 64]]}
    // CHECK:     [[IN0_SV1:%.+]] = VPUIP.SubView [[IN0_COPY]] [0, 0, 0, 0] [1, 1584, 1, 64]
    // CHECK-SAME{LITERAL}:   {explicit_output_offsets = [[0, 0, 0, 0], [0, 528, 0, 0], [0, 1056, 0, 0]], explicit_output_shapes = [[1, 528, 1, 64], [1, 528, 1, 64], [1, 528, 1, 64]]}

    // CHECK:     [[INPUT1_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x3136x1x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:   compute_shapes = [[1, 1056, 1, 1], [1, 1040, 1, 1], [1, 1040, 1, 1]],
    // CHECK-SAME{LITERAL}:   compute_offsets = [[0, 0, 0, 0], [0, 1056, 0, 0], [0, 2096, 0, 0]],
    // CHECK-SAME{LITERAL}:   memory_shapes = [[1, 1056, 1, 1], [1, 1040, 1, 1], [1, 1040, 1, 1]],
    // CHECK-SAME{LITERAL}:   memory_offsets = [[0, 0, 0, 0], [0, 1056, 0, 0], [0, 2096, 0, 0]]}>
    // CHECK:     [[IN1_COPY:%.+]] = VPUIP.Copy inputs([[INPUT_1]] : memref<1x3136x1x1xf16>) outputs([[INPUT1_CMX]]
    // CHECK:     [[IN1_SV0:%.+]] = VPUIP.SubView [[IN1_COPY]] [0, 1584, 0, 0] [1, 1552, 1, 1]
    // CHECK-SAME{LITERAL}:   {explicit_output_offsets = [[0, 0, 0, 0], [0, 528, 0, 0], [0, 1040, 0, 0]], explicit_output_shapes = [[1, 528, 1, 1], [1, 512, 1, 1], [1, 512, 1, 1]]}
    // CHECK:     [[IN1_SV1:%.+]] = VPUIP.SubView [[IN1_COPY]] [0, 0, 0, 0] [1, 1584, 1, 1]
    // CHECK-SAME{LITERAL}:   {explicit_output_offsets = [[0, 0, 0, 0], [0, 528, 0, 0], [0, 1056, 0, 0]], explicit_output_shapes = [[1, 528, 1, 1], [1, 528, 1, 1], [1, 528, 1, 1]]}

    // CHECK:     [[OUTPUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x3136x1x64xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:   compute_shapes = [[1, 1056, 1, 64], [1, 1040, 1, 64], [1, 1040, 1, 64]],
    // CHECK-SAME{LITERAL}:   compute_offsets = [[0, 0, 0, 0], [0, 1056, 0, 0], [0, 2096, 0, 0]],
    // CHECK-SAME{LITERAL}:   memory_shapes = [[1, 1056, 1, 64], [1, 1040, 1, 64], [1, 1040, 1, 64]],
    // CHECK-SAME{LITERAL}:   memory_offsets = [[0, 0, 0, 0], [0, 1056, 0, 0], [0, 2096, 0, 0]]}>
    // CHECK:     [[OUT_SV0:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [0, 1584, 0, 0] [1, 1552, 1, 64]
    // CHECK-SAME{LITERAL}:   {explicit_output_offsets = [[0, 0, 0, 0], [0, 528, 0, 0], [0, 1040, 0, 0]], explicit_output_shapes = [[1, 528, 1, 64], [1, 512, 1, 64], [1, 512, 1, 64]]}
    // CHECK:     [[OUT_SV1:%.+]] = VPUIP.SubView [[OUTPUT_CMX]] [0, 0, 0, 0] [1, 1584, 1, 64]
    // CHECK-SAME{LITERAL}:   {explicit_output_offsets = [[0, 0, 0, 0], [0, 528, 0, 0], [0, 1056, 0, 0]], explicit_output_shapes = [[1, 528, 1, 64], [1, 528, 1, 64], [1, 528, 1, 64]]}

    // CHECK:     [[RESULTS:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_SquaredDiff
    // CHECK-SAME:   inputs([[IN0_SV1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1584x1x64xf16,
    // CHECK-SAME:          [[IN1_SV1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1584x1x1xf16,
    // CHECK-SAME:          [[IN0_SV0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1552x1x64xf16,
    // CHECK-SAME:          [[IN1_SV0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1552x1x1xf16,
    // CHECK-SAME:   outputs([[OUT_SV1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1584x1x64xf16,
    // CHECK-SAME:           [[OUT_SV0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1552x1x64xf16,
    // CHECK-SAME{LITERAL}:  outputStrides([[67584, 64, 64, 1], [66560, 64, 64, 1], [66560, 64, 64, 1]])
    // CHECK-SAME:   -> (!VPUIP.DistributedBuffer<1x1584x1x64xf16,
    // CHECK-SAME:       !VPUIP.DistributedBuffer<1x1552x1x64xf16,
    // CHECK:         VPUIP.SW.Kernel.run {attrs = []}
    // CHECK-SAME:      : !VPUIP.DistributedBuffer<1x1584x1x64xf16,
    // CHECK-SAME:        !VPUIP.DistributedBuffer<1x1584x1x1xf16,
    // CHECK-SAME:        !VPUIP.DistributedBuffer<1x1584x1x64xf16,
    // CHECK:         VPUIP.SW.Kernel.run {attrs = []}
    // CHECK-SAME:      : !VPUIP.DistributedBuffer<1x1552x1x64xf16,
    // CHECK-SAME:        !VPUIP.DistributedBuffer<1x1552x1x1xf16,
    // CHECK-SAME:        !VPUIP.DistributedBuffer<1x1552x1x64xf16,
    // CHECK:     }

    // CHECK:     [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[RESULTS]]#0, [[RESULTS]]#1
    // CHECK-SAME:   outputs([[OUTPUT_CMX]]
    // CHECK:     [[OUTPUT_DDR:%.+]] = memref.alloc() : memref<1x3136x1x64xf16>
    // CHECK:     [[OUT_COPY:%.+]] = VPUIP.Copy inputs([[CONCAT]]
    // CHECK-SAME:   outputs([[OUTPUT_DDR]] : memref<1x3136x1x64xf16>) -> memref<1x3136x1x64xf16>
    // CHECK:     return [[OUT_COPY]] : memref<1x3136x1x64xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

module @VPU.SW {
    func.func nested @builtin_RoPE(memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, i64) attributes {VPU.kernel_code = "rope_pairwise.cpp", VPU.kernel_entry = "rope_pairwise", VPU.kernel_name = "rope_pairwise", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @NoTileRoPEPairwiseOnW
// CHECK-SAME:    ([[INPUT:%[^:]+]]: memref<1x1x1x256xf16>,
// CHECK-SAME:     [[COS:%[^:]+]]: memref<1x1x1x128xf16>,
// CHECK-SAME:     [[SIN:%[^:]+]]: memref<1x1x1x128xf16>,
// CHECK-SAME:     [[OUTPUT:%[^:]+]]: memref<1x1x1x256xf16>)
func.func @NoTileRoPEPairwiseOnW(
        %arg0: memref<1x1x1x256xf16>,
        %arg1: memref<1x1x1x128xf16>,
        %arg2: memref<1x1x1x128xf16>,
        %arg3: memref<1x1x1x256xf16>) -> memref<1x1x1x256xf16> {
    // Copy inputs DDR -> CMX
    %cmx_input = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    %0 = VPUIP.Copy inputs(%arg0 : memref<1x1x1x256xf16>)
                    outputs(%cmx_input : memref<1x1x1x256xf16, [@CMX_NN, 0]>)
                    -> memref<1x1x1x256xf16, [@CMX_NN, 0]>

    %cmx_cos = memref.alloc() : memref<1x1x1x128xf16, [@CMX_NN, 0]>
    %1 = VPUIP.Copy inputs(%arg1 : memref<1x1x1x128xf16>)
                    outputs(%cmx_cos : memref<1x1x1x128xf16, [@CMX_NN, 0]>)
                    -> memref<1x1x1x128xf16, [@CMX_NN, 0]>

    %cmx_sin = memref.alloc() : memref<1x1x1x128xf16, [@CMX_NN, 0]>
    %2 = VPUIP.Copy inputs(%arg2 : memref<1x1x1x128xf16>)
                    outputs(%cmx_sin : memref<1x1x1x128xf16, [@CMX_NN, 0]>)
                    -> memref<1x1x1x128xf16, [@CMX_NN, 0]>

    %cmx_output = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_RoPE
                    inputs(%0 as %arg4: memref<1x1x1x256xf16, [@CMX_NN, 0]>,
                           %1 as %arg5: memref<1x1x1x128xf16, [@CMX_NN, 0]>,
                           %2 as %arg6: memref<1x1x1x128xf16, [@CMX_NN, 0]>)
                    outputs(%cmx_output as %arg7: memref<1x1x1x256xf16, [@CMX_NN, 0]>) on tile 0
                    -> memref<1x1x1x256xf16, [@CMX_NN, 0]> {
        VPUIP.SW.Kernel.run {attrs = [2]}(%arg4, %arg5, %arg6, %arg7)
            : memref<1x1x1x256xf16, [@CMX_NN, 0]>,
              memref<1x1x1x128xf16, [@CMX_NN, 0]>,
              memref<1x1x1x128xf16, [@CMX_NN, 0]>,
              memref<1x1x1x256xf16, [@CMX_NN, 0]>
    }

    // Copy output CMX -> DDR
    %3 = VPUIP.Copy inputs(%results : memref<1x1x1x256xf16, [@CMX_NN, 0]>)
                    outputs(%arg3 : memref<1x1x1x256xf16>)
                    -> memref<1x1x1x256xf16>
    return %3 : memref<1x1x1x256xf16>

    // CHECK: [[INPUT_CMX:%.+]] = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[INPUT_COPY:%.+]] = VPUIP.Copy inputs([[INPUT]] : memref<1x1x1x256xf16>)
    // CHECK-SAME:   outputs([[INPUT_CMX]] : memref<1x1x1x256xf16, [@CMX_NN, 0]>) -> memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[COS_CMX:%.+]] = memref.alloc() : memref<1x1x1x128xf16, [@CMX_NN, 0]>
    // CHECK: [[COS_COPY:%.+]] = VPUIP.Copy inputs([[COS]] : memref<1x1x1x128xf16>)
    // CHECK-SAME:   outputs([[COS_CMX]] : memref<1x1x1x128xf16, [@CMX_NN, 0]>) -> memref<1x1x1x128xf16, [@CMX_NN, 0]>
    // CHECK: [[SIN_CMX:%.+]] = memref.alloc() : memref<1x1x1x128xf16, [@CMX_NN, 0]>
    // CHECK: [[SIN_COPY:%.+]] = VPUIP.Copy inputs([[SIN]] : memref<1x1x1x128xf16>)
    // CHECK-SAME:   outputs([[SIN_CMX]] : memref<1x1x1x128xf16, [@CMX_NN, 0]>) -> memref<1x1x1x128xf16, [@CMX_NN, 0]>
    // CHECK: [[OUTPUT_CMX:%.+]] = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[RESULTS:%.+]] = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_RoPE
    // CHECK-SAME:   inputs([[INPUT_COPY]] as {{[^:]+}}: memref<1x1x1x256xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:          [[COS_COPY]] as {{[^:]+}}: memref<1x1x1x128xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:          [[SIN_COPY]] as {{[^:]+}}: memref<1x1x1x128xf16, [@CMX_NN, 0]>)
    // CHECK-SAME:   outputs([[OUTPUT_CMX]] as {{[^:]+}}: memref<1x1x1x256xf16, [@CMX_NN, 0]>) on tile 0
    // CHECK-SAME:   -> memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK:     VPUIP.SW.Kernel.run {attrs = [2]}
    // CHECK-SAME:   : memref<1x1x1x256xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:     memref<1x1x1x128xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:     memref<1x1x1x128xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:     memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[OUT_COPY:%.+]] = VPUIP.Copy inputs([[RESULTS]] : memref<1x1x1x256xf16, [@CMX_NN, 0]>)
    // CHECK-SAME:   outputs([[OUTPUT]] : memref<1x1x1x256xf16>) -> memref<1x1x1x256xf16>
    // CHECK: return [[OUT_COPY]] : memref<1x1x1x256xf16>
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

module @VPU.SW {
    func.func nested @builtin_RoPE(memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, i64) attributes {VPU.kernel_code = "rope_ilv.cpp", VPU.kernel_entry = "rope_ilv", VPU.kernel_name = "rope_ilv", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @NoTileRoPEInterleavedOnW
// CHECK-SAME:    ([[INPUT:%[^:]+]]: memref<1x1x1x256xf16>,
// CHECK-SAME:     [[COS:%[^:]+]]: memref<1x1x1x256xf16>,
// CHECK-SAME:     [[SIN:%[^:]+]]: memref<1x1x1x256xf16>,
// CHECK-SAME:     [[OUTPUT:%[^:]+]]: memref<1x1x1x256xf16>)
func.func @NoTileRoPEInterleavedOnW(
        %arg0: memref<1x1x1x256xf16>,
        %arg1: memref<1x1x1x256xf16>,
        %arg2: memref<1x1x1x256xf16>,
        %arg3: memref<1x1x1x256xf16>) -> memref<1x1x1x256xf16> {
    // Copy inputs DDR -> CMX
    %cmx_input = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    %0 = VPUIP.Copy inputs(%arg0 : memref<1x1x1x256xf16>)
                    outputs(%cmx_input : memref<1x1x1x256xf16, [@CMX_NN, 0]>)
                    -> memref<1x1x1x256xf16, [@CMX_NN, 0]>

    %cmx_cos = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    %1 = VPUIP.Copy inputs(%arg1 : memref<1x1x1x256xf16>)
                    outputs(%cmx_cos : memref<1x1x1x256xf16, [@CMX_NN, 0]>)
                    -> memref<1x1x1x256xf16, [@CMX_NN, 0]>

    %cmx_sin = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    %2 = VPUIP.Copy inputs(%arg2 : memref<1x1x1x256xf16>)
                    outputs(%cmx_sin : memref<1x1x1x256xf16, [@CMX_NN, 0]>)
                    -> memref<1x1x1x256xf16, [@CMX_NN, 0]>

    %cmx_output = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_RoPE
                    inputs(%0 as %arg4: memref<1x1x1x256xf16, [@CMX_NN, 0]>,
                           %1 as %arg5: memref<1x1x1x256xf16, [@CMX_NN, 0]>,
                           %2 as %arg6: memref<1x1x1x256xf16, [@CMX_NN, 0]>)
                    outputs(%cmx_output as %arg7: memref<1x1x1x256xf16, [@CMX_NN, 0]>) on tile 0
                    -> memref<1x1x1x256xf16, [@CMX_NN, 0]> {
        VPUIP.SW.Kernel.run {attrs = [1]}(%arg4, %arg5, %arg6, %arg7)
            : memref<1x1x1x256xf16, [@CMX_NN, 0]>,
              memref<1x1x1x256xf16, [@CMX_NN, 0]>,
              memref<1x1x1x256xf16, [@CMX_NN, 0]>,
              memref<1x1x1x256xf16, [@CMX_NN, 0]>
    }

    // Copy output CMX -> DDR
    %3 = VPUIP.Copy inputs(%results : memref<1x1x1x256xf16, [@CMX_NN, 0]>)
                    outputs(%arg3 : memref<1x1x1x256xf16>)
                    -> memref<1x1x1x256xf16>
    return %3 : memref<1x1x1x256xf16>

    // CHECK: [[INPUT_CMX:%.+]] = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[INPUT_COPY:%.+]] = VPUIP.Copy inputs([[INPUT]] : memref<1x1x1x256xf16>)
    // CHECK-SAME:   outputs([[INPUT_CMX]] : memref<1x1x1x256xf16, [@CMX_NN, 0]>) -> memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[COS_CMX:%.+]] = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[COS_COPY:%.+]] = VPUIP.Copy inputs([[COS]] : memref<1x1x1x256xf16>)
    // CHECK-SAME:   outputs([[COS_CMX]] : memref<1x1x1x256xf16, [@CMX_NN, 0]>) -> memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[SIN_CMX:%.+]] = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[SIN_COPY:%.+]] = VPUIP.Copy inputs([[SIN]] : memref<1x1x1x256xf16>)
    // CHECK-SAME:   outputs([[SIN_CMX]] : memref<1x1x1x256xf16, [@CMX_NN, 0]>) -> memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[OUTPUT_CMX:%.+]] = memref.alloc() : memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[RESULTS:%.+]] = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_RoPE
    // CHECK-SAME:   inputs([[INPUT_COPY]] as {{[^:]+}}: memref<1x1x1x256xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:          [[COS_COPY]] as {{[^:]+}}: memref<1x1x1x256xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:          [[SIN_COPY]] as {{[^:]+}}: memref<1x1x1x256xf16, [@CMX_NN, 0]>)
    // CHECK-SAME:   outputs([[OUTPUT_CMX]] as {{[^:]+}}: memref<1x1x1x256xf16, [@CMX_NN, 0]>) on tile 0
    // CHECK-SAME:   -> memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK:     VPUIP.SW.Kernel.run {attrs = [1]}
    // CHECK-SAME:   : memref<1x1x1x256xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:     memref<1x1x1x256xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:     memref<1x1x1x256xf16, [@CMX_NN, 0]>,
    // CHECK-SAME:     memref<1x1x1x256xf16, [@CMX_NN, 0]>
    // CHECK: [[OUT_COPY:%.+]] = VPUIP.Copy inputs([[RESULTS]] : memref<1x1x1x256xf16, [@CMX_NN, 0]>)
    // CHECK-SAME:   outputs([[OUTPUT]] : memref<1x1x1x256xf16>) -> memref<1x1x1x256xf16>
    // CHECK: return [[OUT_COPY]] : memref<1x1x1x256xf16>
}

// -----

// Test multi-shave tiling of a 2-bit (ui2) MemPermute with SEGMENTED distributed buffers on 3 clusters.
// Input  1x80x17920x1xui2 is segmented on dim 2 (H=17920); output 1x17920x80x1xui2 is segmented on dim 1.
// The pass must split the single-shave kernel into 2 sub-kernels (tiles 0 and 1), each handling half
// of the H dimension (8964 + 8956 rows, aligned to cluster and 4-element boundaries).

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

config.Resources 3 of @NCE at 1.700000e+03 MHz {
    config.ExecutorResource 1 of @DPU
}

module @VPU.SW {
    func.func nested @builtin_MemPermute(memref<*xui2, @CMX_NN>, memref<*xui2, @CMX_NN>) attributes {VPU.kernel_code = "reorder.cpp", VPU.kernel_entry = "reorder"}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileMemPermute2BitSubByte
// CHECK-SAME:    ([[INPUT:%.+]]: memref<1x80x17920x1xui2>)
func.func @TileMemPermute2BitSubByte(%arg0: memref<1x80x17920x1xui2>) -> memref<1x17920x80x1xui2> {
    %0 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x80x17920x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 4, 1], uniform_distributed_segments,
        compute_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
        compute_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]],
        memory_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
        memory_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]]}>
    %1 = VPUIP.Copy
            inputs(%arg0 : memref<1x80x17920x1xui2>)
            outputs(%0 : !VPUIP.DistributedBuffer<1x80x17920x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 4, 1], uniform_distributed_segments,
                compute_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
                compute_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]],
                memory_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
                memory_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]]}>)
            -> !VPUIP.DistributedBuffer<1x80x17920x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 4, 1], uniform_distributed_segments,
                compute_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
                compute_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]],
                memory_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
                memory_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]]}>
    %2 = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x17920x80x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 4, 1, 1], uniform_distributed_segments,
        compute_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
        compute_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]],
        memory_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
        memory_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]]}>
    %3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_MemPermute
                inputs(%1 as %arg1: !VPUIP.DistributedBuffer<1x80x17920x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 4, 1], uniform_distributed_segments,
                    compute_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
                    compute_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]],
                    memory_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
                    memory_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]]}>)
                outputs(%2 as %arg2: !VPUIP.DistributedBuffer<1x17920x80x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 4, 1, 1], uniform_distributed_segments,
                    compute_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
                    compute_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]],
                    memory_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
                    memory_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]]}>)
                on tile 0
                -> !VPUIP.DistributedBuffer<1x17920x80x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 4, 1, 1], uniform_distributed_segments,
                    compute_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
                    compute_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]],
                    memory_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
                    memory_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]]}>  {
        VPUIP.SW.Kernel.run {attrs = [[0, 2, 1, 3]]}(%arg1, %arg2)
            : !VPUIP.DistributedBuffer<1x80x17920x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 4, 1], uniform_distributed_segments,
                compute_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
                compute_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]],
                memory_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
                memory_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]]}>,
              !VPUIP.DistributedBuffer<1x17920x80x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 4, 1, 1], uniform_distributed_segments,
                compute_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
                compute_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]],
                memory_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
                memory_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]]}>
    }
    %4 = memref.alloc() : memref<1x17920x80x1xui2>
    %5 = VPUIP.Copy
            inputs(%3 : !VPUIP.DistributedBuffer<1x17920x80x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 4, 1, 1], uniform_distributed_segments,
                compute_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
                compute_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]],
                memory_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
                memory_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]]}>)
            outputs(%4 : memref<1x17920x80x1xui2>)
            -> memref<1x17920x80x1xui2>
    return %5 : memref<1x17920x80x1xui2>

    // CHECK:    [[IN_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x80x17920x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 3, 1], num_clusters = 3 : i64, alignment = [1, 1, 4, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:        compute_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
    // CHECK-SAME{LITERAL}:        compute_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]],
    // CHECK-SAME{LITERAL}:        memory_shapes = [[1, 80, 5976, 1], [1, 80, 5972, 1], [1, 80, 5972, 1]],
    // CHECK-SAME{LITERAL}:        memory_offsets = [[0, 0, 0, 0], [0, 0, 5976, 0], [0, 0, 11948, 0]]}>
    // CHECK:    [[IN_COPY:%.+]] = VPUIP.Copy inputs([[INPUT]] : memref<1x80x17920x1xui2>)
    // CHECK-SAME:   outputs([[IN_CMX]]
    // CHECK:    [[IN_TILE1:%.+]] = VPUIP.SubView [[IN_COPY]] [0, 0, 8964, 0] [1, 80, 8956, 1]
    // CHECK:    [[IN_TILE0:%.+]] = VPUIP.SubView [[IN_COPY]] [0, 0, 0, 0] [1, 80, 8964, 1]
    // CHECK:    [[OUT_CMX:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x17920x80x1xui2, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 3, 1, 1], num_clusters = 3 : i64, alignment = [1, 4, 1, 1], uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:        compute_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
    // CHECK-SAME{LITERAL}:        compute_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]],
    // CHECK-SAME{LITERAL}:        memory_shapes = [[1, 5976, 80, 1], [1, 5972, 80, 1], [1, 5972, 80, 1]],
    // CHECK-SAME{LITERAL}:        memory_offsets = [[0, 0, 0, 0], [0, 5976, 0, 0], [0, 11948, 0, 0]]}>
    // CHECK:    [[OUT_TILE1:%.+]] = VPUIP.SubView [[OUT_CMX]] [0, 8964, 0, 0] [1, 8956, 80, 1]
    // CHECK:    [[OUT_TILE0:%.+]] = VPUIP.SubView [[OUT_CMX]] [0, 0, 0, 0] [1, 8964, 80, 1]
    // CHECK:    [[PERM:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_MemPermute
    // CHECK:                   inputs([[IN_TILE0]] as [[IN_ARG0:[^:]+]]:
    // CHECK:                          [[IN_TILE1]] as [[IN_ARG1:[^:]+]]:
    // CHECK:                   outputs([[OUT_TILE0]] as [[OUT_ARG0:[^:]+]]:
    // CHECK:                           [[OUT_TILE1]] as [[OUT_ARG1:[^:]+]]:
    // CHECK{LITERAL}:              VPUIP.SW.Kernel.run {attrs = [[0, 2, 1, 3]]}
    // CHECK-SAME:                  ([[IN_ARG0]], [[OUT_ARG0]])
    // CHECK{LITERAL}:              VPUIP.SW.Kernel.run {attrs = [[0, 2, 1, 3]]}
    // CHECK-SAME:                  ([[IN_ARG1]], [[OUT_ARG1]])
    // CHECK:    [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[PERM]]#0, [[PERM]]#1
    // CHECK-SAME:                 outputs([[OUT_CMX]]
    // CHECK:    [[OUT_DDR:%.+]] = memref.alloc() : memref<1x17920x80x1xui2>
    // CHECK:    [[OUT_COPY:%.+]] = VPUIP.Copy inputs([[CONCAT]]
    // CHECK-SAME:                   outputs([[OUT_DDR]]
    // CHECK:    return [[OUT_COPY]] : memref<1x17920x80x1xui2>

}

// -----

// Custom kernel (no uses_dma, no uses_dpu) - not in SW_KERNELS_SUPPORTING_TILING list.
// Pass should NOT tile it; op is returned unchanged.

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module @VPU.SW {
    func.func nested @builtin_dummy_kernel(memref<*xf16>, memref<*xf16>)
        attributes {VPU.kernel_code = "dummy_kernel.cpp", VPU.kernel_entry = "dummy_kernel",
                    VPU.kernel_name = "dummy_kernel", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @ExternalKernelNoFlags
func.func @ExternalKernelNoFlags(%arg0: memref<1x4x8x8xf16>) -> memref<1x4x8x8xf16> {
    %alloc = memref.alloc() : memref<1x4x8x8xf16>
    %r = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>}
        @VPU.SW::@builtin_dummy_kernel
        inputs(%arg0 as %a: memref<1x4x8x8xf16>)
        outputs(%alloc as %b: memref<1x4x8x8xf16>) on tile 0 -> memref<1x4x8x8xf16> {
        VPUIP.SW.Kernel.run(%a, %b) : memref<1x4x8x8xf16>, memref<1x4x8x8xf16>
    }
    return %r : memref<1x4x8x8xf16>
    // CHECK:       [[ALLOC:%.*]] = memref.alloc() : memref<1x4x8x8xf16>
    // CHECK:       [[RES:%.*]] = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>}
    // CHECK-SAME:      @VPU.SW::@builtin_dummy_kernel
    // CHECK-NOT:   uses_dma
    // CHECK-NOT:   uses_dpu
    // CHECK:           VPUIP.SW.Kernel.run
    // CHECK:       return [[RES]]
}

// -----

// Custom kernel with uses_dpu only - pass should NOT tile it (not IoDma, not in tiling list).
#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

module @VPU.SW {
    func.func nested @builtin_dummy_kernel(memref<*xf16>, memref<*xf16>)
        attributes {VPU.kernel_code = "dummy_kernel.cpp", VPU.kernel_entry = "dummy_kernel",
                    VPU.kernel_name = "dummy_kernel", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @ExternalKernelUsesDpuOnly
func.func @ExternalKernelUsesDpuOnly(%arg0: memref<1x4x8x8xf16>) -> memref<1x4x8x8xf16> {
    %alloc = memref.alloc() : memref<1x4x8x8xf16>
    %r = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>, uses_dpu}
        @VPU.SW::@builtin_dummy_kernel
        inputs(%arg0 as %a: memref<1x4x8x8xf16>)
        outputs(%alloc as %b: memref<1x4x8x8xf16>) on tile 0 -> memref<1x4x8x8xf16> {
        VPUIP.SW.Kernel.run(%a, %b) : memref<1x4x8x8xf16>, memref<1x4x8x8xf16>
    }
    return %r : memref<1x4x8x8xf16>
    // CHECK:       [[ALLOC:%.*]] = memref.alloc() : memref<1x4x8x8xf16>
    // CHECK:       [[RES:%.*]] = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>, uses_dpu}
    // CHECK-SAME:      @VPU.SW::@builtin_dummy_kernel
    // CHECK-NOT:   uses_dma
    // CHECK:           VPUIP.SW.Kernel.run
    // CHECK:       return [[RES]]
}

// -----

// Custom kernel with uses_dma and encoded num_shaves=1 in attrs: (1<<32)|1 = 4294967297.
// IoDma path: numShaves == 1 → returns failure, op is unchanged.

module @VPU.SW {
    func.func nested @builtin_dummy_kernel(memref<*xf16>, memref<*xf16>)
        attributes {VPU.kernel_code = "dummy_kernel.cpp", VPU.kernel_entry = "dummy_kernel",
                    VPU.kernel_name = "dummy_kernel", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @ExternalKernelUsesDmaNumShaves1
func.func @ExternalKernelUsesDmaNumShaves1(%arg0: memref<1x4x8x8xf16>) -> memref<1x4x8x8xf16> {
    %alloc = memref.alloc() : memref<1x4x8x8xf16>
    %r = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>, uses_dma}
        @VPU.SW::@builtin_dummy_kernel
        inputs(%arg0 as %a: memref<1x4x8x8xf16>)
        outputs(%alloc as %b: memref<1x4x8x8xf16>) on tile 0 -> memref<1x4x8x8xf16> {
        VPUIP.SW.Kernel.run {attrs = [4294967297]}(%a, %b) : memref<1x4x8x8xf16>, memref<1x4x8x8xf16>
    }
    return %r : memref<1x4x8x8xf16>
    // CHECK:       [[ALLOC:%.*]] = memref.alloc() : memref<1x4x8x8xf16>
    // CHECK:       [[RES:%.*]] = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>, uses_dma}
    // CHECK-SAME:      @VPU.SW::@builtin_dummy_kernel
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [4294967297]}
    // CHECK:       return [[RES]]
}

// -----

// RepeatedExternalKernel with uses_dma, num_shaves=2, num_tiles=2.
// attrs = (2<<32)|2 = 8589934594.
// IoDma path: numShaves=2 -> duplicate inputs+outputs twice, create 2 SW.Kernel.run bodies.

module @VPU.SW {
    func.func nested @builtin_RepeatedExternalKernel(memref<*xf16>, memref<*xf16>, i64)
        attributes {VPU.kernel_code = "dummy_kernel.cpp", VPU.kernel_entry = "dummy_kernel",
                    VPU.kernel_name = "dummy_kernel", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @RepeatedExternalKernelUsesDmaNumShaves2
func.func @RepeatedExternalKernelUsesDmaNumShaves2(%arg0: memref<1x4x8x8xf16>) -> memref<1x4x8x8xf16> {
    %alloc = memref.alloc() : memref<1x4x8x8xf16>
    %r = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>, uses_dma}
        @VPU.SW::@builtin_RepeatedExternalKernel
        inputs(%arg0 as %a: memref<1x4x8x8xf16>)
        outputs(%alloc as %b: memref<1x4x8x8xf16>) on tile 0 -> memref<1x4x8x8xf16> {
        VPUIP.SW.Kernel.run {attrs = [8589934594]}(%a, %b) : memref<1x4x8x8xf16>, memref<1x4x8x8xf16>
    }
    return %r : memref<1x4x8x8xf16>
    // CHECK:       [[ALLOC:%.*]] = memref.alloc() : memref<1x4x8x8xf16>
    // CHECK:       [[RES:%.*]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>, uses_dma}
    // CHECK-SAME:      @VPU.SW::@builtin_RepeatedExternalKernel
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [8589934594]}
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [8589934594]}
    // CHECK:       return [[RES]]#0
}

// -----

// RepeatedExternalKernel with uses_dma, num_shaves=3.
// attrs = (3<<32)|2 = 12884901890.
// IoDma path: numShaves=3 -> 3 SW.Kernel.run bodies created.

module @VPU.SW {
    func.func nested @builtin_RepeatedExternalKernel(memref<*xf16>, memref<*xf16>, i64)
        attributes {VPU.kernel_code = "dummy_kernel.cpp", VPU.kernel_entry = "dummy_kernel",
                    VPU.kernel_name = "dummy_kernel", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @RepeatedExternalKernelUsesDmaNumShaves3
func.func @RepeatedExternalKernelUsesDmaNumShaves3(%arg0: memref<1x4x8x8xf16>) -> memref<1x4x8x8xf16> {
    %alloc = memref.alloc() : memref<1x4x8x8xf16>
    %r = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>, uses_dma}
        @VPU.SW::@builtin_RepeatedExternalKernel
        inputs(%arg0 as %a: memref<1x4x8x8xf16>)
        outputs(%alloc as %b: memref<1x4x8x8xf16>) on tile 0 -> memref<1x4x8x8xf16> {
        VPUIP.SW.Kernel.run {attrs = [12884901890]}(%a, %b) : memref<1x4x8x8xf16>, memref<1x4x8x8xf16>
    }
    return %r : memref<1x4x8x8xf16>
    // CHECK:       [[ALLOC:%.*]] = memref.alloc() : memref<1x4x8x8xf16>
    // CHECK:       [[RES:%.*]]:3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 3, 0, 0>, uses_dma}
    // CHECK-SAME:      @VPU.SW::@builtin_RepeatedExternalKernel
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [12884901890]}
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [12884901890]}
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [12884901890]}
    // CHECK:       return [[RES]]#0
}

// -----

// RepeatedExternalKernel with uses_dma, 2 real outputs, num_shaves=2.
// Each run body gets the full set of outputs from one copy.
// resultSegmentSizes grows from 2 to 4; return slice covers first 2 results.

module @VPU.SW {
    func.func nested @builtin_RepeatedExternalKernel(memref<*xf16>, memref<*xf16>, memref<*xf16>, i64)
        attributes {VPU.kernel_code = "dummy_kernel.cpp", VPU.kernel_entry = "dummy_kernel",
                    VPU.kernel_name = "dummy_kernel", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @RepeatedExternalKernelUsesDmaMultiOutput
func.func @RepeatedExternalKernelUsesDmaMultiOutput(%arg0: memref<1x4x8x8xf16>) -> (memref<1x4x8x8xf16>, memref<1x4x8x8xf16>) {
    %alloc0 = memref.alloc() : memref<1x4x8x8xf16>
    %alloc1 = memref.alloc() : memref<1x4x8x8xf16>
    %r:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>, uses_dma}
        @VPU.SW::@builtin_RepeatedExternalKernel
        inputs(%arg0 as %a: memref<1x4x8x8xf16>)
        outputs(%alloc0 as %b: memref<1x4x8x8xf16>, %alloc1 as %c: memref<1x4x8x8xf16>)
        on tile 0 -> (memref<1x4x8x8xf16>, memref<1x4x8x8xf16>) {
        VPUIP.SW.Kernel.run {attrs = [8589934594]}(%a, %b, %c) : memref<1x4x8x8xf16>, memref<1x4x8x8xf16>, memref<1x4x8x8xf16>
    }
    return %r#0, %r#1 : memref<1x4x8x8xf16>, memref<1x4x8x8xf16>
    // CHECK:       [[ALLOC0:%.*]] = memref.alloc() : memref<1x4x8x8xf16>
    // CHECK:       [[ALLOC1:%.*]] = memref.alloc() : memref<1x4x8x8xf16>
    // CHECK:       [[RES:%.*]]:4 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 4, 0, 0>, uses_dma}
    // CHECK-SAME:      @VPU.SW::@builtin_RepeatedExternalKernel
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [8589934594]}
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [8589934594]}
    // CHECK:       return [[RES]]#0, [[RES]]#1
}

// -----

// RepeatedExternalKernel with uses_dma and a CMX scratch buffer (DistributedBuffer).
// Scratch appears in both inputs and outputs. IoDma path duplicates everything:
// each run body gets its own copy of (real_input, scratch_input, real_output, scratch_output).

#C = affine_map<(d0) -> (d0)>

module @VPU.SW {
    func.func nested @builtin_RepeatedExternalKernel(memref<*xf16>, memref<*xui8>, memref<*xf16>, memref<*xui8>, i64)
        attributes {VPU.kernel_code = "dummy_kernel.cpp", VPU.kernel_entry = "dummy_kernel",
                    VPU.kernel_name = "dummy_kernel", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @RepeatedExternalKernelUsesDmaWithCmxScratch
func.func @RepeatedExternalKernelUsesDmaWithCmxScratch(%arg0: memref<1x4x8x8xf16>) -> memref<1x4x8x8xf16> {
    %scratch = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<64xui8, #C, @CMX_NN, {mode = "DUPLICATED", num_clusters = 2 : i64}>
    %alloc = memref.alloc() : memref<1x4x8x8xf16>
    %r:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>, uses_dma}
        @VPU.SW::@builtin_RepeatedExternalKernel
        inputs(%arg0 as %a: memref<1x4x8x8xf16>,
               %scratch as %b: !VPUIP.DistributedBuffer<64xui8, #C, @CMX_NN, {mode = "DUPLICATED", num_clusters = 2 : i64}>)
        outputs(%alloc as %c: memref<1x4x8x8xf16>,
                %scratch as %d: !VPUIP.DistributedBuffer<64xui8, #C, @CMX_NN, {mode = "DUPLICATED", num_clusters = 2 : i64}>)
        on tile 0 -> (memref<1x4x8x8xf16>, !VPUIP.DistributedBuffer<64xui8, #C, @CMX_NN, {mode = "DUPLICATED", num_clusters = 2 : i64}>) {
        VPUIP.SW.Kernel.run {attrs = [8589934594]}(%a, %b, %c, %d) :
            memref<1x4x8x8xf16>, !VPUIP.DistributedBuffer<64xui8, #C, @CMX_NN, {mode = "DUPLICATED", num_clusters = 2 : i64}>,
            memref<1x4x8x8xf16>, !VPUIP.DistributedBuffer<64xui8, #C, @CMX_NN, {mode = "DUPLICATED", num_clusters = 2 : i64}>
    }
    return %r#0 : memref<1x4x8x8xf16>
    // CHECK:       [[SCRATCH:%.*]] = VPURT.AllocDistributed
    // CHECK-SAME:      !VPUIP.DistributedBuffer<64xui8, #C, @CMX_NN, {mode = "DUPLICATED", num_clusters = 2 : i64}>
    // CHECK:       [[ALLOC:%.*]] = memref.alloc() : memref<1x4x8x8xf16>
    // CHECK:       [[RES:%.*]]:4 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 4, 0, 0>, uses_dma}
    // CHECK-SAME:      @VPU.SW::@builtin_RepeatedExternalKernel
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [8589934594]}
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [8589934594]}
    // CHECK:       return [[RES]]#0
}

// -----

// RepeatedExternalKernel already tiled (2 SwKernelRun bodies).
// Pass detects >1 run -> early exit, op unchanged (uses_dma preserved).

module @VPU.SW {
    func.func nested @builtin_RepeatedExternalKernel(memref<*xf16>, memref<*xf16>, i64)
        attributes {VPU.kernel_code = "dummy_kernel.cpp", VPU.kernel_entry = "dummy_kernel",
                    VPU.kernel_name = "dummy_kernel", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @RepeatedExternalKernelAlreadyTiled
func.func @RepeatedExternalKernelAlreadyTiled(%arg0: memref<1x4x8x8xf16>) -> memref<1x4x8x8xf16> {
    %alloc = memref.alloc() : memref<1x4x8x8xf16>
    %r:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>, uses_dma}
        @VPU.SW::@builtin_RepeatedExternalKernel
        inputs(%arg0 as %a0: memref<1x4x8x8xf16>, %arg0 as %a1: memref<1x4x8x8xf16>)
        outputs(%alloc as %b0: memref<1x4x8x8xf16>, %alloc as %b1: memref<1x4x8x8xf16>)
        on tile 0 -> (memref<1x4x8x8xf16>, memref<1x4x8x8xf16>) {
        VPUIP.SW.Kernel.run {attrs = [8589934594]}(%a0, %b0) : memref<1x4x8x8xf16>, memref<1x4x8x8xf16>
        VPUIP.SW.Kernel.run {attrs = [8589934594]}(%a1, %b1) : memref<1x4x8x8xf16>, memref<1x4x8x8xf16>
    }
    return %r#0 : memref<1x4x8x8xf16>
    // CHECK:       [[ALLOC:%.*]] = memref.alloc() : memref<1x4x8x8xf16>
    // CHECK:       [[RES:%.*]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>, uses_dma}
    // CHECK-SAME:      @VPU.SW::@builtin_RepeatedExternalKernel
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [8589934594]}
    // CHECK:           VPUIP.SW.Kernel.run {attrs = [8589934594]}
    // CHECK:       return [[RES]]#0
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!DistType = !VPUIP.DistributedBuffer<1x1x1x1324212xui8, #NCHW, @CMX_NN,
    {mode = "DUPLICATED", num_clusters = 3 : i64, uniform_distributed_segments,
     compute_shapes = [[1, 1, 1, 1324212], [1, 1, 1, 1324212], [1, 1, 1, 1324212]],
     compute_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
     memory_shapes = [[1, 1, 1, 1324212], [1, 1, 1, 1324212], [1, 1, 1, 1324212]],
     memory_offsets = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]}>

module @VPU.SW {
    func.func nested @builtin_AttentionDMA(memref<*xf16>, memref<*xf16>, memref<*xsi32>, memref<*xf16>, memref<*xsi32>, memref<*xf16>, memref<*xui8, @CMX_NN>, memref<*xf16>, memref<*xui8, @CMX_NN>, none, i64, i64)
        attributes {VPU.kernel_code = "attention_dma.cpp", VPU.kernel_entry = "attention_dma", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}
    func.func nested @cache_prefetch() attributes {VPU.task_type = @CACHE_PREFETCH}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @DynamicTileAttentionDmaWithNoDynamicShapeResult
func.func @DynamicTileAttentionDmaWithNoDynamicShapeResult(
        %inQ: memref<1x6x64x64xf16>, %inK: memref<1x6x256x64xf16>, %inV: memref<1x6x64x256xf16>,
        %arg: memref<1x1x1x1xf16>, %shape0: memref<4xsi32>, %shape1: memref<4xsi32>, %out: memref<1x6x64x64xf16>)
        -> memref<1x6x64x64xf16>
{
    %aux_buf = VPURT.AllocDistributed -> !DistType
    %alloc = memref.alloc() : memref<1x6x64x64xf16>
    %sw_res:2 = VPUIP.SW.Kernel
        {dynamicInputShapesMap = array<i32: -1, 0, 1, -1, -1>, dynamicOutputShapesMap = array<i32: -1, -1>, resultSegmentSizes = array<i32: 2, 0, 0>}
        @VPU.SW::@builtin_AttentionDMA
        inputs(%inQ as %q: memref<1x6x64x64xf16>, %inK as %k: memref<1x6x256x64xf16>,
               %inV as %v: memref<1x6x64x256xf16>,
               %arg as %arg0: memref<1x1x1x1xf16>,
               %aux_buf as %in_buf: !DistType)
        dynamicInputShapes(%shape0: memref<4xsi32>, %shape1: memref<4xsi32>)
        outputs(%alloc as %sw_out: memref<1x6x64x64xf16>,
                %aux_buf as %out_buf: !DistType)
        on tile 0 -> (memref<1x6x64x64xf16>, !DistType)
    {
        VPUIP.SW.Kernel.run {attrs = [[-9223372036854775808, 2199], -4071839003328905216, 8589934595]}
            (%q, %k, %v, %arg0, %in_buf, %sw_out, %out_buf)
            : memref<1x6x64x64xf16>, memref<1x6x256x64xf16>, memref<1x6x64x256xf16>, memref<1x1x1x1xf16>,
              !DistType, memref<1x6x64x64xf16>, !DistType
    }
    %res = VPUIP.Copy inputs(%sw_res#0: memref<1x6x64x64xf16>) outputs(%out: memref<1x6x64x64xf16>) -> memref<1x6x64x64xf16>
    return %res : memref<1x6x64x64xf16>

    // CHECK: [[SW_RES:%.+]]:4 = VPUIP.SW.Kernel
    // CHECK-SAME: {dynamicInputShapesMap = array<i32: -1, 0, 1, -1, -1>, dynamicOutputShapesMap = array<i32: -1, -1>, resultSegmentSizes = array<i32: 4, 0, 0>}
    // CHECK-SAME: @VPU.SW::@builtin_AttentionDMA
    // CHECK-SAME: dynamicInputShapes({{%.+}}: memref<4xsi32>, {{%.+}}: memref<4xsi32>)
    // CHECK-NEXT: VPUIP.SW.Kernel.run
    // CHECK-NEXT: VPUIP.SW.Kernel.run

    // CHECK: [[RES:%.+]] = VPUIP.Copy inputs([[SW_RES]]#0
    // CHECK: return [[RES]]
}

// -----

// OneHot with rank_expanded=true, axis=1 (depth dim).
// Input is 4D: 1x1x8x1xsi32, output is 1x5x8x1xf16.
// We tile along H (dim 2) into 2 tiles of 1x1x4x1.
// actualAxis = nDims - axis = 4 - 1 = 3 (passed to kernel).

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

!OneHotDistIn = !VPUIP.DistributedBuffer<
    1x1x8x1xsi32, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 4, 1],
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 1, 2, 1], [1, 1, 2, 1], [1, 1, 2, 1], [1, 1, 2, 1]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 6, 0]],
    memory_shapes = [[1, 1, 2, 1], [1, 1, 2, 1], [1, 1, 2, 1], [1, 1, 2, 1]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 6, 0]]
}>

!OneHotDistOut = !VPUIP.DistributedBuffer<
    1x5x8x1xf16, #NCHW, @CMX_NN, {
    mode = "SEGMENTED",
    num_tiles = [1, 1, 4, 1],
    num_clusters = 4 : i64,
    uniform_distributed_segments,
    compute_shapes = [[1, 5, 2, 1], [1, 5, 2, 1], [1, 5, 2, 1], [1, 5, 2, 1]],
    compute_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 6, 0]],
    memory_shapes = [[1, 5, 2, 1], [1, 5, 2, 1], [1, 5, 2, 1], [1, 5, 2, 1]],
    memory_offsets = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 4, 0], [0, 0, 6, 0]]
}>

module @VPU.SW {
  func.func nested @builtin_OneHot(memref<*xsi32, @CMX_NN>, memref<*xf16, @CMX_NN>, i64, i64, f64, f64, i64) attributes {VPU.kernel_code = "onehot.cpp", VPU.kernel_entry = "onehot", VPU.kernel_name = "onehot", VPU.task_type = @COMPUTE}
  func.func private @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// CHECK-LABEL: @TileOneHot
// CHECK-SAME:     [[INPUT_0:%.+]]: memref<1x1x8x1xsi32>,
// CHECK-SAME:     [[INPUT_1:%.+]]: memref<1x5x8x1xf16>
func.func @TileOneHot(%arg0: memref<1x1x8x1xsi32>, %arg1: memref<1x5x8x1xf16>) -> memref<1x5x8x1xf16> {
    %0 = VPURT.AllocDistributed -> !OneHotDistIn
    %1 = VPUIP.Copy
        inputs(%arg0 : memref<1x1x8x1xsi32>)
        outputs(%0 : !OneHotDistIn) -> !OneHotDistIn
    %2 = VPURT.AllocDistributed -> !OneHotDistOut
    %3 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_OneHot
                inputs(%1 as %arg2: !OneHotDistIn)
                outputs(%2 as %arg3: !OneHotDistOut) on tile 0
                -> !OneHotDistOut{
        VPUIP.SW.Kernel.run {attrs = [3, 5, 1.000000e+00, 0.000000e+00, 0]}(%arg2, %arg3) : !OneHotDistIn, !OneHotDistOut
      }

    %alloc = memref.alloc() : memref<1x5x8x1xf16>
    %4 = VPUIP.Copy
        inputs(%3 : !OneHotDistOut)
        outputs(%alloc : memref<1x5x8x1xf16>) -> memref<1x5x8x1xf16>
    %5 = VPUIP.Copy inputs(%4 : memref<1x5x8x1xf16>) outputs(%arg1 : memref<1x5x8x1xf16>) -> memref<1x5x8x1xf16>
    return %5 : memref<1x5x8x1xf16>

    // CHECK:    [[SUBVIEW_IN_0:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 0, 4, 0] [1, 1, 4, 1]
    // CHECK:    [[INPUT_CMX_0:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x4x1xsi32, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]]}>
    // CHECK:    [[IN_COPY_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:                    inputs([[SUBVIEW_IN_0]] : memref<1x1x4x1xsi32, {order = #NCHW, strides = [8, 8, 1, 1]}>)
    // CHECK-SAME:                    outputs([[INPUT_CMX_0]]

    // CHECK:    [[SUBVIEW_IN_1:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 0, 0, 0] [1, 1, 4, 1]
    // CHECK:    [[INPUT_CMX_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x1x4x1xsi32, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]]}>
    // CHECK:    [[IN_COPY_1:%.+]] = VPUIP.Copy
    // CHECK-SAME:                    inputs([[SUBVIEW_IN_1]] : memref<1x1x4x1xsi32, {order = #NCHW, strides = [8, 8, 1, 1]}>)
    // CHECK-SAME:                    outputs([[INPUT_CMX_1]]

    // CHECK:    [[OUTPUT_CMX_0:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x5x4x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]]}>
    // CHECK:    [[OUTPUT_CMX_1:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x5x4x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]]}>

    // CHECK:    [[ONEHOT:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_OneHot
    // CHECK-SAME:                   inputs([[IN_COPY_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1x4x1xsi32,
    // CHECK-SAME:                   [[IN_COPY_0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x1x4x1xsi32,
    // CHECK-SAME:                   outputs([[OUTPUT_CMX_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x5x4x1xf16,
    // CHECK-SAME:                   [[OUTPUT_CMX_0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x5x4x1xf16,
    // CHECK-SAME:                   -> (!VPUIP.DistributedBuffer<1x5x4x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1]],
    // CHECK-SAME{LITERAL}:           compute_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]],
    // CHECK-SAME{LITERAL}:           memory_shapes = [[1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1]],
    // CHECK-SAME{LITERAL}:           memory_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]]}>,
    // CHECK-SAME:                  !VPUIP.DistributedBuffer<1x5x4x1xf16, #NCHW, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 1, 4, 1], num_clusters = 4 : i64, uniform_distributed_segments,
    // CHECK-SAME{LITERAL}:           compute_shapes = [[1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1]], compute_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]], memory_shapes = [[1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1], [1, 5, 1, 1]], memory_offsets = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 3, 0]]}>){
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [3, 5, 1.000000e+00, 0.000000e+00, 0]}({{[^:]+}}, {{[^:]+}})
    // CHECK:                          VPUIP.SW.Kernel.run {attrs = [3, 5, 1.000000e+00, 0.000000e+00, 0]}({{[^:]+}}, {{[^:]+}})
    // CHECK:    }

    // CHECK:    [[OUTPUT_DDR:%.+]] = memref.alloc() : memref<1x5x8x1xf16>
    // CHECK:    [[RESULT_COPY_0:%.+]] = VPUIP.Copy
    // CHECK-SAME:                    inputs([[ONEHOT]]#0 : !VPUIP.DistributedBuffer<1x5x4x1xf16,
    // CHECK:    [[RESULT_COPY_1:%.+]] = VPUIP.Copy
    // CHECK-SAME:                    inputs([[ONEHOT]]#1 : !VPUIP.DistributedBuffer<1x5x4x1xf16,

    // CHECK:    [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[RESULT_COPY_0]], [[RESULT_COPY_1]]
    // CHECK-SAME:                outputs([[OUTPUT_DDR]]
    // CHECK:    [[RESULT:%.+]] = VPUIP.Copy inputs([[CONCAT]]
    // CHECK-SAME:                               outputs([[INPUT_1]] : memref<1x5x8x1xf16>) -> memref<1x5x8x1xf16>

    // CHECK: return [[RESULT]] : memref<1x5x8x1xf16>
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Multiply(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_mul.cpp", VPU.kernel_entry = "eltwise_mul", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x384x11x11xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                compute_shapes = [[1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11]],
                compute_offsets = [[0, 0, 0, 0], [0, 64, 0, 0], [0, 128, 0, 0], [0, 192, 0, 0], [0, 256, 0, 0], [0, 320, 0, 0]],
                memory_shapes = [[1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11]],
                memory_offsets = [[0, 0, 0, 0], [0, 64, 0, 0], [0, 128, 0, 0], [0, 192, 0, 0], [0, 256, 0, 0], [0, 320, 0, 0]]}>

!Distributed1 = !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                compute_shapes = [[1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11]],
                compute_offsets = [[0, 0, 0, 0], [0, 64, 0, 0], [0, 128, 0, 0], [0, 192, 0, 0], [0, 256, 0, 0], [0, 320, 0, 0]],
                memory_shapes = [[1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11]],
                memory_offsets = [[0, 0, 0, 0], [0, 64, 0, 0], [0, 128, 0, 0], [0, 192, 0, 0], [0, 256, 0, 0], [0, 320, 0, 0]]}>

// CHECK-LABEL:   @DoNotFuseDimsIntoBroadcastTileDim
// CHECK-SAME:      [[INPUT_0:%.+]]: !VPUIP.DistributedBuffer<1x384x11x11xf16, #NHWC
// CHECK-SAME:      [[INPUT_1:%.+]]: !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC
func.func @DoNotFuseDimsIntoBroadcastTileDim(%input1: !Distributed, %input2: !Distributed1) -> !Distributed {
    %alloc = VPURT.AllocDistributed -> !Distributed
    %mul = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Multiply
        inputs(%input1 as %arg0: !Distributed, %input2 as %arg1: !Distributed1)
        outputs(%alloc as %arg2: !Distributed) on tile 0
        -> !Distributed {
        VPUIP.SW.Kernel.run(%arg0, %arg1, %arg2) : !Distributed, !Distributed1, !Distributed
    }
    return %mul : !Distributed

    // CHECK-NOT:       VPUIP.ShapeCast

    // CHECK:           [[SUBVIEW_IN_1:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 0, 6, 0] [1, 384, 5, 11]
    // CHECK:           [[SUBVIEW_IN_0:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 0, 0, 0] [1, 384, 6, 11]
    // CHECK:           [[BUF:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x384x11x11xf16, #NHWC
    // CHECK:           [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[BUF]] [0, 0, 6, 0] [1, 384, 5, 11]
    // CHECK:           [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[BUF]] [0, 0, 0, 0] [1, 384, 6, 11]

    // The broadcast operand is passed whole to both SHAVE runs, it is never sub-viewed
    // CHECK:           [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_Multiply
    // CHECK-SAME:          inputs([[SUBVIEW_IN_0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x6x11xf16
    // CHECK-SAME:              [[INPUT_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC
    // CHECK-SAME:              [[SUBVIEW_IN_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x5x11xf16
    // CHECK-SAME:              [[INPUT_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC
    // CHECK-SAME:          outputs([[SUBVIEW_OUT_0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x6x11xf16
    // CHECK-SAME:              [[SUBVIEW_OUT_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x5x11xf16

    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x6x11xf16, {order = #NHWC, strides = [46464, 1, 4224, 384]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x6x11xf16, {order = #NHWC, strides = [46464, 1, 4224, 384]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x5x11xf16, {order = #NHWC, strides = [46464, 1, 4224, 384]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x5x11xf16, {order = #NHWC, strides = [46464, 1, 4224, 384]}, @CMX_NN

    // CHECK:           [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[SW_KERNEL]]#0, [[SW_KERNEL]]#1
    // CHECK-SAME:          outputs([[BUF]]
    // CHECK:           return [[CONCAT]]
}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

module @VPU.SW {
    func.func nested @builtin_Add(memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>, memref<*xf16, @CMX_NN>) attributes {VPU.kernel_code = "eltwise_add.cpp", VPU.kernel_entry = "eltwise_add", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

!Distributed = !VPUIP.DistributedBuffer<1x384x11x11xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                compute_shapes = [[1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11]],
                compute_offsets = [[0, 0, 0, 0], [0, 64, 0, 0], [0, 128, 0, 0], [0, 192, 0, 0], [0, 256, 0, 0], [0, 320, 0, 0]],
                memory_shapes = [[1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11], [1, 64, 11, 11]],
                memory_offsets = [[0, 0, 0, 0], [0, 64, 0, 0], [0, 128, 0, 0], [0, 192, 0, 0], [0, 256, 0, 0], [0, 320, 0, 0]]}>

!Distributed1 = !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC, @CMX_NN, {mode = "SEGMENTED", num_tiles = [1, 6, 1, 1], num_clusters = 6 : i64, alignment = [1, 16, 1, 1], uniform_distributed_segments,
                compute_shapes = [[1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11]],
                compute_offsets = [[0, 0, 0, 0], [0, 64, 0, 0], [0, 128, 0, 0], [0, 192, 0, 0], [0, 256, 0, 0], [0, 320, 0, 0]],
                memory_shapes = [[1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11], [1, 64, 1, 11]],
                memory_offsets = [[0, 0, 0, 0], [0, 64, 0, 0], [0, 128, 0, 0], [0, 192, 0, 0], [0, 256, 0, 0], [0, 320, 0, 0]]}>

// CHECK-LABEL:   @DoNotFuseDimsIntoBroadcastTileDimForAdd
// CHECK-SAME:      [[INPUT_0:%.+]]: !VPUIP.DistributedBuffer<1x384x11x11xf16, #NHWC
// CHECK-SAME:      [[INPUT_1:%.+]]: !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC
func.func @DoNotFuseDimsIntoBroadcastTileDimForAdd(%input1: !Distributed, %input2: !Distributed1) -> !Distributed {
    %alloc = VPURT.AllocDistributed -> !Distributed
    %add = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_Add
        inputs(%input1 as %arg0: !Distributed, %input2 as %arg1: !Distributed1)
        outputs(%alloc as %arg2: !Distributed) on tile 0
        -> !Distributed {
        VPUIP.SW.Kernel.run(%arg0, %arg1, %arg2) : !Distributed, !Distributed1, !Distributed
    }
    return %add : !Distributed

    // CHECK-NOT:       VPUIP.ShapeCast

    // CHECK:           [[SUBVIEW_IN_1:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 0, 6, 0] [1, 384, 5, 11]
    // CHECK:           [[SUBVIEW_IN_0:%.+]] = VPUIP.SubView [[INPUT_0]] [0, 0, 0, 0] [1, 384, 6, 11]
    // CHECK:           [[BUF:%.+]] = VPURT.AllocDistributed -> !VPUIP.DistributedBuffer<1x384x11x11xf16, #NHWC
    // CHECK:           [[SUBVIEW_OUT_1:%.+]] = VPUIP.SubView [[BUF]] [0, 0, 6, 0] [1, 384, 5, 11]
    // CHECK:           [[SUBVIEW_OUT_0:%.+]] = VPUIP.SubView [[BUF]] [0, 0, 0, 0] [1, 384, 6, 11]

    // The broadcast operand is passed whole to both SHAVE runs, it is never sub-viewed
    // CHECK:           [[SW_KERNEL:%.+]]:2 = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_Add
    // CHECK-SAME:          inputs([[SUBVIEW_IN_0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x6x11xf16
    // CHECK-SAME:              [[INPUT_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC
    // CHECK-SAME:              [[SUBVIEW_IN_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x5x11xf16
    // CHECK-SAME:              [[INPUT_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC
    // CHECK-SAME:          outputs([[SUBVIEW_OUT_0]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x6x11xf16
    // CHECK-SAME:              [[SUBVIEW_OUT_1]] as {{[^:]+}}: !VPUIP.DistributedBuffer<1x384x5x11xf16

    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x6x11xf16, {order = #NHWC, strides = [46464, 1, 4224, 384]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x6x11xf16, {order = #NHWC, strides = [46464, 1, 4224, 384]}, @CMX_NN
    // CHECK:               VPUIP.SW.Kernel.run
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x5x11xf16, {order = #NHWC, strides = [46464, 1, 4224, 384]}, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x1x11xf16, #NHWC, @CMX_NN
    // CHECK-SAME:              !VPUIP.DistributedBuffer<1x384x5x11xf16, {order = #NHWC, strides = [46464, 1, 4224, 384]}, @CMX_NN

    // CHECK:           [[CONCAT:%.+]] = VPUIP.ConcatView inputs([[SW_KERNEL]]#0, [[SW_KERNEL]]#1
    // CHECK-SAME:          outputs([[BUF]]
    // CHECK:           return [[CONCAT]]
}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

module @VPU.SW {
func.func nested @builtin_ReduceSquare(memref<*xf16, [@CMX_NN, 0]>, memref<*xf16, [@CMX_NN, 0]>, i64, i64, none, f32) attributes {VPU.kernel_code = "reduce_square.cpp", VPU.kernel_entry = "reduce_square", VPU.task_type = @COMPUTE}
func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
}

// The zero padding of the reduce_square axes (attrs[2]) must not be read as a reduced axis:
// tiling the output over W must also tile the input over W.

// CHECK-LABEL: func.func @TileReduceSquareOverW(
// CHECK-SAME:      [[INPUT:%.+]]: memref<1x1x16x16xf16, [@CMX_NN, 0]>,
// CHECK-SAME:      [[OUTPUT:%.+]]: memref<1x1x1x16xf16, [@CMX_NN, 0]>) -> memref<1x1x1x16xf16, [@CMX_NN, 0]> {
func.func @TileReduceSquareOverW(%arg0: memref<1x1x16x16xf16, [@CMX_NN, 0]>, %arg1: memref<1x1x1x16xf16, [@CMX_NN, 0]>) -> memref<1x1x1x16xf16, [@CMX_NN, 0]> {
    %0 = memref.alloc() : memref<1x1x1x16xf16, [@CMX_NN, 0]>
    %results = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_ReduceSquare inputs(%arg0 as %arg2: memref<1x1x16x16xf16, [@CMX_NN, 0]>) outputs(%0 as %arg3: memref<1x1x1x16xf16, [@CMX_NN, 0]>) on tile 0 -> memref<1x1x1x16xf16, [@CMX_NN, 0]>{
      VPUIP.SW.Kernel.run {attrs = [1, 1, [1, 0, 0, 0], 0.000000e+00 : f32]}(%arg2, %arg3) : memref<1x1x16x16xf16, [@CMX_NN, 0]>, memref<1x1x1x16xf16, [@CMX_NN, 0]>
    }
    return %results : memref<1x1x1x16xf16, [@CMX_NN, 0]>

    // CHECK:   [[IN_TILE0:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 0] [1, 1, 16, 8] : memref<1x1x16x16xf16, [@CMX_NN, 0]> to memref<1x1x16x8xf16, {order = #NCHW, strides = [256, 256, 16, 1]}, [@CMX_NN, 0]>
    // CHECK:   [[IN_TILE1:%.+]] = VPUIP.SubView [[INPUT]] [0, 0, 0, 8] [1, 1, 16, 8] : memref<1x1x16x16xf16, [@CMX_NN, 0]> to memref<1x1x16x8xf16, {order = #NCHW, strides = [256, 256, 16, 1]}, [@CMX_NN, 0]>
    // CHECK:   VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 2, 0, 0>} @VPU.SW::@builtin_ReduceSquare
    // CHECK-SAME:  inputs({{[^:]+}} as [[ARG0:%.+]]: memref<1x1x16x8xf16, [@CMX_NN, 0]>, {{[^:]+}} as [[ARG1:%.+]]: memref<1x1x16x8xf16, [@CMX_NN, 0]>)
    // CHECK-SAME:  outputs({{[^:]+}} as [[ARG2:%.+]]: memref<1x1x1x8xf16, [@CMX_NN, 0]>, {{[^:]+}} as [[ARG3:%.+]]: memref<1x1x1x8xf16, [@CMX_NN, 0]>)
    // CHECK:     VPUIP.SW.Kernel.run {attrs = [1, 1, [1, 0, 0, 0], 0.000000e+00 : f32]}([[ARG0]], [[ARG2]]) : memref<1x1x16x8xf16, [@CMX_NN, 0]>, memref<1x1x1x8xf16, [@CMX_NN, 0]>
    // CHECK:     VPUIP.SW.Kernel.run {attrs = [1, 1, [1, 0, 0, 0], 0.000000e+00 : f32]}([[ARG1]], [[ARG3]]) : memref<1x1x16x8xf16, [@CMX_NN, 0]>, memref<1x1x1x8xf16, [@CMX_NN, 0]>
}
