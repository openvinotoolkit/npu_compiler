//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --platform=%platform% --prepare-shave-submit-dmas="num-dma-engines=2" %s | FileCheck %s
// REQUIRES: platform-NPU4000 || platform-NPU5010

// DMA port 0 DDR: DMA updates(%bar0), DMA updates(%bar2), sync task waits(%bar1, %bar2)
// DMA port 1 DDR: DMA waits(%bar2), DMA updates(%bar1)   <- last task before the sync task
//
// The last task on each queue before the sync task is made a producer of the sync task wait barrier with the largest
// index. In the input order that is %bar2, but an earlier task on the port 1 DDR queue waits for %bar2, so the queue
// would deadlock. With barriers ordered by consumption it is %bar1, which the last task already updates.

module @LastTaskOnQueueAlreadyDependsOnSyncTask attributes {config.compilationMode = #config.compilation_mode<DefaultHW>, config.platform = #config.platform<NPU5010>} {
  VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096]
  module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xf16>) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func private @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }
  config.PipelineOptions @Options {
    config.Option @config.WorkloadManagementStatus : "ENABLED"
    config.Option @config.UseDedicatedFifoPerShaveEngine : true
  }
  config.Resources 1 of @NCE at 2.100000e+03 MHz {
    config.ExecutorResource 2 of @SHAVE_ACT
    config.ExecutorResource 1 of @DPU
  }
  config.Resources 1 of @global {
    config.ExecutorResource 2 of @DMA_NN
  }
  net.NetworkInfo entryPoint : @main inputsInfo : {
    DataInfo "input" : tensor<1x1x1x1024xf16>
  } outputsInfo : {
    DataInfo "output" : tensor<1x1x1x1024xf16>
  }
  func.func @main(%arg0: memref<1x1x1x1024xf16, @DDR>, %arg1: memref<1x1x1x1024xf16, @DDR>) -> memref<1x1x1x1024xf16, @DDR> {
    %bar0 = VPURT.DeclareVirtualBarrier -> !VPURT.Barrier
    %bar1 = VPURT.DeclareVirtualBarrier -> !VPURT.Barrier
    %bar2 = VPURT.DeclareVirtualBarrier -> !VPURT.Barrier
    %bar3 = VPURT.DeclareVirtualBarrier -> !VPURT.Barrier
    %ddr0 = VPURT.DeclareBuffer <DDR> <0> -> memref<1x1x1x1024xf16, @DDR>
    %ddr1 = VPURT.DeclareBuffer <DDR> <2048> -> memref<1x1x1x1024xf16, @DDR>

    VPURT.Task updates(%bar0 : !VPURT.Barrier) {
      %0 = VPUIP.NNDMA {port = 0 : i64} inputs(%arg0 : memref<1x1x1x1024xf16, @DDR>) outputs(%ddr0 : memref<1x1x1x1024xf16, @DDR>) -> memref<1x1x1x1024xf16, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) {
      %0 = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_AtanDma inputs(%ddr0 as %in: memref<1x1x1x1024xf16, @DDR>) outputs(%ddr1 as %out: memref<1x1x1x1024xf16, @DDR>) on tile 0 list 0 -> memref<1x1x1x1024xf16, @DDR> {
        VPUIP.SW.Kernel.run(%in, %out) : memref<1x1x1x1024xf16, @DDR>, memref<1x1x1x1024xf16, @DDR>
      }
    }
    VPURT.Task updates(%bar2 : !VPURT.Barrier) {
      %0 = VPUIP.NNDMA {port = 0 : i64} inputs(%arg0 : memref<1x1x1x1024xf16, @DDR>) outputs(%ddr0 : memref<1x1x1x1024xf16, @DDR>) -> memref<1x1x1x1024xf16, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) {
      %0 = VPUIP.NNDMA {port = 1 : i64} inputs(%arg0 : memref<1x1x1x1024xf16, @DDR>) outputs(%ddr0 : memref<1x1x1x1024xf16, @DDR>) -> memref<1x1x1x1024xf16, @DDR>
    }
    VPURT.Task updates(%bar1 : !VPURT.Barrier) {
      %0 = VPUIP.NNDMA {port = 1 : i64} inputs(%arg0 : memref<1x1x1x1024xf16, @DDR>) outputs(%ddr0 : memref<1x1x1x1024xf16, @DDR>) -> memref<1x1x1x1024xf16, @DDR>
    }
    VPURT.Task waits(%bar1, %bar2 : !VPURT.Barrier, !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) attributes {"sync-task"} {
      %0 = VPUIP.NNDMA {port = 0 : i64} inputs(%ddr1 : memref<1x1x1x1024xf16, @DDR>) outputs(%arg1 : memref<1x1x1x1024xf16, @DDR>) -> memref<1x1x1x1024xf16, @DDR>
    }
    VPURT.Task waits(%bar3 : !VPURT.Barrier) {
      %0 = VPUIP.NNDMA {port = 0 : i64} inputs(%ddr1 : memref<1x1x1x1024xf16, @DDR>) outputs(%arg1 : memref<1x1x1x1024xf16, @DDR>) -> memref<1x1x1x1024xf16, @DDR>
    }
    return %arg1 : memref<1x1x1x1024xf16, @DDR>
  }

  // CHECK-LABEL: @LastTaskOnQueueAlreadyDependsOnSyncTask
  // CHECK:      VPURT.DeclareVirtualBarrier
  // CHECK-NEXT: [[BAR_FROM_PORT0:%.+]] = VPURT.DeclareVirtualBarrier
  // CHECK-NEXT: VPURT.DeclareVirtualBarrier
  // CHECK-NEXT: VPURT.DeclareVirtualBarrier
  // CHECK-NEXT: [[BAR_FROM_PORT1:%.+]] = VPURT.DeclareVirtualBarrier
  // CHECK-NEXT: VPURT.DeclareVirtualBarrier
  // CHECK-NEXT: [[BAR_SYNC_DONE:%.+]] = VPURT.DeclareVirtualBarrier

  // CHECK:      VPURT.Task updates([[BAR_FROM_PORT0]] : !VPURT.Barrier) {
  // CHECK-NEXT:   VPUIP.NNDMA <{port = 0 : i64}>
  // CHECK:      VPURT.Task waits([[BAR_FROM_PORT0]] : !VPURT.Barrier) {
  // CHECK-NEXT:   VPUIP.NNDMA <{port = 1 : i64}>
  // CHECK:      VPURT.Task updates([[BAR_FROM_PORT1]] : !VPURT.Barrier) {
  // CHECK-NEXT:   VPUIP.NNDMA <{port = 1 : i64}>
  // CHECK:      VPURT.Task waits([[BAR_FROM_PORT1]], [[BAR_FROM_PORT0]] : !VPURT.Barrier, !VPURT.Barrier) updates([[BAR_SYNC_DONE]] : !VPURT.Barrier) attributes {"sync-task"}
}
