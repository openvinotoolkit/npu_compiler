//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: not vpux-opt --split-input-file --init-compiler="platform=%platform% allow-custom-values=true" --check-wlm-page-split-constraints="num-barriers=16" %s 2>&1 | FileCheck %s
// REQUIRES: platform-NPU4000 || platform-NPU5010

// DMA between SkipDMAs of a logical task on the same DMA queue.
// CHECK: SkipDMAs of logical task 0 on DMA queue 0 are not contiguous

module @SkipDmasNotContiguous {
  VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096]
  module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xf16>) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }
  config.PipelineOptions @Options {
    config.Option @config.WorkloadManagementStatus : "ENABLED"
    config.Option @config.UseDedicatedFifoPerShaveEngine : true
  }
  func.func @main() {
    %bar0 = VPURT.ConfigureBarrier<0> <{isStartBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar1 = VPURT.ConfigureBarrier<1> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar2 = VPURT.ConfigureBarrier<2> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar3 = VPURT.ConfigureBarrier<3> <{isFinalBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %ddr = VPURT.DeclareBuffer <DDR> <0> -> memref<0x0x0x0xi32, @DDR>
    %cmx = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<0x0x0x0xi32, [@CMX_NN, 0]>
    %in = VPURT.DeclareBuffer <CMX_NN> [0] <64> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %out = VPURT.DeclareBuffer <CMX_NN> [0] <128> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %inDdr = VPURT.DeclareBuffer <DDR> <64> -> memref<1x16x1x1xf16, @DDR>

    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar0 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [0, 1]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [2, 3]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    // DMA between SkipDMAs of logical task 0
    VPURT.Task wlmPage(0) {
      VPUIP.NNDMA <{port = 0 : i64}> inputs(%inDdr : memref<1x16x1x1xf16, @DDR>) outputs(%out : memref<1x16x1x1xf16, [@CMX_NN, 0]>) -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}

// -----

// DMA in front of the skip loop waits for SHV tasks: SkipDMAs depend on SHV tasks (deadlock).
// CHECK: SkipDMA {{[0-9]+}} of logical task 0 depends on SHV task

module @SkipDmaDependsOnShvTask {
  VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096]
  module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xf16>) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }
  config.PipelineOptions @Options {
    config.Option @config.WorkloadManagementStatus : "ENABLED"
    config.Option @config.UseDedicatedFifoPerShaveEngine : true
  }
  func.func @main() {
    %bar0 = VPURT.ConfigureBarrier<0> <{isStartBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar1 = VPURT.ConfigureBarrier<1> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar2 = VPURT.ConfigureBarrier<2> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar3 = VPURT.ConfigureBarrier<3> <{isFinalBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %ddr = VPURT.DeclareBuffer <DDR> <0> -> memref<0x0x0x0xi32, @DDR>
    %cmx = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<0x0x0x0xi32, [@CMX_NN, 0]>
    %in = VPURT.DeclareBuffer <CMX_NN> [0] <64> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %out = VPURT.DeclareBuffer <CMX_NN> [0] <128> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %inDdr = VPURT.DeclareBuffer <DDR> <64> -> memref<1x16x1x1xf16, @DDR>

    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar0 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [0, 1]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [2, 3]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    // DMA in front of the skip loop waits for SHV tasks
    VPURT.Task waits(%bar2 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.NNDMA <{port = 0 : i64}> inputs(%inDdr : memref<1x16x1x1xf16, @DDR>) outputs(%out : memref<1x16x1x1xf16, [@CMX_NN, 0]>) -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}

// -----

// SHV task waits for a DMA placed after the skip loop on the same DMA queue (deadlock).
// CHECK: SHV task {{[0-9]+}} of logical task 0 depends on SkipDMA

module @ShvTaskDependsOnSkipDma {
  VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096]
  module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xf16>) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }
  config.PipelineOptions @Options {
    config.Option @config.WorkloadManagementStatus : "ENABLED"
    config.Option @config.UseDedicatedFifoPerShaveEngine : true
  }
  func.func @main() {
    %bar0 = VPURT.ConfigureBarrier<0> <{isStartBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar1 = VPURT.ConfigureBarrier<1> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar2 = VPURT.ConfigureBarrier<2> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar3 = VPURT.ConfigureBarrier<3> <{isFinalBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar4 = VPURT.ConfigureBarrier<4> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %ddr = VPURT.DeclareBuffer <DDR> <0> -> memref<0x0x0x0xi32, @DDR>
    %cmx = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<0x0x0x0xi32, [@CMX_NN, 0]>
    %in = VPURT.DeclareBuffer <CMX_NN> [0] <64> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %out = VPURT.DeclareBuffer <CMX_NN> [0] <128> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %inDdr = VPURT.DeclareBuffer <DDR> <64> -> memref<1x16x1x1xf16, @DDR>

    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar0 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [0, 1]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    // DMA after the skip loop, SHV task T0L1 waits for it
    VPURT.Task updates(%bar4 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.NNDMA <{port = 0 : i64}> inputs(%inDdr : memref<1x16x1x1xf16, @DDR>) outputs(%out : memref<1x16x1x1xf16, [@CMX_NN, 0]>) -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    }
    VPURT.Task waits(%bar1, %bar4 : !VPURT.Barrier, !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [2, 3]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}

// -----

// CMX sync DMA does not wait for Fetch DMAs.
// CHECK: Sync DMA {{[0-9]+}} of logical task 0 does not depend on Fetch DMA

module @SyncDmaDoesNotDependOnFetchDma {
  VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096]
  module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xf16>) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }
  config.PipelineOptions @Options {
    config.Option @config.WorkloadManagementStatus : "ENABLED"
    config.Option @config.UseDedicatedFifoPerShaveEngine : true
  }
  func.func @main() {
    %bar0 = VPURT.ConfigureBarrier<0> <{isStartBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar1 = VPURT.ConfigureBarrier<1> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar2 = VPURT.ConfigureBarrier<2> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar3 = VPURT.ConfigureBarrier<3> <{isFinalBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %ddr = VPURT.DeclareBuffer <DDR> <0> -> memref<0x0x0x0xi32, @DDR>
    %cmx = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<0x0x0x0xi32, [@CMX_NN, 0]>
    %in = VPURT.DeclareBuffer <CMX_NN> [0] <64> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %out = VPURT.DeclareBuffer <CMX_NN> [0] <128> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>

    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar0 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [0, 1]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [2, 3]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}

// -----

// SHV task does not wait for Fetch DMAs.
// CHECK: SHV task {{[0-9]+}} of logical task 0 does not depend on Fetch DMA

module @ShvTaskDoesNotDependOnFetchDma {
  VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096]
  module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xf16>) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }
  config.PipelineOptions @Options {
    config.Option @config.WorkloadManagementStatus : "ENABLED"
    config.Option @config.UseDedicatedFifoPerShaveEngine : true
  }
  func.func @main() {
    %bar0 = VPURT.ConfigureBarrier<0> <{isStartBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar1 = VPURT.ConfigureBarrier<1> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar2 = VPURT.ConfigureBarrier<2> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar3 = VPURT.ConfigureBarrier<3> <{isFinalBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %ddr = VPURT.DeclareBuffer <DDR> <0> -> memref<0x0x0x0xi32, @DDR>
    %cmx = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<0x0x0x0xi32, [@CMX_NN, 0]>
    %in = VPURT.DeclareBuffer <CMX_NN> [0] <64> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %out = VPURT.DeclareBuffer <CMX_NN> [0] <128> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>

    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar0 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [0, 1]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [2, 3]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}

// -----

// SkipDMA of descriptor 2 does not belong to the SHV list which owns this descriptor.
// CHECK: Task {{[0-9]+}} with descId 2 does not match tile 0 list 1 of SHV task

module @SkipDmaDoesNotMatchShvTask {
  VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096]
  module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xf16>) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }
  config.PipelineOptions @Options {
    config.Option @config.WorkloadManagementStatus : "ENABLED"
    config.Option @config.UseDedicatedFifoPerShaveEngine : true
  }
  func.func @main() {
    %bar0 = VPURT.ConfigureBarrier<0> <{isStartBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar1 = VPURT.ConfigureBarrier<1> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar2 = VPURT.ConfigureBarrier<2> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar3 = VPURT.ConfigureBarrier<3> <{isFinalBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %ddr = VPURT.DeclareBuffer <DDR> <0> -> memref<0x0x0x0xi32, @DDR>
    %cmx = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<0x0x0x0xi32, [@CMX_NN, 0]>
    %in = VPURT.DeclareBuffer <CMX_NN> [0] <64> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %out = VPURT.DeclareBuffer <CMX_NN> [0] <128> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>

    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar0 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [0, 1]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [2, 3]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}

// -----

// SHV task has both SkipDMAs on the DDR queue and the other SHV task has both on the CMX queue.
// CHECK: SHV task {{[0-9]+}} of logical task 0 has more than one SkipDMA on DMA queue 0

module @ShvTaskHasTwoSkipDmasOnOneQueue {
  VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096]
  module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xf16>) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }
  config.PipelineOptions @Options {
    config.Option @config.WorkloadManagementStatus : "ENABLED"
    config.Option @config.UseDedicatedFifoPerShaveEngine : true
  }
  func.func @main() {
    %bar0 = VPURT.ConfigureBarrier<0> <{isStartBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar1 = VPURT.ConfigureBarrier<1> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar2 = VPURT.ConfigureBarrier<2> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar3 = VPURT.ConfigureBarrier<3> <{isFinalBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %ddr = VPURT.DeclareBuffer <DDR> <0> -> memref<0x0x0x0xi32, @DDR>
    %cmx = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<0x0x0x0xi32, [@CMX_NN, 0]>
    %in = VPURT.DeclareBuffer <CMX_NN> [0] <64> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %out = VPURT.DeclareBuffer <CMX_NN> [0] <128> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>

    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar0 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [0, 1]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [2, 3]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}

// -----

// No release DMA on the CMX queue.
// CHECK: Logical task 0 has 1 sync and 0 release DMAs on DMA queue 1, expected one each

module @NoReleaseDmaOnCmxQueue {
  VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096]
  module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xf16>) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }
  config.PipelineOptions @Options {
    config.Option @config.WorkloadManagementStatus : "ENABLED"
    config.Option @config.UseDedicatedFifoPerShaveEngine : true
  }
  func.func @main() {
    %bar0 = VPURT.ConfigureBarrier<0> <{isStartBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar1 = VPURT.ConfigureBarrier<1> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar2 = VPURT.ConfigureBarrier<2> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar3 = VPURT.ConfigureBarrier<3> <{isFinalBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %ddr = VPURT.DeclareBuffer <DDR> <0> -> memref<0x0x0x0xi32, @DDR>
    %cmx = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<0x0x0x0xi32, [@CMX_NN, 0]>
    %in = VPURT.DeclareBuffer <CMX_NN> [0] <64> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %out = VPURT.DeclareBuffer <CMX_NN> [0] <128> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>

    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar0 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [0, 1]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [2, 3]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}

// -----

// No SkipDMA for skip descriptor 3.
// CHECK: SHV task {{[0-9]+}} of logical task 0 has no SkipDMA for descId 3

module @NoSkipDmaForDescriptor {
  VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096]
  module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xf16>) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }
  config.PipelineOptions @Options {
    config.Option @config.WorkloadManagementStatus : "ENABLED"
    config.Option @config.UseDedicatedFifoPerShaveEngine : true
  }
  func.func @main() {
    %bar0 = VPURT.ConfigureBarrier<0> <{isStartBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar1 = VPURT.ConfigureBarrier<1> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar2 = VPURT.ConfigureBarrier<2> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar3 = VPURT.ConfigureBarrier<3> <{isFinalBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %ddr = VPURT.DeclareBuffer <DDR> <0> -> memref<0x0x0x0xi32, @DDR>
    %cmx = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<0x0x0x0xi32, [@CMX_NN, 0]>
    %in = VPURT.DeclareBuffer <CMX_NN> [0] <64> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %out = VPURT.DeclareBuffer <CMX_NN> [0] <128> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>

    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar0 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [0, 1]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [2, 3]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}

// -----

// Fetch DMAs of logical task 1 are before the DDR release DMA of logical task 0 on the same DMA queue.
// CHECK: Fetch DMA {{[0-9]+}} of logical task 1 does not depend on release DMA {{[0-9]+}} of previous logical task 0

module @FetchDmaDoesNotDependOnPreviousReleaseDma {
  VPURT.SW.Runtime entryPoint : @VPU.SW::@runtime stack_configuration : [4096, 4096]
  module @VPU.SW {
    func.func nested @builtin_AtanDma(memref<*xf16>, memref<*xf16>) attributes {VPU.kernel_code = "activation_atan_dma.cpp", VPU.kernel_entry = "activation_atan_dma", VPU.kernel_name = "activation_atan_dma", VPU.task_type = @COMPUTE}
    func.func nested @runtime() attributes {VPU.kernel_code = "nnActEntry"}
  }
  config.PipelineOptions @Options {
    config.Option @config.WorkloadManagementStatus : "ENABLED"
    config.Option @config.UseDedicatedFifoPerShaveEngine : true
  }
  func.func @main() {
    %bar0 = VPURT.ConfigureBarrier<0> <{isStartBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar1 = VPURT.ConfigureBarrier<1> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar2 = VPURT.ConfigureBarrier<2> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar3 = VPURT.ConfigureBarrier<3> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar4 = VPURT.ConfigureBarrier<4> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar5 = VPURT.ConfigureBarrier<5> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar6 = VPURT.ConfigureBarrier<6> <{wlmPage = 0 : i64}> -> !VPURT.Barrier
    %bar7 = VPURT.ConfigureBarrier<7> <{isFinalBarrier, wlmPage = 0 : i64}> -> !VPURT.Barrier
    %ddr = VPURT.DeclareBuffer <DDR> <0> -> memref<0x0x0x0xi32, @DDR>
    %cmx = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<0x0x0x0xi32, [@CMX_NN, 0]>
    %in = VPURT.DeclareBuffer <CMX_NN> [0] <64> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    %out = VPURT.DeclareBuffer <CMX_NN> [0] <128> -> memref<1x16x1x1xf16, [@CMX_NN, 0]>

    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar0 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar0 : !VPURT.Barrier) updates(%bar1 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [0, 1]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task waits(%bar1 : !VPURT.Barrier) updates(%bar2 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 0 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [2, 3]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 0 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 1 : i64, descId = 4 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 1 : i64, descId = 5 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 1 : i64, descId = 6 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar4 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 0 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 1 : i64, descId = 7 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar3, %bar4 : !VPURT.Barrier, !VPURT.Barrier) updates(%bar5 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 1 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar4 : !VPURT.Barrier) updates(%bar5 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 1 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar5 : !VPURT.Barrier) updates(%bar6 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 1 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [4, 5]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task waits(%bar5 : !VPURT.Barrier) updates(%bar6 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 1 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [6, 7]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 0 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 1 : i64, descId = 4 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 1 : i64, descId = 6 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 1 : i64, descId = 5 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 1 : i64, descId = 7 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar6 : !VPURT.Barrier) updates(%bar7 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 1 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar6 : !VPURT.Barrier) updates(%bar7 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 1 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}
