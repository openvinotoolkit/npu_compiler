//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% allow-custom-values=true" --check-wlm-page-split-constraints="num-barriers=16" %s | FileCheck %s
// REQUIRES: platform-NPU4000 || platform-NPU5010

// SHV logical task with DMA submission on 2 SHV lists and DDR/CMX DMA queues of port 0: all constraints are met.

module @ValidShvSubmitDmaGroup {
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
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}

// CHECK-LABEL: module @ValidShvSubmitDmaGroup
// CHECK-COUNT-4: VPUIP.SkipDMA

// -----

// Two SHV logical tasks on the same tile: Fetch DMAs of the second one depend on release DMAs of the first one.

module @ValidTwoShvSubmitDmaGroups {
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
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar3 : !VPURT.Barrier) wlmPage(0) {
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
    VPURT.Task waits(%bar4 : !VPURT.Barrier) updates(%bar5 : !VPURT.Barrier) wlmPage(0) {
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

// CHECK-LABEL: module @ValidTwoShvSubmitDmaGroups
// CHECK-COUNT-8: VPUIP.SkipDMA

// -----

// Two SHV logical tasks on different tiles: Fetch DMAs of the second one do not depend on the CMX release DMA of the first one.

module @ValidShvSubmitDmaGroupsOnDifferentTiles {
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
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 1 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 1 : i64, descId = 4 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 1 : i64, list = 0 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 1 : i64, descId = 5 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 1 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 1 : i64, descId = 6 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task updates(%bar4 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.FetchDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) fetch_dma(<<DMA_NN>, tile = 1 : i64, list = 1 : i64, fetchType = <SingleDescriptor>, logicalTaskIdx = 1 : i64, descId = 7 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar4 : !VPURT.Barrier) updates(%bar5 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 1 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar4 : !VPURT.Barrier) updates(%bar5 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 1 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar5 : !VPURT.Barrier) updates(%bar6 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 1 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [4, 5]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 1 list 0 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task waits(%bar5 : !VPURT.Barrier) updates(%bar6 : !VPURT.Barrier) wlmPage(0) {
      %res = VPUIP.SW.Kernel {logical_task = 1 : i64, resultSegmentSizes = array<i32: 1, 0, 0>, skipDescIds = [6, 7]} @VPU.SW::@builtin_AtanDma inputs(%in as %arg0: memref<1x16x1x1xf16, [@CMX_NN, 0]>) outputs(%out as %arg1: memref<1x16x1x1xf16, [@CMX_NN, 0]>) on tile 1 list 1 -> memref<1x16x1x1xf16, [@CMX_NN, 0]>{
        VPUIP.SW.Kernel.run(%arg0, %arg1) : memref<1x16x1x1xf16, [@CMX_NN, 0]>, memref<1x16x1x1xf16, [@CMX_NN, 0]>
      }
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 1 : i64, list = 0 : i64, logicalTask = 1 : i64, descId = 4 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 1 : i64, list = 1 : i64, logicalTask = 1 : i64, descId = 6 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 1 : i64, list = 0 : i64, logicalTask = 1 : i64, descId = 5 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 1 : i64, list = 1 : i64, logicalTask = 1 : i64, descId = 7 : i64>) -> memref<0x0x0x0xi32, @DDR>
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

// CHECK-LABEL: module @ValidShvSubmitDmaGroupsOnDifferentTiles
// CHECK-COUNT-8: VPUIP.SkipDMA

// -----

// DDR release DMA has no barrier and depends on SHV tasks through DMA queue order.

module @ValidReleaseDmaWithoutBarrier {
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
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 2 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 0 : i64, logicalTask = 0 : i64, descId = 1 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task wlmPage(0) {
      VPUIP.SkipDMA <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) skip_dma(<tile = 0 : i64, list = 1 : i64, logicalTask = 0 : i64, descId = 3 : i64>) -> memref<0x0x0x0xi32, @DDR>
    }
    // DMA after the skip loop waits for SHV tasks, release DMA depends on SHV tasks through DMA queue order
    VPURT.Task waits(%bar2 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.NNDMA <{port = 0 : i64}> inputs(%inDdr : memref<1x16x1x1xf16, @DDR>) outputs(%out : memref<1x16x1x1xf16, [@CMX_NN, 0]>) -> memref<1x16x1x1xf16, [@CMX_NN, 0]>
    }
    VPURT.Task updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%ddr : memref<0x0x0x0xi32, @DDR>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    VPURT.Task waits(%bar2 : !VPURT.Barrier) updates(%bar3 : !VPURT.Barrier) wlmPage(0) {
      VPUIP.SyncDMA {logical_task = 0 : i64} <{port = 0 : i64}> inputs(%cmx : memref<0x0x0x0xi32, [@CMX_NN, 0]>) outputs(%ddr : memref<0x0x0x0xi32, @DDR>) -> memref<0x0x0x0xi32, @DDR>
    }
    return
  }
}

// CHECK-LABEL: module @ValidReleaseDmaWithoutBarrier
// CHECK-COUNT-4: VPUIP.SkipDMA
