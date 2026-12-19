//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --mlir-disable-threading --init-compiler="platform=%platform%" --add-sw-kernel-cache-handling-ops --convert-async-ops-to-tasks --dispatched-inliner %s | FileCheck %s
// RUN: vpux-opt --init-compiler="platform=%platform%" --add-sw-kernel-cache-handling-ops --convert-async-ops-to-tasks --dispatched-inliner %s | FileCheck %s
// REQUIRES: platform-NPU3720 || platform-NPU4000 || platform-NPU5010 || platform-NPU6010

// Both callees need cache_flush_invalidate in the shared SW module.
// Cache-helper insertion must not create duplicate symbols before inlining.
// Threaded and serial execution must reuse the same helper declaration.
module @CacheHandlingInliner {
    module @VPU.SW {
        func.func nested @builtin_relu(memref<*xf16>, memref<*xf16, @CMX_NN>)
            attributes {VPU.kernel_code = "activation_relu.cpp", VPU.kernel_entry = "activation_relu", VPU.task_type = @COMPUTE}
    }

    func.func nested @foo0(%arg: memref<1xf16, [@CMX_NN, 0]>) -> memref<1xf16, [@CMX_NN, 0]> {
        %input = const.Declare memref<1xf16, @DDR> = dense<1.0> : tensor<1xf16>
        %output = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<1xf16, [@CMX_NN, 0]>
        %token = async.execute attributes {VPUIP.executor = @SHAVE_ACT} {
            %result = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_relu
                inputs(%input as %in: memref<1xf16, @DDR>)
                outputs(%output as %out: memref<1xf16, [@CMX_NN, 0]>)
                on tile 0 -> memref<1xf16, [@CMX_NN, 0]> {
                VPUIP.SW.Kernel.run(%in, %out) : memref<1xf16, @DDR>, memref<1xf16, [@CMX_NN, 0]>
            }
            async.yield
        }
        return %arg : memref<1xf16, [@CMX_NN, 0]>
    }

    func.func nested @foo1(%arg: memref<1xf16, [@CMX_NN, 0]>) -> memref<1xf16, [@CMX_NN, 0]> {
        %input = const.Declare memref<1xf16, @DDR> = dense<1.0> : tensor<1xf16>
        %output = VPURT.DeclareBuffer <CMX_NN> [0] <2> -> memref<1xf16, [@CMX_NN, 0]>
        %token = async.execute attributes {VPUIP.executor = @SHAVE_ACT} {
            %result = VPUIP.SW.Kernel {resultSegmentSizes = array<i32: 1, 0, 0>} @VPU.SW::@builtin_relu
                inputs(%input as %in: memref<1xf16, @DDR>)
                outputs(%output as %out: memref<1xf16, [@CMX_NN, 0]>)
                on tile 0 -> memref<1xf16, [@CMX_NN, 0]> {
                VPUIP.SW.Kernel.run(%in, %out) : memref<1xf16, @DDR>, memref<1xf16, [@CMX_NN, 0]>
            }
            async.yield
        }
        return %arg : memref<1xf16, [@CMX_NN, 0]>
    }

    func.func @main() {
        %output0 = VPURT.DeclareBuffer <CMX_NN> [0] <0> -> memref<1xf16, [@CMX_NN, 0]>
        %output1 = VPURT.DeclareBuffer <CMX_NN> [0] <2> -> memref<1xf16, [@CMX_NN, 0]>
        %barrier = VPURT.DeclareVirtualBarrier -> !VPURT.Barrier
        VPURT.Task updates(%barrier : !VPURT.Barrier) {
            %result0 = func.call @foo0(%output0) : (memref<1xf16, [@CMX_NN, 0]>) -> memref<1xf16, [@CMX_NN, 0]>
        }
        VPURT.Task waits(%barrier : !VPURT.Barrier) {
            %result1 = func.call @foo1(%output1) : (memref<1xf16, [@CMX_NN, 0]>) -> memref<1xf16, [@CMX_NN, 0]>
        }
        return
    }
}

// CHECK-LABEL: module @VPU.SW
// CHECK: func.func nested @cache_flush_invalidate() attributes {VPU.task_type = @CACHE_FLUSH_INVALIDATE}
// CHECK-NOT: @cache_flush_invalidate
// CHECK: func.func nested @builtin_relu
// CHECK-NOT: func.func nested @cache_flush_invalidate
// CHECK-LABEL: func.func @main()
// CHECK-NOT: func.call
// CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@cache_flush_invalidate
// CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_relu
// CHECK-NOT: func.call
// CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@cache_flush_invalidate
// CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_relu
// CHECK-NOT: func.call
// CHECK: return
