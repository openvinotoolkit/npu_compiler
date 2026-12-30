//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW" --default-hw-mode-ie --verify-each=true %s | FileCheck %s
// REQUIRES: platform-NPU3720 || platform-NPU4000 || platform-NPU5010 || platform-NPU6010

// Moving the padding slice through the 1x19 -> 19x1 reshape must select one value per channel.
// CHECK-LABEL: module @ReduceMaxSingleRow
module @ReduceMaxSingleRow {
    net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : tensor<1x64x1x19xf16> }
    outputsInfo : { DataInfo "output" : tensor<1x64x1x1xf16> }

    func.func @main(%arg0: tensor<1x64x1x19xf16>) -> tensor<1x64x1x1xf16> {
        %0 = IE.ReduceMax(%arg0) {axes_value = [2, 3], keep_dims} : tensor<1x64x1x19xf16> -> tensor<1x64x1x1xf16>
        return %0 : tensor<1x64x1x1xf16>

        // CHECK:      IE.Slice
        // CHECK-SAME: tensor<1x64x1x19xf16> to tensor<1x64x1x1xf16>
    }
}

// -----

// Width padding must stay after the 12x1 -> 4x3 reshape. Moving it to the batch axis invalidates the reshape.
// CHECK-LABEL: module @MaxPoolColumn12
module @MaxPoolColumn12 {
    net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : tensor<1x64x12x1xf16> }
    outputsInfo : { DataInfo "output" : tensor<1x64x1x1xf16> }

    func.func @main(%arg0: tensor<1x64x12x1xf16>) -> tensor<1x64x1x1xf16> {
        %0 = IE.MaxPool(%arg0) {
            kernel_size = [12, 1],
            pads_begin = [0, 0],
            pads_end = [0, 0],
            rounding_type = #IE.rounding_type<FLOOR>,
            strides = [1, 1]
        } : tensor<1x64x12x1xf16> -> tensor<1x64x1x1xf16>
        return %0 : tensor<1x64x1x1xf16>

        // CHECK:      [[RESHAPE:%.+]] = IE.AffineReshape
        // CHECK-SAME: tensor<1x64x12x1xf16> -> tensor<1x64x4x3xf16>
        // CHECK:      IE.Expand([[RESHAPE]])
        // CHECK-SAME: pads_end = [0, 0, 0, 13]
    }
}

// -----

// Width padding must stay after the 20x1 -> 5x4 reshape. Moving it to the batch axis invalidates the reshape.
// CHECK-LABEL: module @MaxPoolColumn20
module @MaxPoolColumn20 {
    net.NetworkInfo entryPoint : @main
    inputsInfo : { DataInfo "input" : tensor<1x64x20x1xf16> }
    outputsInfo : { DataInfo "output" : tensor<1x64x1x1xf16> }

    func.func @main(%arg0: tensor<1x64x20x1xf16>) -> tensor<1x64x1x1xf16> {
        %0 = IE.MaxPool(%arg0) {
            kernel_size = [20, 1],
            pads_begin = [0, 0],
            pads_end = [0, 0],
            rounding_type = #IE.rounding_type<FLOOR>,
            strides = [1, 1]
        } : tensor<1x64x20x1xf16> -> tensor<1x64x1x1xf16>
        return %0 : tensor<1x64x1x1xf16>

        // CHECK:      [[RESHAPE:%.+]] = IE.AffineReshape
        // CHECK-SAME: tensor<1x64x20x1xf16> -> tensor<1x64x5x4xf16>
        // CHECK:      IE.Expand([[RESHAPE]])
        // CHECK-SAME: pads_end = [0, 0, 0, 12]
    }
}
