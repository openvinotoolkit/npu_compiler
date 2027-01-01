//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform% compilation-mode=DefaultHW" --adjust-layouts --canonicalize %s | FileCheck %s
// REQUIRES: platform-NPU3720

#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>

// CHECK-LABEL: @CMajorConv
module @CMajorConv {

// CHECK: func.func @main([[ARG0:%arg[0-9]+]]: tensor<1x3x32x32xf16>) -> tensor<1x16x32x32xf16> {
func.func @main(%arg0: tensor<1x3x32x32xf16>) -> tensor<1x16x32x32xf16> {
    %cst = const.Declare tensor<16x3x1x1xf16> = dense<1.0> : tensor<16x3x1x1xf16>

    %0 = IE.Convolution(%arg0, %cst) {
        dilations = [1, 1], pads_begin = [0, 0], pads_end = [0, 0], strides = [1, 1]
    } : tensor<1x3x32x32xf16>, tensor<16x3x1x1xf16> -> tensor<1x16x32x32xf16>

    return %0 : tensor<1x16x32x32xf16>

    // CHECK-DAG:       [[CST:%.+]] = const.Declare tensor<16x3x1x1xf16, {order = #NHWC}>
    // CHECK:       [[VAR0:%.+]] = IE.Reorder([[ARG0]]) {dstOrder = #NHWC}
    // CHECK-SAME:       -> tensor<1x3x32x32xf16, {order = #NHWC}>
    // CHECK:       [[VAR1:%.+]] = IE.Convolution([[VAR0]], [[CST]])
    // CHECK-SAME:       -> tensor<1x16x32x32xf16, {order = #NHWC}>
    // CHECK:       [[VAR2:%.+]] = IE.Reorder([[VAR1]]) {dstOrder = #NCHW}
    // CHECK:       return [[VAR2]] : tensor<1x16x32x32xf16>
}

}

// -----

#NHCW = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>

// CHECK-LABEL: @DilatedGroupConv
module @DilatedGroupConv {

// CHECK: func.func @main([[ARG0:%.+]]: tensor<1x16x30x30xf16>) -> tensor<1x16x15x15xf16> {
func.func @main(%arg0: tensor<1x16x30x30xf16>) -> tensor<1x16x15x15xf16> {
    %cst = const.Declare  tensor<16x1x3x3xf16> = dense<1.0> : tensor<16x1x3x3xf16>
    %2 = IE.GroupConvolution(%arg0, %cst) {dilations = [2, 2], groups = 16 : i64, pads_begin = [2, 2],
     pads_end = [2, 2], strides = [2, 2]} : tensor<1x16x30x30xf16>, tensor<16x1x3x3xf16> -> tensor<1x16x15x15xf16>

    return %2 : tensor<1x16x15x15xf16>

    // CHECK-DAG:       [[CST:%.+]] = const.Declare tensor<16x1x3x3xf16, {order = #NHWC}>
    // CHECK:       [[VAR0:%.+]] = IE.Reorder([[ARG0]]) {dstOrder = #NHWC}
    // CHECK-SAME:       -> tensor<1x16x30x30xf16, {order = #NHWC}>
    // CHECK:       [[VAR1:%.+]] = IE.GroupConvolution([[VAR0]], [[CST]])
    // CHECK-SAME:       -> tensor<1x16x15x15xf16, {order = #NHWC}>
    // CHECK:       [[VAR2:%.+]] = IE.Reorder([[VAR1]]) {dstOrder = #NCHW}
    // CHECK:       return [[VAR2]] : tensor<1x16x15x15xf16>
}

}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// CHECK-LABEL: @CMajorConvCase2
module @CMajorConvCase2 {

// CHECK:    func.func @main([[ARG_0:%[^:]+]]: tensor<1x3x62x62xf16, {order = #NHWC}>) -> tensor<1x48x60x60xf16, {order = #NHWC}> {
func.func @main(%arg0: tensor<1x3x62x62xf16, {order = #NHWC}>) -> tensor<1x48x60x60xf16, {order = #NHWC}> {
    %cst = const.Declare tensor<48x3x3x3xf16> = dense<1.0> : tensor<48x3x3x3xf16>

    %0 = IE.Reorder(%arg0) {dstOrder = #NCHW} : tensor<1x3x62x62xf16, {order = #NHWC}> -> tensor<1x3x62x62xf16>

    %1 = IE.Convolution(%0, %cst) {
        dilations = [1, 1], pads_begin = [0, 0], pads_end = [0, 0], strides = [1, 1]
    } : tensor<1x3x62x62xf16>, tensor<48x3x3x3xf16> -> tensor<1x48x60x60xf16>

    %2 = IE.Reorder(%1) {dstOrder = #NHWC} : tensor<1x48x60x60xf16> -> tensor<1x48x60x60xf16, {order = #NHWC}>

    return %2 : tensor<1x48x60x60xf16, {order = #NHWC}>

    // CHECK-DAG:       [[CST:%.+]] = const.Declare tensor<48x3x3x3xf16, {order = #NHWC}>
    // CHECK:       [[VAR0:%.+]] = IE.Convolution([[ARG_0]], [[CST]])
    // CHECK-SAME:       -> tensor<1x48x60x60xf16, {order = #NHWC}>
    // CHECK:       return [[VAR0]] : tensor<1x48x60x60xf16, {order = #NHWC}>
}

}

// -----

#NCHW = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// CHECK-LABEL: @SwMultiply
module @SwMultiply {

// CHECK:    func.func @main([[ARG_0:%[^:]+]]: tensor<1x16x30x25xf16>) -> tensor<1x16x30x25xf16> {
func.func @main(%arg0: tensor<1x16x30x25xf16>) -> tensor<1x16x30x25xf16> {
    %0 = IE.Multiply(%arg0, %arg0) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x16x30x25xf16>, tensor<1x16x30x25xf16> -> tensor<1x16x30x25xf16>

    return %0 : tensor<1x16x30x25xf16>

    // CHECK:    [[VAR0:%.+]] = IE.Multiply([[ARG_0]], [[ARG_0]]) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} :
    // CHECK-SAME:     tensor<1x16x30x25xf16>, tensor<1x16x30x25xf16> -> tensor<1x16x30x25xf16>

    // CHECK:    return [[VAR0]] : tensor<1x16x30x25xf16>
}

}

// -----

#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>

// CHECK-LABEL: @MaxPool8ChannelPreservation
module @MaxPool8ChannelPreservation {
func.func @main(%arg0: tensor<1x64x111x111xf16, {order = #NHWC}>) -> tensor<1x64x55x55xf16> {
    %values, %indices = IE.MaxPool8(%arg0) {
        axis = 2 : i64, dilations = [1, 1], index_element_type = si32, kernel_size = [3, 3],
        pads_begin = [0, 0], pads_end = [0, 0], rounding_type = #IE.rounding_type<CEIL>, strides = [2, 2]
    } : tensor<1x64x111x111xf16, {order = #NHWC}> -> tensor<1x64x55x55xf16>, tensor<1x64x55x55xsi32>
    return %values : tensor<1x64x55x55xf16>

    // CHECK:      [[INPUT:%.+]] = IE.Reorder(%arg0) {dstOrder = #NCHW}
    // CHECK-SAME: -> tensor<1x64x111x111xf16>
    // CHECK:      [[VALUES:%[^,]+]], {{%.+}} = IE.MaxPool8([[INPUT]])
    // CHECK-SAME: -> tensor<1x64x55x55xf16>, tensor<1x64x55x55xsi32>
    // CHECK:      return [[VALUES]] : tensor<1x64x55x55xf16>
}
}
