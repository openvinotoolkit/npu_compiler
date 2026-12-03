//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform%" --fuse-normalize-l2-to-rms --canonicalize %s | FileCheck %s
// REQUIRES: platform-NPU3720 || platform-NPU4000 || platform-NPU5010 || platform-NPU6010

// CHECK-LABEL: @FuseNormalizeL2PlusMultiplyToRMS
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x1x3072xf32>)
func.func @FuseNormalizeL2PlusMultiplyToRMS(%arg0: tensor<1x1x3072xf32>) -> tensor<1x1x3072xf32> {
    %cst = const.Declare tensor<1x1x3072xf32> = dense<2.0> : tensor<1x1x3072xf32>
    %0 = IE.NormalizeL2(%arg0) {axes_value = [2], eps = 1.000000e-05 : f64, eps_mode = #IE.eps_mode<ADD>} : tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    %1 = IE.Multiply(%0, %cst) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x3072xf32>, tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    return %1 : tensor<1x1x3072xf32>

    // CHECK-NOT: IE.NormalizeL2
    // CHECK-DAG: [[GAMMA:%.+]] = const.Declare tensor<3072xf32> = dense<2.000000e+00> : tensor<1x1x3072xf32>, [#const.Reshape<[3072]>]
    // CHECK: [[RMS:%.+]] = IE.RMS([[ARG0]], [[GAMMA]]) {eps = {{.+}} : f64, eps_mode = #IE.eps_mode<ADD_SUM>} : tensor<1x1x3072xf32>, tensor<3072xf32> -> tensor<1x1x3072xf32>
    // CHECK: return [[RMS]]
}

// -----

// CHECK-LABEL: @FuseNormalizeL2PlusMultiplyToRMSWithMaxEpsMode
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x1x3072xf32>)
func.func @FuseNormalizeL2PlusMultiplyToRMSWithMaxEpsMode(%arg0: tensor<1x1x3072xf32>) -> tensor<1x1x3072xf32> {
    %cst = const.Declare tensor<1x1x3072xf32> = dense<2.0> : tensor<1x1x3072xf32>
    %0 = IE.NormalizeL2(%arg0) {axes_value = [2], eps = 1.000000e-05 : f64, eps_mode = #IE.eps_mode<MAX>} : tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    %1 = IE.Multiply(%0, %cst) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x3072xf32>, tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    return %1 : tensor<1x1x3072xf32>

    // CHECK-NOT: IE.NormalizeL2
    // CHECK-DAG: [[GAMMA:%.+]] = const.Declare tensor<3072xf32> = dense<2.000000e+00> : tensor<1x1x3072xf32>, [#const.Reshape<[3072]>]
    // CHECK: [[RMS:%.+]] = IE.RMS([[ARG0]], [[GAMMA]]) {eps = {{.+}} : f64, eps_mode = #IE.eps_mode<MAX_SUM>} : tensor<1x1x3072xf32>, tensor<3072xf32> -> tensor<1x1x3072xf32>
    // CHECK: return [[RMS]]
}

// -----

// CHECK-LABEL: @FuseNormalizeL2PlusMultiplyToRMSWithNegativeAxis
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x1x3072xf32>)
func.func @FuseNormalizeL2PlusMultiplyToRMSWithNegativeAxis(%arg0: tensor<1x1x3072xf32>) -> tensor<1x1x3072xf32> {
    %cst = const.Declare tensor<1x1x3072xf32> = dense<2.0> : tensor<1x1x3072xf32>
    %0 = IE.NormalizeL2(%arg0) {axes_value = [-1], eps = 1.000000e-05 : f64, eps_mode = #IE.eps_mode<ADD>} : tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    %1 = IE.Multiply(%0, %cst) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x3072xf32>, tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    return %1 : tensor<1x1x3072xf32>

    // CHECK-NOT: IE.NormalizeL2
    // CHECK-DAG: [[GAMMA:%.+]] = const.Declare tensor<3072xf32> = dense<2.000000e+00> : tensor<1x1x3072xf32>, [#const.Reshape<[3072]>]
    // CHECK: [[RMS:%.+]] = IE.RMS([[ARG0]], [[GAMMA]]) {eps = {{.+}} : f64, eps_mode = #IE.eps_mode<ADD_SUM>} : tensor<1x1x3072xf32>, tensor<3072xf32> -> tensor<1x1x3072xf32>
    // CHECK: return [[RMS]]
}

// -----

// CHECK-LABEL: @FuseNormalizeL2PlusMultiplyToRMSWithAxesOperand
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x1x3072xf32>)
func.func @FuseNormalizeL2PlusMultiplyToRMSWithAxesOperand(%arg0: tensor<1x1x3072xf32>) -> tensor<1x1x3072xf32> {
    %cst = const.Declare tensor<1x1x3072xf32> = dense<2.0> : tensor<1x1x3072xf32>
    %axes = const.Declare tensor<1xi64> = dense<2> : tensor<1xi64>
    %0 = IE.NormalizeL2(%arg0, %axes) {eps = 1.000000e-05 : f64, eps_mode = #IE.eps_mode<ADD>} : tensor<1x1x3072xf32>, tensor<1xi64> -> tensor<1x1x3072xf32>
    %1 = IE.Multiply(%0, %cst) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x3072xf32>, tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    return %1 : tensor<1x1x3072xf32>

    // CHECK-NOT: IE.NormalizeL2
    // CHECK-DAG: [[GAMMA:%.+]] = const.Declare tensor<3072xf32> = dense<2.000000e+00> : tensor<1x1x3072xf32>, [#const.Reshape<[3072]>]
    // CHECK: [[RMS:%.+]] = IE.RMS([[ARG0]], [[GAMMA]]) {eps = {{.+}} : f64, eps_mode = #IE.eps_mode<ADD_SUM>} : tensor<1x1x3072xf32>, tensor<3072xf32> -> tensor<1x1x3072xf32>
    // CHECK: return [[RMS]]
}

// -----

// Non-constant gamma (a graph Value, not a Const::DeclareOp) whose width already matches
// reduceSize is fused as-is into the RMS op, using the *_SUM EpsMode so no rescale is needed.
// CHECK-LABEL: @FuseNormalizeL2PlusMultiplyToRMSWithNonConstantGamma
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x1x3072xf32>, [[ARG1:%.+]]: tensor<1x1x3072xf32>)
func.func @FuseNormalizeL2PlusMultiplyToRMSWithNonConstantGamma(%arg0: tensor<1x1x3072xf32>, %arg1: tensor<1x1x3072xf32>) -> tensor<1x1x3072xf32> {
    %0 = IE.NormalizeL2(%arg0) {axes_value = [2], eps = 1.000000e-05 : f64, eps_mode = #IE.eps_mode<ADD>} : tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    %1 = IE.Multiply(%0, %arg1) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x3072xf32>, tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    return %1 : tensor<1x1x3072xf32>

    // CHECK-NOT: IE.NormalizeL2
    // CHECK: [[GAMMA:%.+]] = IE.AffineReshape([[ARG1]])
    // CHECK: [[RMS:%.+]] = IE.RMS([[ARG0]], [[GAMMA]]) {eps = {{.+}} : f64, eps_mode = #IE.eps_mode<ADD_SUM>} : tensor<1x1x3072xf32>, tensor<3072xf32> -> tensor<1x1x3072xf32>
    // CHECK: return [[RMS]]
}

// -----

// PSU_SWA uses width 5120. Reciprocal underflow is handled at runtime in generic
// FP16 RMS; both gamma forms must still fuse to SUM modes without rescaling.
// CHECK-LABEL: @FusePSUWidthWithConstantGammaFP16
// CHECK-SAME: ([[INPUT:%.+]]: tensor<1x1x5120xf16>)
func.func @FusePSUWidthWithConstantGammaFP16(%input: tensor<1x1x5120xf16>) -> tensor<1x1x5120xf16> {
    %gamma = const.Declare tensor<5120xf16> = dense<2.0> : tensor<5120xf16>
    %norm = IE.NormalizeL2(%input) {axes_value = [-1], eps = 1.1920928955078125e-7 : f64, eps_mode = #IE.eps_mode<ADD>} : tensor<1x1x5120xf16> -> tensor<1x1x5120xf16>
    %scaled = IE.Multiply(%norm, %gamma) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x5120xf16>, tensor<5120xf16> -> tensor<1x1x5120xf16>
    return %scaled : tensor<1x1x5120xf16>

    // CHECK: [[GAMMA:%.+]] = const.Declare tensor<5120xf16> = dense<2.000000e+00> : tensor<5120xf16>
    // CHECK-NEXT: [[RMS:%.+]] = IE.RMS([[INPUT]], [[GAMMA]]) {eps = 1.1920928955078125E-7 : f64, eps_mode = #IE.eps_mode<ADD_SUM>} : tensor<1x1x5120xf16>, tensor<5120xf16> -> tensor<1x1x5120xf16>
    // CHECK-NEXT: return [[RMS]]
}

// -----

// CHECK-LABEL: @FusePSUWidthWithRuntimeGammaFP16
// CHECK-SAME: ([[INPUT:%.+]]: tensor<1x1x5120xf16>, [[GAMMA:%.+]]: tensor<5120xf16>)
func.func @FusePSUWidthWithRuntimeGammaFP16(%input: tensor<1x1x5120xf16>, %gamma: tensor<5120xf16>) -> tensor<1x1x5120xf16> {
    %norm = IE.NormalizeL2(%input) {axes_value = [-1], eps = 1.1920928955078125e-7 : f64, eps_mode = #IE.eps_mode<MAX>} : tensor<1x1x5120xf16> -> tensor<1x1x5120xf16>
    %scaled = IE.Multiply(%norm, %gamma) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x5120xf16>, tensor<5120xf16> -> tensor<1x1x5120xf16>
    return %scaled : tensor<1x1x5120xf16>

    // CHECK-NEXT: [[RMS:%.+]] = IE.RMS([[INPUT]], [[GAMMA]]) {eps = 1.1920928955078125E-7 : f64, eps_mode = #IE.eps_mode<MAX_SUM>} : tensor<1x1x5120xf16>, tensor<5120xf16> -> tensor<1x1x5120xf16>
    // CHECK-NEXT: return [[RMS]]
}

// -----

// Keep constant gamma and LoRA runtime gamma fused at Muffin's generic width.
// CHECK-LABEL: @FuseMuffinWidthWithConstantGammaFP16
// CHECK-SAME: ([[INPUT:%.+]]: tensor<1x1x2048xf16>)
func.func @FuseMuffinWidthWithConstantGammaFP16(%input: tensor<1x1x2048xf16>) -> tensor<1x1x2048xf16> {
    %gamma = const.Declare tensor<2048xf16> = dense<2.0> : tensor<2048xf16>
    %norm = IE.NormalizeL2(%input) {axes_value = [-1], eps = 1.1920928955078125e-7 : f64, eps_mode = #IE.eps_mode<MAX>} : tensor<1x1x2048xf16> -> tensor<1x1x2048xf16>
    %scaled = IE.Multiply(%norm, %gamma) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x2048xf16>, tensor<2048xf16> -> tensor<1x1x2048xf16>
    return %scaled : tensor<1x1x2048xf16>

    // CHECK: [[GAMMA:%.+]] = const.Declare tensor<2048xf16> = dense<2.000000e+00> : tensor<2048xf16>
    // CHECK-NEXT: [[RMS:%.+]] = IE.RMS([[INPUT]], [[GAMMA]]) {eps = 1.1920928955078125E-7 : f64, eps_mode = #IE.eps_mode<MAX_SUM>} : tensor<1x1x2048xf16>, tensor<2048xf16> -> tensor<1x1x2048xf16>
    // CHECK-NEXT: return [[RMS]]
}

// -----

// CHECK-LABEL: @FuseMuffinWidthWithRuntimeGammaFP16
// CHECK-SAME: ([[INPUT:%.+]]: tensor<1x1x2048xf16>, [[GAMMA:%.+]]: tensor<2048xf16>)
func.func @FuseMuffinWidthWithRuntimeGammaFP16(%input: tensor<1x1x2048xf16>, %gamma: tensor<2048xf16>) -> tensor<1x1x2048xf16> {
    %norm = IE.NormalizeL2(%input) {axes_value = [-1], eps = 1.1920928955078125e-7 : f64, eps_mode = #IE.eps_mode<ADD>} : tensor<1x1x2048xf16> -> tensor<1x1x2048xf16>
    %scaled = IE.Multiply(%norm, %gamma) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x2048xf16>, tensor<2048xf16> -> tensor<1x1x2048xf16>
    return %scaled : tensor<1x1x2048xf16>

    // CHECK-NEXT: [[RMS:%.+]] = IE.RMS([[INPUT]], [[GAMMA]]) {eps = 1.1920928955078125E-7 : f64, eps_mode = #IE.eps_mode<ADD_SUM>} : tensor<1x1x2048xf16>, tensor<2048xf16> -> tensor<1x1x2048xf16>
    // CHECK-NEXT: return [[RMS]]
}

// -----

// Any intermediary op between NormalizeL2 and Multiply blocks fusion (fusion requires direct consumer).

// CHECK-LABEL: @NoFuseWhenIntermediaryOpBetweenNormalizeL2AndMultiply
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x1x3072xf32>)
func.func @NoFuseWhenIntermediaryOpBetweenNormalizeL2AndMultiply(%arg0: tensor<1x1x3072xf32>) -> tensor<1x1x3072xf32> {
    %cst_scale = const.Declare tensor<1x1x3072xf32> = dense<2.0> : tensor<1x1x3072xf32>
    %cst_fq_lo = const.Declare tensor<1xf32> = dense<-1.0> : tensor<1xf32>
    %cst_fq_hi = const.Declare tensor<1xf32> = dense<1.0> : tensor<1xf32>
    %0 = IE.NormalizeL2(%arg0) {axes_value = [2], eps = 1.000000e-05 : f64, eps_mode = #IE.eps_mode<ADD>} : tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    %1 = IE.FakeQuantize(%0, %cst_fq_lo, %cst_fq_hi, %cst_fq_lo, %cst_fq_hi) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>, levels_or_low_fp_type = 256 : i64} : tensor<1x1x3072xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32> -> tensor<1x1x3072xf32>
    %2 = IE.Multiply(%1, %cst_scale) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x3072xf32>, tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    return %2 : tensor<1x1x3072xf32>

    // CHECK: [[NORM:%.+]] = IE.NormalizeL2([[ARG0]])
    // CHECK: [[FQ:%.+]] = IE.FakeQuantize([[NORM]],
    // CHECK-NOT: IE.RMS
    // CHECK: [[MUL:%.+]] = IE.Multiply([[FQ]], {{%.+}}) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x3072xf32>, tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    // CHECK: return [[MUL]] : tensor<1x1x3072xf32>
}

// -----

// NormalizeL2 with multiple uses must not be fused.

// CHECK-LABEL: @NoFuseWhenNormalizeL2HasMultipleUses
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x1x3072xf32>)
func.func @NoFuseWhenNormalizeL2HasMultipleUses(%arg0: tensor<1x1x3072xf32>) -> (tensor<1x1x3072xf32>, tensor<1x1x3072xf32>) {
    %cst = const.Declare tensor<1x1x3072xf32> = dense<2.0> : tensor<1x1x3072xf32>
    %0 = IE.NormalizeL2(%arg0) {axes_value = [2], eps = 1.000000e-05 : f64, eps_mode = #IE.eps_mode<ADD>} : tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    %1 = IE.Multiply(%0, %cst) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x3072xf32>, tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    return %0, %1 : tensor<1x1x3072xf32>, tensor<1x1x3072xf32>

    // CHECK: [[NORM:%.+]] = IE.NormalizeL2([[ARG0]])
    // CHECK-NOT: IE.RMS
    // CHECK: [[MUL:%.+]] = IE.Multiply([[NORM]], {{%.+}}) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x1x3072xf32>, tensor<1x1x3072xf32> -> tensor<1x1x3072xf32>
    // CHECK: return [[NORM]], [[MUL]] : tensor<1x1x3072xf32>, tensor<1x1x3072xf32>
}

// -----

// NormalizeL2 reducing on a non-innermost axis must not be fused.

// CHECK-LABEL: @NoFuseWhenNotInnermostAxis
// CHECK-SAME:  ([[ARG0:%.+]]: tensor<1x3072x64xf32>)
func.func @NoFuseWhenNotInnermostAxis(%arg0: tensor<1x3072x64xf32>) -> tensor<1x3072x64xf32> {
    %cst = const.Declare tensor<1x3072x64xf32> = dense<2.0> : tensor<1x3072x64xf32>
    %0 = IE.NormalizeL2(%arg0) {axes_value = [1], eps = 1.000000e-05 : f64, eps_mode = #IE.eps_mode<ADD>} : tensor<1x3072x64xf32> -> tensor<1x3072x64xf32>
    %1 = IE.Multiply(%0, %cst) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x3072x64xf32>, tensor<1x3072x64xf32> -> tensor<1x3072x64xf32>
    return %1 : tensor<1x3072x64xf32>

    // CHECK: [[NORM:%.+]] = IE.NormalizeL2([[ARG0]])
    // CHECK-NOT: IE.RMS
    // CHECK: [[MUL:%.+]] = IE.Multiply([[NORM]], {{%.+}}) {auto_broadcast = #IE.auto_broadcast_type<NUMPY>} : tensor<1x3072x64xf32>, tensor<1x3072x64xf32> -> tensor<1x3072x64xf32>
    // CHECK: return [[MUL]] : tensor<1x3072x64xf32>
}
