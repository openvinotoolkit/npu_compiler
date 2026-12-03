//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: vpux-opt --split-input-file --init-compiler="platform=%platform%" --one-shot-bufferize-VPU-to-VPUIP %s | FileCheck %s --check-prefixes=CHECK,CHECK-%platform%
// REQUIRES: platform-NPU5010 || platform-NPU6010

// No KV cache, no quantized K/V, matches the one statically-legal non-flash shape
// (isLegalNonFlashAttentionDMAConfig) and fits CMX: getKernelImpl picks the plain
// (non-flash) attention_dma kernel.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma.cpp", VPU.kernel_entry = "attention_dma", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMANonFlash
func.func @AttentionDMANonFlash(%q: tensor<1x12x3600x16xf16>, %k: tensor<1x12x3600x16xf16>, %v: tensor<1x12x16x3600xf16>) -> tensor<1x12x3600x16xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0>} : tensor<1x12x3600x16xf16>, tensor<1x12x3600x16xf16>, tensor<1x12x16x3600xf16>, tensor<1x1x1x1024xui8> -> tensor<1x12x3600x16xf16>
  return %output : tensor<1x12x3600x16xf16>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// pastK/pastV present (hasKvCache): getKernelImpl always routes a KV cache to attention_dma_flash,
// regardless of alignment.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashKvCache
func.func @AttentionDMAFlashKvCache(%q: tensor<1x1x16x16xf16>, %k: tensor<1x1x16x16xf16>, %v: tensor<1x1x16x16xf16>, %pastK: tensor<1x1x16x16xf16>, %pastV: tensor<1x1x16x16xf16>) -> (tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>) {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output, %presentK, %presentV = VPU.AttentionDMA(%q, %k, %v, %pastK, %pastV, %aux) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0>} : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x1x1024xui8> -> tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>
  return %output, %presentK, %presentV : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>

  // CHECK: [[RES:%.+]]:4 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0, [[RES]]#1, [[RES]]#2
}

// -----

// Quantized K (si8) with tSL == 1, a runtime seqLenK, and no mask/bias: getKernelImpl picks the
// decode-step attention_dma_flash_tsl1 kernel.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash_tsl1.cpp", VPU.kernel_entry = "attention_dma_flash_tsl1", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashQuantTsl1
func.func @AttentionDMAFlashQuantTsl1(%q: tensor<1x1x1x16xf16>, %k: tensor<1x1x16x16xsi8>, %v: tensor<1x1x16x16xf16>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x16x16xf16>) -> tensor<1x1x1x16xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0>} : tensor<1x1x1x16xf16>, tensor<1x1x16x16xsi8>, tensor<1x1x16x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x16x16xf16> -> tensor<1x1x1x16xf16>
  return %output : tensor<1x1x1x16xf16>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// tSL == 1 with seqLenK and a bias (no mask): bias is supported by attention_dma_flash_tsl1.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash_tsl1.cpp", VPU.kernel_entry = "attention_dma_flash_tsl1", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl1Bias
func.func @AttentionDMAFlashTsl1Bias(%q: tensor<1x1x1x16xf16>, %k: tensor<1x1x16x16xsi8>, %v: tensor<1x1x16x16xf16>, %bias: tensor<1x1x1x16xf16>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x16x16xf16>) -> tensor<1x1x1x16xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %bias, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0>} : tensor<1x1x1x16xf16>, tensor<1x1x16x16xsi8>, tensor<1x1x16x16xf16>, tensor<1x1x1x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x16x16xf16> -> tensor<1x1x1x16xf16>
  return %output : tensor<1x1x1x16xf16>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// tSL == 1 with a mask: not supported by TSL1, falls back to attention_dma_flash.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl1Mask
func.func @AttentionDMAFlashTsl1Mask(%q: tensor<1x1x1x16xf16>, %k: tensor<1x1x16x16xsi8>, %v: tensor<1x1x16x16xf16>, %mask: tensor<1x1x1x16xf16>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x16x16xf16>) -> tensor<1x1x1x16xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %mask, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0>} : tensor<1x1x1x16xf16>, tensor<1x1x16x16xsi8>, tensor<1x1x16x16xf16>, tensor<1x1x1x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x16x16xf16> -> tensor<1x1x1x16xf16>
  return %output : tensor<1x1x1x16xf16>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// Dynamic Q/K and V/output embedding dimensions cannot use the specialized TSL1 kernel, even with finite bounds.
// Quantized K keeps the non-flash kernel ineligible so selection falls back to general flash.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl1DynamicEmbedding
func.func @AttentionDMAFlashTsl1DynamicEmbedding(%q: tensor<1x1x1x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 1, 16]> : tensor<4xsi64>}>, %k: tensor<1x1x64x?xsi8, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}>, %v: tensor<1x1x64x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x64x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}>) -> tensor<1x1x1x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 1, 16]> : tensor<4xsi64>}> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0>} : tensor<1x1x1x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 1, 16]> : tensor<4xsi64>}>, tensor<1x1x64x?xsi8, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}>, tensor<1x1x64x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x64x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}> -> tensor<1x1x1x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 1, 16]> : tensor<4xsi64>}>
  return %output : tensor<1x1x1x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 1, 16]> : tensor<4xsi64>}>

  // CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
}

// -----

// A dynamic tSL bounded to 1 is not eligible for the specialized TSL1 kernel.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl1DynamicTsl
func.func @AttentionDMAFlashTsl1DynamicTsl(%q: tensor<1x1x?x16xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 1, 16]> : tensor<4xsi64>}>, %k: tensor<1x1x16x16xsi8>, %v: tensor<1x1x16x16xf16>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x16x16xf16>) -> tensor<1x1x?x16xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 1, 16]> : tensor<4xsi64>}> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0>} : tensor<1x1x?x16xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 1, 16]> : tensor<4xsi64>}>, tensor<1x1x16x16xsi8>, tensor<1x1x16x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x16x16xf16> -> tensor<1x1x?x16xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 1, 16]> : tensor<4xsi64>}>
  return %output : tensor<1x1x?x16xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 1, 16]> : tensor<4xsi64>}>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// Dynamic N/C and SSL are allowed when tSL and all embedding dimensions are static; bounded head counts drive the CMX estimate.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash_tsl1.cpp", VPU.kernel_entry = "attention_dma_flash_tsl1", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl1DynamicNCSsl
func.func @AttentionDMAFlashTsl1DynamicNCSsl(%q: tensor<?x?x1x16xf16, {bounds = #const.OpaqueI64Elements<[2, 4, 1, 16]> : tensor<4xsi64>}>, %k: tensor<?x?x?x16xsi8, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}>, %v: tensor<?x?x?x16xf16, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<?x?x?x16xf16, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}>) -> tensor<?x?x1x16xf16, {bounds = #const.OpaqueI64Elements<[2, 4, 1, 16]> : tensor<4xsi64>}> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0>} : tensor<?x?x1x16xf16, {bounds = #const.OpaqueI64Elements<[2, 4, 1, 16]> : tensor<4xsi64>}>, tensor<?x?x?x16xsi8, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}>, tensor<?x?x?x16xf16, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<?x?x?x16xf16, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}> -> tensor<?x?x1x16xf16, {bounds = #const.OpaqueI64Elements<[2, 4, 1, 16]> : tensor<4xsi64>}>
  return %output : tensor<?x?x1x16xf16, {bounds = #const.OpaqueI64Elements<[2, 4, 1, 16]> : tensor<4xsi64>}>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// tSL == 8 with seqLenK, no mask, no window: getKernelImpl picks attention_dma_flash_tsl8.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash_tsl8.cpp", VPU.kernel_entry = "attention_dma_flash_tsl8", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8
func.func @AttentionDMAFlashTsl8(%q: tensor<1x1x8x16xf16>, %k: tensor<1x1x16x16xsi8>, %v: tensor<1x1x16x16xf16>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x16x16xf16>) -> tensor<1x1x8x16xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0>} : tensor<1x1x8x16xf16>, tensor<1x1x16x16xsi8>, tensor<1x1x16x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x16x16xf16> -> tensor<1x1x8x16xf16>
  return %output : tensor<1x1x8x16xf16>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// tSL == 8 with a bias: still attention_dma_flash_tsl8.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash_tsl8.cpp", VPU.kernel_entry = "attention_dma_flash_tsl8", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8Bias
func.func @AttentionDMAFlashTsl8Bias(%q: tensor<1x1x8x16xf16>, %k: tensor<1x1x16x16xsi8>, %v: tensor<1x1x16x16xf16>, %bias: tensor<1x1x8x16xf16>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x16x16xf16>) -> tensor<1x1x8x16xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %bias, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0>} : tensor<1x1x8x16xf16>, tensor<1x1x16x16xsi8>, tensor<1x1x16x16xf16>, tensor<1x1x8x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x16x16xf16> -> tensor<1x1x8x16xf16>
  return %output : tensor<1x1x8x16xf16>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// tSL == 8 with a sliding-window cache of exactly 8 rows: the window fits, attention_dma_flash_tsl8.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash_tsl8.cpp", VPU.kernel_entry = "attention_dma_flash_tsl8", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8Window8
func.func @AttentionDMAFlashTsl8Window8(%q: tensor<1x1x8x16xf16>, %k: tensor<1x1x16x16xsi8>, %v: tensor<1x1x16x16xf16>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x16x16xf16>) -> tensor<1x1x8x16xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK, %kScale) {localWindowSize = 8 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0>, slidingWindowCache} : tensor<1x1x8x16xf16>, tensor<1x1x16x16xsi8>, tensor<1x1x16x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x16x16xf16> -> tensor<1x1x8x16xf16>
  return %output : tensor<1x1x8x16xf16>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// tSL == 8 with a sliding-window cache below 8 rows: the 8 new rows don't fit, falls back to attention_dma_flash.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8Window4
func.func @AttentionDMAFlashTsl8Window4(%q: tensor<1x1x8x16xf16>, %k: tensor<1x1x16x16xsi8>, %v: tensor<1x1x16x16xf16>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x16x16xf16>) -> tensor<1x1x8x16xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK, %kScale) {localWindowSize = 4 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0>, slidingWindowCache} : tensor<1x1x8x16xf16>, tensor<1x1x16x16xsi8>, tensor<1x1x16x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x16x16xf16> -> tensor<1x1x8x16xf16>
  return %output : tensor<1x1x8x16xf16>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// tSL == 8 with a mask: not supported by TSL8, falls back to attention_dma_flash.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8Mask
func.func @AttentionDMAFlashTsl8Mask(%q: tensor<1x1x8x16xf16>, %k: tensor<1x1x16x16xsi8>, %v: tensor<1x1x16x16xf16>, %mask: tensor<1x1x8x16xf16>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x16x16xf16>) -> tensor<1x1x8x16xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %mask, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0>} : tensor<1x1x8x16xf16>, tensor<1x1x16x16xsi8>, tensor<1x1x16x16xf16>, tensor<1x1x8x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x16x16xf16> -> tensor<1x1x8x16xf16>
  return %output : tensor<1x1x8x16xf16>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// Static tSL == 8, a runtime seqLenK, no mask, and a GQA group whose folded rows fit CMX:
// getKernelImpl picks the attention_dma_flash_tsl8 kernel.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash_tsl8.cpp", VPU.kernel_entry = "attention_dma_flash_tsl8", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8
func.func @AttentionDMAFlashTsl8(%q: tensor<1x4x8x64xf16>, %k: tensor<1x1x64x64xf16>, %v: tensor<1x1x64x64xf16>, %seqLenK: tensor<1x1xsi32>) -> tensor<1x4x8x64xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0>} : tensor<1x4x8x64xf16>, tensor<1x1x64x64xf16>, tensor<1x1x64x64xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32> -> tensor<1x4x8x64xf16>
  return %output : tensor<1x4x8x64xf16>

  // CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
}

// -----

// Static tSL == 8, but the GQA group folds into 256 * 8 = 2048 query rows whose Q/output/runningOut
// buffers alone exceed CMX: getKernelImpl keeps the general attention_dma_flash kernel.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8LargeGqaGroup
func.func @AttentionDMAFlashTsl8LargeGqaGroup(%q: tensor<1x256x8x256xf16>, %k: tensor<1x1x64x256xf16>, %v: tensor<1x1x64x256xf16>, %seqLenK: tensor<1x1xsi32>) -> tensor<1x256x8x256xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0>} : tensor<1x256x8x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32> -> tensor<1x256x8x256xf16>
  return %output : tensor<1x256x8x256xf16>

  // CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
}

// -----

// Static tSL == 8, 256 query heads, and a dynamic KV-head count only bounded by 256 (not statically 1):
// the worst-case-1 substitution for a dynamic KV-head count still folds to 256 * 8 = 2048 rows that
// exceed CMX, keeping attention_dma_flash. Using the bound directly instead would wrongly estimate 8 rows.
// Quantized K keeps the non-flash kernel ineligible (it would otherwise accept any bounded-dynamic shape).

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8DynamicKvHeadsBound
func.func @AttentionDMAFlashTsl8DynamicKvHeadsBound(%q: tensor<1x256x8x256xf16>, %k: tensor<1x?x64x256xsi8, {bounds = #const.OpaqueI64Elements<[1, 256, 64, 256]> : tensor<4xsi64>}>, %v: tensor<1x?x64x256xf16, {bounds = #const.OpaqueI64Elements<[1, 256, 64, 256]> : tensor<4xsi64>}>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x?x64x256xf16, {bounds = #const.OpaqueI64Elements<[1, 256, 64, 256]> : tensor<4xsi64>}>) -> tensor<1x256x8x256xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0>} : tensor<1x256x8x256xf16>, tensor<1x?x64x256xsi8, {bounds = #const.OpaqueI64Elements<[1, 256, 64, 256]> : tensor<4xsi64>}>, tensor<1x?x64x256xf16, {bounds = #const.OpaqueI64Elements<[1, 256, 64, 256]> : tensor<4xsi64>}>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x?x64x256xf16, {bounds = #const.OpaqueI64Elements<[1, 256, 64, 256]> : tensor<4xsi64>}> -> tensor<1x256x8x256xf16>
  return %output : tensor<1x256x8x256xf16>

  // CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
}

// -----

// TSL8 CMX fit boundary: this static shape exceeds NPU5010's fragmentation-aware budget, so it selects
// attention_dma_flash; the larger NPU6010 budget still fits TSL8.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-NPU5010-SAME: attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}
// CHECK-NPU6010-SAME: attributes {VPU.kernel_code = "attention_dma_flash_tsl8.cpp", VPU.kernel_entry = "attention_dma_flash_tsl8", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8FitBoundary
func.func @AttentionDMAFlashTsl8FitBoundary(%q: tensor<1x93x8x256xf16>, %k: tensor<1x1x64x256xf16>, %v: tensor<1x1x64x256xf16>, %seqLenK: tensor<1x1xsi32>) -> tensor<1x93x8x256xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0>} : tensor<1x93x8x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32> -> tensor<1x93x8x256xf16>
  return %output : tensor<1x93x8x256xf16>

  // CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
}

// -----

// One head more (752 folded rows) fits total CMX on NPU5010 but not its fragmentation-aware budget, so
// NPU5010 keeps attention_dma_flash; the larger NPU6010 CMX still fits TSL8.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-NPU5010-SAME: attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}
// CHECK-NPU6010-SAME: attributes {VPU.kernel_code = "attention_dma_flash_tsl8.cpp", VPU.kernel_entry = "attention_dma_flash_tsl8", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8OverFitBoundary
func.func @AttentionDMAFlashTsl8OverFitBoundary(%q: tensor<1x94x8x256xf16>, %k: tensor<1x1x64x256xf16>, %v: tensor<1x1x64x256xf16>, %seqLenK: tensor<1x1xsi32>) -> tensor<1x94x8x256xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0>} : tensor<1x94x8x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32> -> tensor<1x94x8x256xf16>
  return %output : tensor<1x94x8x256xf16>

  // CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
}

// -----

// Row-major si8 V cache longer than 128 keys: TSL8 also allocates the [eV x eV] DPU transpose identity
// (512 KiB at eV = 512) and the quantize staging rows. With 48 heads over one KV head they exceed the
// budget on every platform (without the identity NPU6010 would fit), so attention_dma_flash is kept.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8QuantCacheTransposeIdentity
func.func @AttentionDMAFlashTsl8QuantCacheTransposeIdentity(%q: tensor<1x48x8x512xf16>, %k: tensor<1x1x8x512xf16>, %v: tensor<1x1x8x512xf16>, %pastK: tensor<1x1x1024x512xsi8>, %pastV: tensor<1x1x1024x512xsi8>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x1x512xf16>, %vScale: tensor<1x1x1x512xf16>) -> (tensor<1x48x8x512xf16>, tensor<1x1x1024x512xsi8>, tensor<1x1x1024x512xsi8>) {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output, %presentK, %presentV = VPU.AttentionDMA(%q, %k, %v, %pastK, %pastV, %aux, %seqLenK, %kScale, %vScale) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0>} : tensor<1x48x8x512xf16>, tensor<1x1x8x512xf16>, tensor<1x1x8x512xf16>, tensor<1x1x1024x512xsi8>, tensor<1x1x1024x512xsi8>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x1x512xf16>, tensor<1x1x1x512xf16> -> tensor<1x48x8x512xf16>, tensor<1x1x1024x512xsi8>, tensor<1x1x1024x512xsi8>
  return %output, %presentK, %presentV : tensor<1x48x8x512xf16>, tensor<1x1x1024x512xsi8>, tensor<1x1x1024x512xsi8>

  // CHECK: [[RES:%.+]]:4 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0, [[RES]]#1, [[RES]]#2
}

// -----

// Transposed V (vTransposed), no cache, 164 heads over one KV head: the folded rows plus the fixed runtime
// overhead (DMA driver, sync, descriptors, DPU params) exceed the NPU5010 budget, which keeps attention_dma_flash;
// the larger NPU6010 CMX still fits TSL8.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-NPU5010-SAME: attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}
// CHECK-NPU6010-SAME: attributes {VPU.kernel_code = "attention_dma_flash_tsl8.cpp", VPU.kernel_entry = "attention_dma_flash_tsl8", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8OverheadBoundary
func.func @AttentionDMAFlashTsl8OverheadBoundary(%q: tensor<1x164x8x160xf16>, %k: tensor<1x1x64x160xf16>, %v: tensor<1x1x160x64xf16>, %seqLenK: tensor<1x1xsi32>) -> tensor<1x164x8x160xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0>, vTransposed} : tensor<1x164x8x160xf16>, tensor<1x1x64x160xf16>, tensor<1x1x160x64xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32> -> tensor<1x164x8x160xf16>
  return %output : tensor<1x164x8x160xf16>

  // CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
}

// -----

// tSL == 1 with a row-broadcast bias whose folded GQA group fits CMX: getKernelImpl picks attention_dma_flash_tsl1.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash_tsl1.cpp", VPU.kernel_entry = "attention_dma_flash_tsl1", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl1Bias
func.func @AttentionDMAFlashTsl1Bias(%q: tensor<1x4x1x64xf16>, %k: tensor<1x1x64x64xf16>, %v: tensor<1x1x64x64xf16>, %bias: tensor<1x1x1x64xf16>, %seqLenK: tensor<1x1xsi32>) -> tensor<1x4x1x64xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %bias, %aux, %seqLenK) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0>} : tensor<1x4x1x64xf16>, tensor<1x1x64x64xf16>, tensor<1x1x64x64xf16>, tensor<1x1x1x64xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32> -> tensor<1x4x1x64xf16>
  return %output : tensor<1x4x1x64xf16>

  // CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
}

// -----

// tSL == 1 with a bias, but 2048 query heads over one KV head fold into 2048 rows whose Q/output/runningOut
// buffers alone exceed CMX: getKernelImpl keeps the row-chunked attention_dma_flash kernel.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl1BiasLargeGqaGroup
func.func @AttentionDMAFlashTsl1BiasLargeGqaGroup(%q: tensor<1x2048x1x256xf16>, %k: tensor<1x1x64x256xf16>, %v: tensor<1x1x64x256xf16>, %bias: tensor<1x1x1x64xf16>, %seqLenK: tensor<1x1xsi32>) -> tensor<1x2048x1x256xf16> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %bias, %aux, %seqLenK) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0>} : tensor<1x2048x1x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x1x64xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32> -> tensor<1x2048x1x256xf16>
  return %output : tensor<1x2048x1x256xf16>

  // CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
}

// -----

// KV cache with 64 heads over one KV head: selection stays TSL8. When the runtime KV block is smaller than the
// attended window and the remainder cannot hold the 8 appended rows, the kernel moves it to the front.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash_tsl8.cpp", VPU.kernel_entry = "attention_dma_flash_tsl8", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8CacheShortTail
func.func @AttentionDMAFlashTsl8CacheShortTail(%q: tensor<1x64x8x256xf16>, %k: tensor<1x1x8x256xf16>, %v: tensor<1x1x8x256xf16>, %pastK: tensor<1x1x64x256xf16>, %pastV: tensor<1x1x64x256xf16>, %seqLenK: tensor<1x1xsi32>) -> (tensor<1x64x8x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x64x256xf16>) {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output, %presentK, %presentV = VPU.AttentionDMA(%q, %k, %v, %pastK, %pastV, %aux, %seqLenK) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0>} : tensor<1x64x8x256xf16>, tensor<1x1x8x256xf16>, tensor<1x1x8x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32> -> tensor<1x64x8x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x64x256xf16>
  return %output, %presentK, %presentV : tensor<1x64x8x256xf16>, tensor<1x1x64x256xf16>, tensor<1x1x64x256xf16>

  // CHECK: [[RES:%.+]]:4 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0, [[RES]]#1, [[RES]]#2
}

// -----

// Dynamic Q/K and V/output embedding dimensions cannot use the specialized TSL8 kernel, even with finite bounds.
// Quantized K keeps the non-flash kernel ineligible so selection falls back to general flash.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8DynamicEmbedding
func.func @AttentionDMAFlashTsl8DynamicEmbedding(%q: tensor<1x1x8x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 8, 16]> : tensor<4xsi64>}>, %k: tensor<1x1x64x?xsi8, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}>, %v: tensor<1x1x64x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x64x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}>) -> tensor<1x1x8x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 8, 16]> : tensor<4xsi64>}> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0>} : tensor<1x1x8x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 8, 16]> : tensor<4xsi64>}>, tensor<1x1x64x?xsi8, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}>, tensor<1x1x64x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x64x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 64, 16]> : tensor<4xsi64>}> -> tensor<1x1x8x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 8, 16]> : tensor<4xsi64>}>
  return %output : tensor<1x1x8x?xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 8, 16]> : tensor<4xsi64>}>

  // CHECK: VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
}

// -----

// A dynamic tSL bounded to 8 is not eligible for the specialized TSL8 kernel (it is hardcoded to 8 query rows).

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8DynamicTsl
func.func @AttentionDMAFlashTsl8DynamicTsl(%q: tensor<1x1x?x16xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 8, 16]> : tensor<4xsi64>}>, %k: tensor<1x1x16x16xsi8>, %v: tensor<1x1x16x16xf16>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<1x1x16x16xf16>) -> tensor<1x1x?x16xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 8, 16]> : tensor<4xsi64>}> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0>} : tensor<1x1x?x16xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 8, 16]> : tensor<4xsi64>}>, tensor<1x1x16x16xsi8>, tensor<1x1x16x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1x16x16xf16> -> tensor<1x1x?x16xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 8, 16]> : tensor<4xsi64>}>
  return %output : tensor<1x1x?x16xf16, {bounds = #const.OpaqueI64Elements<[1, 1, 8, 16]> : tensor<4xsi64>}>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// Dynamic N/C and SSL are allowed when tSL and all embedding dimensions are static; bounded head counts drive the CMX estimate.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash_tsl8.cpp", VPU.kernel_entry = "attention_dma_flash_tsl8", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8DynamicNCSsl
func.func @AttentionDMAFlashTsl8DynamicNCSsl(%q: tensor<?x?x8x16xf16, {bounds = #const.OpaqueI64Elements<[2, 4, 8, 16]> : tensor<4xsi64>}>, %k: tensor<?x?x?x16xsi8, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}>, %v: tensor<?x?x?x16xf16, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}>, %seqLenK: tensor<1x1xsi32>, %kScale: tensor<?x?x?x16xf16, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}>) -> tensor<?x?x8x16xf16, {bounds = #const.OpaqueI64Elements<[2, 4, 8, 16]> : tensor<4xsi64>}> {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output = VPU.AttentionDMA(%q, %k, %v, %aux, %seqLenK, %kScale) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0>} : tensor<?x?x8x16xf16, {bounds = #const.OpaqueI64Elements<[2, 4, 8, 16]> : tensor<4xsi64>}>, tensor<?x?x?x16xsi8, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}>, tensor<?x?x?x16xf16, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<?x?x?x16xf16, {bounds = #const.OpaqueI64Elements<[2, 1, 64, 16]> : tensor<4xsi64>}> -> tensor<?x?x8x16xf16, {bounds = #const.OpaqueI64Elements<[2, 4, 8, 16]> : tensor<4xsi64>}>
  return %output : tensor<?x?x8x16xf16, {bounds = #const.OpaqueI64Elements<[2, 4, 8, 16]> : tensor<4xsi64>}>

  // CHECK: [[RES:%.+]]:2 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0
}

// -----

// tSL == 1 with querySeqLen: TSL1 handles it (only an idle step, querySeqLen 0, differs).

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash_tsl1.cpp", VPU.kernel_entry = "attention_dma_flash_tsl1", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl1QuerySeqLen
func.func @AttentionDMAFlashTsl1QuerySeqLen(%q: tensor<1x1x1x16xf16>, %k: tensor<1x1x1x16xf16>, %v: tensor<1x1x1x16xf16>, %pastK: tensor<1x1x16x16xf16>, %pastV: tensor<1x1x16x16xf16>, %seqLenK: tensor<1x1xsi32>, %querySeqLen: tensor<1x1xsi32>) -> (tensor<1x1x1x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>) {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output, %presentK, %presentV = VPU.AttentionDMA(%q, %k, %v, %pastK, %pastV, %aux, %seqLenK, %querySeqLen) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1>} : tensor<1x1x1x16xf16>, tensor<1x1x1x16xf16>, tensor<1x1x1x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1xsi32> -> tensor<1x1x1x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>
  return %output, %presentK, %presentV : tensor<1x1x1x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>

  // CHECK: [[RES:%.+]]:4 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0, [[RES]]#1, [[RES]]#2
}

// -----

// tSL == 8 with querySeqLen: TSL8 does not handle a right-padded chunk, falls back to attention_dma_flash.

// CHECK-LABEL: func.func nested @builtin_AttentionDMA
// CHECK-SAME:    attributes {VPU.kernel_code = "attention_dma_flash.cpp", VPU.kernel_entry = "attention_dma_flash", VPU.kernel_name = "attention_dma", VPU.task_type = @COMPUTE}

// CHECK-LABEL: @AttentionDMAFlashTsl8QuerySeqLen
func.func @AttentionDMAFlashTsl8QuerySeqLen(%q: tensor<1x1x8x16xf16>, %k: tensor<1x1x8x16xf16>, %v: tensor<1x1x8x16xf16>, %pastK: tensor<1x1x16x16xf16>, %pastV: tensor<1x1x16x16xf16>, %seqLenK: tensor<1x1xsi32>, %querySeqLen: tensor<1x1xsi32>) -> (tensor<1x1x8x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>) {
  %aux = VPU.Empty : tensor<1x1x1x1024xui8>
  %output, %presentK, %presentV = VPU.AttentionDMA(%q, %k, %v, %pastK, %pastV, %aux, %seqLenK, %querySeqLen) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1>} : tensor<1x1x8x16xf16>, tensor<1x1x8x16xf16>, tensor<1x1x8x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x1x1024xui8>, tensor<1x1xsi32>, tensor<1x1xsi32> -> tensor<1x1x8x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>
  return %output, %presentK, %presentV : tensor<1x1x8x16xf16>, tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>

  // CHECK: [[RES:%.+]]:4 = VPUIP.SW.Kernel {{.*}} @VPU.SW::@builtin_AttentionDMA
  // CHECK: return [[RES]]#0, [[RES]]#1, [[RES]]#2
}
