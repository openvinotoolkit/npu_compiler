//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// RUN: echo '{"9297e99e995b9bc3": {"ic_tiling": 2}}' > %t.json
// RUN: env VPUX_IC_PTC_LOCATION=%t.json vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-ic-strategy-table=true" %S/ensure_nce_ops_size_requirements_ic_ptc_50XX.mlir | FileCheck %s --check-prefix=TWO --implicit-check-not=VPU.VerticalFusion --implicit-check-not=multiClusterStrategy --implicit-check-not=tilingStrategy
// RUN: echo '{"9297e99e995b9bc3": {"ic_tiling": 1}}' > %t.json
// RUN: env VPUX_IC_PTC_LOCATION=%t.json vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-ic-strategy-table=true" %S/ensure_nce_ops_size_requirements_ic_ptc_50XX.mlir > %t.one.mlir
// RUN: FileCheck %s --input-file=%t.one.mlir --check-prefix=ONE --implicit-check-not=ptc_ic_tiling
// RUN: vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements %t.one.mlir | FileCheck %s --check-prefix=ONE --implicit-check-not=ptc_ic_tiling
// RUN: echo '{}' > %t.json
// RUN: env VPUX_IC_PTC_LOCATION=%t.json vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-ic-strategy-table=true" %S/ensure_nce_ops_size_requirements_ic_ptc_50XX.mlir | FileCheck %s --check-prefix=EMPTY --implicit-check-not=ptc_ic_tiling
// RUN: echo '{"9297e99e995b9bc3": {"ic_tiling": 1024}, "68abf0ba243cfa2b": {"ic_tiling": 2}}' > %t.json
// RUN: env VPUX_IC_PTC_LOCATION=%t.json vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-ic-strategy-table=true" %S/ensure_nce_ops_size_requirements_ic_ptc_50XX.mlir 2>&1 | FileCheck %s --check-prefix=FALLBACK --implicit-check-not=ptc_ic_tiling
// RUN: echo '{"68abf0ba243cfa2b": {"ic_tiling": 1}}' > %t.json
// RUN: env VPUX_IC_PTC_LOCATION=%t.json OV_NPU_LOG_LEVEL=LOG_DEBUG vpux-opt --mlir-disable-threading --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-split-channel-for-dynamic-dequantize=true enable-ic-strategy-table=true" %S/ensure_nce_ops_size_requirements_ic_ptc_50XX.mlir 2>&1 | FileCheck %s --check-prefix=ABOVE --implicit-check-not=ptc_ic_tiling
// RUN: echo '{"9297e99e995b9bc3": {"ic_tiling": 0}}' > %t.json
// RUN: not env VPUX_IC_PTC_LOCATION=%t.json vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-ic-strategy-table=true" %S/ensure_nce_ops_size_requirements_ic_ptc_50XX.mlir 2>&1 | FileCheck %s --check-prefix=INVALID
// RUN: echo '{"9297E99E995B9BC3": {"ic_tiling": 2}}' > %t.json
// RUN: not env VPUX_IC_PTC_LOCATION=%t.json vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-ic-strategy-table=true" %S/ensure_nce_ops_size_requirements_ic_ptc_50XX.mlir 2>&1 | FileCheck %s --check-prefix=INVALID-KEY
// RUN: echo '{"9297e99e995b9bc3": {"ic_tiling": 2}}' > %t.json
// RUN: env VPUX_IC_PTC_LOCATION=%t.json vpux-opt --init-compiler="platform=NPU5020 allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-ic-strategy-table=true" %S/ensure_nce_ops_size_requirements_ic_ptc_50XX.mlir | FileCheck %s --check-prefix=NPU5020 --implicit-check-not=ptc_ic_tiling
// RUN: not env VPUX_IC_PTC_LOCATION=%t.missing vpux-opt --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-ic-strategy-table=true" %S/ensure_nce_ops_size_requirements_ic_ptc_50XX.mlir 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: env OV_NPU_LOG_LEVEL=LOG_DEBUG vpux-opt --mlir-disable-threading --init-compiler="platform=%platform% allow-custom-values=true" --ensure-nce-ops-size-requirements="enable-split-channel-for-dynamic-dequantize=true enable-ic-strategy-table=true" %S/ensure_nce_ops_size_requirements_ic_ptc_50XX.mlir 2>&1 | FileCheck %s --check-prefix=LOG
// REQUIRES: platform-NPU5010, dev-build

// TWO-LABEL: func.func @ICOnlyPTC(
// TWO-SAME: [[INPUT:%[^:]+]]:
// TWO: [[FILTER:%.+]] = VPU.PermuteCast
// TWO: VPU.Slice [[INPUT]] [0, 0, 0, 0] [1, 2560, 128, 8]
// TWO: VPU.Slice [[FILTER]] [0, 0, 0, 0] [5120, 2560, 1, 1]
// TWO: [[CONV0:%.+]] = VPU.NCE.Convolution
// TWO-SAME: ptc_ic_tiling = 2 : i64
// TWO: [[CONV1:%.+]] = VPU.NCE.Convolution
// TWO-SAME: ptc_ic_tiling = 2 : i64
// TWO: [[ADD:%.+]] = VPU.NCE.Eltwise([[CONV0]], [[CONV1]])
// TWO-NOT: VPU.NCE.Convolution
// TWO-NOT: VPU.NCE.Eltwise
// TWO: return [[ADD]]

// ONE-LABEL: func.func @ICOnlyPTC(
// ONE-SAME: [[INPUT:%[^:]+]]:
// ONE: [[FILTER:%.+]] = VPU.PermuteCast
// ONE-NOT: VPU.Slice
// ONE: [[CONV:%.+]] = VPU.NCE.Convolution([[INPUT]], [[FILTER]],
// ONE-SAME: ptc_ic_tiling = 1 : i64
// ONE-NOT: VPU.NCE.Convolution
// ONE-NOT: VPU.NCE.Eltwise
// ONE: return [[CONV]]
// ONE-LABEL: func.func @PlainFilterMatched(
// ONE: VPU.NCE.Convolution({{[^)]+}}) rawFilterShape [5120, 5120, 1, 1] {{.*}}ptc_ic_tiling = 1 : i64
// ONE-NOT: VPU.NCE.Convolution
// ONE-NOT: VPU.NCE.Eltwise
// ONE: return

// EMPTY-LABEL: func.func @ICOnlyPTC(
// EMPTY: VPU.NCE.Convolution
// EMPTY: return

// Infeasible entries (aligned capacity, hardware IC limit) fall back to the default IC split.
// FALLBACK-DAG: IC strategy table entry 9297e99e995b9bc3 (ic_tiling=1024) cannot be applied
// FALLBACK-DAG: IC strategy table entry 68abf0ba243cfa2b (ic_tiling=2) cannot be applied
// FALLBACK-LABEL: func.func @ICOnlyPTC(
// FALLBACK-COUNT-2: VPU.NCE.Convolution
// FALLBACK-NOT: VPU.NCE.Convolution
// FALLBACK: return
// FALLBACK-LABEL: func.func @DownProjectionICOnly(
// FALLBACK: VPU.NCE.Convolution
// FALLBACK: return

// An unsplit entry for a convolution above the hardware IC limit falls back to the default IC split.
// ABOVE: IC strategy table entry 68abf0ba243cfa2b (ic_tiling=1) cannot be applied
// ABOVE: IC strategy table: 1 of 1 candidate convolutions matched (0 split, 0 unsplit, 1 fallback)
// ABOVE-LABEL: func.func @DownProjectionICOnly(
// ABOVE: VPU.NCE.Convolution
// ABOVE: VPU.NCE.Convolution
// ABOVE: return

// INVALID: must specify a positive integer ic_tiling
// INVALID-KEY: IC strategy key '9297E99E995B9BC3' must be 16 lowercase hexadecimal digits

// Overrides apply on NPU5010 only, like the embedded table.
// NPU5020-LABEL: func.func @ICOnlyPTC(
// NPU5020: VPU.NCE.Convolution
// NPU5020: return
// MISSING: Cannot open IC strategy table

// LOG: [PTC] IC strategy table loaded ({{[0-9]+}} entries)
// LOG: IC strategy table: entry 9297e99e995b9bc3 splits {{.*}} into 4 IC chunks
// LOG: IC strategy table: 1 of 1 candidate convolutions matched (1 split, 0 unsplit, 0 fallback)
// LOG: IC strategy table: entry 68abf0ba243cfa2b splits {{.*}} into 14 IC chunks
// LOG: IC strategy table: 1 of 1 candidate convolutions matched (1 split, 0 unsplit, 0 fallback)
// LOG: IC strategy table: entry 9297e99e995b9bc3 splits {{.*}} into 4 IC chunks
// LOG: IC strategy table: 1 of 1 candidate convolutions matched (1 split, 0 unsplit, 0 fallback)
