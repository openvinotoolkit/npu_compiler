//
// Copyright (C) 2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/dialect/VPUIP/utils/utils.hpp"
#include "vpux/compiler/dialect/config/IR/utils.hpp"
#include "vpux/compiler/utils/dma_limits.hpp"
#include "vpux/compiler/utils/types.hpp"

namespace vpux::VPUIP {

// Memory dimensions with a gap below them, from minor to major. A dimension of size one is never stepped over, so its
// stride is ignored.
inline SmallVector<int64_t> getStrideBreaks(NDTypeInterface type) {
    const auto shape = type.getMemShape();
    const auto strides = type.getMemStrides();

    SmallVector<int64_t> breaks;
    auto compactStride = type.getElemTypeSize();
    for (int64_t ind = type.getRank() - 1; ind >= 0; --ind) {
        const auto dim = MemDim(ind);
        if (shape[dim] == 1) {
            continue;
        }
        if (strides[dim] != compactStride) {
            breaks.push_back(ind);
        }
        compactStride = strides[dim] * shape[dim];
    }
    return breaks;
}

// NPU37XX has a single plane count for both sides of a DMA and at most two strides per side. When one side needs two
// strides, a gap farther out on the other side cannot be represented.
inline bool needsPlaneSplit(mlir::Value input, mlir::Value output, config::ArchKind arch) {
    if (!config::isArchVPUX3XXX(arch)) {
        return false;
    }

    const auto src = getStrideBreaks(mlir::cast<NDTypeInterface>(VPUIP::extractDataType(input)));
    const auto dst = getStrideBreaks(mlir::cast<NDTypeInterface>(VPUIP::extractDataType(output)));
    const size_t maxStrides = VPUIP::DMA::getEngineLimits(arch).getMaxStrideCount();
    if (src.size() > maxStrides || dst.size() > maxStrides) {
        return true;
    }
    if (src.empty() || dst.empty()) {
        return false;
    }
    return (src.size() > 1 && src.back() > dst.back()) || (dst.size() > 1 && dst.back() > src.back());
}

}  // namespace vpux::VPUIP
