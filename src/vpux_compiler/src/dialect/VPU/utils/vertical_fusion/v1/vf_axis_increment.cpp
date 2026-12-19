//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v1/vf_axis_increment.hpp"
#include "vpux/compiler/core/layers.hpp"
#include "vpux/compiler/utils/factors.hpp"
#include "vpux/utils/core/range.hpp"

namespace vpux::VPU::VF::v1 {

int64_t ChannelsVFAxisIncrement::getMiddleValue(int64_t min, int64_t max) const {
    auto factors = getFactorsList(max);
    if (factors.empty()) {
        return min;
    }

    for (int64_t i = factors.size() / 2; i >= 0; --i) {
        auto value = factors[i];

        if (value.first > min && value.first < max) {
            return value.first;
        }
    }

    return min;
}

void ChannelsVFAxisIncrement::increasedValue(int64_t& value, int64_t limit) const {
    auto factors = getFactorsList(limit);
    if (factors.empty()) {
        return;
    }
    // Search the tiling numbers ascending
    // In factor list, seconds are smaller than firsts
    for (auto factor : factors) {
        if (factor.second > value && factor.second < limit) {
            value = factor.second;
            return;
        }
    }
    for (auto factor : reverse(factors)) {
        if (factor.first > value && factor.first < limit) {
            value = factor.first;
            return;
        }
    }
}

void ChannelsVFAxisIncrement::decreasedValue(int64_t& value, int64_t limit) const {
    auto factors = getFactorsList(value);
    if (factors.empty()) {
        return;
    }
    for (auto factor : factors) {
        if (factor.first < value && factor.first > limit) {
            value = factor.first;
            break;
        }
    }
}

std::unique_ptr<IVFAxisIncrement> getVFAxisIncrement(Dim axis) {
    if (axis == Dims4D::Act::C) {
        return std::make_unique<ChannelsVFAxisIncrement>();
    }

    return std::make_unique<DefaultVFAxisIncrement>();
}

}  // namespace vpux::VPU::VF::v1
