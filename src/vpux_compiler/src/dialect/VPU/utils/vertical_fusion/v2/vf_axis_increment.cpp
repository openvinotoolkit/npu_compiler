//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vf_axis_increment.hpp"
#include "vpux/compiler/core/layers.hpp"

namespace vpux::VPU::VF::v2 {

std::unique_ptr<IVFAxisIncrement> getVFAxisIncrement(Dim axis) {
    if (axis == Dims4D::Act::C) {
        return std::make_unique<ChannelsVFAxisIncrement>();
    }

    return std::make_unique<DefaultVFAxisIncrement>();
}

}  // namespace vpux::VPU::VF::v2
