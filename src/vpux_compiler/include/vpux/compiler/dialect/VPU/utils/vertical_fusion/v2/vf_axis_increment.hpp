//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_axis_increment.hpp"

#include <memory>

namespace vpux::VPU::VF::v2 {

/*
 Channels dimension follows the default step-by-one change of tiles,
 only the tiles limit differs from the spatial dimensions
*/
using ChannelsVFAxisIncrement = ChannelsVFAxisIncrementBase;

/*
   Find right class to calculate changes for each axis for VF,
   channels tiling number is not restricted to factors of the axis length
*/
std::unique_ptr<IVFAxisIncrement> getVFAxisIncrement(Dim axis);

}  // namespace vpux::VPU::VF::v2
