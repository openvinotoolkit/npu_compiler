//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_axis_increment.hpp"

#include <memory>

namespace vpux::VPU::VF::v1 {

/*
 Class defines functions to operate with channels dimension,
 tiles values are picked from the factors of the axis length
*/
class ChannelsVFAxisIncrement : public ChannelsVFAxisIncrementBase {
public:
    /*
     Get median value between two values
    */
    int64_t getMiddleValue(int64_t min, int64_t max) const override;

    /*
     Increase the value of tiles, not exceeding the limit
    */
    void increasedValue(int64_t& value, int64_t limit) const override;

    /*
     Decrease the value of tiles, not exceeding the limit
    */
    void decreasedValue(int64_t& value, int64_t limit) const override;
};

/*
   Find right class to calculate changes for each axis for VF,
   channels tiling number is restricted to factors of the axis length
*/
std::unique_ptr<IVFAxisIncrement> getVFAxisIncrement(Dim axis);

}  // namespace vpux::VPU::VF::v1
