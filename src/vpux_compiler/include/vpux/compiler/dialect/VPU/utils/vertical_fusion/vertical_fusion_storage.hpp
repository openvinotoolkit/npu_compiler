//
// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/utils/core/array_ref.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>

namespace vpux {
namespace VPU {

/*
 Container for storage connection between object and information about it
 separated by VF tile

 VFKey - object (ex. block argument, operation)
 VFValue - additional information about object (ex. TileInfo)

 Compare - comparator for VFValue, storage keeps max element of info
*/
template <class VFKey, class VFValue, class Compare = std::less<VFValue>>
class VFContainer {
public:
    // constructor
    VFContainer() = default;

    // constructor with reserved size for each inner container
    VFContainer(ArrayRef<VFKey> vfKeys, int64_t reservedSize) {
        for (const auto& vfKey : vfKeys) {
            vfContainer[vfKey].reserve(reservedSize);
        }
    }

    // connection between number of tile and info
    using VFTileContainer = std::unordered_map<size_t, VFValue>;

    // pointer to container
    using UPtr = std::unique_ptr<VFContainer<VFKey, VFValue, Compare>>;

    // merge two containers, in case both containers have info
    // for same tile, max element is chosen based on comparator
    void merge(const VFContainer<VFKey, VFValue, Compare>& src);

    // insert new element in container, in case there is already
    // info for object and tile, max element is chosen based on comparator
    // returns the stored value; references remain valid across insertions
    const VFValue& insert(VFKey key, size_t tile, const VFValue& src);
    const VFValue& insert(VFKey key, size_t tile, VFValue&& src);

    // get information about object for exact tile
    std::optional<VFValue> get(VFKey key, size_t tile);

    // get information about object for exact tile without copying stored value
    std::optional<std::reference_wrapper<const VFValue>> getRef(VFKey key, size_t tile) const;

    // function returns information gathered together for all tiles
    const VFTileContainer& gatherValue(VFKey key);

    // find the first tile with same VFValue,
    std::optional<size_t> findFirstTile(VFKey key, const VFValue& value);

    // get whole inner container
    const std::unordered_map<VFKey, VFTileContainer>& getAll() const {
        return vfContainer;
    };

private:
    // inner container for storage connection
    std::unordered_map<VFKey, VFTileContainer> vfContainer;

    // comparator for elements of info
    Compare vfComparator;
};

template <class VFKey, class VFValue, class Compare>
void vpux::VPU::VFContainer<VFKey, VFValue, Compare>::merge(const VFContainer<VFKey, VFValue, Compare>& src) {
    for (auto& item : src.getAll()) {
        if (vfContainer.count(item.first) == 0) {
            vfContainer[item.first] = item.second;
        } else {
            for (auto& tileItem : item.second) {
                insert(item.first, tileItem.first, tileItem.second);
            }
        }
    }
}

template <class VFKey, class VFValue, class Compare>
const VFValue& vpux::VPU::VFContainer<VFKey, VFValue, Compare>::insert(VFKey key, size_t tile, const VFValue& src) {
    auto& tileContainer = vfContainer[key];
    auto [item, inserted] = tileContainer.try_emplace(tile, src);
    if (!inserted && vfComparator(item->second, src)) {
        item->second = src;
    }
    return item->second;
}

template <class VFKey, class VFValue, class Compare>
const VFValue& vpux::VPU::VFContainer<VFKey, VFValue, Compare>::insert(VFKey key, size_t tile, VFValue&& src) {
    auto& tileContainer = vfContainer[key];
    auto item = tileContainer.find(tile);
    if (item == tileContainer.end()) {
        return tileContainer.try_emplace(tile, std::move(src)).first->second;
    }
    if (vfComparator(item->second, src)) {
        item->second = std::move(src);
    }
    return item->second;
}

template <class VFKey, class VFValue, class Compare>
std::optional<VFValue> vpux::VPU::VFContainer<VFKey, VFValue, Compare>::get(VFKey key, size_t tile) {
    auto foundItem = vfContainer.find(key);

    if (foundItem == vfContainer.end()) {
        return std::nullopt;
    }

    auto foundTile = foundItem->second.find(tile);

    if (foundTile == foundItem->second.end()) {
        return std::nullopt;
    }

    return foundTile->second;
}

template <class VFKey, class VFValue, class Compare>
std::optional<std::reference_wrapper<const VFValue>> vpux::VPU::VFContainer<VFKey, VFValue, Compare>::getRef(
        VFKey key, size_t tile) const {
    auto foundItem = vfContainer.find(key);

    if (foundItem == vfContainer.end()) {
        return std::nullopt;
    }

    auto foundTile = foundItem->second.find(tile);

    if (foundTile == foundItem->second.end()) {
        return std::nullopt;
    }

    return std::cref(foundTile->second);
}

template <class VFKey, class VFValue, class Compare>
std::optional<size_t> vpux::VPU::VFContainer<VFKey, VFValue, Compare>::findFirstTile(VFKey key, const VFValue& value) {
    auto foundItem = vfContainer.find(key);

    if (foundItem == vfContainer.end()) {
        return std::nullopt;
    }

    std::optional<size_t> minTile = std::nullopt;
    for (const auto& tileItem : foundItem->second) {
        if (tileItem.second == value) {
            if (!minTile.has_value() || tileItem.first < minTile.value()) {
                minTile = tileItem.first;
            }
        }
    }
    return minTile;
}

template <class VFKey, class VFValue, class Compare>
const typename vpux::VPU::VFContainer<VFKey, VFValue, Compare>::VFTileContainer&
vpux::VPU::VFContainer<VFKey, VFValue, Compare>::gatherValue(VFKey key) {
    return vfContainer[key];
}

}  // namespace VPU
}  // namespace vpux
