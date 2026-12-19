//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/core/tiling.hpp"
#include "vpux/compiler/dialect/VPU/IR/dialect.hpp"

#include "vpux/compiler/dialect/VPU/IR/types.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_storage.hpp"

#include "common/utils.hpp"

#include "vpux/utils/core/small_vector.hpp"

#include <mlir/IR/MLIRContext.h>
#include <mlir/Parser/Parser.h>

#include <gtest/gtest.h>

using namespace vpux;

using VFTilingStorage = VPU::VFContainer<size_t, TileInfo>;

using MLIR_VPU_VFStorage = MLIR_UnitBase;

TEST_F(MLIR_VPU_VFStorage, VF_Container_Insert) {
    mlir::MLIRContext ctx(registry);
    ctx.loadDialect<VPU::VPUDialect>();

    VFTilingStorage storage;

    const auto axis = Shape({1, 1, 2, 1});
    const auto shape = Shape({1, 16, 2, 7});
    const auto shapeMore = Shape({1, 16, 3, 7});
    const auto offset0 = Shape({0, 0, 0, 0});
    const auto offset1 = Shape({0, 0, 2, 0});

    TileInfo tile0(shape, offset0, axis);
    TileInfo tile1(shape, offset1, axis);
    TileInfo tileMore0(shapeMore, offset0, axis);
    storage.insert(0, 0, tile0);
    storage.insert(0, 1, tile1);
    storage.insert(0, 0, tileMore0);

    // check that between two elements for same argument
    // for same VF tiles, max element was chosen
    EXPECT_TRUE(storage.get(0, 0).has_value());
    EXPECT_EQ(storage.get(0, 0).value(), tileMore0);

    // check that element for VF tile 1 was found too
    EXPECT_TRUE(storage.get(0, 1).has_value());
    EXPECT_EQ(storage.get(0, 1).value(), tile1);

    // check that there is no elements for VF tile 2
    EXPECT_FALSE(storage.get(0, 2).has_value());
}

TEST_F(MLIR_VPU_VFStorage, VF_Container_Merge) {
    mlir::MLIRContext ctx(registry);
    ctx.loadDialect<VPU::VPUDialect>();

    VFTilingStorage dst;

    const auto axis = Shape({1, 1, 2, 1});
    const auto shape = Shape({1, 16, 2, 7});
    const auto shapeMore = Shape({1, 16, 3, 7});
    const auto offset0 = Shape({0, 0, 0, 0});
    const auto offset1 = Shape({0, 0, 2, 0});

    TileInfo tile0(shape, offset0, axis);
    TileInfo tile1(shape, offset1, axis);
    TileInfo tileMore0(shapeMore, offset0, axis);

    dst.insert(0, 0, tile0);

    VFTilingStorage src;

    src.insert(0, 0, tileMore0);
    src.insert(0, 1, tile1);

    dst.merge(src);

    // check that between two elements for same argument
    // for same VF tiles, max element was chosen
    EXPECT_TRUE(dst.get(0, 0).has_value());
    EXPECT_EQ(dst.get(0, 0).value(), tileMore0);

    // check that element for VF tile 1 was found too
    EXPECT_TRUE(dst.get(0, 1).has_value());
    EXPECT_EQ(dst.get(0, 1).value(), tile1);

    // check that there is no elements for VF tile 2
    EXPECT_FALSE(dst.get(0, 2).has_value());
}

TEST_F(MLIR_VPU_VFStorage, VF_Container_InsertAvoidsRedundantCopies) {
    struct Counts {
        size_t copies = 0;
        size_t moves = 0;
    } counts;
    struct Value {
        int value;
        Counts* counts;

        Value(int value, Counts& counts): value(value), counts(&counts) {
        }
        Value(const Value& other): value(other.value), counts(other.counts) {
            ++counts->copies;
        }
        Value(Value&& other) noexcept: value(std::exchange(other.value, -1)), counts(other.counts) {
            ++counts->moves;
        }
        Value& operator=(const Value& other) {
            value = other.value;
            counts = other.counts;
            ++counts->copies;
            return *this;
        }
        Value& operator=(Value&& other) noexcept {
            value = std::exchange(other.value, -1);
            counts = other.counts;
            ++counts->moves;
            return *this;
        }
        bool operator<(const Value& other) const {
            return value < other.value;
        }
    };

    VPU::VFContainer<size_t, Value> storage;
    const Value original(10, counts);
    const auto& stored = storage.insert(0, 0, original);
    EXPECT_EQ(stored.value, 10);
    EXPECT_EQ(counts.copies, 1);
    EXPECT_EQ(counts.moves, 0);

    counts = {};
    storage.insert(0, 0, original);
    const Value smaller(5, counts);
    storage.insert(0, 0, smaller);
    EXPECT_EQ(stored.value, 10);
    EXPECT_EQ(counts.copies, 0);
    EXPECT_EQ(counts.moves, 0);

    const Value larger(20, counts);
    storage.insert(0, 0, larger);
    EXPECT_EQ(stored.value, 20);
    EXPECT_EQ(counts.copies, 1);
    EXPECT_EQ(counts.moves, 0);

    counts = {};
    const auto& moved = storage.insert(0, 1, Value(30, counts));
    EXPECT_EQ(moved.value, 30);
    EXPECT_EQ(counts.copies, 0);
    EXPECT_EQ(counts.moves, 1);

    counts = {};
    storage.insert(0, 1, Value(40, counts));
    EXPECT_EQ(moved.value, 40);
    EXPECT_EQ(counts.copies, 0);
    EXPECT_EQ(counts.moves, 1);

    counts = {};
    Value equal(40, counts);
    storage.insert(0, 1, std::move(equal));
    EXPECT_EQ(equal.value, 40);
    EXPECT_EQ(counts.copies, 0);
    EXPECT_EQ(counts.moves, 0);

    const auto* originalAddress = &stored;
    for (size_t index = 2; index < 256; ++index) {
        storage.insert(0, index, Value(50, counts));
        storage.insert(index, 0, Value(60, counts));
    }
    const auto retained = storage.getRef(0, 0);
    ASSERT_TRUE(retained.has_value());
    EXPECT_EQ(&retained->get(), originalAddress);
    EXPECT_EQ(stored.value, 20);
}

TEST_F(MLIR_VPU_VFStorage, VF_Container_InsertPreservesCustomComparator) {
    VPU::VFContainer<size_t, int, std::greater<int>> storage;
    const int original = 10;
    const auto& stored = storage.insert(0, 0, original);
    storage.insert(0, 0, 15);
    EXPECT_EQ(stored, 10);
    storage.insert(0, 0, 5);
    EXPECT_EQ(stored, 5);
    const int smaller = 3;
    storage.insert(0, 0, smaller);
    EXPECT_EQ(stored, 3);
}
