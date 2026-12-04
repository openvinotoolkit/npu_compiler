//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

//

#include "vpux/compiler/utils/partitioner.hpp"

#include <gtest/gtest.h>

using namespace vpux;

TEST(MLIR_PartitionerTests, SimpleCases) {
    {
        Partitioner alloc(1024);
        auto addr1 = alloc.alloc(16);
        ASSERT_EQ(addr1, 0);

        auto addr2 = alloc.alloc(16);
        ASSERT_EQ(addr2, 16);

        alloc.free(addr1, 16);

        auto addr3 = alloc.alloc(8);
        ASSERT_EQ(addr3, 0);

        auto addr4 = alloc.alloc(1, 8);
        ASSERT_EQ(addr4, 8);

        alloc.free(addr4, 1);
        alloc.free(addr2, 16);

        auto addr5 = alloc.alloc(32);
        ASSERT_EQ(addr5, 8);

        auto addr6 = alloc.alloc(16);
        ASSERT_EQ(addr6, 40);

        alloc.free(addr5, 32);
        alloc.free(addr6, 16);
        alloc.free(addr3, 8);

        ASSERT_EQ(alloc.totalFreeSize(), 1024);
    }

    {
        Partitioner alloc(1024);

        auto addr1 = alloc.alloc(32);
        ASSERT_EQ(addr1, 0);

        auto addr2 = alloc.alloc(32);
        ASSERT_EQ(addr2, 32);

        alloc.free(addr1, 32);

        auto addr3 = alloc.alloc(1);
        ASSERT_EQ(addr3, 0);

        auto addr4 = alloc.alloc(1, 16);
        ASSERT_EQ(addr4, 16);

        alloc.free(addr2, 32);
        alloc.free(addr3, 1);
        alloc.free(addr4, 1);

        ASSERT_EQ(alloc.totalFreeSize(), 1024);
    }

    {
        Partitioner alloc(2);

        auto addr1 = alloc.alloc(1);
        ASSERT_EQ(addr1, 0);

        auto addr2 = alloc.alloc(1);
        ASSERT_EQ(addr2, 1);

        alloc.free(addr1, 1);
        alloc.free(addr2, 1);

        ASSERT_EQ(alloc.totalFreeSize(), 2);
    }

    {
        Partitioner alloc(3);
        auto addr1 = alloc.alloc(1);
        ASSERT_EQ(addr1, 0);
        ASSERT_EQ(alloc.gaps().size(), 1);
        alloc.free(addr1, 1);
        ASSERT_EQ(alloc.gaps().size(), 1);
    }

    {
        Partitioner alloc(3);
        auto addr1 = alloc.alloc(1);
        auto addr2 = alloc.alloc(1);
        ASSERT_EQ(addr1, 0);
        ASSERT_EQ(addr2, 1);
        ASSERT_EQ(alloc.gaps().size(), 1);
        alloc.free(addr2, 1);
        ASSERT_EQ(alloc.gaps().size(), 1);
        alloc.free(addr1, 1);
        ASSERT_EQ(alloc.gaps().size(), 1);
    }

    {
        Partitioner alloc(3);
        auto addr1 = alloc.alloc(1);
        auto addr2 = alloc.alloc(1);
        ASSERT_EQ(addr1, 0);
        ASSERT_EQ(addr2, 1);
        ASSERT_EQ(alloc.gaps().size(), 1);
        alloc.free(addr1, 1);
        ASSERT_EQ(alloc.gaps().size(), 2);
        alloc.free(addr2, 1);
        ASSERT_EQ(alloc.gaps().size(), 1);
    }

    {
        Partitioner alloc(3);
        auto addr1 = alloc.alloc(1);
        auto addr2 = alloc.alloc(1);
        auto addr3 = alloc.alloc(1);
        ASSERT_EQ(addr1, 0);
        ASSERT_EQ(addr2, 1);
        ASSERT_EQ(addr3, 2);
        ASSERT_EQ(alloc.gaps().size(), 0);
        alloc.free(addr2, 1);
        ASSERT_EQ(alloc.gaps().size(), 1);
        alloc.free(addr1, 1);
        ASSERT_EQ(alloc.gaps().size(), 1);
        alloc.free(addr3, 1);
        ASSERT_EQ(alloc.gaps().size(), 1);
    }

    {
        Partitioner alloc(3);
        auto addr1 = alloc.alloc(1);
        auto addr2 = alloc.alloc(1);
        auto addr3 = alloc.alloc(1);
        ASSERT_EQ(addr1, 0);
        ASSERT_EQ(addr2, 1);
        ASSERT_EQ(addr3, 2);
        ASSERT_EQ(alloc.gaps().size(), 0);
        alloc.free(addr1, 1);
        ASSERT_EQ(alloc.gaps().size(), 1);
        alloc.free(addr3, 1);
        ASSERT_EQ(alloc.gaps().size(), 2);
        alloc.free(addr2, 1);
        ASSERT_EQ(alloc.gaps().size(), 1);
    }

    {
        Partitioner alloc(3);
        auto addr1 = alloc.alloc(1);
        auto addr2 = alloc.alloc(1);
        auto addr3 = alloc.alloc(1);

        alloc.free(addr1, 1);
        alloc.allocFixed(addr1, 1);
        ASSERT_EQ(alloc.gaps().size(), 0);

        alloc.free(addr2, 1);
        alloc.allocFixed(addr2, 1);
        ASSERT_EQ(alloc.gaps().size(), 0);

        alloc.free(addr3, 1);
        alloc.allocFixed(addr3, 1);
        ASSERT_EQ(alloc.gaps().size(), 0);
    }

    {
        Partitioner alloc(3);
        auto addr1 = alloc.alloc(1);
        auto addr2 = alloc.alloc(1);
        auto addr3 = alloc.alloc(1);
        (void)addr3;

        alloc.free(addr2, 1);
        alloc.free(addr1, 1);
        ASSERT_EQ(alloc.totalFreeSize(), 2);
        alloc.allocFixed(addr2, 1);
        ASSERT_EQ(alloc.totalFreeSize(), 1);
    }

    {
        Partitioner alloc(3);
        auto addr = alloc.alloc(1, 1, Partitioner::Direction::Down);
        ASSERT_EQ(addr, 2);
    }

    {
        Partitioner alloc(33);
        auto addr = alloc.alloc(2, 16, Partitioner::Direction::Down);
        ASSERT_EQ(addr, 16);
    }

    {
        Partitioner alloc(3);
        alloc.allocFixed(1, 1);
        auto addr = alloc.alloc(1, 1, Partitioner::Direction::Down);
        ASSERT_EQ(addr, 2);
    }

    {
        Partitioner alloc(5);
        alloc.allocFixed(2, 1);
        auto addr = alloc.alloc(2, 2, Partitioner::Direction::Down);
        ASSERT_EQ(addr, 0);
    }

    {
        Partitioner alloc(5);
        alloc.allocFixed(2, 1);
        auto addr = alloc.alloc(4, 2, Partitioner::Direction::Down);
        ASSERT_EQ(addr, InvalidAddress);
    }

    {
        Partitioner alloc(5);
        alloc.allocFixed(1, 3);
        alloc.free(2, 1);
    }

    {
        Partitioner alloc(10);
        const auto addr1 = alloc.alloc(5);
        ASSERT_EQ(addr1, 0);
        ASSERT_EQ(alloc.gaps().size(), 1);
        const auto addr2 = alloc.alloc(5);
        ASSERT_EQ(addr2, 5);
        ASSERT_EQ(alloc.gaps().size(), 0);
        alloc.free(addr1, 5);
        ASSERT_EQ(alloc.gaps().size(), 1);
        const auto addr3 = 3;
        alloc.allocFixed(addr3, 2);
        ASSERT_EQ(alloc.gaps().size(), 1);
        alloc.free(addr2, 5);
        ASSERT_EQ(alloc.gaps().size(), 2);
        alloc.free(addr3, 2);
        ASSERT_EQ(alloc.gaps().size(), 1);
        ASSERT_EQ(alloc.gaps()[0].begin, 0);
        ASSERT_EQ(alloc.gaps()[0].end, 10);
    }
}

TEST(MLIR_PartitionerTests, AllocInRange) {
    // Buffers land in the requested bank, independently of the other bank's occupancy
    {
        Partitioner alloc(1024);
        const Partitioner::Range bank0{0, 512};
        const Partitioner::Range bank1{512, 1024};

        const auto addr1 = alloc.allocInRange(16, bank1);
        ASSERT_EQ(addr1, 512);

        const auto addr2 = alloc.allocInRange(16, bank0);
        ASSERT_EQ(addr2, 0);

        const auto addr3 = alloc.allocInRange(16, bank1);
        ASSERT_EQ(addr3, 528);

        alloc.free(addr1, 16);
        alloc.free(addr2, 16);
        alloc.free(addr3, 16);
        ASSERT_EQ(alloc.totalFreeSize(), 1024);
    }

    // Allocation fails when the buffer does not fit into the range, even though
    // the memory as a whole has enough free space
    {
        Partitioner alloc(1024);
        ASSERT_EQ(alloc.allocInRange(600, Partitioner::Range{0, 512}), InvalidAddress);
        ASSERT_EQ(alloc.totalFreeSize(), 1024);

        ASSERT_EQ(alloc.alloc(600), 0);
    }

    // Alignment is applied inside the range
    {
        Partitioner alloc(1024);
        ASSERT_EQ(alloc.allocInRange(16, Partitioner::Range{500, 600}, 64), 512);
        // Aligned address exists, but the buffer would cross the range end
        ASSERT_EQ(alloc.allocInRange(16, Partitioner::Range{600, 620}, 64), InvalidAddress);
    }

    // Direction::Down places the buffer at the end of the range, not at the end of the memory
    {
        Partitioner alloc(1024);
        ASSERT_EQ(alloc.allocInRange(16, Partitioner::Range{0, 512}, 1, Partitioner::Direction::Down), 496);
        ASSERT_EQ(alloc.allocInRange(16, Partitioner::Range{0, 512}, 1, Partitioner::Direction::Down), 480);
    }

    // Only the free portion of the range is usable
    {
        Partitioner alloc(1024);
        alloc.allocFixed(512, 64);

        ASSERT_EQ(alloc.allocInRange(64, Partitioner::Range{512, 1024}), 576);

        // Range fully covered by already allocated memory
        ASSERT_EQ(alloc.allocInRange(8, Partitioner::Range{520, 560}), InvalidAddress);
    }

    // Gaps outside of the range are ignored, including for the 'last gap has the
    // lowest priority' rule - here the only in-range gap is used despite being last
    {
        Partitioner alloc(1024);
        alloc.allocFixed(64, 64);
        ASSERT_EQ(alloc.gaps().size(), 2);

        ASSERT_EQ(alloc.allocInRange(32, Partitioner::Range{128, 1024}), 128);
    }

    // Best fit is chosen among the in-range gaps, the last one of them is kept
    // for the case when no other gap can host the buffer
    {
        Partitioner alloc(1024);
        alloc.allocFixed(16, 16);
        alloc.allocFixed(64, 32);
        ASSERT_EQ(alloc.gaps().size(), 3);  // [0, 16), [32, 64), [96, 1024)

        const Partitioner::Range range{0, 96};

        ASSERT_EQ(alloc.allocInRange(8, range), 0);
        ASSERT_EQ(alloc.allocInRange(8, range), 8);
        // First gap is exhausted, the deferred one is taken
        ASSERT_EQ(alloc.allocInRange(8, range), 32);
    }
}
