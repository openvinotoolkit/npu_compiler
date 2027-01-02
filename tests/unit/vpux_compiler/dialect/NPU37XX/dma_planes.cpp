//
// Copyright (C) 2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPUMI37XX/ops.hpp"
#include "vpux/compiler/dialect/VPURegMapped/types.hpp"
#include "vpux/compiler/init/dialects_registry.hpp"
#include "vpux/compiler/utils/types.hpp"
#include "vpux/utils/core/error.hpp"

#include <gtest/gtest.h>
#include <vpux_elf/writer.hpp>

#include <vector>

using namespace vpux;

namespace {

// A cluster reads every other element of a five-element FP16 row. Its source planes are six bytes each.
// Exercise serialization directly, even when an earlier pass can split the original copy.
void serializeSteppedCopy(const Strides& dstStrides) {
    mlir::MLIRContext ctx(createDialectRegistry());
    ctx.loadAllAvailableDialects();
    mlir::Block block;
    mlir::OpBuilder builder(&ctx);
    builder.setInsertionPointToStart(&block);
    const auto loc = builder.getUnknownLoc();
    const Shape shape{1, 2, 8, 3};
    const auto makeBuffer = [&](const Strides& strides) {
        const auto type = getMemRefType(shape, builder.getF16Type(), DimsOrder::NCHW, VPU::MemoryKind::DDR, strides);
        return block.addArgument(type, loc);
    };
    const auto src = makeBuffer(Strides{Byte(160), Byte(80), Byte(10), Byte(4)});
    const auto dst = makeBuffer(dstStrides);
    auto dma = VPUMI37XX::NNDMAOp::create(builder, loc, VPURegMapped::IndexType::get(&ctx, 0), src,
                                          mlir::ValueRange{dst}, nullptr, mlir::ValueRange{}, mlir::ValueRange{}, 0, 0,
                                          false, false, 0, VPUIP::DMAAccMode::DISABLE, nullptr);
    elf::Writer writer;
    auto* section = writer.addBinaryDataSection<uint8_t>(".text.dmaTasks");
    section->setSize(dma.getBinarySize());
    writer.prepareWriter();
    std::vector<uint8_t> storage(writer.getTotalSize());
    writer.setSectionsStartAddr(storage.data());
    dma.serialize(*section);
}

TEST(NPU37XXDMA, RejectDestinationRowLargerThanPlane) {
    // Appending a row after the width slice leaves 48 bytes of data per destination channel.
    EXPECT_THROW(serializeSteppedCopy(Strides{Byte(216), Byte(54), Byte(6), Byte(2)}), vpux::Exception);
}

TEST(NPU37XXDMA, RejectDifferentPlaneCounts) {
    // The destination needs two planes and the source needs sixteen.
    EXPECT_THROW(serializeSteppedCopy(Strides{Byte(160), Byte(80), Byte(8), Byte(2)}), vpux::Exception);
}

TEST(NPU37XXDMA, AllowCompatiblePlanes) {
    EXPECT_NO_THROW(serializeSteppedCopy(Strides{Byte(160), Byte(80), Byte(10), Byte(4)}));
}

}  // namespace
