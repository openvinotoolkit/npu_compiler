//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

//

#include <gtest/gtest.h>

#include "common/utils.hpp"
#include "vpux/compiler/core/attributes/dims_order.hpp"
#include "vpux/compiler/dialect/core/IR/indexed_symbol_attr.hpp"
#include "vpux/compiler/dialect/core/IR/memref_attr.hpp"
#include "vpux/compiler/dialect/core/interfaces/type_interfaces.hpp"
#include "vpux/compiler/utils/dma_transaction_utils.hpp"
#include "vpux/utils/core/range.hpp"

using namespace vpux;

namespace {

constexpr vpux::StringRef DDR_NAME = "DDR";

}  // namespace

struct DMAReductionTestParams {
    SmallVector<int64_t> dims;
    SmallVector<int64_t> strides;
    DimsOrder::StorageType storageOrder;
    std::string elementType;
    SmallVector<int64_t> expectedReducedDims;
    SmallVector<int64_t> expectedReducedStrides;
};

class DMAReductionTest : public testing::TestWithParam<DMAReductionTestParams> {};

TEST_P(DMAReductionTest, GetParams) {
    const auto params = GetParam();
    const auto dims = params.dims;
    const auto strides = params.strides;
    const auto storageOrder = params.storageOrder;
    const auto elementType = params.elementType;
    const auto expectedReducedDims = params.expectedReducedDims;
    const auto expectedReducedStrides = params.expectedReducedStrides;

    auto registry = vpux::createDialectRegistry();
    mlir::MLIRContext ctx(registry);

    const auto shape = Shape(dims);
    const auto dimsOrder = DimsOrder::fromCode(storageOrder);
    const auto orderAttr = mlir::AffineMapAttr::get(dimsOrder.toAffineMap(&ctx));
    const auto stridesAttr = getIntArrayAttr(&ctx, strides);
    const auto layout = vpux::MemRefAttr::get(orderAttr, stridesAttr,
                                              /*allocSize=*/nullptr, &ctx);

    const auto dTypeResolution = [&](mlir::StringRef typeStr) -> mlir::Type {
        if ("f16" == typeStr) {
            return mlir::Float16Type::get(&ctx);
        } else if ("u8" == typeStr) {
            return mlir::IntegerType::get(&ctx, 8, mlir::IntegerType::SignednessSemantics::Unsigned);
        } else if ("i8" == typeStr) {
            return mlir::IntegerType::get(&ctx, 8, mlir::IntegerType::SignednessSemantics::Signed);
        } else if ("u4" == typeStr) {
            return mlir::IntegerType::get(&ctx, 4, mlir::IntegerType::SignednessSemantics::Unsigned);
        } else if ("i4" == typeStr) {
            return mlir::IntegerType::get(&ctx, 4, mlir::IntegerType::SignednessSemantics::Signed);
        }
        VPUX_THROW("Unsupported dtype {0}", typeStr);
    };

    const auto memSpace = IndexedSymbolAttr::get(&ctx, DDR_NAME);
    const auto memrefType = mlir::MemRefType::get(shape.raw(), dTypeResolution(elementType), layout, memSpace);

    const auto ndType = mlir::dyn_cast<vpux::NDTypeInterface>(memrefType);

    const auto reducedDimsStrides =
            reduceDimsForDma(to_small_vector(ndType.getMemShape()), to_small_vector(ndType.getMemStrides()),
                             ndType.getElemTypeSize().count(), false);
    EXPECT_EQ(reducedDimsStrides.dims, expectedReducedDims);
    EXPECT_EQ(reducedDimsStrides.strides, expectedReducedStrides);
}

std::vector<DMAReductionTestParams> dmaReductionTestValues = {
        {// Compact, diff sizes
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{24, 12, 4, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{48},
         /*expectedReducedStrides=*/{48}},
        {// Compact, non 1 outermost dim
         /*dims=*/{3, 1, 1, 1},
         /*strides=*/{1, 1, 1, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{6},
         /*expectedReducedStrides=*/{6}},
        {// Compact, scalar transfer
         /*dims=*/{1, 1, 1, 1},
         /*strides=*/{1, 1, 1, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{2},
         /*expectedReducedStrides=*/{2}},
        {// Single stride, inner dim compact
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{48, 24, 8, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{6, 8},
         /*expectedReducedStrides=*/{96, 16}},
        {// Single stride, inner dim strided, scalar outer dims
         /*dims=*/{1, 1, 1, 3},
         /*strides=*/{6, 6, 6, 2},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{3, 2},
         /*expectedReducedStrides=*/{12, 4}},
        {// Compact stride, non 1 outermost dim
         /*dims=*/{5, 2, 3, 4},
         /*strides=*/{24, 12, 4, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{240},
         /*expectedReducedStrides=*/{240}},
        {// Single stride, non 1 outermost dim
         /*dims=*/{5, 2, 3, 4},
         /*strides=*/{48, 24, 8, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{30, 8},
         /*expectedReducedStrides=*/{480, 16}},
        {// Single stride, inner dim strided
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{48, 24, 8, 2},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{24, 2},
         /*expectedReducedStrides=*/{96, 4}},
        {// Dual stride, inner dim compact
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{64, 32, 8, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{2, 3, 8},
         /*expectedReducedStrides=*/{128, 64, 16}},
        {// Dual stride, inner dim strided
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{64, 32, 8, 2},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{2, 12, 2},
         /*expectedReducedStrides=*/{128, 64, 4}},
        {// 3 stride levels, non 1 outermost dim, inner dim compact
         /*dims=*/{5, 2, 3, 4},
         /*strides=*/{96, 32, 8, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{5, 2, 3, 8},
         /*expectedReducedStrides=*/{960, 192, 64, 16}},
        {// 4 stride levels, non 1 outermost dim, inner dim compact
         /*dims=*/{2, 5, 2, 3, 4},
         /*strides=*/{500, 96, 32, 8, 1},
         /*dimsOrder=*/0x12345,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{2, 5, 2, 3, 8},
         /*expectedReducedStrides=*/{2000, 1000, 192, 64, 16}},
        {// Single stride, inner dim compact
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{48, 24, 8, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{6, 8},
         /*expectedReducedStrides=*/{96, 16}},
        {// Single stride, 3D shape
         /*dims=*/{1, 2, 3},
         /*strides=*/{24, 8, 1},
         /*dimsOrder=*/0x123,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{2, 6},
         /*expectedReducedStrides=*/{48, 16}},
        {// Compact, diff sizes, NHWC layout
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{24, 1, 8, 2},
         /*dimsOrder=*/0x1342,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{48},
         /*expectedReducedStrides=*/{48}},
        {// Single stride, inner dim compact, NHWC layout
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{48, 1, 16, 4},
         /*dimsOrder=*/0x1342,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{12, 4},
         /*expectedReducedStrides=*/{96, 8}},
        {// Dual stride, inner dim strided, NHWC layout
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{72, 2, 24, 4},
         /*dimsOrder=*/0x1342,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{3, 8, 2},
         /*expectedReducedStrides=*/{144, 48, 4}},
        {// Compact, 4 bit
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{24, 12, 4, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"i4",
         /*expectedReducedDims=*/{12},
         /*expectedReducedStrides=*/{12}},
        {// Compact, scalar transfer
         /*dims=*/{1, 1, 1, 1},
         /*strides=*/{1, 1, 1, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"i4",
         /*expectedReducedDims=*/{1},
         /*expectedReducedStrides=*/{1}},
        {// Single stride, 4 bit, inner dim compact
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{48, 24, 8, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"i4",
         /*expectedReducedDims=*/{6, 2},
         /*expectedReducedStrides=*/{24, 4}},
        {// Single stride, 4 bit, inner dim strided
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{48, 24, 8, 2},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"i4",
         /*expectedReducedDims=*/{24, 1},
         /*expectedReducedStrides=*/{24, 1}},
        {// Dual stride, 8 bit, inner dim compact
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{64, 32, 8, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"u8",
         /*expectedReducedDims=*/{2, 3, 4},
         /*expectedReducedStrides=*/{64, 32, 8}},
        {// Single stride, 4 bit, inner dim compact
         /*dims=*/{1, 5, 308, 128},
         /*strides=*/{16515072, 589824, 128, 1},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"i4",
         /*expectedReducedDims=*/{5, 19712},
         /*expectedReducedStrides=*/{8257536, 294912}},
        {// Overlap stride, inner dim compact
         /*dims=*/{2, 1, 3, 56, 224},
         /*strides=*/{12544, 150528, 50176, 224, 1},
         /*dimsOrder=*/0x12345,
         /*elementType=*/"f16",
         /*expectedReducedDims=*/{2, 3, 25088},
         /*expectedReducedStrides=*/{50176, 25088, 100352}},
        {// 4 bit, odd inner dim padded to a byte per row: 3 nibbles at a 4 nibble row stride. The odd
         // inner dim is not a reason to reject the layout, the row stride is byte aligned.
         /*dims=*/{2, 3},
         /*strides=*/{4, 1},
         /*dimsOrder=*/0x12,
         /*elementType=*/"i4",
         /*expectedReducedDims=*/{2, 2},
         /*expectedReducedStrides=*/{4, 2}},
};

INSTANTIATE_TEST_SUITE_P(ArbitraryTest, DMAReductionTest, testing::ValuesIn(dmaReductionTestValues));

// Test for scalar tensors (rank=0) where memShape and memStrides are empty
TEST(DMAReductionScalarTest, EmptyShapeAndStrides) {
    // Scalar f16: elemSize = 16 bits, aligned to byte = 2 bytes
    {
        SmallVector<int64_t> emptyShape;
        SmallVector<vpux::Bit> emptyStrides;
        const int64_t elemSizeF16 = 16;  // f16 in bits

        const auto result = reduceDimsForDma(emptyShape, emptyStrides, elemSizeF16, false);

        EXPECT_EQ(result.dims, SmallVector<int64_t>({2}));
        EXPECT_EQ(result.strides, SmallVector<int64_t>({2}));
    }

    // Scalar u8: elemSize = 8 bits, aligned to byte = 1 byte
    {
        SmallVector<int64_t> emptyShape;
        SmallVector<vpux::Bit> emptyStrides;
        const int64_t elemSizeU8 = 8;  // u8 in bits

        const auto result = reduceDimsForDma(emptyShape, emptyStrides, elemSizeU8, false);

        EXPECT_EQ(result.dims, SmallVector<int64_t>({1}));
        EXPECT_EQ(result.strides, SmallVector<int64_t>({1}));
    }

    // Scalar i4: elemSize = 4 bits, aligned to byte = 1 byte
    {
        SmallVector<int64_t> emptyShape;
        SmallVector<vpux::Bit> emptyStrides;
        const int64_t elemSizeI4 = 4;  // i4 in bits

        const auto result = reduceDimsForDma(emptyShape, emptyStrides, elemSizeI4, false);

        EXPECT_EQ(result.dims, SmallVector<int64_t>({1}));
        EXPECT_EQ(result.strides, SmallVector<int64_t>({1}));
    }
}

class DMAReductionTestExpectFail : public testing::TestWithParam<DMAReductionTestParams> {};

TEST_P(DMAReductionTestExpectFail, GetParams) {
    const auto params = GetParam();
    const auto dims = params.dims;
    const auto strides = params.strides;
    const auto storageOrder = params.storageOrder;
    const auto elementType = params.elementType;
    const auto expectedReducedDims = params.expectedReducedDims;
    const auto expectedReducedStrides = params.expectedReducedStrides;

    auto registry = vpux::createDialectRegistry();
    mlir::MLIRContext ctx(registry);

    const auto shape = Shape(dims);
    const auto dimsOrder = DimsOrder::fromCode(storageOrder);
    const auto orderAttr = mlir::AffineMapAttr::get(dimsOrder.toAffineMap(&ctx));
    const auto stridesAttr = getIntArrayAttr(&ctx, strides);
    const auto layout = vpux::MemRefAttr::get(orderAttr, stridesAttr,
                                              /*allocSize=*/nullptr, &ctx);

    const auto dTypeResolution = [&](mlir::StringRef typeStr) -> mlir::Type {
        if ("f16" == typeStr) {
            return mlir::Float16Type::get(&ctx);
        } else if ("u8" == typeStr) {
            return mlir::IntegerType::get(&ctx, 8, mlir::IntegerType::SignednessSemantics::Unsigned);
        } else if ("i8" == typeStr) {
            return mlir::IntegerType::get(&ctx, 8, mlir::IntegerType::SignednessSemantics::Signed);
        } else if ("u4" == typeStr) {
            return mlir::IntegerType::get(&ctx, 4, mlir::IntegerType::SignednessSemantics::Unsigned);
        } else if ("i4" == typeStr) {
            return mlir::IntegerType::get(&ctx, 4, mlir::IntegerType::SignednessSemantics::Signed);
        }
        VPUX_THROW("Unsupported dtype {0}", typeStr);
    };

    const auto memSpace = IndexedSymbolAttr::get(&ctx, DDR_NAME);
    const auto memrefType = mlir::MemRefType::get(shape.raw(), dTypeResolution(elementType), layout, memSpace);

    const auto ndType = mlir::dyn_cast<vpux::NDTypeInterface>(memrefType);

    EXPECT_ANY_THROW(reduceDimsForDma(to_small_vector(ndType.getMemShape()), to_small_vector(ndType.getMemStrides()),
                                      ndType.getElemTypeSize().count(), false));
}

// To add a test that throws an error #E118627
std::vector<DMAReductionTestParams> EXPECT_THROW_DmaReductionTestValues = {
        {// Breaking case - expect throw (strides should be byte aligned)
         /*dims=*/{1, 2, 3, 4},
         /*strides=*/{72, 36, 12, 3},
         /*dimsOrder=*/0x1234,
         /*elementType=*/"i4",
         /*expectedReducedDims=*/{/*12, */ 1},
         /*expectedReducedStrides=*/{/*24, */ 2}}};

INSTANTIATE_TEST_SUITE_P(ArbitraryTest, DMAReductionTestExpectFail,
                         testing::ValuesIn(EXPECT_THROW_DmaReductionTestValues));

// The rejection of non byte aligned sub-byte strides has to be diagnosable: it is the point where
// the compiler gives up on a strided i4/u4 transfer (e.g. group-wise 4 bit weights, see
// openvinotoolkit/openvino#40409), so the message has to name the offending dim, its size and the
// stride. Otherwise the only information surfaced to the user is the generic
// "Non byte aligned stride value".
TEST(DMAReductionSubByteStrideTest, NonByteAlignedStrideIsReported) {
    auto registry = vpux::createDialectRegistry();
    mlir::MLIRContext ctx(registry);

    const auto dims = SmallVector<int64_t>{1, 2, 3, 4};
    // i4 tensor whose every step is 3 nibbles (12 bits) instead of whole bytes, i.e. the planes of
    // the tensor start mid byte. No byte addressed DMA can express this, so the innermost reduced
    // stride (12 bits) is the one reported.
    const auto strides = SmallVector<int64_t>{72, 36, 12, 3};
    const auto shape = Shape(dims);
    const auto dimsOrder = DimsOrder::fromCode(0x1234);
    const auto orderAttr = mlir::AffineMapAttr::get(dimsOrder.toAffineMap(&ctx));
    const auto stridesAttr = getIntArrayAttr(&ctx, strides);
    const auto layout = vpux::MemRefAttr::get(orderAttr, stridesAttr,
                                              /*allocSize=*/nullptr, &ctx);
    const auto elemType = mlir::IntegerType::get(&ctx, 4, mlir::IntegerType::SignednessSemantics::Signed);
    const auto memSpace = IndexedSymbolAttr::get(&ctx, DDR_NAME);
    const auto memrefType = mlir::MemRefType::get(shape.raw(), elemType, layout, memSpace);
    const auto ndType = mlir::cast<vpux::NDTypeInterface>(memrefType);

    try {
        reduceDimsForDma(to_small_vector(ndType.getMemShape()), to_small_vector(ndType.getMemStrides()),
                         ndType.getElemTypeSize().count(), false);
        ADD_FAILURE() << "Expected a non byte aligned i4 stride to be rejected";
    } catch (const vpux::Exception& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("Non byte aligned stride value"), std::string::npos) << msg;
        EXPECT_NE(msg.find("element type of 4 bits"), std::string::npos) << msg;
        EXPECT_NE(msg.find("reduced dim 0 of 2"), std::string::npos) << msg;
        EXPECT_NE(msg.find("stride 12 bits"), std::string::npos) << msg;
        EXPECT_NE(msg.find("1 byte(s) and 4 bit(s)"), std::string::npos) << msg;
    }
}
