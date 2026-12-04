//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common/utils.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/dpu.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops_interfaces.hpp"
#include "vpux/compiler/dialect/VPU/utils/precomputed_strategy_table_cache.hpp"
#include "vpux/compiler/dialect/VPU/utils/singleton_cache.hpp"
#include "vpux/compiler/dialect/config/IR/utils.hpp"
#include "vpux/compiler/utils/attributes.hpp"

#include <llvm/Support/JSON.h>
#include <mlir/Parser/Parser.h>

#include <gtest/gtest.h>

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <regex>
#include <string>
#include <vector>

namespace vpux::VPU {
uint64_t computeOpStrategyHash(mlir::Operation* op, StringRef device, int64_t numTiles);
}  // namespace vpux::VPU

namespace {

// ── Minimal PTC binary builder ─────────────────────────────────────────────────
// Layout matches the format documented in precomputed_strategy_table_cache.cpp:
//   [PtcHeader 16B][HT: ht_slots × uint32][PtcRecord × n_entries 64B]

constexpr char kMagic[4] = {'V', 'P', 'X', 'T'};
constexpr uint16_t kVersion = 2;
constexpr uint16_t kNoneU16 = 0xFFFFu;
constexpr uint32_t kEmptySlot = 0xFFFFFFFFu;

template <typename T>
void writeLE(std::vector<uint8_t>& buf, size_t offset, T val) {
    std::memcpy(buf.data() + offset, &val, sizeof(T));
}

std::string toHexKey(uint64_t hash) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016" PRIx64, hash);
    return buf;
}

struct TestRecord {
    uint64_t key;
    uint16_t spatialIdx = kNoneU16;
    int32_t temporal[5] = {};
    uint32_t icTiling = 0;
};

std::vector<uint8_t> buildPtcBuffer(const std::vector<TestRecord>& records) {
    const uint32_t n = static_cast<uint32_t>(records.size());
    uint32_t htSlots = 2;
    while (htSlots < 2 * n) {
        htSlots <<= 1;
    }

    const size_t hdrSz = 16;
    const size_t htSz = htSlots * 4;
    std::vector<uint8_t> buf(hdrSz + htSz + n * 64, 0);

    std::memcpy(buf.data(), kMagic, 4);
    writeLE<uint16_t>(buf, 4, kVersion);
    writeLE<uint32_t>(buf, 8, n);
    writeLE<uint32_t>(buf, 12, htSlots);

    for (uint32_t i = 0; i < htSlots; ++i) {
        writeLE<uint32_t>(buf, hdrSz + i * 4, kEmptySlot);
    }

    for (uint32_t i = 0; i < n; ++i) {
        const auto& r = records[i];
        const size_t base = hdrSz + htSz + i * 64;

        writeLE<uint64_t>(buf, base + 0, r.key);
        writeLE<uint16_t>(buf, base + 8, r.spatialIdx);
        writeLE<uint16_t>(buf, base + 10, kNoneU16);  // pipeline_idx (unused)
        for (int d = 0; d < 5; ++d) {
            writeLE<int32_t>(buf, base + 16 + d * 4, r.temporal[d]);
        }
        writeLE<uint32_t>(buf, base + 36, r.icTiling);

        // Insert into hash table with linear probing.
        uint32_t probe = static_cast<uint32_t>(r.key) & (htSlots - 1u);
        while (true) {
            uint32_t slot;
            std::memcpy(&slot, buf.data() + hdrSz + probe * 4, 4);
            if (slot == kEmptySlot) {
                writeLE<uint32_t>(buf, hdrSz + probe * 4, i);
                break;
            }
            probe = (probe + 1u) & (htSlots - 1u);
        }
    }
    return buf;
}

// 1x16x16x16 convolution with a 1x1 kernel; no pre-assigned strategies.
constexpr vpux::StringLiteral kTestIR = R"(
    #NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
    module @test attributes {config.platform = #config.platform<NPU5010>} {
        config.Resources 3 of @NCE {
            config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
        }
        func.func @main(%arg0:    tensor<1x16x16x16xf16, {order = #NHWC}>,
                        %weights: tensor<16x16x1x1xf16,  {order = #NHWC}>,
                        %wt:      tensor<16x1x1x4xsi32>)
              -> tensor<1x16x16x16xf16, {order = #NHWC}> {
            %0 = VPU.NCE.Convolution(%arg0, %weights, %wt)
                rawFilterShape [16, 16, 1, 1]
                {
                    resultSegmentSizes = array<i32: 1, 0, 0, 0>,
                    ppe = #VPU.PPEStub<>,
                    pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
                    strides = [1, 1]
                } : tensor<1x16x16x16xf16, {order = #NHWC}>,
                   tensor<16x16x1x1xf16,  {order = #NHWC}>,
                   tensor<16x1x1x4xsi32>
              -> tensor<1x16x16x16xf16, {order = #NHWC}>
            return %0 : tensor<1x16x16x16xf16, {order = #NHWC}>
        }
    })";

// Parses kTestIR and returns the first NCE op found, or nullptr on failure.
mlir::Operation* parseAndGetNceOp(mlir::MLIRContext& ctx, mlir::OwningOpRef<mlir::ModuleOp>& module,
                                  mlir::func::FuncOp& func) {
    module = mlir::parseSourceString<mlir::ModuleOp>(kTestIR, &ctx);
    if (!module) {
        return nullptr;
    }
    func = module->lookupSymbol<mlir::func::FuncOp>("main");
    if (!func) {
        return nullptr;
    }

    mlir::Operation* nceOp = nullptr;
    func->walk([&](mlir::Operation* op) {
        if (mlir::isa<vpux::VPU::NCEOpInterface>(op)) {
            nceOp = op;
            return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
    });
    return nceOp;
}

}  // namespace

using PtcBinaryTest = vpux::VPU::arch50xx::UnitTest;

TEST_F(PtcBinaryTest, InvalidBuffer_NoCrash) {
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::func::FuncOp func;
    mlir::Operation* nceOp = parseAndGetNceOp(ctx, module, func);
    ASSERT_TRUE(nceOp != nullptr);

    const std::vector<uint8_t> tiny = {0x00, 0x01};
    vpux::VPU::applyPrecomputedStrategyTableBinary(tiny, func, vpux::Logger::global());

    EXPECT_FALSE(nceOp->hasAttr(vpux::VPU::pinnedStrategy));
}

TEST_F(PtcBinaryTest, EmptyTable_AllMiss) {
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::func::FuncOp func;
    mlir::Operation* nceOp = parseAndGetNceOp(ctx, module, func);
    ASSERT_TRUE(nceOp != nullptr);

    const auto buf = buildPtcBuffer({});
    vpux::VPU::applyPrecomputedStrategyTableBinary(buf, func, vpux::Logger::global());

    EXPECT_FALSE(nceOp->hasAttr(vpux::VPU::pinnedStrategy));
}

TEST_F(PtcBinaryTest, Hit_TemporalTiling) {
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::func::FuncOp func;
    mlir::Operation* nceOp = parseAndGetNceOp(ctx, module, func);
    ASSERT_TRUE(nceOp != nullptr);

    const auto device = vpux::config::stringifyArchKind(vpux::config::getArch(func.getOperation())).str();
    TestRecord rec;
    rec.key = vpux::VPU::computeOpStrategyHash(nceOp, device, /*numTiles=*/3);
    rec.temporal[0] = 2;

    const auto buf = buildPtcBuffer({rec});
    vpux::VPU::applyPrecomputedStrategyTableBinary(buf, func, vpux::Logger::global());

    EXPECT_TRUE(nceOp->hasAttr(vpux::VPU::pinnedStrategy));
    EXPECT_TRUE(nceOp->hasAttr("tilingStrategy"));
}

TEST_F(PtcBinaryTest, Hit_SpatialStrategy) {
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::func::FuncOp func;
    mlir::Operation* nceOp = parseAndGetNceOp(ctx, module, func);
    ASSERT_TRUE(nceOp != nullptr);

    const auto targetStrategy = vpux::VPU::MultiClusterStrategy::SplitOverHeight;
    const auto device = vpux::config::stringifyArchKind(vpux::config::getArch(func.getOperation())).str();

    TestRecord rec;
    rec.key = vpux::VPU::computeOpStrategyHash(nceOp, device, /*numTiles=*/3);
    rec.spatialIdx = static_cast<uint16_t>(static_cast<uint32_t>(targetStrategy));

    const auto buf = buildPtcBuffer({rec});
    vpux::VPU::applyPrecomputedStrategyTableBinary(buf, func, vpux::Logger::global());

    EXPECT_TRUE(nceOp->hasAttr(vpux::VPU::pinnedStrategy));
    auto clusteredOp = mlir::dyn_cast<vpux::VPU::ClusteredOpInterface>(nceOp);
    ASSERT_TRUE(clusteredOp);
    ASSERT_TRUE(clusteredOp.getMultiClusterStrategy().has_value());
    EXPECT_EQ(clusteredOp.getMultiClusterStrategy().value(), targetStrategy);
}

// An IC chunk count is consumed by EnsureNCEOpsSizeRequirements only: the main table must not pin anything for it.
TEST_F(PtcBinaryTest, ICTilingOnly_NotPinned) {
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::func::FuncOp func;
    mlir::Operation* nceOp = parseAndGetNceOp(ctx, module, func);
    ASSERT_TRUE(nceOp != nullptr);

    const auto device = vpux::config::stringifyArchKind(vpux::config::getArch(func.getOperation())).str();
    TestRecord rec;
    rec.key = vpux::VPU::computeOpStrategyHash(nceOp, device, /*numTiles=*/3);
    rec.icTiling = 4;

    const auto buf = buildPtcBuffer({rec});
    vpux::VPU::applyPrecomputedStrategyTableBinary(buf, func, vpux::Logger::global());

    EXPECT_FALSE(nceOp->hasAttr(vpux::VPU::pinnedStrategy));
    EXPECT_FALSE(nceOp->hasAttr("tilingStrategy"));
}

// ── createPrecomputedStrategyTableJSON tests ──────────────────────────────────

using PtcJsonTest = vpux::VPU::arch50xx::UnitTest;

// An op with no tiling strategy must not produce any entry.
TEST_F(PtcJsonTest, NoStrategy_NoEntry) {
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::func::FuncOp func;
    mlir::Operation* nceOp = parseAndGetNceOp(ctx, module, func);
    ASSERT_TRUE(nceOp != nullptr);

    llvm::json::Value tableJson(nullptr);
    vpux::VPU::createPrecomputedStrategyTableJSON(tableJson, func);

    const auto* obj = tableJson.getAsObject();
    ASSERT_TRUE(obj != nullptr);
    EXPECT_TRUE(obj->empty());
}

// An op with only multiClusterStrategy (no temporal tiling) must not produce an
// entry: the table only covers ops decided to need temporal tiling.
TEST_F(PtcJsonTest, SpatialOnlyStrategy_NoEntry) {
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::func::FuncOp func;
    mlir::Operation* nceOp = parseAndGetNceOp(ctx, module, func);
    ASSERT_TRUE(nceOp != nullptr);

    // Set only a spatial (multi-cluster) strategy; leave tilingStrategy unset.
    auto* attrCtx = nceOp->getContext();
    nceOp->setAttr("multiClusterStrategy",
                   vpux::VPU::MultiClusterStrategyAttr::get(attrCtx, vpux::VPU::MultiClusterStrategy::SplitOverHeight));

    llvm::json::Value tableJson(nullptr);
    vpux::VPU::createPrecomputedStrategyTableJSON(tableJson, func);

    const auto* obj = tableJson.getAsObject();
    ASSERT_TRUE(obj != nullptr);
    EXPECT_TRUE(obj->empty());
}

// An op with tilingStrategy set must produce one entry whose key matches the hash.
TEST_F(PtcJsonTest, TemporalStrategy_ProducesEntry) {
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::func::FuncOp func;
    mlir::Operation* nceOp = parseAndGetNceOp(ctx, module, func);
    ASSERT_TRUE(nceOp != nullptr);

    // Set a minimal tiling strategy ([2] = split along N into 2 tiles).
    auto tileAttr = vpux::getIntArrayAttr(&ctx, vpux::SmallVector<int64_t>{2});
    nceOp->setAttr("tilingStrategy", tileAttr);

    llvm::json::Value tableJson(nullptr);
    vpux::VPU::createPrecomputedStrategyTableJSON(tableJson, func);

    const auto* obj = tableJson.getAsObject();
    ASSERT_TRUE(obj != nullptr);
    EXPECT_EQ(obj->size(), 1u);

    // Key must be the exact FNV-1a hash of the op, not just a well-formed hex string.
    const auto device = vpux::config::stringifyArchKind(vpux::config::getArch(func.getOperation())).str();
    const auto expectedKey = toHexKey(vpux::VPU::computeOpStrategyHash(nceOp, device, /*numTiles=*/3));
    const auto& [hexKey, entry] = *obj->begin();
    EXPECT_EQ(hexKey, expectedKey);
    const auto* entryObj = entry.getAsObject();
    ASSERT_TRUE(entryObj != nullptr);
    EXPECT_TRUE(entryObj->find(vpux::VPU::ptcTemporalTiling.str()) != entryObj->end());
    EXPECT_TRUE(entryObj->find(vpux::VPU::ptcSpatialTiling.str()) != entryObj->end());
    EXPECT_TRUE(entryObj->find(vpux::VPU::ptcPipelineMode.str()) != entryObj->end());
}

// Round-trip: JSON key must match the hash used by the binary reader, so that
// applying the built binary pins the op that produced the JSON entry.
TEST_F(PtcJsonTest, RoundTrip_JsonKeyMatchesBinaryHash) {
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::func::FuncOp func;
    mlir::Operation* nceOp = parseAndGetNceOp(ctx, module, func);
    ASSERT_TRUE(nceOp != nullptr);

    // Assign a temporal strategy.
    auto tileAttr = vpux::getIntArrayAttr(&ctx, vpux::SmallVector<int64_t>{2});
    nceOp->setAttr("tilingStrategy", tileAttr);

    llvm::json::Value tableJson(nullptr);
    vpux::VPU::createPrecomputedStrategyTableJSON(tableJson, func);

    const auto* obj = tableJson.getAsObject();
    ASSERT_TRUE(obj != nullptr);
    ASSERT_EQ(obj->size(), 1u);

    const auto& hexKey = obj->begin()->first;

    // Parse the hex key back and compare to the direct hash.
    uint64_t parsedKey = 0;
    ASSERT_FALSE(llvm::StringRef(hexKey).getAsInteger(16, parsedKey));
    const auto device = vpux::config::stringifyArchKind(vpux::config::getArch(func.getOperation())).str();
    const uint64_t directHash = vpux::VPU::computeOpStrategyHash(nceOp, device, /*numTiles=*/3);
    EXPECT_EQ(parsedKey, directHash);
}

// ── Embedded IC strategy table tests ──────────────────────────────────────────

namespace {

// Source JSON of the embedded binary table (npu50xx_precomputed_ic_strategy.json), embedded into this test binary.
#include <ic_strategy_table_json.hpp.inc>

llvm::StringRef icStrategyTableSourceJSON() {
    return llvm::StringRef(IC_STRATEGY_TABLE_JSON, IC_STRATEGY_TABLE_JSON_SIZE);
}

// Parses a shape written like the main table's "(1, 5120, 64, 8)"; returns an empty vector if malformed.
std::vector<int64_t> parseShape(llvm::StringRef text) {
    std::vector<int64_t> dims;
    if (!text.consume_front("(") || !text.consume_back(")")) {
        return {};
    }
    llvm::SmallVector<llvm::StringRef> parts;
    text.split(parts, ',');
    for (const auto part : parts) {
        int64_t dim = 0;
        if (part.trim().getAsInteger(10, dim)) {
            return {};
        }
        dims.push_back(dim);
    }
    return dims;
}

std::string joinDims(llvm::ArrayRef<int64_t> dims) {
    std::string out;
    for (const auto dim : dims) {
        out += (out.empty() ? "" : "x") + std::to_string(dim);
    }
    return out;
}

// 1x1, stride-1, unpadded f16 NHWC convolution, as matched by the first EnsureNCEOpsSizeRequirements.
std::string buildICTableEntryIR(llvm::ArrayRef<int64_t> input, llvm::ArrayRef<int64_t> filter,
                                llvm::ArrayRef<int64_t> output) {
    const auto in = "tensor<" + joinDims(input) + "xf16, {order = #NHWC}>";
    const auto w = "tensor<" + joinDims(filter) + "xf16, {order = #NHWC}>";
    const auto out = "tensor<" + joinDims(output) + "xf16, {order = #NHWC}>";
    const auto oc = std::to_string(filter[0]);
    const auto ic = std::to_string(filter[1]);
    const auto wt = "tensor<" + oc + "x1x1x4xsi32>";
    return R"(
    #NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
    module @ic attributes {config.platform = #config.platform<NPU5010>} {
        config.Resources 3 of @NCE {
            config.MemoryResource 1473536 bytes of @CMX_NN {config.bandwidth = 64 : i64, config.derateFactor = 1.000000e+00 : f64}
        }
        func.func @main(%arg0: )" +
           in + ", %arg1: " + w + ", %arg2: " + wt + ") -> " + out + R"( {
            %0 = VPU.NCE.Convolution(%arg0, %arg1, %arg2) rawFilterShape [)" +
           oc + ", " + ic + R"(, 1, 1] {
                    resultSegmentSizes = array<i32: 1, 0, 0, 0>,
                    ppe = #VPU.PPEStub<>,
                    pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
                    strides = [1, 1]
                } : )" +
           in + ", " + w + ", " + wt + " -> " + out + R"(
            return %0 : )" +
           out + R"(
        }
    })";
}

}  // namespace

using ICStrategyTableTest = vpux::VPU::arch50xx::UnitTest;

TEST_F(ICStrategyTableTest, EmbeddedTable_Loads) {
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::func::FuncOp func;
    ASSERT_TRUE(parseAndGetNceOp(ctx, module, func) != nullptr);

    EXPECT_FALSE(vpux::VPU::loadICStrategyTable(func).empty());
    EXPECT_EQ(&vpux::VPU::loadICStrategyTable(func), &vpux::VPU::loadICStrategyTable(func));
}

// The embedded binary must hold exactly the entries of its source JSON: the .ptc is regenerated from the JSON with
// tools/precomputed-strategy-table/convert_precomputed_strategy_table.py, and a stale binary would apply old counts.
TEST_F(ICStrategyTableTest, EmbeddedTable_MatchesSourceJSON) {
    mlir::OwningOpRef<mlir::ModuleOp> module;
    mlir::func::FuncOp func;
    ASSERT_TRUE(parseAndGetNceOp(ctx, module, func) != nullptr);

    auto parsed = llvm::json::parse(icStrategyTableSourceJSON());
    ASSERT_TRUE(static_cast<bool>(parsed)) << llvm::toString(parsed.takeError());
    const auto* root = parsed->getAsObject();
    ASSERT_TRUE(root != nullptr);

    const auto& table = vpux::VPU::loadICStrategyTable(func);
    EXPECT_EQ(table.size(), root->size());
    for (const auto& [key, value] : *root) {
        SCOPED_TRACE(key.str());
        const auto* entry = value.getAsObject();
        ASSERT_TRUE(entry != nullptr);
        const auto it = table.find(key.str());
        ASSERT_TRUE(it != table.end());
        EXPECT_EQ(it->second, entry->getInteger("ic_tiling").value_or(-1));
    }
}

// A key that is not the descriptor hash of its own descriptor can never match and would be silently ignored. The
// descriptor fields use the main table's format; the fields other than the shapes must describe the IR built here.
TEST_F(ICStrategyTableTest, EmbeddedTable_KeysMatchDescriptors) {
    const auto jsonText = icStrategyTableSourceJSON();
    ASSERT_FALSE(jsonText.empty());
    auto parsed = llvm::json::parse(jsonText);
    ASSERT_TRUE(static_cast<bool>(parsed)) << llvm::toString(parsed.takeError());
    const auto* root = parsed->getAsObject();
    ASSERT_TRUE(root != nullptr);
    ASSERT_FALSE(root->empty());

    for (const auto& [key, value] : *root) {
        SCOPED_TRACE(key.str());
        const auto* entry = value.getAsObject();
        ASSERT_TRUE(entry != nullptr);
        const std::pair<llvm::StringRef, llvm::StringRef> fixedFields[] = {
                {"op_type", "VPU.NCE.Convolution"},
                {"input1_layout", "NHWC"},
                {"input1_element_type", "f16"},
                {"input2_layout", "NHWC"},
                {"input2_element_type", "f16"},
                {"output_layout", "NHWC"},
                {"output_element_type", "f16"},
                {"strides", "(1, 1)"},
                {"padding", "(0, 0, 0, 0)"},
                {"device", "NPU50XX"},
                {"engine", "SCL"},
        };
        for (const auto& [field, expected] : fixedFields) {
            EXPECT_EQ(entry->getString(field).value_or("<missing>"), expected) << field.str();
        }
        EXPECT_EQ(entry->getInteger("num_tiles").value_or(-1), 3);

        const auto input = parseShape(entry->getString("input1_shape").value_or(""));
        const auto filter = parseShape(entry->getString("input2_shape").value_or(""));
        const auto output = parseShape(entry->getString("output_shape").value_or(""));
        ASSERT_TRUE(input.size() == 4 && filter.size() == 4 && output.size() == 4);

        auto module = mlir::parseSourceString<mlir::ModuleOp>(buildICTableEntryIR(input, filter, output), &ctx);
        ASSERT_TRUE(module);
        auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
        ASSERT_TRUE(func);
        auto convOps = func.getOps<vpux::VPU::NCEConvolutionOp>();
        ASSERT_FALSE(convOps.empty());
        EXPECT_EQ(vpux::VPU::getOpStrategyHashKey(*convOps.begin()), key.str());
    }
}

// llvm::json silently keeps the last of duplicated keys, so count the keys in the raw text.
TEST_F(ICStrategyTableTest, EmbeddedTable_NoDuplicateKeys) {
    const auto jsonText = icStrategyTableSourceJSON().str();
    auto parsed = llvm::json::parse(jsonText);
    ASSERT_TRUE(static_cast<bool>(parsed)) << llvm::toString(parsed.takeError());
    const auto* root = parsed->getAsObject();
    ASSERT_TRUE(root != nullptr);

    const std::regex keyPattern(R"re("[0-9a-f]{16}"\s*:)re");
    const auto numRawKeys =
            std::distance(std::sregex_iterator(jsonText.begin(), jsonText.end(), keyPattern), std::sregex_iterator());
    EXPECT_EQ(static_cast<size_t>(numRawKeys), root->size());
}

// The binary IC table keeps the records with a chunk count; records of the main table (ic_tiling 0) are ignored.
TEST(ICStrategyTableBinaryTest, DecodesICTilingRecords) {
    TestRecord icRecord;
    icRecord.key = 0x9297e99e995b9bc3;
    icRecord.icTiling = 4;
    TestRecord strategyRecord;
    strategyRecord.key = 0x0123456789abcdef;
    strategyRecord.spatialIdx = 1;
    const auto buf = buildPtcBuffer({icRecord, strategyRecord});

    vpux::VPU::PrecomputedStrategyTable table;
    table.setBuiltinICTable(buf.data(), buf.size());
    const auto& icTable = table.getICTable();
    ASSERT_EQ(icTable.size(), 1u);
    EXPECT_EQ(icTable.lookup(toHexKey(icRecord.key)), 4);
}

// An invalid embedded table is ignored with a warning, like the main table: no IC strategy, no failure.
TEST(ICStrategyTableBinaryTest, InvalidBuffer_EmptyTable) {
    const std::vector<uint8_t> tiny = {0x00, 0x01};
    vpux::VPU::PrecomputedStrategyTable table;
    table.setBuiltinICTable(tiny.data(), tiny.size());
    EXPECT_TRUE(table.getICTable().empty());
}

class ICStrategyTableNPU5020Test : public NPUSpecific_UnitTest {
public:
    ICStrategyTableNPU5020Test(): NPUSpecific_UnitTest(vpux::config::Platform::NPU5020) {
    }
};

TEST_F(ICStrategyTableNPU5020Test, NoEmbeddedTable) {
    EXPECT_TRUE(vpux::VPU::getPrecomputedStrategyTable(&ctx).getBuiltinICTable().empty());
}
