//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/IR/ops/data_movement.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/reduce.hpp"
#include "vpux/compiler/dialect/VPU/transforms/passes.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/minimal_vf_scheduling.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/reduction_merge_tiling_policy.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_cache.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vertical_fusion_config.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/v2/vf_cost_strategy_factory.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vf_tiling_strategy.hpp"
#include "vpux/compiler/init/hw_strategy_registry.hpp"
#include "vpux/compiler/utils/attributes.hpp"

#include "common/utils.hpp"

#include <mlir/IR/MLIRContext.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Pass/PassManager.h>

#include <gtest/gtest.h>

#include <string>

using namespace vpux;

namespace {

// ReduceSum has no accumulator operand, so accumulation requests are recorded for verification
SmallVector<std::pair<mlir::Operation*, mlir::Value>>& recordedAccumulators() {
    static SmallVector<std::pair<mlir::Operation*, mlir::Value>> accumulators;
    return accumulators;
}

// No production operation declares reduction dims yet. The test model makes the reduced axes of ReduceSum
// reduction dims, so the generic reduction tiling logic can be checked on an operation which reduces N.
struct TestReductionVFModel final :
        VPU::VerticalFusionOpInterface::ExternalModel<TestReductionVFModel, VPU::ReduceSumOp> {
    DimArr getReductionDims(mlir::Operation* op) const {
        auto reduceOp = mlir::cast<VPU::ReduceSumOp>(op);
        DimArr dims;
        for (auto axis : parseIntArrayAttr<int64_t>(reduceOp.getAxesValue())) {
            dims.push_back(Dim(axis));
        }
        return dims;
    }

    void setReductionAccumulator(mlir::Operation* op, mlir::Value accumulator) const {
        recordedAccumulators().emplace_back(op, accumulator);
    }
};

constexpr llvm::StringLiteral producerAndReductionIR = R"(
#GNHWC = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3, d4, d2)>
#NCDHW = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
#map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1, d3)>

module @test {
    func.func @main(%arg0: tensor<4x1x64x1x1xf16, {order = #GNHWC}>, %arg1: tensor<4x64x64x1x1xf16, {order = #GNHWC}>)
            -> @RESULT_TYPES@ {
        %cst = const.Declare tensor<1x64x1x1x4xsi32> = dense<0> : tensor<1x64x1x1x4xsi32>
        %0 = VPU.VerticalFusion (%arg0 as %a0: tensor<4x1x64x1x1xf16, {order = #GNHWC}>,
                                 %arg1 as %a1: tensor<4x64x64x1x1xf16, {order = #GNHWC}>,
                                 %cst as %a2: tensor<1x64x1x1x4xsi32>)
                attributes {tilingStrategy = @PRODUCER_TILING@} -> tensor<4x1x64x1x1xf16, {order = #GNHWC}> {
            %2 = VPU.NCE.MatMul(%a0, %a1, %a2) rawFilterShape [4, 64, 64, 1, 1] {
                    pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
                    ppe = #VPU.PPEStub<>, resultSegmentSizes = array<i32: 1, 0, 0, 0>, strides = [1, 1]}
                -> tensor<4x1x64x1x1xf16, {order = #GNHWC}>
            VPU.Yield %2
        }
        %1 = VPU.VerticalFusion (%0 as %b0: tensor<4x1x64x1x1xf16, {order = #GNHWC}>)
                attributes {tilingStrategy = @REDUCTION_TILING@} -> tensor<1x64x1x1xf16> {
            %2 = VPU.PermuteCast(%b0) {dst_order = #NCDHW, mem_perm = #map}
                : tensor<4x1x64x1x1xf16, {order = #GNHWC}> -> tensor<4x1x64x1x1xf16>
            %3 = VPU.AffineReshape(%2) {dim_mapping = [[0], [0], [1], [2], [3]], shape_value = [4, 64, 1, 1]}
                : tensor<4x1x64x1x1xf16> -> tensor<4x64x1x1xf16>
            %4 = VPU.@REDUCE_OP@(%3) {axes_value = [0], keep_dims} : tensor<4x64x1x1xf16> -> tensor<1x64x1x1xf16>
            VPU.Yield %4
        }
        return @RESULTS@
    }
}
)";

struct ReductionIRParams {
    std::string producerTiling = "[2, 1, 1, 1, 1]";
    std::string reductionTiling = "[1, 1, 1, 1]";
    std::string reduceOp = "ReduceSum";
    bool producerHasExtraUser = false;
};

std::string makeReductionIR(const ReductionIRParams& params) {
    std::string ir = producerAndReductionIR.str();
    const auto replace = [&](StringRef token, StringRef value) {
        for (auto pos = ir.find(token.str()); pos != std::string::npos; pos = ir.find(token.str())) {
            ir.replace(pos, token.size(), value.str());
        }
    };
    replace("@PRODUCER_TILING@", params.producerTiling);
    replace("@REDUCTION_TILING@", params.reductionTiling);
    replace("@REDUCE_OP@", params.reduceOp);
    if (params.producerHasExtraUser) {
        replace("@RESULT_TYPES@", "(tensor<1x64x1x1xf16>, tensor<4x1x64x1x1xf16, {order = #GNHWC}>)");
        replace("@RESULTS@", "%1, %0 : tensor<1x64x1x1xf16>, tensor<4x1x64x1x1xf16, {order = #GNHWC}>");
    } else {
        replace("@RESULT_TYPES@", "tensor<1x64x1x1xf16>");
        replace("@RESULTS@", "%1 : tensor<1x64x1x1xf16>");
    }
    return ir;
}

}  // namespace

class MLIR_VPU_VFReductionTiling : public MLIR_UnitBase {
public:
    MLIR_VPU_VFReductionTiling() {
        VPU::registerStrategies(registry, platform);
        auto interfacesRegistry = createInterfacesRegistry(platform);
        interfacesRegistry->registerInterfaces(registry);
        VPU::initializeSingletons(registry, platform);
        registry.addExtension(+[](mlir::MLIRContext* ctx, VPU::VPUDialect*) {
            VPU::ReduceSumOp::attachInterface<TestReductionVFModel>(*ctx);
        });

        ctx.appendDialectRegistry(registry);
        ctx.loadDialect<VPU::VPUDialect>();
    }

protected:
    mlir::OwningOpRef<mlir::ModuleOp> parse(const ReductionIRParams& params) {
        const auto ir = makeReductionIR(params);
        auto module = mlir::parseSourceString<mlir::ModuleOp>(ir, &ctx);
        if (module.get() == nullptr) {
            return nullptr;
        }

        mlir::PassManager pm(module.get()->getName(), mlir::OpPassManager::Nesting::Implicit);
        VPU::buildInitCompilerPipeline(pm, VPU::InitCompilerOptions(platform, config::CompilationMode::DefaultHW),
                                       Logger::global());
        if (mlir::failed(pm.run(module.get()))) {
            return nullptr;
        }
        return module;
    }

    // Returns {producer VF, reduction VF}
    static std::pair<VPU::VerticalFusionOp, VPU::VerticalFusionOp> getVFOps(mlir::ModuleOp module) {
        SmallVector<VPU::VerticalFusionOp> vfOps;
        module.walk([&](VPU::VerticalFusionOp vfOp) {
            vfOps.push_back(vfOp);
        });
        VPUX_THROW_UNLESS(vfOps.size() == 2, "Expected two VF ops, got {0}", vfOps.size());
        return {vfOps[0], vfOps[1]};
    }

    static mlir::Operation* getLastOp(VPU::VerticalFusionOp vfOp) {
        return vfOp.getBody()->getTerminator()->getOperand(0).getDefiningOp();
    }

    static constexpr auto platform = config::Platform::NPU5010;
    mlir::MLIRContext ctx;
};

TEST_F(MLIR_VPU_VFReductionTiling, ReductionDimsAreTakenFromInterface) {
    auto module = parse({});
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());
    auto* reduceOp = getLastOp(reductionVF);
    auto* matmulOp = getLastOp(producerVF);

    EXPECT_EQ(VPU::getTiledReductionDims(reduceOp, {2, 1, 1, 1}), DimArr{Dims4D::Act::N});
    EXPECT_TRUE(VPU::requiresTemporaryBuffer(reduceOp, {2, 2, 1, 1}));
    EXPECT_FALSE(VPU::requiresTemporaryBuffer(reduceOp, {1, 2, 1, 1}));
    // Operations without declared reduction dims are never reduction-tiled
    EXPECT_FALSE(VPU::requiresTemporaryBuffer(matmulOp, {2, 1, 1, 1, 1}));

    EXPECT_EQ(VPU::getReductionIterationShape(reduceOp), Shape({4, 64, 1, 1}));

    const Shape tileShape{2, 32, 1, 1};
    const Shape tileOffsets{2, 32, 0, 0};
    const Shape tileAxis{2, 2, 1, 1};
    TileInfo reductionTile(tileShape, tileOffsets, tileAxis);
    EXPECT_TRUE(VPU::isReductionTile(reduceOp, reductionTile));

    const auto outputTile = VPU::getReductionOutputTile(reduceOp, reductionTile);
    EXPECT_EQ(outputTile.shape, Shape({1, 32, 1, 1}));
    EXPECT_EQ(outputTile.offsets, Shape({0, 32, 0, 0}));
    EXPECT_EQ(outputTile.axis, Shape({1, 2, 1, 1}));
    EXPECT_FALSE(VPU::isReductionTile(reduceOp, outputTile));
}

TEST_F(MLIR_VPU_VFReductionTiling, ReductionTilesOfOneOutputSliceAreConsecutive) {
    const Shape tileShape{2, 32, 1, 1};
    const Shape tileAxis{2, 2, 1, 1};
    const auto makeTile = [&](int64_t groupOffset, int64_t channelOffset) {
        const Shape offsets{groupOffset, channelOffset, 0, 0};
        return TileInfo(tileShape, offsets, tileAxis);
    };
    OutputTiling tiles{makeTile(0, 0), makeTile(0, 32), makeTile(2, 0), makeTile(2, 32)};

    VPU::sortReductionTiles(tiles, DimArr{Dims4D::Act::N});

    const SmallVector<std::pair<int64_t, int64_t>> expectedOffsets{{0, 0}, {2, 0}, {0, 32}, {2, 32}};
    ASSERT_EQ(tiles.size(), expectedOffsets.size());
    for (const auto& [tile, expected] : llvm::zip_equal(tiles, expectedOffsets)) {
        EXPECT_EQ(tile.offsets[Dims4D::Act::N], expected.first);
        EXPECT_EQ(tile.offsets[Dims4D::Act::C], expected.second);
    }
}

TEST_F(MLIR_VPU_VFReductionTiling, ReductionTilesSplitReducedOperand) {
    auto module = parse({});
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());
    std::ignore = producerVF;
    auto* reduceOp = getLastOp(reductionVF);

    const Shape strategy{2, 2, 1, 1};
    const auto tiles = VPU::fillReductionTiles(reduceOp, ArrayRef(reduceOp), strategy, [](mlir::Operation*) {
        return false;
    });
    ASSERT_TRUE(mlir::succeeded(tiles));
    ASSERT_EQ(tiles->size(), 4u);

    const SmallVector<std::pair<int64_t, int64_t>> expectedOffsets{{0, 0}, {2, 0}, {0, 32}, {2, 32}};
    for (const auto& [tile, expected] : llvm::zip_equal(tiles.value(), expectedOffsets)) {
        EXPECT_EQ(tile.shape, Shape({2, 32, 1, 1}));
        EXPECT_EQ(tile.axis, Shape({2, 2, 1, 1}));
        EXPECT_EQ(tile.offsets[Dims4D::Act::N], expected.first);
        EXPECT_EQ(tile.offsets[Dims4D::Act::C], expected.second);
    }
}

TEST_F(MLIR_VPU_VFReductionTiling, PolicyMatchesExclusiveProducerOfReducedOperand) {
    auto module = parse({});
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());

    VPU::VF::v2::VFCacheAnalysis cache(reductionVF.getOperation());
    VPU::VF::v2::VFConfig prevConfig(producerVF, cache);
    VPU::VF::v2::VFConfig currentConfig(reductionVF, cache);
    VPU::VF::v2::ReductionMergeTilingPolicy policy(/*enableVerticalFusionPipelining=*/true, Logger::global(), cache);

    EXPECT_EQ(policy.getPolicyType(), VPU::VF::v2::MergeTilingPolicyType::Reduction);
    EXPECT_TRUE(policy.match(prevConfig, currentConfig));
    EXPECT_FALSE(policy.hasFallbackSplits());
}

TEST_F(MLIR_VPU_VFReductionTiling, PolicySkipsAlreadyReductionTiledVF) {
    ReductionIRParams params;
    params.reductionTiling = "[2, 1, 1, 1]";
    auto module = parse(params);
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());

    VPU::VF::v2::VFCacheAnalysis cache(reductionVF.getOperation());
    VPU::VF::v2::VFConfig prevConfig(producerVF, cache);
    VPU::VF::v2::VFConfig currentConfig(reductionVF, cache);
    VPU::VF::v2::ReductionMergeTilingPolicy policy(true, Logger::global(), cache);

    EXPECT_FALSE(policy.match(prevConfig, currentConfig));
}

TEST_F(MLIR_VPU_VFReductionTiling, PolicySkipsSharedProducer) {
    ReductionIRParams params;
    params.producerHasExtraUser = true;
    auto module = parse(params);
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());

    VPU::VF::v2::VFCacheAnalysis cache(reductionVF.getOperation());
    VPU::VF::v2::VFConfig prevConfig(producerVF, cache);
    VPU::VF::v2::VFConfig currentConfig(reductionVF, cache);
    VPU::VF::v2::ReductionMergeTilingPolicy policy(true, Logger::global(), cache);

    // Partial results of the producer must not be visible to its other users
    EXPECT_FALSE(policy.match(prevConfig, currentConfig));
}

TEST_F(MLIR_VPU_VFReductionTiling, PolicySkipsOperationWithoutReductionDims) {
    ReductionIRParams params;
    params.reduceOp = "ReduceMax";
    auto module = parse(params);
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());

    VPU::VF::v2::VFCacheAnalysis cache(reductionVF.getOperation());
    VPU::VF::v2::VFConfig prevConfig(producerVF, cache);
    VPU::VF::v2::VFConfig currentConfig(reductionVF, cache);
    VPU::VF::v2::ReductionMergeTilingPolicy policy(true, Logger::global(), cache);

    EXPECT_FALSE(policy.match(prevConfig, currentConfig));
}

TEST_F(MLIR_VPU_VFReductionTiling, PolicySplitsAndTileCountsFollowReductionDim) {
    auto module = parse({});
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());

    VPU::VF::v2::VFCacheAnalysis cache(reductionVF.getOperation());
    VPU::VF::v2::VFConfig prevConfig(producerVF, cache);
    VPU::VF::v2::VFConfig currentConfig(reductionVF, cache);
    VPU::VF::v2::ReductionMergeTilingPolicy policy(true, Logger::global(), cache);

    const auto splits = policy.getSplits({}, DimArr{Dims4D::Act::N, Dims4D::Act::C}, currentConfig, {}, {});
    ASSERT_FALSE(splits.empty());
    EXPECT_EQ(splits.front(), (VPU::VF::v2::VFSplit{{Dims4D::Act::N, std::nullopt}}));
    for (const auto& split : splits) {
        // Every candidate tiles the reduction dim and searches its tile count
        auto reductionIt = split.find(Dims4D::Act::N);
        ASSERT_TRUE(reductionIt != split.end());
        EXPECT_FALSE(reductionIt->second.has_value());
    }

    const VPU::VF::v2::VFSplit reductionSplit{{Dims4D::Act::N, std::nullopt}};
    const SmallVector<int64_t> currentTiling{1, 1, 1, 1};
    const SmallVector<int64_t> prevTiling{2, 1, 1, 1, 1};
    const SmallVector<int64_t> untiledPrev{1, 1, 1, 1, 1};
    // The producer group tiling is back-inferred through the view ops to the reduction dim
    EXPECT_EQ(policy.getMinimumNumber(Dims4D::Act::N, reductionSplit, currentTiling, prevTiling, currentConfig,
                                      prevConfig, /*linkNumber=*/0),
              2);
    // No reduction split is forced when the producer is not tiled
    EXPECT_EQ(policy.getMinimumNumber(Dims4D::Act::N, reductionSplit, currentTiling, untiledPrev, currentConfig,
                                      prevConfig, 0),
              1);
    EXPECT_EQ(policy.getMinimumNumber(Dims4D::Act::C, reductionSplit, currentTiling, prevTiling, currentConfig,
                                      prevConfig, 0),
              1);
    // The reduction tile count is limited by the reduced operand size, not by the [1, C, 1, 1] output
    EXPECT_EQ(policy.getMaximalNumber(Dims4D::Act::N, reductionSplit, currentConfig), 4);
}

namespace {

// Stores reduction tiles of the reduction operation: two group batches for each of two output channel slices
std::unique_ptr<VPU::TilingOperationStorage> makeReductionTileStorage(mlir::Operation* reduceOp) {
    auto storage = std::make_unique<VPU::TilingOperationStorage>();
    const Shape inputShape{2, 32, 1, 1};
    const Shape inputAxis{2, 2, 1, 1};
    const Shape outputShape{1, 32, 1, 1};
    const Shape outputAxis{1, 2, 1, 1};
    const SmallVector<std::pair<int64_t, int64_t>> groupAndChannelOffsets{{0, 0}, {2, 0}, {0, 32}, {2, 32}};
    for (const auto& [index, offsets] : llvm::enumerate(groupAndChannelOffsets)) {
        const Shape inputOffsets{offsets.first, offsets.second, 0, 0};
        const Shape outputOffsets{0, offsets.second, 0, 0};
        storage->insert(reduceOp, index,
                        VPU::VFOperationTiling(
                                InputTiling(SmallVector<TileInfo>{TileInfo(inputShape, inputOffsets, inputAxis)}),
                                TileInfo(outputShape, outputOffsets, outputAxis)));
    }
    return storage;
}

}  // namespace

TEST_F(MLIR_VPU_VFReductionTiling, OnlyLastReductionTileOfOutputSliceIsFinal) {
    auto module = parse({});
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());
    auto* reduceOp = getLastOp(reductionVF);
    auto* matmulOp = getLastOp(producerVF);

    const auto storage = makeReductionTileStorage(reduceOp);
    // Tiles 0 and 2 are partial results of the channel slices finished by tiles 1 and 3
    EXPECT_FALSE(VPU::isFinalOutputTile(reduceOp, storage, 0));
    EXPECT_TRUE(VPU::isFinalOutputTile(reduceOp, storage, 1));
    EXPECT_FALSE(VPU::isFinalOutputTile(reduceOp, storage, 2));
    EXPECT_TRUE(VPU::isFinalOutputTile(reduceOp, storage, 3));

    // Operations without reduction dims always produce final values
    EXPECT_TRUE(VPU::isFinalOutputTile(matmulOp, storage, 0));
}

TEST_F(MLIR_VPU_VFReductionTiling, SchedulingReservesReductionAccumulator) {
    auto module = parse({});
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());
    std::ignore = producerVF;
    auto* reduceOp = getLastOp(reductionVF);

    VPU::VF::v2::VFCacheAnalysis cache(reductionVF.getOperation());
    VPU::VF::v2::VFConfig reductionConfig(reductionVF, cache);
    VPU::VF::v2::MinimalRequirementsVFScheduling scheduling(
            Logger::global(), true, VPU::VF::v2::VFCostStrategyFactory::create(VFMergeCostMode::PERFORMANCE));

    // The partial [1, 32, 1, 1] f16 result stays in CMX between group batches
    const auto reductionStorage = makeReductionTileStorage(reduceOp);
    EXPECT_EQ(scheduling.getReductionAccumulatorSize(reductionConfig, reductionStorage), Byte(64));

    // Channel tiling produces final results in every tile, so nothing is reserved
    auto channelStorage = std::make_unique<VPU::TilingOperationStorage>();
    const Shape inputShape{4, 32, 1, 1};
    const Shape outputShape{1, 32, 1, 1};
    const Shape axis{1, 2, 1, 1};
    for (auto index : irange(2)) {
        const Shape inputOffsets{0, 32 * index, 0, 0};
        const Shape outputOffsets{0, 32 * index, 0, 0};
        channelStorage->insert(
                reduceOp, index,
                VPU::VFOperationTiling(InputTiling(SmallVector<TileInfo>{TileInfo(inputShape, inputOffsets, axis)}),
                                       TileInfo(outputShape, outputOffsets, axis)));
    }
    EXPECT_EQ(scheduling.getReductionAccumulatorSize(reductionConfig, channelStorage), Byte(0));
}

TEST_F(MLIR_VPU_VFReductionTiling, VfTilingSelectsStrategyByReductionTiling) {
    auto module = parse({});
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());
    const SmallVector<mlir::Operation*> reductionOutputs{getLastOp(reductionVF)};
    const SmallVector<mlir::Operation*> producerOutputs{getLastOp(producerVF)};

    auto reductionImpl = VPU::createVFTilingStrategy(reductionVF, reductionOutputs, {2, 1, 1, 1});
    EXPECT_EQ(reductionImpl->getName(), "ReductionVFTilingStrategy");

    auto channelImpl = VPU::createVFTilingStrategy(reductionVF, reductionOutputs, {1, 2, 1, 1});
    EXPECT_EQ(channelImpl->getName(), "DefaultVFTilingStrategy");

    // Group tiling of an operation without reduction dims is ordinary output tiling
    auto producerImpl = VPU::createVFTilingStrategy(producerVF, producerOutputs, {2, 1, 1, 1, 1});
    EXPECT_EQ(producerImpl->getName(), "DefaultVFTilingStrategy");
}

TEST_F(MLIR_VPU_VFReductionTiling, VfTilingStrategiesSelectLoopCoordinateTile) {
    auto module = parse({});
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());
    auto* reduceOp = getLastOp(reductionVF);
    auto* matmulOp = getLastOp(producerVF);

    const Shape inputShape{2, 64, 1, 1};
    const Shape inputOffsets{2, 0, 0, 0};
    const Shape inputAxis{2, 1, 1, 1};
    const Shape outputShape{1, 64, 1, 1};
    const VPU::VFOperationTiling tiling{
            InputTiling(SmallVector<TileInfo>{TileInfo(inputShape, inputOffsets, inputAxis)}), TileInfo(outputShape)};

    VPU::DefaultVFTilingStrategy defaultImpl;
    EXPECT_EQ(defaultImpl.getLoopCoordinateTile(reduceOp, tiling).offsets, Shape({0, 0, 0, 0}));

    // Reduction tiles share the output tile, so the reduced operand tile identifies the iteration
    VPU::ReductionVFTilingStrategy reductionImpl(reduceOp);
    EXPECT_EQ(reductionImpl.getLoopCoordinateTile(reduceOp, tiling).offsets, inputOffsets);
    EXPECT_EQ(reductionImpl.getLoopCoordinateTile(matmulOp, tiling).offsets, Shape({0, 0, 0, 0}));
}

TEST_F(MLIR_VPU_VFReductionTiling, ReductionStrategyChainsTilesOfOneOutputSlice) {
    auto module = parse({});
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());
    auto* reduceOp = getLastOp(reductionVF);
    auto* matmulOp = getLastOp(producerVF);

    mlir::OpBuilder builder(reduceOp);
    auto* firstSlice0 = builder.clone(*reduceOp);
    auto* secondSlice0 = builder.clone(*reduceOp);
    auto* firstSlice1 = builder.clone(*reduceOp);

    const SmallVector<Shape> slice0Offsets{Shape({0, 0, 0, 0})};
    const SmallVector<Shape> slice1Offsets{Shape({0, 32, 0, 0})};

    recordedAccumulators().clear();
    VPU::ReductionVFTilingStrategy reductionImpl(reduceOp);
    reductionImpl.onTileCreated(reduceOp, firstSlice0, slice0Offsets);
    reductionImpl.onTileCreated(matmulOp, matmulOp, slice0Offsets);
    reductionImpl.onTileCreated(reduceOp, secondSlice0, slice0Offsets);
    reductionImpl.onTileCreated(reduceOp, firstSlice1, slice1Offsets);

    // Only the second tile of the first output slice continues a reduction
    ASSERT_EQ(recordedAccumulators().size(), 1u);
    EXPECT_EQ(recordedAccumulators().front().first, secondSlice0);
    EXPECT_EQ(recordedAccumulators().front().second, firstSlice0->getResult(0));
    recordedAccumulators().clear();

    // The last accumulators of the output slices are concatenated by their offsets
    builder.setInsertionPointAfter(reductionVF);
    const auto results = reductionImpl.buildResults(builder, reductionVF, {}, {});
    ASSERT_EQ(results.size(), 1u);
    auto concatOp = results.front().getDefiningOp<VPU::ConcatOp>();
    ASSERT_TRUE(concatOp != nullptr);
    ASSERT_EQ(concatOp.getInputs().size(), 2u);
    EXPECT_EQ(concatOp.getInputs()[0], secondSlice0->getResult(0));
    EXPECT_EQ(concatOp.getInputs()[1], firstSlice1->getResult(0));
}

TEST_F(MLIR_VPU_VFReductionTiling, ReductionStrategyReturnsLastAccumulatorOfSingleSlice) {
    auto module = parse({});
    ASSERT_TRUE(module.get() != nullptr);
    auto [producerVF, reductionVF] = getVFOps(module.get());
    std::ignore = producerVF;
    auto* reduceOp = getLastOp(reductionVF);

    mlir::OpBuilder builder(reduceOp);
    auto* firstTile = builder.clone(*reduceOp);
    auto* lastTile = builder.clone(*reduceOp);
    const SmallVector<Shape> offsets{Shape({0, 0, 0, 0})};

    recordedAccumulators().clear();
    VPU::ReductionVFTilingStrategy reductionImpl(reduceOp);
    reductionImpl.onTileCreated(reduceOp, firstTile, offsets);
    reductionImpl.onTileCreated(reduceOp, lastTile, offsets);
    recordedAccumulators().clear();

    builder.setInsertionPointAfter(reductionVF);
    const auto results = reductionImpl.buildResults(builder, reductionVF, {}, {});
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results.front(), lastTile->getResult(0));
}
