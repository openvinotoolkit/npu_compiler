//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <mlir/Parser/Parser.h>
#include <mlir/Pass/PassManager.h>
#include "common/utils.hpp"
#include "vpux/compiler/dialect/VPU/IR/attributes.hpp"

#include "vpux/compiler/dialect/VPU/IR/ops/dpu.hpp"
#include "vpux/compiler/dialect/VPU/transforms/passes.hpp"
#include "vpux/compiler/dialect/VPU/utils/cost_model/cost_model.hpp"
#include "vpux/compiler/dialect/VPU/utils/cost_model/layer_vpunn_cost.hpp"
#include "vpux/compiler/dialect/VPU/utils/multi_cluster_strategy_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/op_tiling_cache.hpp"
#include "vpux/compiler/dialect/config/IR/attributes.hpp"
#include "vpux/compiler/dialect/config/IR/resources.hpp"
#include "vpux/compiler/init/hw_strategy_registry.hpp"

#include <vpu_layer_strategy.h>

#include <gtest/gtest.h>

using namespace vpux;

using MLIR_OpTilingCacheTest = vpux::VPU::arch40xx::UnitTest;

llvm::StringLiteral inputIR = R"(
    #NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
    module @test attributes {config.platform = #config.platform<NPU4000>} {
        func.func @main(%arg0: tensor<1x16x8x8xf16, {order = #NHWC}>)
          -> tensor<1x16x8x8xf16, {order = #NHWC}> {

            %0 = VPU.NCE.AveragePool(%arg0) {
                multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
                kernel_size = [1, 1],
                ppe = #VPU.PPEStub<>,
                pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
                strides = [1, 1]}
                    -> tensor<1x16x8x8xf16, {order = #NHWC}>

            %1 = VPU.NCE.AveragePool(%0) {
                multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverHeight>,
                kernel_size = [1, 1],
                ppe = #VPU.PPEStub<>,
                pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
                strides = [1, 1]}
                    -> tensor<1x16x8x8xf16, {order = #NHWC}>

            return %1 : tensor<1x16x8x8xf16, {order = #NHWC}>
        }
})";

TEST_F(MLIR_OpTilingCacheTest, OutputTilingTest) {
    const auto platform = config::Platform::NPU4000;
    vpux::VPU::registerStrategies(registry, platform);
    mlir::MLIRContext ctx(registry);
    auto module = mlir::parseSourceString<mlir::ModuleOp>(inputIR, &ctx);
    ASSERT_TRUE(module.get() != nullptr);
    module.get()->removeAttr("config.platform");

    mlir::PassManager pm(module.get()->getName(), mlir::OpPassManager::Nesting::Implicit);
    auto initCompilerOptions = VPU::InitCompilerOptions(platform, config::CompilationMode::DefaultHW);
    VPU::buildInitCompilerPipeline(pm, initCompilerOptions, vpux::Logger::global());
    ASSERT_TRUE(mlir::succeeded(pm.run(module.get())));

    auto func = module.get().lookupSymbol<mlir::func::FuncOp>("main");
    ASSERT_TRUE(func != nullptr);

    auto nceOps = to_small_vector(func.getOps<vpux::VPU::NCEAveragePoolOp>());
    ASSERT_TRUE(nceOps.size() == 2);

    auto& cache = vpux::VPU::getOpTilingCache(&ctx);
    cache.enableIfNecessary(true);

    const auto tileDimOrder = getTileDimOrder(nceOps[0], vpux::TilingMode::ISOLATED, Logger::global());
    auto outputTiling1 = vpux::getHWLayerTilingStrategy(nceOps[0], vpux::TilingMode::ISOLATED, Logger::global());
    ASSERT_TRUE(mlir::succeeded(outputTiling1));

    auto opHash = cache.calculateOpHash(nceOps[1], tileDimOrder);
    auto opHashWithTilingMode = cache.updateOpHashWithTilingMode(nceOps[1], opHash, vpux::TilingMode::ISOLATED);
    auto outputTiling2 = cache.getOutputTiling(opHashWithTilingMode, nceOps[1], getShape(nceOps[1]->getResult(0)));
    ASSERT_TRUE(outputTiling2.has_value());
    auto outputTiling2Value = outputTiling2.value();
    ASSERT_TRUE(mlir::succeeded(outputTiling2Value));
    ASSERT_EQ(outputTiling2Value.value(), outputTiling1.value());
}

TEST_F(MLIR_OpTilingCacheTest, OpDPUCostTest) {
    const auto platform = config::Platform::NPU4000;
    vpux::VPU::registerStrategies(registry, platform);
    mlir::MLIRContext ctx(registry);
    auto module = mlir::parseSourceString<mlir::ModuleOp>(inputIR, &ctx);
    ASSERT_TRUE(module.get() != nullptr);
    module.get()->removeAttr("config.platform");

    mlir::PassManager pm(module.get()->getName(), mlir::OpPassManager::Nesting::Implicit);
    auto initCompilerOptions = VPU::InitCompilerOptions(platform, config::CompilationMode::DefaultHW);
    VPU::buildInitCompilerPipeline(pm, initCompilerOptions, vpux::Logger::global());
    ASSERT_TRUE(mlir::succeeded(pm.run(module.get())));

    auto func = module.get().lookupSymbol<mlir::func::FuncOp>("main");
    ASSERT_TRUE(func != nullptr);

    auto tileOp = vpux::config::getTileExecutor(module.get());
    ASSERT_TRUE(tileOp != nullptr);
    auto dpuExec = tileOp.getSubExecutor(config::ExecutorKind::DPU);
    auto numTiles = tileOp.getCount();
    auto numDPUs = dpuExec.getCount();

    auto nceOps = to_small_vector(func.getOps<vpux::VPU::NCEOpInterface>());
    ASSERT_TRUE(nceOps.size() == 2);

    auto outShape = getShape(nceOps[0]->getResult(0));
    Shape offsets(outShape.size(), 0);
    Shape axis(outShape.size(), 1);
    TileInfo tileInfo(outShape, offsets, axis);
    OutputTiling outputTiling = OutputTiling{tileInfo};

    auto& cache = vpux::VPU::getOpTilingCache(&ctx);
    cache.enableIfNecessary(true);

    auto strategy =
            mlir::dyn_cast<VPU::ClusteredOpInterface>(nceOps[0].getOperation()).getMultiClusterStrategy().value();

    const auto costParams = VPU::getWorkloadCostParam(mlir::dyn_cast<VPU::NCEOpInterface>(nceOps[0].getOperation()),
                                                      config::ArchKind::NPU40XX, numDPUs);
    const auto vpunnStrategy =
            VPU::getVPULayerStrategy(strategy, numDPUs, numTiles, config::ArchKind::NPU40XX, 1, true);

    auto layerCostModel = VPU::CostModelConfig::createLayerCostModel(&ctx);

    auto dpuCost1 = getDPUCostForNCEOp(nceOps[0], strategy, outputTiling, costParams, vpunnStrategy, layerCostModel,
                                       Logger::global());

    auto mcStrategyAttr = VPU::MultiClusterStrategyAttr::get(&ctx, strategy);
    auto opHash = cache.calculateOpDPUCostHash(nceOps[1].getOperation(), outputTiling, mcStrategyAttr, vpunnStrategy);
    auto dpuCost2 = cache.getOpDpuCost(opHash);
    ASSERT_TRUE(dpuCost2.has_value());
    ASSERT_EQ(dpuCost2.value(), dpuCost1);

    // The VPUNN strategy depends on more than the op, e.g. on its consumers for SOK, so a cost computed with another
    // strategy or other resources must not be reused.
    auto otherTilingStrategy = vpunnStrategy;
    otherTilingStrategy.tiling_strategy = VPUNN::VPUTilingStrategy::SOK_NO_BROADCAST;
    EXPECT_FALSE(cache.getOpDpuCost(cache.calculateOpDPUCostHash(nceOps[1].getOperation(), outputTiling, mcStrategyAttr,
                                                                 otherTilingStrategy))
                         .has_value());
    auto otherResources = vpunnStrategy;
    otherResources.nDPUs += 1;
    EXPECT_FALSE(cache.getOpDpuCost(cache.calculateOpDPUCostHash(nceOps[1].getOperation(), outputTiling, mcStrategyAttr,
                                                                 otherResources))
                         .has_value());

    // Same for the pre-split keys.
    EXPECT_NE(cache.calculatePreSplitOpDPUCostHash(nceOps[1].getOperation(), outputTiling, mcStrategyAttr,
                                                   VPUNN::VPUTilingStrategy::SOK, numDPUs),
              cache.calculatePreSplitOpDPUCostHash(nceOps[1].getOperation(), outputTiling, mcStrategyAttr,
                                                   VPUNN::VPUTilingStrategy::SOK_NO_BROADCAST, numDPUs));
    EXPECT_NE(cache.calculateVPUNNLayersHash({}, VPUNN::VPUTilingStrategy::SOK, numDPUs),
              cache.calculateVPUNNLayersHash({}, VPUNN::VPUTilingStrategy::SOK_NO_BROADCAST, numDPUs));
    EXPECT_NE(cache.calculateVPUNNLayersHash({}, VPUNN::VPUTilingStrategy::SOK, numDPUs),
              cache.calculateVPUNNLayersHash({}, VPUNN::VPUTilingStrategy::SOK, numDPUs + 1));
}

// The cache is owned by the MLIR context, so entries written by one compilation are not visible to another one.
TEST_F(MLIR_OpTilingCacheTest, CacheIsPerContext) {
    mlir::MLIRContext ctx1(registry);
    mlir::MLIRContext ctx2(registry);
    auto& cache1 = vpux::VPU::getOpTilingCache(&ctx1);
    auto& cache2 = vpux::VPU::getOpTilingCache(&ctx2);
    ASSERT_NE(&cache1, &cache2);
    EXPECT_EQ(&cache1, &vpux::VPU::getOpTilingCache(&ctx1));

    // A new context starts with the cache disabled, whatever other contexts did.
    cache1.enableIfNecessary(true);
    EXPECT_TRUE(cache1.isCacheSupported());
    EXPECT_FALSE(cache2.isCacheSupported());

    const llvm::hash_code shapeHash = llvm::hash_value(42);
    cache1.updatePerClusterShape(shapeHash, SmallVector<Shape>{Shape{1, 16, 4, 8}, Shape{1, 16, 4, 8}});
    ASSERT_TRUE(cache1.getPerClusterMemoryShapes(shapeHash).has_value());

    // Enable the second cache to check that the entry is absent, not just hidden by the disabled flag.
    cache2.enableIfNecessary(true);
    EXPECT_FALSE(cache2.getPerClusterMemoryShapes(shapeHash).has_value());
}

// For SEGMENTED | OVERLAPPED the memory view is split along the memory tiling scheme, so two distributions that differ
// only in it must not share a cache entry.
TEST_F(MLIR_OpTilingCacheTest, PerClusterMemoryShapesDependOnMemoryNumTiles) {
    auto& cache = vpux::VPU::getOpTilingCache(&ctx);
    cache.enableIfNecessary(true);

    const Shape shape{1, 64, 16, 16};
    const int64_t numClusters = 2;
    const SmallVector<int64_t> numTiles{1, 2, 1, 1};
    const SmallVector<int64_t> kernel{1, 1};
    const SmallVector<int64_t> strides{1, 1};
    const auto pad = VPU::Padding(0, 0, 0, 0);
    const auto makeDistribution = [&](ArrayRef<int64_t> memoryNumTiles) {
        return VPU::DistributionInfo(VPU::DistributionMode::SEGMENTED | VPU::DistributionMode::OVERLAPPED, numTiles,
                                     kernel, strides, pad, numClusters, {}, false, {}, {}, {}, {}, false,
                                     memoryNumTiles);
    };
    const auto splitOverH = makeDistribution({1, 1, 2, 1});
    const auto splitOverW = makeDistribution({1, 1, 1, 2});

    // Fill the cache with the first axis, then query the second one in the same context.
    const auto shapesOverH = VPU::getPerClusterMemoryShapes(&ctx, shape, splitOverH);
    const auto shapesOverW = VPU::getPerClusterMemoryShapes(&ctx, shape, splitOverW);
    ASSERT_TRUE(shapesOverH.has_value());
    ASSERT_TRUE(shapesOverW.has_value());
    EXPECT_EQ(shapesOverH.value(), (SmallVector<Shape>(numClusters, Shape{1, 64, 8, 16})));
    EXPECT_EQ(shapesOverW.value(), (SmallVector<Shape>(numClusters, Shape{1, 64, 16, 8})));
}
