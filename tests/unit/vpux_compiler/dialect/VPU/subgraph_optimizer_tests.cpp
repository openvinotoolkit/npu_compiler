//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common/utils.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/dpu.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/eltwise.hpp"
#include "vpux/compiler/dialect/VPU/transforms/passes.hpp"
#include "vpux/compiler/dialect/VPU/utils/cost_model/layer_vpunn_cost.hpp"
#include "vpux/compiler/dialect/VPU/utils/distributed_tensor_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/strategy_manager/subgraph_optimizer.hpp"

#include <gtest/gtest.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Pass/PassManager.h>

using namespace vpux;
using namespace vpux::VPU;

namespace vpux::VPU {

// Write test values into the cache, check for saved costs, and count saved neighbour-strategy lists (contexts).
// The helper uses normal layer-cost mode, matching the new tests' default LayerCostModel settings.
class LayerCostModelTestPeer {
public:
    static void store(LayerCostModel& model, ClusteredOpInterface op, MultiClusterStrategy strategy, double cost) {
        auto nceOp = mlir::cast<NCEOpInterface>(op.getOperation());
        const auto context = model.getLocalStrategyContext(nceOp);
        if (context.has_value()) {
            model._costCache->cacheCost(nceOp, context.value(), static_cast<unsigned>(strategy) << 1, cost);
        }
    }

    static bool cached(LayerCostModel& model, ClusteredOpInterface op, MultiClusterStrategy strategy) {
        auto nceOp = mlir::cast<NCEOpInterface>(op.getOperation());
        const auto context = model.getLocalStrategyContext(nceOp);
        return context.has_value() &&
               model._costCache->findCost(nceOp, context.value(), static_cast<unsigned>(strategy) << 1).has_value();
    }

    static size_t contexts(const LayerCostModel& model, ClusteredOpInterface op) {
        return model._costCache->costs.at(mlir::cast<NCEOpInterface>(op.getOperation())).size();
    }
};

// Supply explicit rollback assignments and call private costing helpers without running the rollback search.
// Costs still come from VPUNN; the tests do not depend on which assignments the search would choose.
class SubgraphOptimizerTestPeer {
public:
    static void select(SubgraphOptimizer& optimizer, ClusteredOpInterface op, MultiClusterStrategy strategy) {
        optimizer.layersWithRollbackStrategy[op] = strategy;
        optimizer._layerCostModel.setUnderSubgraphOpt(true);
    }

    static std::optional<double> cost(SubgraphOptimizer& optimizer, bool rollback) {
        return optimizer.getSubgraphCost({rollback, true});
    }

    static double candidate(SubgraphOptimizer& optimizer, ClusteredOpInterface op, MultiClusterStrategy strategy) {
        return optimizer.getCandidateCost(op, strategy);
    }

    static LayerCostModel& model(SubgraphOptimizer& optimizer) {
        return optimizer._layerCostModel;
    }

    static size_t selectedCount(const SubgraphOptimizer& optimizer) {
        return optimizer.layersWithRollbackStrategy.size();
    }

    static std::optional<MultiClusterStrategy> selectedStrategy(const SubgraphOptimizer& optimizer,
                                                                ClusteredOpInterface op) {
        const auto entry = optimizer.layersWithRollbackStrategy.find(op);
        if (entry == optimizer.layersWithRollbackStrategy.end()) {
            return std::nullopt;
        }
        return entry->second;
    }

    static bool valid(SubgraphOptimizer& optimizer, ClusteredOpInterface op, MultiClusterStrategy strategy) {
        return optimizer.isValidStrategy(op, strategy);
    }
};

}  // namespace vpux::VPU

namespace {

// Match the interface/cost-model registry to the module's NPU6010 platform.
using MLIR_VPU_SubgraphOptimizer = vpux::VPU::arch60xx::UnitTest;

// Shared graph: Conv A and Conv B read the same input and feed Multiply.
// All three operations start with SplitOverKernel; individual tests temporarily change selected strategies.
constexpr llvm::StringLiteral inputIR = R"(
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
module @rollback {
  func.func @main(%input: tensor<1x64x16x16xf16, {order = #NHWC}>,
                  %weights: tensor<64x64x1x1xf16, {order = #NHWC}>)
                  -> tensor<1x64x16x16xf16, {order = #NHWC}> {
    %a = VPU.NCE.Convolution(%input, %weights) rawFilterShape [64, 64, 1, 1] {
      resultSegmentSizes = array<i32: 1, 0, 0, 0>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
      pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
      ppe = #VPU.PPEStub<>, strides = [1, 1]
    } : tensor<1x64x16x16xf16, {order = #NHWC}>, tensor<64x64x1x1xf16, {order = #NHWC}>
      -> tensor<1x64x16x16xf16, {order = #NHWC}>
    %b = VPU.NCE.Convolution(%input, %weights) rawFilterShape [64, 64, 1, 1] {
      resultSegmentSizes = array<i32: 1, 0, 0, 0>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
      pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
      ppe = #VPU.PPEStub<>, strides = [1, 1]
    } : tensor<1x64x16x16xf16, {order = #NHWC}>, tensor<64x64x1x1xf16, {order = #NHWC}>
      -> tensor<1x64x16x16xf16, {order = #NHWC}>
    %mul = VPU.NCE.Eltwise(%a, %b) {
      resultSegmentSizes = array<i32: 1, 0, 0, 0>,
      multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
      op_type = #VPU.eltwise_type<MULTIPLY>, ppe = #VPU.PPEStub<>
    } -> tensor<1x64x16x16xf16, {order = #NHWC}>
    return %mul : tensor<1x64x16x16xf16, {order = #NHWC}>
  }
}
)";

mlir::OwningOpRef<mlir::ModuleOp> makeModule(mlir::MLIRContext& ctx, int64_t spatialSize = 16,
                                             llvm::StringRef source = inputIR,
                                             config::Platform platform = config::Platform::NPU6010) {
    auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &ctx);
    if (!module) {
        return {};
    }
    // ComputeCacheTracksConsumerContextAndDMAMode requests 256x256 activations to force tiling.
    // For Multiply, setUnderSubgraphOpt(false) includes activation DMA; true skips activation DMA because Multiply
    // has a compute parent and subgraph costing handles input spilling separately. Require different layer costs
    // for these two flag values. The rollback test keeps the original 16x16 shape.
    if (spatialSize != 16) {
        auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
        const Shape activationShape{1, 64, spatialSize, spatialSize};
        auto activationType = mlir::cast<NDTypeInterface>(func.getArgument(0).getType()).changeShape(activationShape);
        // Resize the input and all three operation outputs together; the convolution weights stay unchanged.
        func.getArgument(0).setType(activationType);
        func.walk([&](ClusteredOpInterface op) {
            op->getResult(0).setType(activationType);
        });
        // Match the function signature to the resized argument and return value so the IR remains valid.
        func.setType(mlir::FunctionType::get(&ctx, func.front().getArgumentTypes(), {activationType}));
    }
    mlir::PassManager pm(module.get()->getName(), mlir::OpPassManager::Nesting::Implicit);
    auto options = VPU::InitCompilerOptions(platform, config::CompilationMode::DefaultHW);
    options.setNumberOfDPUGroups(2);
    VPU::buildInitCompilerPipeline(pm, options, Logger::global());
    if (mlir::failed(pm.run(module.get()))) {
        return {};
    }
    return module;
}

SmallVector<ClusteredOpInterface> getOps(mlir::func::FuncOp func) {
    SmallVector<ClusteredOpInterface> ops;
    func.walk([&](ClusteredOpInterface op) {
        ops.push_back(op);
    });
    return ops;
}

// Purpose: calculate rollback costs using the proposed strategies, not the original strategies still stored in IR.
// First change only Multiply to HKSwitch, then change Conv A as well. Compare optimizer costs with manual costs.
// Every cost query must leave the original strategies and the selected rollback assignments unchanged.
TEST_F(MLIR_VPU_SubgraphOptimizer, FinalRollbackCostTwoSOKConvsMultiplyHK) {
    auto module = makeModule(ctx);
    ASSERT_TRUE(module);
    auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
    auto ops = getOps(func);
    ASSERT_EQ(ops.size(), 3);
    SiblingOpsAnalysis siblings(func);
    auto vpunn = CostModelConfig::createLayerCostModel(module.get());
    SubgraphOptimizer optimizer(func, false, siblings, vpunn, Logger::global());
    auto& model = SubgraphOptimizerTestPeer::model(optimizer);
    SubgraphOptimizerTestPeer::select(optimizer, ops[2], MultiClusterStrategy::HKSwitch);

    // Apply the proposed Multiply strategy manually to calculate the expected cost.
    // Check both parent edges: different distribution modes must not cause an unnecessary spill to DDR.
    // Since neither edge spills, the expected rollback cost is just Multiply's layer cost.
    double expectedHKCost = 0;
    {
        MultiClusterStrategySetter scope(ops[2], MultiClusterStrategy::HKSwitch);
        ASSERT_TRUE(ops[2].doesLayerFitIntoCMX(MultiClusterStrategy::HKSwitch, siblings, Byte(0)));
        for (auto parent : ArrayRef(ops).take_front(2)) {
            ASSERT_TRUE(parent.doesLayerFitIntoCMX(MultiClusterStrategy::SplitOverKernel, siblings, Byte(0)));
            auto output = model.getOutputWithDistribution(parent, MultiClusterStrategy::SplitOverKernel);
            auto input = model.getInputWithDistribution(ops[2], parent, MultiClusterStrategy::HKSwitch);
            EXPECT_EQ(output.second.at(output.first).getDistributionMode(),
                      DistributionMode::SEGMENTED | DistributionMode::DUPLICATED);
            EXPECT_EQ(input.second.at(input.first).getDistributionMode(), DistributionMode::DUPLICATED);
            EXPECT_FALSE(model.hasSpilling(parent, output, input));
        }
        expectedHKCost = model.getLayerCost(ops[2], MultiClusterStrategy::HKSwitch);
    }
    ASSERT_LT(expectedHKCost, VPU::INVALID_COST_BASE);

    // Candidate and final rollback queries must match the manual cost, even after caching earlier results.
    // Rechecking the original cost catches leaked strategy changes or costs cached for the wrong assignment.
    for (int repeat = 0; repeat < 3; ++repeat) {
        const auto original = SubgraphOptimizerTestPeer::cost(optimizer, false);
        ASSERT_TRUE(original.has_value());
        EXPECT_DOUBLE_EQ(SubgraphOptimizerTestPeer::cost(optimizer, true).value(), expectedHKCost);
        EXPECT_DOUBLE_EQ(SubgraphOptimizerTestPeer::candidate(optimizer, ops[2], MultiClusterStrategy::HKSwitch),
                         expectedHKCost);
        EXPECT_DOUBLE_EQ(SubgraphOptimizerTestPeer::cost(optimizer, false).value(), original.value());
        // Cost queries must neither add rollback nodes nor leave temporary strategies in IR.
        EXPECT_EQ(SubgraphOptimizerTestPeer::selectedCount(optimizer), 1);
        for (auto op : ops) {
            EXPECT_EQ(op.getMultiClusterStrategy(), MultiClusterStrategy::SplitOverKernel);
        }
    }

    // Now propose HKSwitch for Conv A too. Apply both proposed strategies before calculating the manual cost.
    // This catches costing one rollback node while another rollback node still has the original strategy.
    SubgraphOptimizerTestPeer::select(optimizer, ops[0], MultiClusterStrategy::HKSwitch);
    double expectedGraphCost = 0;
    {
        MultiClusterStrategySetter parentScope(ops[0], MultiClusterStrategy::HKSwitch);
        MultiClusterStrategySetter multiplyScope(ops[2], MultiClusterStrategy::HKSwitch);
        // Both edges still avoid spilling, so sum only the layer costs of the two selected rollback nodes.
        for (auto parent : ArrayRef(ops).take_front(2)) {
            const auto strategy = parent.getMultiClusterStrategy().value();
            auto output = model.getOutputWithDistribution(parent, strategy);
            auto input = model.getInputWithDistribution(ops[2], parent, MultiClusterStrategy::HKSwitch);
            EXPECT_FALSE(model.hasSpilling(parent, output, input));
        }
        expectedGraphCost = model.getLayerCost(ops[0], MultiClusterStrategy::HKSwitch) +
                            model.getLayerCost(ops[2], MultiClusterStrategy::HKSwitch);
    }
    ASSERT_LT(expectedGraphCost, VPU::INVALID_COST_BASE);
    EXPECT_DOUBLE_EQ(SubgraphOptimizerTestPeer::cost(optimizer, true).value(), expectedGraphCost);
    // Even a multi-node rollback cost query must restore all original strategies.
    for (auto op : ops) {
        EXPECT_EQ(op.getMultiClusterStrategy(), MultiClusterStrategy::SplitOverKernel);
    }
}

// A first visit must remove the temporary map entry; a revisit must restore the previously selected strategy.
// Check successful costing and an invalid-strategy early return. Both must restore all original IR strategies.
TEST_F(MLIR_VPU_SubgraphOptimizer, CandidateCostRestoresRollbackAssignments) {
    auto module = makeModule(ctx);
    ASSERT_TRUE(module);
    auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
    auto ops = getOps(func);
    ASSERT_EQ(ops.size(), 3);
    SiblingOpsAnalysis siblings(func);
    auto vpunn = CostModelConfig::createLayerCostModel(module.get());
    auto candidate = ops.back();
    for (bool revisit : {false, true}) {
        SubgraphOptimizer optimizer(func, false, siblings, vpunn, Logger::global());
        // Keep a different rollback node in the map to check that its assignment also survives costing.
        SubgraphOptimizerTestPeer::select(optimizer, ops.front(), MultiClusterStrategy::HKSwitch);
        // This entry already matches IR and should need neither a temporary write nor a restore.
        SubgraphOptimizerTestPeer::select(optimizer, ops[1], MultiClusterStrategy::SplitOverKernel);
        if (revisit) {
            // The old map strategy differs from both the candidate (HKSwitch) and the original IR (SOK).
            SubgraphOptimizerTestPeer::select(optimizer, candidate, MultiClusterStrategy::Clustering);
        }
        const auto previous = SubgraphOptimizerTestPeer::selectedStrategy(optimizer, candidate);
        const auto selectedCount = SubgraphOptimizerTestPeer::selectedCount(optimizer);
        for (auto strategy : {MultiClusterStrategy::HKSwitch, MultiClusterStrategy::SplitOverHeightOverlapped}) {
            const bool valid = strategy == MultiClusterStrategy::HKSwitch;
            ASSERT_EQ(SubgraphOptimizerTestPeer::valid(optimizer, candidate, strategy), valid);
            const auto cost = SubgraphOptimizerTestPeer::candidate(optimizer, candidate, strategy);
            if (valid) {
                EXPECT_LT(cost, VPU::INVALID_COST_BASE);
            } else {
                EXPECT_DOUBLE_EQ(cost, SubgraphOptimizerTestPeer::model(optimizer).COST_MAX);
            }
            // Compare the actual old value, not just the map size: a revisit must not retain the tested candidate.
            EXPECT_EQ(SubgraphOptimizerTestPeer::selectedStrategy(optimizer, candidate), previous);
            EXPECT_EQ(SubgraphOptimizerTestPeer::selectedCount(optimizer), selectedCount);
            EXPECT_EQ(SubgraphOptimizerTestPeer::selectedStrategy(optimizer, ops.front()),
                      MultiClusterStrategy::HKSwitch);
            for (auto op : ops) {
                EXPECT_EQ(op.getMultiClusterStrategy(), MultiClusterStrategy::SplitOverKernel);
            }
        }
        // A missing attribute must remain missing after the scope temporarily installs a strategy.
        // Use an invalid candidate to check restoration on an early return without running the cost model.
        candidate->removeAttr(VPU::multiClusterStrategy);
        EXPECT_DOUBLE_EQ(SubgraphOptimizerTestPeer::candidate(optimizer, candidate,
                                                              MultiClusterStrategy::SplitOverHeightOverlapped),
                         SubgraphOptimizerTestPeer::model(optimizer).COST_MAX);
        EXPECT_FALSE(candidate.getMultiClusterStrategy().has_value());
        EXPECT_EQ(SubgraphOptimizerTestPeer::selectedStrategy(optimizer, candidate), previous);
        EXPECT_EQ(SubgraphOptimizerTestPeer::selectedCount(optimizer), selectedCount);
        candidate.setMultiClusterStrategy(MultiClusterStrategy::SplitOverKernel);
    }
}

// Purpose: cached costs must match the current strategy assignment and the setUnderSubgraphOpt flag.
// false means normal layer costing; true means subgraph costing, which handles input spilling separately.
// For Multiply's compute-parent input, normal costing includes activation DMA and subgraph costing skips that DMA.
// Check consumer strategy changes, false/true flag changes, and a missing consumer strategy against fresh costs.
// A LayerCostModel copy shares cached costs, but changing the copy's flag must not change the original's flag.
TEST_F(MLIR_VPU_SubgraphOptimizer, ComputeCacheTracksConsumerContextAndDMAMode) {
    auto module = makeModule(ctx, 256);
    ASSERT_TRUE(module);
    auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
    auto ops = getOps(func);
    ASSERT_EQ(ops.size(), 3);
    auto producer = ops.front();
    auto consumer = ops.back();
    SiblingOpsAnalysis siblings(func);
    auto vpunn = CostModelConfig::createLayerCostModel(module.get());
    // Each call starts with an empty cache, providing the expected cost without reusing an earlier result.
    const auto freshCost = [&](ClusteredOpInterface op, bool underSubgraph = false) {
        LayerCostModel fresh(func, false, siblings, vpunn, Logger::global());
        fresh.setUnderSubgraphOpt(underSubgraph);
        return fresh.getLayerCost(op, MultiClusterStrategy::SplitOverKernel);
    };
    LayerCostModel warm(func, false, siblings, vpunn, Logger::global());
    // Change only the consumer strategy, then return to the first assignment. Keep the producer strategy fixed.
    // Compare the first query, a repeated cache hit, and a query through a copy with the fresh producer cost.
    for (auto strategy : {MultiClusterStrategy::SplitOverKernel, MultiClusterStrategy::HKSwitch,
                          MultiClusterStrategy::SplitOverKernel}) {
        MultiClusterStrategySetter consumerScope(consumer, strategy);
        const auto expected = freshCost(producer);
        ASSERT_LT(expected, VPU::INVALID_COST_BASE);
        EXPECT_DOUBLE_EQ(warm.getLayerCost(producer, MultiClusterStrategy::SplitOverKernel), expected);
        EXPECT_DOUBLE_EQ(warm.getLayerCost(producer, MultiClusterStrategy::SplitOverKernel), expected);
        auto copied = warm;
        EXPECT_DOUBLE_EQ(copied.getLayerCost(producer, MultiClusterStrategy::SplitOverKernel), expected);
    }

    // Query Multiply next. Tiling makes activation DMA nonzero when setUnderSubgraphOpt(false).
    // setUnderSubgraphOpt(true) skips that DMA because Multiply has a compute parent.
    // Require different fresh costs; equal costs would hide a cache key that ignores the flag.
    ASSERT_FALSE(consumer.doesLayerFitIntoCMX(MultiClusterStrategy::SplitOverKernel, siblings, Byte(0)));
    const auto withActivationDMA = freshCost(consumer, false);
    const auto withoutActivationDMA = freshCost(consumer, true);
    ASSERT_LT(withActivationDMA, VPU::INVALID_COST_BASE);
    ASSERT_LT(withoutActivationDMA, VPU::INVALID_COST_BASE);
    ASSERT_GT(withActivationDMA, withoutActivationDMA);
    auto copied = warm;
    // Switch setUnderSubgraphOpt from false to true and back without changing strategies.
    // Both LayerCostModel instances must return withActivationDMA for false and withoutActivationDMA for true.
    // The final false checks that the true query did not overwrite the cached normal-costing result.
    for (bool underSubgraph : {false, true, false}) {
        const auto expected = underSubgraph ? withoutActivationDMA : withActivationDMA;
        copied.setUnderSubgraphOpt(underSubgraph);
        EXPECT_DOUBLE_EQ(copied.getLayerCost(consumer, MultiClusterStrategy::SplitOverKernel), expected);
        warm.setUnderSubgraphOpt(underSubgraph);
        EXPECT_DOUBLE_EQ(warm.getLayerCost(consumer, MultiClusterStrategy::SplitOverKernel), expected);
    }

    // Removing the consumer strategy must not reuse costs from a different neighbour context.
    // Change only the copy's setUnderSubgraphOpt flag: the original must stay false (normal layer costing).
    // Both LayerCostModel instances must still match fresh costs calculated with the corresponding flag value.
    consumer->removeAttr(VPU::multiClusterStrategy);
    for (bool underSubgraph : {true, false}) {
        copied.setUnderSubgraphOpt(underSubgraph);
        EXPECT_FALSE(warm.isUnderSubgraphOpt());
        const auto expected = freshCost(producer, underSubgraph);
        ASSERT_LT(expected, VPU::INVALID_COST_BASE);
        EXPECT_DOUBLE_EQ(copied.getLayerCost(producer, MultiClusterStrategy::SplitOverKernel), expected);
    }
    EXPECT_DOUBLE_EQ(warm.getLayerCost(producer, MultiClusterStrategy::SplitOverKernel), freshCost(producer));
    // Cost queries must not leave a temporary strategy on the unassigned consumer.
    EXPECT_FALSE(consumer.getMultiClusterStrategy().has_value());
}

// Check that changing an unrelated convolution does not discard Conv A's saved costs.
// Request SOK and HKSwitch costs repeatedly: both saved values must remain available.
// Cost requests must leave Conv A's strategy unchanged, and a model copy must return the saved values too.
TEST_F(MLIR_VPU_SubgraphOptimizer, ComputeCacheReusesCandidatesAfterUnrelatedChanges) {
    auto module = makeModule(ctx);
    ASSERT_TRUE(module);
    auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
    auto ops = getOps(func);
    ASSERT_EQ(ops.size(), 3);
    // Add a convolution with separate input and weights and no users. Its strategy should not affect Conv A.
    ASSERT_TRUE(mlir::succeeded(func.insertArgument(2, func.getArgument(0).getType(), {}, func.getLoc())));
    ASSERT_TRUE(mlir::succeeded(func.insertArgument(3, func.getArgument(1).getType(), {}, func.getLoc())));
    mlir::OpBuilder builder(&ctx);
    builder.setInsertionPoint(func.front().getTerminator());
    auto* independent = builder.clone(*ops.front().getOperation());
    independent->setOperand(0, func.getArgument(2));
    independent->setOperand(1, func.getArgument(3));
    auto independentOp = mlir::cast<ClusteredOpInterface>(independent);
    SiblingOpsAnalysis siblings(func);
    LayerCostModel model(func, false, Logger::global(), siblings);
    // Save 11 for SOK and 22 for HKSwitch. These are test values, not expected VPUNN costs.
    // Returning the saved values checks cache reuse, rather than just comparing two calculated costs.
    LayerCostModelTestPeer::store(model, ops.front(), MultiClusterStrategy::SplitOverKernel, 11.0);
    LayerCostModelTestPeer::store(model, ops.front(), MultiClusterStrategy::HKSwitch, 22.0);
    independentOp.setMultiClusterStrategy(MultiClusterStrategy::HKSwitch);
    // Changing the unrelated convolution must not remove either value. Requests must not change Conv A's strategy.
    for (int repeat = 0; repeat < 3; ++repeat) {
        EXPECT_DOUBLE_EQ(model.getLayerCost(ops.front(), MultiClusterStrategy::SplitOverKernel), 11.0);
        EXPECT_DOUBLE_EQ(model.getLayerCost(ops.front(), MultiClusterStrategy::HKSwitch), 22.0);
        EXPECT_EQ(ops.front().getMultiClusterStrategy(), MultiClusterStrategy::SplitOverKernel);
    }
    // Only the requested strategy changes between calls; Conv A's neighbour strategies stay the same.
    // Both costs should therefore belong to one saved context.
    EXPECT_EQ(LayerCostModelTestPeer::contexts(model, ops.front()), 1);
    // Copying the model must keep the saved HKSwitch cost available.
    auto copy = model;
    EXPECT_DOUBLE_EQ(copy.getLayerCost(ops.front(), MultiClusterStrategy::HKSwitch), 22.0);
}

// Check that changing Conv B makes Conv A's earlier cost unusable for the new neighbour strategies.
// A context is one saved list of neighbour strategies. Three different lists must leave only the newest two saved.
// Also check Multiply: changing its producer Conv A requires a new cost, but restoring Conv A can reuse the old cost.
TEST_F(MLIR_VPU_SubgraphOptimizer, ComputeCacheTracksProducerAndSiblingWithBoundedHistory) {
    auto module = makeModule(ctx);
    ASSERT_TRUE(module);
    auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
    auto ops = getOps(func);
    ASSERT_EQ(ops.size(), 3);
    SiblingOpsAnalysis siblings(func);
    auto vpunn = CostModelConfig::createLayerCostModel(module.get());
    // Use an empty layer-cost cache for each expected result. Reuse VPUNN to avoid creating it for every comparison.
    const auto freshCost = [&](ClusteredOpInterface op) {
        LayerCostModel fresh(func, false, siblings, vpunn, Logger::global());
        return fresh.getLayerCost(op, MultiClusterStrategy::SplitOverKernel);
    };
    LayerCostModel model(func, false, siblings, vpunn, Logger::global());
    // Conv A and Conv B share an input. Keep requesting Conv A's SOK cost while changing Conv B's strategy.
    // Before each calculation, no cost should be saved for the new list of neighbour strategies.
    // The calculated cost must be valid and match a model with an empty layer-cost cache, then be saved for reuse.
    for (auto strategy :
         {MultiClusterStrategy::SplitOverKernel, MultiClusterStrategy::HKSwitch, MultiClusterStrategy::Clustering}) {
        MultiClusterStrategySetter scope(ops[1], strategy);
        EXPECT_FALSE(LayerCostModelTestPeer::cached(model, ops[0], MultiClusterStrategy::SplitOverKernel));
        const auto expected = freshCost(ops[0]);
        ASSERT_LT(expected, VPU::INVALID_COST_BASE);
        EXPECT_DOUBLE_EQ(model.getLayerCost(ops[0], MultiClusterStrategy::SplitOverKernel), expected);
        EXPECT_TRUE(LayerCostModelTestPeer::cached(model, ops[0], MultiClusterStrategy::SplitOverKernel));
        EXPECT_LE(LayerCostModelTestPeer::contexts(model, ops[0]), 2);
    }
    // Conv B returns to SOK after the loop. The first context (SOK) should have been removed to make room for the
    // third. Exactly two contexts should remain, with no saved Conv A cost for the restored SOK neighbours.
    EXPECT_EQ(LayerCostModelTestPeer::contexts(model, ops[0]), 2);
    EXPECT_FALSE(LayerCostModelTestPeer::cached(model, ops[0], MultiClusterStrategy::SplitOverKernel));
    // Save 33 as Multiply's cost with Conv A using SOK. Change Conv A to HKSwitch: 33 must not be reused.
    // The new Multiply cost must be valid and match a model with an empty layer-cost cache.
    LayerCostModelTestPeer::store(model, ops[2], MultiClusterStrategy::SplitOverKernel, 33.0);
    {
        MultiClusterStrategySetter scope(ops[0], MultiClusterStrategy::HKSwitch);
        EXPECT_FALSE(LayerCostModelTestPeer::cached(model, ops[2], MultiClusterStrategy::SplitOverKernel));
        const auto expected = freshCost(ops[2]);
        ASSERT_LT(expected, VPU::INVALID_COST_BASE);
        EXPECT_DOUBLE_EQ(model.getLayerCost(ops[2], MultiClusterStrategy::SplitOverKernel), expected);
    }
    // Conv A is back to SOK. Multiply's original neighbour list is still saved, so Multiply must return 33 again.
    EXPECT_DOUBLE_EQ(model.getLayerCost(ops[2], MultiClusterStrategy::SplitOverKernel), 33.0);
}

using MLIR_VPU_SubgraphOptimizer37XX = vpux::VPU::arch37xx::UnitTest;

TEST_F(MLIR_VPU_SubgraphOptimizer37XX, ComputeCacheTracksTransitiveEltwiseDependencies) {
    auto module = makeModule(ctx, 16, inputIR, config::Platform::NPU3720);
    ASSERT_TRUE(module);
    auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
    auto ops = getOps(func);
    ASSERT_EQ(ops.size(), 3);
    mlir::OpBuilder builder(&ctx);
    builder.setInsertionPoint(func.front().getTerminator());
    auto output = ops.back()->getResult(0);
    for (int index = 0; index < 4; ++index) {
        auto* eltwise = builder.clone(*ops.back().getOperation());
        eltwise->setOperand(0, output);
        eltwise->setOperand(1, output);
        output = eltwise->getResult(0);
    }
    auto* consumer = builder.clone(*ops.front().getOperation());
    consumer->setOperand(0, output);
    auto distantConsumer = mlir::cast<ClusteredOpInterface>(consumer);
    SiblingOpsAnalysis siblings(func);
    LayerCostModel model(func, false, Logger::global(), siblings);
    // All ops use SOK: the saved cost is available, and no alignment is needed.
    LayerCostModelTestPeer::store(model, ops.back(), MultiClusterStrategy::SplitOverKernel, 11.0);
    ASSERT_TRUE(LayerCostModelTestPeer::cached(model, ops.back(), MultiClusterStrategy::SplitOverKernel));
    EXPECT_FALSE(isEltwiseOpAndNeedsAlign(ops.back()));
    {
        // Change the distant consumer to SOH: alignment is needed, so the saved cost must not match.
        MultiClusterStrategySetter scope(distantConsumer, MultiClusterStrategy::SplitOverHeight);
        EXPECT_TRUE(isEltwiseOpAndNeedsAlign(ops.back()));
        EXPECT_FALSE(LayerCostModelTestPeer::cached(model, ops.back(), MultiClusterStrategy::SplitOverKernel));
    }
    // Restore SOK: the original saved cost is available again.
    EXPECT_TRUE(LayerCostModelTestPeer::cached(model, ops.back(), MultiClusterStrategy::SplitOverKernel));
}

TEST_F(MLIR_VPU_SubgraphOptimizer, ComputeCacheTracksTransitivePoolProducers) {
    constexpr llvm::StringLiteral poolIR = R"(
#NHWC = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3, d1)>
module @pool_chain {
    func.func @main(%input: tensor<1x64x16x16xf16, {order = #NHWC}>)
                                    -> tensor<1x64x16x16xf16, {order = #NHWC}> {
        %sw = "VPU.Sigmoid"(%input) {
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>
        } : (tensor<1x64x16x16xf16, {order = #NHWC}>) -> tensor<1x64x16x16xf16, {order = #NHWC}>
        %pool1 = VPU.NCE.MaxPool(%sw) {
            resultSegmentSizes = array<i32: 1, 0, 0, 0>, kernel_size = [1, 1], strides = [1, 1],
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEStub<>
        } : tensor<1x64x16x16xf16, {order = #NHWC}> -> tensor<1x64x16x16xf16, {order = #NHWC}>
        %pool2 = VPU.NCE.MaxPool(%pool1) {
            resultSegmentSizes = array<i32: 1, 0, 0, 0>, kernel_size = [1, 1], strides = [1, 1],
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEStub<>
        } : tensor<1x64x16x16xf16, {order = #NHWC}> -> tensor<1x64x16x16xf16, {order = #NHWC}>
        %pool3 = VPU.NCE.MaxPool(%pool2) {
            resultSegmentSizes = array<i32: 1, 0, 0, 0>, kernel_size = [1, 1], strides = [1, 1],
            multiClusterStrategy = #VPU.multi_cluster_strategy<SplitOverKernel>,
            pad = #VPU.Padding<left = 0 : i64, right = 0 : i64, top = 0 : i64, bottom = 0 : i64>,
            ppe = #VPU.PPEStub<>
        } : tensor<1x64x16x16xf16, {order = #NHWC}> -> tensor<1x64x16x16xf16, {order = #NHWC}>
        return %pool3 : tensor<1x64x16x16xf16, {order = #NHWC}>
    }
}
)";
    auto module = makeModule(ctx, 16, poolIR);
    ASSERT_TRUE(module);
    auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
    auto ops = getOps(func);
    ASSERT_EQ(ops.size(), 4);
    SiblingOpsAnalysis siblings(func);
    LayerCostModel model(func, false, Logger::global(), siblings);
    const auto strategy = MultiClusterStrategy::SplitOverKernel;
    // The SW producer uses SOK: the last pool has segmented input and a saved cost.
    LayerCostModelTestPeer::store(model, ops.back(), strategy, 11.0);
    ASSERT_TRUE(LayerCostModelTestPeer::cached(model, ops.back(), strategy));
    EXPECT_EQ(getActivationTensorDistributionMode(ops.back(), strategy), DistributionMode::SEGMENTED);
    {
        // Change the SW producer to Clustering: input becomes duplicated, so the saved cost must not match.
        MultiClusterStrategySetter scope(ops.front(), MultiClusterStrategy::Clustering);
        EXPECT_EQ(getActivationTensorDistributionMode(ops.back(), strategy), DistributionMode::DUPLICATED);
        EXPECT_FALSE(LayerCostModelTestPeer::cached(model, ops.back(), strategy));
    }
    // Restore SOK: the original saved cost is available again.
    EXPECT_TRUE(LayerCostModelTestPeer::cached(model, ops.back(), strategy));
}

}  // namespace
