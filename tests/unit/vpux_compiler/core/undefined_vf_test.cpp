//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/scheduling/undefined_vf.hpp"
#include "vpux/compiler/init/dialects_registry.hpp"
#include "vpux/compiler/utils/dma.hpp"
#include "vpux/utils/core/numeric.hpp"

#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/MLIRContext.h>

#include <gtest/gtest.h>
#include <algorithm>
#include <functional>
#include <optional>
#include <tuple>

// Run cmd: npuUnitTests --gtest_filter="MLIR_UndefinedVF.*"

using namespace vpux;
using namespace vpux::VPU;

class MLIR_UndefinedVF : public testing::Test {
protected:
    mlir::MLIRContext _ctx;
    mlir::OpBuilder _builder{&_ctx};
    std::unique_ptr<mlir::Block> _block;

    MLIR_UndefinedVF() {
        auto registry = vpux::createDialectRegistry();
        _ctx.appendDialectRegistry(registry);
        _ctx.loadAllAvailableDialects();

        _block = std::make_unique<mlir::Block>();
        _builder.setInsertionPointToStart(_block.get());
    }

    mlir::Value createBuffer(vpux::AddressType rawSize, vpux::AddressType rawAlign = 64) {
        auto shape = SmallVector<int64_t>{static_cast<int64_t>(rawSize)};
        auto type = mlir::MemRefType::get(shape, _builder.getIntegerType(8));
        auto alloc = mlir::memref::AllocOp::create(_builder, _builder.getUnknownLoc(), type);
        if (rawAlign != 0) {
            alloc.setAlignment(rawAlign);
        }
        return alloc;
    }

    OpAllocationInfo createComputeOp(size_t opIdx, const SmallVector<mlir::Value>& inBuffers,
                                     const SmallVector<mlir::Value>& outBuffers,
                                     config::ExecutorKind execKind = config::ExecutorKind::DPU) {
        VPURT::TaskQueueType qt{execKind, 0};
        return OpAllocationInfo(opIdx, qt, inBuffers, outBuffers, AllocationType::COMPUTE);
    }

    OpAllocationInfo createDataInOp(size_t opIdx, const SmallVector<mlir::Value>& inBuffers,
                                    const SmallVector<mlir::Value>& outBuffers) {
        VPURT::TaskQueueType qt{config::ExecutorKind::DMA_NN, getDMAQueueIdEncoding(0, VPUIP::DmaChannelType::DDR)};
        return OpAllocationInfo(opIdx, qt, inBuffers, outBuffers, AllocationType::DATA_IN);
    }

    // CMX-to-CMX copy: shares the DMA queue with DATA_IN/DATA_OUT, but feeds a compute op.
    OpAllocationInfo createDataUpdateOp(size_t opIdx, const SmallVector<mlir::Value>& inBuffers,
                                        const SmallVector<mlir::Value>& outBuffers) {
        VPURT::TaskQueueType qt{config::ExecutorKind::DMA_NN, getDMAQueueIdEncoding(0, VPUIP::DmaChannelType::CMX)};
        return OpAllocationInfo(opIdx, qt, inBuffers, outBuffers, AllocationType::DATA_UPDATE);
    }

    OpAllocationInfo createDataOutOp(size_t opIdx, const SmallVector<mlir::Value>& inBuffers,
                                     const SmallVector<mlir::Value>& outBuffers) {
        VPURT::TaskQueueType qt{config::ExecutorKind::DMA_NN, getDMAQueueIdEncoding(0, VPUIP::DmaChannelType::CMX)};
        return OpAllocationInfo(opIdx, qt, inBuffers, outBuffers, AllocationType::DATA_OUT);
    };

    ComputeRegion makeVfRegion(std::vector<LoopBody> bodies, LoopType type = LoopType::VF) {
        auto loop = std::make_unique<SchedulingLoop>();
        loop->type = type;
        loop->loopBodies = std::move(bodies);
        return ComputeRegion(std::move(loop));
    }

    // Build simple chained iteration bodies with defined
    // number of iterations, ops per iteration and buffer size passed between ops.
    // When `weightsSize > 0`, prepend each compute op with a DATA_IN DMA that fetches a
    // per-iteration weight tile from a single shared external buffer. The shared
    // buffer is created once (outside the per-iteration loop) and referenced by
    // every iteration, so the classifier promotes it to PERSISTENT_CANDIDATE.
    std::vector<LoopBody> makeChainedBodies(size_t numIterations, size_t opsPerIter, vpux::AddressType bufSize,
                                            vpux::AddressType weightsSize = 0) {
        std::vector<LoopBody> bodies;
        bodies.reserve(numIterations);
        size_t opIdx = 0;
        const bool withWeights = weightsSize > 0;
        mlir::Value sharedWeights = withWeights ? createBuffer(weightsSize) : mlir::Value{};
        // Single escaping-output SSA shared across every iteration.
        auto sharedFinalOutput = createBuffer(bufSize);
        for (size_t k = 0; k < numIterations; ++k) {
            LoopBody body;
            body.reserve(withWeights ? opsPerIter * 2 : opsPerIter);
            SmallVector<mlir::Value> prevBuf;
            for (size_t p = 0; p < opsPerIter; ++p) {
                SmallVector<mlir::Value> computeInputs = prevBuf;
                if (withWeights) {
                    SmallVector<mlir::Value> weightTile{createBuffer(weightsSize)};
                    body.push_back(createDataInOp(opIdx++, {sharedWeights}, weightTile));
                    computeInputs.push_back(weightTile.front());
                }
                const bool isLastOp = (p + 1 == opsPerIter);
                SmallVector<mlir::Value> outBuf = isLastOp ? SmallVector<mlir::Value>{sharedFinalOutput}
                                                           : SmallVector<mlir::Value>{createBuffer(bufSize)};
                body.push_back(createComputeOp(opIdx++, computeInputs, outBuf));
                prevBuf = outBuf;
            }
            bodies.push_back(std::move(body));
        }
        return bodies;
    }
};

TEST_F(MLIR_UndefinedVF, SeparatePoolsAlternateDpuAndShaveAcrossIterations) {
    auto sharedInput = createBuffer(64);
    auto sharedOutput = createBuffer(64);
    std::vector<LoopBody> bodies;
    SmallVector<SmallVector<mlir::Value>> iterationBuffers;
    for (size_t iteration = 0; iteration < 4; ++iteration) {
        auto dpuInput = createBuffer(256);
        auto dpuOutput = createBuffer(128);
        auto shaveInput = createBuffer(128);
        auto shaveOutput = createBuffer(64);
        const auto base = iteration * 6;
        bodies.push_back(
                {createDataInOp(base, {sharedInput}, {dpuInput}), createComputeOp(base + 1, {dpuInput}, {dpuOutput}),
                 createDataInOp(base + 2, {sharedInput}, {shaveInput}),
                 createComputeOp(base + 3, {dpuOutput, shaveInput}, {shaveOutput}, config::ExecutorKind::SHAVE_ACT),
                 createDataOutOp(base + 4, {shaveOutput}, {sharedOutput})});
        iterationBuffers.push_back({dpuInput, dpuOutput, shaveInput, shaveOutput});
    }
    auto region = makeVfRegion(std::move(bodies));
    constexpr VfStrategyRecipe recipes[] = {{VFScenario::VF_DPU_SHV_DOUBLE_BUFFERING,
                                             VfSchedStrategyDescriptor::IntraIterFetch::DISABLED,
                                             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
                                             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED}};
    const auto result = UndefinedVF().getScheduleStrategy(region, 16384, recipes);
    ASSERT_FALSE(result.empty());
    ASSERT_EQ(result.schedule.size(), 4);
    EXPECT_FALSE(result.enableIterationOverlap);
    EXPECT_EQ(result.pipelineHoistedComputeOps, iterationBuffers.size() - 1);
    EXPECT_NE(result.sharedExternalBuffers.count(sharedInput), 0);
    EXPECT_NE(result.sharedExternalBuffers.count(sharedOutput), 0);
    SmallVector<SmallVector<AddressType>> addresses;
    for (size_t iteration = 0; iteration < result.schedule.size(); ++iteration) {
        SmallVector<AddressType> iterationAddresses;
        for (auto buffer : iterationBuffers[iteration]) {
            std::optional<AddressType> address;
            for (const auto& step : result.schedule) {
                for (const auto& entry : step) {
                    for (const auto& allocation : entry.allocations) {
                        if (allocation.first == buffer) {
                            EXPECT_FALSE(address.has_value());
                            address = allocation.second;
                        }
                        EXPECT_NE(allocation.first, sharedInput);
                        EXPECT_NE(allocation.first, sharedOutput);
                    }
                }
            }
            ASSERT_TRUE(address.has_value());
            EXPECT_LE(address.value() + checked_cast<AddressType>(getTotalSize(buffer).count()), result.reservedSize);
            iterationAddresses.push_back(address.value());
        }
        addresses.push_back(std::move(iterationAddresses));
    }
    for (size_t buffer = 0; buffer < iterationBuffers.front().size(); ++buffer) {
        EXPECT_NE(addresses[0][buffer], addresses[1][buffer]);
        EXPECT_EQ(addresses[0][buffer], addresses[2][buffer]);
        EXPECT_EQ(addresses[1][buffer], addresses[3][buffer]);
    }
}

TEST_F(MLIR_UndefinedVF, NameAndConstruction) {
    UndefinedVF scenario;
    EXPECT_EQ(scenario.getName(), "UndefinedVF");
}

//
// runStrategySearch tests
//

// runStrategySearch driven directly with stubbed callbacks.
// Bypasses the classifier path of getScheduleStrategy so the search
// can be exercised in isolation. A trivial always-feasible allocator
TEST_F(MLIR_UndefinedVF, RunStrategySearchWithStubbedAllocator) {
    // Always-feasible allocator (recipe is ignored in this stub)
    UndefinedVF::AllocatorFn allocator = [](const VfStrategyRecipe& recipe) {
        std::ignore = recipe;  // unused in this stub
        VfAllocateResult r;
        r.feasible = true;
        r.peakUsedBytes = 1024;
        r.persistentReservedBytes = 0;
        return r;
    };

    UndefinedVF scenario;
    const auto outcome = scenario.runStrategySearch(allocator);

    EXPECT_TRUE(outcome.result.feasible);
    ASSERT_TRUE(outcome.selectedVFStrategy.has_value());
}

// runStrategySearch driven by the real VfAllocateLinear allocator
// Mirrors the wiring done in getScheduleStrategy
TEST_F(MLIR_UndefinedVF, RunStrategySearchWithRealLinearAllocatorForFeasibleSchedule) {
    constexpr AddressType memoryLimit = 65536;
    auto region = makeVfRegion(makeChainedBodies(/*iters=*/3, /*ops=*/3, /*size=*/1024));
    const auto classifier = classifyVFRegion(region, memoryLimit);
    ASSERT_TRUE(classifier.iterationIdentityHolds);
    ASSERT_GT(classifier.opsPerIteration, 0u);

    // Real allocator — same recipe → params translation as the production
    //`tryStrategy helper
    UndefinedVF::AllocatorFn allocator = [&](const VfStrategyRecipe& recipe) {
        VfSchedStrategyDescriptor params{recipe.intraIterFetch, recipe.lastCompOverlapNextIterIn};
        return VfAllocateLinear(region, classifier, memoryLimit, params, Logger::global()).performAllocation();
    };

    UndefinedVF scenario;
    const auto outcome = scenario.runStrategySearch(allocator);

    EXPECT_TRUE(outcome.result.feasible);
    EXPECT_LE(outcome.result.peakUsedBytes, memoryLimit);
    EXPECT_EQ(outcome.result.iterationSchedule.size(), classifier.opsPerIteration);
}

//
// getScheduleStrategy tests
//

TEST_F(MLIR_UndefinedVF, ThrowsOnNonVfRegion) {
    UndefinedVF scenario;
    {
        auto region = makeVfRegion(makeChainedBodies(/*iters=*/2, /*ops=*/1, /*size=*/1024), LoopType::Tiling);
        EXPECT_ANY_THROW(scenario.getScheduleStrategy(region, /*memorySize=*/8192));
    }
    {
        auto region = makeVfRegion(makeChainedBodies(/*iters=*/1, /*ops=*/1, /*size=*/1024), LoopType::None);
        EXPECT_ANY_THROW(scenario.getScheduleStrategy(region, /*memorySize=*/8192));
    }
}

// MINIMAL on a simple region populates schedule; the shared escaping output emitted by
// makeChainedBodies is the sole PERSISTENT_CANDIDATE.
TEST_F(MLIR_UndefinedVF, MinimalRegionFeasibleAndPopulated) {
    UndefinedVF scenario;
    auto region = makeVfRegion(makeChainedBodies(/*iters=*/2, /*ops=*/2, /*size=*/1024));
    const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/16384);
    EXPECT_FALSE(result.empty());
    EXPECT_EQ(result.schedule.size(), 2u);
    // reservedSize is the TEMPORARY working-area size carved out for the loop body
    // by the outer scheduler. Must be > 0 for any non-trivial region.
    EXPECT_GT(result.reservedSize, 0u);
    EXPECT_LE(result.reservedSize, 16384u);
    // Every iteration writes into the same shared final-output SSA => one PE entry.
    EXPECT_EQ(result.sharedExternalBuffers.size(), 1u);
}

// Iteration count is replicated across the predefined schedule.
TEST_F(MLIR_UndefinedVF, IterationCountReplicated) {
    UndefinedVF scenario;
    constexpr size_t kIters = 5;
    constexpr size_t kOps = 3;
    auto region = makeVfRegion(makeChainedBodies(kIters, kOps, /*size=*/512));
    const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/32768);
    ASSERT_EQ(result.schedule.size(), kIters);
    for (const auto& iter : result.schedule) {
        EXPECT_EQ(iter.size(), kOps);
    }
}

// Per-iteration buffer identity: each replicated entry references the
// iteration-specific outBuffers (not the iteration-0 template).
TEST_F(MLIR_UndefinedVF, PerIterationBufferIdentity) {
    UndefinedVF scenario;
    constexpr size_t kIters = 3;
    constexpr size_t kOps = 2;
    auto bodies = makeChainedBodies(kIters, kOps, /*size=*/256);
    // Snapshot iteration-k outBuffers per op for cross-checking.
    std::vector<std::vector<mlir::Value>> expectedOutsByIter(kIters);
    for (size_t k = 0; k < kIters; ++k) {
        for (size_t p = 0; p < kOps; ++p) {
            for (auto v : bodies[k][p].outBuffers) {
                expectedOutsByIter[k].push_back(v);
            }
        }
    }
    auto region = makeVfRegion(std::move(bodies));
    const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/16384);
    ASSERT_EQ(result.schedule.size(), kIters);
    for (size_t k = 0; k < kIters; ++k) {
        for (size_t p = 0; p < kOps; ++p) {
            const auto& entry = result.schedule[k][p];
            // allocInfo must come from iteration k.
            for (auto v : entry.allocInfo.outBuffers) {
                EXPECT_NE(std::find(expectedOutsByIter[k].begin(), expectedOutsByIter[k].end(), v),
                          expectedOutsByIter[k].end())
                        << "iter=" << k << " op=" << p << " allocInfo references foreign value";
            }
            // Allocations entries must reference iteration-k SSA values.
            for (const auto& [v, _] : entry.allocations) {
                EXPECT_NE(std::find(expectedOutsByIter[k].begin(), expectedOutsByIter[k].end(), v),
                          expectedOutsByIter[k].end())
                        << "iter=" << k << " op=" << p << " allocation references foreign value";
            }
        }
    }
}

TEST_F(MLIR_UndefinedVF, ReleasesRemainingLocalBuffersAtNextIterationStart) {
    const SmallVector<VfStrategyRecipe> strategies{
            {VPU::VFScenario::MINIMAL, VfSchedStrategyDescriptor::IntraIterFetch::DISABLED,
             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED}};

    for (const size_t numIterations : {2u, 3u}) {
        SCOPED_TRACE(numIterations);
        auto sharedOutput = createBuffer(256);
        SmallVector<mlir::Value> earlyBuffers;
        SmallVector<mlir::Value> firstLateBuffers;
        SmallVector<mlir::Value> secondLateBuffers;
        std::vector<LoopBody> bodies;
        for (size_t k = 0; k < numIterations; ++k) {
            auto early = createBuffer(256);
            auto firstLate = createBuffer(256);
            auto secondLate = createBuffer(256);
            earlyBuffers.push_back(early);
            firstLateBuffers.push_back(firstLate);
            secondLateBuffers.push_back(secondLate);
            bodies.push_back({createComputeOp(4 * k, {}, {early}), createComputeOp(4 * k + 1, {early}, {firstLate}),
                              createComputeOp(4 * k + 2, {}, {secondLate}),
                              createComputeOp(4 * k + 3, {firstLate, secondLate}, {sharedOutput})});
        }

        auto region = makeVfRegion(std::move(bodies));
        UndefinedVF scenario;
        const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/16384, strategies);
        ASSERT_EQ(result.schedule.size(), numIterations);
        EXPECT_EQ(result.sharedExternalBuffers.count(sharedOutput), 1u);
        for (size_t k = 0; k < numIterations; ++k) {
            const auto& iteration = result.schedule[k];
            ASSERT_EQ(iteration.size(), 4u);
            const auto& boundaryDeallocations = iteration.front().deallocations;
            if (k == 0) {
                EXPECT_TRUE(boundaryDeallocations.empty());
            } else {
                ASSERT_EQ(boundaryDeallocations.size(), 2u);
                EXPECT_TRUE(llvm::is_contained(boundaryDeallocations, firstLateBuffers[k - 1]));
                EXPECT_TRUE(llvm::is_contained(boundaryDeallocations, secondLateBuffers[k - 1]));
                EXPECT_FALSE(llvm::is_contained(boundaryDeallocations, earlyBuffers[k - 1]));
            }
            EXPECT_TRUE(llvm::is_contained(iteration[2].deallocations, earlyBuffers[k]));
            for (const auto& entry : iteration) {
                EXPECT_FALSE(llvm::is_contained(entry.deallocations, firstLateBuffers[k]));
                EXPECT_FALSE(llvm::is_contained(entry.deallocations, secondLateBuffers[k]));
                EXPECT_FALSE(llvm::is_contained(entry.deallocations, sharedOutput));
            }
        }
    }
}

TEST_F(MLIR_UndefinedVF, AddsRemainingDeallocationsAfterPairwiseHoisting) {
    auto sharedOutput = createBuffer(256);
    SmallVector<mlir::Value> lateBuffers;
    std::vector<LoopBody> bodies;
    for (size_t k = 0; k < 3; ++k) {
        auto early = createBuffer(256);
        auto late = createBuffer(256);
        lateBuffers.push_back(late);
        bodies.push_back({createComputeOp(3 * k, {}, {early}),
                          createComputeOp(3 * k + 1, {early}, {late}, config::ExecutorKind::SHAVE_ACT),
                          createComputeOp(3 * k + 2, {late}, {sharedOutput})});
    }
    auto region = makeVfRegion(std::move(bodies));
    const SmallVector<VfStrategyRecipe> strategies{
            {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED}};
    UndefinedVF scenario;
    const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/16384, strategies);
    ASSERT_EQ(result.schedule.size(), 3u);
    EXPECT_FALSE(result.enableIterationOverlap);
    for (size_t k = 1; k < result.schedule.size(); ++k) {
        ASSERT_FALSE(result.schedule[k].empty());
        const auto& firstEntry = result.schedule[k].front();
        EXPECT_NE(firstEntry.allocInfo.opIdx, 3 * k);
        EXPECT_TRUE(llvm::any_of(result.schedule[k - 1], [&](const auto& entry) {
            return entry.allocInfo.opIdx == 3 * k;
        }));
        EXPECT_TRUE(llvm::is_contained(firstEntry.deallocations, lateBuffers[k - 1]));
        for (const auto& entry : result.schedule[k - 1]) {
            EXPECT_FALSE(llvm::is_contained(entry.deallocations, lateBuffers[k - 1]));
        }
    }
}

// Schedule addresses are replicated identically across all iterations.
TEST_F(MLIR_UndefinedVF, ScheduleAddressesAreReplicated) {
    UndefinedVF scenario;
    constexpr size_t kIters = 4;
    constexpr size_t kOps = 2;
    auto region = makeVfRegion(makeChainedBodies(kIters, kOps, /*size=*/512));
    const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/16384);
    ASSERT_EQ(result.schedule.size(), kIters);

    for (size_t p = 0; p < kOps; ++p) {
        const auto& iter0Allocs = result.schedule[0][p].allocations;
        for (size_t k = 1; k < kIters; ++k) {
            const auto& iterKAllocs = result.schedule[k][p].allocations;
            ASSERT_EQ(iter0Allocs.size(), iterKAllocs.size()) << "iter=" << k << " op=" << p;
            for (size_t i = 0; i < iter0Allocs.size(); ++i) {
                EXPECT_EQ(iter0Allocs[i].second, iterKAllocs[i].second)
                        << "iter=" << k << " op=" << p << " allocSlot=" << i;
            }
        }
    }
}

// Infeasibility due to memory limit check
TEST_F(MLIR_UndefinedVF, FeasibilityAssertionDueToMemLimit) {
    UndefinedVF scenario;
    auto in = createBuffer(/*size=*/64);
    auto out = createBuffer(/*size=*/8192);
    LoopBody body0{createComputeOp(0, {in}, {out})};
    LoopBody body1{createComputeOp(1, {in}, {out})};
    auto region = makeVfRegion({std::move(body0), std::move(body1)});
    auto result = scenario.getScheduleStrategy(region, /*memorySize=*/256);
    ASSERT_TRUE(result.empty());
}

// Persistent buffers are excluded from `reservedSize`. Shared weights consumed by every
// iteration become PERSISTENT_CANDIDATE and are accounted separately via
// `sharedExternalBuffers`, so `reservedSize` covers only the temporary working area.
TEST_F(MLIR_UndefinedVF, ReservedSizeExcludesPersistentSharedWeights) {
    UndefinedVF scenario;
    constexpr size_t kIters = 3;
    constexpr size_t kOps = 2;
    constexpr vpux::AddressType kBufSize = 512;
    constexpr vpux::AddressType kWeightsSize = 1024;
    constexpr vpux::AddressType kMem = 32768;

    // Baseline: no shared weights. The escaping output emitted by makeChainedBodies is a
    // single shared PERSISTENT_CANDIDATE (produced-never-consumed) => 1 shared external.
    auto baselineRegion = makeVfRegion(makeChainedBodies(kIters, kOps, kBufSize));
    const auto baseline = scenario.getScheduleStrategy(baselineRegion, kMem);
    ASSERT_FALSE(baseline.empty());
    EXPECT_EQ(baseline.sharedExternalBuffers.size(), 1u);

    // With shared weights: DATA_IN in each iteration fetches from a single external
    // weight buffer -> classified as PERSISTENT_CANDIDATE and moved to sharedExternalBuffers.
    // Combined with the shared escaping output that yields 2 entries.
    auto region = makeVfRegion(makeChainedBodies(kIters, kOps, kBufSize, kWeightsSize));
    const auto result = scenario.getScheduleStrategy(region, kMem);
    ASSERT_FALSE(result.empty());

    // Shared weights + shared escaping output => 2 externals.
    ASSERT_EQ(result.sharedExternalBuffers.size(), 2u);

    // reservedSize is the temporary working area only. The persistent zone
    // (aligned weight size) must NOT be included.
    const vpux::AddressType alignedWeights = vpux::alignValUp<vpux::AddressType>(kWeightsSize, /*alignment=*/64);
    EXPECT_LE(result.reservedSize, kMem - alignedWeights);
    EXPECT_GT(result.reservedSize, 0u);

    // Adding a DATA_IN op per compute step increases the temporary footprint
    // (per-iteration weight tile), so the temporary reservedSize must not drop
    // below the baseline that had no DATA_IN op at all.
    EXPECT_GE(result.reservedSize, baseline.reservedSize);
}

// When the classifier flags a region as unsupported (partial-external buffer pattern),
// UndefinedVF must return an empty schedule instead of attempting to allocate.
TEST_F(MLIR_UndefinedVF, UnsupportedRegionReturnsEmptySchedule) {
    // Per-iteration distinct region outputs with no in-loop consumer: iteration 0's
    // COMPUTE produces `out0`, iteration 1's COMPUTE produces `out1`. Both leave the loop
    // without a DATA_OUT sink, so the template buffer `out0` has producerIterCount=1 and
    // consumerIterCount=0 -> partial-external-output -> classifierSupportedRegion=false.
    auto in = createBuffer(/*size=*/64);  // shared loop-invariant external input
    auto out0 = createBuffer(/*size=*/64);
    auto out1 = createBuffer(/*size=*/64);
    LoopBody body0{createComputeOp(0, {in}, {out0})};
    LoopBody body1{createComputeOp(1, {in}, {out1})};
    auto region = makeVfRegion({std::move(body0), std::move(body1)});

    UndefinedVF scenario;
    const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/8192);

    EXPECT_TRUE(result.empty());
    EXPECT_TRUE(result.schedule.empty());
    EXPECT_TRUE(result.sharedExternalBuffers.empty());
    EXPECT_EQ(result.reservedSize, 0u);
}

// Explicit external outputs that are distinct per-iteration are classified as a
// supported explicit-external group by the classifier but still rejected by the
// allocator because one persistent slot cannot cover multiple SSA values.
// TODO: This will be enabled once E#229223 is done.
TEST_F(MLIR_UndefinedVF, ExplicitExternalDistinctOutputsAreRejectedByGetScheduleStrategy) {
    UndefinedVF scenario;

    auto weight = createBuffer(256, /*rawAlign=*/64);
    auto intermediate0 = createBuffer(128, /*rawAlign=*/64);
    auto externalBuf0 = createBuffer(64, /*rawAlign=*/64);
    auto intermediate1 = createBuffer(128, /*rawAlign=*/64);
    auto externalBuf1 = createBuffer(64, /*rawAlign=*/64);

    LoopBody iteration0;
    iteration0.push_back(createDataInOp(/*opIdx=*/0, {weight}, {intermediate0}));
    iteration0.push_back(createComputeOp(/*opIdx=*/1, {intermediate0}, {externalBuf0}));

    LoopBody iteration1;
    iteration1.push_back(createDataInOp(/*opIdx=*/2, {weight}, {intermediate1}));
    iteration1.push_back(createComputeOp(/*opIdx=*/3, {intermediate1}, {externalBuf1}));

    auto region = makeVfRegion({std::move(iteration0), std::move(iteration1)});
    region.externalBuffers.insert(externalBuf0);
    region.externalBuffers.insert(externalBuf1);

    const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/8192);

    EXPECT_TRUE(result.empty());
    EXPECT_TRUE(result.schedule.empty());
    EXPECT_TRUE(result.sharedExternalBuffers.empty());
    EXPECT_EQ(result.reservedSize, 0u);
}

// When VF_PIPELINING is selected, odd iterations are placed in the upper CMX
// bank (addr + bankSize), while even iterations keep template addresses.
TEST_F(MLIR_UndefinedVF, PipeliningAlternatesEvenOddBanks) {
    UndefinedVF scenario;

    auto sharedIn = createBuffer(1024);
    auto sharedOut = createBuffer(1024);

    auto mid0 = createBuffer(2048);
    auto mid1 = createBuffer(2048);
    auto mid2 = createBuffer(2048);

    LoopBody body0{createComputeOp(0, {sharedIn}, {mid0}, config::ExecutorKind::DPU),
                   createComputeOp(1, {mid0}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};
    LoopBody body1{createComputeOp(2, {sharedIn}, {mid1}, config::ExecutorKind::DPU),
                   createComputeOp(3, {mid1}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};
    LoopBody body2{createComputeOp(4, {sharedIn}, {mid2}, config::ExecutorKind::DPU),
                   createComputeOp(5, {mid2}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};

    auto region = makeVfRegion({std::move(body0), std::move(body1), std::move(body2)});

    const SmallVector<VfStrategyRecipe> forcedStrategies{
            {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED}};
    const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/65536, forcedStrategies);

    ASSERT_EQ(result.schedule.size(), 3u);
    ASSERT_GT(result.reservedSize, 0u);
    ASSERT_EQ(result.reservedSize % 2, 0u);

    const AddressType bankSize = result.reservedSize / 2;

    auto findAllocAddrForBuffer = [](const auto& schedule, mlir::Value target) -> std::optional<AddressType> {
        for (const auto& step : schedule) {
            for (const auto& entry : step) {
                for (const auto& [buf, addr] : entry.allocations) {
                    if (buf == target) {
                        return addr;
                    }
                }
            }
        }
        return std::nullopt;
    };

    const auto evenAddr = findAllocAddrForBuffer(result.schedule, mid0);
    const auto oddAddr = findAllocAddrForBuffer(result.schedule, mid1);
    const auto even2Addr = findAllocAddrForBuffer(result.schedule, mid2);
    ASSERT_TRUE(evenAddr.has_value());
    ASSERT_TRUE(oddAddr.has_value());
    ASSERT_TRUE(even2Addr.has_value());

    EXPECT_EQ(oddAddr.value(), evenAddr.value() + bankSize);
    EXPECT_EQ(even2Addr.value(), evenAddr.value());
}

// DPU->SHV chain should use banked allocation where lower+upper bank copies of
// each local buffer fit into reserved CMX simultaneously and do not overlap.
TEST_F(MLIR_UndefinedVF, DpuShvGraphDoubleBufferedBanksFitAndCoexistInCMX) {
    UndefinedVF scenario;
    auto sharedIn = createBuffer(1024);
    auto sharedOut = createBuffer(1024);

    // Iteration 0
    auto dpuOut0 = createBuffer(3072);

    // Iteration 1
    auto dpuOut1 = createBuffer(3072);

    LoopBody body0{createComputeOp(0, {sharedIn}, {dpuOut0}, config::ExecutorKind::DPU),
                   createComputeOp(1, {dpuOut0}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};
    LoopBody body1{createComputeOp(2, {sharedIn}, {dpuOut1}, config::ExecutorKind::DPU),
                   createComputeOp(3, {dpuOut1}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};

    auto region = makeVfRegion({std::move(body0), std::move(body1)});
    constexpr AddressType memorySize = 16384;

    const SmallVector<VfStrategyRecipe> forcedStrategies{
            {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED}};

    const auto result = scenario.getScheduleStrategy(region, memorySize, forcedStrategies);

    ASSERT_EQ(result.schedule.size(), 2u);
    ASSERT_FALSE(result.empty());
    ASSERT_EQ(result.reservedSize % 2, 0u);
    const AddressType bankSize = result.reservedSize / 2;
    ASSERT_GT(bankSize, 0u);
    ASSERT_LE(result.reservedSize, memorySize);

    auto findAllocAddrForBuffer = [](const auto& schedule, mlir::Value target) -> std::optional<AddressType> {
        for (const auto& step : schedule) {
            for (const auto& entry : step) {
                for (const auto& [buf, addr] : entry.allocations) {
                    if (buf == target) {
                        return addr;
                    }
                }
            }
        }
        return std::nullopt;
    };

    const auto evenAddr = findAllocAddrForBuffer(result.schedule, dpuOut0);
    const auto oddAddr = findAllocAddrForBuffer(result.schedule, dpuOut1);
    ASSERT_TRUE(evenAddr.has_value());
    ASSERT_TRUE(oddAddr.has_value());
    const auto size = checked_cast<AddressType>(getTotalSize(dpuOut0).count());

    EXPECT_EQ(oddAddr.value(), evenAddr.value() + bankSize);
    EXPECT_LT(evenAddr.value(), oddAddr.value());

    EXPECT_LE(evenAddr.value() + size, bankSize);
    EXPECT_GE(oddAddr.value(), bankSize);
    EXPECT_LE(oddAddr.value() + size, result.reservedSize);
}

TEST_F(MLIR_UndefinedVF, PipeliningWithSeparateDpuShvDoubleBufferingUsesPingPongBanksShv2Dpu) {
    UndefinedVF scenario;

    auto makeBody = [&](size_t baseOpIdx, SmallVector<mlir::Value>& buffers) {
        auto dmaIn = createBuffer(256);
        auto dpuWeights = createBuffer(256);
        auto dpuOut = createBuffer(512);
        auto shvWeights = createBuffer(128);
        auto shvOut = createBuffer(1024);
        auto dpuWeights2 = createBuffer(128);
        auto dpuOut2 = createBuffer(128);
        buffers = {dmaIn, shvWeights, shvOut, dpuWeights, dpuOut, dpuWeights2, dpuOut2};

        return LoopBody{createDataInOp(baseOpIdx + 0, {}, {dmaIn}),
                        createDataInOp(baseOpIdx + 1, {}, {shvWeights}),
                        createComputeOp(baseOpIdx + 2, {dmaIn, shvWeights}, {shvOut}, config::ExecutorKind::SHAVE_ACT),
                        createDataInOp(baseOpIdx + 3, {}, {dpuWeights}),
                        createComputeOp(baseOpIdx + 4, {shvOut, dpuWeights}, {dpuOut}, config::ExecutorKind::DPU),
                        createDataInOp(baseOpIdx + 5, {}, {dpuWeights2}),
                        createComputeOp(baseOpIdx + 6, {dpuOut, dpuWeights2}, {dpuOut2}, config::ExecutorKind::DPU),
                        createDataOutOp(baseOpIdx + 7, {dpuOut2}, {})};
    };

    SmallVector<mlir::Value> body0Buffers;
    SmallVector<mlir::Value> body1Buffers;
    auto region = makeVfRegion({makeBody(0, body0Buffers), makeBody(8, body1Buffers)});

    constexpr AddressType memorySize = 16384;
    const auto classifier = classifyVFRegion(region, memorySize);
    ASSERT_TRUE(classifier.classifierSupportedRegion);
    ASSERT_EQ(classifier.largestDpuOpLocalBytes, 768u);
    ASSERT_EQ(classifier.largestShvOpLocalBytes, 1408u);

    const SmallVector<VfStrategyRecipe> forcedStrategies{
            {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::DISABLED,
             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED}};
    const auto result = scenario.getScheduleStrategy(region, memorySize, forcedStrategies);

    ASSERT_FALSE(result.empty());
    ASSERT_EQ(result.schedule.size(), 2u);
    const AddressType dpuBank = classifier.largestDpuOpLocalBytes;
    const AddressType shvBank = classifier.largestShvOpLocalBytes;
    const std::pair<AddressType, AddressType> dpuBank0{0, dpuBank};
    const std::pair<AddressType, AddressType> shvBank0{dpuBank, dpuBank + shvBank};
    const std::pair<AddressType, AddressType> dpuBank1{dpuBank + shvBank, 2 * dpuBank + shvBank};
    const std::pair<AddressType, AddressType> shvBank1{2 * dpuBank + shvBank, 2 * dpuBank + 2 * shvBank};
    EXPECT_LE(result.reservedSize, 2 * dpuBank + 2 * shvBank);

    // The first stage of an iteration is hoisted into the preceding step, so a buffer is
    // looked up across the whole schedule instead of inside one iteration.
    const auto getRange = [&](mlir::Value buffer) -> std::optional<std::pair<AddressType, AddressType>> {
        for (const auto& iterationSchedule : result.schedule) {
            for (const auto& entry : iterationSchedule) {
                for (const auto& [allocatedBuffer, offset] : entry.allocations) {
                    if (allocatedBuffer == buffer) {
                        const auto size = checked_cast<AddressType>(getTotalSize(buffer).count());
                        return std::make_pair(offset, offset + size);
                    }
                }
            }
        }
        return std::nullopt;
    };
    const auto expectInRange = [&](mlir::Value buffer, std::pair<AddressType, AddressType> range) {
        const auto bufferRange = getRange(buffer);
        ASSERT_TRUE(bufferRange.has_value());
        EXPECT_GE(bufferRange->first, range.first);
        EXPECT_LE(bufferRange->second, range.second);
    };

    // Iteration 0 keeps the bank layout the allocator produced.
    ASSERT_EQ(body0Buffers.size(), 7u);
    expectInRange(body0Buffers[0], shvBank0);
    expectInRange(body0Buffers[1], shvBank0);
    expectInRange(body0Buffers[2], shvBank0);
    expectInRange(body0Buffers[3], dpuBank0);
    expectInRange(body0Buffers[4], dpuBank0);
    expectInRange(body0Buffers[5], dpuBank1);
    expectInRange(body0Buffers[6], dpuBank1);

    // The first stage of iteration 1 - its two input DMAs and the compute output - is
    // hoisted into iteration 0's step, so it is relocated above everything iteration 0
    // occupies, still inside the double-buffering area.
    AddressType iteration0HighWater = 0;
    for (auto buffer : body0Buffers) {
        const auto range = getRange(buffer);
        ASSERT_TRUE(range.has_value());
        iteration0HighWater = std::max(iteration0HighWater, range->second);
    }
    const std::pair<AddressType, AddressType> relocationArea{iteration0HighWater, 2 * dpuBank + 2 * shvBank};

    ASSERT_EQ(body1Buffers.size(), 7u);
    expectInRange(body1Buffers[0], relocationArea);
    expectInRange(body1Buffers[1], relocationArea);
    expectInRange(body1Buffers[2], relocationArea);
    // The stages that were not hoisted keep their banks.
    expectInRange(body1Buffers[3], dpuBank0);
    expectInRange(body1Buffers[4], dpuBank0);
    expectInRange(body1Buffers[5], dpuBank1);
    expectInRange(body1Buffers[6], dpuBank1);
}

TEST_F(MLIR_UndefinedVF, PipeliningWithSeparateDpuShvDoubleBufferingUsesPingPongBanksDpu2Shv) {
    UndefinedVF scenario;

    auto makeBody = [&](size_t baseOpIdx, SmallVector<mlir::Value>& buffers) {
        auto dmaIn = createBuffer(256);
        auto dpuWeights = createBuffer(256);
        auto dpuOut = createBuffer(512);
        auto shvWeights = createBuffer(128);
        auto shvOut = createBuffer(1024);
        auto shvWeights2 = createBuffer(128);
        auto shvOut2 = createBuffer(128);
        buffers = {dmaIn, dpuWeights, dpuOut, shvWeights, shvOut, shvWeights2, shvOut2};

        return LoopBody{
                createDataInOp(baseOpIdx + 0, {}, {dmaIn}),
                createDataInOp(baseOpIdx + 1, {}, {dpuWeights}),
                createComputeOp(baseOpIdx + 2, {dmaIn, dpuWeights}, {dpuOut}, config::ExecutorKind::DPU),
                createDataInOp(baseOpIdx + 3, {}, {shvWeights}),
                createComputeOp(baseOpIdx + 4, {dpuOut, shvWeights}, {shvOut}, config::ExecutorKind::SHAVE_ACT),
                createDataInOp(baseOpIdx + 5, {}, {shvWeights2}),
                createComputeOp(baseOpIdx + 6, {shvOut, shvWeights2}, {shvOut2}, config::ExecutorKind::SHAVE_ACT),
                createDataOutOp(baseOpIdx + 7, {shvOut2}, {})};
    };

    SmallVector<mlir::Value> body0Buffers;
    SmallVector<mlir::Value> body1Buffers;
    auto region = makeVfRegion({makeBody(0, body0Buffers), makeBody(8, body1Buffers)});

    constexpr AddressType memorySize = 16384;
    const auto classifier = classifyVFRegion(region, memorySize);
    ASSERT_TRUE(classifier.classifierSupportedRegion);
    ASSERT_EQ(classifier.largestDpuOpLocalBytes, 1024u);
    ASSERT_EQ(classifier.largestShvOpLocalBytes, 1280u);

    const SmallVector<VfStrategyRecipe> forcedStrategies{
            {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::DISABLED,
             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED}};
    const auto result = scenario.getScheduleStrategy(region, memorySize, forcedStrategies);

    ASSERT_FALSE(result.empty());
    ASSERT_EQ(result.schedule.size(), 2u);
    const AddressType dpuBank = classifier.largestDpuOpLocalBytes;
    const AddressType shvBank = classifier.largestShvOpLocalBytes;
    const std::pair<AddressType, AddressType> dpuBank0{0, dpuBank};
    const std::pair<AddressType, AddressType> shvBank0{dpuBank, dpuBank + shvBank};
    const std::pair<AddressType, AddressType> shvBank1{dpuBank + shvBank, dpuBank + 2 * shvBank};
    EXPECT_LE(result.reservedSize, 2 * dpuBank + 2 * shvBank);

    // The first stage of an iteration is hoisted into the preceding step, so a buffer is
    // looked up across the whole schedule instead of inside one iteration.
    const auto getRange = [&](mlir::Value buffer) -> std::optional<std::pair<AddressType, AddressType>> {
        for (const auto& iterationSchedule : result.schedule) {
            for (const auto& entry : iterationSchedule) {
                for (const auto& [allocatedBuffer, offset] : entry.allocations) {
                    if (allocatedBuffer == buffer) {
                        const auto size = checked_cast<AddressType>(getTotalSize(buffer).count());
                        return std::make_pair(offset, offset + size);
                    }
                }
            }
        }
        return std::nullopt;
    };
    const auto expectInRange = [&](mlir::Value buffer, std::pair<AddressType, AddressType> range) {
        const auto bufferRange = getRange(buffer);
        ASSERT_TRUE(bufferRange.has_value());
        EXPECT_GE(bufferRange->first, range.first);
        EXPECT_LE(bufferRange->second, range.second);
    };

    // Iteration 0 keeps the bank layout the allocator produced.
    ASSERT_EQ(body0Buffers.size(), 7u);
    expectInRange(body0Buffers[0], dpuBank0);
    expectInRange(body0Buffers[1], dpuBank0);
    expectInRange(body0Buffers[2], dpuBank0);
    expectInRange(body0Buffers[3], shvBank0);
    expectInRange(body0Buffers[4], shvBank0);
    expectInRange(body0Buffers[5], shvBank1);
    expectInRange(body0Buffers[6], shvBank1);

    // The first stage of iteration 1 - its two input DMAs and the compute output - is
    // hoisted into iteration 0's step, so it is relocated above everything iteration 0
    // occupies, still inside the double-buffering area.
    AddressType iteration0HighWater = 0;
    for (auto buffer : body0Buffers) {
        const auto range = getRange(buffer);
        ASSERT_TRUE(range.has_value());
        iteration0HighWater = std::max(iteration0HighWater, range->second);
    }
    const std::pair<AddressType, AddressType> relocationArea{iteration0HighWater, 2 * dpuBank + 2 * shvBank};

    ASSERT_EQ(body1Buffers.size(), 7u);
    expectInRange(body1Buffers[0], relocationArea);
    expectInRange(body1Buffers[1], relocationArea);
    expectInRange(body1Buffers[2], relocationArea);
    // The stages that were not hoisted keep their banks.
    expectInRange(body1Buffers[3], shvBank0);
    expectInRange(body1Buffers[4], shvBank0);
    expectInRange(body1Buffers[5], shvBank1);
    expectInRange(body1Buffers[6], shvBank1);
}

// Pure DPU graph must reject VF_PIPELINING and fall back to another feasible
// strategy. The resulting local template addresses are replicated identically
// across all iterations (no odd/even bank alternation).
TEST_F(MLIR_UndefinedVF, DpuOnlyGraphDoesNotAlternateBanks) {
    UndefinedVF scenario;
    auto sharedIn = createBuffer(1024);
    auto sharedOut = createBuffer(1024);

    auto mid0 = createBuffer(1024);
    auto mid1 = createBuffer(1024);
    auto mid2 = createBuffer(1024);

    LoopBody body0{createComputeOp(0, {sharedIn}, {mid0}, config::ExecutorKind::DPU),
                   createComputeOp(1, {mid0}, {sharedOut}, config::ExecutorKind::DPU)};
    LoopBody body1{createComputeOp(2, {sharedIn}, {mid1}, config::ExecutorKind::DPU),
                   createComputeOp(3, {mid1}, {sharedOut}, config::ExecutorKind::DPU)};
    LoopBody body2{createComputeOp(4, {sharedIn}, {mid2}, config::ExecutorKind::DPU),
                   createComputeOp(5, {mid2}, {sharedOut}, config::ExecutorKind::DPU)};

    auto region = makeVfRegion({std::move(body0), std::move(body1), std::move(body2)});
    const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/16384);

    ASSERT_EQ(result.schedule.size(), 3u);
    for (size_t opPos = 0; opPos < result.schedule[0].size(); ++opPos) {
        const auto& iter0 = result.schedule[0][opPos].allocations;
        const auto& iter1 = result.schedule[1][opPos].allocations;
        const auto& iter2 = result.schedule[2][opPos].allocations;
        ASSERT_EQ(iter0.size(), iter1.size());
        ASSERT_EQ(iter0.size(), iter2.size());
        for (size_t i = 0; i < iter0.size(); ++i) {
            EXPECT_EQ(iter0[i].second, iter1[i].second);
            EXPECT_EQ(iter0[i].second, iter2[i].second);
        }
    }
}
