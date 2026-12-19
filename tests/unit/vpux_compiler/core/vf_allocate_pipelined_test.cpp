//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/core/scheduling/vf_allocate_linear.hpp"
#include "vpux/compiler/dialect/VPU/utils/scheduling/pipeline_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/scheduling/undefined_vf.hpp"

#include "vpux/compiler/core/scheduling/classifier_vf.hpp"
#include "vpux/compiler/init/dialects_registry.hpp"

#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/MLIRContext.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// Run cmd: npuUnitTests --gtest_filter="MLIR_VFAllocatePipelined.*"

using namespace vpux;
using namespace vpux::VPU;

class MLIR_VFAllocatePipelined : public testing::Test {
protected:
    mlir::MLIRContext _ctx;
    mlir::OpBuilder _builder{&_ctx};
    std::unique_ptr<mlir::Block> _block;

    MLIR_VFAllocatePipelined() {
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

    OpAllocationInfo computeOp(size_t opIdx, const SmallVector<mlir::Value>& inBufs,
                               const SmallVector<mlir::Value>& outBufs,
                               config::ExecutorKind execKind = config::ExecutorKind::DPU) {
        VPURT::TaskQueueType qt{execKind, 0};
        return OpAllocationInfo(opIdx, qt, inBufs, outBufs, AllocationType::COMPUTE);
    }

    OpAllocationInfo dataInOp(size_t opIdx, const SmallVector<mlir::Value>& inBufs,
                              const SmallVector<mlir::Value>& outBufs, uint32_t dmaQueueId) {
        VPURT::TaskQueueType qt{config::ExecutorKind::DMA_NN, dmaQueueId};
        return OpAllocationInfo(opIdx, qt, inBufs, outBufs, AllocationType::DATA_IN);
    }

    OpAllocationInfo dataOutOp(size_t opIdx, const SmallVector<mlir::Value>& inBufs,
                               const SmallVector<mlir::Value>& outBufs, uint32_t dmaQueueId) {
        VPURT::TaskQueueType qt{config::ExecutorKind::DMA_NN, dmaQueueId};
        return OpAllocationInfo(opIdx, qt, inBufs, outBufs, AllocationType::DATA_OUT);
    }

    OpAllocationInfo dataUpdateOp(size_t opIdx, const SmallVector<mlir::Value>& inBufs,
                                  const SmallVector<mlir::Value>& outBufs) {
        return OpAllocationInfo(opIdx, {config::ExecutorKind::DMA_NN, 0}, inBufs, outBufs, AllocationType::DATA_UPDATE);
    }

    ComputeRegion makeVfRegion(std::vector<LoopBody> bodies) {
        auto loop = std::make_unique<SchedulingLoop>();
        loop->type = LoopType::VF;
        loop->loopBodies = std::move(bodies);
        return ComputeRegion(std::move(loop));
    }

    // Builds a 2-iteration PredefinedSchedule: iteration 0 (curr) holds `anchorCount`
    // independent computes of `anchorKind`, iteration 1 (next) holds `leadCount`
    // independent computes of `leadKind` (no inter-dependencies, so every one of them
    // is eligible as its own hoist segment). Op indices are assigned in creation
    // order: anchors first [0, anchorCount), then lead ops [anchorCount, anchorCount +
    // leadCount), which keeps id arithmetic simple for callers that compute the
    // expected post-hoist order (see expectedOverflowHoist below).
    PredefinedSchedule makeOverflowSchedule(config::ExecutorKind anchorKind, size_t anchorCount,
                                            config::ExecutorKind leadKind, size_t leadCount) {
        // `templatePos` mirrors production: both steps replay the same template body, so
        // the position inside a step identifies the stage across iterations. It is what
        // the hoisting approval list of rewriteVFPipelinedScheduleIntoPairwiseSteps()
        // addresses.
        auto makeEntry = [](OpAllocationInfo allocInfo, size_t templatePos) {
            return ComputeExplicitSchedule(allocInfo, /*deallocations=*/{}, /*allocations=*/{}, templatePos);
        };

        size_t opIdx = 0;
        IterationSchedule currStep;
        for (size_t i = 0; i < anchorCount; ++i) {
            currStep.push_back(
                    makeEntry(computeOp(opIdx++, {createBuffer(1024)}, {createBuffer(1024)}, anchorKind), i));
        }

        IterationSchedule nextStep;
        for (size_t i = 0; i < leadCount; ++i) {
            nextStep.push_back(makeEntry(computeOp(opIdx++, {createBuffer(1024)}, {createBuffer(1024)}, leadKind), i));
        }

        return PredefinedSchedule{std::move(currStep), std::move(nextStep)};
    }

    static SmallVector<size_t> opIds(const IterationSchedule& iteration) {
        SmallVector<size_t> ids;
        ids.reserve(iteration.size());
        for (const auto& entry : iteration) {
            ids.push_back(entry.allocInfo.opIdx);
        }
        return ids;
    }

    static void expectNoLiveAllocationOverlap(const PredefinedSchedule& schedule) {
        llvm::DenseMap<mlir::Value, AddressType> live;
        for (const auto& step : schedule) {
            for (const auto& entry : step) {
                for (auto buffer : entry.deallocations) {
                    live.erase(buffer);
                }
                for (const auto& [buffer, offset] : entry.allocations) {
                    const auto size = mlir::cast<mlir::MemRefType>(buffer.getType()).getNumElements();
                    for (const auto& [other, otherOffset] : live) {
                        const auto otherSize = mlir::cast<mlir::MemRefType>(other.getType()).getNumElements();
                        EXPECT_TRUE(offset + size <= otherOffset || otherOffset + otherSize <= offset);
                    }
                    live[buffer] = offset;
                }
            }
        }
    }

    struct ExpectedOverflowHoist {
        bool hoisted = false;
        SmallVector<size_t> schedule0Ids;
        SmallVector<size_t> schedule1Ids;
    };

    // Re-derives groupSegmentsByAnchor's expected outcome for a schedule built by
    // makeOverflowSchedule: with anchorCount == 0 nothing can be hoisted; otherwise
    // every lead segment is assigned 1:1 to an anchor while segments outnumber
    // anchors, and once anchors run out the remaining (overflow) segments are all
    // merged into the last anchor's group.
    static ExpectedOverflowHoist expectedOverflowHoist(size_t anchorCount, size_t leadCount) {
        ExpectedOverflowHoist expected;
        if (anchorCount == 0 || leadCount == 0) {
            for (size_t i = 0; i < anchorCount; ++i) {
                expected.schedule0Ids.push_back(i);
            }
            for (size_t i = 0; i < leadCount; ++i) {
                expected.schedule1Ids.push_back(anchorCount + i);
            }
            return expected;
        }

        const size_t numGroups = std::min(leadCount, anchorCount);
        std::vector<SmallVector<size_t>> groups(numGroups);
        if (leadCount <= anchorCount) {
            for (size_t i = 0; i < leadCount; ++i) {
                groups[i] = {i};
            }
        } else {
            const size_t keepIndividual = anchorCount - 1;
            for (size_t i = 0; i < keepIndividual; ++i) {
                groups[i] = {i};
            }
            SmallVector<size_t> merged;
            for (size_t i = keepIndividual; i < leadCount; ++i) {
                merged.push_back(i);
            }
            groups[anchorCount - 1] = std::move(merged);
        }

        for (size_t anchorIdx = 0; anchorIdx < anchorCount; ++anchorIdx) {
            if (anchorIdx < groups.size()) {
                for (const auto segIdx : groups[anchorIdx]) {
                    expected.schedule0Ids.push_back(anchorCount + segIdx);
                }
            }
            expected.schedule0Ids.push_back(anchorIdx);
        }

        expected.hoisted = true;
        return expected;
    }
};

// Parameterized over (anchorCount, leadCount, kind direction): overflow segments
// beyond the anchor count are always merged into the last anchor's group,
// regardless of how many extra lead-kind ops exist or which kind leads.
TEST_F(MLIR_VFAllocatePipelined, PipeliningHoistMergesFullOverflowChain) {
    struct Case {
        size_t anchorCount;
        size_t leadCount;
    };
    const std::vector<Case> cases = {
            {0, 1},  // no opposite-kind anchor: nothing can be hoisted
            {1, 1},  // 1:1, no overflow, 2 Op case
            {1, 3},  // classic case: 3 independent leads, only 1 anchor
            {1, 4},  // 1 anchor, 4 independent leads (e.g. 1 SHV anchor + 4 DPU leads)
            {2, 2},  // 1:1, no overflow
            {2, 5},  // overflow: first anchor keeps its own, rest merge into the last
            {3, 3},  // 1:1, no overflow
    };

    for (const auto& [anchorCount, leadCount] : cases) {
        for (const auto& [anchorKind, leadKind] :
             {std::pair{config::ExecutorKind::SHAVE_ACT, config::ExecutorKind::DPU},
              std::pair{config::ExecutorKind::DPU, config::ExecutorKind::SHAVE_ACT}}) {
            auto schedule = makeOverflowSchedule(anchorKind, anchorCount, leadKind, leadCount);

            const auto expected = expectedOverflowHoist(anchorCount, leadCount);
            // TO visualize schedules use dumpScheduleASCII as shown below
            // dumpScheduleASCII(schedule, Logger::global(), "before pairwise rewrite", regionIdx);

            VFPipelineRewriteStats stats;
            const bool hoisted =
                    rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule, std::nullopt, std::nullopt, &stats);

            EXPECT_EQ(hoisted, expected.hoisted) << "anchorCount=" << anchorCount << " leadCount=" << leadCount;
            EXPECT_EQ(stats.rewrittenPairs, expected.hoisted ? 1u : 0u);
            EXPECT_EQ(stats.hoistedEntries, expected.hoisted ? leadCount : 0u);
            EXPECT_EQ(stats.hoistedComputeOps, expected.hoisted ? leadCount : 0u);
            ASSERT_EQ(schedule.size(), 2u);
            EXPECT_EQ(opIds(schedule[0]), expected.schedule0Ids)
                    << "anchorCount=" << anchorCount << " leadCount=" << leadCount;
            EXPECT_EQ(opIds(schedule[1]), expected.schedule1Ids)
                    << "anchorCount=" << anchorCount << " leadCount=" << leadCount;

            // TO visualize schedules use dumpScheduleASCII as shown below
            // dumpScheduleASCII(schedule, Logger::global(), "after pairwise rewrite", regionIdx);
        }
    }
}

TEST_F(MLIR_VFAllocatePipelined, HoistsDataUpdateAndTransitiveDmaInputsWithAllocationActions) {
    for (const auto leadKind : {config::ExecutorKind::DPU, config::ExecutorKind::SHAVE_ACT}) {
        const auto otherKind =
                leadKind == config::ExecutorKind::DPU ? config::ExecutorKind::SHAVE_ACT : config::ExecutorKind::DPU;
        for (const size_t chainLength : {1u, 3u}) {
            SCOPED_TRACE(::testing::Message()
                         << "leadKind=" << static_cast<int>(leadKind) << " chainLength=" << chainLength);
            auto sharedInput = createBuffer(1024);
            auto makeStep = [&](size_t firstId) {
                IterationSchedule step;
                auto input = sharedInput;
                auto append = [&](OpAllocationInfo info) {
                    SmallVector<std::pair<mlir::Value, AddressType>> allocations;
                    for (auto output : info.outBuffers) {
                        allocations.emplace_back(output, step.size() * 1024);
                    }
                    step.emplace_back(info, SmallVector<mlir::Value>{}, std::move(allocations));
                    step.back().templatePos = step.size() - 1;
                };
                for (size_t dma = 0; dma < chainLength; ++dma) {
                    auto output = createBuffer(1024);
                    if (dma == 0 && chainLength > 1) {
                        append(dataInOp(firstId++, {}, {output}, 0));
                    } else {
                        append(dataUpdateOp(firstId++, {input}, {output}));
                    }
                    input = output;
                    if (dma == 0 && chainLength > 1) {
                        // A transfer between two required producers must retain its
                        // allocation actions when the contiguous range moves.
                        append(dataInOp(firstId++, {}, {createBuffer(1024)}, 1));
                    }
                }
                auto firstOutput = createBuffer(1024);
                auto secondOutput = createBuffer(1024);
                append(computeOp(firstId++, {input}, {firstOutput}, leadKind));
                if (chainLength > 1) {
                    step.back().deallocations.push_back(step.front().allocInfo.outBuffers.front());
                }
                append(computeOp(firstId++, {firstOutput}, {secondOutput}, otherKind));
                append(computeOp(firstId, {secondOutput}, {createBuffer(1024)}, leadKind));
                return step;
            };

            PredefinedSchedule schedule{makeStep(0), makeStep(100)};
            const auto original = schedule;
            const auto hoistedCount = original[1].size() - 2;
            SmallVector<size_t> expectedFirst;
            for (size_t pos = 0; pos < original[0].size(); ++pos) {
                if (pos == hoistedCount) {
                    for (size_t nextPos = 0; nextPos < hoistedCount; ++nextPos) {
                        expectedFirst.push_back(original[1][nextPos].allocInfo.opIdx);
                    }
                }
                expectedFirst.push_back(original[0][pos].allocInfo.opIdx);
            }
            const SmallVector<size_t> expectedSecond{original[1][hoistedCount].allocInfo.opIdx,
                                                     original[1][hoistedCount + 1].allocInfo.opIdx};

            ASSERT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule));
            EXPECT_EQ(opIds(schedule[0]), expectedFirst);
            EXPECT_EQ(opIds(schedule[1]), expectedSecond);
            for (const auto& step : original) {
                for (const auto& before : step) {
                    size_t occurrences = 0;
                    for (const auto& rewrittenStep : schedule) {
                        for (const auto& after : rewrittenStep) {
                            if (before.allocInfo.opIdx != after.allocInfo.opIdx) {
                                continue;
                            }
                            ++occurrences;
                            EXPECT_EQ(after.allocations, before.allocations);
                            EXPECT_EQ(after.deallocations, before.deallocations);
                            EXPECT_EQ(after.templatePos, before.templatePos);
                        }
                    }
                    EXPECT_EQ(occurrences, 1u);
                }
            }
        }
    }
}

TEST_F(MLIR_VFAllocatePipelined, KeepsComputeDependingOnUnhoistedShaveThroughDataUpdate) {
    auto makeEntry = [](OpAllocationInfo info) {
        return ComputeExplicitSchedule(info, {}, {});
    };
    auto first = createBuffer(1024);
    auto shaveOutput = createBuffer(1024);
    auto copied = createBuffer(1024);
    PredefinedSchedule schedule{{makeEntry(computeOp(0, {}, {createBuffer(1024)})),
                                 makeEntry(computeOp(1, {}, {createBuffer(1024)}, config::ExecutorKind::SHAVE_ACT)),
                                 makeEntry(computeOp(2, {}, {createBuffer(1024)}))},
                                {makeEntry(computeOp(10, {}, {first})),
                                 makeEntry(computeOp(11, {first}, {shaveOutput}, config::ExecutorKind::SHAVE_ACT)),
                                 makeEntry(dataUpdateOp(12, {shaveOutput}, {copied})),
                                 makeEntry(computeOp(13, {copied}, {createBuffer(1024)}))}};

    // The independent first DPU still moves, while the later DPU and its copy
    // retain their dependency on the next iteration's SHAVE.
    ASSERT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule));
    EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{0, 10, 1, 2}));
    EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{11, 12, 13}));
}

TEST_F(MLIR_VFAllocatePipelined, HoistsDataUpdateDependingOnAlreadySelectedProducer) {
    auto makeEntry = [](OpAllocationInfo info) {
        return ComputeExplicitSchedule(info, {}, {});
    };
    auto sharedInput = createBuffer(1024);
    auto first = createBuffer(1024);
    auto copied = createBuffer(1024);
    auto second = createBuffer(1024);
    auto shaveOutput = createBuffer(1024);
    PredefinedSchedule schedule{
            {makeEntry(computeOp(0, {}, {createBuffer(1024)})),
             makeEntry(computeOp(1, {}, {createBuffer(1024)}, config::ExecutorKind::SHAVE_ACT)),
             makeEntry(computeOp(2, {}, {createBuffer(1024)}))},
            {makeEntry(dataInOp(10, {}, {sharedInput}, 0)), makeEntry(computeOp(11, {sharedInput}, {first})),
             makeEntry(dataUpdateOp(12, {first}, {copied})), makeEntry(computeOp(13, {copied, sharedInput}, {second})),
             makeEntry(computeOp(14, {second}, {shaveOutput}, config::ExecutorKind::SHAVE_ACT)),
             makeEntry(computeOp(15, {shaveOutput}, {createBuffer(1024)}))}};

    ASSERT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule));
    // Both the copy's compute producer and the shared DMA are already selected.
    // They must precede the dependent segment and be emitted only once.
    EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{0, 10, 11, 12, 13, 1, 2}));
    EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{14, 15}));
}

TEST_F(MLIR_VFAllocatePipelined, KeepsInterveningDataInWithInnerLoopDependency) {
    auto makeEntry = [](const OpAllocationInfo& info) {
        return ComputeExplicitSchedule(info, {}, {});
    };
    auto first = createBuffer(1024);
    auto input = createBuffer(1024);
    auto copied = createBuffer(1024);
    auto dependentDataIn = dataInOp(13, {}, {createBuffer(1024)}, 1);
    dependentDataIn.hasInnerLoopDependency = true;
    PredefinedSchedule schedule{
            {makeEntry(computeOp(0, {}, {createBuffer(1024)})),
             makeEntry(computeOp(1, {}, {createBuffer(1024)}, config::ExecutorKind::SHAVE_ACT)),
             makeEntry(computeOp(2, {}, {createBuffer(1024)}))},
            {makeEntry(computeOp(10, {}, {first})),
             makeEntry(computeOp(11, {first}, {createBuffer(1024)}, config::ExecutorKind::SHAVE_ACT)),
             makeEntry(dataInOp(12, {}, {input}, 0)), makeEntry(dependentDataIn),
             makeEntry(dataUpdateOp(14, {input}, {copied})), makeEntry(computeOp(15, {copied}, {createBuffer(1024)}))}};

    ASSERT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule));
    EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{0, 10, 1, 2}));
    EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{11, 12, 13, 14, 15}));
}

TEST_F(MLIR_VFAllocatePipelined, KeepsDmaProducerUsedByUnhoistedCompute) {
    for (const auto leadKind : {config::ExecutorKind::DPU, config::ExecutorKind::SHAVE_ACT}) {
        const auto otherKind =
                leadKind == config::ExecutorKind::DPU ? config::ExecutorKind::SHAVE_ACT : config::ExecutorKind::DPU;
        for (const auto dmaType : {AllocationType::DATA_IN, AllocationType::DATA_UPDATE}) {
            SCOPED_TRACE(::testing::Message()
                         << "leadKind=" << static_cast<int>(leadKind) << " dmaType=" << static_cast<int>(dmaType));
            auto makeEntry = [](const OpAllocationInfo& info) {
                return ComputeExplicitSchedule(info, {}, {});
            };
            auto input = createBuffer(1024);
            auto copied = createBuffer(1024);
            auto first = createBuffer(1024);
            auto second = createBuffer(1024);
            auto producer = dmaType == AllocationType::DATA_IN ? dataInOp(10, {}, {copied}, 0)
                                                               : dataUpdateOp(10, {input}, {copied});
            PredefinedSchedule schedule{{makeEntry(computeOp(0, {}, {createBuffer(1024)}, leadKind)),
                                         makeEntry(computeOp(1, {}, {createBuffer(1024)}, otherKind)),
                                         makeEntry(computeOp(2, {}, {createBuffer(1024)}, leadKind))},
                                        {makeEntry(producer), makeEntry(computeOp(11, {copied}, {first}, leadKind)),
                                         makeEntry(computeOp(12, {first, copied}, {second}, otherKind)),
                                         makeEntry(computeOp(13, {second}, {createBuffer(1024)}, leadKind))}};
            const auto original = schedule;

            EXPECT_FALSE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule));
            EXPECT_EQ(opIds(schedule[0]), opIds(original[0]));
            EXPECT_EQ(opIds(schedule[1]), opIds(original[1]));
        }
    }
}

TEST_F(MLIR_VFAllocatePipelined, HoistsMultiWriterBufferWithAllocationOwner) {
    auto shared = createBuffer(1024);
    auto source = createBuffer(1024);
    auto anchorOutput = createBuffer(1024);
    auto makeEntry = [](OpAllocationInfo info, SmallVector<std::pair<mlir::Value, AddressType>> allocations = {}) {
        return ComputeExplicitSchedule(std::move(info), /*deallocations=*/{}, std::move(allocations));
    };

    PredefinedSchedule schedule{
            {makeEntry(computeOp(0, {}, {anchorOutput}, config::ExecutorKind::SHAVE_ACT))},
            {makeEntry(dataUpdateOp(1, {source}, {shared}), {{shared, 0}}),
             makeEntry(dataInOp(2, {source}, {shared}, 0)), makeEntry(computeOp(3, {shared}, {createBuffer(1024)}))}};
    const auto original = schedule;

    EXPECT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule));
    EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{1, 2, 3, 0}));
    EXPECT_TRUE(schedule[1].empty());
}

TEST_F(MLIR_VFAllocatePipelined, PipeliningHoistAlternatingPairRequiresExplicitApproval) {
    auto currentOutput = createBuffer(256);
    auto nextOutput = createBuffer(256);
    const auto makeSchedule = [&]() {
        return PredefinedSchedule{
                {ComputeExplicitSchedule(computeOp(0, {}, {currentOutput}), {}, {}, 0),
                 ComputeExplicitSchedule(computeOp(1, {currentOutput}, {}, config::ExecutorKind::SHAVE_ACT), {}, {},
                                         1)},
                {ComputeExplicitSchedule(computeOp(2, {}, {nextOutput}), {}, {}, 0),
                 ComputeExplicitSchedule(computeOp(3, {nextOutput}, {}, config::ExecutorKind::SHAVE_ACT), {}, {}, 1)}};
    };

    auto schedule = makeSchedule();
    EXPECT_FALSE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule));
    EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{0, 1}));
    EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{2, 3}));

    schedule = makeSchedule();
    EXPECT_FALSE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule, mlir::DenseSet<size_t>{}));
    EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{0, 1}));
    EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{2, 3}));

    schedule = makeSchedule();
    EXPECT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule, mlir::DenseSet<size_t>{0}));
    EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{0, 2, 1}));
    EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{3}));
}

// Only the stages listed in the approval set leave their iteration; the rest stay put
// even though they are dependency-safe and would be hoisted otherwise.
TEST_F(MLIR_VFAllocatePipelined, PipeliningHoistOnlyApprovedTemplatePositions) {
    constexpr size_t anchorCount = 1;
    constexpr size_t leadCount = 3;
    // makeOverflowSchedule numbers the anchor op 0 and the lead ops 1..3, with the lead
    // ops sitting at template positions 0..2 of the second step.
    const auto makeSchedule = [&]() {
        return makeOverflowSchedule(config::ExecutorKind::SHAVE_ACT, anchorCount, config::ExecutorKind::DPU, leadCount);
    };

    // No restriction: every lead stage is hoisted, overflow merged into the single anchor.
    {
        auto schedule = makeSchedule();
        EXPECT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule));
        ASSERT_EQ(schedule.size(), 2u);
        EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{1, 2, 3, 0}));
        EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{}));
    }

    // Approve template positions 0 and 2 only: the stage at position 1 (opIdx 2) stays in
    // its own iteration, the other two are hoisted before the anchor.
    {
        auto schedule = makeSchedule();
        const mlir::DenseSet<size_t> approved{0, 2};
        EXPECT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule, approved));
        ASSERT_EQ(schedule.size(), 2u);
        EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{1, 3, 0}));
        EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{2}));
    }

    // Nothing approved: the schedule is left untouched and no hoisting is reported.
    {
        auto schedule = makeSchedule();
        const mlir::DenseSet<size_t> approved;
        EXPECT_FALSE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule, approved));
        ASSERT_EQ(schedule.size(), 2u);
        EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{0}));
        EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{1, 2, 3}));
    }
}

TEST_F(MLIR_VFAllocatePipelined, SeparateBufferingAcceptsMultipleComputesOnBothExecutors) {
    for (const auto first : {config::ExecutorKind::DPU, config::ExecutorKind::SHAVE_ACT}) {
        const auto second =
                first == config::ExecutorKind::DPU ? config::ExecutorKind::SHAVE_ACT : config::ExecutorKind::DPU;
        auto makeBody = [&](size_t base) {
            auto input = createBuffer(256);
            auto intermediate0 = createBuffer(256);
            auto intermediate1 = createBuffer(256);
            auto intermediate2 = createBuffer(256);
            auto output = createBuffer(256);
            return LoopBody{dataInOp(base, {}, {input}, 0),
                            computeOp(base + 1, {input}, {intermediate0}, first),
                            computeOp(base + 2, {intermediate0}, {intermediate1}, second),
                            computeOp(base + 3, {intermediate1}, {intermediate2}, first),
                            computeOp(base + 4, {intermediate2}, {output}, second),
                            dataOutOp(base + 5, {output}, {}, 0)};
        };
        auto region = makeVfRegion({makeBody(0), makeBody(6)});
        ASSERT_TRUE(isScheduleApprovedForDpuAndShvDoubleBuffering(region));

        constexpr AddressType memoryLimit = 4096;
        const auto classifier = classifyVFRegion(region, memoryLimit);
        ASSERT_TRUE(classifier.classifierSupportedRegion);
        VfSchedStrategyDescriptor params;
        params.separateDpuAndShvDoubleBuffering = VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED;
        const auto result = VfAllocateLinear(region, classifier, memoryLimit, params).performAllocation();
        ASSERT_TRUE(result.feasible);
        EXPECT_TRUE(result.spilledBuffers.empty());
        EXPECT_NE(result.executorKindToPoolRanges.find(config::ExecutorKind::DPU),
                  result.executorKindToPoolRanges.end());
        EXPECT_NE(result.executorKindToPoolRanges.find(config::ExecutorKind::SHAVE_ACT),
                  result.executorKindToPoolRanges.end());

        const SmallVector<VfStrategyRecipe> strategies{
                {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::DISABLED,
                 VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
                 VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED}};
        EXPECT_FALSE(UndefinedVF().getScheduleStrategy(region, memoryLimit, strategies).empty());
    }
}

TEST_F(MLIR_VFAllocatePipelined, SeparateBufferingThreeIterationsDoNotOverlapHoistedInputWithTailResult) {
    const auto verifyRelocation = [&](config::ExecutorKind firstExecutor) {
        const auto secondExecutor = firstExecutor == config::ExecutorKind::DPU ? config::ExecutorKind::SHAVE_ACT
                                                                               : config::ExecutorKind::DPU;
        SmallVector<SmallVector<mlir::Value>> iterationBuffers;
        auto makeBody = [&](size_t base) {
            auto a = createBuffer(256);
            auto b = createBuffer(256);
            auto x = createBuffer(256);
            auto c = createBuffer(256);
            auto d = createBuffer(256);
            auto y = createBuffer(256);
            auto z = createBuffer(256);
            iterationBuffers.push_back({a, b, x, c, d, y, z});
            return LoopBody{dataInOp(base, {}, {a}, 0),
                            computeOp(base + 1, {a}, {b}, firstExecutor),
                            dataInOp(base + 2, {}, {x}, 0),
                            computeOp(base + 3, {b, x}, {c}, secondExecutor),
                            computeOp(base + 4, {c}, {d}, firstExecutor),
                            dataInOp(base + 5, {}, {y}, 0),
                            computeOp(base + 6, {d, y}, {z}, secondExecutor),
                            dataOutOp(base + 7, {z}, {}, 0)};
        };
        auto region = makeVfRegion({makeBody(0), makeBody(8), makeBody(16)});
        constexpr AddressType memoryLimit = 4096;
        ASSERT_TRUE(isScheduleApprovedForDpuAndShvDoubleBuffering(region));
        const auto classifier = classifyVFRegion(region, memoryLimit);
        ASSERT_TRUE(classifier.classifierSupportedRegion);
        ASSERT_TRUE(classifier.iterationIdentityHolds);

        VfSchedStrategyDescriptor params;
        params.separateDpuAndShvDoubleBuffering = VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED;
        const auto linear = VfAllocateLinear(region, classifier, memoryLimit, params).performAllocation();
        ASSERT_TRUE(linear.feasible);
        ASSERT_TRUE(linear.spilledBuffers.empty());
        const auto allocationOffset = [&](mlir::Value target) -> std::optional<AddressType> {
            for (const auto& entry : linear.iterationSchedule) {
                for (const auto& [buffer, offset] : entry.allocations) {
                    if (buffer == target) {
                        return offset;
                    }
                }
            }
            return std::nullopt;
        };
        ASSERT_EQ(iterationBuffers.size(), 3u);
        const auto& templateBuffers = iterationBuffers.front();
        const auto aOffset = allocationOffset(templateBuffers[0]);
        const auto dOffset = allocationOffset(templateBuffers[4]);
        ASSERT_TRUE(aOffset.has_value());
        ASSERT_TRUE(dOffset.has_value());
        ASSERT_EQ(dOffset.value(), aOffset.value());

        // Hoisting iteration 2's input and first DPU into iteration 1 must not leave
        // that input live when iteration 1's later DPU reuses the template range.
        const SmallVector<VfStrategyRecipe> strategies{
                {VPU::VFScenario::VF_DPU_SHV_DOUBLE_BUFFERING, VfSchedStrategyDescriptor::IntraIterFetch::DISABLED,
                 VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
                 VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED}};
        LoopScheduleResult scheduled;
        ASSERT_NO_THROW(scheduled = UndefinedVF().getScheduleStrategy(region, memoryLimit, strategies));
        ASSERT_FALSE(scheduled.empty());
        EXPECT_EQ(scheduled.schedule.size(), 3u);
        EXPECT_GT(scheduled.pipelineHoistedComputeOps, 0u);
        EXPECT_LE(scheduled.reservedSize + linear.persistentReservedBytes, memoryLimit);

        const auto& pools = linear.executorKindToPoolRanges.at(firstExecutor);
        ASSERT_EQ(pools.size(), 2u);
        const auto& usedPool = pools[0];
        const auto& freePool = pools[1];
        for (size_t iteration = 0; iteration < iterationBuffers.size(); ++iteration) {
            SCOPED_TRACE(iteration);
            for (size_t bufferIdx = 0; bufferIdx < templateBuffers.size(); ++bufferIdx) {
                SCOPED_TRACE(bufferIdx);
                const auto originalOffset = allocationOffset(templateBuffers[bufferIdx]);
                ASSERT_TRUE(originalOffset.has_value());
                const bool inUsedPool =
                        originalOffset.value() >= usedPool.begin && originalOffset.value() + 256 <= usedPool.end;
                const auto expectedOffset = iteration % 2 == 1 && inUsedPool
                                                    ? freePool.begin + originalOffset.value() - usedPool.begin
                                                    : originalOffset.value();
                std::optional<AddressType> actualOffset;
                for (const auto& step : scheduled.schedule) {
                    for (const auto& entry : step) {
                        for (const auto& [buffer, offset] : entry.allocations) {
                            if (buffer == iterationBuffers[iteration][bufferIdx]) {
                                ASSERT_FALSE(actualOffset.has_value());
                                actualOffset = offset;
                            }
                        }
                    }
                }
                ASSERT_TRUE(actualOffset.has_value());
                EXPECT_EQ(actualOffset.value(), expectedOffset);
            }
        }
    };
    verifyRelocation(config::ExecutorKind::DPU);
    verifyRelocation(config::ExecutorKind::SHAVE_ACT);
}

TEST_F(MLIR_VFAllocatePipelined, SeparateBufferingAcceptsSingleComputeAfterOppositeExecutor) {
    for (const auto first : {config::ExecutorKind::DPU, config::ExecutorKind::SHAVE_ACT}) {
        const auto second =
                first == config::ExecutorKind::DPU ? config::ExecutorKind::SHAVE_ACT : config::ExecutorKind::DPU;
        auto region = makeVfRegion(
                {LoopBody{computeOp(0, {}, {}, first), computeOp(1, {}, {}, first), computeOp(2, {}, {}, second)}});
        EXPECT_TRUE(isScheduleApprovedForDpuAndShvDoubleBuffering(region));
    }
}

TEST_F(MLIR_VFAllocatePipelined, SeparateBufferingRejectsEmptySingleExecutorAndUnsupportedCompute) {
    auto empty = makeVfRegion({});
    EXPECT_FALSE(isScheduleApprovedForDpuAndShvDoubleBuffering(empty));
    auto emptyBody = makeVfRegion({LoopBody{}});
    EXPECT_FALSE(isScheduleApprovedForDpuAndShvDoubleBuffering(emptyBody));
    for (const auto executor : {config::ExecutorKind::DPU, config::ExecutorKind::SHAVE_ACT}) {
        auto region = makeVfRegion({LoopBody{computeOp(0, {}, {}, executor)}});
        EXPECT_FALSE(isScheduleApprovedForDpuAndShvDoubleBuffering(region));
    }
    auto unsupported = makeVfRegion({LoopBody{computeOp(0, {}, {}, config::ExecutorKind::DPU),
                                              computeOp(1, {}, {}, config::ExecutorKind::SHAVE_ACT),
                                              computeOp(2, {}, {}, config::ExecutorKind::UNKNOWN)}});
    EXPECT_FALSE(isScheduleApprovedForDpuAndShvDoubleBuffering(unsupported));
}

TEST_F(MLIR_VFAllocatePipelined, MatchesUndefinedVFPipeliningToLinearHalfMemoryModel) {
    auto sharedIn = createBuffer(1024);
    auto sharedOut = createBuffer(1024);
    auto t00 = createBuffer(1024);
    auto t10 = createBuffer(1024);

    LoopBody body0{computeOp(0, {sharedIn}, {t00}, config::ExecutorKind::DPU),
                   computeOp(1, {t00}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};
    LoopBody body1{computeOp(2, {sharedIn}, {t10}, config::ExecutorKind::DPU),
                   computeOp(3, {t10}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};
    auto region = makeVfRegion({body0, body1});

    constexpr AddressType memoryLimit = 16384;

    const auto classifier = classifyVFRegion(region, memoryLimit);
    ASSERT_TRUE(classifier.iterationIdentityHolds);
    const AddressType oneBankBudget = (memoryLimit + classifier.persistentCandidateTotalBytes) / 2;

    const VfSchedStrategyDescriptor params{VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
                                           VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED};

    const auto linearOneBank = VfAllocateLinear(region, classifier, oneBankBudget, params).performAllocation();
    ASSERT_TRUE(linearOneBank.feasible);

    UndefinedVF scenario;
    // Pin the search to iteration pipelining: this test models that strategy's
    // half-memory budget, not the per-executor double buffering one.
    const SmallVector<VfStrategyRecipe> forcedStrategies{
            {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED}};
    const auto scheduled = scenario.getScheduleStrategy(region, memoryLimit, forcedStrategies);
    ASSERT_FALSE(scheduled.empty());
    ASSERT_EQ(scheduled.schedule.size(), 2u);

    ASSERT_GE(linearOneBank.peakUsedBytes, linearOneBank.persistentReservedBytes);
    const AddressType linearVolatile = linearOneBank.peakUsedBytes - linearOneBank.persistentReservedBytes;
    const AddressType expectedReserved = 2 * linearVolatile;

    EXPECT_EQ(scheduled.reservedSize, expectedReserved);
    EXPECT_EQ(scheduled.sharedExternalBuffers, linearOneBank.sharedExternalBuffers);
}

// If VF_PIPELINING is infeasible for a recipe, strategy search should continue
// and pick the first feasible fallback.
// Both pipelining flavors - per-executor double buffering and iteration pipelining - are infeasible, so the
// search has to walk past both of them and settle on a non-pipelining strategy.
TEST_F(MLIR_VFAllocatePipelined, RunStrategySearchFallsBackWhenPipeliningIsInfeasible) {
    bool seenDoubleBuffering = false;
    bool seenPipelining = false;
    bool seenFallback = false;

    UndefinedVF::AllocatorFn allocator = [&](const VfStrategyRecipe& recipe) {
        VfAllocateResult r;
        if (recipe.id == VPU::VFScenario::VF_DPU_SHV_DOUBLE_BUFFERING || recipe.id == VPU::VFScenario::VF_PIPELINING) {
            seenDoubleBuffering |= recipe.id == VPU::VFScenario::VF_DPU_SHV_DOUBLE_BUFFERING;
            seenPipelining |= recipe.id == VPU::VFScenario::VF_PIPELINING;
            r.feasible = false;
            r.peakUsedBytes = 9999;
            return r;
        }

        seenFallback = true;
        r.feasible = true;
        r.peakUsedBytes = 1024;
        return r;
    };

    UndefinedVF scenario;
    const auto outcome = scenario.runStrategySearch(allocator);

    EXPECT_TRUE(seenDoubleBuffering);
    EXPECT_TRUE(seenPipelining);
    EXPECT_TRUE(seenFallback);
    ASSERT_TRUE(outcome.selectedVFStrategy.has_value());
    EXPECT_NE(outcome.selectedVFStrategy->id, VPU::VFScenario::VF_DPU_SHV_DOUBLE_BUFFERING);
    EXPECT_NE(outcome.selectedVFStrategy->id, VPU::VFScenario::VF_PIPELINING);
    EXPECT_TRUE(outcome.result.feasible);
}

// When VF_PIPELINING is selected, odd iterations use upper-bank offsets while
// even iterations keep base template addresses.
TEST_F(MLIR_VFAllocatePipelined, PipeliningAlternatesEvenOddBanks) {
    UndefinedVF scenario;

    auto sharedIn = createBuffer(1024);
    auto sharedOut = createBuffer(1024);

    auto mid0 = createBuffer(2048);
    auto mid1 = createBuffer(2048);
    auto mid2 = createBuffer(2048);

    LoopBody body0{computeOp(0, {sharedIn}, {mid0}, config::ExecutorKind::DPU),
                   computeOp(1, {mid0}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};
    LoopBody body1{computeOp(2, {sharedIn}, {mid1}, config::ExecutorKind::DPU),
                   computeOp(3, {mid1}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};
    LoopBody body2{computeOp(4, {sharedIn}, {mid2}, config::ExecutorKind::DPU),
                   computeOp(5, {mid2}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};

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
        for (const auto& iteration : schedule) {
            for (const auto& entry : iteration) {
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

// Explicit DPU->SHV VF graph example to document the pipelined memory model:
// one-bank allocation must fit in CMX/2, and full pipelined footprint is
// persistent + 2 * bankSize.
TEST_F(MLIR_VFAllocatePipelined, DpuShvGraphDoubleBufferingBudgetIsExplicit) {
    auto sharedIn = createBuffer(1024);
    auto sharedOut = createBuffer(1024);

    // Iteration 0
    auto dpuOut0 = createBuffer(3072);

    // Iteration 1
    auto dpuOut1 = createBuffer(3072);

    LoopBody body0{computeOp(0, {sharedIn}, {dpuOut0}, config::ExecutorKind::DPU),
                   computeOp(1, {dpuOut0}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};
    LoopBody body1{computeOp(2, {sharedIn}, {dpuOut1}, config::ExecutorKind::DPU),
                   computeOp(3, {dpuOut1}, {sharedOut}, config::ExecutorKind::SHAVE_ACT)};
    auto region = makeVfRegion({std::move(body0), std::move(body1)});

    constexpr AddressType memoryLimit = 16384;
    const auto classifier = classifyVFRegion(region, memoryLimit);
    ASSERT_TRUE(classifier.iterationIdentityHolds);
    const AddressType oneBankBudget = (memoryLimit + classifier.persistentCandidateTotalBytes) / 2;

    const VfSchedStrategyDescriptor params{VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
                                           VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED};

    const auto linearOneBank = VfAllocateLinear(region, classifier, oneBankBudget, params).performAllocation();
    ASSERT_TRUE(linearOneBank.feasible);

    UndefinedVF scenario;

    const SmallVector<VfStrategyRecipe> forcedStrategies{
            {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED}};

    const auto scheduled = scenario.getScheduleStrategy(region, memoryLimit, forcedStrategies);
    ASSERT_FALSE(scheduled.empty());
    ASSERT_EQ(scheduled.schedule.size(), 2u);

    ASSERT_GE(linearOneBank.peakUsedBytes, linearOneBank.persistentReservedBytes);
    const AddressType oneBankVolatile = linearOneBank.peakUsedBytes - linearOneBank.persistentReservedBytes;
    const AddressType bankSize = oneBankVolatile;

    EXPECT_EQ(scheduled.reservedSize, 2 * bankSize);
    EXPECT_EQ(scheduled.sharedExternalBuffers, linearOneBank.sharedExternalBuffers);
    EXPECT_LE(scheduled.reservedSize + linearOneBank.persistentReservedBytes, memoryLimit);

    auto findAllocAddrForBuffer = [](const auto& schedule, mlir::Value target) -> std::optional<AddressType> {
        for (const auto& iteration : schedule) {
            for (const auto& entry : iteration) {
                for (const auto& [buf, addr] : entry.allocations) {
                    if (buf == target) {
                        return addr;
                    }
                }
            }
        }
        return std::nullopt;
    };

    const auto evenAddr = findAllocAddrForBuffer(scheduled.schedule, dpuOut0);
    const auto oddAddr = findAllocAddrForBuffer(scheduled.schedule, dpuOut1);
    ASSERT_TRUE(evenAddr.has_value());
    ASSERT_TRUE(oddAddr.has_value());
    const auto size = checked_cast<AddressType>(getTotalSize(dpuOut0).count());

    EXPECT_EQ(oddAddr.value(), evenAddr.value() + bankSize);
    EXPECT_LT(evenAddr.value(), oddAddr.value());

    EXPECT_LE(evenAddr.value() + size, bankSize);
    EXPECT_GE(oddAddr.value(), bankSize);
    EXPECT_LE(oddAddr.value() + size, scheduled.reservedSize);
}

// Documents the VF_PIPELINING memory budget formula:
//   persistentCandidateBytes = persistentCandidateTotalBytes (single copy across banks)
//   largestOpLocalBytes      = peakBaselineBytes - persistentCandidateBytes
//   oneBankBudget            = (memoryLimit + persistentCandidateBytes) / 2
// Feasibility requires 2*largestOpLocalBytes + persistentCandidateBytes <= memoryLimit.
TEST_F(MLIR_VFAllocatePipelined, PipeliningMemoryBudgetFormulaMatchesWorkedExample) {
    auto sharedIn = createBuffer(1024);        // persistent: reused by every iteration, feeds DPU directly
    auto dpuWeightSource = createBuffer(256);  // persistent: external source, fetched by DMA_IN for DPU
    auto dmaSource = createBuffer(256);        // persistent: external source, fetched by DMA_IN for SHV
    auto tapSink = createBuffer(512);          // persistent: external sink, drained by DMA_OUT after DPU
    auto sharedOut = createBuffer(1024);       // persistent: external sink, drained by DMA_OUT after SHV

    auto dpuOut0 = createBuffer(3072);  // temporary: fresh per-iteration DPU output
    auto dpuOut1 = createBuffer(3072);
    auto dpuWeightTile0 = createBuffer(256);  // temporary: fresh per-iteration DMA-fetched tile for DPU
    auto dpuWeightTile1 = createBuffer(256);
    auto extraWeight0 = createBuffer(256);  // temporary: fresh per-iteration DMA-fetched tile for SHV
    auto extraWeight1 = createBuffer(256);
    auto shvOut0 = createBuffer(1024);  // temporary: fresh per-iteration SHV output, drained via DMA_OUT
    auto shvOut1 = createBuffer(1024);

    LoopBody body0{dataInOp(0, {dpuWeightSource}, {dpuWeightTile0}, 0),
                   computeOp(1, {sharedIn, dpuWeightTile0}, {dpuOut0}, config::ExecutorKind::DPU),
                   dataOutOp(2, {dpuOut0}, {tapSink}, 0),
                   dataInOp(3, {dmaSource}, {extraWeight0}, 0),
                   computeOp(4, {dpuOut0, extraWeight0}, {shvOut0}, config::ExecutorKind::SHAVE_ACT),
                   dataOutOp(5, {shvOut0}, {sharedOut}, 0)};
    LoopBody body1{dataInOp(6, {dpuWeightSource}, {dpuWeightTile1}, 0),
                   computeOp(7, {sharedIn, dpuWeightTile1}, {dpuOut1}, config::ExecutorKind::DPU),
                   dataOutOp(8, {dpuOut1}, {tapSink}, 0),
                   dataInOp(9, {dmaSource}, {extraWeight1}, 0),
                   computeOp(10, {dpuOut1, extraWeight1}, {shvOut1}, config::ExecutorKind::SHAVE_ACT),
                   dataOutOp(11, {shvOut1}, {sharedOut}, 0)};
    auto region = makeVfRegion({std::move(body0), std::move(body1)});

    constexpr AddressType memoryLimit = 16384;
    const auto classifier = classifyVFRegion(region, memoryLimit);
    ASSERT_TRUE(classifier.iterationIdentityHolds);

    // persistentCandidateBytes: sharedIn(1024) + dpuWeightSource(256) + dmaSource(256) + tapSink(512)
    // + sharedOut(1024) = 3072. Every one of these has no in-loop producer (externally fetched) or
    // no in-loop consumer (an escaping sink) - the same "persistent, single copy" pattern,
    // regardless of whether the op touching it is COMPUTE, DMA_IN, or DMA_OUT.
    const AddressType persistentCandidateBytes = classifier.persistentCandidateTotalBytes;
    EXPECT_EQ(persistentCandidateBytes, 3072u);

    // loopBodyNoSpillPeakBytes = max COMPUTE op footprint:
    //   DPU: sharedIn(1024) + dpuWeightTile(256) + dpuOut(3072) = 4352
    //   SHV: dpuOut(3072) + extraWeight(256) + shvOut(1024)     = 4352  (tie, DPU found first wins)
    // The winning op (DPU) contributes its own PERSISTENT_CANDIDATE input (sharedIn=1024) as
    // largestComputeOpWeights, so peakBaselineBytes = 4352 + (3072 - 1024) = 6400.
    EXPECT_EQ(classifier.peakBaselineBytes, 6400u);

    // largestOpLocalBytes = peakBaselineBytes - persistentCandidateBytes = 6400 - 3072 = 3328
    // (DPU's footprint minus its own weight)
    const AddressType largestOpLocalBytes = saturatingSub(classifier.peakBaselineBytes, persistentCandidateBytes);
    EXPECT_EQ(largestOpLocalBytes, 3328u);

    // Feasibility gate: 2*largestOpLocalBytes + persistentCandidateBytes <= memoryLimit
    EXPECT_LE(2 * largestOpLocalBytes + persistentCandidateBytes, memoryLimit);

    // oneBankBudget = (memoryLimit + persistentCandidateBytes) / 2 = (16384 + 3072) / 2 = 9728
    const AddressType oneBankBudget = (memoryLimit + persistentCandidateBytes) / 2;
    EXPECT_EQ(oneBankBudget, 9728u);

    // The real allocator, run with oneBankBudget (not a blind memoryLimit/2 split), must produce
    // the same one-bank schedule UndefinedVF selects for VF_PIPELINING.
    const VfSchedStrategyDescriptor params{VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
                                           VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED};
    const auto oneBankResult = VfAllocateLinear(region, classifier, oneBankBudget, params).performAllocation();
    ASSERT_TRUE(oneBankResult.feasible);
    ASSERT_GE(oneBankResult.peakUsedBytes, oneBankResult.persistentReservedBytes);
    const AddressType bankSize = oneBankResult.peakUsedBytes - oneBankResult.persistentReservedBytes;

    UndefinedVF scenario;
    // Pin the search to iteration pipelining: this test models that strategy's
    // half-memory budget, not the per-executor double buffering one.
    const SmallVector<VfStrategyRecipe> forcedStrategies{
            {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED}};
    const auto scheduled = scenario.getScheduleStrategy(region, memoryLimit, forcedStrategies);
    ASSERT_FALSE(scheduled.empty());
    EXPECT_EQ(scheduled.reservedSize, 2 * bankSize);
    EXPECT_LE(scheduled.reservedSize + oneBankResult.persistentReservedBytes, memoryLimit);
}

TEST_F(MLIR_VFAllocatePipelined, PipeliningSimpleAlternatingBodiesKeepPerIterationReplay) {
    UndefinedVF scenario;

    auto verifySimpleCase = [&](config::ExecutorKind firstKind, config::ExecutorKind secondKind) {
        auto sharedIn = createBuffer(1024);
        auto sharedOut = createBuffer(1024);
        auto dmaSource0 = createBuffer(1024);
        auto dmaSource1 = createBuffer(1024);
        auto stage0Sink = createBuffer(1024);
        auto stage1Sink = createBuffer(1024);
        auto makeBody = [&](size_t baseOpIdx, mlir::Value midBuf) {
            auto firstDma0 = createBuffer(256);
            auto firstDma1 = createBuffer(256);
            auto secondDma0 = createBuffer(256);
            auto secondDma1 = createBuffer(256);
            return LoopBody{dataInOp(baseOpIdx + 0, {dmaSource0}, {firstDma0}, 0),
                            dataInOp(baseOpIdx + 1, {dmaSource1}, {firstDma1}, 1),
                            computeOp(baseOpIdx + 2, {sharedIn, firstDma0, firstDma1}, {midBuf}, firstKind),
                            dataOutOp(baseOpIdx + 3, {midBuf}, {stage0Sink}, 0),
                            dataInOp(baseOpIdx + 4, {dmaSource0}, {secondDma0}, 0),
                            dataInOp(baseOpIdx + 5, {dmaSource1}, {secondDma1}, 1),
                            computeOp(baseOpIdx + 6, {midBuf, secondDma0, secondDma1}, {sharedOut}, secondKind),
                            dataOutOp(baseOpIdx + 7, {sharedOut}, {stage1Sink}, 1)};
        };

        auto mid0 = createBuffer(1024);
        auto mid1 = createBuffer(1024);
        auto mid2 = createBuffer(1024);
        auto mid3 = createBuffer(1024);

        auto region = makeVfRegion({makeBody(0, mid0), makeBody(8, mid1), makeBody(16, mid2), makeBody(24, mid3)});

        const SmallVector<VfStrategyRecipe> forcedStrategies{
                {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
                 VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
                 VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED}};

        const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/65536, forcedStrategies);
        ASSERT_EQ(result.schedule.size(), 4u);
        EXPECT_TRUE(result.enableIterationOverlap);

        auto opIds = [](const IterationSchedule& iteration) {
            SmallVector<size_t> ids;
            ids.reserve(iteration.size());
            for (const auto& entry : iteration) {
                ids.push_back(entry.allocInfo.opIdx);
            }
            return ids;
        };

        EXPECT_EQ(opIds(result.schedule[0]), (SmallVector<size_t>{0, 1, 2, 3, 4, 5, 6, 7}));
        EXPECT_EQ(opIds(result.schedule[1]), (SmallVector<size_t>{8, 9, 10, 11, 12, 13, 14, 15}));
        EXPECT_EQ(opIds(result.schedule[2]), (SmallVector<size_t>{16, 17, 18, 19, 20, 21, 22, 23}));
        EXPECT_EQ(opIds(result.schedule[3]), (SmallVector<size_t>{24, 25, 26, 27, 28, 29, 30, 31}));
    };

    verifySimpleCase(config::ExecutorKind::DPU, config::ExecutorKind::SHAVE_ACT);
    verifySimpleCase(config::ExecutorKind::SHAVE_ACT, config::ExecutorKind::DPU);
}

TEST_F(MLIR_VFAllocatePipelined, PipeliningComplexAlternatingBodiesHoistWavefrontStages) {
    UndefinedVF scenario;

    auto verifyComplexCase = [&](config::ExecutorKind firstKind, config::ExecutorKind secondKind) {
        auto sharedIn = createBuffer(1024);
        auto sharedOut = createBuffer(1024);
        auto dmaSource0 = createBuffer(1024);
        auto dmaSource1 = createBuffer(1024);
        auto stage0Sink = createBuffer(1024);
        auto stage1Sink = createBuffer(1024);
        auto stage2Sink = createBuffer(1024);
        auto makeBody = [&](size_t baseOpIdx, mlir::Value stage0Buf, mlir::Value stage1Buf) {
            auto stage0Dma0 = createBuffer(256);
            auto stage0Dma1 = createBuffer(256);
            auto stage1Dma0 = createBuffer(256);
            auto stage1Dma1 = createBuffer(256);
            auto stage2Dma0 = createBuffer(256);
            auto stage2Dma1 = createBuffer(256);
            return LoopBody{dataInOp(baseOpIdx + 0, {dmaSource0}, {stage0Dma0}, 0),
                            dataInOp(baseOpIdx + 1, {dmaSource1}, {stage0Dma1}, 1),
                            computeOp(baseOpIdx + 2, {sharedIn, stage0Dma0, stage0Dma1}, {stage0Buf}, firstKind),
                            dataOutOp(baseOpIdx + 3, {stage0Buf}, {stage0Sink}, 0),
                            dataInOp(baseOpIdx + 4, {dmaSource0}, {stage1Dma0}, 0),
                            dataInOp(baseOpIdx + 5, {dmaSource1}, {stage1Dma1}, 1),
                            computeOp(baseOpIdx + 6, {stage0Buf, stage1Dma0, stage1Dma1}, {stage1Buf}, secondKind),
                            dataOutOp(baseOpIdx + 7, {stage1Buf}, {stage1Sink}, 1),
                            dataInOp(baseOpIdx + 8, {dmaSource0}, {stage2Dma0}, 0),
                            dataInOp(baseOpIdx + 9, {dmaSource1}, {stage2Dma1}, 1),
                            computeOp(baseOpIdx + 10, {stage1Buf, stage2Dma0, stage2Dma1}, {sharedOut}, firstKind),
                            dataOutOp(baseOpIdx + 11, {sharedOut}, {stage2Sink}, 0)};
        };

        auto buf0 = createBuffer(1024);
        auto buf1 = createBuffer(1024);
        auto buf2 = createBuffer(1024);
        auto buf3 = createBuffer(1024);
        auto buf4 = createBuffer(1024);
        auto buf5 = createBuffer(1024);
        auto buf6 = createBuffer(1024);
        auto buf7 = createBuffer(1024);

        auto region = makeVfRegion({makeBody(0, buf0, buf1), makeBody(12, buf2, buf3), makeBody(24, buf4, buf5),
                                    makeBody(36, buf6, buf7)});

        // This test covers the iteration-pipelining hoisting path, so pin the search to
        // that recipe instead of letting the production priority list decide (it prefers
        // the per-executor double-buffering recipe, which lays the banks out differently).
        const SmallVector<VfStrategyRecipe> forcedStrategies{
                {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::ENABLED,
                 VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
                 VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::DISABLED}};

        const auto result = scenario.getScheduleStrategy(region, /*memorySize=*/65536, forcedStrategies);
        ASSERT_EQ(result.schedule.size(), 4u);
        EXPECT_FALSE(result.enableIterationOverlap);

        auto opIds = [](const IterationSchedule& iteration) {
            SmallVector<size_t> ids;
            ids.reserve(iteration.size());
            for (const auto& entry : iteration) {
                ids.push_back(entry.allocInfo.opIdx);
            }
            return ids;
        };

        EXPECT_EQ(opIds(result.schedule[0]), (SmallVector<size_t>{0, 1, 2, 3, 12, 13, 14, 4, 5, 6, 7, 8, 9, 10, 11}));
        EXPECT_EQ(opIds(result.schedule[1]), (SmallVector<size_t>{15, 24, 25, 26, 16, 17, 18, 19, 20, 21, 22, 23}));
        EXPECT_EQ(opIds(result.schedule[2]), (SmallVector<size_t>{27, 36, 37, 38, 28, 29, 30, 31, 32, 33, 34, 35}));
        EXPECT_EQ(opIds(result.schedule[3]), (SmallVector<size_t>{39, 40, 41, 42, 43, 44, 45, 46, 47}));
    };

    verifyComplexCase(config::ExecutorKind::DPU, config::ExecutorKind::SHAVE_ACT);
    verifyComplexCase(config::ExecutorKind::SHAVE_ACT, config::ExecutorKind::DPU);
}

// Pure DPU VF graph must skip VF_PIPELINING and keep identical local template
// addresses across iterations.
TEST_F(MLIR_VFAllocatePipelined, DpuOnlyGraphDoesNotAlternateBanks) {
    UndefinedVF scenario;
    auto sharedIn = createBuffer(1024);
    auto sharedOut = createBuffer(1024);

    auto mid0 = createBuffer(1024);
    auto mid1 = createBuffer(1024);
    auto mid2 = createBuffer(1024);

    LoopBody body0{computeOp(0, {sharedIn}, {mid0}, config::ExecutorKind::DPU),
                   computeOp(1, {mid0}, {sharedOut}, config::ExecutorKind::DPU)};
    LoopBody body1{computeOp(2, {sharedIn}, {mid1}, config::ExecutorKind::DPU),
                   computeOp(3, {mid1}, {sharedOut}, config::ExecutorKind::DPU)};
    LoopBody body2{computeOp(4, {sharedIn}, {mid2}, config::ExecutorKind::DPU),
                   computeOp(5, {mid2}, {sharedOut}, config::ExecutorKind::DPU)};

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

// `reused` overlaps `oldBuffer` in CMX, so allocating it depends on op 12 releasing
// `oldBuffer`. The release in turn depends on the lead-DPU producers/users in ops
// 10 and 11. The complete dependency closure is hoistable (DPU + DMA), therefore
// all four entries must move in their original order before the SHV anchor:
//   DPU(10 allocate old) -> DPU(11 use old) -> DMA(12 free old) -> DPU(13 allocate reused).
TEST_F(MLIR_VFAllocatePipelined, HoistsRequiredDeallocationBeforeReusedRange) {
    auto oldBuffer = createBuffer(128);
    auto intermediate = createBuffer(128);
    auto reused = createBuffer(128);

    PredefinedSchedule schedule{
            {ComputeExplicitSchedule(computeOp(0, {}, {}, config::ExecutorKind::SHAVE_ACT), {}, {})},
            {ComputeExplicitSchedule(computeOp(10, {}, {oldBuffer}), {}, {{oldBuffer, 4096}}),
             ComputeExplicitSchedule(computeOp(11, {oldBuffer}, {intermediate}), {}, {{intermediate, 4224}}),
             ComputeExplicitSchedule(dataOutOp(12, {intermediate}, {}, 0), {oldBuffer}, {}),
             ComputeExplicitSchedule(computeOp(13, {}, {reused}), {}, {{reused, 4160}}),
             ComputeExplicitSchedule(computeOp(14, {reused}, {}, config::ExecutorKind::SHAVE_ACT), {}, {})}};

    ASSERT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule));
    EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{10, 11, 12, 13, 0}));
    EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{14}));
}

// `reused` again overlaps `oldBuffer`, but its required release in op 12 depends
// on the SHV user in op 11. A lead-DPU wave cannot move that opposite-executor
// compute, so the unsafe reuse chain (11, 12, 13) must remain in the source step.
// Independent DPU op 14 is still hoisted, demonstrating that one blocked closure
// does not disable unrelated pipelining opportunities.
TEST_F(MLIR_VFAllocatePipelined, KeepsUnsafeReuseButHoistsIndependentCompute) {
    auto oldBuffer = createBuffer(128);
    auto shaveOutput = createBuffer(128);
    auto reused = createBuffer(128);
    auto independent = createBuffer(128);

    PredefinedSchedule schedule{
            {ComputeExplicitSchedule(computeOp(0, {}, {}, config::ExecutorKind::SHAVE_ACT), {}, {})},
            {ComputeExplicitSchedule(computeOp(10, {}, {oldBuffer}), {}, {{oldBuffer, 4096}}),
             ComputeExplicitSchedule(computeOp(11, {oldBuffer}, {shaveOutput}, config::ExecutorKind::SHAVE_ACT), {},
                                     {{shaveOutput, 4224}}),
             ComputeExplicitSchedule(dataOutOp(12, {createBuffer(128)}, {}, 0), {oldBuffer}, {}),
             ComputeExplicitSchedule(computeOp(13, {}, {reused}), {}, {{reused, 4160}}),
             ComputeExplicitSchedule(computeOp(14, {}, {independent}), {}, {{independent, 8192}})}};

    ASSERT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule));
    EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{10, 14, 0}));
    EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{11, 12, 13}));
}

// A shared output can have multiple writers while its allocation action is
// attached only to the first one. Hoisting the later writer by itself would
// produce an invalid schedule:
//
//   before:  next = [DATA_UPDATE: alloc+write] -> [DPU: write]
//
//   broken:  curr = [DPU: write] -> [SHV anchor]
//            next = [DATA_UPDATE: alloc+write]
//                         allocation owner -X-> writer
//
// closeHoistRange follows the DPU output back to the entry that owns its
// allocation and moves the closed range as one unit:
//
//   after:   curr = [DATA_UPDATE: alloc+write]
//                         -> [DPU: write] -> [SHV anchor]
//            next = []
//
// This preserves allocation ownership without giving up the wavefront hoist.
TEST_F(MLIR_VFAllocatePipelined, HoistsSharedOutputWithItsAllocationOwner) {
    auto shared = createBuffer(1024);
    auto source = createBuffer(1024);
    auto anchorOutput = createBuffer(1024);

    auto makeEntry = [](OpAllocationInfo info, SmallVector<std::pair<mlir::Value, AddressType>> allocations = {}) {
        return ComputeExplicitSchedule(std::move(info), /*deallocations=*/{}, std::move(allocations));
    };

    PredefinedSchedule schedule{{makeEntry(computeOp(0, {}, {anchorOutput}, config::ExecutorKind::SHAVE_ACT))},
                                {makeEntry(dataUpdateOp(1, {source}, {shared}), {{shared, 0}}),
                                 makeEntry(computeOp(2, {}, {shared}, config::ExecutorKind::DPU))}};
    EXPECT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule));
    EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{1, 2, 0}));
    EXPECT_TRUE(schedule[1].empty());
}

TEST_F(MLIR_VFAllocatePipelined, ReusesBankOnlyAfterLastConflictingRelease) {
    auto oldBuffer = createBuffer(128);
    auto reused = createBuffer(128);
    auto laterBuffer = createBuffer(128);
    IterationSchedule hoisted{ComputeExplicitSchedule(computeOp(10, {}, {reused}), {}, {{reused, 64}})};
    IterationSchedule current{ComputeExplicitSchedule(computeOp(0, {}, {oldBuffer}), {}, {{oldBuffer, 0}}),
                              ComputeExplicitSchedule(computeOp(1, {oldBuffer}, {}), {}, {}),
                              ComputeExplicitSchedule(dataOutOp(2, {}, {}, 0), {oldBuffer}, {})};

    // `reused` [64, 192) overlaps `oldBuffer` [0, 128), so it can be inserted only
    // after entry 2 releases `oldBuffer`. Anchor 3 is the end of this schedule.
    EXPECT_EQ(findPipelineBankReuseAnchor(current, hoisted), std::optional<size_t>{3});
    current.emplace_back(computeOp(3, {}, {laterBuffer}), SmallVector<mlir::Value>{},
                         SmallVector<std::pair<mlir::Value, AddressType>>{{laterBuffer, 128}});
    // `laterBuffer` [128, 256) also overlaps `reused`. It has no deallocation, so
    // reaching the end of the schedule does not end its lifetime and no anchor is safe.
    EXPECT_FALSE(findPipelineBankReuseAnchor(current, hoisted).has_value());
    current.emplace_back(dataOutOp(4, {}, {}, 0), SmallVector<mlir::Value>{laterBuffer},
                         SmallVector<std::pair<mlir::Value, AddressType>>{});
    // Once entry 4 releases `laterBuffer`, insertion at the new end (anchor 5) is safe.
    EXPECT_EQ(findPipelineBankReuseAnchor(current, hoisted), std::optional<size_t>{5});

    // Moving `reused` to [256, 384) removes both overlaps, allowing insertion at 0.
    hoisted.front().allocations.front().second = 256;
    EXPECT_EQ(findPipelineBankReuseAnchor(current, hoisted), std::optional<size_t>{0});
}

TEST_F(MLIR_VFAllocatePipelined, BankReuseDelaysHoistPastReleaseAndOppositeInputDmas) {
    for (const bool releaseBank : {false, true}) {
        for (const bool lateAnchor : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "releaseBank=" << releaseBank << " lateAnchor=" << lateAnchor);
            auto oldBuffer = createBuffer(128);
            auto reused = createBuffer(128);
            auto dmaOutput = createBuffer(128);
            PredefinedSchedule schedule{
                    {ComputeExplicitSchedule(computeOp(0, {}, {oldBuffer}, config::ExecutorKind::SHAVE_ACT), {},
                                             {{oldBuffer, 0}}),
                     ComputeExplicitSchedule(computeOp(1, {oldBuffer}, {}), {}, {}),
                     ComputeExplicitSchedule(
                             dataInOp(2, {}, {dmaOutput}, 0),
                             releaseBank ? SmallVector<mlir::Value>{oldBuffer} : SmallVector<mlir::Value>{},
                             {{dmaOutput, 1024}}),
                     ComputeExplicitSchedule(computeOp(3, {dmaOutput}, {}), {}, {})},
                    {ComputeExplicitSchedule(computeOp(10, {}, {reused}, config::ExecutorKind::SHAVE_ACT), {},
                                             {{reused, 64}}),
                     ComputeExplicitSchedule(computeOp(11, {reused}, {}), {}, {}),
                     ComputeExplicitSchedule(computeOp(12, {}, {}), {}, {})}};
            if (lateAnchor) {
                schedule[0].emplace_back(computeOp(4, {}, {}), SmallVector<mlir::Value>{},
                                         SmallVector<std::pair<mlir::Value, AddressType>>{});
            }
            for (size_t pos = 0; pos < schedule[0].size(); ++pos) {
                schedule[0][pos].templatePos = pos;
            }
            const auto original = schedule;
            const bool expected = releaseBank && lateAnchor;
            EXPECT_EQ(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule, std::nullopt, 3), expected);
            if (expected) {
                EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{0, 1, 2, 3, 10, 4}));
                EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{11, 12}));
                EXPECT_EQ(schedule[0][4].allocations, original[1][0].allocations);
            } else {
                EXPECT_EQ(opIds(schedule[0]), opIds(original[0]));
                EXPECT_EQ(opIds(schedule[1]), opIds(original[1]));
            }
        }
    }
}

TEST_F(MLIR_VFAllocatePipelined, BankReusePreservesBoundaryForAllocationHoistedIntoPreviousStep) {
    auto carried = createBuffer(128);
    auto reused = createBuffer(128);
    PredefinedSchedule schedule{{ComputeExplicitSchedule(computeOp(0, {carried}, {}), {}, {}, 1),
                                 ComputeExplicitSchedule(dataOutOp(1, {}, {}, 0), {carried}, {}, 2),
                                 ComputeExplicitSchedule(computeOp(2, {}, {}), {}, {}, 3)},
                                {ComputeExplicitSchedule(computeOp(10, {}, {reused}, config::ExecutorKind::SHAVE_ACT),
                                                         {}, {{reused, 0}}, 0),
                                 ComputeExplicitSchedule(computeOp(11, {reused}, {}), {}, {}, 1),
                                 ComputeExplicitSchedule(computeOp(12, {}, {}), {}, {}, 3)}};

    ASSERT_TRUE(rewriteVFPipelinedScheduleIntoPairwiseSteps(schedule, std::nullopt, 3));
    EXPECT_EQ(opIds(schedule[0]), (SmallVector<size_t>{0, 1, 10, 2}));
    EXPECT_EQ(opIds(schedule[1]), (SmallVector<size_t>{11, 12}));
}

TEST_F(MLIR_VFAllocatePipelined, SeparateBufferingHoistsDpuIntoItsUnusedPoolBeforeShavePool) {
    auto makeBody = [&](size_t base) {
        auto weights = createBuffer(1024);
        auto matmulOutput = createBuffer(256);
        auto scales = createBuffer(256);
        auto zeroPoints = createBuffer(64);
        auto correctedOutput = createBuffer(256);
        return LoopBody{dataInOp(base, {}, {weights}, 0),
                        computeOp(base + 1, {weights}, {matmulOutput}, config::ExecutorKind::DPU),
                        dataInOp(base + 2, {}, {scales}, 0),
                        dataInOp(base + 3, {}, {zeroPoints}, 0),
                        computeOp(base + 4, {matmulOutput, scales, zeroPoints}, {correctedOutput},
                                  config::ExecutorKind::SHAVE_ACT),
                        dataOutOp(base + 5, {correctedOutput}, {}, 0)};
    };
    auto region = makeVfRegion({makeBody(0), makeBody(6), makeBody(12), makeBody(18)});
    const SmallVector<VfStrategyRecipe> strategies{
            {VPU::VFScenario::VF_DPU_SHV_DOUBLE_BUFFERING, VfSchedStrategyDescriptor::IntraIterFetch::DISABLED,
             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED}};
    const auto result = UndefinedVF().getScheduleStrategy(region, 8192, strategies);
    ASSERT_FALSE(result.empty());
    EXPECT_GT(result.pipelineHoistedComputeOps, 0);
    ASSERT_FALSE(result.schedule.empty());
    const auto firstStepIds = opIds(result.schedule.front());
    auto nextDpu = llvm::find(firstStepIds, 7);
    auto currentShave = llvm::find(firstStepIds, 4);
    ASSERT_NE(nextDpu, firstStepIds.end());
    ASSERT_NE(currentShave, firstStepIds.end());
    EXPECT_LT(nextDpu, currentShave);

    expectNoLiveAllocationOverlap(result.schedule);
}
