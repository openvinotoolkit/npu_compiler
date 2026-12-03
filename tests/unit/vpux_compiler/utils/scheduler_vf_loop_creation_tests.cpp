//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "scheduler_test_utils.hpp"

#include "../core/feasible_memory_scheduler_test_utils.hpp"
#include "common/nce_utils.hpp"
#include "common/utils.hpp"

#include "vpux/compiler/core/attributes/shape.hpp"
#include "vpux/compiler/core/cost_model_utils.hpp"
#include "vpux/compiler/core/feasible_memory_scheduler.hpp"
#include "vpux/compiler/core/types/quantile_types/types.hpp"
#include "vpux/compiler/dialect/VPU/utils/cost_model/cost_model.hpp"
#include "vpux/compiler/dialect/VPU/utils/manual_strategy_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/scheduling/loop_schedule_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/scheduling/undefined_vf.hpp"
#include "vpux/compiler/dialect/VPUIP/IR/dialect.hpp"
#include "vpux/compiler/dialect/VPUIP/transforms/passes.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/sw_utils.hpp"

#include <mlir/Dialect/Async/IR/Async.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Support/LLVM.h>

// Run cmd: npuUnitTests --gtest_filter="MLIR_SchedulerVFLoopCreationTest.*"

using namespace vpux;

class MLIR_SchedulerVFLoopCreationTest : public MLIR_SchedulerLoopCreationTestBase {};

namespace {

// Reduced orca-prefill-cut-old-format.mlir topology: IC dequants each feed N
// convolutions, followed by N independent reductions over the IC contributions.
mlir::OwningOpRef<mlir::ModuleOp> createICInnerVfModule(mlir::MLIRContext* ctx, config::Platform platform, size_t numIC,
                                                        size_t convsPerDequant) {
    auto loc = mlir::UnknownLoc::get(ctx);
    auto module = mlir::ModuleOp::create(loc);
    module->setAttr(config::PlatformAttr::name, config::PlatformAttr::get(ctx, platform));
    auto builder = mlir::OpBuilder::atBlockBegin(module.getBody());
    const auto cmx = IndexedSymbolAttr::get(ctx, stringifyEnum(VPU::MemoryKind::CMX_NN), 0);
    const auto ddr = IndexedSymbolAttr::get(ctx, stringifyEnum(VPU::MemoryKind::DDR), 0);
    const auto f16 = builder.getF16Type();
    const auto actType = getMemRefType({1, 16, 4, 4}, f16, DimsOrder::NHWC, cmx);
    const auto weightType = getMemRefType({16, 16, 1, 1}, f16, DimsOrder::NHWC, cmx);
    const auto quantWeightType = getMemRefType({16, 16, 1, 1}, builder.getIntegerType(2, false), DimsOrder::NHWC, cmx);
    const auto scaleType = getMemRefType({16, 1, 1, 1}, f16, DimsOrder::NCHW, cmx);
    const auto weightTableType = getMemRefType({16, 1, 1, 4}, builder.getIntegerType(32, true), DimsOrder::OIYX, cmx);
    const auto outputType = getMemRefType({1, 16, 4, 4}, f16, DimsOrder::NHWC, ddr);
    const SmallVector<mlir::Type> kernelTypes{quantWeightType, scaleType, weightType};
    auto kernel = VPUIP::createBuiltInFunction(module, "builtin_DynamicDequantize", kernelTypes, "dynamic_dequantize",
                                               "dynamic_dequantize.cpp", "DynamicDequantize", Logger::global());
    const SmallVector<mlir::Type> inputTypes{
            getMemRefType({1, 16, 4, 4}, f16, DimsOrder::NHWC, ddr),
            getMemRefType({16, 16, 1, 1}, builder.getIntegerType(2, false), DimsOrder::NHWC, ddr),
            getMemRefType({16, 1, 1, 1}, f16, DimsOrder::NCHW, ddr),
            getMemRefType({16, 1, 1, 4}, builder.getIntegerType(32, true), DimsOrder::OIYX, ddr)};
    auto func = mlir::func::FuncOp::create(builder, loc, "main", builder.getFunctionType(inputTypes, {}));
    builder.setInsertionPointToStart(func.addEntryBlock());

    const auto createAsyncTask = [&](config::ExecutorKind executor, mlir::ValueRange dependencies, auto createTask) {
        auto exec = mlir::async::ExecuteOp::create(
                builder, loc, mlir::TypeRange{}, dependencies, mlir::ValueRange{},
                [&](mlir::OpBuilder& taskBuilder, mlir::Location taskLoc, mlir::ValueRange) {
                    createTask(taskBuilder);
                    mlir::async::YieldOp::create(taskBuilder, taskLoc, mlir::ValueRange{});
                });
        VPUIP::VPUIPDialect::setExecutor(exec, IndexedSymbolAttr::get(ctx, stringifyEnum(executor)));
        exec->setAttr(cycleCostAttrName, builder.getI64IntegerAttr(1000));
        return exec.getToken();
    };
    const auto createAsyncDma = [&](mlir::Value input, mlir::Value output, mlir::ValueRange dependencies) {
        return createAsyncTask(config::ExecutorKind::DMA_NN, dependencies, [&](mlir::OpBuilder& taskBuilder) {
            VPUIP::NNDMAOp::create(taskBuilder, loc, input, output);
        });
    };

    auto activation = mlir::memref::AllocOp::create(builder, loc, actType);
    auto activationReady = createAsyncDma(func.getArgument(0), activation, {});
    auto quantWeights = mlir::memref::AllocOp::create(builder, loc, quantWeightType);
    auto quantWeightsReady = createAsyncDma(func.getArgument(1), quantWeights, {});
    auto scales = mlir::memref::AllocOp::create(builder, loc, scaleType);
    auto scalesReady = createAsyncDma(func.getArgument(2), scales, {});
    auto weightTable = mlir::memref::AllocOp::create(builder, loc, weightTableType);
    auto weightTableReady = createAsyncDma(func.getArgument(3), weightTable, {});
    auto mpeEngine = createMPEEngineAttr(ctx, platform);

    const auto markCompute = [&](mlir::Operation* op, size_t iteration) {
        op->setAttr(VF_LOOP_INDEX_ATTR_NAME, builder.getI64IntegerAttr(0));
        op->setAttr(VF_LOOP_TILE_INDEX_ATTR_NAME, builder.getI64IntegerAttr(iteration));
    };
    const auto addVariant = [&](mlir::OpBuilder& taskBuilder, VPUIP::NCEClusterTaskOp op) {
        taskBuilder.setInsertionPointToStart(&op.getVariants().front());
        createDPUTaskOp(taskBuilder, {0, 0, 0}, {3, 3, 15});
        taskBuilder.setInsertionPointAfter(op);
    };

    for (size_t iteration = 0; iteration < 2; ++iteration) {
        SmallVector<mlir::Value> partialSums(convsPerDequant);
        SmallVector<mlir::Value> partialSumsReady(convsPerDequant);
        for (size_t ic = 0; ic < numIC; ++ic) {
            auto weights = mlir::memref::AllocOp::create(builder, loc, weightType);
            const SmallVector<mlir::Value> inputs{quantWeights, scales};
            const SmallVector<mlir::Value> outputs{weights};
            auto dequantReady = createAsyncTask(
                    config::ExecutorKind::SHAVE_ACT, {quantWeightsReady, scalesReady},
                    [&](mlir::OpBuilder& taskBuilder) {
                        auto dequant = VPUIP::SwKernelOp::create(taskBuilder, loc, inputs, outputs, kernel,
                                                                 taskBuilder.getI64IntegerAttr(0));
                        VPUIP::initSwKernel(dequant, inputs, outputs, {}, Logger::global(), nullptr);
                        markCompute(dequant, iteration);
                    });

            for (size_t n = 0; n < convsPerDequant; ++n) {
                auto convOutput = mlir::memref::AllocOp::create(builder, loc, actType);
                auto convReady = createAsyncTask(
                        config::ExecutorKind::DPU, {activationReady, dequantReady, weightTableReady},
                        [&](mlir::OpBuilder& taskBuilder) {
                            auto conv = createNCEClusterTaskOp(taskBuilder, ctx, loc, 1, 0, 1, activation, weights,
                                                               weightTable, convOutput, mpeEngine);
                            markCompute(conv, iteration);
                            addVariant(taskBuilder, conv);
                        });
                if (ic == 0) {
                    partialSums[n] = convOutput;
                    partialSumsReady[n] = convReady;
                    continue;
                }
                auto addOutput = mlir::memref::AllocOp::create(builder, loc, actType);
                auto addReady = createAsyncTask(
                        config::ExecutorKind::DPU, {partialSumsReady[n], convReady}, [&](mlir::OpBuilder& taskBuilder) {
                            auto add = createNCEClusterTaskOp(taskBuilder, ctx, loc, 1, 0, 1, partialSums[n],
                                                              convOutput, nullptr, addOutput, mpeEngine);
                            add.setTaskType(VPUIP::NCETaskType::ELTWISE);
                            add.setEltwiseTypeAttr(VPU::EltwiseTypeAttr::get(ctx, VPU::EltwiseType::ADD));
                            add.setKernelSizeAttr(nullptr);
                            add.setKernelStridesAttr(nullptr);
                            markCompute(add, iteration);
                            addVariant(taskBuilder, add);
                        });
                partialSums[n] = addOutput;
                partialSumsReady[n] = addReady;
            }
        }
        for (size_t n = 0; n < convsPerDequant; ++n) {
            auto output = mlir::memref::AllocOp::create(builder, loc, outputType);
            createAsyncDma(partialSums[n], output, {partialSumsReady[n]});
        }
    }
    mlir::func::ReturnOp::create(builder, loc);
    return module;
}

void checkICInnerVfPattern(mlir::ModuleOp module, size_t computesPerIteration, bool expectedMatch) {
    ASSERT_TRUE(mlir::succeeded(module.verify()));
    auto func = module.lookupSymbol<mlir::func::FuncOp>("main");
    ASSERT_TRUE(func);
    AliasesInfo aliasInfo{func};
    AsyncDepsInfo depsInfo{func};
    auto regions = getComputeRegionsFromAsyncExec(aliasInfo, depsInfo);
    size_t vfRegions = 0;
    for (const auto& region : regions) {
        if (region.getLoopType() != LoopType::VF) {
            continue;
        }
        ++vfRegions;
        EXPECT_EQ(region.vfLoopIndex, 0u);
        ASSERT_EQ(region.schedulingLoop->loopBodies.size(), 2u);
        for (const auto& body : region.schedulingLoop->loopBodies) {
            EXPECT_EQ(llvm::count_if(body,
                                     [](const auto& op) {
                                         return op.allocationType == AllocationType::COMPUTE;
                                     }),
                      computesPerIteration);
            for (const auto& op : body) {
                auto execOp = depsInfo.getExecuteOpAtIndex(op.opIdx);
                for (auto nce : execOp.getBody()->getOps<VPUIP::NCEClusterTaskOp>()) {
                    if (nce.getTaskType() == VPUIP::NCETaskType::ELTWISE) {
                        ASSERT_EQ(op.inBuffers.size(), 2u);
                        ASSERT_EQ(op.outBuffers.size(), 1u);
                    }
                }
            }
        }
        EXPECT_EQ(region.isICInnerVFRegion, expectedMatch);
    }
    ASSERT_EQ(vfRegions, 1u) << "The matcher must run on a VF region, even for rejected patterns";
}

void checkICInnerVfDefaultOffScheduling(mlir::ModuleOp module, config::Platform platform, size_t expectedVfRegions,
                                        size_t expectedScheduledVfRegions) {
    ASSERT_TRUE(mlir::succeeded(module.verify()));
    auto func = module.lookupSymbol<mlir::func::FuncOp>("main");
    ASSERT_TRUE(func);
    auto aliasesInfo = AliasesInfoMemType<VPU::MemoryKind::CMX_NN>{func};
    AsyncDepsInfo depsInfo{func};
    auto regions = getComputeRegionsFromAsyncExec(aliasesInfo, depsInfo);
    const auto vfRegions = llvm::count_if(regions, [](const auto& region) {
        return region.getLoopType() == LoopType::VF;
    });
    ASSERT_EQ(vfRegions, expectedVfRegions);

    constexpr AddressType memorySize = 2 * 1024 * 1024;
    auto schedules =
            VPU::generateLoopSchedules(regions, memorySize, /*enableVfUndefinedScheduler=*/false, Logger::global());
    ASSERT_EQ(schedules.scheduleResults.size(), expectedScheduledVfRegions);

    auto liveRanges = MemLiveRangeInfoMemType<VPU::MemoryKind::CMX_NN>{func, aliasesInfo};
    const uint64_t alignment = DEFAULT_CMX_ALIGNMENT;
    LinearScan<mlir::Value, LinearScanHandler> scan(memorySize, {}, alignment);
    auto costModel = VPU::CostModelConfig::createCostModel(module.getContext());
    FeasibleMemoryScheduler scheduler(VPU::MemoryKind::CMX_NN, VPU::MemoryKind::DDR, liveRanges, depsInfo,
                                      Logger::global(), scan, config::getArch(platform),
                                      VPU::getVPUDeviceType(platform), costModel, /*nceClusterCount=*/1, /*dmaCount=*/2,
                                      /*enableScheduleStatistics=*/false, /*optimizeFragmentation=*/false,
                                      /*activelySpillForPrefetching=*/false, std::move(schedules), std::move(regions));
    ASSERT_NO_THROW(scheduler.generateSchedule());
    const FeasibleMemorySchedulerTest schedulerTest(scheduler);
    EXPECT_EQ(schedulerTest.getScheduledLoopRegionSize(), expectedScheduledVfRegions);
}

mlir::OwningOpRef<mlir::ModuleOp> createDecoderVfModule(mlir::MLIRContext* ctx, config::Platform platform,
                                                        int64_t groupSize = 64, unsigned storageWidth = 2,
                                                        size_t numShaves = 1, bool reduction = false,
                                                        size_t reductionIterations = 3) {
    auto loc = mlir::UnknownLoc::get(ctx);
    auto module = mlir::ModuleOp::create(loc);
    module->setAttr(config::PlatformAttr::name, config::PlatformAttr::get(ctx, platform));
    auto builder = mlir::OpBuilder::atBlockBegin(module.getBody());
    const auto cmx = IndexedSymbolAttr::get(ctx, stringifyEnum(VPU::MemoryKind::CMX_NN), 0);
    const auto ddr = IndexedSymbolAttr::get(ctx, stringifyEnum(VPU::MemoryKind::DDR), 0);
    const auto f16 = builder.getF16Type();
    const auto activationType = getMemRefType({1, 1, 1, groupSize}, f16, DimsOrder::NHWC, cmx);
    const auto partialType = getMemRefType({1, 32, 1, 1}, f16, DimsOrder::NHWC, cmx);
    const auto scaleType = getMemRefType({1, 32, 1, 1}, builder.getF32Type(), DimsOrder::NCHW, cmx);
    const auto zeroPointType = getMemRefType({1, 32, 1, 1}, builder.getIntegerType(2, false), DimsOrder::NCHW, cmx);
    const SmallVector<double> quantiles(size_t{1} << storageWidth, 0.0);
    const auto quantileType = mlir::quant::QuantileType::get(ctx, builder.getIntegerType(storageWidth, false), f16,
                                                             quantiles, 0, quantiles.size() - 1);
    const auto weightsElementType =
            mlir::quant::UniformQuantizedType::get(0, quantileType, f16, 1.0, 0, 0, quantiles.size() - 1);
    const auto weightsType = getMemRefType({1, 32, groupSize, 1, 1}, weightsElementType, DimsOrder::GOYXI, cmx);
    const auto weightTableType = getMemRefType({32, 1, 1, 4}, builder.getIntegerType(32, true), DimsOrder::OIYX, cmx);
    const auto outputType = getMemRefType({1, 32, 1, 1}, f16, DimsOrder::NHWC, ddr);
    const SmallVector<mlir::Type> kernelTypes{partialType, activationType, scaleType, zeroPointType, partialType};
    auto kernel =
            VPUIP::createBuiltInFunction(module, "builtin_GroupQuantCorrection", kernelTypes, "group_quant_correction",
                                         "group_quant_correction.cpp", "group_quant_correction", Logger::global());
    const SmallVector<mlir::Type> cmxTypes{activationType, weightsType, weightTableType, scaleType, zeroPointType};
    SmallVector<mlir::Type> inputTypes;
    for (auto type : cmxTypes) {
        inputTypes.push_back(mlir::cast<NDTypeInterface>(type).changeMemSpace(ddr));
    }
    auto func = mlir::func::FuncOp::create(builder, loc, "main", builder.getFunctionType(inputTypes, {}));
    builder.setInsertionPointToStart(func.addEntryBlock());
    const auto createAsyncTask = [&](config::ExecutorKind executor, mlir::ValueRange dependencies, auto createTask) {
        auto exec = mlir::async::ExecuteOp::create(
                builder, loc, mlir::TypeRange{}, dependencies, mlir::ValueRange{},
                [&](mlir::OpBuilder& taskBuilder, mlir::Location taskLoc, mlir::ValueRange) {
                    createTask(taskBuilder);
                    mlir::async::YieldOp::create(taskBuilder, taskLoc, mlir::ValueRange{});
                });
        VPUIP::VPUIPDialect::setExecutor(exec, IndexedSymbolAttr::get(ctx, stringifyEnum(executor)));
        exec->setAttr(cycleCostAttrName, builder.getI64IntegerAttr(1000));
        return exec.getToken();
    };
    const auto createAsyncDma = [&](mlir::Value input, mlir::Value output, mlir::ValueRange dependencies) {
        return createAsyncTask(config::ExecutorKind::DMA_NN, dependencies, [&](mlir::OpBuilder& taskBuilder) {
            VPUIP::NNDMAOp::create(taskBuilder, loc, input, output);
        });
    };
    SmallVector<mlir::Value> inputs;
    SmallVector<mlir::Value> ready;
    for (auto [index, type] : llvm::enumerate(cmxTypes)) {
        auto buffer = mlir::memref::AllocOp::create(builder, loc, mlir::cast<mlir::MemRefType>(type));
        inputs.push_back(buffer);
        ready.push_back(createAsyncDma(func.getArgument(index), buffer, {}));
    }
    const auto markCompute = [&](mlir::Operation* op, size_t iteration) {
        op->setAttr(VF_LOOP_INDEX_ATTR_NAME, builder.getI64IntegerAttr(0));
        op->setAttr(VF_LOOP_TILE_INDEX_ATTR_NAME, builder.getI64IntegerAttr(iteration));
    };
    mlir::Value accumulator;
    mlir::Value accumulatorReady;
    const size_t iterations = reduction ? reductionIterations : 2;
    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        auto partial = mlir::memref::AllocOp::create(builder, loc, partialType);
        auto convReady = createAsyncTask(
                config::ExecutorKind::DPU, {ready[0], ready[1], ready[2]}, [&](mlir::OpBuilder& taskBuilder) {
                    auto convInput =
                            VPUIP::ShapeCastOp::create(taskBuilder, loc, inputs[0],
                                                       getIntArrayAttr(ctx, SmallVector<int64_t>{1, groupSize, 1, 1}));
                    auto conv = createNCEClusterTaskOp(taskBuilder, ctx, loc, 1, 0, 1, convInput, inputs[1], inputs[2],
                                                       partial, createMPEEngineAttr(ctx, platform));
                    markCompute(conv, iteration);
                    taskBuilder.setInsertionPointToStart(&conv.getVariants().front());
                    createDPUTaskOp(taskBuilder, {0, 0, 0}, {0, 0, 31});
                    taskBuilder.setInsertionPointAfter(conv);
                });
        auto corrected = mlir::memref::AllocOp::create(builder, loc, partialType);
        SmallVector<mlir::Value> correctionDependencies{convReady, ready[3], ready[4]};
        if (accumulatorReady) {
            correctionDependencies.push_back(accumulatorReady);
        }
        const size_t inputsPerSlice = accumulator ? 5 : 4;
        auto correctionReady = createAsyncTask(
                config::ExecutorKind::SHAVE_ACT, correctionDependencies, [&](mlir::OpBuilder& taskBuilder) {
                    SmallVector<mlir::Value> kernelInputs;
                    SmallVector<mlir::Value> kernelOutputs;
                    const auto channelsPerShave = 32 / checked_cast<int64_t>(numShaves);
                    for (size_t shave = 0; shave < numShaves; ++shave) {
                        const SmallVector<int64_t> offsets{0, checked_cast<int64_t>(shave) * channelsPerShave, 0, 0};
                        const SmallVector<int64_t> sizes{1, channelsPerShave, 1, 1};
                        const auto slice = [&](mlir::Value value) -> mlir::Value {
                            return VPUIP::SubViewOp::create(taskBuilder, loc, value, offsets, sizes);
                        };
                        kernelInputs.append({slice(partial), inputs[0], slice(inputs[3]), slice(inputs[4])});
                        if (accumulator) {
                            kernelInputs.push_back(slice(accumulator));
                        }
                        kernelOutputs.push_back(slice(corrected));
                    }
                    auto correction = VPUIP::SwKernelOp::create(taskBuilder, loc, kernelInputs, kernelOutputs, kernel,
                                                                taskBuilder.getI64IntegerAttr(0));
                    auto& block = correction.getBody().emplaceBlock();
                    for (auto value : kernelInputs) {
                        block.addArgument(value.getType(), loc);
                    }
                    for (auto value : kernelOutputs) {
                        block.addArgument(value.getType(), loc);
                    }
                    auto runBuilder = mlir::OpBuilder::atBlockBegin(&block);
                    for (size_t shave = 0; shave < numShaves; ++shave) {
                        SmallVector<mlir::Value> operands;
                        for (size_t input = 0; input < inputsPerSlice; ++input) {
                            operands.push_back(block.getArgument(shave * inputsPerSlice + input));
                        }
                        operands.push_back(block.getArgument(numShaves * inputsPerSlice + shave));
                        VPUIP::SwKernelRun::create(runBuilder, loc, operands, nullptr);
                    }
                    markCompute(correction, iteration);
                });
        if (reduction) {
            accumulator = corrected;
            accumulatorReady = correctionReady;
        }
        if (!reduction || iteration + 1 == iterations) {
            auto output = mlir::memref::AllocOp::create(builder, loc, outputType);
            createAsyncDma(corrected, output, {correctionReady});
        }
    }
    mlir::func::ReturnOp::create(builder, loc);
    return module;
}

void replaceCorrectionInputWithUnrelatedBuffer(VPUIP::SwKernelOp correction, size_t inputIndex) {
    auto builder = mlir::OpBuilder(correction->getParentOfType<mlir::async::ExecuteOp>());
    auto input = correction.getInputs()[inputIndex];
    auto unrelated =
            mlir::memref::AllocOp::create(builder, correction.getLoc(), mlir::cast<mlir::MemRefType>(input.getType()));
    correction.getInputsMutable().slice(inputIndex, 1).assign(unrelated.getResult());
}

void checkDecoderVfPattern(mlir::ModuleOp module, bool expectedMatch) {
    ASSERT_TRUE(mlir::succeeded(mlir::verify(module.getOperation())));
    auto func = module.lookupSymbol<mlir::func::FuncOp>("main");
    ASSERT_TRUE(func);
    AliasesInfo aliasesInfo{func};
    AsyncDepsInfo depsInfo{func};
    auto regions = getComputeRegionsFromAsyncExec(aliasesInfo, depsInfo);
    size_t vfRegions = 0;
    for (const auto& region : regions) {
        if (region.getLoopType() != LoopType::VF) {
            continue;
        }
        ++vfRegions;
        ASSERT_EQ(region.schedulingLoop->loopBodies.size(), 2u);
        for (const auto& body : region.schedulingLoop->loopBodies) {
            EXPECT_EQ(llvm::count_if(body,
                                     [](const auto& info) {
                                         return info.allocationType == AllocationType::COMPUTE;
                                     }),
                      2);
        }
        EXPECT_FALSE(region.isICInnerVFRegion);
        EXPECT_EQ(region.isDecoderVFRegion, expectedMatch);
    }
    ASSERT_EQ(vfRegions, 1u);
}

// Helper to create a VF model where each iteration contains multiple COMPUTE ops and can contain multiple vf regions
mlir::OwningOpRef<mlir::ModuleOp> createMultiRegionMultiComputeVfModule(mlir::MLIRContext* ctx, int numTilesC,
                                                                        int numVfRegions, int numChainedOps,
                                                                        config::Platform platform) {
    VPUX_THROW_UNLESS(numChainedOps >= 1, "numChainedOps must be at least 1, got {0}", numChainedOps);
    auto loc = mlir::UnknownLoc::get(ctx);
    auto module = mlir::ModuleOp::create(loc);
    auto builder = mlir::OpBuilder(module.getBody(), module.getBody()->begin());

    const DimsOrder orderNHWC = DimsOrder::NHWC;
    const auto cmxSpace = vpux::IndexedSymbolAttr::get(ctx, stringifyEnum(vpux::VPU::MemoryKind::CMX_NN), 0);
    const auto ddrSpace = vpux::IndexedSymbolAttr::get(ctx, stringifyEnum(vpux::VPU::MemoryKind::DDR), 0);
    const auto f16Type = mlir::Float16Type::get(ctx);

    const int64_t inputSizeH = 160;
    const int64_t inputSizeW = 64;
    const int64_t inputChannels = 16;
    const int64_t outputChannels = 192;
    const int64_t kernelSize = 3;
    const int64_t stride = 1;
    const int64_t padding = 1;
    VPUX_THROW_UNLESS(numTilesC >= 1, "numTilesC must be at least 1, got {0}", numTilesC);
    VPUX_THROW_UNLESS(outputChannels % numTilesC == 0,
                      "outputChannels must be divisible by numTilesC, got outputChannels={0}, numTilesC={1}",
                      outputChannels, numTilesC);
    const int64_t tileC = outputChannels / numTilesC;

    auto inputTypeDDR = vpux::getMemRefType({1, inputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, ddrSpace);
    auto outputTypeDDR = vpux::getMemRefType({1, outputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, ddrSpace);
    auto inputTypeCMX = vpux::getMemRefType({1, inputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);
    auto outputTypeCMX = vpux::getMemRefType({1, outputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);

    auto funcType = builder.getFunctionType({inputTypeDDR, outputTypeDDR}, {outputTypeDDR});
    auto func = mlir::func::FuncOp::create(builder, loc, "main", funcType);
    func.setPublic();

    auto* entryBlock = func.addEntryBlock();
    builder.setInsertionPointToStart(entryBlock);

    auto inputArg = entryBlock->getArgument(0);
    auto outputArg = entryBlock->getArgument(1);

    auto input = mlir::memref::AllocOp::create(builder, loc, inputTypeCMX);
    auto output = mlir::memref::AllocOp::create(builder, loc, outputTypeCMX);
    auto copyIn = VPUIP::NNDMAOp::create(builder, loc, inputArg, input);

    auto outputTileType = vpux::getMemRefType({1, tileC, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);
    auto intermediateTileType = vpux::getMemRefType({1, tileC, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);

    mlir::Value currentInput = copyIn.getOutput();

    for (int vfRegion = 0; vfRegion < numVfRegions; vfRegion++) {
        const int64_t regionInputChannels = (vfRegion == 0) ? inputChannels : outputChannels;

        auto regionOutputCMX =
                (vfRegion == numVfRegions - 1) ? output : mlir::memref::AllocOp::create(builder, loc, outputTypeCMX);

        llvm::SmallVector<mlir::Value> allTiles;

        for (int c = 0; c < numTilesC; c++) {
            auto mpeEngineAttr = createMPEEngineAttr(ctx, platform);
            mlir::Value chainInput;

            for (int opIdx = 0; opIdx < numChainedOps; opIdx++) {
                const bool isFirst = (opIdx == 0);
                const bool isLast = (opIdx == numChainedOps - 1);
                const int64_t wInChannels = isFirst ? regionInputChannels : tileC;

                const Shape weightsShape = {tileC, wInChannels, kernelSize, kernelSize};
                auto weight = createWeights(builder, loc, f16Type, weightsShape, ddrSpace, cmxSpace);
                auto weightTable = createWeightsTable(builder, loc, tileC, ddrSpace, cmxSpace);

                mlir::Value opInput;
                if (isFirst) {
                    opInput = vpux::VPUIP::SubViewOp::create(
                            builder, loc, currentInput, mlir::ArrayRef<int64_t>{0, 0, 0, 0},
                            mlir::ArrayRef<int64_t>{1, regionInputChannels, inputSizeH, inputSizeW});
                } else {
                    opInput = chainInput;
                }

                auto outType = isLast ? outputTileType : intermediateTileType;
                auto outBuf = mlir::memref::AllocOp::create(builder, loc, outType);

                auto nceOp = createNCEClusterTaskOp(builder, ctx, loc, kernelSize, padding, stride, opInput, weight,
                                                    weightTable, outBuf.getResult(), mpeEngineAttr);

                nceOp->setAttr(VF_LOOP_INDEX_ATTR_NAME, builder.getI64IntegerAttr(vfRegion));
                nceOp->setAttr(VF_LOOP_TILE_INDEX_ATTR_NAME, builder.getI64IntegerAttr(c));

                auto& dpuRegion = nceOp.getVariants();
                builder.setInsertionPointToStart(&dpuRegion.front());
                createDPUTaskOp(builder, {0, c * tileC, 0}, {1, (c + 1) * tileC, inputSizeH});
                builder.setInsertionPointAfter(nceOp);

                chainInput = nceOp.getOutput();
            }

            allTiles.push_back(chainInput);
        }

        auto concatOp = vpux::VPUIP::ConcatViewOp::create(builder, loc, allTiles, regionOutputCMX);
        currentInput = concatOp.getOutput();
    }

    auto copyOut = VPUIP::NNDMAOp::create(builder, loc, currentInput, outputArg);
    mlir::func::ReturnOp::create(builder, loc, mlir::ValueRange{copyOut.getOutput()});

    printDebugIR(module, Logger::global());

    mlir::PassManager pm(ctx);
    VPUIP::buildAsyncSchedulingPipeline(pm);
    EXPECT_TRUE(mlir::succeeded(pm.run(func)));

    func.walk([&](mlir::async::ExecuteOp execOp) {
        execOp->setAttr(cycleCostAttrName, builder.getI64IntegerAttr(1000));
    });

    return module;
}

// Helper to create a model with both tiling-attributed ops and VF-attributed ops
// First conv group uses TILING_LOOP_INDEX_ATTR_NAME, second uses VF_LOOP_INDEX/VF_LOOP_TILE_INDEX
mlir::OwningOpRef<mlir::ModuleOp> createMixedTilingAndVfModule(mlir::MLIRContext* ctx, int numTilesC, int numTilesC_vf,
                                                               int numChainedVfOps, config::Platform platform) {
    VPUX_THROW_UNLESS(numChainedVfOps >= 1, "numChainedVfOps must be at least 1, got {0}", numChainedVfOps);
    auto loc = mlir::UnknownLoc::get(ctx);
    auto module = mlir::ModuleOp::create(loc);
    auto builder = mlir::OpBuilder(module.getBody(), module.getBody()->begin());

    const DimsOrder orderNHWC = DimsOrder::NHWC;
    const auto cmxSpace = vpux::IndexedSymbolAttr::get(ctx, stringifyEnum(vpux::VPU::MemoryKind::CMX_NN), 0);
    const auto ddrSpace = vpux::IndexedSymbolAttr::get(ctx, stringifyEnum(vpux::VPU::MemoryKind::DDR), 0);
    const auto f16Type = mlir::Float16Type::get(ctx);

    const int64_t inputSizeH = 160;
    const int64_t inputSizeW = 64;
    const int64_t inputChannels = 16;
    const int64_t outputChannels = 384;
    const int64_t kernelSize = 3;
    const int64_t stride = 1;
    const int64_t padding = 1;

    const int64_t tileC = outputChannels / numTilesC;
    VPUX_THROW_UNLESS(outputChannels % numTilesC == 0, "outputChannels not divisible by numTilesC");
    const int64_t tileCVf = outputChannels / numTilesC_vf;
    VPUX_THROW_UNLESS(outputChannels % numTilesC_vf == 0, "outputChannels not divisible by numTilesC_vf");

    auto inputTypeDDR = vpux::getMemRefType({1, inputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, ddrSpace);
    auto outputTypeDDR = vpux::getMemRefType({1, outputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, ddrSpace);
    auto inputTypeCMX = vpux::getMemRefType({1, inputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);
    auto outputTypeCMX = vpux::getMemRefType({1, outputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);

    auto funcType = builder.getFunctionType({inputTypeDDR, outputTypeDDR}, {outputTypeDDR});
    auto func = mlir::func::FuncOp::create(builder, loc, "main", funcType);
    func.setPublic();

    auto* entryBlock = func.addEntryBlock();
    builder.setInsertionPointToStart(entryBlock);

    auto inputArg = entryBlock->getArgument(0);
    auto outputArg = entryBlock->getArgument(1);

    auto input = mlir::memref::AllocOp::create(builder, loc, inputTypeCMX);
    auto output = mlir::memref::AllocOp::create(builder, loc, outputTypeCMX);
    auto copyIn = VPUIP::NNDMAOp::create(builder, loc, inputArg, input);

    // --- Part 1: Tiling conv (TILING_LOOP_INDEX_ATTR_NAME) ---
    llvm::SmallVector<mlir::Value> tilingWeightOps;
    llvm::SmallVector<mlir::Value> tilingWeightTableOps;
    for (int c = 0; c < numTilesC; c++) {
        const Shape weightsShape = {tileC, inputChannels, kernelSize, kernelSize};
        tilingWeightOps.push_back(createWeights(builder, loc, f16Type, weightsShape, ddrSpace, cmxSpace));
        tilingWeightTableOps.push_back(createWeightsTable(builder, loc, tileC, ddrSpace, cmxSpace));
    }

    auto intermediateTypeCMX = outputTypeCMX;
    auto intermediateBuf = mlir::memref::AllocOp::create(builder, loc, intermediateTypeCMX);
    llvm::SmallVector<mlir::Value> tilingTiles;

    for (int c = 0; c < numTilesC; c++) {
        auto inputTile =
                vpux::VPUIP::SubViewOp::create(builder, loc, copyIn.getOutput(), mlir::ArrayRef<int64_t>{0, 0, 0, 0},
                                               mlir::ArrayRef<int64_t>{1, inputChannels, inputSizeH, inputSizeW});
        auto outputTileType = vpux::getMemRefType({1, tileC, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);
        auto outputTile = mlir::memref::AllocOp::create(builder, loc, outputTileType);

        auto mpeEngineAttr = createMPEEngineAttr(ctx, platform);
        auto nceOp =
                createNCEClusterTaskOp(builder, ctx, loc, kernelSize, padding, stride, inputTile, tilingWeightOps[c],
                                       tilingWeightTableOps[c], outputTile.getResult(), mpeEngineAttr);

        // Set tiling attribute: all tiles share tiling_loop_index=0
        nceOp->setAttr(TILING_LOOP_INDEX_ATTR_NAME, builder.getI64IntegerAttr(0));

        auto& dpuTaskRegion = nceOp.getVariants();
        builder.setInsertionPointToStart(&dpuTaskRegion.front());
        createDPUTaskOp(builder, {0, c * tileC, 0}, {1, (c + 1) * tileC, inputSizeH});
        builder.setInsertionPointAfter(nceOp);

        tilingTiles.push_back(nceOp.getOutput());
    }

    auto tilingConcat = vpux::VPUIP::ConcatViewOp::create(builder, loc, tilingTiles, intermediateBuf);
    mlir::Value vfInput = tilingConcat.getOutput();

    // --- Part 2: VF conv (VF_LOOP_INDEX_ATTR_NAME + VF_LOOP_TILE_INDEX_ATTR_NAME) ---
    auto outputTileType = vpux::getMemRefType({1, tileCVf, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);
    auto intermediateTileType = vpux::getMemRefType({1, tileCVf, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);

    llvm::SmallVector<mlir::Value> vfTiles;
    for (int c = 0; c < numTilesC_vf; c++) {
        auto mpeEngineAttr = createMPEEngineAttr(ctx, platform);
        mlir::Value chainInput;

        for (int opIdx = 0; opIdx < numChainedVfOps; opIdx++) {
            const bool isFirst = (opIdx == 0);
            const bool isLast = (opIdx == numChainedVfOps - 1);
            const int64_t wInChannels = isFirst ? outputChannels : tileCVf;

            const Shape weightsShape = {tileCVf, wInChannels, kernelSize, kernelSize};
            auto weight = createWeights(builder, loc, f16Type, weightsShape, ddrSpace, cmxSpace);
            auto weightTable = createWeightsTable(builder, loc, tileCVf, ddrSpace, cmxSpace);

            mlir::Value opInput;
            if (isFirst) {
                opInput = vpux::VPUIP::SubViewOp::create(
                        builder, loc, vfInput, mlir::ArrayRef<int64_t>{0, 0, 0, 0},
                        mlir::ArrayRef<int64_t>{1, outputChannels, inputSizeH, inputSizeW});
            } else {
                opInput = chainInput;
            }

            auto outType = isLast ? outputTileType : intermediateTileType;
            auto outBuf = mlir::memref::AllocOp::create(builder, loc, outType);

            auto nceOp = createNCEClusterTaskOp(builder, ctx, loc, kernelSize, padding, stride, opInput, weight,
                                                weightTable, outBuf.getResult(), mpeEngineAttr);

            // Set VF attributes: vf_loop_index=0, vf_loop_tile_index=c
            nceOp->setAttr(VF_LOOP_INDEX_ATTR_NAME, builder.getI64IntegerAttr(0));
            nceOp->setAttr(VF_LOOP_TILE_INDEX_ATTR_NAME, builder.getI64IntegerAttr(c));

            auto& dpuTaskRegion = nceOp.getVariants();
            builder.setInsertionPointToStart(&dpuTaskRegion.front());
            createDPUTaskOp(builder, {0, c * tileCVf, 0}, {1, (c + 1) * tileCVf, inputSizeH});
            builder.setInsertionPointAfter(nceOp);

            chainInput = nceOp.getOutput();
        }

        vfTiles.push_back(chainInput);
    }

    auto vfConcat = vpux::VPUIP::ConcatViewOp::create(builder, loc, vfTiles, output);
    auto copyOut = VPUIP::NNDMAOp::create(builder, loc, vfConcat.getOutput(), outputArg);
    mlir::func::ReturnOp::create(builder, loc, mlir::ValueRange{copyOut.getOutput()});

    // Debug IR creation
    printDebugIR(module, Logger::global());

    mlir::PassManager pm(ctx);
    VPUIP::buildAsyncSchedulingPipeline(pm);
    EXPECT_TRUE(mlir::succeeded(pm.run(func)));

    func.walk([&](mlir::async::ExecuteOp execOp) {
        execOp->setAttr(cycleCostAttrName, builder.getI64IntegerAttr(1000));
    });

    return module;
}

// Helper to create a VF model whose per-tile pattern is a linear DMA/DPU chain with two DPUs:
//   Prologue:  DMA(Input -> DDR)
//   Per tile:  DMA(DDR -> CMX) -> DPU -> DPU -> DMA(CMX -> CMX) -> DMA(CMX -> DDR)
//   Epilogue:  DMA(DDR -> Output)
//
// Weights and weight tables (one pair per DPU) are created once outside the per-tile loop and
// shared across all iterations, so they appear in every iteration body and are filtered out as
// global-shared ops.
mlir::OwningOpRef<mlir::ModuleOp> createVfWithCmxToCmxDmaChainModule(mlir::MLIRContext* ctx, int numTilesC,
                                                                     config::Platform platform) {
    VPUX_THROW_UNLESS(numTilesC >= 2, "numTilesC must be at least 2 to form a VF loop, got {0}", numTilesC);
    auto loc = mlir::UnknownLoc::get(ctx);
    auto module = mlir::ModuleOp::create(loc);
    auto builder = mlir::OpBuilder(module.getBody(), module.getBody()->begin());

    const DimsOrder orderNHWC = DimsOrder::NHWC;
    const auto cmxSpace = vpux::IndexedSymbolAttr::get(ctx, stringifyEnum(vpux::VPU::MemoryKind::CMX_NN), 0);
    const auto ddrSpace = vpux::IndexedSymbolAttr::get(ctx, stringifyEnum(vpux::VPU::MemoryKind::DDR), 0);
    const auto f16Type = mlir::Float16Type::get(ctx);

    const int64_t inputSizeH = 160;
    const int64_t inputSizeW = 64;
    const int64_t inputChannels = 16;
    const int64_t outputChannels = 64;
    const int64_t kernelSize = 3;
    const int64_t stride = 1;
    const int64_t padding = 1;
    VPUX_THROW_UNLESS(outputChannels % numTilesC == 0,
                      "outputChannels must be divisible by numTilesC, got outputChannels={0}, numTilesC={1}",
                      outputChannels, numTilesC);
    const int64_t tileC = outputChannels / numTilesC;

    auto inputTypeDDR = vpux::getMemRefType({1, inputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, ddrSpace);
    auto outputTypeDDR = vpux::getMemRefType({1, outputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, ddrSpace);
    auto inputTypeCMX = vpux::getMemRefType({1, inputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);
    auto tileTypeCMX = vpux::getMemRefType({1, tileC, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);

    auto funcType = builder.getFunctionType({inputTypeDDR, outputTypeDDR}, {outputTypeDDR});
    auto func = mlir::func::FuncOp::create(builder, loc, "main", funcType);
    func.setPublic();

    auto* entryBlock = func.addEntryBlock();
    builder.setInsertionPointToStart(entryBlock);

    auto inputArg = entryBlock->getArgument(0);
    auto outputArg = entryBlock->getArgument(1);

    // Prologue: DMA(Input -> DDR). Both source and destination are in DDR (input arg is DDR-typed);
    // this becomes a COMPUTE non-loop region in the resulting schedule.
    auto intermediateInputDDR = mlir::memref::AllocOp::create(builder, loc, inputTypeDDR);
    auto copyInToIntermediateDDR = VPUIP::NNDMAOp::create(builder, loc, inputArg, intermediateInputDDR.getResult());

    // Shared weights + weight table for each of the two chained DPUs. Created OUTSIDE the per-tile
    // loop so the same SSA values feed every DPU op. This makes their DATA_IN entries appear in
    // every iteration body and thus get filtered out by the global-shared filter.
    //   DPU1 consumes the activation tile (inputChannels -> tileC)
    //   DPU2 consumes DPU1's output (tileC -> tileC)
    const Shape weightsShape1 = {tileC, inputChannels, kernelSize, kernelSize};
    auto sharedWeights1 = createWeights(builder, loc, f16Type, weightsShape1, ddrSpace, cmxSpace);
    auto sharedWeightsTable1 = createWeightsTable(builder, loc, tileC, ddrSpace, cmxSpace);

    const Shape weightsShape2 = {tileC, tileC, kernelSize, kernelSize};
    auto sharedWeights2 = createWeights(builder, loc, f16Type, weightsShape2, ddrSpace, cmxSpace);
    auto sharedWeightsTable2 = createWeightsTable(builder, loc, tileC, ddrSpace, cmxSpace);

    // DDR buffer to hold the concatenated per-tile outputs; the epilogue DMAs it to outputArg.
    auto intermediateOutputDDR = mlir::memref::AllocOp::create(builder, loc, outputTypeDDR);

    auto mpeEngineAttr = createMPEEngineAttr(ctx, platform);

    for (int c = 0; c < numTilesC; c++) {
        // Per-tile activation input: DMA(DDR -> CMX). Classified as DATA_IN.
        auto inputTileCMX = mlir::memref::AllocOp::create(builder, loc, inputTypeCMX);
        auto ddr2cmxDma =
                VPUIP::NNDMAOp::create(builder, loc, copyInToIntermediateDDR.getResult(), inputTileCMX.getResult());

        // DPU 1 on this tile. Classified as COMPUTE, tagged with VF loop attributes.
        // Use ddr2cmxDma.getOutput() (not the raw alloc) so the async scheduling pipeline records the
        // data dependency between the DDR->CMX DMA and this DPU.
        auto dpu1OutCMX = mlir::memref::AllocOp::create(builder, loc, tileTypeCMX);
        auto dpu1Op =
                createNCEClusterTaskOp(builder, ctx, loc, kernelSize, padding, stride, ddr2cmxDma.getOutput(),
                                       sharedWeights1, sharedWeightsTable1, dpu1OutCMX.getResult(), mpeEngineAttr);
        dpu1Op->setAttr(VF_LOOP_INDEX_ATTR_NAME, builder.getI64IntegerAttr(0));
        dpu1Op->setAttr(VF_LOOP_TILE_INDEX_ATTR_NAME, builder.getI64IntegerAttr(c));

        auto& dpu1TaskRegion = dpu1Op.getVariants();
        builder.setInsertionPointToStart(&dpu1TaskRegion.front());
        createDPUTaskOp(builder, {0, c * tileC, 0}, {1, (c + 1) * tileC, inputSizeH});
        builder.setInsertionPointAfter(dpu1Op);

        // DPU 2 on this tile. Consumes DPU1's output, produces the per-tile CMX result. Also tagged
        // with VF loop attributes so each iteration has MIN_VF_LOOP_BODY_COMPUTE_OPS(=2) VF-tagged
        // compute ops.
        auto dpu2OutCMX = mlir::memref::AllocOp::create(builder, loc, tileTypeCMX);
        auto dpu2Op =
                createNCEClusterTaskOp(builder, ctx, loc, kernelSize, padding, stride, dpu1Op.getOutput(),
                                       sharedWeights2, sharedWeightsTable2, dpu2OutCMX.getResult(), mpeEngineAttr);
        dpu2Op->setAttr(VF_LOOP_INDEX_ATTR_NAME, builder.getI64IntegerAttr(0));
        dpu2Op->setAttr(VF_LOOP_TILE_INDEX_ATTR_NAME, builder.getI64IntegerAttr(c));

        auto& dpu2TaskRegion = dpu2Op.getVariants();
        builder.setInsertionPointToStart(&dpu2TaskRegion.front());
        createDPUTaskOp(builder, {0, c * tileC, 0}, {1, (c + 1) * tileC, inputSizeH});
        builder.setInsertionPointAfter(dpu2Op);

        // CMX -> CMX intermediate copy. Classified as COMPUTE (neither DDR->CMX nor CMX->DDR).
        auto intermediateCMX = mlir::memref::AllocOp::create(builder, loc, tileTypeCMX);
        auto cmx2cmxDma = VPUIP::NNDMAOp::create(builder, loc, dpu2Op.getOutput(), intermediateCMX.getResult());

        // CMX -> DDR spill of this tile's output to a subview of the intermediate DDR buffer.
        auto tileDDRSubView = vpux::VPUIP::SubViewOp::create(builder, loc, intermediateOutputDDR.getResult(),
                                                             mlir::ArrayRef<int64_t>{0, c * tileC, 0, 0},
                                                             mlir::ArrayRef<int64_t>{1, tileC, inputSizeH, inputSizeW});
        VPUIP::NNDMAOp::create(builder, loc, cmx2cmxDma.getOutput(), tileDDRSubView.getResult());
    }

    // Epilogue: DMA(DDR -> Output). Both source and destination are DDR; COMPUTE non-loop region.
    auto copyOut = VPUIP::NNDMAOp::create(builder, loc, intermediateOutputDDR.getResult(), outputArg);
    mlir::func::ReturnOp::create(builder, loc, mlir::ValueRange{copyOut.getOutput()});

    printDebugIR(module, Logger::global());

    mlir::PassManager pm(ctx);
    VPUIP::buildAsyncSchedulingPipeline(pm);
    EXPECT_TRUE(mlir::succeeded(pm.run(func)));

    func.walk([&](mlir::async::ExecuteOp execOp) {
        execOp->setAttr(cycleCostAttrName, builder.getI64IntegerAttr(1000));
    });

    return module;
}

// Helper to create a minimal VF model where iterations have the same number of COMPUTE ops
// and the same deduplicated in/out counts, but different in/out equality topology:
//   - Tile 0 compute0 (NCE): in=[A], out=[B] (non in-place)
//   - Tile 1 compute0 (NCE): in=[X], out=[X] (in-place)
// Both tiles carry two VF-tagged NCE COMPUTE ops, so the only differentiator is topology.
mlir::OwningOpRef<mlir::ModuleOp> createVfTopologyMismatchModule(mlir::MLIRContext* ctx, config::Platform platform) {
    auto loc = mlir::UnknownLoc::get(ctx);
    auto module = mlir::ModuleOp::create(loc);
    auto builder = mlir::OpBuilder(module.getBody(), module.getBody()->begin());

    const DimsOrder orderNHWC = DimsOrder::NHWC;
    const auto cmxSpace = vpux::IndexedSymbolAttr::get(ctx, stringifyEnum(vpux::VPU::MemoryKind::CMX_NN), 0);
    const auto ddrSpace = vpux::IndexedSymbolAttr::get(ctx, stringifyEnum(vpux::VPU::MemoryKind::DDR), 0);
    const auto f16Type = mlir::Float16Type::get(ctx);

    const int64_t inputSizeH = 32;
    const int64_t inputSizeW = 16;
    const int64_t inputChannels = 32;
    const int64_t outputChannels = 32;
    const int64_t numTilesC = 2;
    const int64_t tileC = outputChannels / numTilesC;
    const int64_t kernelSize = 1;
    const int64_t stride = 1;
    const int64_t padding = 0;

    auto inputTypeDDR = vpux::getMemRefType({1, inputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, ddrSpace);
    auto outputTypeDDR = vpux::getMemRefType({1, outputChannels, inputSizeH, inputSizeW}, f16Type, orderNHWC, ddrSpace);
    auto tileTypeCMX = vpux::getMemRefType({1, tileC, inputSizeH, inputSizeW}, f16Type, orderNHWC, cmxSpace);

    auto funcType = builder.getFunctionType({inputTypeDDR, outputTypeDDR}, {outputTypeDDR});
    auto func = mlir::func::FuncOp::create(builder, loc, "main", funcType);
    func.setPublic();

    auto* entryBlock = func.addEntryBlock();
    builder.setInsertionPointToStart(entryBlock);

    auto inputArg = entryBlock->getArgument(0);
    auto outputArg = entryBlock->getArgument(1);

    auto intermediateOutputDDR = mlir::memref::AllocOp::create(builder, loc, outputTypeDDR);

    // Shared prologue and epilogue to match existing scheduler loop-creation test patterns.
    auto prologueDDR = mlir::memref::AllocOp::create(builder, loc, inputTypeDDR);
    auto copyInToDDR = VPUIP::NNDMAOp::create(builder, loc, inputArg, prologueDDR.getResult());

    // Weights and weight tables shared by all tiles (one pair per compute op), so they are global-shared.
    const Shape weightsShape = {tileC, tileC, kernelSize, kernelSize};
    auto sharedWeights0 = createWeights(builder, loc, f16Type, weightsShape, ddrSpace, cmxSpace);
    auto sharedWeightsTable0 = createWeightsTable(builder, loc, tileC, ddrSpace, cmxSpace);
    auto sharedWeights1 = createWeights(builder, loc, f16Type, weightsShape, ddrSpace, cmxSpace);
    auto sharedWeightsTable1 = createWeightsTable(builder, loc, tileC, ddrSpace, cmxSpace);

    auto mpeEngineAttr = createMPEEngineAttr(ctx, platform);

    // Creates an NCE COMPUTE op tagged with the VF loop attributes of tile `tile`.
    const auto createTaggedNce = [&](mlir::Value input, mlir::Value weights, mlir::Value weightsTable,
                                     mlir::Value output, int64_t tile) {
        auto nce = createNCEClusterTaskOp(builder, ctx, loc, kernelSize, padding, stride, input, weights, weightsTable,
                                          output, mpeEngineAttr);
        nce->setAttr(VF_LOOP_INDEX_ATTR_NAME, builder.getI64IntegerAttr(0));
        nce->setAttr(VF_LOOP_TILE_INDEX_ATTR_NAME, builder.getI64IntegerAttr(tile));
        builder.setInsertionPointToStart(&nce.getVariants().front());
        createDPUTaskOp(builder, {0, 0, 0}, {1, tileC, inputSizeH});
        builder.setInsertionPointAfter(nce);
        return nce;
    };

    for (int64_t c = 0; c < numTilesC; ++c) {
        auto tileDDRSubViewIn = vpux::VPUIP::SubViewOp::create(
                builder, loc, copyInToDDR.getOutput(), mlir::ArrayRef<int64_t>{0, c * tileC, 0, 0},
                mlir::ArrayRef<int64_t>{1, tileC, inputSizeH, inputSizeW});
        auto inputTileCMX = mlir::memref::AllocOp::create(builder, loc, tileTypeCMX);
        auto ddr2cmx = VPUIP::NNDMAOp::create(builder, loc, tileDDRSubViewIn.getResult(), inputTileCMX.getResult());

        // Compute op #0 (NCE) with topology mismatch across tiles.
        mlir::Value compute0Out;
        if (c == 0) {
            auto nonInPlaceOut = mlir::memref::AllocOp::create(builder, loc, tileTypeCMX);
            compute0Out = nonInPlaceOut.getResult();
        } else {
            // In-place variant on tile 1: input and output are the same value.
            compute0Out = ddr2cmx.getOutput();
        }
        auto compute0 = createTaggedNce(ddr2cmx.getOutput(), sharedWeights0, sharedWeightsTable0, compute0Out, c);

        // Compute op #1 (NCE), same shape for both iterations.
        auto tileOutCMX = mlir::memref::AllocOp::create(builder, loc, tileTypeCMX);
        auto compute1 =
                createTaggedNce(compute0.getOutput(), sharedWeights1, sharedWeightsTable1, tileOutCMX.getResult(), c);

        auto tileDDRSubView = vpux::VPUIP::SubViewOp::create(builder, loc, intermediateOutputDDR.getResult(),
                                                             mlir::ArrayRef<int64_t>{0, c * tileC, 0, 0},
                                                             mlir::ArrayRef<int64_t>{1, tileC, inputSizeH, inputSizeW});
        VPUIP::NNDMAOp::create(builder, loc, compute1.getOutput(), tileDDRSubView.getResult());
    }

    auto copyOut = VPUIP::NNDMAOp::create(builder, loc, intermediateOutputDDR.getResult(), outputArg);
    mlir::func::ReturnOp::create(builder, loc, mlir::ValueRange{copyOut.getOutput()});

    printDebugIR(module, Logger::global());

    mlir::PassManager pm(ctx);
    VPUIP::buildAsyncSchedulingPipeline(pm);
    EXPECT_TRUE(mlir::succeeded(pm.run(func)));

    func.walk([&](mlir::async::ExecuteOp execOp) {
        execOp->setAttr(cycleCostAttrName, builder.getI64IntegerAttr(1000));
    });

    return module;
}

}  // namespace

TEST_P(MLIR_SchedulerVFLoopCreationTest, MultiComputeVfIterationMatching) {
    /*
    VF iterations with multiple COMPUTE ops (3 chained NCE convs per tile)
    should be correctly matched by the iteration matching algorithm.
    The matching compares: number of COMPUTE ops and deduplicated local buffer counts
    per iteration

    Model: 4 C-tiles, each has conv1 -> conv2 -> conv3 (all share same vfLoopTileIndex).
    All 4 tiles match and form a VF loop (last iteration absorbs DATA_OUT).

    ComputeRegionVec
    |---ComputeRegion 0:
    |   \---SchedulingLoop: type: None, iterations: 1
    |       \---Alloc: DATA_IN <-- input copy from DDR (shared)
    |
    \---ComputeRegion 1: <-- all 4 tiles match (3 COMPUTEs per iter, last absorbs DATA_OUT)
        \---SchedulingLoop: type: VF, iterations: 4
            \---loopBody:
                |---Iteration 0..3: each has
                    DATA_IN (conv1 weights), DATA_IN (conv1 wt), COMPUTE (conv1 NCE),
                    DATA_IN (conv2 weights), DATA_IN (conv2 wt), COMPUTE (conv2 NCE),
                    DATA_IN (conv3 weights), DATA_IN (conv3 wt), COMPUTE (conv3 NCE)
                \---Last iteration also has DATA_OUT

    Summary: 1 VF loop (4 iters, 3 COMPUTEs each) + 1 non-loop = 2 regions
    */
    const int tilesC = 4;
    auto module = createMultiRegionMultiComputeVfModule(getCtx(), tilesC, /*numVfRegions=*/1, /*numChainedOps=*/3,
                                                        GetParam());
    ASSERT_TRUE(module);
    EXPECT_TRUE(module->verify().succeeded());

    AliasesInfo aliasInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};
    AsyncDepsInfo depsInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};

    auto regions = vpux::getComputeRegionsFromAsyncExec(aliasInfo, depsInfo);
    printComputeRegions(regions, Logger::global());

    size_t numVfLoops = 0;
    size_t totalVfIterations = 0;
    for (const auto& region : regions) {
        if (region.getLoopType() == LoopType::VF) {
            ++numVfLoops;
            totalVfIterations += region.schedulingLoop->loopBodies.size();
        }
    }

    EXPECT_GE(numVfLoops, 1) << "At least one VF loop must be created from multi-compute iterations";
    EXPECT_GE(totalVfIterations, 2) << "VF loop should have at least 2 matching multi-compute iterations";

    for (const auto& region : regions) {
        if (region.getLoopType() != LoopType::VF) {
            continue;
        }
        for (const auto& iteration : region.schedulingLoop->loopBodies) {
            size_t computeCount = 0;
            for (const auto& op : iteration) {
                if (op.allocationType == AllocationType::COMPUTE) {
                    ++computeCount;
                }
            }
            EXPECT_EQ(computeCount, 3) << "Each multi-compute VF iteration should have exactly 3 COMPUTE ops";
        }
    }
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, MultiRegionMultiComputeVf) {
    /*
    Multiple VF regions, each with 4 chained NCE convs per C-tile.
    Tests that the algorithm handles multiple independent VF loops each containing
    multi-compute iterations.

    Model: 3 VF regions, 4 C-tiles each, 4 chained convs per tile.
    Region 0 -> Region 1 -> Region 2 (output feeds into next input).

    All regions: all N tiles match. The last iteration of the last region absorbs
    DATA_OUT. Result: VF loop with N iterations for each region.

    Expected: 3 VF loops total, each with N=4 iterations, 4 COMPUTEs per iteration.
    */
    const unsigned tilesC = 4;
    const unsigned vfRegions = 3;
    const unsigned chainedOps = 4;
    auto module = createMultiRegionMultiComputeVfModule(getCtx(), tilesC, vfRegions, chainedOps, GetParam());
    ASSERT_TRUE(module);
    EXPECT_TRUE(module->verify().succeeded());

    AliasesInfo aliasInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};
    AsyncDepsInfo depsInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};

    auto regions = vpux::getComputeRegionsFromAsyncExec(aliasInfo, depsInfo);
    printComputeRegions(regions, Logger::global());

    size_t numVfLoops = 0;
    size_t totalVfIterations = 0;
    for (const auto& region : regions) {
        if (region.getLoopType() == LoopType::VF) {
            ++numVfLoops;
            totalVfIterations += region.schedulingLoop->loopBodies.size();
        }
    }

    EXPECT_EQ(numVfLoops, vfRegions) << "Should have one VF loop per VF region";
    // All regions: N tiles match (last iteration of last region absorbs DATA_OUT)
    const size_t expectedTotalIters = vfRegions * tilesC;
    EXPECT_EQ(totalVfIterations, expectedTotalIters) << "All regions: N iters each (DATA_OUT absorbed in last)";

    size_t vfLoopIdx = 0;
    for (const auto& region : regions) {
        if (region.getLoopType() != LoopType::VF) {
            continue;
        }
        const size_t expectedIters = tilesC;
        EXPECT_EQ(region.vfLoopIndex, vfLoopIdx);
        EXPECT_EQ(region.schedulingLoop->loopBodies.size(), expectedIters)
                << "VF loop " << vfLoopIdx << ": N iterations expected (DATA_OUT absorbed in last)";
        for (const auto& iteration : region.schedulingLoop->loopBodies) {
            size_t computeCount = 0;
            for (const auto& op : iteration) {
                if (op.allocationType == AllocationType::COMPUTE) {
                    ++computeCount;
                }
            }
            EXPECT_EQ(computeCount, chainedOps) << "Each iteration should have " << chainedOps << " COMPUTE ops";
        }
        ++vfLoopIdx;
    }
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, ConvolutionTileOnC_ComputeOpsMinThresholdSkipVfLoopCreation) {
    // Create module with 1 VF region with one compute op each, 2 C-tiles.
    // Each VF iteration has only 1 compute op (below MIN_VF_LOOP_BODY_COMPUTE_OPS), so the VF loop should be skipped
    // and all ops become individual non-loop regions.
    const int belowMinChainedComputeOps = 1;
    const int tilesC = 2;
    auto module = createMultiRegionMultiComputeVfModule(getCtx(), tilesC, /*numVfRegions=*/1, belowMinChainedComputeOps,
                                                        GetParam());
    ASSERT_TRUE(module);
    EXPECT_TRUE(module->verify().succeeded());
    // Function contains:
    // 2 VF tiles over C, each tile has 2 DMAs: weights in, weights table in and 1 DPU CONV
    // Also there are copies to/from DDR for input and output

    // get alias info and async deps info
    AliasesInfo aliasInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};
    AsyncDepsInfo depsInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};

    // test start
    auto regions = vpux::getComputeRegionsFromAsyncExec(aliasInfo, depsInfo);
    /*
    Expected structure with 2 C-tiles:
    Each VF iteration has only 1 compute op (below MIN_VF_LOOP_BODY_COMPUTE_OPS),
    so the VF loop is skipped and all ops become individual non-loop regions.

    8 regions expected: 1 input copy + 2 x (weights DMA + weight table DMA + DPU CONV) + 1 output copy
    */

    printComputeRegions(regions, Logger::global());

    // all ops are individual non-loop regions (VF loop skipped due to insufficient compute ops per iteration)
    EXPECT_EQ(regions.size(), 8);

    // count VF vs non-loop regions
    size_t numVfRegions = 0;
    size_t numNonLoopRegions = 0;
    for (const auto& region : regions) {
        if (region.getLoopType() == LoopType::VF) {
            ++numVfRegions;
        } else {
            ++numNonLoopRegions;
        }
    }
    EXPECT_EQ(numVfRegions, 0);
    EXPECT_EQ(numNonLoopRegions, 8);
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, TopologyMismatchAcrossIterationsSkipsVfMerge) {
    // Both iterations have 2 VF-tagged COMPUTE ops and matching dedup in/out counts,
    // but iteration 1 uses an in-place compute0 output while iteration 0 does not.
    // The topology mismatch must prevent createInnerLoopsFromIterations from merging them.
    auto module = createVfTopologyMismatchModule(getCtx(), GetParam());
    ASSERT_TRUE(module);
    EXPECT_TRUE(module->verify().succeeded());

    AliasesInfo aliasInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};
    AsyncDepsInfo depsInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};

    auto regions = vpux::getComputeRegionsFromAsyncExec(aliasInfo, depsInfo);
    printComputeRegions(regions, Logger::global());

    // The iterations are not merged: each stays its own single-iteration VF region with both compute ops.
    size_t numVfLoops = 0;
    for (const auto& region : regions) {
        if (region.getLoopType() != LoopType::VF) {
            continue;
        }
        ++numVfLoops;
        ASSERT_EQ(region.schedulingLoop->loopBodies.size(), 1u)
                << "Topology mismatch (in-place vs non in-place) must keep iterations in separate regions";
        const auto numCompute = llvm::count_if(region.schedulingLoop->loopBodies.front(), [](const auto& info) {
            return info.allocationType == AllocationType::COMPUTE;
        });
        EXPECT_EQ(numCompute, 2);
    }
    EXPECT_EQ(numVfLoops, 2u) << "Each tile must form its own single-iteration VF region";
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, VfMinimumThreshold_TwoIterationsFormLoop) {
    /*
    VF loops require only MIN_VF_LOOP_OPS matching iterations (2 are used here) (vs MIN_TILING_LOOP_OPS=5 for Tiling)
    and a min of MIN_VF_LOOP_BODY_COMPUTE_OPS=2 compute ops per iteration to be formed.
    This test creates a model with 2 chained VF regions, each with 2 C-tiles and 2 chained compute ops
    per iteration (numMinChainedOps=2), satisfying the MIN_VF_LOOP_BODY_COMPUTE_OPS threshold:
      - VF Region 0: 2 tiles, both matching (output chains to Region 1, no DATA_OUT)
                      -> VF loop of 2 iterations
      - VF Region 1: 2 tiles, both matching (last absorbs DATA_OUT)
                      -> VF loop of 2 iterations

    This verifies that VF loop creation succeeds at the minimum threshold of both
    2 iterations (>= MIN_VF_LOOP_OPS) and MIN_VF_LOOP_BODY_COMPUTE_OPS=2 compute ops per iteration.
    A boundary that would fail for Tiling (which requires MIN_TILING_LOOP_OPS=5),
    and would also fail if each iteration had fewer than MIN_VF_LOOP_BODY_COMPUTE_OPS compute ops.

    ComputeRegionVec
    |---ComputeRegion 0:
    |   \---SchedulingLoop: type: None, iterations: 1
    |       \---loopBody:
    |           \---Alloc: DATA_IN <-- input copy from DDR (shared)
    |
    |---ComputeRegion 1: <-- VF Region 0: both C-tiles match (no DATA_OUT)
    |   \---SchedulingLoop: type: VF, iterations: 2
    |       \---loopBody:
    |           |---Iteration 0: DATA_IN (weights), DATA_IN (wt), COMPUTE (NCE), COMPUTE (NCE)
    |           \---Iteration 1: DATA_IN (weights), DATA_IN (wt), COMPUTE (NCE), COMPUTE (NCE)
    |
    \---ComputeRegion 2: <-- VF Region 1: both C-tiles match (last absorbs DATA_OUT)
        \---SchedulingLoop: type: VF, iterations: 2
            \---loopBody:
                |---Iteration 0: DATA_IN (weights), DATA_IN (wt), COMPUTE (NCE), COMPUTE (NCE)
                \---Iteration 1: DATA_IN (weights), DATA_IN (wt), COMPUTE (NCE), COMPUTE (NCE), DATA_OUT

    Summary: 2 VF loops (2 iters each) + 1 non-loop = 3 regions
    */
    const int tilesC = 2;
    const int numMinChainedOps = 2;
    const int numVfRegions = 2;

    auto module = createMultiRegionMultiComputeVfModule(getCtx(), tilesC, numVfRegions, numMinChainedOps, GetParam());
    ASSERT_TRUE(module);
    EXPECT_TRUE(module->verify().succeeded());

    AliasesInfo aliasInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};
    AsyncDepsInfo depsInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};

    auto regions = vpux::getComputeRegionsFromAsyncExec(aliasInfo, depsInfo);

    printComputeRegions(regions, Logger::global());

    // Count VF loops and their sizes
    size_t numVfLoops = 0;
    bool foundLoopWithMinIterations = false;
    for (const auto& region : regions) {
        if (region.getLoopType() == LoopType::VF) {
            ++numVfLoops;
            if (region.schedulingLoop->loopBodies.size() == static_cast<size_t>(tilesC)) {
                foundLoopWithMinIterations = true;
            }
        }
    }

    // Region 0 should form a VF loop of exactly tilesC iterations; tilesC must satisfy the minimum threshold
    static_assert(2 >= MIN_VF_LOOP_OPS, "test uses 2 tiles, which must satisfy MIN_VF_LOOP_OPS");
    EXPECT_TRUE(foundLoopWithMinIterations) << "Expected at least one VF loop with exactly " << tilesC << " iterations";
    EXPECT_GE(numVfLoops, 1) << "Expected at least one VF loop";

    // Verify all VF iterations contain a DPU COMPUTE op
    for (const auto& region : regions) {
        if (region.getLoopType() != LoopType::VF) {
            continue;
        }
        for (const auto& iteration : region.schedulingLoop->loopBodies) {
            bool hasDpu = false;
            for (const auto& op : iteration) {
                if (op.allocationType == AllocationType::COMPUTE) {
                    hasDpu = true;
                }
            }
            EXPECT_TRUE(hasDpu);
        }
    }
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, MixedTilingAndVf_DeterministicOrdering) {
    /*
    Tests that when both Tiling and VF loops exist in the same model,
    the LoopType ordering is deterministic: all Tiling-type ComputeRegions
    appear before all VF-type ComputeRegions in the output vector.

    This is due to the use of std::map<LoopType, ...> used in
    getComputeRegionsFromAsyncExec, since LoopType::Tiling (1) < LoopType::VF (2).

    Model structure:
      Copy DDR->CMX
      -> Tiling conv: 8 C-tiles, tiling_loop_index=0 -> intermediate buffer
      -> VF conv: 4 C-tiles, 2 chained compute ops per tile,
         vf_loop_index=0, vf_loop_tile_index=0..3 -> output
      Copy CMX->DDR

    Each VF iteration has 2 chained NCE ops (≥ MIN_VF_LOOP_BODY_COMPUTE_OPS) so the
    VF loop is formed.

    ComputeRegionVec
    |---ComputeRegion 0:
    |   \---SchedulingLoop: type: None, iterations: 1
    |       \---Alloc: DATA_IN <-- input copy from DDR (shared)
    |
    |---ComputeRegion 1: <-- Tiling conv: all 8 tiles match (last absorbs DATA_OUT of tiling stage)
    |   \---SchedulingLoop: type: Tiling, iterations: 8
    |       \---loopBody:
    |           |---Iteration 0..7: each has DATA_IN (weights), DATA_IN (wt), COMPUTE (NCE)
    |
    \---ComputeRegion 2: <-- VF conv: all 4 tiles match (last absorbs DATA_OUT)
        \---SchedulingLoop: type: VF, iterations: 4
            \---loopBody:
                |---Iteration 0..3: each has DATA_IN (w1), DATA_IN (wt1), COMPUTE (NCE),
                |                   DATA_IN (w2), DATA_IN (wt2), COMPUTE (NCE)
                \---Last iteration also has DATA_OUT

    Summary: 1 Tiling loop (8 iters) + 1 VF loop (4 iters) + 1 non-loop = 3 regions
    Expected ordering: Tiling regions before VF regions (std::map<LoopType> guarantee).
    */
    const int numTilesC = 8;        // 8 tiles -> all matching -> Tiling loop created
    const int numTilesC_vf = 4;     // 4 tiles -> all matching ≥ MIN_VF_LOOP_OPS(2) -> VF loop created
    const int numChainedVfOps = 2;  // 2 chained compute ops per VF iteration ≥ MIN_VF_LOOP_BODY_COMPUTE_OPS
    auto module = createMixedTilingAndVfModule(getCtx(), numTilesC, numTilesC_vf, numChainedVfOps, GetParam());
    ASSERT_TRUE(module);
    EXPECT_TRUE(module->verify().succeeded());

    AliasesInfo aliasInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};
    AsyncDepsInfo depsInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};

    auto regions = vpux::getComputeRegionsFromAsyncExec(aliasInfo, depsInfo);

    printComputeRegions(regions, Logger::global());

    // Count regions by type
    size_t numTilingRegions = 0;
    size_t numVfRegions = 0;
    for (const auto& region : regions) {
        if (region.getLoopType() == LoopType::Tiling) {
            ++numTilingRegions;
        } else if (region.getLoopType() == LoopType::VF) {
            ++numVfRegions;
        }
    }

    // Both loop types should be detected
    EXPECT_GE(numTilingRegions, 1) << "Expected at least one Tiling loop region";
    EXPECT_GE(numVfRegions, 1) << "Expected at least one VF loop region";

    // Verify deterministic ordering: all Tiling regions appear before all VF regions.
    // Track the last index of a Tiling region and the first index of a VF region.
    int64_t lastTilingIndex = -1;
    int64_t firstVfIndex = -1;
    for (int64_t i = 0; i < static_cast<int64_t>(regions.size()); ++i) {
        if (regions[i].getLoopType() == LoopType::Tiling) {
            lastTilingIndex = i;
        }
        if (regions[i].getLoopType() == LoopType::VF && firstVfIndex == -1) {
            firstVfIndex = i;
        }
    }

    ASSERT_NE(lastTilingIndex, -1) << "No Tiling region found";
    ASSERT_NE(firstVfIndex, -1) << "No VF region found";
    EXPECT_LT(lastTilingIndex, firstVfIndex)
            << "Tiling regions (last at index " << lastTilingIndex << ") must appear before VF regions (first at index "
            << firstVfIndex << ") due to std::map<LoopType> ordering";
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, GenerateLoopSchedules_VfRegionWithUndefinedSchedulerFallback) {
    /*
    Integration test: calls generateLoopSchedules with enableVfUndefinedScheduler=true on a model
    containing VF regions. Verifies that:
    1. The VF -> UNDEFINED_VF scenario mapping is exercised (no crash, no throw).
    2. UndefinedVF returns an empty result (Phase 1 stub), triggering the fallback path.
    3. The fallback produces no scheduleResults, loopRegionInd, or loopPrefetchInd for VF regions.
    */
    const int tilesC = 4;
    auto module = createMultiRegionMultiComputeVfModule(getCtx(), tilesC, /*numVfRegions=*/1, /*numChainedOps=*/3,
                                                        GetParam());
    ASSERT_TRUE(module);
    EXPECT_TRUE(module->verify().succeeded());

    AliasesInfo aliasInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};
    AsyncDepsInfo depsInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};

    auto regions = vpux::getComputeRegionsFromAsyncExec(aliasInfo, depsInfo);

    // Confirm VF regions exist in the input
    bool hasVfRegion = false;
    for (const auto& region : regions) {
        if (region.getLoopType() == LoopType::VF) {
            hasVfRegion = true;
            break;
        }
    }
    ASSERT_TRUE(hasVfRegion) << "Test precondition: model must produce at least one VF region";

    vpux::AddressType memorySize = 2 * 1024 * 1024;

    // Call with enableVfUndefinedScheduler=true: exercises VF mapping + empty-result fallback
    auto result = vpux::VPU::generateLoopSchedules(regions, memorySize, /*enableVfUndefinedScheduler=*/true,
                                                   Logger::global());

    // UndefinedVF currently returns empty result -> fallback: no schedules produced for VF regions.
    // No operations should be categorized into loop scheduling sets from VF regions.
    EXPECT_TRUE(result.scheduleResults.empty()) << "UndefinedVF empty-result fallback must produce no schedule entries";
    EXPECT_TRUE(result.loopRegionInd.empty())
            << "Fallback must not populate loopRegionInd when VF scenario returns empty";
    EXPECT_TRUE(result.loopPrefetchInd.empty())
            << "Fallback must not populate loopPrefetchInd when VF scenario returns empty";
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, VfRegionWithCmxToCmxDma) {
    /*
    VF model whose per-tile pattern is a linear DMA/DPU chain with two DPUs:

      Prologue:  DMA(Input -> DDR)                                       [DDR->DDR, non-loop]
      Per tile:  DMA(DDR -> CMX) -> DPU -> DPU -> DMA(CMX -> CMX) -> DMA(CMX -> DDR)
      Epilogue:  DMA(DDR -> Output)                                      [DDR->DDR, non-loop]

    Weights + weight tables (one pair per DPU) are created once outside the per-tile loop and
    shared across all tiles. Both DPUs are tagged with VF loop attributes so each iteration has
    MIN_VF_LOOP_BODY_COMPUTE_OPS(=2) VF-tagged compute ops.

    After the global-shared filter drops the per-iteration entries for the shared weights and
    weight tables, each VF iteration body contains exactly 5 ops:
        DMA(DDR->CMX) activation
        DPU 1
        DPU 2
        DMA(CMX->CMX)
        DMA(CMX->DDR)
    */
    const int tilesC = 2;
    auto module = createVfWithCmxToCmxDmaChainModule(getCtx(), tilesC, GetParam());
    ASSERT_TRUE(module);
    EXPECT_TRUE(module->verify().succeeded());

    AliasesInfo aliasInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};
    AsyncDepsInfo depsInfo{module->lookupSymbol<mlir::func::FuncOp>("main")};

    auto regions = vpux::getComputeRegionsFromAsyncExec(aliasInfo, depsInfo);
    printComputeRegions(regions, Logger::global());

    size_t numVfLoops = 0;
    for (const auto& region : regions) {
        if (region.getLoopType() != LoopType::VF) {
            continue;
        }
        ++numVfLoops;

        // Every VF iteration must contain exactly the 5 ops of the DMA/DPU chain:
        //   DMA(DDR->CMX) + DPU + DPU + DMA(CMX->CMX) + DMA(CMX->DDR)
        for (const auto& iteration : region.schedulingLoop->loopBodies) {
            EXPECT_EQ(iteration.size(), 5u) << "Each VF iteration must contain exactly 5 ops "
                                               "(DDR->CMX + DPU + DPU + CMX->CMX + CMX->DDR)";
        }
    }

    EXPECT_EQ(numVfLoops, 1u) << "Expected exactly one VF loop from the DMA/DPU chain pattern";
}

// Check IC-inner recognition for different IC counts and convolution fanouts.
// Each graph must form one VF region with two iterations and the expected compute count.
TEST_P(MLIR_SchedulerVFLoopCreationTest, ICInnerPatternMatchesDequantConvAddReductions) {
    for (const auto& [numIC, convsPerDequant] : {std::pair<size_t, size_t>{1, 2}, {2, 1}, {2, 2}, {3, 2}, {4, 16}}) {
        auto module = createICInnerVfModule(getCtx(), GetParam(), numIC, convsPerDequant);
        ASSERT_TRUE(module);
        const auto computeCount = numIC + numIC * convsPerDequant + (numIC - 1) * convsPerDequant;
        checkICInnerVfPattern(*module, computeCount, true);
    }
}

// With enableVfUndefinedScheduler=false, a matching two-IC graph must still
// generate one VF region and replay its schedule through FeasibleMemoryScheduler.
TEST_P(MLIR_SchedulerVFLoopCreationTest, ICInnerDefaultOffGeneratesAndReplaysSchedule) {
    auto module = createICInnerVfModule(getCtx(), GetParam(), /*numIC=*/2, /*convsPerDequant=*/2);
    ASSERT_TRUE(module);
    checkICInnerVfDefaultOffScheduling(*module, GetParam(), /*expectedVfRegions=*/1, /*expectedScheduledVfRegions=*/1);
}

// Check double-buffering approval for an IC-inner iteration with two SHAVEs and six DPUs.
// Allow only the separate-DPU/SHAVE double-buffering recipe, so a fallback cannot hide failure.
TEST_P(MLIR_SchedulerVFLoopCreationTest, ICInnerMultiComputeApprovesSeparateDpuShvDoubleBuffering) {
    auto module = createICInnerVfModule(getCtx(), GetParam(), /*numIC=*/2, /*convsPerDequant=*/2);
    ASSERT_TRUE(module);
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
    ASSERT_TRUE(func);
    AliasesInfo aliasesInfo{func};
    AsyncDepsInfo depsInfo{func};
    auto regions = getComputeRegionsFromAsyncExec(aliasesInfo, depsInfo);
    const auto region = llvm::find_if(regions, [](const auto& candidate) {
        return candidate.getLoopType() == LoopType::VF;
    });
    ASSERT_NE(region, regions.end());
    ASSERT_TRUE(region->isICInnerVFRegion);
    ASSERT_EQ(region->schedulingLoop->loopBodies.size(), 2u);
    const auto& body = region->schedulingLoop->loopBodies.front();
    const auto countCompute = [&](config::ExecutorKind kind) {
        return llvm::count_if(body, [&](const auto& op) {
            return op.allocationType == AllocationType::COMPUTE && op.queueType.type == kind;
        });
    };
    ASSERT_EQ(countCompute(config::ExecutorKind::SHAVE_ACT), 2);
    ASSERT_EQ(countCompute(config::ExecutorKind::DPU), 6);
    EXPECT_TRUE(isScheduleApprovedForDpuAndShvDoubleBuffering(*region));

    const SmallVector<VPU::VfStrategyRecipe> forcedStrategies{
            {VPU::VFScenario::VF_PIPELINING, VfSchedStrategyDescriptor::IntraIterFetch::DISABLED,
             VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::DISABLED,
             VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED}};
    VPU::UndefinedVF scenario;
    const auto result = scenario.getScheduleStrategy(*region, /*memorySize=*/2 * 1024 * 1024, forcedStrategies);
    ASSERT_FALSE(result.empty());
    EXPECT_EQ(result.schedule.size(), 2u);
}

// Append a nonmatching MULTIPLY-based VF after the matching ADD-based IC-inner VF.
// With enableVfUndefinedScheduler=false, expect two VF regions but only one (ADD-based) generated
// and replayed loop schedule.
TEST_P(MLIR_SchedulerVFLoopCreationTest, ICInnerDefaultOffSkipsFollowingNonmatchingVfRegion) {
    auto module = createICInnerVfModule(getCtx(), GetParam(), /*numIC=*/2, /*convsPerDequant=*/2);
    ASSERT_TRUE(module);
    auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
    ASSERT_TRUE(func);
    SmallVector<mlir::Operation*> originalOps;
    for (auto& op : func.getBody().front().without_terminator()) {
        originalOps.push_back(&op);
    }
    auto builder = mlir::OpBuilder::atBlockTerminator(&func.getBody().front());
    mlir::IRMapping mapping;
    // Clone the IC inner pattern but replace add with multiply
    // So the cloned pattern won't be scheduled as a VF loop for the IC inner pattern
    for (auto* op : originalOps) {
        auto* clone = builder.clone(*op, mapping);
        clone->walk([&](mlir::Operation* innerOp) {
            if (innerOp->hasAttr(VF_LOOP_INDEX_ATTR_NAME)) {
                innerOp->setAttr(VF_LOOP_INDEX_ATTR_NAME, builder.getI64IntegerAttr(1));
            }
            if (auto nce = mlir::dyn_cast<VPUIP::NCEClusterTaskOp>(innerOp)) {
                if (nce.getTaskType() == VPUIP::NCETaskType::ELTWISE) {
                    nce.setEltwiseTypeAttr(VPU::EltwiseTypeAttr::get(getCtx(), VPU::EltwiseType::MULTIPLY));
                }
            }
        });
    }
    checkICInnerVfDefaultOffScheduling(*module, GetParam(), /*expectedVfRegions=*/2, /*expectedScheduledVfRegions=*/1);
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, DecoderPatternMatchesU2Group64) {
    for (size_t numShaves : {1u, 2u}) {
        auto module = createDecoderVfModule(getCtx(), GetParam(), 64, 2, numShaves);
        ASSERT_TRUE(module);
        checkDecoderVfPattern(*module, true);
    }
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, DecoderPatternRejectsUnsupportedWeights) {
    for (const auto& [groupSize, storageWidth] : {std::pair<int64_t, unsigned>{32, 2}, {64, 4}}) {
        auto module = createDecoderVfModule(getCtx(), GetParam(), groupSize, storageWidth);
        ASSERT_TRUE(module);
        checkDecoderVfPattern(*module, false);
    }
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, DecoderDefaultOffGeneratesAndReplaysSchedule) {
    for (size_t numShaves : {1u, 2u}) {
        auto module = createDecoderVfModule(getCtx(), GetParam(), 64, 2, numShaves);
        ASSERT_TRUE(module);
        checkICInnerVfDefaultOffScheduling(*module, GetParam(), /*expectedVfRegions=*/1,
                                           /*expectedScheduledVfRegions=*/1);
    }
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, DecoderPatternRejectsUnrelatedPartial) {
    auto module = createDecoderVfModule(getCtx(), GetParam(), 64, 2, 2);
    ASSERT_TRUE(module);
    module->walk([&](VPUIP::SwKernelOp correction) {
        replaceCorrectionInputWithUnrelatedBuffer(correction, 0);
    });
    checkDecoderVfPattern(*module, false);
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, DecoderPatternRejectsNonmatchingIteration) {
    auto module = createDecoderVfModule(getCtx(), GetParam());
    ASSERT_TRUE(module);
    module->walk([&](VPUIP::SwKernelOp correction) {
        if (correction->getAttrOfType<mlir::IntegerAttr>(VF_LOOP_TILE_INDEX_ATTR_NAME).getInt() != 1) {
            return;
        }
        replaceCorrectionInputWithUnrelatedBuffer(correction, 0);
    });
    checkDecoderVfPattern(*module, false);
    checkICInnerVfDefaultOffScheduling(*module, GetParam(), /*expectedVfRegions=*/1, /*expectedScheduledVfRegions=*/0);
}

TEST_P(MLIR_SchedulerVFLoopCreationTest, DecoderDefaultOffSkipsFollowingNonmatchingVfRegion) {
    auto module = createDecoderVfModule(getCtx(), GetParam());
    ASSERT_TRUE(module);
    auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
    ASSERT_TRUE(func);
    SmallVector<mlir::Operation*> originalOps;
    for (auto& op : func.getBody().front().without_terminator()) {
        originalOps.push_back(&op);
    }
    auto builder = mlir::OpBuilder::atBlockTerminator(&func.getBody().front());
    mlir::IRMapping mapping;
    for (auto* op : originalOps) {
        auto* clone = builder.clone(*op, mapping);
        clone->walk([&](mlir::Operation* innerOp) {
            if (innerOp->hasAttr(VF_LOOP_INDEX_ATTR_NAME)) {
                innerOp->setAttr(VF_LOOP_INDEX_ATTR_NAME, builder.getI64IntegerAttr(1));
            }
            if (auto correction = mlir::dyn_cast<VPUIP::SwKernelOp>(innerOp)) {
                replaceCorrectionInputWithUnrelatedBuffer(correction, 0);
            }
        });
    }
    checkICInnerVfDefaultOffScheduling(*module, GetParam(), /*expectedVfRegions=*/2, /*expectedScheduledVfRegions=*/1);
}

INSTANTIATE_TEST_SUITE_P(SchedulerVFLoopCreation, MLIR_SchedulerVFLoopCreationTest,
                         testing::Values(config::Platform::NPU4000, config::Platform::NPU5010,
                                         config::Platform::NPU6010),
                         schedulerTestParamName);
