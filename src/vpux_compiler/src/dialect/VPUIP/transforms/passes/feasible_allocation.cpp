//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/core/async_deps_info.hpp"
#include "vpux/compiler/core/concurrent_scheduler.hpp"
#include "vpux/compiler/core/cost_model_utils.hpp"
#include "vpux/compiler/core/feasible_memory_scheduler.hpp"
#include "vpux/compiler/core/feasible_memory_scheduler_control_edges.hpp"
#include "vpux/compiler/core/feasible_memory_scheduler_spilling.hpp"
#include "vpux/compiler/core/mem_live_range_info.hpp"
#include "vpux/compiler/core/prefetch_data_ops.hpp"
#include "vpux/compiler/core/schedule_analysis_utils.hpp"
#include "vpux/compiler/core/schedule_builder_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/cost_model/cost_model.hpp"
#include "vpux/compiler/dialect/VPU/utils/scheduling/loop_schedule_utils.hpp"
#include "vpux/compiler/dialect/VPUIP/IR/dialect.hpp"
#include "vpux/compiler/dialect/VPUIP/transforms/passes.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/async_dialect_utils.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/utils.hpp"
#include "vpux/compiler/dialect/VPURT/IR/ops.hpp"
#include "vpux/compiler/dialect/config/IR/resources.hpp"
#include "vpux/compiler/dialect/config/IR/utils.hpp"
#include "vpux/compiler/dialect/core/utils/declaration_utils.hpp"
#include "vpux/compiler/dialect/net/IR/ops.hpp"
#include "vpux/compiler/utils/attributes.hpp"
#include "vpux/compiler/utils/error.hpp"
#include "vpux/compiler/utils/hw_settings.hpp"
#include "vpux/compiler/utils/linear_scan.hpp"
#include "vpux/compiler/utils/rewriter.hpp"
#include "vpux/compiler/utils/strings.hpp"
#include "vpux/utils/core/checked_cast.hpp"

#if defined(VPUX_DEVELOPER_BUILD) || !defined(NDEBUG)
#include "vpux/utils/core/developer_build_utils.hpp"
#endif  // defined(VPUX_DEVELOPER_BUILD) || !defined(NDEBUG)

#include <vpu_cost_model.h>
#include <limits>
#include <vpux/compiler/utils/dma.hpp>

namespace vpux::VPUIP {
#define GEN_PASS_DECL_FEASIBLEALLOCATION
#define GEN_PASS_DEF_FEASIBLEALLOCATION
#include "vpux/compiler/dialect/VPUIP/passes.hpp.inc"
}  // namespace vpux::VPUIP

using namespace vpux;

namespace {

//
// MemRefAllocRewrite
//

class MemRefAllocRewrite final : public mlir::OpRewritePattern<mlir::memref::AllocOp> {
public:
    MemRefAllocRewrite(LinearScanHandler& allocInfo, mlir::MLIRContext* ctx, Logger log)
            : mlir::OpRewritePattern<mlir::memref::AllocOp>(ctx), _allocInfo(allocInfo), _log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(mlir::memref::AllocOp origOp, mlir::PatternRewriter& rewriter) const final;

private:
    LinearScanHandler& _allocInfo;
    Logger _log;
};

mlir::LogicalResult MemRefAllocRewrite::matchAndRewrite(mlir::memref::AllocOp origOp,
                                                        mlir::PatternRewriter& rewriter) const {
    _log.trace("Found Alloc Operation '{0}'", origOp->getLoc());

    const auto val = origOp.getMemref();

    for (auto* user : origOp->getUsers()) {
        if (auto iface = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(user)) {
            if (iface.getEffectOnValue<mlir::MemoryEffects::Free>(val)) {
                return errorAt(origOp, "IR with explicit deallocation operations is not supported");
            }
        }
    }

    const auto offset = checked_cast<int64_t>(_allocInfo.getAddress(val));
    _log.trace("Replace with statically allocated VPURT.DeclareBufferOp (offset = {0})", offset);

    auto valType = mlir::cast<vpux::NDTypeInterface>(val.getType());
    auto section = VPURT::getBufferSection(valType.getMemoryKind());
    auto sectionIndex = valType.getMemSpace().getIndex();

    if (sectionIndex.has_value()) {
        auto sectionIndexArrayAttr = getIntArrayAttr(getContext(), ArrayRef(sectionIndex.value()));
        rewriter.replaceOpWithNewOp<VPURT::DeclareBufferOp>(origOp, val.getType(), section, sectionIndexArrayAttr,
                                                            offset, nullptr);
    } else {
        rewriter.replaceOpWithNewOp<VPURT::DeclareBufferOp>(origOp, val.getType(), section, offset);
    }

    return mlir::success();
}

//
// AllocRewrite
//

class AllocRewrite final : public mlir::OpRewritePattern<VPURT::Alloc> {
public:
    AllocRewrite(LinearScanHandler& allocInfo, mlir::MLIRContext* ctx, Logger log)
            : mlir::OpRewritePattern<VPURT::Alloc>(ctx), _allocInfo(allocInfo), _log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPURT::Alloc origOp, mlir::PatternRewriter& rewriter) const final;

private:
    LinearScanHandler& _allocInfo;
    Logger _log;
};

mlir::LogicalResult AllocRewrite::matchAndRewrite(VPURT::Alloc origOp, mlir::PatternRewriter& rewriter) const {
    _log.trace("Found Alloc Operation '{0}'", origOp->getLoc());

    const auto val = origOp.getBuffer();

    for (auto* user : origOp->getUsers()) {
        if (auto iface = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(user)) {
            if (iface.getEffectOnValue<mlir::MemoryEffects::Free>(val)) {
                return errorAt(origOp, "IR with explicit deallocation operations is not supported");
            }
        }
    }

    const auto offset = checked_cast<int64_t>(_allocInfo.getAddress(val));
    _log.trace("Replace with statically allocated VPURT.DeclareBufferOp (offset = {0})", offset);

    auto valType = mlir::cast<vpux::NDTypeInterface>(val.getType());
    auto section = VPURT::getBufferSection(valType.getMemoryKind());
    auto sectionIndex = valType.getMemSpace().getIndex();

    auto swizzlingKey = origOp.getSwizzlingKeyAttr();

    if (sectionIndex.has_value()) {
        auto sectionIndexArrayAttr = getIntArrayAttr(getContext(), ArrayRef(sectionIndex.value()));
        rewriter.replaceOpWithNewOp<VPURT::DeclareBufferOp>(origOp, val.getType(), section, sectionIndexArrayAttr,
                                                            offset, swizzlingKey);
    } else {
        rewriter.replaceOpWithNewOp<VPURT::DeclareBufferOp>(origOp, val.getType(), section, nullptr, offset,
                                                            swizzlingKey);
    }

    return mlir::success();
}

//
// AllocDistributedRewrite
//

class AllocDistributedRewrite final : public mlir::OpRewritePattern<VPURT::AllocDistributed> {
public:
    AllocDistributedRewrite(LinearScanHandler& allocInfo, mlir::MLIRContext* ctx, Logger log)
            : mlir::OpRewritePattern<VPURT::AllocDistributed>(ctx), _allocInfo(allocInfo), _log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPURT::AllocDistributed origOp, mlir::PatternRewriter& rewriter) const final;

private:
    LinearScanHandler& _allocInfo;
    Logger _log;
};

mlir::LogicalResult AllocDistributedRewrite::matchAndRewrite(VPURT::AllocDistributed origOp,
                                                             mlir::PatternRewriter& rewriter) const {
    _log.trace("Found Alloc Operation '{0}'", origOp->getLoc());

    const auto val = origOp.getBuffer();

    for (auto* user : origOp->getUsers()) {
        if (auto iface = mlir::dyn_cast<mlir::MemoryEffectOpInterface>(user)) {
            if (iface.getEffectOnValue<mlir::MemoryEffects::Free>(val)) {
                return errorAt(origOp, "IR with explicit deallocation operations is not supported");
            }
        }
    }

    const auto offset = checked_cast<int64_t>(_allocInfo.getAddress(val));
    _log.trace("Replace with statically allocated VPURT.DeclareBufferOp (offset = {0})", offset);

    auto section = VPURT::getBufferSection(mlir::cast<vpux::NDTypeInterface>(val.getType()).getMemoryKind());

    auto swizzlingKey = origOp.getSwizzlingKeyAttr();

    rewriter.replaceOpWithNewOp<VPURT::DeclareBufferOp>(origOp, val.getType(), section, nullptr, offset, swizzlingKey);

    return mlir::success();
}

//
// FeasibleAllocationPass
//

class FeasibleAllocationPass final : public VPUIP::impl::FeasibleAllocationBase<FeasibleAllocationPass> {
public:
    FeasibleAllocationPass(VPUIP::MemKindCreateFunc memKindCb, VPUIP::MemKindCreateFunc secondLevelmemKindCb,
                           bool linearizeSchedule, bool enableLoopAllocation, bool enablePipelining,
                           bool enablePrefetching, bool optimizeFragmentation, bool optimizeDynamicSpilling,
                           bool enableMultiScheduleHeuristic, bool enableVfUndefinedScheduler, Logger log,
                           int64_t cmxSmallBufferTopThreshold = 0, bool weightsPingPong = false);

public:
    mlir::LogicalResult initialize(mlir::MLIRContext* ctx) final;

private:
    void safeRunOnFunc() final;
    void updateAsyncExecuteOpPosition(mlir::func::FuncOp& netFunc, AsyncDepsInfo& depsInfo,
                                      llvm::ArrayRef<FeasibleMemoryScheduler::ScheduledOpInfo> scheduledOps);
    void updateAsyncExecuteOpPositionOfSpillOps(AsyncDepsInfo& depsInfo,
                                                FeasibleMemoryScheduler::ScheduledOpInfoVec& scheduledOps);
    void assignCyclesToExecOps(AsyncDepsInfo& depsInfo, FeasibleMemoryScheduler::ScheduledOpInfoVec& scheduledOps);
    void linearizeScheduledComputeOps(const FeasibleMemoryScheduler::ScheduledOpInfoVec& scheduledOps,
                                      AsyncDepsInfo& depsInfo);
    void updateCycleAfterAllScheduleOptimizations(AsyncDepsInfo& depsInfo,
                                                  FeasibleMemoryScheduler::ScheduledOpInfoVec& scheduledOps);

private:
    VPUIP::MemKindCreateFunc _memKindCb;
    VPUIP::MemKindCreateFunc _secondLvlMemKindCb;
    VPU::MemoryKind _memKind{vpux::VPU::MemoryKind::CMX_NN};
    VPU::MemoryKind _secondLvlMemKind{vpux::VPU::MemoryKind::DDR};
    mlir::SymbolRefAttr _memKindAttr;
    bool _linearizeSchedule{false};
    bool _enableLoopAllocation{false};
    bool _enablePipelining{true};
    bool _enablePrefetching{true};
    bool _enableScheduleStatistics{false};
    bool _optimizeFragmentation{true};
    bool _optimizeDynamicSpilling{true};
    bool _enableMultiScheduleHeuristic{false};
    bool _enableVfUndefinedScheduler{false};
    int64_t _cmxSmallBufferTopThreshold{0};
    bool _weightsPingPong{false};
};

FeasibleAllocationPass::FeasibleAllocationPass(VPUIP::MemKindCreateFunc memKindCb,
                                               VPUIP::MemKindCreateFunc secondLvlmemKindCb, bool linearizeSchedule,
                                               bool enableLoopAllocation, bool enablePipelining, bool enablePrefetching,
                                               bool optimizeFragmentation, bool optimizeDynamicSpilling,
                                               bool enableMultiScheduleHeuristic, bool enableVfUndefinedScheduler,
                                               Logger log, int64_t cmxSmallBufferTopThreshold, bool weightsPingPong)
        : _memKindCb(std::move(memKindCb)),
          _secondLvlMemKindCb(std::move(secondLvlmemKindCb)),
          _linearizeSchedule(linearizeSchedule),
          _enableLoopAllocation(enableLoopAllocation),
          _enablePipelining(enablePipelining),
          _enablePrefetching(enablePrefetching),
          _optimizeFragmentation(optimizeFragmentation),
          _optimizeDynamicSpilling(optimizeDynamicSpilling),
          _enableMultiScheduleHeuristic(enableMultiScheduleHeuristic),
          _enableVfUndefinedScheduler(enableVfUndefinedScheduler),
          _cmxSmallBufferTopThreshold(cmxSmallBufferTopThreshold),
          _weightsPingPong(weightsPingPong) {
    Base::initLogger(log, Base::getArgumentName());
}

mlir::LogicalResult FeasibleAllocationPass::initialize(mlir::MLIRContext* ctx) {
    if (mlir::failed(Base::initialize(ctx))) {
        return mlir::failure();
    }

    auto maybeMemKind = _memKindCb(memSpaceName.getValue());
    if (!maybeMemKind.has_value()) {
        return mlir::failure();
    }

    _memKind = maybeMemKind.value();
    _memKindAttr = mlir::SymbolRefAttr::get(ctx, stringifyEnum(_memKind));

    auto maybeSecondLvlMemKind = _secondLvlMemKindCb(secondLvlMemSpaceName.getValue());
    if (!maybeSecondLvlMemKind.has_value()) {
        return mlir::failure();
    }

    _secondLvlMemKind = maybeSecondLvlMemKind.value();

    if (enablePipelining.hasValue()) {
        _enablePipelining = enablePipelining.getValue();
    }

    if (enablePrefetching.hasValue()) {
        _enablePrefetching = enablePrefetching.getValue();
    }

    if (optimizeDynamicSpilling.hasValue()) {
        _optimizeDynamicSpilling = optimizeDynamicSpilling.getValue();
    }

    if (linearizeSchedule.hasValue()) {
        _linearizeSchedule = linearizeSchedule.getValue();
    }

    if (cmxSmallBufferTopThreshold.hasValue()) {
        _cmxSmallBufferTopThreshold = cmxSmallBufferTopThreshold.getValue();
    }

    if (weightsPingPong.hasValue()) {
        _weightsPingPong = weightsPingPong.getValue();
    }

    if (enableLoopAllocation.hasValue()) {
        _enableLoopAllocation = enableLoopAllocation.getValue();
    }

    if (enableVfUndefinedScheduler.hasValue()) {
        _enableVfUndefinedScheduler = enableVfUndefinedScheduler.getValue();
    }

    return mlir::success();
}

// This method will update all AsyncExecOp position in the block so that their
// order is aligned with order generated by list-scheduler. All operations will
// appear in non-descending order of start time. Such reordering is needed as
// execution order has more constraints than topological order that IR is
// aligned with. Without such sorting insertion of token dependency might hit
// an error.
void FeasibleAllocationPass::updateAsyncExecuteOpPosition(
        mlir::func::FuncOp& netFunc, AsyncDepsInfo& depsInfo,
        llvm::ArrayRef<FeasibleMemoryScheduler::ScheduledOpInfo> scheduledOps) {
    // Update placement of AsyncExecuteOps
    mlir::Operation* prevAsyncOp = nullptr;
    for (auto& schedOp : scheduledOps) {
        if (!schedOp.isOriginalOp()) {
            continue;
        }
        mlir::Operation* asyncOp = depsInfo.getExecuteOpAtIndex(schedOp.op_);
        VPUX_THROW_WHEN(asyncOp == nullptr, "AsyncOp not located based on index");
        if (prevAsyncOp != nullptr) {
            asyncOp->moveAfter(prevAsyncOp);
        } else {
            // For the first element place it before current first async exec op
            auto firstAsyncExecOp = *(netFunc.getOps<mlir::async::ExecuteOp>().begin());
            asyncOp->moveBefore(firstAsyncExecOp);
        }
        prevAsyncOp = asyncOp;
    }

    vpux::moveDeclarationsToTop(netFunc);
}

// This method will insert defined not scheduled operations after current operation and update reScheduled ops
// recursion required for cases where spill will depend on spill e.g.
//                  | SPILL-DPU0 | SPILL-DPU1 |
// DPU0 | DPU1 |
//             | SW |
// where SW uses DPU0 and DPU1 output, SPILL-DPU0 will depend on SW and SPILL-DPU1 will depend on SPILL-DPU0
// recursion required to correctly insert SPILL-DPU1 before SPILL-DPU0
void insertSpillOps(size_t opInd, std::map<size_t, std::set<size_t>>& insertAfterOp,
                    std::map<size_t, FeasibleMemoryScheduler::ScheduledOpInfo*>& spillToOpInfoMap,
                    std::set<size_t>& reScheduledOps, FeasibleMemoryScheduler::ScheduledOpInfoVec& schedule) {
    auto opsToInsert = insertAfterOp[opInd];
    for (auto op : opsToInsert) {
        if (reScheduledOps.find(op) != reScheduledOps.end()) {
            continue;
        }
        insertSpillOps(op, insertAfterOp, spillToOpInfoMap, reScheduledOps, schedule);
        schedule.push_back(*spillToOpInfoMap[op]);
        reScheduledOps.insert(op);
    }
    insertAfterOp.erase(opInd);
}

// This method will update all AsyncExecOp position in the block related to
// spill ops. The goal is to move them close to their dependency which can
// be some data or control flow source or an operation that executes on same queue type
// This is done to get rid of potential long dependencies across IR as scheduler
// initially places spill ops as late as they are needed but in fact based on their
// dependencies and executor type they will be executed earlier
void FeasibleAllocationPass::updateAsyncExecuteOpPositionOfSpillOps(
        AsyncDepsInfo& depsInfo, FeasibleMemoryScheduler::ScheduledOpInfoVec& scheduledOps) {
    // TODO: E#132048 use std::unordered_map with custom hash
    std::map<std::pair<FeasibleMemoryScheduler::QueueType, size_t>, size_t> lastExecOpOnGivenQueueInstance;
    SmallVector<std::pair<size_t, size_t>> pairOfSpillOpAndItsNewPlaceInSchedVec;

    std::map<size_t, std::set<size_t>> spillDepMap;
    std::map<size_t, FeasibleMemoryScheduler::ScheduledOpInfo*> spillToOpInfoMap;
    for (auto schedOp = scheduledOps.begin(); schedOp != scheduledOps.end(); ++schedOp) {
        if (schedOp->queueType.execKind != config::ExecutorKind::DMA_NN) {
            continue;
        }

        if (!schedOp->isOriginalSpillWriteOp() && !schedOp->isOriginalSpillReadOp()) {
            for (auto instIndex : schedOp->executorInstanceMask.set_bits()) {
                auto queueKey = std::make_pair(schedOp->queueType, instIndex);
                lastExecOpOnGivenQueueInstance[queueKey] = schedOp->op_;
            }
            continue;
        }

        // store operation dependencies
        const auto& opDeps = depsInfo.getOpDepsUnordered(schedOp->op_);
        spillDepMap[schedOp->op_].insert(opDeps.begin(), opDeps.end());

        // store previous queue dependency
        for (auto instIndex : schedOp->executorInstanceMask.set_bits()) {
            auto queueKey = std::make_pair(schedOp->queueType, instIndex);
            if (lastExecOpOnGivenQueueInstance.find(queueKey) != lastExecOpOnGivenQueueInstance.end()) {
                spillDepMap[schedOp->op_].insert(lastExecOpOnGivenQueueInstance[queueKey]);
            }
            // update queue dependency for next op
            lastExecOpOnGivenQueueInstance[queueKey] = schedOp->op_;
        }

        // store spill operation
        spillToOpInfoMap[schedOp->op_] = schedOp;
    }

    FeasibleMemoryScheduler::ScheduledOpInfoVec newOrder;
    std::set<size_t> reScheduledOps;
    std::map<size_t, std::set<size_t>> insertAfterOp;
    for (auto schedOp = scheduledOps.rbegin(); schedOp != scheduledOps.rend(); ++schedOp) {
        if (!insertAfterOp[schedOp->op_].empty()) {
            // re-schedule operations after current op
            insertSpillOps(schedOp->op_, insertAfterOp, spillToOpInfoMap, reScheduledOps, newOrder);
        }

        if (schedOp->queueType.execKind != config::ExecutorKind::DMA_NN) {
            newOrder.push_back(*schedOp);
            continue;
        }

        if (!schedOp->isOriginalSpillWriteOp() && !schedOp->isOriginalSpillReadOp()) {
            newOrder.push_back(*schedOp);
            continue;
        }

        for (auto dep : spillDepMap[schedOp->op_]) {
            insertAfterOp[dep].insert(schedOp->op_);
        }
    }

    // use reversed new order
    std::reverse(newOrder.begin(), newOrder.end());
    scheduledOps = std::move(newOrder);
}

// This method will assign cycle intervals to 'async.execute' ops based on ScheduledOpInfoVec, and assign
// instance mask (port) to DMA operations.
void FeasibleAllocationPass::assignCyclesToExecOps(AsyncDepsInfo& depsInfo,
                                                   FeasibleMemoryScheduler::ScheduledOpInfoVec& scheduledOps) {
    for (auto& schedOp : scheduledOps) {
        // transfer cycle attributes to IR
        auto execOp = depsInfo.getExecuteOpAtIndex(schedOp.op_);
        execOp->setAttr(cycleBegin, getIntAttr(execOp->getContext(), schedOp.cycleBegin_));
        execOp->setAttr(cycleEnd, getIntAttr(execOp->getContext(), schedOp.cycleEnd_));
        // update instance mask for DMAs
        if (schedOp.queueType.execKind == config::ExecutorKind::DMA_NN) {
            SmallVector<uint64_t> executorInstanceMaskVec;
            for (auto portIdx : schedOp.executorInstanceMask.set_bits()) {
                executorInstanceMaskVec.push_back(portIdx);
            }
            VPUIP::VPUIPDialect::setExecutorInstanceMask(
                    execOp, getIntArrayAttr(execOp->getContext(), executorInstanceMaskVec));
        }
    }
}

// This method will re-create execution flow - schedule, after scheduling optimizations which can
// modify order of operations and impact cycles of operations. New cycles will be assigned to
// 'async.execute' operations and ScheduledOpInfoVec will be updated with new execution order.
void FeasibleAllocationPass::updateCycleAfterAllScheduleOptimizations(
        AsyncDepsInfo& depsInfo, FeasibleMemoryScheduler::ScheduledOpInfoVec& scheduledOps) {
    // distribute ops into their execution queues
    std::map<std::pair<FeasibleMemoryScheduler::QueueType, size_t>,
             std::queue<FeasibleMemoryScheduler::ScheduledOpInfo*>>
            perQueueOps;
    for (auto opIt = scheduledOps.begin(); opIt != scheduledOps.end(); opIt++) {
        for (auto instIndex : opIt->executorInstanceMask.set_bits()) {
            auto queueKey = std::make_pair(opIt->queueType, instIndex);
            perQueueOps[queueKey].push(opIt);
        }
    }

    // check if given queue has operations left
    auto opsOnQueue = [&](const std::pair<FeasibleMemoryScheduler::QueueType, size_t> queueKey) {
        return !perQueueOps[queueKey].empty();
    };

    // check if all queues are empty
    auto allQueuesFinished = [&]() {
        for (const auto& entry : perQueueOps) {
            if (opsOnQueue(entry.first)) {
                return false;
            }
        }
        return true;
    };

    // check if given operation is next on all instances used by the operation
    auto nextOnAllUsedInstances = [&](FeasibleMemoryScheduler::ScheduledOpInfo* opInfo) {
        for (auto instIndex : opInfo->executorInstanceMask.set_bits()) {
            auto queueKey = std::make_pair(opInfo->queueType, instIndex);
            if (perQueueOps[queueKey].front()->op_ != opInfo->op_) {
                return false;
            }
        }
        return true;
    };

    // store cycle end of operations used for dependency tracking and schedule cycle
    std::unordered_map<FeasibleMemoryScheduler::operationIdxType, int64_t> opCycleEndMap;

    // check if all dependencies were scheduled
    auto isOperationReady = [&](size_t opIndex, int64_t& depCycleEnd) {
        mlir::async::ExecuteOp execOp = depsInfo.getExecuteOpAtIndex(opIndex);
        VPUX_THROW_WHEN(execOp == nullptr, "Async ExecuteOp not located based on index");
        for (const auto& dep : execOp.getDependencies()) {
            const auto execDep = dep.getDefiningOp<mlir::async::ExecuteOp>();
            const auto indexDep = depsInfo.getIndex(execDep);

            // could dependencies be not scheduled ?
            auto cycleEndDep = opCycleEndMap.find(indexDep);
            if (cycleEndDep == opCycleEndMap.end()) {
                return false;
            }

            depCycleEnd = std::max(depCycleEnd, cycleEndDep->second);
        }
        return true;
    };

    // store cycle state per queue to find next free cycles on given queue
    std::map<std::pair<FeasibleMemoryScheduler::QueueType, size_t>, int64_t> queueCycleState;

    // find next ready operations from parallel queues, and update their execution cycles
    auto getNextReadyOps = [&]() {
        FeasibleMemoryScheduler::ScheduledOpInfoVec nextReadyOps;
        for (const auto& entry : perQueueOps) {
            const auto queueKey = entry.first;
            if (!opsOnQueue(queueKey)) {
                continue;
            }

            // ensure op next on all instances
            auto currOp = entry.second.front();
            if (!nextOnAllUsedInstances(currOp)) {
                continue;
            }

            // ensure dependencies scheduled
            int64_t depCycleEnd = 0;
            if (!isOperationReady(currOp->op_, depCycleEnd)) {
                continue;
            }

            auto scheduleCycle = depCycleEnd;
            for (auto instIndex : currOp->executorInstanceMask.set_bits()) {
                auto queueKey = std::make_pair(currOp->queueType, instIndex);
                const auto queueFreeCycle = queueCycleState[queueKey];
                scheduleCycle = std::max(scheduleCycle, queueFreeCycle);
            }

            // update cycle info and store
            const auto opCycleCost = currOp->cycleEnd_ - currOp->cycleBegin_;
            currOp->cycleBegin_ = scheduleCycle;
            currOp->cycleEnd_ = scheduleCycle + opCycleCost;
            nextReadyOps.push_back(*currOp);
        }

        VPUX_THROW_WHEN(nextReadyOps.empty(), "No ready operations found");
        return nextReadyOps;
    };

    // find next operation with earliest scheduling cycle
    auto chooseNextOpToSchedule = [](FeasibleMemoryScheduler::ScheduledOpInfoVec& readyOps) {
        return std::min_element(readyOps.begin(), readyOps.end(), [](const auto& op1, const auto& op2) {
            // first cycle begin
            if (op1.cycleBegin_ != op2.cycleBegin_) {
                return op1.cycleBegin_ < op2.cycleBegin_;
            }
            // second smaller tasks first
            if (op1.cycleEnd_ != op2.cycleEnd_) {
                return op1.cycleEnd_ < op2.cycleEnd_;
            }
            // operation index
            if (op1.op_ != op2.op_) {
                return op1.op_ < op2.op_;
            }
            // allow self comparison
            return false;
        });
    };

    // define new order for execution
    FeasibleMemoryScheduler::ScheduledOpInfoVec newOrder;
    while (!allQueuesFinished()) {
        // find next operations from parallel queues which are ready
        auto nextReadyOps = getNextReadyOps();

        // find operation with earliest scheduling cycle
        auto scheduleOp = chooseNextOpToSchedule(nextReadyOps);

        // update IR cycle information
        mlir::async::ExecuteOp targetExecOp = depsInfo.getExecuteOpAtIndex(scheduleOp->op_);
        targetExecOp->setAttr(cycleBegin, getIntAttr(targetExecOp->getContext(), scheduleOp->cycleBegin_));
        targetExecOp->setAttr(cycleEnd, getIntAttr(targetExecOp->getContext(), scheduleOp->cycleEnd_));

        // candidate operation scheduled, update structures
        newOrder.push_back(*scheduleOp);
        if (opCycleEndMap.find(scheduleOp->op_) != opCycleEndMap.end()) {
            // for ops on multiple queues
            opCycleEndMap[scheduleOp->op_] = std::max(opCycleEndMap[scheduleOp->op_], scheduleOp->cycleEnd_);
        } else {
            opCycleEndMap[scheduleOp->op_] = scheduleOp->cycleEnd_;
        }
        for (auto instIndex : scheduleOp->executorInstanceMask.set_bits()) {
            auto queueKey = std::make_pair(scheduleOp->queueType, instIndex);
            queueCycleState[queueKey] = scheduleOp->cycleEnd_;
            VPUX_THROW_UNLESS(perQueueOps[queueKey].front()->op_ == scheduleOp->op_,
                              "Attempt to remove invalid front operation '{0}', should be '{1}'",
                              perQueueOps[queueKey].front()->op_, scheduleOp->op_);
            perQueueOps[queueKey].pop();
        }
    }

    VPUX_THROW_WHEN(scheduledOps.size() != newOrder.size(),
                    "Failed to update IR with optimized schedule, state can be invalid");
    scheduledOps = std::move(newOrder);
}

void FeasibleAllocationPass::linearizeScheduledComputeOps(
        const FeasibleMemoryScheduler::ScheduledOpInfoVec& scheduledOps, AsyncDepsInfo& depsInfo) {
    llvm::DenseMap<config::ExecutorKind, size_t> prevExecOpMap;

    for (const auto& schedOp : scheduledOps) {
        const auto currExecutor = schedOp.queueType.execKind;
        if (!VPUIP::VPUIPDialect::isComputeExecutorKind(currExecutor)) {
            continue;
        }
        if (prevExecOpMap.find(currExecutor) != prevExecOpMap.end()) {
            depsInfo.addDependency(prevExecOpMap[currExecutor], schedOp.op_);
        }
        prevExecOpMap[currExecutor] = schedOp.op_;
    }
}

void FeasibleAllocationPass::safeRunOnFunc() {
#if defined(VPUX_DEVELOPER_BUILD) || !defined(NDEBUG)

    parseEnv("IE_NPU_ENABLE_SCHEDULE_STATISTICS", _enableScheduleStatistics);
    _enableScheduleStatistics = _enableScheduleStatistics || isPerfDebugMode();

#endif  // defined(VPUX_DEVELOPER_BUILD) || !defined(NDEBUG)

    auto& ctx = getContext();
    auto func = getOperation();
    auto module = func->getParentOfType<mlir::ModuleOp>();

    // cluster information
    auto tileOp = config::getTileExecutor(module);
    VPUX_THROW_WHEN(tileOp == nullptr, "Failed to get NCE_Cluster information");
    auto tileCount = tileOp.getCount();

    auto dmaPorts = config::getAvailableExecutor(module, config::ExecutorKind::DMA_NN);
    VPUX_THROW_WHEN(dmaPorts == nullptr, "Failed to get DMA information");
    auto dmaCount = dmaPorts.getCount();

    // linear scan
    auto available = config::getAvailableMemory(module, _memKindAttr);
    const auto maxSize = available.size();
    uint64_t alignment = vpux::DEFAULT_CMX_ALIGNMENT;

    // Check for reserved memory which memory scheduler should take into account
    // so that they not overlap with other buffers
    auto reservedMemVec = config::getReservedMemOffsetAndSizeVec(module, _memKindAttr);

    LinearScan<mlir::Value, LinearScanHandler> scan(maxSize.count(), reservedMemVec, alignment);
    auto& aliasesInfo = getAnalysis<AliasesInfoMemType<VPU::MemoryKind::CMX_NN>>();
    auto& liveRangeInfo = getAnalysis<MemLiveRangeInfoMemType<VPU::MemoryKind::CMX_NN>>();
    auto& depsInfo = getAnalysis<AsyncDepsInfo>();

    // VPUNN cost model
    const auto arch = config::getArch(module);
    const auto vpuDevice = vpux::VPU::getVPUDeviceType(module);
    auto maybeCostModelAnalysis = getCachedParentAnalysis<VPU::CostModelAnalysis>(module);
    auto costModel = VPU::CostModelAnalysis::getOrCreateCostModel(maybeCostModelAnalysis, &getContext(), _log);

    // If schedule analysis is enabled dynamic spilling stats will be gathered
    vpux::SpillStats dynamicSpillingBeforePrefetching;
    vpux::SpillStats dynamicSpillingAfterPrefetching;
    vpux::SpillStats dynamicSpillingAfterSpillOptimizations;

    // Helper lambda to generate compute regions and perform loop-based allocation
    auto generateComputeRegions = [&](AsyncDepsInfo& taskDepsInfo,
                                      const llvm::DenseMap<mlir::Operation*, size_t>* vfOpOrder =
                                              nullptr) -> ComputeRegionVec {
        if (!_enableLoopAllocation) {
            return {};
        }

        // Build aliases info for current function state
        auto taskAliasesInfo = AliasesInfoMemType<VPU::MemoryKind::CMX_NN>{func};

        return getComputeRegionsFromAsyncExec(taskAliasesInfo, taskDepsInfo, _log, vfOpOrder);
    };

    // Generate compute regions for initial schedule
    auto computeRegionVec = generateComputeRegions(depsInfo);
    llvm::DenseMap<mlir::Operation*, size_t> vfOpOrder;
    for (const auto& region : computeRegionVec) {
        if (region.getLoopType() != LoopType::VF) {
            continue;
        }
        for (const auto& body : region.schedulingLoop->loopBodies) {
            size_t position = 0;
            for (const auto& info : body) {
                vfOpOrder[depsInfo.getExecuteOpAtIndex(info.opIdx).getOperation()] = position++;
            }
        }
    }

    // Generate predefined loop schedules before constructing the scheduler
    auto predefinedRegionSchedules =
            VPU::generateLoopSchedules(computeRegionVec, scan.totalFreeSize(), _enableVfUndefinedScheduler, _log);

    // feasible memory scheduler - list scheduler
    FeasibleMemoryScheduler scheduler(_memKind, _secondLvlMemKind, liveRangeInfo, depsInfo, _log, scan, arch, vpuDevice,
                                      costModel, tileCount, dmaCount, _enableScheduleStatistics, _optimizeFragmentation,
                                      /*activelySpillForPrefetching*/ false, std::move(predefinedRegionSchedules),
                                      std::move(computeRegionVec));
    scheduler.setCmxAllocationHeuristics(checked_cast<vpux::AddressType>(_cmxSmallBufferTopThreshold),
                                         _weightsPingPong);

    // 1. initial schedule
    auto scheduledOps = scheduler.generateSchedule();
    linearizeScheduledComputeOps(scheduledOps, depsInfo);

    if (_enableScheduleStatistics) {
        dynamicSpillingBeforePrefetching = vpux::getDynamicSpillingStats(scheduledOps);
    }

    // 2. prefetching
    if (_enablePrefetching && !_linearizeSchedule) {
        PrefetchDataOps prefetching(scheduledOps, depsInfo);
        if (prefetching.enableDataOpPrefetching()) {
            vpux::moveDeclarationsToTop(func);
            // prefetching logic has reordered IR, depsInfo needs to be regenerated since
            // scheduling depends on incrementing value of async-deps-info along IR
            depsInfo = AsyncDepsInfo{func};

            ConcurrentMemorySchedulerRunner runner{&ctx, _log};
            std::vector<ConcurrentMemorySchedulerRunner::SchedulerTask> tasks;
            auto liveRange = MemLiveRangeInfoMemType<VPU::MemoryKind::CMX_NN>{
                    func, AliasesInfoMemType<VPU::MemoryKind::CMX_NN>(func)};
            LinearScan<mlir::Value, LinearScanHandler> prefetchScan(maxSize.count(), reservedMemVec, alignment);

            // Base prefetch scheduler task
            auto scheduleFuncBase = [&](AsyncDepsInfo& taskDepsInfo,
                                        LinearScan<mlir::Value, LinearScanHandler>& taskScan,
                                        MemLiveRangeInfoMemType<VPU::MemoryKind::CMX_NN>& liveRange)
                    -> FeasibleMemoryScheduler::ScheduledOpInfoVec {
                // Re-generate compute regions after IR modification
                auto regions = generateComputeRegions(taskDepsInfo, &vfOpOrder);
                auto taskPredefinedRegionSchedules = VPU::generateLoopSchedules(regions, taskScan.totalFreeSize(),
                                                                                _enableVfUndefinedScheduler, _log);

                FeasibleMemoryScheduler schedulerWithPrefetch(
                        _memKind, _secondLvlMemKind, liveRange, taskDepsInfo, _log, taskScan, arch, vpuDevice,
                        costModel, tileCount, dmaCount, _enableScheduleStatistics, _optimizeFragmentation,
                        /*activelySpillForPrefetching*/ false, std::move(taskPredefinedRegionSchedules),
                        std::move(regions));
                schedulerWithPrefetch.setCmxAllocationHeuristics(
                        checked_cast<vpux::AddressType>(_cmxSmallBufferTopThreshold), _weightsPingPong);
                return schedulerWithPrefetch.generateSchedule();
            };
            tasks.emplace_back(scheduleFuncBase, depsInfo, prefetchScan, liveRange);

            // Aggressive prefetch scheduler task
            // Different from prefetch scheduler task, this scheduler actively spills buffers to resolve memory
            // fragmentation. It's more likely to successfully prefetch data ops. ConcurrentMemorySchedulerRunner
            // executes tasks concurrently and gets the best result. When memory fragmentation happens, aggressive
            // prefetch scheduler gets different result. Otherwise the results should be the same.
            if (_enableMultiScheduleHeuristic) {
                auto scheduleFuncAggressive = [&](AsyncDepsInfo& taskDepsInfo,
                                                  LinearScan<mlir::Value, LinearScanHandler>& taskScan,
                                                  MemLiveRangeInfoMemType<VPU::MemoryKind::CMX_NN>& liveRange)
                        -> FeasibleMemoryScheduler::ScheduledOpInfoVec {
                    // Re-generate compute regions after IR modification
                    auto regions = generateComputeRegions(taskDepsInfo, &vfOpOrder);
                    auto taskPredefinedRegionSchedules = VPU::generateLoopSchedules(regions, taskScan.totalFreeSize(),
                                                                                    _enableVfUndefinedScheduler, _log);

                    FeasibleMemoryScheduler schedulerWithAggressivePrefetch(
                            _memKind, _secondLvlMemKind, liveRange, taskDepsInfo, _log, taskScan, arch, vpuDevice,
                            costModel, tileCount, dmaCount, _enableScheduleStatistics, _optimizeFragmentation,
                            /*activelySpillForPrefetching*/ true, std::move(taskPredefinedRegionSchedules),
                            std::move(regions));
                    schedulerWithAggressivePrefetch.setCmxAllocationHeuristics(
                            checked_cast<vpux::AddressType>(_cmxSmallBufferTopThreshold), _weightsPingPong);
                    const auto& res = schedulerWithAggressivePrefetch.generateSchedule();
                    if (_enableScheduleStatistics) {
                        schedulerWithAggressivePrefetch.printFragmentFixCountLog();
                    }
                    return res;
                };
                // depsInfo and prefetchScan are copied for each task, so it's safe to reuse them
                tasks.emplace_back(scheduleFuncAggressive, depsInfo, std::move(prefetchScan), liveRange,
                                   SchedulerType::AggressivePrefetch);
            }

            // Execute all scheduling tasks concurrently using the runner.
            runner.runTasks(std::move(tasks));
            // Retrieve the best schedule result from the completed tasks.
            auto& bestSchedule = runner.getBestSchedule();
            // Throw an exception if the best schedule generation failed, which means all tasks failed.
            VPUX_THROW_WHEN(mlir::failed(bestSchedule.result), "Schedule failed due to {0}", bestSchedule.errorMsg);
            if (_enableScheduleStatistics) {
                runner.printSchedulersCosts();
            }
            // Update the schedule state with the result from the best schedule.
            scan = std::move(bestSchedule.result.value().scan);
            scheduledOps = std::move(bestSchedule.result.value().scheduledOps);
            depsInfo = std::move(bestSchedule.result.value().depsInfo);
            scheduler.cleanUpAndLogSchedule(scheduledOps);
            linearizeScheduledComputeOps(scheduledOps, depsInfo);
        }
    }

    // TODO: recurse to strategy with useful info

    if (_enableScheduleStatistics) {
        dynamicSpillingAfterPrefetching = vpux::getDynamicSpillingStats(scheduledOps);
    }

    // 3. optimize spills
    FeasibleMemorySchedulerSpilling spilling(_memKind, _secondLvlMemKind, depsInfo, aliasesInfo, _log, scan);
    if (_optimizeDynamicSpilling) {
        spilling.optimizeDataOpsSpills(scheduledOps);
        spilling.removeComputeOpRelocationSpills(scheduledOps);
        spilling.removeRedundantSpillWrites(scheduledOps);
    }

    if (_enableScheduleStatistics) {
        dynamicSpillingAfterSpillOptimizations = vpux::getDynamicSpillingStats(scheduledOps);
    }

    // 3. re-order IR for spill insertion
    updateAsyncExecuteOpPosition(func, depsInfo, scheduledOps);

    // 4. insert spill dmas
    spilling.insertSpillDmaOps(scheduledOps);

    // 5. add cycle info to async.execute
    assignCyclesToExecOps(depsInfo, scheduledOps);

    // 6. update dependencies
    // Recreate aliasesInfo after spill insertion to get updated information about
    // root buffers of affected spill result users.
    aliasesInfo = AliasesInfoMemType<VPU::MemoryKind::CMX_NN>(func);
    FeasibleMemorySchedulerControlEdges controlEdges(_memKind, depsInfo, aliasesInfo, _log, scan);
    // controlEdges.insertDependenciesBasic(scheduledOps); // Old method, maintained only for debug
    controlEdges.insertMemoryControlEdges(scheduledOps);
    // Linearize DMA tasks before unrolling will introduce additional dependency across different DMA engines.
    // But it's fine for single DMA engine. So insert dependency to simplify barrier scheduling.
    if (dmaCount == 1) {
        controlEdges.insertScheduleOrderDepsForExecutor(scheduledOps, config::ExecutorKind::DMA_NN);
    }
    controlEdges.updateDependenciesInIR();

    // 7. After dependencies are determined, location of spill operations should be updated
    // to be close to their dependencies
    updateAsyncExecuteOpPositionOfSpillOps(depsInfo, scheduledOps);
    updateAsyncExecuteOpPosition(func, depsInfo, scheduledOps);

    // 8. After all scheduling optimization, as a final step:
    //  8.1. Recreate schedule order and operation cycles after above optimizations
    updateCycleAfterAllScheduleOptimizations(depsInfo, scheduledOps);
    //  8.2. Clean temporary attributes and log schedule
    scheduler.cleanUpAndLogSchedule(scheduledOps);
    //  8.3. Use final order
    updateAsyncExecuteOpPosition(func, depsInfo, scheduledOps);
#ifdef VPUX_DEVELOPER_BUILD
    //  8.4. Verify no cycles in dependencies
    depsInfo.verifyAcyclic();
#endif

    if (_enableScheduleStatistics) {
        // verify all dependencies preserved for correct analysis
        verifyDependenciesPreservedInCycles(depsInfo, scheduledOps);

        // schedule statistics
        printScheduleStatistics(func, depsInfo, _log, scheduledOps);

        // dynamic spilling statistics
        printSpillingStatistics(_log, dynamicSpillingBeforePrefetching, dynamicSpillingAfterPrefetching,
                                dynamicSpillingAfterSpillOptimizations);

        // create a tracing JSON
        aliasesInfo = AliasesInfoMemType<VPU::MemoryKind::CMX_NN>(func);
        auto traceLiveRangeInfo = MemLiveRangeInfoMemType<VPU::MemoryKind::CMX_NN>{func, aliasesInfo};
        createTracingJSON(func, traceLiveRangeInfo, scan, maxSize.count(), func->getLoc());
    }

    // 7. convert to allocated ops
    mlir::ConversionTarget target(ctx);
    target.addLegalDialect<VPUIP::VPUIPDialect>();
    target.addLegalDialect<VPURT::VPURTDialect>();
    target.addDynamicallyLegalOp<mlir::memref::AllocOp>([&](mlir::memref::AllocOp op) {
        const auto type = mlir::cast<vpux::NDTypeInterface>(op.getMemref().getType());
        return type == nullptr || type.getMemoryKind() != _memKind;
    });
    target.addDynamicallyLegalOp<VPURT::Alloc>([&](VPURT::Alloc op) {
        const auto type = mlir::cast<vpux::NDTypeInterface>(op.getBuffer().getType());
        return type == nullptr || type.getMemoryKind() != _memKind;
    });
    target.addDynamicallyLegalOp<VPURT::AllocDistributed>([&](VPURT::AllocDistributed op) {
        const auto type = mlir::cast<vpux::NDTypeInterface>(op.getBuffer().getType());
        return type == nullptr || type.getMemoryKind() != _memKind;
    });

    mlir::RewritePatternSet patterns(&ctx);
    patterns.add<MemRefAllocRewrite>(scan.handler(), &ctx, _log);
    patterns.add<AllocRewrite>(scan.handler(), &ctx, _log);
    patterns.add<AllocDistributedRewrite>(scan.handler(), &ctx, _log);

    if (mlir::failed(mlir::applyPartialConversion(func, target, std::move(patterns)))) {
        _log.error("Failed to replace Alloc/Dealloc Operations");
        signalPassFailure();
        return;
    }
}

}  // namespace

//
// createFeasibleAllocationPass
//

std::unique_ptr<mlir::Pass> vpux::VPUIP::createFeasibleAllocationPass(
        MemKindCreateFunc memKindCb, MemKindCreateFunc secondLvlmemKindCb, const bool linearizeSchedule,
        const bool enableLoopAllocation, const bool enablePipelining, const bool enablePrefetching,
        const bool optimizeFragmentation, const bool optimizeDynamicSpilling, const bool enableMultiScheduleHeuristic,
        const bool enableVfUndefinedScheduler, Logger log, const int64_t cmxSmallBufferTopThreshold,
        const bool weightsPingPong) {
    return std::make_unique<FeasibleAllocationPass>(
            std::move(memKindCb), std::move(secondLvlmemKindCb), linearizeSchedule, enableLoopAllocation,
            enablePipelining, enablePrefetching, optimizeFragmentation, optimizeDynamicSpilling,
            enableMultiScheduleHeuristic, enableVfUndefinedScheduler, log, cmxSmallBufferTopThreshold, weightsPingPong);
}
