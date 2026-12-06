//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/core/feasible_memory_scheduler.hpp"
#include "vpux/compiler/core/cost_model_utils.hpp"
#include "vpux/compiler/core/dma_cost_model_utils.hpp"
#include "vpux/compiler/core/profiling.hpp"
#include "vpux/compiler/dialect/VPUIP/IR/dialect.hpp"
#include "vpux/compiler/dialect/VPUIP/IR/ops.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/async_dialect_utils.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/dma_utils.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/function_outlining_splitter.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/sw_utils.hpp"
#include "vpux/compiler/utils/async_dialect_utils.hpp"
#include "vpux/compiler/utils/dma.hpp"
#include "vpux/compiler/utils/stl_extras.hpp"

using namespace vpux;
using operationIdxType = FeasibleMemoryScheduler::operationIdxType;
//
// Feasible Memory Scheduler
//

// This class will try to produce a feasible memory schedule based on the dependency map provided from
// AsyncDepsInfo and use the LinearScan class to allocate the resources.
// Data and Compute ops, where Data ops are operations moving data to CMX are distinguished in order to
// follow the scheduling of Compute ops along with their dependencies (Data ops). This optimizes CMX usage,
// and allows for feasible CMX schedule to be generated.
// The graph is iterated topologically based on the dependencies from input to output(s).
// In init() ready lists will be populated using operations without dependencies.
// In schedulingLoop() there are two possible scenarios:
// 1. Scheduling the next earliest operation from the start cycle heap, and adding it to the op output table.
// 2. Un-scheduling operations: freeing CMX space and updating dependencies, creating new ready
//      operations which will be allocated at the next available cycle.

FeasibleMemoryScheduler::FeasibleMemoryScheduler(
        VPU::MemoryKind memKind, VPU::MemoryKind secondLvlMemKind, MemLiveRangeInfo& liveRangeInfo,
        AsyncDepsInfo& depsInfo, Logger log, LinearScan<mlir::Value, LinearScanHandler>& scan, config::ArchKind arch,
        VPUNN::VPUDevice vpuDevice, std::shared_ptr<VPUNN::VPUCostModel> costModel, int64_t nceClusterCount,
        int64_t dmaCount, bool enableScheduleStatistics, bool optimizeFragmentation, bool activelySpillForPrefetching,
        ComputeRegionsSchedule computeRegionsSchedule, ComputeRegionVec loopRegions)
        : _log(log),
          _memKind(memKind),
          _secondLvlMemKind(secondLvlMemKind),
          _liveRangeInfo(liveRangeInfo),
          _depsInfo(depsInfo),
          _scan(scan),
          _archKind(arch),
          _vpuDevice(vpuDevice),
          _costModel(std::move(costModel)),
          _nceClusterCount(nceClusterCount),
          _numDMAPorts(dmaCount),
          _enableScheduleStatistics(enableScheduleStatistics),
          _optimizeFragmentation(optimizeFragmentation),
          _activelySpillForPrefetching(activelySpillForPrefetching),
          _computeRegionsSchedule(std::move(computeRegionsSchedule)),
          _loopRegions(std::move(loopRegions)) {
    _log.setName("feasible-memory-scheduler-allocator");

    auto dmaChannels = getDMAChannelsWithIndependentLinkAgents(arch);
    for (auto dmaChannel : dmaChannels) {
        QueueType queueType;
        queueType.execKind = config::ExecutorKind::DMA_NN;
        queueType.id = getDMAQueueIdEncoding(dmaChannel);
        _executorPipelines[queueType].assign(dmaCount, 1);
    }
}

struct FeasibleMemoryScheduler::ScheduleStateSnapshot {
    FeasibleMemoryScheduler& scheduler;
    bool captured = false;
    bool finalized = false;

    // Captured state variables from the scheduler.
    decltype(scheduler._readyComputeOps) readyComputeOps;
    LinearScan<mlir::Value, LinearScanHandler> scan;
    decltype(scheduler._executorPipelines) executorPipelines;
    decltype(scheduler._cycleBeginHeap) cycleBeginHeap;
    decltype(scheduler._readyDataOps) readyDataOps;
    decltype(scheduler._readySpilledOps) readySpilledOps;
    decltype(scheduler._spillBufferMap) spillBufferMap;

    // Constructor to optionally capture the scheduler's state.
    ScheduleStateSnapshot(FeasibleMemoryScheduler& sched, bool needCapture): scheduler(sched), scan(sched._scan) {
        if (!needCapture) {
            return;
        }
        captured = true;  // Mark the state as captured.
        readyComputeOps = scheduler._readyComputeOps;
        scan = scheduler._scan;
        executorPipelines = scheduler._executorPipelines;
        cycleBeginHeap = scheduler._cycleBeginHeap;
        readyDataOps = scheduler._readyDataOps;
        readySpilledOps = scheduler._readySpilledOps;
        spillBufferMap = scheduler._spillBufferMap;
    }

    // Restores the scheduler's state to the captured snapshot.
    void rollback() {
        if (!captured || finalized) {
            return;  // If the state was not captured or already finalized, do nothing.
        }
        scheduler._readyComputeOps = std::move(readyComputeOps);
        scheduler._scan = std::move(scan);
        scheduler._executorPipelines = std::move(executorPipelines);
        scheduler._cycleBeginHeap = std::move(cycleBeginHeap);
        scheduler._readyDataOps = std::move(readyDataOps);
        scheduler._readySpilledOps = std::move(readySpilledOps);
        scheduler._spillBufferMap = std::move(spillBufferMap);
        finalized = true;
    }
};

bool compareHeapOrderWhenCycleMatch(const FeasibleMemoryScheduler::HeapElement& a,
                                    const FeasibleMemoryScheduler::HeapElement& b) {
    if (a.isPrefetched() && !b.isPrefetched()) {
        return true;
    }
    if (!a.isPrefetched() && b.isPrefetched()) {
        return false;
    }
    if (a.spillBuffer_ != nullptr && b.spillBuffer_ != nullptr && a.spillBuffer_ != b.spillBuffer_) {
        return ValueOrderCmp::compare(a.spillBuffer_, b.spillBuffer_);
    }
    return a.op_ < b.op_;
}

// Sort heap by earliest begin cycle
bool FeasibleMemoryScheduler::CycleBeginMinHeapOrdering::operator()(const HeapElement& a, const HeapElement& b) const {
    if (a.cycleBegin_ != b.cycleBegin_) {
        return a.cycleBegin_ < b.cycleBegin_;
    }
    return compareHeapOrderWhenCycleMatch(a, b);
}

// Sort heap by earliest end cycle
bool FeasibleMemoryScheduler::CycleEndMinHeapOrdering::operator()(const HeapElement& a, const HeapElement& b) const {
    if (a.cycleEnd_ != b.cycleEnd_) {
        return a.cycleEnd_ < b.cycleEnd_;
    }
    return compareHeapOrderWhenCycleMatch(a, b);
}

void FeasibleMemoryScheduler::updateBufferCycleUseAndProducer(size_t opIdx, size_t opCycleEnd, const mlir::Value buffer,
                                                              bool isNewProducer) {
    // update buffer producer
    if (isNewProducer) {
        if (_bufferProducer.find(buffer) == _bufferProducer.end()) {
            _newBufferProducersFromScheduleComputeOps.insert(buffer);
        }

        if (_originalBufferProducersFromScheduleComputeOps.find(buffer) ==
            _originalBufferProducersFromScheduleComputeOps.end()) {
            _originalBufferProducersFromScheduleComputeOps[buffer] = _bufferProducer[buffer];
        }

        _bufferProducer[buffer] = opIdx;
    }
    // update last cycle use of buffer
    auto bufferUseCycleEnd = _bufferLastCycleUse.find(buffer);
    if (bufferUseCycleEnd != _bufferLastCycleUse.end()) {
        if (_originalBufferLastCycleUseFromScheduleComputeOps.find(buffer) ==
            _originalBufferLastCycleUseFromScheduleComputeOps.end()) {
            _originalBufferLastCycleUseFromScheduleComputeOps[buffer] = bufferUseCycleEnd->second;
        }
        bufferUseCycleEnd->second = std::max(bufferUseCycleEnd->second, opCycleEnd);
    } else {
        _bufferLastCycleUse[buffer] = opCycleEnd;
        _newBufferLastCycleUsesFromScheduleComputeOps.insert(buffer);
    }
}

void FeasibleMemoryScheduler::pushToCycleBeginHeap(const HeapElement& elem) {
    _cycleBeginHeap.insert(elem);
    // store as writer of output buffers
    if (elem.isSpillReadOp()) {
        updateBufferCycleUseAndProducer(elem.op_, elem.cycleEnd_, elem.spillBuffer_, true);
    } else if (elem.isOriginalOp()) {
        const auto execOp = _depsInfo.getExecuteOpAtIndex(elem.op_);
        for (auto& buffer : _liveRangeInfo.getOutputBuffers(execOp)) {
            updateBufferCycleUseAndProducer(elem.op_, elem.cycleEnd_, buffer, true);
        }
        for (auto& buffer : _liveRangeInfo.getInputBuffers(execOp)) {
            updateBufferCycleUseAndProducer(elem.op_, elem.cycleEnd_, buffer);
        }
    }
    insertInOpIdxCycleEndMap(elem.op_, elem.cycleEnd_);
}

size_t FeasibleMemoryScheduler::findMinScheduledQueueCycle() {
    // for all scheduled ops find the minimal queue cycle end
    size_t targetCycleEnd = std::numeric_limits<size_t>::max();
    std::map<QueueType, size_t> queueMinCycleEnd;
    for (const auto& op : _cycleEndHeap) {
        for (auto execInst : op.executorInstanceMask_.set_bits()) {
            targetCycleEnd = std::min(targetCycleEnd, _executorPipelines[op.queueType_][execInst]);
        }
    }
    return targetCycleEnd;
}

void FeasibleMemoryScheduler::moveFromCycleBeginToCycleEndHeap() {
    // move ops from cycle begin heap to cycle end heap
    for (auto& nextOp : _cycleBeginHeap) {
        _log.nest(2).trace("Move opIdx '{0}'", nextOp.op_);
        // add op to ScheduledOpVec
        populateScheduledOps(nextOp);
        // move to cycle end heap
        _cycleEndHeap.insert(nextOp);
        // decrease outputs if output operation scheduled
        if (_outputOps.find(nextOp.op_) != _outputOps.end()) {
            _outputOps.erase(nextOp.op_);
        }
    }

    _cycleBeginHeap.clear();
}

config::ExecutorKind FeasibleMemoryScheduler::getExecutorType(operationIdxType opIdx) {
    if (_spillBufferMap.find(opIdx) != _spillBufferMap.end()) {
        // spilled operation using DMAs for relocation
        return config::ExecutorKind::DMA_NN;
    }
    auto execOp = _depsInfo.getExecuteOpAtIndex(opIdx);
    return vpux::VPUIP::getExecutorType(execOp);
}

FeasibleMemoryScheduler::QueueType FeasibleMemoryScheduler::getQueueType(operationIdxType opIdx) {
    VPUX_THROW_WHEN(_spillBufferMap.find(opIdx) != _spillBufferMap.end(),
                    "Function does not support spilled operations, opIdx - '{0}'", opIdx);

    QueueType queueType;
    auto execOp = _depsInfo.getExecuteOpAtIndex(opIdx);
    if (execOp->hasAttr(VPUIP::VPUIPDialect::getExecutorAttrName())) {
        queueType.execKind = VPUIP::VPUIPDialect::getExecutorKind(execOp);

        if (auto dmaTask = VPUIP::getDmaTypeOp(execOp)) {
            queueType.id = getDMAQueueIdEncoding(dmaTask.getChannelType());
        }
        return queueType;
    }
    // for now treat all other executors as DPU - same as previous implementation
    queueType.execKind = config::ExecutorKind::DPU;
    return queueType;
}

// When getting number of ports needed for a task executing on DMA, this
// function determines if based on buffer type execution would require
// multiple ports
bool areMultipleDmaPortsNeeded(mlir::Value buffer) {
    if (auto distType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(buffer.getType())) {
        auto mode = distType.getDistribution().getMode().getValue();
        // E#228872 : missing SEGMENTED|OVERLAPPED combination case
        if (mode == VPU::DistributionMode::SEGMENTED || mode == VPU::DistributionMode::OVERLAPPED) {
            return true;
        }
    }
    return false;
}

// TODO: In future it might be desired to create some utility functions to gather information about
// the number of executors given operation requires
size_t FeasibleMemoryScheduler::getOpDemandForExecutorsInstances(operationIdxType opIdx, QueueType queueType) {
    auto numOfExecutors = _executorPipelines[queueType].size();
    VPUX_THROW_WHEN(numOfExecutors == 0, "No executor of given type {0} and id {1}", queueType.execKind, queueType.id);
    if (numOfExecutors < 2) {
        return 1;
    }

    auto execOp = _depsInfo.getExecuteOpAtIndex(opIdx);

    // Current only for DMA tasks:
    // Check if operation works on DistributedBuffers with SEGMENTED mode. In such case
    // such DMA will be later split into per-cluster DMA tasks (unroll-distributed-ops pass).
    // Here assume that this operation will use all executors
    if (queueType.execKind == config::ExecutorKind::DMA_NN) {
        const auto usedBufs = _liveRangeInfo.getUsedBuffers(execOp);
        for (auto& buffer : usedBufs) {
            if (areMultipleDmaPortsNeeded(buffer)) {
                return numOfExecutors;
            }
        }
    }

    return 1;
}

size_t FeasibleMemoryScheduler::getBufferDemandForExecutorsInstances(mlir::Value buffer, QueueType queueType) {
    auto numOfExecutors = _executorPipelines[queueType].size();
    if (numOfExecutors < 2) {
        return 1;
    }

    // Current only for DMA tasks:
    // Check if operation works on DistributedBuffers with SEGMENTED mode. In such case
    // such DMA will be later split into per-cluster DMA tasks. Here assume that this operation
    // will use all executors
    if (queueType.execKind == config::ExecutorKind::DMA_NN) {
        if (areMultipleDmaPortsNeeded(buffer)) {
            return numOfExecutors;
        }
    }

    return 1;
}

llvm::BitVector FeasibleMemoryScheduler::getExecutorInstanceMask(size_t numOfNeededInstances, QueueType queueType) {
    auto numOfAllInstances = _executorPipelines[queueType].size();

    VPUX_THROW_UNLESS(numOfAllInstances > 0, "No available instances of given queue type");
    VPUX_THROW_UNLESS(numOfNeededInstances == 1 || numOfNeededInstances == numOfAllInstances,
                      "Number of needed executors ('{0}') is different then number of all instances of executor "
                      "('{1}'). This is not "
                      "yet supported",
                      numOfNeededInstances, numOfAllInstances);

    llvm::BitVector executorMask(checked_cast<uint32_t>(numOfAllInstances));

    if (queueType.execKind == config::ExecutorKind::DMA_NN) {
        if (numOfNeededInstances == 1) {
            // Find the executor with lowest cycle
            size_t indexMin = 0;
            size_t cycleMin = std::numeric_limits<size_t>::max();
            for (size_t i = 0; i < numOfAllInstances; i++) {
                if (_executorPipelines[queueType][i] < cycleMin) {
                    indexMin = i;
                    cycleMin = _executorPipelines[queueType][i];
                }
            }

            return executorMask.set(checked_cast<uint32_t>(indexMin));
        } else {
            return executorMask.set(0, checked_cast<uint32_t>(numOfAllInstances));
        }
    }

    return executorMask.set(0);
}

llvm::BitVector FeasibleMemoryScheduler::getExecutorInstanceMaskForOp(operationIdxType opIdx, QueueType queueType) {
    // TODO: If executor is configured in the operation read it directly from
    // operation async.execute. Currently this is not needed but in future
    // might be useful in case task distribution is performed by some earlier pass

    auto numOfNeededInstances = getOpDemandForExecutorsInstances(opIdx, queueType);

    return getExecutorInstanceMask(numOfNeededInstances, queueType);
}

llvm::BitVector FeasibleMemoryScheduler::getExecutorInstanceMaskForBuffer(mlir::Value buffer, QueueType queueType) {
    auto numOfNeededInstances = getBufferDemandForExecutorsInstances(buffer, queueType);

    return getExecutorInstanceMask(numOfNeededInstances, queueType);
}

FeasibleMemoryScheduler::QueueAndCycleType FeasibleMemoryScheduler::getCurrentCycleAndExecutorInstanceMask(
        operationIdxType opIdx, size_t depEndCycle) {
    auto queueType = getQueueType(opIdx);
    auto executorInstanceMask = getExecutorInstanceMaskForOp(opIdx, queueType);
    VPUX_THROW_WHEN(executorInstanceMask.none(), "No executor instance found");

    size_t earliestBeginCycle = depEndCycle;
    for (auto instIndex : executorInstanceMask.set_bits()) {
        earliestBeginCycle = std::max(earliestBeginCycle, _executorPipelines[queueType][instIndex]);
    }

    // check if operation cycle begin delayed by dependencies
    for (const auto& dep : _depsInfo.getOpDepsUnordered(opIdx)) {
        earliestBeginCycle = std::max(earliestBeginCycle, _opIdxEndCycleMap[dep]);
    }
    return QueueAndCycleType{queueType, std::move(executorInstanceMask), earliestBeginCycle};
}

FeasibleMemoryScheduler::QueueAndCycleType FeasibleMemoryScheduler::getCurrentCycleAndExecutorInstanceMaskForSpill(
        mlir::Value buffer, EOpType spillType, size_t depEndCycle) {
    QueueType queueType;
    queueType.execKind = config::ExecutorKind::DMA_NN;
    if (spillType == EOpType::IMPLICIT_SPILL_READ_OP) {
        queueType.id = getDMAQueueIdEncoding(_secondLvlMemKind, _archKind);
    } else {
        queueType.id = getDMAQueueIdEncoding(_memKind, _archKind);
    }

    auto executorInstanceMask = getExecutorInstanceMaskForBuffer(buffer, queueType);

    VPUX_THROW_WHEN(executorInstanceMask.none(), "No executor instance found");

    size_t earliestBeginCycle = depEndCycle;
    for (auto instIndex : executorInstanceMask.set_bits()) {
        earliestBeginCycle = std::max(earliestBeginCycle, _executorPipelines[queueType][instIndex]);
    }

    return QueueAndCycleType{queueType, std::move(executorInstanceMask), earliestBeginCycle};
}

void FeasibleMemoryScheduler::updateCurrentCycleForExecutor(QueueType queueType, llvm::BitVector executorInstanceMask,
                                                            size_t nextAvailableCycle) {
    for (auto execInst : executorInstanceMask.set_bits()) {
        _executorPipelines[queueType][execInst] = nextAvailableCycle;
    }
}

void FeasibleMemoryScheduler::alignExecutors(size_t nextAvailableCycle) {
    for (auto& pipeline : _executorPipelines) {
        auto numOfInst = pipeline.second.size();
        for (size_t i = 0; i < numOfInst; i++) {
            pipeline.second[i] = std::max(pipeline.second[i], nextAvailableCycle);

            std::string executorInstanceInfo = "";

            if (pipeline.first.execKind == config::ExecutorKind::DMA_NN) {
                auto channelTypeAsString = VPUIP::getDMAChannelTypeAsString(pipeline.first.id, _archKind);
                if (channelTypeAsString.size() > 0) {
                    executorInstanceInfo += "_" + channelTypeAsString;
                }
            }

            if (numOfInst > 1) {
                executorInstanceInfo += " [" + std::to_string(i) + "]";
            }

            _log.nest().trace("Aligning executor pipeline {0}{1} = {2}", pipeline.first.execKind, executorInstanceInfo,
                              pipeline.second[i]);
        }
    }
}

size_t FeasibleMemoryScheduler::spilledOperationCycleCost(mlir::Value spilledBuffer,
                                                          vpux::DmaDirectionType dmaDirection) {
    const auto cacheKey = std::make_pair(spilledBuffer, dmaDirection);
    auto it = _spillBufferCycleCost.find(cacheKey);
    if (it != _spillBufferCycleCost.end()) {
        // reuse calculated cycles
        return it->second;
    }

    // Multi-cluster (SEGMENTED/OVERLAPPED) buffers are priced with their real spill direction.
    // WORKAROUND, TBFIXED (E#228695): a non-multi-cluster buffer is instead priced as CMX_TO_CMX, which is
    // what this cost resolved to before the DMA cost refactoring. Pricing it by the real direction (DDR->CMX and
    // vice versa) would be the correct choice (a spill does reach DRAM, and VPUNN charges
    // DDR-touching transfers more than CMX->CMX) but it makes those spills more expensive, which shifts the scheduler
    // timeline and forces additional CMX evictions, which causes several regressions. Drop the special case together
    // with the scheduler work that absorbs the shift and fix the issue.
    const auto isMultiClusterBuffer = areMultipleDmaPortsNeeded(spilledBuffer);
    const auto pricingDmaDirection = isMultiClusterBuffer ? dmaDirection : vpux::DmaDirectionType::CMX_TO_CMX;

    auto cost = getDMACost(spilledBuffer, _archKind, _vpuDevice, _costModel, _numDMAPorts, pricingDmaDirection);
    _spillBufferCycleCost[cacheKey] = cost;
    return cost;
}

size_t FeasibleMemoryScheduler::operationCycleCost(operationIdxType opIdx) {
    auto execOp = _depsInfo.getExecuteOpAtIndex(opIdx);
    if (!execOp->hasAttr(cycleCostAttrName)) {
        // operations without cycle cost will have cycle cost = 1
        _log.trace("async.exec {0} has no cycle cost attribute {1}", execOp->getLoc(), cycleCostAttrName);
        return 1;
    }

    return checked_cast<size_t>(
            mlir::cast<mlir::IntegerAttr>(execOp->getAttr(cycleCostAttrName)).getValue().getSExtValue());
}

bool FeasibleMemoryScheduler::isDataOp(operationIdxType opIdx) {
    // Operations moving data to CMX are considered data ops. All others are
    // considered compute operations. This distinguishment is needed to balance
    // CMX memory space and not to fill CMX space with only data operations resulting
    // in not being able to fit the compute operation. Data operations will only be
    // scheduled when needed by the compute operation so that the CMX space can be
    // freed as soon as possible.
    if (getExecutorType(opIdx) != config::ExecutorKind::DMA_NN) {
        return false;
    }

    if (_outputOps.find(opIdx) != _outputOps.end()) {
        return false;
    }

    // TODO: E93697 extend DataOp scheduling to schedule its dependencies
    for (const auto& depIdx : _depsInfo.getOpDepsUnordered(opIdx)) {
        if (isDataOp(depIdx)) {
            return false;
        }
    }

    if (auto dmaTask = VPUIP::getDmaTypeOp(_depsInfo.getExecuteOpAtIndex(opIdx))) {
        // DMA from DDR to NN_CMX
        auto srcMemSpace = mlir::cast<vpux::NDTypeInterface>(dmaTask.getInput().getType()).getMemoryKind();
        auto dstMemSpace = mlir::cast<vpux::NDTypeInterface>(dmaTask.getOutput().getType()).getMemoryKind();
        return (_memKind == dstMemSpace && _memKind != srcMemSpace);
    }

    return false;
}

// Compute operation that depends only on constants and function inputs.
bool FeasibleMemoryScheduler::isNoInputDepComputeOp(operationIdxType opIdx) {
    const auto& opDeps = _depsInfo.getOpDepsUnordered(opIdx);
    for (const auto& dep : opDeps) {
        // Depends on data op which has no other dependencies
        if (!_isDataOp[dep] || !_depsInfo.getOpDepsUnordered(dep).empty()) {
            return false;
        }
    }

    return true;
}

void FeasibleMemoryScheduler::identifyDataOps() {
    auto opCount = _inDegreeTable.size();
    _isDataOp.resize(opCount);
    for (size_t opIdx = 0; opIdx < opCount; ++opIdx) {
        if (isDataOp(opIdx)) {
            _isDataOp.set(opIdx);
        }
    }
}

bool FeasibleMemoryScheduler::freeMemoryResources(const HeapElement& hElement) {
    auto op = _depsInfo.getExecuteOpAtIndex(hElement.op_);
    // free possible buffers, where this is the last user of the buffer
    bool freeMemoryResources = false;
    const bool trackFreedInputs = _weightsPingPong && hElement.isOriginalOp() && !_isDataOp[hElement.op_];
    if (trackFreedInputs && hElement.cycleEnd_ != _recentlyFreedCycle) {
        _recentlyFreedInputRanges.clear();
        _recentlyFreedCycle = hElement.cycleEnd_;
    }
    for (auto& buffer : _liveRangeInfo.getUsedBuffers(op)) {
        if (_liveRangeInfo.eraseUser(buffer, op) == 0) {
            _log.nest().trace("Mark buffer as dead, '{0}'", buffer);
            if (trackFreedInputs) {
                auto producer = _bufferProducer.find(buffer);
                if (producer != _bufferProducer.end() && _isDataOp[producer->second]) {
                    _recentlyFreedInputRanges.push_back(
                            {_scan.handler().getAddress(buffer), _scan.handler().getSize(buffer)});
                }
            }
            _scan.handler().markAsDead(buffer);
            freeMemoryResources = true;
        }
    }
    if (freeMemoryResources) {
        _log.nest().trace("Free non alive buffers");
        _scan.freeDeadRanges();
    }
    return freeMemoryResources;
}

bool FeasibleMemoryScheduler::unscheduledOpsOnQueue(const QueueType& queueType) {
    for (auto& op : _cycleEndHeap) {
        if (op.queueType_ != queueType) {
            continue;
        }
        // queue type exists in cycle end heap
        return false;
    }
    return true;
}

void FeasibleMemoryScheduler::distributeReadyOps(llvm::ArrayRef<operationIdxType> readyOps) {
    // populate ready lists depending on op type/state
    _log.trace("Distribute new ready ops");
    _log = _log.nest();
    for (auto& readyOpIdx : readyOps) {
        if (_isDataOp[readyOpIdx]) {
            VPUX_THROW_UNLESS(_readyDataOps.find(readyOpIdx) == _readyDataOps.end(),
                              "Operation already in the ready data list '{0}'", readyOpIdx);
            _log.nest().trace("Add to ready data ops '{0}'", readyOpIdx);
            _readyDataOps.insert(readyOpIdx);
            const auto newReadyOps = reduceInDegreeOfAdjacentOperations(readyOpIdx);
            distributeReadyOps(newReadyOps);
        } else {
            const auto queueType = getQueueType(readyOpIdx);
            if (VPUIP::VPUIPDialect::isComputeExecutorKind(queueType.execKind)) {
                VPUX_THROW_UNLESS(_readyComputeOps.find(readyOpIdx) == _readyComputeOps.end(),
                                  "Operation already in ready compute list '{0}'", readyOpIdx);
                _log.nest().trace("Add to ready compute ops '{0}'", readyOpIdx);
                _readyComputeOps.insert(readyOpIdx);
            } else {
                VPUX_THROW_UNLESS(_readyDMAOps.find(readyOpIdx) == _readyDMAOps.end(),
                                  "Operation already in ready compute DMA list '{0}'", readyOpIdx);
                _log.nest().trace("Add to ready DMA ops '{0}'", readyOpIdx);
                _readyDMAOps.insert(readyOpIdx);
            }
        }
    }
    _log = _log.unnest();
}

SmallVector<operationIdxType> FeasibleMemoryScheduler::unlockNewReadyOps(const HeapElement& hElement) {
    if (!hElement.isOriginalOp()) {
        return SmallVector<operationIdxType>{};
    }
    const auto executorType = getExecutorType(hElement.op_);
    if (!VPUIP::VPUIPDialect::isComputeExecutorKind(executorType)) {
        // non compute executor kind consumers unlocked during scheduling
        return SmallVector<operationIdxType>{};
    }
    // propagate through original compute ops, generate new ready ops
    return reduceInDegreeOfAdjacentOperations(hElement.op_);
}

void FeasibleMemoryScheduler::unscheduleAllCompletingOps() {
    // find earliest scheduled queue cycle end
    const auto minScheduledQueueCycle = findMinScheduledQueueCycle();

    // unschedule operations from cycle end heap to target cycle end
    SmallVector<operationIdxType> readyOps = {};
    for (auto& nextOp : llvm::make_early_inc_range(_cycleEndHeap)) {
        if (nextOp.cycleEnd_ > minScheduledQueueCycle) {
            // do not unschedule post target cycle
            break;
        }

        _log.nest(2).trace("Unschedule opIdx '{0}'", nextOp.op_);
        if (freeMemoryResources(nextOp)) {
            // align executors only if memory resources freed
            alignExecutors(nextOp.cycleEnd_);
        }

        // retrieve new ready ops
        const auto newReadyOps = unlockNewReadyOps(nextOp);
        readyOps.insert(readyOps.end(), newReadyOps.begin(), newReadyOps.end());

        // remove op from heap
        _cycleEndHeap.erase(nextOp);
    }

    // distribute ready ops into ready lists
    distributeReadyOps(readyOps);
}

SmallVector<operationIdxType> FeasibleMemoryScheduler::reduceInDegreeOfAdjacentOperations(operationIdxType opIdx) {
    SmallVector<operationIdxType> zeroInDegreeOps;
    // reduce in-degree (number of incoming edges) for consumers of ready data ops
    for (const auto& consumer : _depsInfo.getConsumerOps(opIdx)) {
        if (_inDegreeTable[consumer] < 2) {
            zeroInDegreeOps.push_back(consumer);
            _inDegreeTable.erase(consumer);
        } else {
            VPUX_THROW_UNLESS(_inDegreeTable[consumer] > 0, "Invalid in-degree");
            _inDegreeTable[consumer]--;
        }
    }
    return zeroInDegreeOps;
}

void FeasibleMemoryScheduler::initializeReadyLists() {
    // populate ready lists with operations without dependencies
    SmallVector<operationIdxType> operationsWithNoDependencies;

    for (auto& entry : _inDegreeTable) {
        if (entry.second == 0) {
            operationsWithNoDependencies.push_back(entry.first);
        }
    }

    distributeReadyOps(operationsWithNoDependencies);
}

SmallVector<mlir::Value> FeasibleMemoryScheduler::sortUsedBuffers(mlir::DenseSet<mlir::Value>& operationBuffers) {
    // retrieve size of buffers
    SmallVector<BufferOrder> bufferVector;
    // order buffers based on usage type
    for (auto& val : operationBuffers) {
        auto opSize = _scan.handler().getSize(val);

        size_t outDegree = 0;
        if (_bufferOpIdxMap.find(val) != _bufferOpIdxMap.end()) {
            for (auto& opIdx : _bufferOpIdxMap[val]) {
                outDegree += _outDegreeTable[opIdx];
            }
        } else {
            VPUX_THROW("Couldn't find the buffer '{0}' in output async index map", val.getLoc());
        }

        bufferVector.push_back(BufferOrder(val, opSize, outDegree));
    }
    // sort based on buffer qualities
    llvm::sort(bufferVector.begin(), bufferVector.end(), [](const BufferOrder& val1, const BufferOrder& val2) {
        // second outDegree of the buffer/parentOp
        if (val1.outDegree != val2.outDegree) {
            return val1.outDegree > val2.outDegree;
        }

        // third op size
        if (val1.size != val2.size) {
            return val1.size > val2.size;
        }

        // finally position in IR
        const auto parentOp = val1.buffer.getDefiningOp();
        VPUX_THROW_WHEN(parentOp == nullptr, "Block arguments are not supported");
        return parentOp->isBeforeInBlock(val2.buffer.getDefiningOp());
    });

    // repopulate only with buffers
    SmallVector<mlir::Value> orderedBufs;
    for (auto& buff : bufferVector) {
        orderedBufs.push_back(buff.buffer);
    }
    return orderedBufs;
}

size_t FeasibleMemoryScheduler::scheduleSpilledOpBuffer(operationIdxType opIdx, mlir::Value buffer) {
    // schedule the spilled dependency
    const auto queueAndCycle = getCurrentCycleAndExecutorInstanceMaskForSpill(buffer, EOpType::IMPLICIT_SPILL_READ_OP);
    _log.nest().trace("Scheduling spilled op:'{0}' at cycle {1}", opIdx, queueAndCycle.cycle);
    // also store the buffer spilled
    const auto spilledReadBuffer = buffer;
    VPUX_THROW_WHEN(_readySpilledOps.find(spilledReadBuffer) == _readySpilledOps.end(), "Failed to find spill buffer");
    _readySpilledOps.erase(spilledReadBuffer);
    VPUX_THROW_WHEN(_spillBufferMap.find(opIdx) == _spillBufferMap.end(), "Failed to find spill opIdx");
    if (_spillBufferMap[opIdx].size() > 1) {
        _spillBufferMap[opIdx].erase(spilledReadBuffer);
    } else {
        _spillBufferMap.erase(opIdx);
    }
    // update representation in scan handler
    _scan.handler().removeDynamicSpill(spilledReadBuffer);
    const auto opCycleCost = spilledOperationCycleCost(spilledReadBuffer, vpux::DmaDirectionType::DDR_TO_CMX);
    const auto nextAvailableCycle = queueAndCycle.cycle + opCycleCost;
    // update current cycle directly
    updateCurrentCycleForExecutor(queueAndCycle.queueType, queueAndCycle.execMask, nextAvailableCycle);
    pushToCycleBeginHeap(
            HeapElement(opIdx, queueAndCycle, opCycleCost, EOpType::IMPLICIT_SPILL_READ_OP, spilledReadBuffer));
    return nextAvailableCycle;
}

SmallVector<mlir::Value> FeasibleMemoryScheduler::getNonAliveBuffersUsedByOperation(operationIdxType opIdx) {
    // retrieve all buffers used by the op which are not alive
    auto op = _depsInfo.getExecuteOpAtIndex(opIdx);
    auto usedBuffs = _liveRangeInfo.getUsedBuffers(op);
    SmallVector<mlir::Value> operationBuffers;

    for (auto& buffer : usedBuffs) {
        if (_scan.handler().isAlive(buffer)) {
            continue;
        }
        operationBuffers.push_back(buffer);
    }
    return operationBuffers;
}

mlir::DenseSet<mlir::Value> FeasibleMemoryScheduler::getBuffersToAllocateForOp(operationIdxType opIdx) {
    // retrieve non alive buffers
    auto usedBuffers = getNonAliveBuffersUsedByOperation(opIdx);

    mlir::DenseSet<mlir::Value> buffersToAllocate(usedBuffers.begin(), usedBuffers.end());
    for (const auto& dep : _depsInfo.getOpDepsUnordered(opIdx)) {
        if (_opIdxEndCycleMap.find(dep) != _opIdxEndCycleMap.end()) {
            // op was scheduled
            continue;
        }

        VPUX_THROW_WHEN(_readyDataOps.find(dep) == _readyDataOps.end(),
                        "Failed to get buffers - operation not ready '{0}'", dep);
        auto depBuffers = getBuffersToAllocateForOp(dep);
        buffersToAllocate.insert(depBuffers.begin(), depBuffers.end());
    }

    return buffersToAllocate;
}

size_t FeasibleMemoryScheduler::scheduleDependencies(operationIdxType opIdx) {
    // retrieve operation's buffers that need allocation
    for (auto val : getNonAliveBuffersUsedByOperation(opIdx)) {
        _scan.handler().markAsAlive(val);
        _log.nest().trace("Mark as alive '{0}'", val);
        if (!_scan.handler().isDynamicSpill(val)) {
            continue;
        }
        // special case for spilled reads
        auto bufferProducer = _bufferProducer.find(val);
        VPUX_THROW_WHEN(bufferProducer == _bufferProducer.end(), "Failed to find buffer producer for '{0}'", val);
        scheduleSpilledOpBuffer(bufferProducer->second, val);
    }

    // schedule required dependencies order based on earliest scheduling cycle and IR order
    std::map<size_t, std::set<operationIdxType>> sortedDemandList;
    for (const auto& depIdx : _depsInfo.getOpDepsUnordered(opIdx)) {
        if (_opIdxEndCycleMap.find(depIdx) != _opIdxEndCycleMap.end()) {
            // op was scheduled
            continue;
        }

        VPUX_THROW_WHEN(_readyDataOps.find(depIdx) == _readyDataOps.end(),
                        "Failed to schedule dependencies - operation not ready '{0}'", depIdx);
        const auto cycleBegin = getCurrentCycleAndExecutorInstanceMask(depIdx).cycle;
        sortedDemandList[cycleBegin].insert(depIdx);
    }

    for (auto& entry : sortedDemandList) {
        for (auto& depIdx : entry.second) {
            scheduleOp(depIdx);
            _readyDataOps.erase(depIdx);
        }
    }

    return getEarliestComputeBeginCycle(opIdx);
}

size_t FeasibleMemoryScheduler::scheduleOp(operationIdxType opIdx, EOpType opType) {
    // schedule dependencies
    const auto depEndCycle = scheduleDependencies(opIdx);

    _log.trace("Scheduling op: '{0}'", opIdx);

    // find schedule cycles for op
    const auto queueAndCycle = getCurrentCycleAndExecutorInstanceMask(opIdx, depEndCycle);
    const auto opCycleCost = operationCycleCost(opIdx);
    const auto nextAvailableCycle = queueAndCycle.cycle + opCycleCost;

    // schedule op
    updateCurrentCycleForExecutor(queueAndCycle.queueType, queueAndCycle.execMask, nextAvailableCycle);
    if (_computeRegionsSchedule.loopPrefetchInd.count(opIdx)) {
        opType = EOpType::LOOP_OP;
    }
    pushToCycleBeginHeap(HeapElement(opIdx, queueAndCycle, opCycleCost, opType));

    return nextAvailableCycle;
}

size_t FeasibleMemoryScheduler::getOperationLevel(operationIdxType opIdx, bool isSpilled) const {
    if (!isSpilled) {
        return _opLevelVec[opIdx];
    }
    // original consumer(s) could have been already scheduled
    auto minRemainingConsumerLevel = std::numeric_limits<size_t>::max();
    for (const auto& consumerIdx : _depsInfo.getConsumerOps(opIdx)) {
        if (_opIdxEndCycleMap.find(consumerIdx) != _opIdxEndCycleMap.end()) {
            // consumer scheduled
            continue;
        }
        minRemainingConsumerLevel = std::min(minRemainingConsumerLevel, _opLevelVec[consumerIdx]);
    }
    return minRemainingConsumerLevel;
}

size_t calculateTotalBuffersSize(const mlir::DenseSet<mlir::Value>& buffers,
                                 LinearScan<mlir::Value, LinearScanHandler>& scan) {
    size_t totalSize = 0;
    auto& handler = scan.handler();
    for (const auto& buffer : buffers) {
        totalSize += handler.getSize(buffer);
    }
    return totalSize;
}

// Check if the total size of the buffers fits into the available free CMX memory
bool fitsIntoFreeCMX(LinearScan<mlir::Value, LinearScanHandler>& scan, const mlir::DenseSet<mlir::Value>& buffers,
                     size_t freeCmx) {
    size_t totalSize = calculateTotalBuffersSize(buffers, scan);
    return totalSize <= freeCmx;
}

// Extract local (non-shared) buffers used by an operation
SmallVector<mlir::Value> getLocalUsedBuffers(const OpAllocationInfo& allocInfo, const ValueOrderedSet& sharedBuffers) {
    SmallVector<mlir::Value> usedBuffers;
    for (const auto& buf : allocInfo.inBuffers) {
        if (!sharedBuffers.count(buf)) {
            usedBuffers.push_back(buf);
        }
    }
    for (const auto& buf : allocInfo.outBuffers) {
        if (!sharedBuffers.count(buf)) {
            usedBuffers.push_back(buf);
        }
    }
    return usedBuffers;
}

// Get CMX demand of operation including all its dependencies
size_t FeasibleMemoryScheduler::getOpCmxDemand(operationIdxType opIdx) {
    auto buffers = getBuffersToAllocateForOp(opIdx);
    return calculateTotalBuffersSize(buffers, _scan);
}

/// Get candidate DATA_IN operations that can be prefetched ahead of compute operations.
/// It uses a level-based filtering mechanism to prevent prefetching operations that are
/// too far ahead in the dependency graph
///
/// @param lastScheduledOp The operation index of the last scheduled compute operation.
///                        Used as an upper bound - only operations with indices <= this
///                        value are considered (IR ordering constraint).
///
/// @param lastScheduledLevel The scheduling level of the last scheduled compute operation.
///                           Levels are assigned during initialization based on compute op order.
///                           Each compute op and its dependencies get assigned the same level,
///                           and levels increment for each successive compute op in the IR.
///                           This parameter defines the "current position" in the scheduling.
///
/// @return A map of [operationLevel -> set of operation indices], sorted by level.
///         Operations at lower levels (closer to current scheduling position) are
///         prioritized for prefetching.
///
/// Example:
///       Scheduled Ops: 1      2       3       5       7        10
///                                                           [lastScheduledOp]
///       Schedule Level: 0      0       1       1       2        3
///                                                           [lastScheduledLevel]
/// Prefetch candidates can only be chosen from op id < 10 and level <= 3 + prefetchingLevelLimit
std::map<size_t, std::set<operationIdxType>> FeasibleMemoryScheduler::getPrefetchCandidates(size_t lastScheduledOp,
                                                                                            size_t lastScheduledLevel) {
    // Calculate the current level limit: operations beyond this level are too far ahead
    // to prefetch. The limit prevents potential dynamic spilling caused by too early prefetch
    // _prefetchingLevelLimit defines the prefetching "lookahead window"
    const auto currLevelLimit = lastScheduledLevel + _prefetchingLevelLimit;

    // Collect ready data operations (DMAs) that haven't been scheduled yet
    // Sort them by level - lower levels are prefetched first (closer dependencies)
    std::map<size_t, std::set<operationIdxType>> sortedCandidates;

    // Check normal data operations (non-spilled DMAs)
    for (auto& dataOp : _readyDataOps) {
        // Skip operations belonging to loop regions
        // Loop operations are handled separately by scheduleLoopRegions()
        if (_computeRegionsSchedule.loopRegionInd.count(dataOp)) {
            continue;
        }

        // Respect IR ordering - only prefetch ops that appear before the last scheduled compute op in the IR
        if (dataOp > lastScheduledOp) {
            continue;
        }

        // Check if operation is within the prefetching window
        // Operations beyond currLevelLimit are too far in the future
        const auto opLevel = getOperationLevel(dataOp);
        if (opLevel > currLevelLimit) {
            continue;
        }

        _log.nest().trace("Prefetch candidate: '{0}'", dataOp);
        sortedCandidates[opLevel].insert(dataOp);
    }

    // Also consider spilled buffer read operations as prefetch candidates
    // These are operations whose buffers were previously evicted to DDR and need
    // to be brought back into CMX
    for (auto& spillOp : _readySpilledOps) {
        // Skip loop region operations
        if (_computeRegionsSchedule.loopRegionInd.count(spillOp.second)) {
            continue;
        }

        // Respect IR ordering
        if (spillOp.second > lastScheduledOp) {
            continue;
        }

        // Check level limit
        // For spilled ops, use isSpilled=true to get the minimum level of
        // remaining (unscheduled) consumers
        const auto opLevel = getOperationLevel(spillOp.second, true);
        if (opLevel > currLevelLimit) {
            continue;
        }

        // Skip if the buffer is already alive (already in CMX)
        if (_scan.handler().isAlive(spillOp.first)) {
            continue;
        }

        _log.nest().trace("Prefetch spill candidate: '{0}'", spillOp.second);
        sortedCandidates[opLevel].insert(spillOp.second);
    }

    return sortedCandidates;
}

std::pair<size_t, mlir::DenseSet<mlir::Value>> FeasibleMemoryScheduler::getPrefetchInfo(operationIdxType opIdx) {
    mlir::DenseSet<mlir::Value> operationBuffers;
    size_t scheduleCycle = 0;
    if (_readyDataOps.find(opIdx) != _readyDataOps.end()) {
        operationBuffers = getBuffersToAllocateForOp(opIdx);
        scheduleCycle = getCurrentCycleAndExecutorInstanceMask(opIdx).cycle;
    } else {
        if (_spillBufferMap.find(opIdx) == _spillBufferMap.end()) {
            bool wasScheduledBefore =
                    std::any_of(_cycleBeginHeap.begin(), _cycleBeginHeap.end(), [opIdx](const HeapElement& elem) {
                        return elem.op_ == opIdx;
                    });
            VPUX_THROW_UNLESS(wasScheduledBefore, "Failed to find spill candidate '{0}'", opIdx);
            _log.nest(2).trace("Prefetch '{0}' has been already scheduled", opIdx);
        } else {
            operationBuffers = _spillBufferMap[opIdx];
            for (auto& val : operationBuffers) {
                const auto queueAndCycle =
                        getCurrentCycleAndExecutorInstanceMaskForSpill(val, EOpType::IMPLICIT_SPILL_READ_OP);
                scheduleCycle = std::max(scheduleCycle, queueAndCycle.cycle);
            }
        }
    }
    return {scheduleCycle, operationBuffers};
}

/// Execute prefetching for a single operation by scheduling it ahead of its consumer.
/// @param opIdx Operation index to prefetch
/// @return Number of operations scheduled (1 for normal ops, N for spilled ops with multiple buffers)
size_t FeasibleMemoryScheduler::executePrefetch(operationIdxType opIdx) {
    if (_readyDataOps.find(opIdx) != _readyDataOps.end()) {
        // Normal data operation (e.g., DMA from DDR to CMX)
        _log.nest().trace("Scheduling prefetch op: '{0}'", opIdx);
        scheduleOp(opIdx, EOpType::ORIGINAL_PREFETCHED_OP);
        _readyDataOps.erase(opIdx);
        return 1UL;
    } else {
        // Spilled buffer read operation (buffer was evicted to DDR, bring it back)
        auto spilledBuffers = _spillBufferMap[opIdx];
        auto spilledBuffersVec = sortUsedBuffers(spilledBuffers);
        for (auto& val : spilledBuffersVec) {
            _log.nest().trace("Scheduling spill prefetch op: '{0}'", opIdx);
            // mark the spilled buffer as alive in case other operation
            // that can be scheduled as part of this prefetching iteration also depends on it
            _scan.handler().markAsAlive(val);
            _log.nest().trace("Mark as alive '{0}'", val);
            scheduleSpilledOpBuffer(opIdx, val);
        }
        // Return number of spill-read DMAs scheduled
        return spilledBuffersVec.size();
    }
}

void FeasibleMemoryScheduler::prefetchOps(ArrayRef<std::pair<operationIdxType, size_t>> scheduledOps,
                                          mlir::DenseSet<mlir::Value>& buffersToAllocate,
                                          bool checkMemoryFragmentation) {
    // consider barrier limitations
    std::set<operationIdxType> aliveOperations;
    for (auto& aliveBuffer : _scan.handler().getAliveValues()) {
        const auto aliveOpIdx = _bufferProducer[aliveBuffer];
        if (!_isDataOp[aliveOpIdx]) {
            continue;
        }
        aliveOperations.insert(aliveOpIdx);
    }

    // TODO: E93149 update barrier usage
    auto aliveOperationCount = aliveOperations.size();
    size_t barrierLimit = checked_cast<size_t>(_barrierPerCluster * _nceClusterCount) - scheduledOps.size();

    if (barrierLimit <= aliveOperationCount) {
        _log.nest().trace("Can not prefetch: alive ops '{0}' >= barrier limit '{1}'", aliveOperationCount,
                          barrierLimit);
        return;
    }

    // use IR order for prefetching
    size_t lastScheduledOp = 0;
    size_t lastScheduledCycle = 0;
    size_t lastScheduledLevel = 0;
    for (auto& scheduledOp : scheduledOps) {
        const auto executorType = getExecutorType(scheduledOp.first);
        if (executorType == config::ExecutorKind::DMA_NN) {
            continue;
        }
        lastScheduledOp = std::max(lastScheduledOp, scheduledOp.first);
        lastScheduledLevel = std::max(lastScheduledLevel, _opLevelVec[scheduledOp.first]);
        if (operationCycleCost(scheduledOp.first) <= 1) {
            // avoid comparing invalid cycles
            continue;
        }
        lastScheduledCycle = std::max(lastScheduledCycle, scheduledOp.second);
    }

    auto sortedCandidates = getPrefetchCandidates(lastScheduledOp, lastScheduledLevel);

    // try to allocate and schedule prefetch ops
    for (auto& entry : sortedCandidates) {
        for (const auto& opIdx : entry.second) {
            // get info about prefetch
            auto [scheduleCycle, operationBuffers] = getPrefetchInfo(opIdx);

            if (operationBuffers.empty()) {
                _log.nest(2).trace("No buffers to allocate for: '{0}'", opIdx);
                continue;
            }

            // skip prefetch candidates too far ahead that would finish after the next compute op
            if (lastScheduledCycle != 0 && lastScheduledLevel + 1 < _opLevelVec[opIdx] &&
                scheduleCycle >= lastScheduledCycle) {
                _log.nest(2).trace("Would be scheduled after compute: '{0}'", opIdx);
                return;
            }

            operationBuffers.insert(buffersToAllocate.begin(), buffersToAllocate.end());
            if (!canAllocBuffers(operationBuffers)) {
                _log.nest(2).trace("Can not fit: '{0}'", opIdx);

                if (checkMemoryFragmentation) {
                    // save the failed prefetch buffer set for later allocation
                    // will try to resolve the fragment by actively spilling
                    if (fitsIntoFreeCMX(_scan, operationBuffers, _scan.totalFreeSize())) {
                        _log.nest(2).trace("Prefetch fails due to memory fragmentation");
                        _prefetchFailedDueToFragmentation = true;
                        ++_prefetchFragmentationFailureCount;
                        _fragmentedBuffers = std::move(operationBuffers);
                    }
                }

                return;
            }

            // need to allocate more buffers
            buffersToAllocate = std::move(operationBuffers);

            // schedule prefetch op
            aliveOperationCount += executePrefetch(opIdx);

            // consider barrier limitations
            if (barrierLimit <= aliveOperationCount) {
                _log.nest().trace("End prefetch: alive ops '{0}' >= barrier limit '{1}'", aliveOperationCount,
                                  barrierLimit);
                return;
            }
        }
    }
}

void FeasibleMemoryScheduler::resetScheduleComputeOpsDeltas() {
    _prefetchFailedDueToFragmentation = false;
    _originalBufferProducersFromScheduleComputeOps.clear();
    _newBufferProducersFromScheduleComputeOps.clear();
    _originalOpIdxEndCycleMapFromScheduleComputeOps.clear();
    _newOpsFromScheduleComputeOps.clear();
    _originalBufferLastCycleUseFromScheduleComputeOps.clear();
    _newBufferLastCycleUsesFromScheduleComputeOps.clear();
}

std::vector<size_t> FeasibleMemoryScheduler::getReadyLoopOps() {
    // Keep the compute op order
    // Record the first unscheduled operation in each compute queue
    // This is used to preserve IR ordering: loop operations should not be scheduled
    // before non-loop operations that appear earlier in the IR for the same queue.
    //
    // Why this matters:
    // - _computeOpOrder maintains operations in their original IR order per queue
    // - If a loop contains NCE op at index 100, but there's a non-loop NCE op at index 50
    //   that hasn't been scheduled yet, we must schedule the non-loop op first
    // - This prevents reordering that could violate dependencies or compiler assumptions
    std::map<FeasibleMemoryScheduler::QueueType, operationIdxType> nonLoopNextIdx;
    for (auto& queue : _computeOpOrder) {
        auto firstOpInQueue = queue.second.begin();
        if (firstOpInQueue == queue.second.end()) {
            continue;
        }
        nonLoopNextIdx[queue.first] = *firstOpInQueue;
    }

    // ensure nonLoop data out/compute ops scheduled
    const auto& aliveVals = _scan.handler().getAliveValues();
    for (const auto& opIdx : _readyDMAOps) {
        // Skip operations belonging to loop region itself
        if (_computeRegionsSchedule.loopRegionInd.count(opIdx)) {
            continue;
        }
        auto op = _depsInfo.getExecuteOpAtIndex(opIdx);
        for (auto& buffer : _liveRangeInfo.getUsedBuffers(op)) {
            if (aliveVals.count(buffer)) {
                return {};
            }
        }
    }

    std::vector<size_t> readyLoopOps;
    for (size_t idx = 0; idx < _loopRegions.size(); idx++) {
        const auto& computeRegion = _loopRegions[idx];
        if (computeRegion.getLoopType() == LoopType::None) {
            continue;
        }
        if (_scheduledLoopRegionInd.count(idx)) {
            continue;
        }
        if (_computeRegionsSchedule.scheduleResults.count(idx) == 0) {
            continue;
        }

        _log.trace("Loop region {0}", idx);

        bool loopRegionReady = true;
        for (auto& opIdx : computeRegion.dependencies) {
            if (_opIdxEndCycleMap.count(opIdx) || _readyDataOps.count(opIdx)) {
                continue;
            }
            _log.nest().trace("Global dep not ready {0}", opIdx);
            loopRegionReady = false;
            break;
        }

        // Collect all 1st loop operation indices
        mlir::DenseSet<size_t> loopOps;
        for (const auto& opInfo : computeRegion.schedulingLoop->loopBodies[0]) {
            loopOps.insert(opInfo.opIdx);
        }

        // Check deps for 1st loop
        for (const auto& opInfo : computeRegion.schedulingLoop->loopBodies[0]) {
            // some deps can be added for compute op ordering
            for (const auto& depIdx : _depsInfo.getOpDepsUnordered(opInfo.opIdx)) {
                if (loopOps.count(depIdx) || _opIdxEndCycleMap.count(depIdx) || _readyDataOps.count(depIdx)) {
                    continue;
                }
                _log.nest().trace("Not ready {0} for {1}", depIdx, opInfo.opIdx);
                loopRegionReady = false;
                break;
            }
            if (opInfo.allocationType == AllocationType::COMPUTE) {
                const auto queueType = getQueueType(opInfo.opIdx);
                if (nonLoopNextIdx.count(queueType) && nonLoopNextIdx[queueType] < opInfo.opIdx) {
                    loopRegionReady = false;
                }
            }
            if (!loopRegionReady) {
                break;
            }
        }

        if (!loopRegionReady) {
            break;
        }
        readyLoopOps.push_back(idx);
    }
    return readyLoopOps;
}

/// Removes all completed operations from the cycle-end heap whose cycleEnd <= @p targetUnscheduleCycle,
/// freeing their CMX memory, and advances every executor pipeline to at least @p targetUnscheduleCycle.
///
/// Unlike @c unscheduleAllCompletingOps, this function does not unlock new ready operations
/// and does not propagate dependency reductions. The caller is responsible for managing
/// ready-list updates when needed.
///
/// @param targetUnscheduleCycle  Upper cycle bound (inclusive) for operations to remove.
void FeasibleMemoryScheduler::unscheduleOpsToCycle(size_t targetUnscheduleCycle) {
    for (auto& nextOp : llvm::make_early_inc_range(_cycleEndHeap)) {
        if (nextOp.cycleEnd_ > targetUnscheduleCycle) {
            break;
        }
        _log.nest(2).trace("Loop unschedule opIdx '{0}'", nextOp.op_);
        if (freeMemoryResources(nextOp)) {
            alignExecutors(nextOp.cycleEnd_);
        }
        _cycleEndHeap.erase(nextOp);
    }

    _log.nest().trace("Unschedule ops and align cycles to {0}", targetUnscheduleCycle);
    for (auto& [queue, instances] : _executorPipelines) {
        for (auto& instance : instances) {
            instance = std::max(instance, targetUnscheduleCycle);
        }
    }
}

/// Unschedules all operations that complete no later than the latest user of any buffer in
/// @p targetBuffers.
///
/// Does nothing if none of the scheduled operations reference the given buffers.
/// Does not unlock ready operations — the caller must handle dependency propagation.
///
/// @param targetBuffers  Buffers whose last scheduled users determine the unschedule boundary.
void FeasibleMemoryScheduler::unscheduleOpsUsingBuffers(const SmallVector<mlir::Value>& targetBuffers) {
    size_t targetCycle = 0;
    for (const auto& op : _cycleEndHeap) {
        const auto execOp = _depsInfo.getExecuteOpAtIndex(op.op_);
        if (llvm::any_of(targetBuffers, [&](mlir::Value buf) {
                return _liveRangeInfo.isBufferUsedByOp(buf, execOp);
            })) {
            targetCycle = std::max(targetCycle, op.cycleEnd_);
        }
    }
    if (targetCycle == 0) {
        return;
    }
    unscheduleOpsToCycle(targetCycle);
}

/// Flushes both scheduler heaps: first moves pending operations from the cycle-begin heap
/// to the cycle-end heap, then removes every operation from the cycle-end heap, freeing
/// CMX memory and collecting newly unlocked ready operations into @p readyOps.
///
/// The caller must pass the accumulated @p readyOps to @c distributeReadyOps to populate
/// the ready lists.
///
/// @param readyOps  Output vector; newly ready operation indices are appended (not cleared).
void FeasibleMemoryScheduler::drainAndCollectReadyOps(SmallVector<operationIdxType>& readyOps) {
    moveFromCycleBeginToCycleEndHeap();
    for (auto& nextOp : llvm::make_early_inc_range(_cycleEndHeap)) {
        _log.nest(2).trace("Pre-loop unschedule opIdx '{0}'", nextOp.op_);
        if (freeMemoryResources(nextOp)) {
            alignExecutors(nextOp.cycleEnd_);
        }

        const auto newReadyOps = unlockNewReadyOps(nextOp);
        readyOps.insert(readyOps.end(), newReadyOps.begin(), newReadyOps.end());

        _cycleEndHeap.erase(nextOp);
    }
}

std::tuple<size_t, size_t, size_t> FeasibleMemoryScheduler::getScheduledInfo(const ComputeRegion& computeRegion,
                                                                             size_t loopIdx) const {
    size_t lastScheduledOp = 0;
    size_t lastScheduledLevel = 0;
    size_t lastScheduledCycle = 0;
    for (const auto& allocInfo : computeRegion.schedulingLoop->loopBodies[loopIdx]) {
        lastScheduledOp = std::max(lastScheduledOp, allocInfo.opIdx);
        lastScheduledLevel = std::max(lastScheduledLevel, _opLevelVec[allocInfo.opIdx]);
        auto findPtr = _opIdxEndCycleMap.find(allocInfo.opIdx);
        VPUX_THROW_WHEN(findPtr == _opIdxEndCycleMap.end(), "Failed to find scheduled op '{0}'", allocInfo.opIdx);
        lastScheduledCycle = std::max(lastScheduledCycle, findPtr->second);
    }
    return std::make_tuple(lastScheduledOp, lastScheduledLevel, lastScheduledCycle);
}

mlir::DenseSet<mlir::Value> FeasibleMemoryScheduler::loopPrefetch(const ComputeRegion& computeRegion, size_t loopIdx) {
    auto [lastScheduledOp, lastScheduledLevel, lastScheduledCycle] = getScheduledInfo(computeRegion, loopIdx);
    _log.nest(3).trace("lastScheduledOp {0} lastScheduledLevel {1} lastScheduledCycle {2}", lastScheduledOp,
                       lastScheduledLevel, lastScheduledCycle);
    auto sortedCandidates = getPrefetchCandidates(lastScheduledOp, lastScheduledLevel);

    mlir::DenseSet<mlir::Value> buffersToPrefetch;
    for (auto& entry : sortedCandidates) {
        for (const auto& opIdx : entry.second) {
            // get info about prefetch
            auto [scheduleCycle, operationBuffers] = getPrefetchInfo(opIdx);

            if (operationBuffers.empty()) {
                _log.nest(2).trace("No buffers to allocate for: '{0}'", opIdx);
                continue;
            }

            // Skip prefetch candidates too far ahead that would finish after the next compute op
            if (lastScheduledCycle != 0 && lastScheduledLevel + 1 < _opLevelVec[opIdx] &&
                scheduleCycle >= lastScheduledCycle) {
                _log.nest(2).trace("Would be scheduled after compute: '{0}'", opIdx);
                return buffersToPrefetch;
            }

            operationBuffers.insert(buffersToPrefetch.begin(), buffersToPrefetch.end());
            if (!canAllocBuffers(operationBuffers)) {
                _log.nest(2).trace("Can not fit: '{0}'", opIdx);
                return buffersToPrefetch;
            }

            // need to allocate more buffers
            buffersToPrefetch = std::move(operationBuffers);

            // schedule prefetch op
            executePrefetch(opIdx);
        }
    }

    return buffersToPrefetch;
}

size_t FeasibleMemoryScheduler::applyIterationSchedule(const IterationSchedule& iterSchedule,
                                                       vpux::AddressType reserveOffset, size_t loopCycleEnd) {
    for (const auto& entry : iterSchedule) {
        const auto& allocInfo = entry.allocInfo;
        const auto& deallocations = entry.deallocations;
        const auto& allocations = entry.allocations;
        const auto& opIdx = allocInfo.opIdx;
        // perform necessary deallocations
        moveFromCycleBeginToCycleEndHeap();
        unscheduleOpsUsingBuffers(deallocations);
        auto aliveValues = _scan.handler().getAliveValues();
        for (const auto& buffer : deallocations) {
            if (!aliveValues.count(buffer)) {
                continue;
            }

            // Buffer has no remaining consumers — free directly without spill-write DMA
            if (!_liveRangeInfo.hasRemainingUsers(buffer)) {
                _log.nest(2).trace("No remaining users for buffer, free without spill");
                _scan.handler().markAsDead(buffer);
                _scan.freeDeadRanges();
                aliveValues.erase(buffer);
                continue;
            }

            // memory will be re-used, need to spill for all future uses
            auto it = _bufferProducer.find(buffer);
            VPUX_THROW_WHEN(it == _bufferProducer.end(), "Buffer not scheduled yet, invalid eviction candidate");
            auto executeOpIdx = it->second;
            // in special case of multiple output buffers store output idx
            auto outputIdx = getOpBufferOutputIdx(executeOpIdx, buffer);
            auto evictionCandidate = EvictionCandidate(0UL, 0UL, 1, executeOpIdx, outputIdx, buffer);

            _log.nest(2).trace("performEvictionAndScheduling '{0}'", executeOpIdx);
            // ensure prefetch functional for next loop iteration, do not align executors here
            auto cycleAfterSpill = performEvictionAndScheduling(evictionCandidate, false);
            moveFromCycleBeginToCycleEndHeap();
            unscheduleOpsToCycle(cycleAfterSpill);
            _evictionCandidatesCache.clear();
            aliveValues.erase(buffer);
        }

        // perform necessary allocations
        for (const auto& [buffer, bufferOffset] : allocations) {
            if (aliveValues.count(buffer)) {
                continue;
            }

            const auto bufferAddress = reserveOffset + bufferOffset;
            _scan.handler().markAsAlive(buffer);
            _scan.handler().setAddress(buffer, bufferAddress);
            _log.nest(2).trace("Try to allocate buffer '{0}' at address {1}", buffer, bufferAddress);
            VPUX_THROW_UNLESS(_scan.allocDefinedRange(buffer), "Failed to allocate defined range at {0}",
                              bufferAddress);

            if (_scan.handler().isDynamicSpill(buffer)) {
                auto bufferProducer = _bufferProducer.find(buffer);
                VPUX_THROW_WHEN(bufferProducer == _bufferProducer.end(), "Failed to find buffer producer for '{0}'",
                                buffer);
                _log.nest(3).trace("Need to read spilled buffer of op {0}", bufferProducer->second);
                const auto nextAvailableCycle = scheduleSpilledOpBuffer(bufferProducer->second, buffer);
                loopCycleEnd = std::max(loopCycleEnd, nextAvailableCycle);
            }
        }

        if (_opIdxEndCycleMap.count(opIdx) == 0) {
            if (!_readyDataOps.count(opIdx)) {
                auto newReadyOps = reduceInDegreeOfAdjacentOperations(opIdx);
                distributeReadyOps(newReadyOps);
            }

            // schedule op
            const auto nextAvailableCycle = scheduleOp(opIdx, EOpType::LOOP_OP);
            loopCycleEnd = std::max(loopCycleEnd, nextAvailableCycle);

            // scheduleDependencies (called by scheduleOp) may mark spilled buffers as alive
            // without setting their address. Allocate any alive-but-unallocated buffers so
            // subsequent SPILL_READ processing can retrieve their address.
            mlir::DenseSet<mlir::Value> spilledUnallocated;
            for (auto& val : _scan.handler().getAliveValues()) {
                if (!_scan.handler().isAllocated(val)) {
                    spilledUnallocated.insert(val);
                }
            }
            if (!spilledUnallocated.empty()) {
                sortAndAllocateBuffers(spilledUnallocated);
            }

            // remove from ready ops
            if (_readyDataOps.count(opIdx)) {
                _readyDataOps.erase(opIdx);
            } else if (_readyComputeOps.count(opIdx)) {
                _readyComputeOps.erase(opIdx);
            } else if (_readyDMAOps.count(opIdx)) {
                _readyDMAOps.erase(opIdx);
            } else {
                for (auto dep : _depsInfo.getOpDepsUnordered(opIdx)) {
                    _log.nest().trace("Dep {0}", dep);
                }
                VPUX_THROW("Loop op not ready {0}", opIdx);
            }
        }
    }
    moveFromCycleBeginToCycleEndHeap();
    return loopCycleEnd;
}

std::optional<vpux::AddressType> FeasibleMemoryScheduler::prepareLoopRegion(const ComputeRegion& computeRegion,
                                                                            const LoopScheduleResult& scheduleResult) {
    // 1. Get all "shared" buffers that need allocation before loop execution
    mlir::DenseSet<mlir::Value> buffersToAllocate;
    for (const auto& shared : scheduleResult.sharedExternalBuffers) {
        if (_scan.handler().isAlive(shared)) {
            continue;
        }

        // In case some loop op was already prefetched and executed before loop, its buffer may no longer
        // be needed. Before allocating such buffer check if it has any remaining users
        if (!_liveRangeInfo.hasRemainingUsers(shared)) {
            _log.nest().trace("Shared buffer '{0}' has no remaining users, skip allocation", shared);
            continue;
        }

        buffersToAllocate.insert(shared);
    }

    // 2. Schedule and allocate loop dependencies that produce non-shared buffers
    //    (e.g. DATA_IN DMAs whose PC candidate was downgraded to TEMPORARY by
    //    the loop allocator). Their CMX outputs must be live and placed before
    //    we validate the shared + reserved-zone fit; dependencies feeding
    //    sharedExternalBuffers are deferred to step 4 so their outputs can
    //    land in the reserved zone.
    for (auto& opIdx : computeRegion.dependencies) {
        if (_opIdxEndCycleMap.count(opIdx)) {
            continue;
        }
        auto depNonAliveBuffers = getNonAliveBuffersUsedByOperation(opIdx);
        if (depNonAliveBuffers.empty()) {
            continue;
        }
        const auto feedsSharedBuffer = llvm::any_of(depNonAliveBuffers, [&](mlir::Value buf) {
            return scheduleResult.sharedExternalBuffers.count(buf) != 0;
        });
        if (feedsSharedBuffer) {
            // Dependencies feeding sharedExternalBuffers are deferred to step 4.
            // Their additional non-alive buffers, such as spilled inputs,
            // must remain in buffersToAllocate to receive an address in step 6.
            buffersToAllocate.insert(depNonAliveBuffers.begin(), depNonAliveBuffers.end());
            continue;
        }
        mlir::DenseSet<mlir::Value> depBuffersToAllocate(depNonAliveBuffers.begin(), depNonAliveBuffers.end());
        if (!canAllocBuffers(depBuffersToAllocate)) {
            _log.nest().trace("Non-shared dependency {0} does not fit, abort loop preparation", opIdx);
            return std::nullopt;
        }
        _log.nest().trace("Schedule non-shared dependency {0}", opIdx);
        scheduleOp(opIdx);
        if (_readyDataOps.count(opIdx)) {
            _readyDataOps.erase(opIdx);
        }
        sortAndAllocateBuffers(depBuffersToAllocate);
    }

    // 3. Try to fit shared + loop demand
    _log.nest().trace("totalFreeSize {0}", _scan.totalFreeSize());
    _log.nest().trace("maxFreeSize {0}", _scan.maxFreeSize());
    _log.nest().trace("Need to allocate reserve {0} with alignment {1}", scheduleResult.reservedSize,
                      scheduleResult.baseAlignment);
    for (auto& buf : buffersToAllocate) {
        _log.nest(2).trace("Shared buffer size '{0}'", _scan.handler().getSize(buf));
    }
    if (!canAllocBuffersWithReservedSize(buffersToAllocate, scheduleResult.reservedSize,
                                         scheduleResult.baseAlignment)) {
        _log.nest().trace("Failed to allocate");
        return std::nullopt;
    }

    // Deallocate spilled buffers in the heap before scheduling the remaining loop-entry dependencies.
    SmallVector<operationIdxType> readyOps;
    drainAndCollectReadyOps(readyOps);

    // 4. Schedule remaining pre-loop dependencies (those feeding shared buffers)
    for (auto& opIdx : computeRegion.dependencies) {
        if (_opIdxEndCycleMap.count(opIdx)) {
            _log.nest(2).trace("Already scheduled dependency {0}", opIdx);
            continue;
        }

        _log.nest().trace("Schedule dependency {0}", opIdx);
        scheduleOp(opIdx);
        if (_readyDataOps.count(opIdx)) {
            _readyDataOps.erase(opIdx);
        }
    }

    // 5. Schedule spills
    // Use ordered set to guarantee deterministic insertion of spill ops
    for (const auto& val : vpux::ValueOrderedSet{buffersToAllocate.begin(), buffersToAllocate.end()}) {
        if (_scan.handler().isAlive(val)) {
            continue;
        }

        _scan.handler().markAsAlive(val);
        _log.nest().trace("Mark loop shared buffer as alive '{0}'", val);
        if (!_scan.handler().isDynamicSpill(val)) {
            continue;
        }
        // special case for spilled reads
        auto bufferProducer = _bufferProducer.find(val);
        VPUX_THROW_WHEN(bufferProducer == _bufferProducer.end(), "Failed to find buffer producer for '{0}'", val);
        _log.nest(2).trace("scheduleSpilledOpBuffer {0}", bufferProducer->second);
        scheduleSpilledOpBuffer(bufferProducer->second, val);
    }

    // 6. Allocate memory
    const auto reserveOffset = sortAndAllocateBuffersWithReservedSize(buffersToAllocate, scheduleResult.reservedSize,
                                                                      scheduleResult.baseAlignment);
    _log.nest(2).trace("reserveOffset '{0}'", reserveOffset);

    // 7. Drain remaining heap after dependency scheduling
    drainAndCollectReadyOps(readyOps);
    distributeReadyOps(readyOps);

    return reserveOffset;
}

void FeasibleMemoryScheduler::applyLoopSchedule(const ComputeRegion& computeRegion,
                                                const LoopScheduleResult& scheduleResult,
                                                vpux::AddressType reserveOffset) {
    // get FIFO states to determine initial cycle end
    auto maxFifoCycle = std::numeric_limits<size_t>::min();
    for (auto& [queue, instances] : _executorPipelines) {
        for (auto& instance : instances) {
            maxFifoCycle = std::max(maxFifoCycle, instance);
        }
    }
    const auto loopMaxCycleEnd = maxFifoCycle;

    // apply all predefined loop iterations
    mlir::DenseMap<size_t, size_t> loopCycleEnd;
    const auto& explicitSchedule = scheduleResult.schedule;
    for (const auto& loopIteration : irange(explicitSchedule.size())) {
        _log.nest().trace("Schedule loop iteration {0}", loopIteration);
        const auto& iterationSchedule = explicitSchedule[loopIteration];

        // Hoisted VF steps already contain cross-iteration work; unhoisted
        // pipelining uses the ordinary ping-pong overlap.
        const size_t overlapWindow =
                (computeRegion.getLoopType() == LoopType::VF) ? (scheduleResult.enableIterationOverlap ? 1 : 0) : 1;

        if (loopIteration > overlapWindow) {
            const auto previousIterationCycleEnd = loopCycleEnd[loopIteration - overlapWindow - 1];
            unscheduleOpsToCycle(previousIterationCycleEnd);
        }

        loopCycleEnd[loopIteration] = applyIterationSchedule(iterationSchedule, reserveOffset, loopMaxCycleEnd);
    }

    // prefetch operations for the last two loop iterations
    // Loops with fewer than two iterations have nothing to prefetch for beyond the single iteration
    const auto firstPrefetchIteration = explicitSchedule.size() > 2 ? explicitSchedule.size() - 2 : 0;
    for (const auto& loopIteration : irange(firstPrefetchIteration, explicitSchedule.size())) {
        _log.nest(2).trace("Try to prefetch for loop {0}", loopIteration);
        auto buffersToPrefetch = loopPrefetch(computeRegion, loopIteration);
        // allocate prefetch ops
        sortAndAllocateBuffers(buffersToPrefetch);
        // unschedule last two iterations
        unscheduleOpsToCycle(loopCycleEnd[loopIteration]);
    }
}

bool FeasibleMemoryScheduler::scheduleLoopRegions() {
    bool scheduledLoop = false;

    const auto readyLoopOps = getReadyLoopOps();
    for (const auto ready : readyLoopOps) {
        _log.trace("Ready loop idx {0}", ready);
        const auto& computeRegion = _loopRegions[ready];
        const auto& scheduleResult = _computeRegionsSchedule.scheduleResults.at(ready);

        const auto reserveOffset = prepareLoopRegion(computeRegion, scheduleResult);
        if (!reserveOffset) {
            return false;
        }

        _log.nest().trace("Schedule loop idx {0}", ready);
        applyLoopSchedule(computeRegion, scheduleResult, *reserveOffset);

        _scheduledLoopRegionInd.insert(ready);
        scheduledLoop = true;
    }

    if (scheduledLoop) {
        scheduleLoopRegions();
    }

    return scheduledLoop;
}

void FeasibleMemoryScheduler::scheduleComputeOps() {
    // preserve order of compute ops
    std::map<FeasibleMemoryScheduler::QueueType, operationIdxType> loopNextIdx;
    for (size_t idx = 0; idx < _loopRegions.size(); idx++) {
        const auto& computeRegion = _loopRegions[idx];
        if (computeRegion.getLoopType() == LoopType::None) {
            continue;
        }
        if (_scheduledLoopRegionInd.count(idx)) {
            continue;
        }
        if (_computeRegionsSchedule.scheduleResults.count(idx) == 0) {
            _log.trace("Loop region {0} has no predefined schedule, skipping", idx);
            continue;
        }

        _log.trace("Loop region {0}", idx);

        // Global deps should be scheduled before the first loop iteration
        const auto lastGlobalDep = llvm::max_element(computeRegion.dependencies);
        const auto insertionPoint = lastGlobalDep == computeRegion.dependencies.end() ? 0 : *lastGlobalDep;

        // Check deps for 1st loop
        for (const auto& opInfo : computeRegion.schedulingLoop->loopBodies[0]) {
            // For each queue, loopNextIdx is the maximum index of all first-iteration compute ops
            // and insertionPoint (the latest global dependency index, or zero if none).
            // Accumulate every compute op on every queue: compute-ordering dependencies may require
            // non-loop ops between the first and last loop compute ops to run before loop entry.
            // Including insertionPoint also allows global dependencies to run before loop entry.
            // Non-loop compute ops beyond this per-queue boundary are deferred until after the loop.
            if (opInfo.allocationType == AllocationType::COMPUTE) {
                const auto queueType = getQueueType(opInfo.opIdx);
                loopNextIdx[queueType] = std::max({loopNextIdx[queueType], opInfo.opIdx, insertionPoint});
            }
        }
        break;
    }

    SmallVector<std::pair<operationIdxType, size_t>> scheduledOps;
    mlir::DenseSet<mlir::Value> buffersToAllocate;
    SmallVector<operationIdxType> computeOpIdxToSchedule;

    // Ops with dependencies on other compute ops
    SmallVector<std::pair<operationIdxType, FeasibleMemoryScheduler::QueueType>> computeOps;
    // Ops which depend on constants or function inputs have lower priority
    SmallVector<std::pair<operationIdxType, FeasibleMemoryScheduler::QueueType>> noInputDepComputeOps;

    // Prepare status and snapshots for active spilling and fragmentation optimization

    ScheduleStateSnapshot snap(*this, _activelySpillForPrefetching);
    resetScheduleComputeOpsDeltas();

    // find compute ops to schedule
    for (auto& queue : _computeOpOrder) {
        auto firstOpInQueue = queue.second.begin();
        if (firstOpInQueue == queue.second.end()) {
            // no ops on queue left
            continue;
        }
        _log.trace("Next compute op: '{0}'", *firstOpInQueue);
        if (_readyComputeOps.find(*firstOpInQueue) == _readyComputeOps.end()) {
            // operation not ready
            _log.nest().trace("Not ready {0}", *firstOpInQueue);
            continue;
        }
        if (!unscheduledOpsOnQueue(queue.first)) {
            // need to unschedule ops on queue before scheduling
            _log.nest().trace("Not unscheduled {0}", *firstOpInQueue);
            continue;
        }
        if (loopNextIdx.count(queue.first) && loopNextIdx[queue.first] < *firstOpInQueue) {
            // loop will be scheduled before
            _log.nest().trace("Loop before {0}", *firstOpInQueue);
            continue;
        }

        if (isNoInputDepComputeOp(*firstOpInQueue)) {
            _log.trace("Compute op '{0}' depends only on constants so added to lower prio queue", *firstOpInQueue);
            noInputDepComputeOps.push_back({*firstOpInQueue, queue.first});
        } else {
            // Store compute ops with dependencies to higher prio queue
            computeOps.push_back({*firstOpInQueue, queue.first});
        }
    }

    SmallVector<std::pair<operationIdxType, FeasibleMemoryScheduler::QueueType>> computeOpsToErase;

    // Check if compute ops satisfy buffer allocation constraints and select them for scheduling
    auto selectOpsToSchedule = [&](SmallVector<std::pair<operationIdxType, FeasibleMemoryScheduler::QueueType>>& ops) {
        for (auto opIter = ops.begin(); opIter != ops.end();) {
            auto operationBuffers = getBuffersToAllocateForOp(opIter->first);
            operationBuffers.insert(buffersToAllocate.begin(), buffersToAllocate.end());
            _log.trace("Try to schedule compute op: '{0}'", opIter->first);
            if (!canAllocBuffers(operationBuffers)) {
                // operation does not fit in memory
                _log.nest().trace("Operation does not fit in memory: '{0}'", opIter->first);
                opIter++;
                continue;
            }

            // op will be scheduled
            buffersToAllocate = std::move(operationBuffers);
            computeOpIdxToSchedule.push_back(opIter->first);
            _log.trace("Compute op to schedule: '{0}'", opIter->first);
            computeOpsToErase.push_back(*opIter);
            opIter = ops.erase(opIter);
        }
    };

    selectOpsToSchedule(computeOps);
    if (computeOps.empty()) {
        const auto readyLoopOps = getReadyLoopOps();
        if (readyLoopOps.empty()) {
            // Schedule noInputDepComputeOps as close as possible to its consumers.
            // Do not schedule them if there are other ready ops which do not fit into CMX yet.
            selectOpsToSchedule(noInputDepComputeOps);
        }
    }

    // schedule compute ops
    for (auto& computeOpIdx : computeOpIdxToSchedule) {
        _log.trace("Scheduling compute op: '{0}'", computeOpIdx);

        auto opCycleEnd = scheduleOp(computeOpIdx);
        _readyComputeOps.erase(computeOpIdx);
        scheduledOps.push_back(std::make_pair(computeOpIdx, opCycleEnd));
    }

    // Return true if an alive buffer can be found to spill to support prefetching
    // and set _evictionCandidateToSupportPrefetch
    auto foundProperSpillCandidateToSupportPrefetch = [&]() {
        auto aliveBuffers = snap.scan.handler().getAliveValues();
        if (aliveBuffers.empty()) {
            return false;
        }

        // `originalBufferProducer` is the stage before running the current `scheduleComputeOps`.
        // So the changes in `_bufferProducer` is reverted.
        // And eviction candidate need to be selected in the alive buffers before the current scheduling
        // because the current scheduling will be redone with the eviction
        auto originalBufferProducer = _bufferProducer;
        for (auto& val : _originalBufferProducersFromScheduleComputeOps) {
            originalBufferProducer[val.first] = val.second;
        }

        for (auto& val : _newBufferProducersFromScheduleComputeOps) {
            originalBufferProducer.erase(val);
        }

        _evictionCandidateToSupportPrefetch =
                chooseCandidateForEvictionToSupportPrefetch(aliveBuffers, originalBufferProducer, snap.scan);
        if (!_evictionCandidateToSupportPrefetch.has_value()) {
            return false;
        }

        return true;
    };

    auto restoreStateBeforeScheduling = [&]() {
        // restore state before scheduling compute ops
        snap.rollback();

        for (auto& val : _originalBufferProducersFromScheduleComputeOps) {
            _bufferProducer[val.first] = val.second;
        }

        for (auto& val : _newBufferProducersFromScheduleComputeOps) {
            _bufferProducer.erase(val);
        }

        for (auto& val : _originalOpIdxEndCycleMapFromScheduleComputeOps) {
            _opIdxEndCycleMap[val.first] = val.second;
        }

        for (auto& val : _newOpsFromScheduleComputeOps) {
            _opIdxEndCycleMap.erase(val);
        }

        for (auto& val : _originalBufferLastCycleUseFromScheduleComputeOps) {
            _bufferLastCycleUse[val.first] = val.second;
        }

        for (auto& val : _newBufferLastCycleUsesFromScheduleComputeOps) {
            _bufferLastCycleUse.erase(val);
        }
    };

    // prefetch data ops
    if (!computeOpIdxToSchedule.empty()) {
        // If fragmentation is detected, _prefetchFailedDueToFragmentation is changed to true
        // And the active spilling logic will be triggered to find an eviction candidate to support prefetching
        prefetchOps(scheduledOps, buffersToAllocate, _activelySpillForPrefetching);
        if (_prefetchFailedDueToFragmentation) {
            // If prefetchOps failed due to fragmentation, try to find a proper spill candidate
            // If candidate found (_prefetchFailedDueToFragmentation is still true),
            // the candidate is saved in `_evictionCandidateToSupportPrefetch`
            _prefetchFailedDueToFragmentation = foundProperSpillCandidateToSupportPrefetch();
        }

        if (_prefetchFailedDueToFragmentation) {
            // If prefetchOps failed due to fragmentation, but successfully found a spill candidate,
            // restore state before scheduling compute ops and early return
            // so the spilling can be performed by `forceSpillingForPrefetch` on `_evictionCandidateToSupportPrefetch`
            // and prefetching should work after that

            ++_prefetchFragmentationFailureFixedCount;
            restoreStateBeforeScheduling();
            return;
        }

        for (auto& val : buffersToAllocate) {
            _scan.handler().markAsAlive(val);
            _log.nest().trace("5. Mark as alive '{0}'", val);
        }
    }

    for (auto opIter = computeOpsToErase.begin(); opIter != computeOpsToErase.end(); opIter++) {
        auto& scheduledQueue = _computeOpOrder[opIter->second];
        scheduledQueue.erase(scheduledQueue.begin());
    }

    // find DMA ops to schedule
    SmallVector<operationIdxType> DMAOpIdxToSchedule;
    for (auto& readyOpIdx : _readyDMAOps) {
        // Loop-owned DMA operations, including CMX2CMX DATA_UPDATE, are scheduled inside the loop.
        if (_computeRegionsSchedule.loopRegionInd.count(readyOpIdx)) {
            continue;
        }

        auto operationBuffers = getBuffersToAllocateForOp(readyOpIdx);
        operationBuffers.insert(buffersToAllocate.begin(), buffersToAllocate.end());
        if (!canAllocBuffers(operationBuffers)) {
            continue;
        }

        buffersToAllocate = std::move(operationBuffers);
        DMAOpIdxToSchedule.push_back(readyOpIdx);
    }

    // schedule DMA ops
    SmallVector<operationIdxType> readyOps = {};
    for (auto& DMAOpIdx : DMAOpIdxToSchedule) {
        _log.trace("Scheduling DMA op: '{0}'", DMAOpIdx);

        auto opCycleEnd = scheduleOp(DMAOpIdx);
        _readyDMAOps.erase(DMAOpIdx);
        scheduledOps.push_back(std::make_pair(DMAOpIdx, opCycleEnd));

        auto newReadyOps = reduceInDegreeOfAdjacentOperations(DMAOpIdx);
        readyOps.insert(readyOps.end(), newReadyOps.begin(), newReadyOps.end());
    }
    // unlock DMA copy back in ops to be prefetched, so we can achieve:
    // | DPU | DMA-out | DMA-in |
    // | -------- SW ---------- |
    distributeReadyOps(readyOps);

    // prefetch data ops - activation reads
    if (!DMAOpIdxToSchedule.empty()) {
        prefetchOps(scheduledOps, buffersToAllocate, false);
    }

    // TODO: E93150 gather all ops to schedule and sort by which-ever can be scheduled earlier

    // allocate buffers
    sortAndAllocateBuffers(buffersToAllocate);
}

void FeasibleMemoryScheduler::insertInOpIdxCycleEndMap(const operationIdxType& opIdx, const size_t& endCycle) {
    auto mapItr = _opIdxEndCycleMap.find(opIdx);
    if (mapItr == _opIdxEndCycleMap.end()) {
        _opIdxEndCycleMap[opIdx] = endCycle;
        _newOpsFromScheduleComputeOps.insert(opIdx);
        return;
    }

    if (mapItr->second < endCycle) {
        if (_originalOpIdxEndCycleMapFromScheduleComputeOps.find(opIdx) ==
            _originalOpIdxEndCycleMapFromScheduleComputeOps.end()) {
            _originalOpIdxEndCycleMapFromScheduleComputeOps[opIdx] = mapItr->second;
        }
        _opIdxEndCycleMap[opIdx] = endCycle;
    }
}

size_t FeasibleMemoryScheduler::getEarliestComputeBeginCycle(operationIdxType opIdx) {
    auto queueAndCycle = getCurrentCycleAndExecutorInstanceMask(opIdx);
    auto earliestComputeBeginCycle = queueAndCycle.cycle;
    // precondition: all producers of used buffers scheduled
    auto op = _depsInfo.getExecuteOpAtIndex(opIdx);
    const auto usedBufs = _liveRangeInfo.getUsedBuffers(op);
    for (auto& buffer : usedBufs) {
        if (_bufferProducer.find(buffer) != _bufferProducer.end()) {
            // use cycle end of latest writing op
            earliestComputeBeginCycle = std::max(_opIdxEndCycleMap[_bufferProducer[buffer]], earliestComputeBeginCycle);
        }
    }
    return earliestComputeBeginCycle;
}

void FeasibleMemoryScheduler::evictActiveOp(EvictionCandidate evictionCandidate) {
    VPUX_THROW_WHEN(_opIdxEndCycleMap.find(evictionCandidate.bufferWriterIdx_) == _opIdxEndCycleMap.end(),
                    "Attempt to evict a non-scheduled operation");

    _readySpilledOps[evictionCandidate.buffer_] = evictionCandidate.bufferWriterIdx_;
    _spillBufferMap[evictionCandidate.bufferWriterIdx_].insert(evictionCandidate.buffer_);

    _log.nest().trace("Mark dynamically spilled buffer as dead, '{0}'", evictionCandidate.buffer_);
    _scan.handler().markAsDead(evictionCandidate.buffer_);
    _scan.handler().markAsDynamicSpill(evictionCandidate.buffer_);

    _log.nest().trace("Free non alive buffers");
    _scan.freeDeadRanges();
}

size_t FeasibleMemoryScheduler::evictionPriority(operationIdxType writerOpIdx, mlir::Value buffer) {
    // TODO: E#21936 add other conditions such as:
    // pipelined, multiple out-degree (prefetch)

    // Eviction priority (highest evicted first):
    // (0) - buffers which are CMX contactable
    // (1) - timestamp op buffers
    // (2) - buffers which are result of computeOp
    // (3) - buffers which are result of dataOp

    for (auto bufferUser : buffer.getUsers()) {
        if (mlir::isa<VPUIP::ConcatViewOp>(bufferUser)) {
            // buffer CMX contactable
            return 0;
        }
    }

    if (!_isDataOp[writerOpIdx]) {
        return 2;
    }

    return 3;
}

size_t FeasibleMemoryScheduler::getOpBufferOutputIdx(operationIdxType opIdx, mlir::Value buffer) {
    size_t outputIdx = 0;

    // Get asyncExecOp result corresponding to given buffer
    auto asyncExecOp = _depsInfo.getExecuteOpAtIndex(opIdx);

    for (auto& outBuffer : _liveRangeInfo.getOutputBuffers(asyncExecOp)) {
        if (outBuffer == buffer) {
            return outputIdx;
        }
        outputIdx++;
    }

    VPUX_THROW("Unable to find async.execOp (opIdx - '{0}') result corresponding to buffer '{1}'", opIdx, buffer);
}

operationIdxType FeasibleMemoryScheduler::getEarliestConsumerIdx(operationIdxType opIdx) {
    auto earliestConsumerIdx = std::numeric_limits<operationIdxType>::max();
    for (const auto& consumerIdx : _depsInfo.getConsumerOps(opIdx)) {
        if (!VPUIP::VPUIPDialect::isComputeExecutorKind(getExecutorType(consumerIdx))) {
            continue;
        }
        if (_opIdxEndCycleMap.find(consumerIdx) != _opIdxEndCycleMap.end()) {
            continue;
        }

        earliestConsumerIdx = std::min(earliestConsumerIdx, consumerIdx);
    }
    return earliestConsumerIdx;
}

// Choose the best candidate for eviction to support prefetching
// The candidate should be the smallest buffer that is not currently in use
// and whose eviction would free enough memory to allow prefetching
// For example, next buffer size to prefetch is 100, but there are only 80 continuous free memory due to fragmentation
//      Total cmx size is 200. The alive buffers are:
//          A [0, 100], B [180, 190], C [210, 215], D [220, 300]
//      Gaps are:
//          80: [100, 180], 20: [190, 210], 5: [215, 220]
//      Buffer size of 100 can't be prefetched due to fragmentation, so C, B, D, A are evicted in order to see if
//      the eviction could fix the fragmentation Eviction of B succeed so B is chosen to be eviction candidate for
//      prefetch
std::optional<FeasibleMemoryScheduler::EvictionCandidate>
FeasibleMemoryScheduler::chooseCandidateForEvictionToSupportPrefetch(
        mlir::DenseSet<mlir::Value>& aliveBuffers, mlir::DenseMap<mlir::Value, operationIdxType>& bufferProducer,
        LinearScan<mlir::Value, LinearScanHandler>& scan) {
    std::optional<FeasibleMemoryScheduler::EvictionCandidate> evictionCandidate = std::nullopt;

    // Sort active buffers by priority (lower priority evicted first)
    auto sortedAliveBuffers = sortUsedBuffers(aliveBuffers);

    // Record the smallest eviction candidate
    size_t evictionCandidateSize = 0;

    // Iterate over all alive buffers to find the best candidate for eviction
    for (const auto buffer : llvm::reverse(sortedAliveBuffers)) {
        // Ensure the buffer has been scheduled
        VPUX_THROW_WHEN(bufferProducer.find(buffer) == bufferProducer.end(),
                        "Buffer not scheduled yet, invalid eviction candidate");

        auto executeOpIdx = bufferProducer[buffer];
        // Check if the buffer is in use
        bool bufferInUse = false;
        for (auto& nextOp : llvm::make_early_inc_range(_cycleEndHeap)) {
            if (nextOp.op_ == executeOpIdx) {
                bufferInUse = true;
                break;
            }
        }

        if (bufferInUse) {
            // Skip buffers that are currently in use
            continue;
        }

        auto size = scan.handler().getSize(buffer);
        if (evictionCandidate.has_value() && (evictionCandidateSize <= size)) {
            // Skip larger or equal sized buffers if a smaller candidate is already found
            continue;
        }

        // Create a temporary scan and mark the current buffer as dead
        // In tempScan the aliveBuffer and liveRange is temporarily changed to simulate the prefetching with eviction
        // The original scan shouldn't be changed so it can be roll back to the stage
        auto tempScan = scan;
        // Simulate the eviction by marking the buffer as dead in tempScan
        tempScan.handler().markAsDead(buffer);
        tempScan.freeDeadRanges();

        // Create a temporary set of operation buffers including the current buffer
        auto tempOperationBuffers = _fragmentedBuffers;
        tempOperationBuffers.insert(buffer);

        auto canAllocBuffers = [&]() {
            if (_optimizeFragmentation) {
                // sort to minimize fragmentation
                auto sortedBuffers = sortUsedBuffers(tempOperationBuffers);
                // are resources available and can be allocated
                return tempScan.canAlloc(sortedBuffers);
            }
            return tempScan.canAlloc(tempOperationBuffers);
        };
        // Check if resources are available and can be allocated with eviction
        // If yes, record the eviction candidate with smaller size
        if (canAllocBuffers()) {
            auto priority = evictionPriority(executeOpIdx, buffer);
            auto earliestConsumerIdx = getEarliestConsumerIdx(executeOpIdx);
            // in special case of multiple output buffers store output idx
            auto outputIdx = getOpBufferOutputIdx(executeOpIdx, buffer);
            evictionCandidate = EvictionCandidate(priority, earliestConsumerIdx, size, executeOpIdx, outputIdx, buffer);
            evictionCandidateSize = size;
        }
    }

    return evictionCandidate;
}

FeasibleMemoryScheduler::EvictionCandidate FeasibleMemoryScheduler::chooseCandidateForEviction(
        const mlir::DenseSet<mlir::Value>& aliveBuffers) {
    // Check if last scheduled op was a SPILL-WRITE. If yes then this is a direct subsequent spill
    // and eviction candidates can be picked up from cache which was prepared during previous search
    // for spill write buffer
    if (!_evictionCandidatesCache.empty() && _scheduledOps.back().isSpillWrite()) {
        auto evictionCandidate = *_evictionCandidatesCache.begin();
        _evictionCandidatesCache.erase(_evictionCandidatesCache.begin());
        return evictionCandidate;
    }
    _evictionCandidatesCache.clear();
    // sort buffers using eviction priority
    for (const auto& buffer : aliveBuffers) {
        VPUX_THROW_WHEN(_bufferProducer.find(buffer) == _bufferProducer.end(),
                        "Buffer not scheduled yet, invalid eviction candidate");
        auto executeOpIdx = _bufferProducer[buffer];
        auto priority = evictionPriority(executeOpIdx, buffer);
        auto earliestConsumerIdx = getEarliestConsumerIdx(executeOpIdx);
        auto size = _scan.handler().getSize(buffer);
        // in special case of multiple output buffers store output idx
        auto outputIdx = getOpBufferOutputIdx(executeOpIdx, buffer);
        _evictionCandidatesCache.insert(
                EvictionCandidate(priority, earliestConsumerIdx, size, executeOpIdx, outputIdx, buffer));
    }

    // Get eviction candidate with highest priority (beginning of set)
    // Rest will be left in a cache in case of subsequent spilling
    auto evictionCandidate = *_evictionCandidatesCache.begin();
    _evictionCandidatesCache.erase(_evictionCandidatesCache.begin());

    return evictionCandidate;
}

size_t FeasibleMemoryScheduler::performEvictionAndScheduling(const EvictionCandidate& evictionCandidate,
                                                             bool alignExecutorsFlag) {
    auto spillType = EOpType::IMPLICIT_SPILL_WRITE_OP;

    // Understand if spilling happened due to fragmentation
    // This is the case where operation CMX demand is smaller than
    // total free CMX size but because free contiguous slots are not
    // large enough operation buffers cannot be allocated
    if (_enableScheduleStatistics) {
        size_t freeCmx = _scan.totalFreeSize();
        bool spillingDueToFragmentation = false;

        for (auto& readyOp : _readyComputeOps) {
            auto opTotalSize = getOpCmxDemand(readyOp);
            if (opTotalSize <= freeCmx) {
                if (!spillingDueToFragmentation) {
                    spillingDueToFragmentation = true;
                    break;
                }
            }
        }
        for (auto& readyOp : _readyDMAOps) {
            auto opTotalSize = getOpCmxDemand(readyOp);
            if (opTotalSize <= freeCmx) {
                if (!spillingDueToFragmentation) {
                    spillingDueToFragmentation = true;
                    break;
                }
            }
        }

        if (spillingDueToFragmentation) {
            spillType = EOpType::IMPLICIT_SPILL_WRITE_FRAG_OP;
        }

        // TODO: In future scheduler could try to reorder buffers to make necessary
        // space for next operation in case spilling happened due to CMX fragmentation
    }

    _log.nest().trace("Candidate selected for eviction '{0}' '{1}'", evictionCandidate.bufferWriterIdx_,
                      evictionCandidate.buffer_);

    // free the memory space by freeing the op output buffer
    evictActiveOp(evictionCandidate);
    _log.nest().trace("Candidate evicted and spilled");

    // consider spilling operation cycle end
    // TODO: consider last used cycle and next available cycle for spill to avoid stall
    const auto depEndCycle = _bufferLastCycleUse[evictionCandidate.buffer_];
    const auto queueAndCycle =
            getCurrentCycleAndExecutorInstanceMaskForSpill(evictionCandidate.buffer_, spillType, depEndCycle);
    // find operation end cycle
    const auto opCycleCost = spilledOperationCycleCost(evictionCandidate.buffer_, vpux::DmaDirectionType::CMX_TO_DDR);
    const auto nextAvailableCycle = queueAndCycle.cycle + opCycleCost;

    // add with a spilled write state
    pushToCycleBeginHeap(HeapElement(evictionCandidate.bufferWriterIdx_, queueAndCycle, opCycleCost, spillType,
                                     evictionCandidate.buffer_));
    // update current cycle directly
    updateCurrentCycleForExecutor(queueAndCycle.queueType, queueAndCycle.execMask, nextAvailableCycle);

    // memory resource freed, need to align executors to only allocate in future cycles
    if (alignExecutorsFlag) {
        alignExecutors(nextAvailableCycle);
    }

    return nextAvailableCycle;
}

void FeasibleMemoryScheduler::forceSpillingForPrefetch() {
    _log.trace("Unable to prefetch due to fragmentation, forcing dynamic spill");
    // select a candidate op to be spilled
    VPUX_THROW_UNLESS(_evictionCandidateToSupportPrefetch.has_value(), "Failed to find eviction candidate");
    auto evictionCandidateValue = _evictionCandidateToSupportPrefetch.value();
    performEvictionAndScheduling(evictionCandidateValue);
}

void FeasibleMemoryScheduler::forceScheduleActiveOpEviction() {
    _log.trace("Unable to schedule an operation, forcing dynamic spill");

    // retrieve the alive buffers
    auto aliveBuffers = _scan.handler().getAliveValues();
    size_t freeCmx = _scan.totalFreeSize();
    if (aliveBuffers.empty()) {
        _log.error("Scheduler cannot schedule anything and there is no buffer to spill");
        _log.error("Next operations to schedule:");
        for (auto& nextOp : _computeOpOrder) {
            _log.nest().error("opIdx: {0}, on: {1}", *nextOp.second.begin(), nextOp.first.execKind);
        }
        _log.error("Ready operations:");
        for (auto& readyOp : _readyComputeOps) {
            auto opTotalSize = getOpCmxDemand(readyOp);
            auto execOp = _depsInfo.getExecuteOpAtIndex(readyOp);
            _log.nest().error(
                    "readyComputeOp: opIdx: {0}, size demand: {1}, available free CMX: {2}, name: {3}, op: {4}, ",
                    readyOp, opTotalSize, freeCmx, execOp.getLoc(), execOp);
        }
        for (auto& readyOp : _readyDMAOps) {
            auto opTotalSize = getOpCmxDemand(readyOp);
            auto execOp = _depsInfo.getExecuteOpAtIndex(readyOp);
            _log.nest().error("readyDMAOp: opIdx: {0}, size demand: {1}, available free CMX: {2}, name: {3}, op: {4}, ",
                              readyOp, opTotalSize, freeCmx, execOp.getLoc(), execOp);
        }
        for (auto& readyOp : _readyDataOps) {
            auto opTotalSize = getOpCmxDemand(readyOp);
            auto execOp = _depsInfo.getExecuteOpAtIndex(readyOp);
            _log.nest().error(
                    "readyDataOp: opIdx: {0}, size demand: {1}, available free CMX: {2}, name: {3}, op: {4}, ", readyOp,
                    opTotalSize, freeCmx, execOp.getLoc(), execOp);
        }
        // select a candidate op to be spilled
        cleanUpAndLogSchedule(_scheduledOps);
        VPUX_THROW("Scheduler failure, cannot schedule anything and there is no buffer to spill");
    }

    auto evictionCandidate = chooseCandidateForEviction(aliveBuffers);
    performEvictionAndScheduling(evictionCandidate);
}

void FeasibleMemoryScheduler::createBufferAsyncIdxMap() {
    auto populateMap = [&](mlir::Value buffer, size_t operationIdx,
                           mlir::DenseMap<mlir::Value, SmallVector<size_t>>& bufferOpIdxMap) -> bool {
        auto insertedPair = bufferOpIdxMap.insert({buffer, {operationIdx}});
        if (!insertedPair.second) {
            bufferOpIdxMap[buffer].push_back(operationIdx);
        }
        return true;
    };
    for (auto& asyncDepsPair : _outDegreeTable) {
        auto executeOp = _depsInfo.getExecuteOpAtIndex(asyncDepsPair.first);

        for (auto& buffer : _liveRangeInfo.getOutputBuffers(executeOp)) {
            if (!populateMap(buffer, asyncDepsPair.first, _bufferOpIdxMap)) {
                continue;
            }
        }
    }
}

void FeasibleMemoryScheduler::populateScheduledOps(const HeapElement& scheduledOp) {
    SmallVector<IntervalInfo> outputIntervals;
    SmallVector<IntervalInfo> inputIntervals;
    // store scheduled information
    if (scheduledOp.isSpillWriteOp()) {
        _log.nest().trace("SpillWrite opIdx {0} buffer {1}", scheduledOp.op_, scheduledOp.spillBuffer_);
        // special case for a spill write with deallocation
        IntervalInfo interval;
        // retrieve and store operation addresses
        interval.begin_ = checked_cast<size_t>(_scan.handler().getAddress(scheduledOp.spillBuffer_));
        interval.end_ = interval.begin_ + checked_cast<size_t>(_scan.handler().getSize(scheduledOp.spillBuffer_));
        interval.buffer_ = scheduledOp.spillBuffer_;
        // SPILL WRITE has only input resource
        inputIntervals.push_back(interval);
        // deallocate only after addresses stored
        _log.nest().trace("Deallocate, '{0}'", scheduledOp.spillBuffer_);
        _scan.handler().deallocate(scheduledOp.spillBuffer_);
    } else if (scheduledOp.isSpillReadOp()) {
        _log.nest().trace("SpillRead opIdx {0} buffer {1}", scheduledOp.op_, scheduledOp.spillBuffer_);
        IntervalInfo interval;
        // retrieve and store operation addresses
        interval.begin_ = checked_cast<size_t>(_scan.handler().getAddress(scheduledOp.spillBuffer_));
        interval.end_ = interval.begin_ + checked_cast<size_t>(_scan.handler().getSize(scheduledOp.spillBuffer_));
        interval.buffer_ = scheduledOp.spillBuffer_;
        outputIntervals.push_back(interval);
    } else {
        auto execOp = _depsInfo.getExecuteOpAtIndex(scheduledOp.op_);
        auto addIntervals = [&](bool isInput, ValueOrderedSet buffers, SmallVector<IntervalInfo>& intervals) {
            for (auto& buffer : buffers) {
                if ((isInput && (_bufferProducer.find(buffer) == _bufferProducer.end())) ||
                    (!isInput && (!scheduledOp.isOriginalOp() && buffer != scheduledOp.spillBuffer_))) {
                    continue;
                }
                IntervalInfo interval;
                // retrieve and store operation addresses
                interval.begin_ = checked_cast<size_t>(_scan.handler().getAddress(buffer));
                interval.end_ = interval.begin_ + checked_cast<size_t>(_scan.handler().getSize(buffer));
                interval.buffer_ = buffer;
                intervals.push_back(interval);
            }
        };

        addIntervals(true, _liveRangeInfo.getInputBuffers(execOp), inputIntervals);
        addIntervals(false, _liveRangeInfo.getOutputBuffers(execOp), outputIntervals);
    }
    // populate the struct fields
    ScheduledOpInfo scheduled;
    scheduled.op_ = scheduledOp.op_;
    scheduled.opType_ = scheduledOp.opType_;
    scheduled.outputResourceInfo_ = std::move(outputIntervals);
    scheduled.inputResourceInfo_ = std::move(inputIntervals);
    scheduled.cycleBegin_ = scheduledOp.cycleBegin_;
    scheduled.cycleEnd_ = scheduledOp.cycleEnd_;
    scheduled.isDataOp_ = _isDataOp[scheduledOp.op_];
    scheduled.freeCmx_ = _scan.totalFreeSize();
    if (scheduledOp.isSpillOp()) {
        scheduled.queueType.execKind = config::ExecutorKind::DMA_NN;
        if (scheduledOp.isSpillWriteOp()) {
            scheduled.queueType.id = getDMAQueueIdEncoding(_memKind, _archKind);
        } else {
            scheduled.queueType.id = getDMAQueueIdEncoding(_secondLvlMemKind, _archKind);
        }
    } else {
        scheduled.queueType = getQueueType(scheduledOp.op_);
    }
    // scheduled.queueType = scheduledOp.isSpillOp() ? config::ExecutorKind::DMA_NN : getExecutorType(scheduledOp.op_);
    scheduled.executorInstanceMask = scheduledOp.executorInstanceMask_;
    _scheduledOps.push_back(scheduled);
    insertInOpIdxCycleEndMap(scheduled.op_, scheduled.cycleEnd_);
    _log.trace("Scheduled op: '{0}' during cycles: {1} -> {2}, of type: {3}", scheduled.op_, scheduled.cycleBegin_,
               scheduled.cycleEnd_, scheduled.opTypeName());
}

void FeasibleMemoryScheduler::clearLists() {
    _readyComputeOps.clear();
    _readyDMAOps.clear();
    _readyDataOps.clear();
}

bool FeasibleMemoryScheduler::init() {
    _log.trace("Feasible Memory Scheduler init()");
    doInitSetup();
    schedulingLoop();
    return true;
}

void FeasibleMemoryScheduler::doInitSetup() {
    _depsInfo.buildConsMap();

    // compute op in/out degree
    _inDegreeTable = _depsInfo.calculateOpInDegreeTable();
    _outDegreeTable = _depsInfo.calculateOpOutDegreeTable();

    // retrieve output ops (ops with no out-degree)
    for (auto& entry : _outDegreeTable) {
        if (entry.second == 0) {
            _outputOps.insert(entry.first);
        }
    }

    identifyDataOps();

    size_t level = 1;
    _opLevelVec.resize(_inDegreeTable.size(), 0);
    for (size_t computeOpIdx = 0; computeOpIdx < _inDegreeTable.size(); ++computeOpIdx) {
        if (_isDataOp[computeOpIdx]) {
            continue;
        }

        const auto queueType = getQueueType(computeOpIdx);
        if (!VPUIP::VPUIPDialect::isComputeExecutorKind(queueType.execKind)) {
            continue;
        }

        _opLevelVec[computeOpIdx] = level;
        for (const auto& depInd : _depsInfo.getOpDepsUnordered(computeOpIdx)) {
            if (_opLevelVec[depInd] != 0) {
                continue;
            }
            _opLevelVec[depInd] = level;
        }

        if (_computeRegionsSchedule.loopRegionInd.count(computeOpIdx)) {
            ++level;
            continue;
        }

        _log.trace("Compute op order: '{0}'", computeOpIdx);

        _computeOpOrder[queueType].push_back(computeOpIdx);
        ++level;
    }

    clearLists();
    // TODO: check if input is dag
    initializeReadyLists();
    createBufferAsyncIdxMap();
}

void FeasibleMemoryScheduler::schedulingLoop() {
    // scheduling loop, loop until all output ops are scheduled
    while (!_outputOps.empty()) {
        // Loop regions have higher scheduling priority
        // Always try to schedule loop first
        auto loopScheduled = scheduleLoopRegions();

        if (!_cycleBeginHeap.empty()) {
            _log.nest().trace("0. MOVE FROM CYCLE BEGIN TO CYCLE END HEAP");
            // move ops from cycle begin to cycle end heap
            // - populate ScheduledOpInfoVec with op info
            // - decrease any scheduled output ops
            moveFromCycleBeginToCycleEndHeap();
        } else {
            _log.nest().trace("1. UNSCHEDULE OPS FROM CYCLE END HEAP");
            // 1. unschedule all operations from cycle end heap
            //  - free memory of consumed buffers
            //  - unlock new ready operations
            unscheduleAllCompletingOps();

            _log.nest().trace("2. SCHEDULE OPS TO CYCLE BEGIN HEAP");
            // 2. schedule ready operations
            //  - allocate compute operations along with data dependencies
            //  - update executor pipelines
            // 2.1 schedule compute operations
            scheduleComputeOps();
            // 2.2 schedule loop regions
            loopScheduled |= scheduleLoopRegions();

            if (_prefetchFailedDueToFragmentation) {
                // optional 2.3 only enabled when _activelySpillForPrefetching is true
                // if prefetch failed due to fragmentation and `_evictionCandidateToSupportPrefetch` was found
                // force spilling of the candidate and try to prefetch again
                _log.nest().trace("DYNAMIC SPILL REQUIRED FOR PREFETCH");
                forceSpillingForPrefetch();
            }

            // 3. if no operation was added to cycle begin heap after scheduling
            //  - unable to schedule an operation, perform dynamic spill
            if (!loopScheduled && _cycleBeginHeap.empty() && _cycleEndHeap.empty()) {
                _log.nest().trace("3. DYNAMIC SPILL REQUIRED: FORCE DYNAMIC SPILL");
                forceScheduleActiveOpEviction();
            }
        }
    }
}

void FeasibleMemoryScheduler::cleanUpAndLogSchedule(ScheduledOpInfoVec& scheduledOps) {
    // schedule quality based on cycles (cycles start from 1)
    std::map<QueueType, SmallVector<int64_t>> dpuOrDmaQueuesCycles;

    int64_t totalCycles = 0;

    _log.setName("feasible-schedule");
    _log = _log.nest();
    for (const auto& op : scheduledOps) {
        auto execOp = _depsInfo.getExecuteOpAtIndex(op.op_);
        std::string inputResourceInfo = "<none>";
        std::string outputResourceInfo = "<none>";
        std::string executorInstanceInfo = "";
        auto channelTypeAsString = op.queueType.execKind == config::ExecutorKind::DMA_NN
                                           ? VPUIP::getDMAChannelTypeAsString(op.queueType.id, _archKind)
                                           : "";

        if (op.queueType.execKind == config::ExecutorKind::DMA_NN && channelTypeAsString.size() > 0) {
            executorInstanceInfo += "_" + channelTypeAsString;
        }

        if (_executorPipelines[op.queueType].size() > 1) {
            executorInstanceInfo += " [";
            bool addComma = false;
            for (auto execInd : op.executorInstanceMask.set_bits()) {
                if (addComma) {
                    executorInstanceInfo += ",";
                }
                executorInstanceInfo += std::to_string(execInd);
                addComma = true;
            }

            executorInstanceInfo += "]";
        }

        if (op.hasActiveInputResource()) {
            inputResourceInfo = "";
            for (size_t resourceIdx = 0; resourceIdx < op.numOfInputResources(); resourceIdx++) {
                if (op.isActiveInputResource(resourceIdx)) {
                    inputResourceInfo +=
                            "[" + std::to_string(op.beginInputResource(resourceIdx)) + " " +
                            std::to_string(op.endInputResource(resourceIdx)) + "] size = " +
                            std::to_string((op.endInputResource(resourceIdx) - op.beginInputResource(resourceIdx))) +
                            ", ";
                }
            }
        }

        if (op.hasActiveOutputResource()) {
            outputResourceInfo = "";
            for (size_t resourceIdx = 0; resourceIdx < op.numOfOutputResources(); resourceIdx++) {
                if (op.isActiveOutputResource(resourceIdx)) {
                    outputResourceInfo +=
                            "[" + std::to_string(op.beginOutputResource(resourceIdx)) + " " +
                            std::to_string(op.endOutputResource(resourceIdx)) + "] size = " +
                            std::to_string((op.endOutputResource(resourceIdx) - op.beginOutputResource(resourceIdx))) +
                            ", ";
                }
            }
        }

        auto cycleInfo = "cycles = " + std::to_string(op.cycleBegin_) + " -> " + std::to_string(op.cycleEnd_);
        _log.trace("op = '{0}'\t executor = '{1}{2}'\t type = '{3}'\t '{4}'\t inputs = '{5}' outputs = '{6}' \t "
                   "free = "
                   "'{7}'\t name = '{8}'",
                   op.op_, op.queueType.execKind, executorInstanceInfo, op.opTypeName(), cycleInfo, inputResourceInfo,
                   outputResourceInfo, op.freeCmx_, execOp.getLoc());

        if (op.queueType.execKind == config::ExecutorKind::DMA_NN ||
            op.queueType.execKind == config::ExecutorKind::DPU) {
            if (dpuOrDmaQueuesCycles.find(op.queueType) == dpuOrDmaQueuesCycles.end()) {
                dpuOrDmaQueuesCycles[op.queueType].assign(_executorPipelines[op.queueType].size(), 1);
            }

            auto& execCycles = dpuOrDmaQueuesCycles[op.queueType];
            for (auto execInst : op.executorInstanceMask.set_bits()) {
                auto cycleDiff = op.cycleBegin_ - execCycles[execInst];
                if (cycleDiff > 0) {
                    std::string execInstString = "";

                    if (op.queueType.execKind == config::ExecutorKind::DMA_NN && channelTypeAsString.size() > 0) {
                        execInstString += "_" + channelTypeAsString;
                    }

                    if (_executorPipelines[op.queueType].size() > 1) {
                        execInstString += " [";
                        execInstString += std::to_string(execInst);
                        execInstString += "]";
                    }

                    _log.nest().trace("--- {0}{1} STALL ({2} cycles) ---", op.queueType.execKind, execInstString,
                                      cycleDiff);
                }
                execCycles[execInst] = op.cycleEnd_;
            }
        }

        totalCycles = std::max(totalCycles, op.cycleEnd_);
    }
    _log = _log.unnest();
    _log.trace("Total Cycles = {0}", totalCycles);
    _log.setName("feasible-memory-scheduler-allocator");
}

FeasibleMemoryScheduler::ScheduledOpInfoVec FeasibleMemoryScheduler::generateSchedule() {
    // start with all buffers requiring allocation
    _scan.handler().markAllBuffersAsDead();

    // start the memory scheduler
    init();

    // sort the operations to be reflected by IR order
    llvm::sort(_scheduledOps.begin(), _scheduledOps.end(), [](const ScheduledOpInfo& op1, const ScheduledOpInfo& op2) {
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

    return _scheduledOps;
}

bool FeasibleMemoryScheduler::canAllocBuffersWithReservedRanges(
        SmallVector<std::pair<vpux::AddressType, vpux::AddressType>>& reservedRanges,
        mlir::DenseSet<mlir::Value>& buffersToAllocate) {
    if (_optimizeFragmentation) {
        // sort to minimize fragmentation
        auto sortedBuffers = sortUsedBuffers(buffersToAllocate);
        // are resources available and can be allocated
        return _scan.canAllocWithExcludedRegion(reservedRanges, sortedBuffers);
    }
    return _scan.canAllocWithExcludedRegion(reservedRanges, buffersToAllocate);
}

void FeasibleMemoryScheduler::sortAndAllocateBuffersWithReservedRanges(
        SmallVector<std::pair<vpux::AddressType, vpux::AddressType>>& reservedRanges,
        mlir::DenseSet<mlir::Value>& buffersToAllocate) {
    _log.nest().trace("Allocate memory for the alive buffers");
    for (auto& val : buffersToAllocate) {
        _log.nest().trace("3. Mark as alive '{0}'", val);
        _scan.handler().markAsAlive(val);
    }

    if (_optimizeFragmentation) {
        auto usedBuffers = sortUsedBuffers(buffersToAllocate);
        VPUX_THROW_UNLESS(_scan.allocWithExcludedRegion(reservedRanges, usedBuffers, false, Partitioner::Direction::Up),
                          "Failed to statically allocate '{0}' memory", _memKind);
    } else {
        VPUX_THROW_UNLESS(
                _scan.allocWithExcludedRegion(reservedRanges, buffersToAllocate, false, Partitioner::Direction::Up),
                "Failed to statically allocate '{0}' memory", _memKind);
    }
}

bool FeasibleMemoryScheduler::canAllocBuffers(mlir::DenseSet<mlir::Value>& buffersToAllocate) {
    if (_optimizeFragmentation) {
        // sort to minimize fragmentation
        auto sortedBuffers = sortUsedBuffers(buffersToAllocate);
        // are resources available and can be allocated
        return _scan.canAlloc(sortedBuffers);
    }
    return _scan.canAlloc(buffersToAllocate);
}

void FeasibleMemoryScheduler::sortAndAllocateBuffers(mlir::DenseSet<mlir::Value>& buffersToAllocate) {
    if (buffersToAllocate.empty()) {
        return;
    }
    _log.nest().trace("Allocate memory for the alive buffers");
    for (auto& val : buffersToAllocate) {
        _log.nest().trace("3. Mark as alive '{0}'", val);
        _scan.handler().markAsAlive(val);
    }

    if (_smallBufferTopThreshold > 0 || _weightsPingPong) {
        auto usedBuffers = sortUsedBuffers(buffersToAllocate);
        if (allocateBuffersKeepingLargeFreeRegion(usedBuffers)) {
            return;
        }
    }

    if (_optimizeFragmentation) {
        auto usedBuffers = sortUsedBuffers(buffersToAllocate);
        VPUX_THROW_UNLESS(_scan.alloc(usedBuffers, false, Partitioner::Direction::Up),
                          "Failed to statically allocate '{0}' memory", _memKind);
    } else {
        VPUX_THROW_UNLESS(_scan.alloc(buffersToAllocate, false, Partitioner::Direction::Up),
                          "Failed to statically allocate '{0}' memory", _memKind);
    }
}

// Allocate small buffers from the top of CMX and the rest from the bottom, avoiding (if possible) the CMX ranges of
// DMA-loaded inputs freed by the last finished compute op. Returns false (and leaves the allocator unchanged) if this
// placement is not possible, then the caller falls back to the default allocation.
bool FeasibleMemoryScheduler::allocateBuffersKeepingLargeFreeRegion(SmallVector<mlir::Value>& usedBuffers) {
    SmallVector<mlir::Value> small;
    SmallVector<mlir::Value> big;
    for (auto& buffer : usedBuffers) {
        if (_smallBufferTopThreshold > 0 && _scan.handler().getSize(buffer) < _smallBufferTopThreshold) {
            small.push_back(buffer);
        } else {
            big.push_back(buffer);
        }
    }

    if (!small.empty()) {
        if (!_scan.canAlloc(small, Partitioner::Direction::Down) ||
            !_scan.alloc(small, false, Partitioner::Direction::Down)) {
            return false;
        }
    }

    const auto rollbackSmall = [&]() {
        for (auto& buffer : small) {
            _scan.handler().markAsDead(buffer);
        }
        _scan.freeDeadRanges();
        for (auto& buffer : small) {
            _scan.handler().deallocate(buffer);
            _scan.handler().markAsAlive(buffer);
        }
    };

    if (big.empty()) {
        return true;
    }

    if (_weightsPingPong && !_recentlyFreedInputRanges.empty()) {
        // keep only the parts of the recently freed ranges which are still free
        SmallVector<std::pair<vpux::AddressType, vpux::AddressType>> excluded;
        for (const auto& [addr, size] : _recentlyFreedInputRanges) {
            for (const auto& gap : _scan.gaps()) {
                const auto begin = std::max(addr, gap.begin);
                const auto end = std::min(addr + size, gap.end);
                if (begin < end) {
                    excluded.push_back({begin, end - begin});
                }
            }
        }
        llvm::sort(excluded);
        if (!excluded.empty() && _scan.canAllocWithExcludedRegion(excluded, big)) {
            VPUX_THROW_UNLESS(_scan.allocWithExcludedRegion(excluded, big, false, Partitioner::Direction::Up),
                              "Failed to statically allocate '{0}' memory", _memKind);
            return true;
        }
    }

    if (_scan.canAlloc(big, Partitioner::Direction::Up)) {
        VPUX_THROW_UNLESS(_scan.alloc(big, false, Partitioner::Direction::Up),
                          "Failed to statically allocate '{0}' memory", _memKind);
        return true;
    }

    rollbackSmall();
    return false;
}

void FeasibleMemoryScheduler::printFragmentFixCountLog() const {
    _log.info("[FeasibleAllocation statistics] fragmentation prefetch count {0}, fixed count {1}",
              _prefetchFragmentationFailureCount, _prefetchFragmentationFailureFixedCount);
}

bool FeasibleMemoryScheduler::canAllocBuffersWithReservedSize(mlir::DenseSet<mlir::Value>& buffersToAllocate,
                                                              vpux::AddressType reserve,
                                                              vpux::AddressType baseAlignment) {
    if (_optimizeFragmentation) {
        // sort to minimize fragmentation
        auto sortedBuffers = sortUsedBuffers(buffersToAllocate);
        // are resources available and can be allocated
        return _scan.canAllocWithReservedSpace(sortedBuffers, reserve, baseAlignment);
    }
    return _scan.canAllocWithReservedSpace(buffersToAllocate, reserve, baseAlignment);
}

vpux::AddressType FeasibleMemoryScheduler::sortAndAllocateBuffersWithReservedSize(
        mlir::DenseSet<mlir::Value>& buffersToAllocate, vpux::AddressType reserve, vpux::AddressType baseAlignment) {
    _log.nest().trace("Allocate memory for loop buffers");

    vpux::AddressType reservedBegin = 0;
    if (_optimizeFragmentation) {
        auto usedBuffers = sortUsedBuffers(buffersToAllocate);
        reservedBegin =
                _scan.allocWithReservedSpace(usedBuffers, reserve, baseAlignment, false, Partitioner::Direction::Up);
    } else {
        reservedBegin = _scan.allocWithReservedSpace(buffersToAllocate, reserve, baseAlignment, false,
                                                     Partitioner::Direction::Up);
    }

    VPUX_THROW_WHEN(reservedBegin == std::numeric_limits<AddressType>::max(),
                    "Failed to statically allocate '{0}' memory", _memKind);
    return reservedBegin;
}
