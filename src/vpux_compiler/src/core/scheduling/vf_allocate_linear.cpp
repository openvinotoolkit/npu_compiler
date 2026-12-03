//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/core/scheduling/vf_allocate_linear.hpp"

#include "vpux/compiler/utils/linear_scan.hpp"
#include "vpux/compiler/utils/stl_extras.hpp"
#include "vpux/utils/core/developer_build_utils.hpp"
#include "vpux/utils/core/numeric.hpp"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallSet.h>
#include <llvm/ADT/SmallVector.h>

#include <algorithm>
#include <array>
#include <optional>
#include <tuple>
#include <utility>

using namespace vpux;

namespace {
using ExcludedRangeOffsetAndSize = std::pair<vpux::AddressType, vpux::AddressType>;

// A placeholder when the buffer is not yet assigned to any pool.
constexpr auto noPool = std::numeric_limits<size_t>::max();
// Reserve two pools for each executor for double-buffering.
constexpr size_t poolsPerExecutor = 2;
constexpr size_t executorCount = 2;
constexpr size_t computePoolCount = poolsPerExecutor * executorCount;
// Bytes per pool, indexed by executor: DPU = 0, SHAVE = 1.
using ExecutorPoolSizes = std::array<AddressType, executorCount>;

// Operation positions index templateBody; buffer indices index classifier.buffers.
//
// Example with nonpersistent buffer records a=0 through s=18:
//   pos 0: DATA_IN       -> a
//   pos 1: DPU      a   -> b
//   pos 2: DPU      b,c -> d
//   pos 3: SHAVE    d   -> e
//   pos 4: DPU      e,f -> g
//   pos 5: DPU      g   -> h
//   pos 6: DPU      h,i -> j
//   pos 7: SHAVE    j,k -> l
//   pos 8: SHAVE    l,m -> n
//   pos 9: SHAVE    n   -> o
//   pos 10: SHAVE   o,p -> q
//   pos 11: SHAVE   q,r -> s
//
//   opExecutors        = [nullopt, DPU, DPU, SHAVE, DPU, DPU, DPU, SHAVE, SHAVE,
//                         SHAVE, SHAVE, SHAVE]
//   ownedBufferIndices = [{}, {a,b}, {c,d}, {e}, {f,g}, {h}, {i,j}, {k,l}, {m,n},
//                         {o}, {p,q}, {r,s}]
//   ownedInputs        = [{}, {a}, {c}, {}, {f}, {}, {i}, {k}, {m}, {}, {p}, {r}]
//   ownerOp            = [1,1,2,2,3,4,4,5,6,6,7,7,8,8,9,10,10,11,11] // a..s
//   firstClaimedAsInput = [true,false,true,false,false,true,false,false,true,false,
//                          true,false,true,false,false,true,false,true,false]
//
// DATA_IN does not claim a; its first compute consumer does. Likewise, SHAVE
// consumes d without claiming it again: d retains the DPU ownership from pos 2.
struct ExecutorBufferOwnership {
    // Resolved executor, or nullopt for operations that do not claim pool storage.
    SmallVector<std::optional<config::ExecutorKind>> opExecutors;
    // Records first claimed by each operation, with inputs visited before outputs.
    SmallVector<SmallVector<size_t>> ownedBufferIndices;
    // Only newly claimed input records, not every input of the operation.
    SmallVector<SmallVector<size_t>> ownedInputs;
    // First claiming operation per record, or noPool for unowned records.
    SmallVector<size_t> ownerOp;
    // Records first claimed as inputs; capacity promotion preserves these inputs.
    SmallVector<bool> firstClaimedAsInput;
    // Position of the first operation of the group the operation belongs to, or noPool if it is not grouped. A group
    // is a compute op together with the DATA_UPDATE copies (possibly chained) feeding it; it shares one pool
    // assignment that starts at the first group member that is not skipped by assignExecutorPools (the head, unless
    // its buffers were all promoted to carry-over).
    SmallVector<size_t> groupHead;
};

// Classify the each buffer in LoopBody to the template of ExecutorPools.
// The buffers should be classified according to which executor first claims them in the template body.
ExecutorBufferOwnership collectExecutorBufferOwnership(const LoopBody& templateBody,
                                                       const ClassifierVFResult& classifier,
                                                       const llvm::DenseSet<mlir::Value>& admittedPersistentBufs) {
    ExecutorBufferOwnership ownership;
    ownership.opExecutors.resize(templateBody.size());
    ownership.ownedBufferIndices.resize(templateBody.size());
    ownership.ownedInputs.resize(templateBody.size());
    ownership.groupHead.assign(templateBody.size(), noPool);
    ownership.ownerOp.assign(classifier.buffers.size(), noPool);
    ownership.firstClaimedAsInput.assign(classifier.buffers.size(), false);
    const auto dataUpdateExecutors = resolveDataUpdateExecutorsForDpuShvDoubleBuffering(templateBody);
    for (size_t opPos = 0; opPos < templateBody.size(); ++opPos) {
        const auto& info = templateBody[opPos];
        if (info.allocationType != AllocationType::COMPUTE && info.allocationType != AllocationType::DATA_UPDATE) {
            continue;
        }
        auto executor = info.queueType.type;
        if (info.allocationType == AllocationType::DATA_UPDATE && dataUpdateExecutors[opPos].has_value()) {
            executor = dataUpdateExecutors[opPos].value();
        }
        if (executor != config::ExecutorKind::DPU && executor != config::ExecutorKind::SHAVE_ACT) {
            continue;
        }
        ownership.opExecutors[opPos] = executor;
        const auto claim = [&](mlir::Value buffer) {
            const auto recIt = classifier.valueToRecord.find(buffer);
            if (recIt == classifier.valueToRecord.end() || admittedPersistentBufs.contains(buffer)) {
                return;
            }
            const auto recIdx = recIt->second;
            if (ownership.ownerOp[recIdx] == noPool) {
                ownership.ownerOp[recIdx] = opPos;
                ownership.ownedBufferIndices[opPos].push_back(recIdx);
            }
        };
        for (auto buffer : info.inBuffers) {
            claim(buffer);
        }
        ownership.ownedInputs[opPos] = ownership.ownedBufferIndices[opPos];
        for (const auto idx : ownership.ownedInputs[opPos]) {
            ownership.firstClaimedAsInput[idx] = true;
        }
        for (auto buffer : info.outBuffers) {
            claim(buffer);
        }
    }

    // A DATA_UPDATE copy only produces data for the compute op that consumes it. Group each copy with its actual
    // consumer, following chains of copies, so that they share one pool assignment that starts at the first copy;
    // the inputs of all members are attributed to the assignment of the group. Without this, the copy (which claims no
    // input buffer) would continue the pool of the previous group while its consumer alternates to the other pool, so
    // the next group's small input would be placed over the previous group's live buffers and its DMA could not start
    // before the previous compute task finished. Independent copies feeding different compute ops form separate groups,
    // even if their positions interleave:
    //
    //   COPY -> a, COPY -> b, DPU(a, A), DPU(b, B)   =>   groups {COPY a, DPU1} and {COPY b, DPU2}
    const auto findConsumer = [&](size_t copyPos) {
        // Walk copy -> next op reading its output until a compute op is reached.
        auto current = copyPos;
        llvm::SmallSet<size_t, 4> visited;
        while (visited.insert(current).second) {
            std::optional<size_t> consumer;
            for (size_t pos = current + 1; pos < templateBody.size() && !consumer.has_value(); ++pos) {
                if (!ownership.opExecutors[pos].has_value()) {
                    continue;
                }
                if (llvm::any_of(templateBody[current].outBuffers, [&](mlir::Value out) {
                        return llvm::is_contained(templateBody[pos].inBuffers, out);
                    })) {
                    consumer = pos;
                }
            }
            if (!consumer.has_value()) {
                return noPool;
            }
            if (templateBody[*consumer].allocationType != AllocationType::DATA_UPDATE) {
                return *consumer;
            }
            current = *consumer;
        }
        return noPool;
    };
    llvm::DenseMap<size_t, size_t> consumerHead;  // compute position -> earliest copy position feeding it
    SmallVector<size_t> consumerOfCopy(templateBody.size(), noPool);
    for (size_t opPos = 0; opPos < templateBody.size(); ++opPos) {
        if (!ownership.opExecutors[opPos].has_value() ||
            templateBody[opPos].allocationType != AllocationType::DATA_UPDATE) {
            continue;
        }
        const auto consumer = findConsumer(opPos);
        if (consumer == noPool || ownership.opExecutors[consumer] != ownership.opExecutors[opPos]) {
            continue;
        }
        consumerOfCopy[opPos] = consumer;
        consumerHead.try_emplace(consumer, opPos);  // positions are visited in increasing order
    }
    for (size_t opPos = 0; opPos < templateBody.size(); ++opPos) {
        if (consumerOfCopy[opPos] == noPool) {
            continue;
        }
        const auto head = consumerHead.find(consumerOfCopy[opPos])->second;
        ownership.groupHead[opPos] = head;
        ownership.groupHead[consumerOfCopy[opPos]] = head;
    }
    return ownership;
}

// Executor pool assignment
//
// Example with nonpersistent buffer records a=0 through s=18:
//   pos 0: DATA_IN       -> a
//   pos 1: DPU      a   -> b
//   pos 2: DPU      b,c -> d
//   pos 3: SHAVE    d   -> e
//   pos 4: DPU      e,f -> g
//   pos 5: DPU      g   -> h
//   pos 6: DPU      h,i -> j
//   pos 7: SHAVE    j,k -> l
//   pos 8: SHAVE    l,m -> n
//   pos 9: SHAVE    n   -> o
//   pos 10: SHAVE   o,p -> q
//   pos 11: SHAVE   q,r -> s
//   pos 5 and 9 are output-only; they continue the assignment from pos 4 and 8.
//
//   record indices: a..s = 0..18
//   poolAssignmentOps = [[1,4], [2,6], [3,8,11], [7,10]] // DPU0,DPU1,SHAVE0,SHAVE1
//   pos 9 is absent: it continues the SHAVE0 assignment started at pos 8.
//   assignmentBuffers = [{}, {a,b}, {c,d}, {e}, {f,g,h}, {}, {i,j}, {k,l},
//                        {m,n,o}, {}, {p,q}, {r,s}]     // indexed by start position
//   bufferToPool      = [0,0,1,1,2,0,0,0,1,1,3,3,2,2,2,3,3,2,2] // indexed by records a=0 through s=18
//
// A value promoted to carry-over has no compute-pool assignment; its pool index
// is filled in later by assignCarryOverPools().
struct ExecutorPoolAssignment {
    // Record index -> pool index; noPool for carry-over or unowned records until
    // assignCarryOverPools fills in the carry-over entries.
    SmallVector<size_t> bufferToPool;
    // Per compute pool, template positions that start successive assignments.
    std::array<SmallVector<size_t>, computePoolCount> poolAssignmentOps;
    // Buffer-record indices sharing an assignment, indexed by its starting operation position.
    SmallVector<SmallVector<size_t>> assignmentBuffers;
    // Newly claimed input records of all operations sharing an assignment, indexed by its starting operation
    // position. Unlike ownership.ownedInputs it follows the actual assignment start, so it stays correct when a
    // group's head is skipped because its buffers were promoted to carry-over.
    SmallVector<SmallVector<size_t>> assignmentInputs;
};

// Alternate executor pools when an operation first claims new input buffers.
// Fact that operation has new input buffer indicated the need to prefetching it
// what will benefit from swithing to new pool as then it will happen in parallel
// If it only claims new outputs, initially assign them to the executor's current pool.
ExecutorPoolAssignment assignExecutorPools(const ExecutorBufferOwnership& ownership, ArrayRef<bool> carryOver) {
    ExecutorPoolAssignment assignments;
    assignments.bufferToPool.assign(carryOver.size(), noPool);
    assignments.assignmentBuffers.resize(ownership.opExecutors.size());
    assignments.assignmentInputs.resize(ownership.opExecutors.size());
    std::array<size_t, 2> nextPool = {0, 0};
    std::array<size_t, 2> currentAssignment = {noPool, noPool};
    SmallVector<size_t> assignmentPool(ownership.opExecutors.size(), noPool);
    // Group head position -> start position of the assignment opened for the group; the first member that is not
    // skipped opens it.
    SmallVector<size_t> groupAssignment(ownership.opExecutors.size(), noPool);
    for (size_t opPos = 0; opPos < ownership.opExecutors.size(); ++opPos) {
        if (!llvm::any_of(ownership.ownedBufferIndices[opPos], [&](size_t recIdx) {
                return !carryOver[recIdx];
            })) {
            // Skip operations that only own carry-over buffers.
            continue;
        }
        const size_t executorIdx = ownership.opExecutors[opPos] == config::ExecutorKind::DPU ? 0 : 1;
        // A member of a copy/compute group joins the pool assignment opened by the first member of its group that
        // is not skipped. If the head was skipped (it only owns carry-over buffers) that member opens the assignment.
        const auto head = ownership.groupHead[opPos];
        const bool joinsGroup = head != noPool && groupAssignment[head] != noPool;
        size_t assignmentIdx;
        bool startedAssignment = false;
        if (joinsGroup) {
            assignmentIdx = groupAssignment[head];
            currentAssignment[executorIdx] = assignmentIdx;
        } else {
            // Need to assign when the opPos has non-carry-over buffer to allocate, or the current executors slots
            // are free.
            const bool startsAssignment = currentAssignment[executorIdx] == noPool || head != noPool ||
                                          llvm::any_of(ownership.ownedInputs[opPos], [&](size_t recIdx) {
                                              return !carryOver[recIdx];
                                          });
            if (startsAssignment) {
                startedAssignment = true;
                currentAssignment[executorIdx] = opPos;
                assignmentPool[opPos] = executorIdx * poolsPerExecutor + nextPool[executorIdx]++ % poolsPerExecutor;
                assignments.poolAssignmentOps[assignmentPool[opPos]].push_back(opPos);
                if (head != noPool) {
                    groupAssignment[head] = opPos;
                }
            }
            assignmentIdx = currentAssignment[executorIdx];
        }
        const auto poolIdx = assignmentPool[assignmentIdx];
        if (joinsGroup || startedAssignment) {
            // Operations continuing an assignment own only carry-over inputs, which need no reservation.
            llvm::append_range(assignments.assignmentInputs[assignmentIdx], ownership.ownedInputs[opPos]);
        }
        for (const auto recIdx : ownership.ownedBufferIndices[opPos]) {
            if (!carryOver[recIdx]) {
                assignments.bufferToPool[recIdx] = poolIdx;
                assignments.assignmentBuffers[assignmentIdx].push_back(recIdx);
            }
        }
    }
    return assignments;
}

// Use classifier last-use positions to promote values still live at pool reuse.
// carryOver is updated monotonically; true means assignments must be rebuilt,
// not that allocation has succeeded. Such example all buffers which have longer
// life time which extends beyond the current pool instance
// Example: DPU0 assignment starts at [1,4], DPU1 at [2,6]. Assume each
// assignment initially owns one buffer; bufN denotes the buffer assigned at pos N,
// not its classifier record index. All carryOver flags are initially false.
//
//                       buf1 | buf2 | buf4 | buf6
// Assigned at pos:         1 |    2 |    4 |    6
// DPU0:                    X |    - |    X |    -
// DPU1:                    - |    X |    - |    X
// LastUse:                 5 |    3 |    7 |    8
// Next reusePos:           4 |    6 |    - |    -
// Marked carry-over:     yes |   no |   no |   no
//
// buf1 is still live when DPU0 is reused: lastUse=5 >= reusePos=4.
// buf2 dies before DPU1 is reused: lastUse=3 < reusePos=6.
// buf4 and buf6 have no later reuse in this example, so this pass does not
// promote them. Cross-iteration input reservations are checked separately.
bool promoteBuffersCrossingPoolReuseToCarryOverPool(const ExecutorPoolAssignment& assignments,
                                                    const ClassifierVFResult& classifier, SmallVector<bool>& carryOver,
                                                    const Logger& log) {
    bool promoted = false;
    for (const auto& owners : assignments.poolAssignmentOps) {
        for (size_t assignmentIdx = 1; assignmentIdx < owners.size(); ++assignmentIdx) {
            const auto reusePos = owners[assignmentIdx];
            for (const auto recIdx : assignments.assignmentBuffers[owners[assignmentIdx - 1]]) {
                if (!carryOver[recIdx] && classifier.buffers[recIdx].lastUseOp >= reusePos) {
                    carryOver[recIdx] = true;
                    promoted = true;
                    log.trace("Carry-over record {0}: last use {1} crosses pool reuse at {2}", recIdx,
                              classifier.buffers[recIdx].lastUseOp, reusePos);
                }
            }
        }
    }
    return promoted;
}

// Return each executor's largest local operation footprint, excluding carryOver
// and records owned by the other executor. poolAlignment rounds each buffer's
// byte contribution; persistent records were excluded during ownership collection.
ExecutorPoolSizes computeExecutorPoolSizes(const LoopBody& templateBody, const ClassifierVFResult& classifier,
                                           const ExecutorBufferOwnership& ownership, ArrayRef<bool> carryOver,
                                           AddressType poolAlignment) {
    ExecutorPoolSizes computePoolSizes = {0, 0};
    for (size_t opPos = 0; opPos < templateBody.size(); ++opPos) {
        if (!ownership.opExecutors[opPos].has_value()) {
            continue;
        }
        llvm::DenseSet<size_t> counted;
        AddressType localBytes = 0;
        const auto countLocal = [&](mlir::Value buffer) {
            const auto it = classifier.valueToRecord.find(buffer);
            if (it == classifier.valueToRecord.end()) {
                return;
            }
            const auto idx = it->second;
            if (ownership.ownerOp[idx] == noPool || carryOver[idx] ||
                ownership.opExecutors[ownership.ownerOp[idx]] != ownership.opExecutors[opPos] ||
                !counted.insert(idx).second) {
                return;
            }
            localBytes += vpux::alignValUp(classifier.buffers[idx].size, poolAlignment);
        };
        for (auto buffer : templateBody[opPos].inBuffers) {
            countLocal(buffer);
        }
        for (auto buffer : templateBody[opPos].outBuffers) {
            countLocal(buffer);
        }
        const size_t executorIdx = ownership.opExecutors[opPos] == config::ExecutorKind::DPU ? 0 : 1;
        computePoolSizes[executorIdx] = std::max(computePoolSizes[executorIdx], localBytes);
    }
    return computePoolSizes;
}

// Return a reservation-start position per classifier record for executor
// pool owned buffers. Accelerate the next inputs to just after the previous inputs in its pool;
// leave other records at its original firstUseOp. This models intra-iteration storage demand
// to account for prefetching, not DMA readiness itself.
SmallVector<size_t> computeInputsEarliestReservationStart(const ExecutorPoolAssignment& assignments,
                                                          const ClassifierVFResult& classifier) {
    SmallVector<size_t> firstUse;
    firstUse.reserve(classifier.buffers.size());
    for (const auto& rec : classifier.buffers) {
        firstUse.push_back(rec.firstUseOp);
    }
    for (const auto& owners : assignments.poolAssignmentOps) {
        for (size_t assignmentIdx = 1; assignmentIdx < owners.size(); ++assignmentIdx) {
            const auto previous = owners[assignmentIdx - 1];
            if (assignments.assignmentInputs[previous].empty()) {
                continue;
            }
            size_t loadStart = 0;
            for (const auto idx : assignments.assignmentInputs[previous]) {
                loadStart = std::max(loadStart, classifier.buffers[idx].lastUseOp + 1);
            }
            for (const auto idx : assignments.assignmentInputs[owners[assignmentIdx]]) {
                firstUse[idx] = std::min(firstUse[idx], loadStart);
            }
        }
    }
    return firstUse;
}

// Check input-prefetch storage demand, including inputs of the next iteration.
// computePoolSizes and poolAlignment are byte capacities and packing alignment.
// carryOver is an in/out record mask; promoted is reset, then set on any promotion.
// Return false if inputs cannot fit even after promoting eligible intermediates;
// partial mask updates must then be discarded. On true with promotedNewCarryOverBufs=true, rebuild
// assignments and capacities before accepting the layout. No addresses are allocated.
bool reserveExecutorPoolInputs(const ExecutorBufferOwnership& ownership, const ExecutorPoolAssignment& assignments,
                               const ClassifierVFResult& classifier, const ExecutorPoolSizes& computePoolSizes,
                               AddressType poolAlignment, SmallVector<bool>& carryOver, bool& promotedNewCarryOverBufs,
                               const Logger& log) {
    const auto firstUse = computeInputsEarliestReservationStart(assignments, classifier);
    const auto bodySize = ownership.opExecutors.size();
    promotedNewCarryOverBufs = false;
    for (size_t pool = 0; pool < computePoolCount; ++pool) {
        size_t nextIterationLoadStart = bodySize;
        AddressType nextIterationInputBytes = 0;
        const auto& owners = assignments.poolAssignmentOps[pool];
        if (!owners.empty() && !assignments.assignmentInputs[owners.back()].empty()) {
            nextIterationLoadStart = 0;
            for (const auto idx : assignments.assignmentInputs[owners.back()]) {
                nextIterationLoadStart = std::max(nextIterationLoadStart, classifier.buffers[idx].lastUseOp + 1);
            }
            for (const auto idx : assignments.assignmentInputs[owners.front()]) {
                if (!carryOver[idx]) {
                    nextIterationInputBytes += vpux::alignValUp(classifier.buffers[idx].size, poolAlignment);
                }
            }
        }
        for (size_t pos = 0; pos < bodySize; ++pos) {
            SmallVector<size_t> live;
            AddressType liveBytes = pos >= nextIterationLoadStart ? nextIterationInputBytes : 0;
            for (size_t idx = 0; idx < classifier.buffers.size(); ++idx) {
                const auto& rec = classifier.buffers[idx];
                if (assignments.bufferToPool[idx] == pool && !carryOver[idx] && firstUse[idx] <= pos &&
                    pos <= rec.lastUseOp) {
                    live.push_back(idx);
                    liveBytes += vpux::alignValUp(rec.size, poolAlignment);
                }
            }
            while (liveBytes > computePoolSizes[pool / poolsPerExecutor]) {
                std::optional<size_t> victim;
                for (const auto idx : live) {
                    if (ownership.firstClaimedAsInput[idx] || carryOver[idx]) {
                        continue;
                    }
                    const auto& rec = classifier.buffers[idx];
                    if (!victim.has_value() ||
                        std::tie(rec.size, rec.firstUseOp, idx) >
                                std::tie(classifier.buffers[victim.value()].size,
                                         classifier.buffers[victim.value()].firstUseOp, victim.value())) {
                        victim = idx;
                    }
                }
                if (!victim.has_value()) {
                    log.trace("Separate DPU/SHV double buffering: input reservation exceeds pool {0} at {1}", pool,
                              pos);
                    return false;
                }
                carryOver[victim.value()] = true;
                liveBytes -= vpux::alignValUp(classifier.buffers[victim.value()].size, poolAlignment);
                promotedNewCarryOverBufs = true;
                log.trace("Carry-over record {0}: preserving ingress reservation in pool {1} at {2}", victim.value(),
                          pool, pos);
            }
        }
    }
    return true;
}

// Assign carryOver records to reusable pools using classifier live intervals.
// Update bufferToPool only for those records; pool indices start at computePoolCount.
// Return carry-over pool sizes in bytes, rounded to poolAlignment. Touching live
// intervals cannot share a pool.
// TODO: Possibly use 1 carry-over pool for all qualified buffers
// instead of using multiple carry-over pools and leverage vf allocator
// to manage buffers in this range - E#240845
SmallVector<AddressType> assignCarryOverPools(const ClassifierVFResult& classifier, ArrayRef<bool> carryOver,
                                              AddressType poolAlignment, SmallVector<size_t>& bufferToPool) {
    SmallVector<size_t> orderedCarryOver;
    for (size_t idx = 0; idx < carryOver.size(); ++idx) {
        if (carryOver[idx]) {
            orderedCarryOver.push_back(idx);
        }
    }
    llvm::sort(orderedCarryOver, [&](size_t lhs, size_t rhs) {
        const auto& left = classifier.buffers[lhs];
        const auto& right = classifier.buffers[rhs];
        return std::tie(left.firstUseOp, lhs) < std::tie(right.firstUseOp, rhs);
    });

    SmallVector<size_t> poolLastUse;
    SmallVector<AddressType> poolSizes;
    for (const auto recIdx : orderedCarryOver) {
        const auto& rec = classifier.buffers[recIdx];
        size_t pool = poolLastUse.size();
        for (size_t candidate = 0; candidate < poolLastUse.size(); ++candidate) {
            if (poolLastUse[candidate] < rec.firstUseOp &&
                (pool == poolLastUse.size() || poolLastUse[candidate] < poolLastUse[pool])) {
                pool = candidate;
            }
        }
        if (pool == poolLastUse.size()) {
            poolLastUse.push_back(rec.lastUseOp);
            poolSizes.push_back(0);
        } else {
            poolLastUse[pool] = rec.lastUseOp;
        }
        poolSizes[pool] = std::max(poolSizes[pool], vpux::alignValUp(rec.size, poolAlignment));
        bufferToPool[recIdx] = computePoolCount + pool;
    }
    return poolSizes;
}

struct PersistentBufferPlacement {
    vpux::AddressType alignedOffset;
    vpux::AddressType consumedSpan;
};

PersistentBufferPlacement packPersistentBuffer(vpux::AddressType currentOffset, const BufferRecord& rec) {
    const auto alignedOffset = vpux::alignValUp(currentOffset, rec.offsetAlignment);
    return {alignedOffset, (alignedOffset - currentOffset) + rec.size};
}

// Walk the built schedule's alloc/dealloc entries in order and compute the true peak
// concurrently-live byte count (ideal address packing, no fragmentation). Unlike a live
// set tracked only at tryAllocTemporary() call sites, this also captures PERSISTENT_CANDIDATE
// buffers evicted mid-schedule: their retroactive allocation is recorded directly as an
// entry in iterationSchedule (see findAndSpillPersistentBuffer), so it is picked up here too.
//
// Ordering matches verifyLocalSchedule(): deallocations of an entry are applied BEFORE its
// allocations, since eviction always frees a buffer before the retry that needs the space
// succeeds (same real-time ordering the entry's alloc/dealloc lists were recorded in).
//
// Diagnostic-only: also flags genuine CMX address overlaps among buffers considered live at
// the same instant (would indicate a real correctness bug, not just a fragmentation gap) versus
// aliased root values that legitimately share one address (not a bug, just double-counted here).
vpux::AddressType computeTruePeakConcurrentBytes(const IterationSchedule& iterationSchedule,
                                                 const ClassifierVFResult& classifier, Logger log) {
    if (!log.isActive(LogLevel::Trace) || !isDeveloperBuild()) {
        return 0;
    }

    struct LiveBuf {
        vpux::AddressType addr;
        vpux::AddressType size;
    };
    struct AddressRange {
        vpux::AddressType begin;
        vpux::AddressType end;
        mlir::Value value;
    };
    llvm::DenseMap<mlir::Value, LiveBuf> live;
    vpux::AddressType sum = 0;
    vpux::AddressType peak = 0;
    for (const auto& entry : iterationSchedule) {
        for (auto buf : entry.deallocations) {
            const auto it = live.find(buf);
            if (it == live.end()) {
                continue;
            }
            sum -= it->second.size;
            live.erase(it);
        }
        for (const auto& allocPair : entry.allocations) {
            const auto& buf = allocPair.first;
            if (live.count(buf)) {
                continue;
            }
            const auto it = classifier.valueToRecord.find(buf);
            if (it == classifier.valueToRecord.end()) {
                continue;
            }
            const auto size = classifier.buffers[it->second].size;
            live[buf] = {allocPair.second, size};
            sum += size;
            if (sum > peak) {
                peak = sum;
                SmallVector<AddressRange> ranges;
                ranges.reserve(live.size());
                for (const auto& [v, lb] : live) {
                    ranges.push_back({lb.addr, lb.addr + lb.size, v});
                }
                std::sort(ranges.begin(), ranges.end(), [](const auto& lhs, const auto& rhs) {
                    return lhs.begin < rhs.begin;
                });
                for (size_t i = 1; i < ranges.size(); ++i) {
                    if (ranges[i].begin < ranges[i - 1].end) {
                        log.trace("computeTruePeakConcurrentBytes: ADDRESS OVERLAP at peak sum={0}: [{1},{2}) "
                                  "value={3} overlaps [{4},{5}) value={6}",
                                  sum, ranges[i - 1].begin, ranges[i - 1].end, ranges[i - 1].value, ranges[i].begin,
                                  ranges[i].end, ranges[i].value);
                    }
                }
            }
        }
    }
    return peak;
}

// Clip excluded ranges to the intersection with currently free gaps.
// allocWithExcludedRegion routes each range through Partitioner::allocFixed,
// which requires the range to lie entirely inside a free gap. Parts of an
// excluded range that overlap already-allocated memory must be dropped;
// otherwise allocFixed's precondition is violated. Multiple sub-ranges may
// be produced for a single input if it straddles allocated regions.
SmallVector<ExcludedRangeOffsetAndSize> intersectExcludedWithGaps(ArrayRef<ExcludedRangeOffsetAndSize> excluded,
                                                                  ArrayRef<vpux::Partitioner::Gap> gaps) {
    SmallVector<ExcludedRangeOffsetAndSize> trimmed;
    for (const auto& [addr, size] : excluded) {
        const auto excEnd = addr + size;
        for (const auto& gap : gaps) {
            if (gap.begin >= excEnd) {
                break;  // gaps are sorted by begin; no further overlap possible
            }
            if (gap.end <= addr) {
                continue;
            }
            const auto interBegin = std::max(gap.begin, addr);
            const auto interEnd = std::min(gap.end, excEnd);
            trimmed.emplace_back(interBegin, interEnd - interBegin);
        }
    }
    return trimmed;
}
}  // namespace

vpux::VfAllocateLinear::VfAllocateLinear(const ComputeRegion& region, const ClassifierVFResult& classifier,
                                         AddressType memoryLimit, const VfSchedStrategyDescriptor& params, Logger log)
        : _region(region),
          _classifier(classifier),
          _memoryLimit(memoryLimit),
          _params(params),
          _log(std::move(log)),
          _linearScan(/*size=*/memoryLimit,
                      /*reservedVec=*/{},
                      /*alignment=*/static_cast<uint64_t>(vpux::DEFAULT_CMX_ALIGNMENT)) {
    _log.setName("vf-allocate-linear");
}

// Spilling cost is determined by the size of buffer
size_t vpux::VfAllocateLinear::getSpillCost(size_t bufferSize) {
    return bufferSize;
}

// Highest temporary address touched so far.
//
// Split in two parts, because a prefetch reservation is not final: it can still
// be handed back by cancelPendingPrefetch(), in which case the buffer is never
// placed at that address and must leave no trace in the reported peak.
//   * `committedHighWater` - monotonic mark of allocations that are part of the
//     schedule for good (regular allocations, downgraded persistents and
//     prefetches whose allocation entry was already emitted)
//   * still-pending prefetches - accounted for only as long as they are pending,
//     so a cancelled one drops out of the mark automatically without having to
//     restore any snapshot
//
// A snapshot-and-restore scheme would not work here: committed allocations can
// raise the mark after a prefetch was reserved (a DATA_IN op of the same window
// allocating a non-prefetched buffer, or a persistent eviction), and restoring
// the pre-prefetch value on cancellation would then drop those legitimate
// contributions too.
vpux::AddressType vpux::VfAllocateLinear::effectiveTemporaryHighWater(AddressType committedHighWater,
                                                                      ArrayRef<PendingPrefetch> pendingPrefetch) {
    auto highWater = committedHighWater;
    for (const auto& pending : pendingPrefetch) {
        highWater = std::max(highWater, pending.topAddr);
    }
    return highWater;
}

// Evict the cheapest still-admitted persistent. Returns true if
// an eviction happened (the caller should retry the failing alloc).
// Spill of a persistent buffer is done differently from a temporary spill:
// besides marking the buffer as spilled it also reduces the reserved
// persistent range so the linear scan can reuse the freed memory. The evicted
// buffer is retroactively recorded as if it had been allocated at its first
// use inside the persistent zone, then deallocated at the current op.
bool vpux::VfAllocateLinear::findAndSpillPersistentBuffer(VfAllocateResult& result, ComputeExplicitSchedule& entry,
                                                          size_t currentOpPos, ArrayRef<mlir::Value> inOpBuffers,
                                                          ArrayRef<mlir::Value> outOpBuffers,
                                                          SmallVector<BufferRecord>& admittedPersistentCand,
                                                          AddressType& reservedSize, AddressType& persistentFloor,
                                                          AddressType& committedHighWater) {
    if (admittedPersistentCand.empty()) {
        _log.trace("No persistent candidate left to evict");
        return false;
    }

    // Pick smallest-cost admitted persistent (admission order is DESC by cost,
    // so back-to-front traversal visits candidates cheapest first). Skip the
    // current op's own inputs/outputs — evicting them would defeat the retry.
    BufferRecord persistedBuffer;
    persistedBuffer.rootValue = nullptr;
    for (auto it = admittedPersistentCand.rbegin(); it != admittedPersistentCand.rend(); ++it) {
        const auto& buffer = it->rootValue;
        if (llvm::is_contained(inOpBuffers, buffer) || llvm::is_contained(outOpBuffers, buffer)) {
            continue;
        }

        // Skipping current-op buffers can change the modeled back-to-front
        // packing order. Repack the selected candidate first, followed by all
        // remaining persistents in their normal eviction order, and accept the
        // candidate only when that complete layout still fits in the currently
        // reserved zone. The zone cannot be enlarged here because temporary
        // allocations may already occupy the memory below persistentFloor.
        auto candidatePlacement = packPersistentBuffer(persistentFloor, *it);
        auto packedEnd = candidatePlacement.alignedOffset + it->size;
        for (auto remainingIt = admittedPersistentCand.rbegin(); remainingIt != admittedPersistentCand.rend();
             ++remainingIt) {
            if (remainingIt == it) {
                continue;
            }
            const auto remainingPlacement = packPersistentBuffer(packedEnd, *remainingIt);
            packedEnd = remainingPlacement.alignedOffset + remainingIt->size;
        }
        if (packedEnd > persistentFloor + reservedSize) {
            _log.trace("Cannot evict persistent value={0}: reordered packed end {1} exceeds reserved-zone end {2}",
                       buffer, packedEnd, persistentFloor + reservedSize);
            continue;
        }

        persistedBuffer = *it;
        admittedPersistentCand.erase(std::next(it).base());
        break;
    }
    if (persistedBuffer.rootValue == nullptr) {
        _log.trace("No persistent candidate left to evict");
        return false;
    }

    // Address inside the persistent zone the evicted buffer occupies. Alignment
    // applies to the OFFSET, so raise `persistentFloor` to a
    // `persistedBuffer.offsetAlignment`-aligned address; the gap between the old
    // floor and the aligned offset is unusable and counts as freed persistent
    // space alongside the buffer size itself.
    const auto placement = packPersistentBuffer(persistentFloor, persistedBuffer);
    const auto alignedOffset = placement.alignedOffset;

    // Retroactive alloc entry at the buffer's first template use so downstream
    // consumers see the persistent slot as a TEMPORARY at `alignedOffset` up to
    // the point of eviction. If the buffer has not been used yet in the
    // template, its future first use will go through the normal tryAlloc path
    // (guided by `wasEverSpilled` below).
    const auto firstUseOp = persistedBuffer.firstUseOp;
    const auto noTemplateUse = std::numeric_limits<size_t>::max();
    if (firstUseOp != noTemplateUse && firstUseOp < currentOpPos) {
        VPUX_THROW_UNLESS(firstUseOp < result.iterationSchedule.size(),
                          "Spilled persistent firstUseOp {0} outside iteration schedule (size={1})", firstUseOp,
                          result.iterationSchedule.size());
        result.iterationSchedule[firstUseOp].allocations.push_back({persistedBuffer.rootValue, alignedOffset});
        // Since non longer persistent buffer is now allocated as temporary update
        // the committed high-water mark
        committedHighWater = std::max(committedHighWater, alignedOffset + persistedBuffer.size);
        _log.trace("Downgraded persistent, insert alloc at {0}, value={1} addr={2}, committedHighWater={3}", firstUseOp,
                   persistedBuffer.rootValue, alignedOffset, committedHighWater);
    }

    _linearScan.handler().spilled(persistedBuffer.rootValue);
    entry.deallocations.push_back(persistedBuffer.rootValue);
    result.spilledBuffers.push_back(persistedBuffer.rootValue);

    // Persistent zone shrinks by the alignment gap plus the buffer size.
    const auto freed = admittedPersistentCand.empty() ? reservedSize : placement.consumedSpan;
    VPUX_THROW_WHEN(freed > reservedSize, "Evicted persistent buffer would free {0} bytes but reservedSize is only {1}",
                    freed, reservedSize);
    reservedSize -= freed;
    persistentFloor += freed;

    _log.trace("Op {0} dealloc (Spill) PERSISTENT value={1} (persistentFloor now {2})", currentOpPos,
               persistedBuffer.rootValue, persistentFloor);

    return true;
}

// Find and spill temporary buffer. Deallocate range in linear scan
// and record deallocation in compute schedule entry
//
// `failedBuffer` is the buffer whose allocation failed and is retried after the spill. With
// separate DPU/SHV double buffering it is pinned to one bank and can only ever be placed
// there, so spilling a buffer which lives in another bank frees no usable space - it would
// only add DDR traffic and still leave the retry failing. In that case victims are limited
// to the failed buffer's own bank.
bool vpux::VfAllocateLinear::findAndSpillTemporaryBuffer(
        mlir::Value failedBuffer, ComputeExplicitSchedule& entry, size_t currentOpPos,
        ArrayRef<mlir::Value> inOpBuffers, ArrayRef<mlir::Value> outOpBuffers, ValueOrderedSet& liveTemporary,
        ValueOrderedSet& speculativeReservations, ArrayRef<PendingPrefetch> pendingPrefetch, VfAllocateResult& result) {
    std::optional<size_t> failedBufferPool;
    if (!_executorPools.empty()) {
        const auto failedPoolIt = _bufferToPool.find(failedBuffer);
        if (failedPoolIt == _bufferToPool.end()) {
            // No bank to free space in for this buffer, so no spill can help it.
            _log.trace("Op {0} no bank known for value={1}, nothing to spill", currentOpPos, failedBuffer);
            return false;
        }
        failedBufferPool = failedPoolIt->second;
    }

    // Pick a TEMPORARY buffer for DDR spill. Choice rule: largest
    // size first, then longest remaining use window (lastUseOp - currentOpPos).
    // Buffers that are inputs or outputs of the operation being scheduled are
    // currently excluded
    // TODO: Add support for relocation spilling - E#236129
    // retry (the very next attempt needs them resident in CMX).
    // TODO: Update the logic to consider required space schedule operation
    // instead of just looking for largest buffer to spill. Other factors
    // like distance to next use may also give benefits
    mlir::Value bufferToSpill;
    vpux::AddressType bestSize = 0;
    size_t bestRemainingWindow = 0;
    for (auto buffer : liveTemporary) {
        if (llvm::is_contained(inOpBuffers, buffer) || llvm::is_contained(outOpBuffers, buffer)) {
            continue;
        }
        if (failedBufferPool.has_value()) {
            const auto poolIt = _bufferToPool.find(buffer);
            if (poolIt == _bufferToPool.end() || poolIt->second != failedBufferPool.value()) {
                continue;  // lives outside the bank the failed buffer needs
            }
        }
        // A buffer placed ahead of its producing DATA_IN op holds no data yet, so
        // there is nothing to spill — the downstream scheduler cannot emit a
        // spill write for a buffer whose producer has not run. Such buffers are
        // given back by cancelPendingPrefetch(), which the eviction cascade runs
        // before reaching this point.
        const bool isPendingPrefetch = llvm::any_of(pendingPrefetch, [&](const PendingPrefetch& pending) {
            return pending.buffer == buffer;
        });
        if (isPendingPrefetch) {
            continue;
        }
        const auto it = _classifier.valueToRecord.find(buffer);
        if (it == _classifier.valueToRecord.end()) {
            continue;
        }
        const auto& bufferRec = _classifier.buffers[it->second];
        const size_t remaining = (bufferRec.lastUseOp > currentOpPos) ? (bufferRec.lastUseOp - currentOpPos) : 0u;
        const auto size = std::max<vpux::AddressType>(bufferRec.size, 1);
        const bool better = (size > bestSize) || (size == bestSize && remaining > bestRemainingWindow);
        if (better) {
            bufferToSpill = buffer;
            bestSize = size;
            bestRemainingWindow = remaining;
        }
    }

    if (!bufferToSpill) {
        _log.trace("No live temporary to spill at op {0}", currentOpPos);
        return false;
    }
    liveTemporary.erase(bufferToSpill);
    _linearScan.handler().markAsDead(bufferToSpill);
    _linearScan.freeDeadRanges();

    // Last-compute overlap can reserve a future output before its producer runs.
    //
    //                         Schedule order --->
    //                  Earlier op       Current op       Future producer
    //                  --------------   --------------   ----------------
    // Before:          reserve B ------> spill B (!) ---> produce B
    // After:           [alloc removed]   reuse space      allocate/produce B
    //
    // (!) B has no contents yet, so there is nothing to spill. Remove its early
    // allocation from the schedule; its producer will allocate it when reached.
    // Track those reservations explicitly. Absence of an already-scheduled
    // producer is not sufficient: a downgraded persistent external input also
    // has no in-loop producer, but its allocation contains valid data and must
    // follow the normal spill path.
    if (speculativeReservations.erase(bufferToSpill)) {
        for (auto& scheduledEntry : result.iterationSchedule) {
            llvm::erase_if(scheduledEntry.allocations, [&](const auto& allocation) {
                return allocation.first == bufferToSpill;
            });
        }
        _log.trace("Op {0} cancel early reservation for TEMP value={1}", currentOpPos, bufferToSpill);
        return true;
    }

    _linearScan.handler().spilled(bufferToSpill);
    // Record the spill in the current entry's deallocations so
    // the verifier and downstream consumers see the victim's
    // CMX bytes as freed at this opPos. Without this, a
    // subsequent alloc at the same offset (this very iter)
    // overlaps the still-recorded live range.
    entry.deallocations.push_back(bufferToSpill);
    result.spilledBuffers.push_back(bufferToSpill);
    _log.trace("Op {0} dealloc (Spill) TEMP value={1}", currentOpPos, bufferToSpill);
    return true;
}

// Free dead buffers that are not used anymore and create deallocation entry
// in compute schedule
void vpux::VfAllocateLinear::freeDeadAtOp(size_t opPos, ComputeExplicitSchedule& entry,
                                          ValueOrderedSet& liveTemporary) {
    SmallVector<mlir::Value, 8> bufferNotUsedAnymore;
    for (auto buffer : liveTemporary) {
        const auto it = _classifier.valueToRecord.find(buffer);
        if (it == _classifier.valueToRecord.end()) {
            continue;
        }
        const auto& bufferRec = _classifier.buffers[it->second];
        if (bufferRec.lastUseOp < opPos) {
            bufferNotUsedAnymore.push_back(buffer);
        }
    }
    for (auto buffer : bufferNotUsedAnymore) {
        liveTemporary.erase(buffer);
        _linearScan.handler().markAsDead(buffer);
        entry.deallocations.push_back(buffer);
        _log.trace("Op {0} dealloc TEMP value={1}", opPos, buffer);
    }
    if (!bufferNotUsedAnymore.empty()) {
        _linearScan.freeDeadRanges();
        _log.trace("Op {0} freed dead ranges (count={1})", opPos, bufferNotUsedAnymore.size());
    }
}

// Build buffer-to-pool assignments, then materialize their aligned address windows.
// New input working sets alternate pools; operations claiming only new outputs
// initially keep the current pool, subject to the lifetime and capacity checks below.
// Move values to executor-independent carry-over pools when their lifetimes
// cross pool reuse or prevent an ingress reservation, including the loop backedge.
bool vpux::VfAllocateLinear::setupExecutorPools(const LoopBody& templateBody, AddressType persistentFloor,
                                                const llvm::DenseSet<mlir::Value>& admittedPersistentBufs) {
    _executorPools.clear();
    _bufferToPool.clear();
    _poolsTotalBytes = 0;

    // Pool boundaries must keep every buffer's own offset alignment reachable, so round
    // the pool sizes up to the strictest alignment in the region.
    AddressType poolAlignment = static_cast<AddressType>(vpux::DEFAULT_CMX_ALIGNMENT);
    for (const auto& bufferRec : _classifier.buffers) {
        if (bufferRec.rootValue && admittedPersistentBufs.contains(bufferRec.rootValue)) {
            continue;
        }
        poolAlignment = std::max(poolAlignment, bufferRec.offsetAlignment);
    }

    // Step 1: Identify the first operation/executor claiming each nonpersistent
    // buffer, distinguishing newly claimed inputs from newly claimed outputs.
    const auto ownership = collectExecutorBufferOwnership(templateBody, _classifier, admittedPersistentBufs);
    // Auxiliary reads must not rotate input working sets or occupy their prefetch slots.
    // Other buffers move to carry-over storage when lifetime or capacity checks require it.
    SmallVector<bool> carryOver(_classifier.buffers.size(), false);
    for (const auto& info : templateBody) {
        for (auto input : info.auxiliaryInputs) {
            const auto rec = _classifier.valueToRecord.find(input);
            if (rec != _classifier.valueToRecord.end() && ownership.ownerOp[rec->second] != noPool) {
                carryOver[rec->second] = true;
            }
        }
    }
    ExecutorPoolAssignment assignments;
    ExecutorPoolSizes computePoolSizes = {0, 0};
    while (true) {
        // Step 2: Assign non-carry-over buffers to the two pools of their executor.
        // New inputs rotate pools; operations claiming only outputs keep the current pool.
        assignments = assignExecutorPools(ownership, carryOver);
        // Step 3: Mark buffers still live when their pool is reused as carry-over.
        // Restart at step 2 because excluding these buffers can change pool assignments.
        if (promoteBuffersCrossingPoolReuseToCarryOverPool(assignments, _classifier, carryOver, _log)) {
            continue;
        }

        // Step 4: Size each executor's pools from its largest local operation
        // footprint, excluding persistent, carry-over and other-executor buffers.
        computePoolSizes = computeExecutorPoolSizes(templateBody, _classifier, ownership, carryOver, poolAlignment);
        // Step 5: Reserve space for data-in buffer prefetch.
        // Promote obstructing intermediates to carry-over; reject if inputs cannot fit.
        // Repeat steps 2-5 after any promotion, until assignments and sizes stabilize.
        bool promotedNewCarryOverBufs = false;
        if (!reserveExecutorPoolInputs(ownership, assignments, _classifier, computePoolSizes, poolAlignment, carryOver,
                                       promotedNewCarryOverBufs, _log)) {
            // Reservation not possible and no buffers to move to carry over pool
            return false;
        }
        // If there are new carry over buffers repeated whole loop to reassign pools and recompute sizes.
        if (!promotedNewCarryOverBufs) {
            break;
        }
    }
    const auto computePoolsTotal = poolsPerExecutor * (computePoolSizes[0] + computePoolSizes[1]);
    if (computePoolsTotal == 0) {
        _log.trace("Separate DPU/SHV double buffering: no pool-local working set");
        return false;
    }

    // Step 6: Create the four executor pools and assign carry-over buffers to
    // additional reusable pools. Publish the combined buffer-to-pool mapping.
    for (size_t pool = 0; pool < computePoolCount; ++pool) {
        const auto executor =
                pool / poolsPerExecutor == 0 ? config::ExecutorKind::DPU : config::ExecutorKind::SHAVE_ACT;
        _executorPools.push_back({LinearScanT::Range{}, executor, pool % poolsPerExecutor});
    }

    const auto poolSizes = assignCarryOverPools(_classifier, carryOver, poolAlignment, assignments.bufferToPool);
    for (size_t idx = 0; idx < assignments.bufferToPool.size(); ++idx) {
        if (assignments.bufferToPool[idx] != noPool) {
            _bufferToPool.insert({_classifier.buffers[idx].rootValue, assignments.bufferToPool[idx]});
        }
    }

    // Step 7: Include carry-over pool sizes and check the complete layout against
    // the volatile byte budget below persistentFloor.
    AddressType poolsTotal = computePoolsTotal;
    for (size_t pool = 0; pool < poolSizes.size(); ++pool) {
        poolsTotal += poolSizes[pool];
        _executorPools.push_back({LinearScanT::Range{}, std::nullopt, 0});
    }
    if (poolsTotal > persistentFloor) {
        _log.trace("Separate DPU/SHV double buffering infeasible: {0} carry-over pools need {1} bytes; "
                   "executor and carry-over pools need {2}, volatile space {3}",
                   poolSizes.size(), poolsTotal - computePoolsTotal, poolsTotal, persistentFloor);
        return false;
    }

    // Step 8: Place used executor pools before unused ones to reduce the template's
    // allocation high-water mark, then append carry-over pools. These are pool
    // windows only; individual buffer addresses are assigned later by linear scan.
    SmallVector<size_t> pools = {0, 1, 2, 3};
    std::stable_sort(pools.begin(), pools.end(), [&](size_t a, size_t b) {
        if (assignments.poolAssignmentOps[a].empty() == assignments.poolAssignmentOps[b].empty()) {
            // Pools with smaller index earlier as they are more utilized because buffers used by
            // multiple ops will be allocated in pool for first op
            return _executorPools[a].index < _executorPools[b].index;
        }
        return !assignments.poolAssignmentOps[a].empty();
    });

    AddressType freeBase = 0;
    for (auto poolIdx : pools) {
        const auto poolSize = computePoolSizes[poolIdx / poolsPerExecutor];

        _executorPools[poolIdx].window = LinearScanT::Range{freeBase, freeBase + poolSize};
        _log.trace("Pool {0}: executor={1} index={2} window=[{3}, {4})", poolIdx,
                   stringifyEnum(_executorPools[poolIdx].executor.value()), _executorPools[poolIdx].index,
                   _executorPools[poolIdx].window.begin, _executorPools[poolIdx].window.end);
        freeBase += poolSize;
    }
    for (size_t pool = 0; pool < poolSizes.size(); ++pool) {
        _executorPools[computePoolCount + pool].window = LinearScanT::Range{freeBase, freeBase + poolSizes[pool]};
        freeBase += poolSizes[pool];
    }

    _poolsTotalBytes = poolsTotal;
    _log.trace("Separate DPU/SHV double buffering enabled: dpuPool={0}, shvPool={1}, carryOverPools={2}, "
               "carryOverBytes={3}, poolsTotal={4}, volatileSpace={5}, assignedBuffers={6}",
               computePoolSizes[0], computePoolSizes[1], poolSizes.size(), poolsTotal - computePoolsTotal, poolsTotal,
               persistentFloor, _bufferToPool.size());
    return true;
}

// Try one TEMPORARY allocation; returns the address on success or
// InvalidAddress on failure. `extraExcludedCandidates` reserves additional
// (addr, size) ranges. Attempts are made from the largest suffix down: first
// with the full set, then dropping the last entry on each retry until the
// set is empty. The persistent-zone exclusion (baseExcluded) is preserved
// on every attempt. Later entries (added last) are the first to be
// sacrificed, so callers should push lower-priority ranges to the tail.
// Prefetches require the full exclusion set and fail instead of relaxing it.
vpux::AddressType vpux::VfAllocateLinear::tryAllocTemporary(
        mlir::Value out, AddressType persistentFloor,
        ArrayRef<std::pair<AddressType, AddressType>> extraExcludedCandidates, bool requireExtraExcluded) {
    auto& scanHandler = _linearScan.handler();
    scanHandler.markAsAlive(out);

    // Per-executor double buffering: the buffer is pinned to one pool and may only be
    // placed inside that pool's window (see setupExecutorPools).
    const bool usePoolWindow = !_executorPools.empty();
    const auto poolIt = _bufferToPool.find(out);
    if (usePoolWindow && poolIt == _bufferToPool.end()) {
        return InvalidAddress;
    }

    // Persistent zone occupies [persistentFloor, memoryLimit). Skip the
    // excluded-region argument entirely when the persistent zone is empty
    // — Partitioner::allocFixed asserts size>0 on the excluded range. A pool window
    // already lies below the persistent zone, so no exclusion is needed for it.
    SmallVector<ExcludedRangeOffsetAndSize> baseExcluded;
    if (!usePoolWindow && persistentFloor < _memoryLimit) {
        baseExcluded.push_back({persistentFloor, _memoryLimit - persistentFloor});
    }

    // Trim to free gaps: allocWithExcludedRegion routes each range through
    // Partitioner::allocFixed and portions overlapping already-allocated memory
    // (e.g. extraExcludedCandidates that refer to buffers currently live in CMX)
    // would violate that precondition. Buffers already live are naturally avoided
    // by alloc(), so dropping their addresses from the exclusion set is safe.
    auto tryAlloc = [&](ArrayRef<ExcludedRangeOffsetAndSize> excluded) {
        const auto trimmed = intersectExcludedWithGaps(excluded, _linearScan.gaps());
        if (usePoolWindow) {
            const auto window = _executorPools[poolIt->second].window;
            if (trimmed.empty()) {
                return _linearScan.allocInRange(std::initializer_list<mlir::Value>{out}, window,
                                                /*allowSpills=*/false, DirectionT::Up);
            }
            return _linearScan.allocInRangeWithExcludedRegion(trimmed, std::initializer_list<mlir::Value>{out}, window,
                                                              /*allowSpills=*/false, DirectionT::Up);
        }
        if (trimmed.empty()) {
            return _linearScan.alloc(std::initializer_list<mlir::Value>{out},
                                     /*allowSpills=*/false, DirectionT::Up);
        }
        return _linearScan.allocWithExcludedRegion(trimmed, std::initializer_list<mlir::Value>{out},
                                                   /*allowSpills=*/false, DirectionT::Up);
    };

    bool allocStatus = false;
    // Iteratively shrink the extras from the tail down to zero. baseExcluded
    // is preserved on every attempt — only extras are sacrificed. Later
    // extras (pushed last) are lowest priority and dropped first.
    for (size_t i = extraExcludedCandidates.size() + 1; i > 0 && !allocStatus; --i) {
        const size_t numOfExcludeRanges = i - 1;
        SmallVector<ExcludedRangeOffsetAndSize> excludedRegion(extraExcludedCandidates.begin(),
                                                               extraExcludedCandidates.begin() + numOfExcludeRanges);
        excludedRegion.append(baseExcluded.begin(), baseExcluded.end());
        _log.trace("Try TEMP alloc with {0} extra excluded range(s) - [offset, size]: {1}", numOfExcludeRanges,
                   excludedRegion);
        allocStatus = tryAlloc(excludedRegion);
        if (!allocStatus) {
            _log.nest().trace("Allocation failed");
        }
        if (requireExtraExcluded) {
            break;
        }
    }

    if (!allocStatus) {
        scanHandler.markAsDead(out);
        _log.trace("TEMP alloc failed value={0} (persistentFloor={1})", out, persistentFloor);
        return InvalidAddress;
    }
    const auto addr = scanHandler.getAddress(out);
    _log.trace("TEMP alloc success at addr={0}", addr);
    return addr;
}

// Collect, per template position, the buffers loaded by the DATA_IN ops that
// feed the NEXT COMPUTE op. Only COMPUTE positions get a non-empty list.
//
// The window of a COMPUTE op ends at the next COMPUTE op, so the DATA_IN ops
// inside it are exactly the ones loading the next COMPUTE op's inputs:
//
//   0_DATA_IN 1_DATA_IN -> 2_COMPUTE -> [3_DATA_IN 4_DATA_IN] -> 5_COMPUTE
//                                        \__ window of 2_COMPUTE __/
//
// Every buffer loaded by a DATA_IN op of the window is a candidate. Buffers
// without a classifier record are skipped - the allocator does not track them.
vpux::VfAllocateLinear::PrefetchCandidates vpux::VfAllocateLinear::collectPrefetchCandidates(
        const LoopBody& templateBody) const {
    PrefetchCandidates candidates(templateBody.size());

    for (size_t opPos = 0; opPos < templateBody.size(); ++opPos) {
        if (templateBody[opPos].allocationType != AllocationType::COMPUTE) {
            continue;
        }
        for (size_t nextPos = opPos + 1; nextPos < templateBody.size(); ++nextPos) {
            const auto& nextInfo = templateBody[nextPos];
            if (nextInfo.allocationType == AllocationType::COMPUTE) {
                break;
            }
            if (nextInfo.allocationType != AllocationType::DATA_IN) {
                continue;
            }
            for (auto buf : nextInfo.outBuffers) {
                const auto recIt = _classifier.valueToRecord.find(buf);
                if (recIt == _classifier.valueToRecord.end()) {
                    continue;
                }
                candidates[opPos].push_back({buf, nextInfo.opIdx});
            }
        }
        for (const auto& candidate : candidates[opPos]) {
            _log.trace("Op {0} prefetch candidate for opIdx={1}, value={2}", opPos, candidate.producerOpIdx,
                       candidate.buffer);
        }
    }
    return candidates;
}

// Reserve ranges for the next COMPUTE op's DATA_IN buffers while the buffers of
// the COMPUTE op at `opPos` are still live.
//
// The linear scan hands out only ranges that no live buffer occupies, so every
// range reserved here is disjoint from all input and output buffers of the
// current COMPUTE op. That is exactly the condition which lets those DATA_IN
// DMAs execute in parallel with the current COMPUTE op instead of waiting for
// its memory to be released.
//
// Only the address is decided here. The allocation entry itself is emitted at
// the DATA_IN op's own schedule entry by emitPrefetchedAllocations(), see the
// comment there.
//
// Best effort: nothing is spilled or evicted to make room. A candidate that
// does not fit is left to the regular allocation path at its own template
// position, where freeDeadAtOp() has already released the COMPUTE op's dead
// buffers — "if there is not enough free memory to prefetch then first free and
// then allocate". The remaining candidates are still attempted, so a partial
// prefetch is possible.
//
// Candidates are kept in program order rather than reordered by size: DMAs of
// one queue execute in issue order, so a candidate left behind stalls every
// later DMA of that queue anyway. Prefetching a prefix is what buys overlap,
// maximizing prefetched bytes is not.
void vpux::VfAllocateLinear::prefetchNextComputeInputs(
        size_t opPos, ArrayRef<PrefetchCandidate> candidates, AddressType persistentFloor,
        const llvm::DenseSet<mlir::Value>& overlapSensitiveBufs,
        ArrayRef<std::pair<AddressType, AddressType>> firstInputExcludedRanges, ValueOrderedSet& liveTemporary,
        SmallVector<PendingPrefetch>& pendingPrefetch, AddressType committedHighWater, VfAllocateResult& result) {
    auto& scanHandler = _linearScan.handler();

    for (const auto& candidate : candidates) {
        ++result.stats.intraIterPrefetchCandidates;
        const auto buf = candidate.buffer;
        const auto producerOpIdx = candidate.producerOpIdx;
        const auto recIt = _classifier.valueToRecord.find(buf);
        VPUX_THROW_WHEN(recIt == _classifier.valueToRecord.end(),
                        "Prefetch candidate has no classifier record (op={0})", opPos);
        if (liveTemporary.count(buf) != 0) {
            // Already placed, e.g. by the last-compute overlap co-allocation.
            _log.trace("Op {0} prefetch for opIdx={1} skip, buffer already alive value={2}", opPos, producerOpIdx, buf);
            continue;
        }
        if (scanHandler.getCategory(buf) == BufferCategory::PERSISTENT_CANDIDATE && !scanHandler.wasEverSpilled(buf)) {
            // Persistent: address is owned by the outer scheduler, it is resident
            // for the whole loop and needs no prefetch.
            _log.trace("Op {0} prefetch for opIdx={1} skip persistent value={2}", opPos, producerOpIdx, buf);
            continue;
        }

        // Last-compute overlap: a prefetched buffer consumed by the last COMPUTE
        // op must keep avoiding the first-compute input ranges, otherwise the
        // next iteration's DATA_IN DMAs could no longer overlap with it.
        const ArrayRef<ExcludedRangeOffsetAndSize> extraExcludeRanges =
                overlapSensitiveBufs.contains(buf) ? firstInputExcludedRanges : ArrayRef<ExcludedRangeOffsetAndSize>{};

        const auto addr = tryAllocTemporary(buf, persistentFloor, extraExcludeRanges, /*requireExtraExcluded=*/true);
        if (addr == InvalidAddress) {
            _log.trace("Op {0} prefetch for opIdx={1} not possible, no free range for value={2}", opPos, producerOpIdx,
                       buf);
            continue;
        }

        liveTemporary.insert(buf);
        const auto recSize = _classifier.buffers[recIt->second].size;
        // The reserved range raises the effective high-water mark only while the
        // prefetch is pending - it is folded into the committed mark by
        // emitPrefetchedAllocations() and dropped by cancelPendingPrefetch().
        pendingPrefetch.push_back({buf, producerOpIdx, opPos, addr, addr + recSize});
        _log.trace("Op {0} prefetch range reserved for opIdx={1} value={2} addr={3} size={4} highWater={5}", opPos,
                   producerOpIdx, buf, addr, recSize, effectiveTemporaryHighWater(committedHighWater, pendingPrefetch));
    }
}

// Emit the allocation entries of buffers this op produces and the prefetch step
// already placed, and drop them from the pending list.
//
// The entry is deliberately emitted here and not at the COMPUTE op the prefetch
// was done for: every schedule entry must allocate exactly the buffers its own
// op produces. `verifyLocalSchedule` checks that invariant, and the pipelined
// pairwise rewrite (rewriteVFPipelinedScheduleIntoPairwiseSteps) moves whole
// compute stages together with their input DMA entries across iterations -
// an allocation left behind in another op's entry would end up in a different
// iteration than the DMA producing the buffer. The overlap the prefetch buys
// comes from the ADDRESS, which was already chosen while the COMPUTE op's
// buffers were live, not from where the entry is recorded.
//
// From this point the buffer is an ordinary live temporary: its producer is part
// of the schedule, so it may also be spilled if memory runs out later.
void vpux::VfAllocateLinear::emitPrefetchedAllocations(size_t opPos, ArrayRef<mlir::Value> outOpBuffers,
                                                       ComputeExplicitSchedule& entry,
                                                       SmallVector<PendingPrefetch>& pendingPrefetch,
                                                       AddressType& committedHighWater, VfAllocateResult& result) {
    llvm::erase_if(pendingPrefetch, [&](const PendingPrefetch& pending) {
        if (!llvm::is_contained(outOpBuffers, pending.buffer)) {
            return false;
        }
        entry.allocations.push_back({pending.buffer, pending.addr});
        ++result.stats.intraIterPrefetched;
        // The reservation became a real allocation entry, so it can no longer be
        // cancelled - its range now belongs to the committed high-water mark.
        committedHighWater = std::max(committedHighWater, pending.topAddr);
        _log.trace("Op {0} emit prefetched allocation for opIdx={1} value={2} addr={3} (prefetched at op {4}), "
                   "committedHighWater={5}",
                   opPos, pending.producerOpIdx, pending.buffer, pending.addr, pending.prefetchOpPos,
                   committedHighWater);
        return true;
    });
}

// Give back the range reserved by the most recent still-pending prefetch.
// Returns true if a prefetch was cancelled (the caller should retry the
// allocation that failed).
//
// Cancelling costs nothing at runtime: the buffer's DATA_IN DMA has not been
// scheduled yet, so no data is lost and nothing was recorded in the schedule -
// the buffer is simply placed by the regular path at its own template position
// and loses only the overlap with the current COMPUTE op. That makes this the
// cheapest step of the eviction cascade, ahead of persistent eviction and
// temporary spilling which both add DMA traffic.
//
// Cancellation is LIFO: the last prefetched buffer is the one whose DMA is
// furthest in the future, so it is the least valuable one to keep.
//
// The cancelled buffer also stops contributing to the temporary high-water mark:
// popping it from `pendingPrefetch` is all that takes, because a pending
// reservation is never folded into the committed mark - see
// effectiveTemporaryHighWater(). Leaving it in would report a peak for a range
// that no op of the final schedule ever occupies. The buffer is placed again by
// the regular path at its own template position, where it contributes to the
// mark with the address it really gets.
bool vpux::VfAllocateLinear::cancelPendingPrefetch(SmallVector<PendingPrefetch>& pendingPrefetch,
                                                   ValueOrderedSet& liveTemporary, size_t currentOpPos,
                                                   AddressType committedHighWater, VfAllocateResult& result) {
    if (pendingPrefetch.empty()) {
        return false;
    }
    const auto pending = pendingPrefetch.pop_back_val();
    ++result.stats.intraIterPrefetchCancelled;

    liveTemporary.erase(pending.buffer);
    _linearScan.handler().markAsDead(pending.buffer);
    _linearScan.freeDeadRanges();

    _log.trace("Op {0} cancel prefetch for opIdx={1} of value={2} (was prefetched at op {3}, addr={4}), highWater={5}",
               currentOpPos, pending.producerOpIdx, pending.buffer, pending.prefetchOpPos, pending.addr,
               effectiveTemporaryHighWater(committedHighWater, pendingPrefetch));
    return true;
}

// Perform allocation on provided compute region with linear scan algorithm
//
// Design notes:
//   * Single-pass linear scan with no backtracking. One forward iteration over
//     the template iteration's op stream - first loop body. Update in IterationSchedule
//     entries with allocation and deallocation points of all buffers
//   * Take buffer data from classifier result
//   * Persistent zone: reserved as ONE block. Not handled directly by
//     the linear scan and treated as reserved range
//   * In case of insufficient memory to allocate a new temporary buffer, try to evict
//     Eviction cascade:
//     - Step 1: Cancel pending prefetches (cheapest - no data is lost, see cancelPendingPrefetch)
//     - Step 2: Evict persistent candidates until enough space to allocated
//               new temporary buffer. Spilled persistent buffer is no longer treated as persistent.
//               Shrink persistent reserved range
//     - Step 3: If eviction of all persistent candidates does not free enough space, spill TEMPORARY buffers
//   * LastComputeOverlapWithNextIterInputs=ENABLED heuristic: outBuffers of the LAST op in template iteration occupy
//     different range than iteration input buffer to allow execution overlap of with iteration
//   * IntraIterFetch=ENABLED heuristic (prefetching within an iteration): right after a COMPUTE op is scheduled -
//     and before the next ops release its dead buffers - reserve ranges for the DATA_IN buffers of the NEXT
//     COMPUTE op. Those ranges are then guaranteed to be disjoint from all buffers of the current COMPUTE
//     op, which is what allows those DMAs to run in parallel with it. The allocation entry is still emitted
//     at the DATA_IN op's own schedule entry, so every entry keeps allocating exactly its own outputs.
//     See collectPrefetchCandidates(), prefetchNextComputeInputs() and emitPrefetchedAllocations()
//
vpux::VfAllocateResult vpux::VfAllocateLinear::performAllocation() {
    _log.trace("Start (memoryLimit={0}, iterations={1}, opsPerIter={2}, strategy(IntraIterFetch={3}, "
               "LastComputeOverlapWithNextIterInputs={4}, SeparateDpuAndShvDoubleBuffering={5})",
               _memoryLimit, _classifier.numIterations, _classifier.opsPerIteration,
               static_cast<int>(_params.intraIterFetch), static_cast<int>(_params.lastCompOverlapNextIterIn),
               static_cast<int>(_params.separateDpuAndShvDoubleBuffering));

    VfAllocateResult result;
    result.stats.persistentCandidates = _classifier.persistentFitOrder.size();

    // ---- Perform initial checks -----------------------------------------------------
    if (_region.schedulingLoop == nullptr) {
        _log.trace("Region has no scheduling loop");
        return result;
    }
    const auto& loop = *_region.schedulingLoop;
    if (loop.type != LoopType::VF || loop.loopBodies.empty() || loop.loopBodies.front().empty()) {
        _log.trace("Empty VF loop");
        return result;
    }
    if (!_classifier.classifierSupportedRegion) {
        _log.trace("Classifier unsupported region, refusing");
        return result;
    }
    if (_classifier.numIterations == 0 || _classifier.opsPerIteration == 0) {
        _log.trace("Empty classification");
        return result;
    }
    if (_memoryLimit == 0) {
        _log.trace("Memory limit is 0");
        return result;
    }

    const bool isSeparateDpuShvDoubleBufferingEn = _params.separateDpuAndShvDoubleBuffering ==
                                                   VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED;

    // Although every VF region that has DPU and SHV ops can use allocation strategy with separate
    // SHV and DPU double buffering for now limit it only for approved cases for which it is known to provide
    // good performance. For others per iteration PIPELINING should be used.
    // TODO: In future once E#215946 is implemented multiple strategies can be tried and one with best cost could be
    // used
    if (isSeparateDpuShvDoubleBufferingEn && !isScheduleApprovedForDpuAndShvDoubleBuffering(_region)) {
        _log.trace("Region is not approved for DPU and SHV double buffering strategy");
        return result;
    }

    const auto& templateBody = loop.loopBodies.front();
    auto& scanHandler = _linearScan.handler();

    const bool isLastCompOverlapNextIterInEn = _params.lastCompOverlapNextIterIn ==
                                               VfSchedStrategyDescriptor::LastComputeOverlapWithNextIterInputs::ENABLED;

    // ENABLED last-compute overlap: pipelined-loop execution requires that the region
    // outputs (drained by DATA_OUT ops after the last compute op) and the region
    // inputs loaded by DATA_IN ops preceding the first compute op occupy disjoint
    // CMX ranges. Collect both sets up front for downstream use. The last-compute
    // op's own input buffers are tracked separately, so that any inputs still live
    // at that point are steered away from first-compute input ranges as well.
    SmallVector<mlir::Value> lastComputeOpOutBufsRevOrder;
    SmallVector<mlir::Value> lastComputeOpInBufsOrder;
    SmallVector<mlir::Value> firstInputBufsOrdered;
    if (isLastCompOverlapNextIterInEn) {
        for (auto it = templateBody.rbegin(); it != templateBody.rend(); ++it) {
            if (it->allocationType == AllocationType::COMPUTE) {
                lastComputeOpInBufsOrder.append(it->inBuffers.begin(), it->inBuffers.end());
                break;
            }
            if (it->allocationType == AllocationType::DATA_OUT) {
                lastComputeOpOutBufsRevOrder.append(it->inBuffers.begin(), it->inBuffers.end());
            }
        }
        for (const auto& info : templateBody) {
            if (info.allocationType == AllocationType::COMPUTE) {
                break;
            }
            if (info.allocationType == AllocationType::DATA_IN) {
                firstInputBufsOrdered.append(info.outBuffers.begin(), info.outBuffers.end());
            }
        }
        // Remove buffers that appear both as first-compute inputs and as last-compute
        // in/out buffers — such a buffer cannot be steered away from itself, so keeping
        // it in both sets would be meaningless (and could confuse the overlap heuristic).
        // Such situation can happen in case of sequence of in-place compute ops where each one
        // reads and writes to same root buffer, probably to different portions of it
        {
            llvm::DenseSet<mlir::Value> firstInputBufsSetTmp(firstInputBufsOrdered.begin(),
                                                             firstInputBufsOrdered.end());
            llvm::DenseSet<mlir::Value> commonBufs;
            for (auto v : lastComputeOpOutBufsRevOrder) {
                if (firstInputBufsSetTmp.contains(v)) {
                    commonBufs.insert(v);
                }
            }
            for (auto v : lastComputeOpInBufsOrder) {
                if (firstInputBufsSetTmp.contains(v)) {
                    commonBufs.insert(v);
                }
            }
            if (!commonBufs.empty()) {
                llvm::erase_if(lastComputeOpOutBufsRevOrder, [&](mlir::Value v) {
                    return commonBufs.contains(v);
                });
                llvm::erase_if(lastComputeOpInBufsOrder, [&](mlir::Value v) {
                    return commonBufs.contains(v);
                });
                llvm::erase_if(firstInputBufsOrdered, [&](mlir::Value v) {
                    return commonBufs.contains(v);
                });
                _log.trace("Removed {0} buffer(s) common to last-compute and first-input sets", commonBufs.size());
            }
        }

        if (!firstInputBufsOrdered.empty() &&
            (!lastComputeOpOutBufsRevOrder.empty() || !lastComputeOpInBufsOrder.empty())) {
            _log.trace("Last-compute overlap candidates: lastComputeOpOutBufs={0}, lastComputeOpInBufs={1}, "
                       "firstInputBufs={2}",
                       lastComputeOpOutBufsRevOrder, lastComputeOpInBufsOrder, firstInputBufsOrdered);
        }
    }
    // Fast-lookup sets used inside the allocation loop to steer overlap-aware
    // placement of last-compute buffers away from first-compute input ranges.
    const llvm::DenseSet<mlir::Value> lastComputeOpOutBufs(lastComputeOpOutBufsRevOrder.begin(),
                                                           lastComputeOpOutBufsRevOrder.end());
    const llvm::DenseSet<mlir::Value> lastComputeOpInBufs(lastComputeOpInBufsOrder.begin(),
                                                          lastComputeOpInBufsOrder.end());
    const llvm::DenseSet<mlir::Value> firstInputBufsSet(firstInputBufsOrdered.begin(), firstInputBufsOrdered.end());
    // (addr, size) ranges of first-compute input buffers as they were allocated
    // — used as extra excluded ranges when placing last-compute outputs.
    SmallVector<ExcludedRangeOffsetAndSize> firstInputExcludedRanges;
    // Buffers whose placement the last-compute overlap heuristic cares about. A
    // prefetch of any of them must respect `firstInputExcludedRanges` too. Both
    // source sets stay empty when the heuristic is disabled.
    const llvm::DenseSet<mlir::Value> overlapSensitiveBufs = [&] {
        llvm::DenseSet<mlir::Value> bufs(lastComputeOpInBufs.begin(), lastComputeOpInBufs.end());
        bufs.insert(lastComputeOpOutBufs.begin(), lastComputeOpOutBufs.end());
        return bufs;
    }();

    // Prefetching within an iteration: DATA_IN buffers of the next COMPUTE op are
    // placed while the current COMPUTE op still owns its buffers, so they end up
    // in non-conflicting ranges and their DMAs can overlap with it.
    const bool isPrefetchEnabled = _params.intraIterFetch == VfSchedStrategyDescriptor::IntraIterFetch::ENABLED;
    const auto prefetchCandidates = isPrefetchEnabled ? collectPrefetchCandidates(templateBody) : PrefetchCandidates{};
    // Buffers placed ahead of their producing DATA_IN op, in prefetch order.
    SmallVector<PendingPrefetch> pendingPrefetch;

    // Register every classifier buffer with the handler so that
    // allocation has knowledge of buffer details like size of VF specific attributes
    for (const auto& bufferRec : _classifier.buffers) {
        if (!bufferRec.rootValue) {
            // Ignore non root SSA values as those are not what allocator tracks and represent only aliases
            continue;
        }

        const size_t spillCost = getSpillCost(bufferRec.size);
        scanHandler.addBufferData(bufferRec.rootValue, bufferRec.category, bufferRec.size, bufferRec.offsetAlignment,
                                  spillCost);
    }

    // Admit candidates greedily (by descending cost) until the next one would
    // not fit alongside the volatile working set's optimistic estimate.
    SmallVector<BufferRecord> admittedPersistentCand;  // sorted by cost DESC (admission order).
    AddressType reservedSize = 0;
    AddressType maxPersistentAlignment = 1;
    for (size_t i = 0; i < _classifier.persistentFitOrder.size(); ++i) {
        const size_t idx = _classifier.persistentFitOrder[i];
        const auto& rec = _classifier.buffers[idx];

        // Persistents are evicted from admittedPersistentCand back-to-front.
        // Simulate that exact order for admission as well: the new candidate is
        // evicted first, followed by the already-admitted candidates in reverse.
        // Packing in forward admission order is not equivalent for mixed
        // alignments and can underestimate the bytes later consumed by eviction.
        auto tentativePlacement = packPersistentBuffer(/*currentOffset=*/0, rec);
        auto tentativePackedSize = tentativePlacement.alignedOffset + rec.size;
        for (auto admittedIt = admittedPersistentCand.rbegin(); admittedIt != admittedPersistentCand.rend();
             ++admittedIt) {
            tentativePlacement = packPersistentBuffer(tentativePackedSize, *admittedIt);
            tentativePackedSize = tentativePlacement.alignedOffset + admittedIt->size;
        }
        if (tentativePackedSize > _memoryLimit) {
            _log.trace("Persistent candidate (size={0}) exceeds memoryLimit, dropped", rec.size);
            continue;
        }
        const auto tentativeMaxAlignment = std::max(maxPersistentAlignment, rec.offsetAlignment);
        const auto unalignedFloor = _memoryLimit - tentativePackedSize;
        const auto tentativeFloor = vpux::alignValDown(unalignedFloor, tentativeMaxAlignment);
        const auto tentativeReservedSize = _memoryLimit - tentativeFloor;
        // Reject candidates that would crowd out the volatile working set.
        if (tentativeReservedSize + _classifier.temporaryPeakBytes > _memoryLimit) {
            _log.trace("Persistent candidate (size={0}) would crowd out volatile peak {1}", rec.size,
                       _classifier.temporaryPeakBytes);
            continue;
        }
        maxPersistentAlignment = tentativeMaxAlignment;
        reservedSize = tentativeReservedSize;
        admittedPersistentCand.push_back(rec);
        _log.trace("AdmittedPersistentBuf={0} category={1} (size={2}, align={3}, spillCost={4}, floorAfter={5})",
                   rec.rootValue, stringifyBufferCategory(rec.category), rec.size, rec.offsetAlignment,
                   getSpillCost(rec.size), _memoryLimit - reservedSize);
    }
    result.stats.persistentInitiallyAdmitted = admittedPersistentCand.size();

    // Downgrade all persistent buffers to TEMPORARY if they are not part
    // of admitted set. This is needed to ensure that those buffers are allocated
    // as normal temporary buffers
    llvm::DenseSet<mlir::Value> persistentChangedToTemporary;
    llvm::DenseSet<mlir::Value> admittedPersistentBufsSet;
    for (const auto& rec : admittedPersistentCand) {
        admittedPersistentBufsSet.insert(rec.rootValue);
    }
    for (const auto& rec : _classifier.buffers) {
        if (rec.category != BufferCategory::PERSISTENT_CANDIDATE || !rec.rootValue) {
            continue;
        }
        if (admittedPersistentBufsSet.contains(rec.rootValue)) {
            continue;
        }

        // Downgrade to TEMPORARY. The buffer is loop-invariant
        // (no cross-iteration dependency), so each iteration re-DMAs
        // its own copy into its own per-iter TEMPORARY slot — same
        // semantics as a per-iteration region input. No shared CMX
        // slot, no pre-region restore — just a normal local
        // allocation
        scanHandler.addBufferData(rec.rootValue, BufferCategory::TEMPORARY, std::max<AddressType>(rec.size, 1),
                                  rec.offsetAlignment, /*spillCost=*/0);
        persistentChangedToTemporary.insert(rec.rootValue);
        _log.trace("Downgrade loop-invariant PC to TEMPORARY (size={0})", rec.size);
    }
    _log.trace("Unadmitted PC processing done (downgraded={0})", persistentChangedToTemporary.size());

    AddressType persistentFloor = _memoryLimit - reservedSize;
    _log.trace("Persistent zone initialized (reservedSize={0}, floor={1})", reservedSize, persistentFloor);

    // Separate DPU and SHV double buffering: split the volatile region into two pools per
    // executor and pin every buffer to one of them before scheduling starts. The strategy
    // is only applicable when the four pools fit next to the persistent zone.
    if (isSeparateDpuShvDoubleBufferingEn &&
        !setupExecutorPools(templateBody, persistentFloor, admittedPersistentBufsSet)) {
        _log.trace("Infeasible: separate DPU/SHV double buffering does not fit memoryLimit {0}", _memoryLimit);
        return result;  // feasible=false
    }
    const bool usePools = !_executorPools.empty();

    // Track information about live temporary buffers. This is needed for
    // proper deallocation and eviction handling.
    ValueOrderedSet liveTemporary;
    // Buffers allocated early solely by the last-compute overlap extension.
    // Their CMX ranges are reservations until the actual producer is reached.
    ValueOrderedSet speculativeReservations;
    // Outputs whose producer has already been scheduled. The overlap extension
    // may reload one of these after a spill; that allocation contains real data
    // and must not be treated as a reservation for a future producer.
    llvm::DenseSet<mlir::Value> producedBuffers;

    // High-water mark of the allocations that are final. Ranges reserved by a
    // still-pending prefetch are excluded here (they may be cancelled) and added
    // on top by effectiveTemporaryHighWater().
    AddressType committedHighWater = 0;

    // Iterate over loops template body and schedule operations one by one
    for (size_t opPos = 0; opPos < templateBody.size(); ++opPos) {
        const auto& info = templateBody[opPos];
        ComputeExplicitSchedule entry;
        entry.allocInfo = info;
        entry.templatePos = opPos;
        _log.trace("Op {0} begin (opIdx={1}, inBuffers={2}, outBuffers={3}, liveTemporary={4})", opPos, info.opIdx,
                   info.inBuffers.size(), info.outBuffers.size(), liveTemporary.size());
        _log = _log.nest();

        // Record the allocations of buffers this op produces and an earlier
        // COMPUTE op already prefetched a range for.
        emitPrefetchedAllocations(opPos, info.outBuffers, entry, pendingPrefetch, committedHighWater, result);

        // Free dead TEMPORARY buffers.
        freeDeadAtOp(opPos, entry, liveTemporary);

        // Last-compute overlap co-allocation heuristic: when the op produces any of the last-compute
        // op's input buffers, first try to co-allocate all last-compute in/out buffers
        // alongside this op's own outputs. If that tentative attempt cannot fit
        // without spilling (or is otherwise infeasible), roll back and retry with
        // only the op's own outputs.
        const bool opProducesLastComputeInput =
                isLastCompOverlapNextIterInEn && !lastComputeOpInBufs.empty() &&
                std::any_of(info.outBuffers.begin(), info.outBuffers.end(), [&](mlir::Value v) {
                    return lastComputeOpInBufs.contains(v);
                });
        const bool isLastComputeOp = isLastCompOverlapNextIterInEn && !lastComputeOpOutBufs.empty() &&
                                     std::any_of(info.outBuffers.begin(), info.outBuffers.end(), [&](mlir::Value v) {
                                         return lastComputeOpOutBufs.contains(v);
                                     });

        bool isSchedOpWithLastComputeOverlapEnabled =
                isLastCompOverlapNextIterInEn && (!lastComputeOpOutBufs.empty() || !lastComputeOpInBufs.empty());
        // Schedule an operation. Retry is possible in case of:
        // - attempting to co-allocate last-compute input buffers to not overlap with first-compute input buffers
        //   (last-compute overlap enabled)
        while (true) {
            // Snapshot the append-only mutable state so a failed scheduling attempt
            // can be rolled back without touching allocations from previous ops.
            const auto allocsSize = entry.allocations.size();
            const auto excludedRangesSize = firstInputExcludedRanges.size();
            const AddressType committedHighWaterSnapshot = committedHighWater;

            SmallVector<mlir::Value> opBuffers = info.outBuffers;
            llvm::DenseSet<mlir::Value> speculativeAttemptBuffers;

            // When last-compute overlap is enabled and scheduling operation which produces inputs for last compute
            // operation try to co-allocate all last-compute input and output buffers alongside this op's own outputs so
            // that in the end next iteration DATA_IN DMAs can overlap with this iteration last compute op and its
            // output DATA_OUT DMAs
            if (isSchedOpWithLastComputeOverlapEnabled && opProducesLastComputeInput) {
                llvm::DenseSet<mlir::Value> alreadyPresent(opBuffers.begin(), opBuffers.end());
                for (auto v : lastComputeOpOutBufsRevOrder) {
                    if (alreadyPresent.insert(v).second) {
                        opBuffers.push_back(v);
                        speculativeAttemptBuffers.insert(v);
                    }
                }
                for (auto v : lastComputeOpInBufsOrder) {
                    if (alreadyPresent.insert(v).second) {
                        opBuffers.push_back(v);
                        speculativeAttemptBuffers.insert(v);
                    }
                }
                _log.trace("Op {0} last-compute overlap extended attempt with last-compute buffers ({1} extra)", opPos,
                           opBuffers.size() - info.outBuffers.size());
            }

            if (isSchedOpWithLastComputeOverlapEnabled && (opProducesLastComputeInput || isLastComputeOp)) {
                // Order buffers based on latest use first to improve last-compute overlap
                // and enable overlapping of last compute op outputs with first compute op inputs.
                // If allocation is done first for latest buffers then it is more likely that they will be allocated
                // in non overlapping way with first compute op inputs
                std::sort(opBuffers.begin(), opBuffers.end(), [&](mlir::Value a, mlir::Value b) {
                    const auto aIt = _classifier.valueToRecord.find(a);
                    const auto bIt = _classifier.valueToRecord.find(b);
                    VPUX_THROW_WHEN(aIt == _classifier.valueToRecord.end() || bIt == _classifier.valueToRecord.end(),
                                    "Buffer has no classifier record (op={0})", opPos);
                    return _classifier.buffers[aIt->second].lastUseOp > _classifier.buffers[bIt->second].lastUseOp;
                });
            }
            // Add input buffer only if it was previously spilled. Input buffers which are
            // not produced as part of a loop body are allocated outside of this allocator
            // This is done after previous sorting step as priority is for having latest buffers
            // to be allocated first to improve likelihood of no-overlap of last buffers with body inputs
            for (auto inBuf : info.inBuffers) {
                if (scanHandler.wasEverSpilled(inBuf) || persistentChangedToTemporary.contains(inBuf)) {
                    opBuffers.push_back(inBuf);
                }
            }

            // In case of last-compute overlap enabled and scheduling operation which produces inputs for last compute
            // operation there is a possibility to rerun scheduling of this op in case first attempt to co-allocate
            // last-compute input and output buffers alongside this op's own outputs fails and requires spilling
            bool retrySchedulingThisOp = false;

            // Allocate input and output buffers. Check if there were already allocated if they were output
            // of previous operations or spill read them if they were evicted before
            for (auto opBuf : opBuffers) {
                const auto recIt = _classifier.valueToRecord.find(opBuf);
                VPUX_THROW_WHEN(recIt == _classifier.valueToRecord.end(), "Buffer has no classifier record (op={0})",
                                opPos);
                const auto category = scanHandler.getCategory(opBuf);
                if (category == BufferCategory::PERSISTENT_CANDIDATE && !scanHandler.wasEverSpilled(opBuf)) {
                    // Persistent: address is owned by the outer scheduler,
                    // no per-op allocation entry needed.
                    _log.trace("Op {0} skip persistent value={1}", opPos, opBuf);
                    continue;
                }
                if (liveTemporary.count(opBuf) != 0) {
                    _log.trace("Op {0} buffer already alive, value={1}", opPos, opBuf);
                    continue;
                }

                // Last-compute overlap: for last-compute buffers pass
                // first-compute input ranges as excluded so pipelined iterations
                // can overlap. tryAllocTemporary internally falls back to a plain
                // allocation if the overlap-aware attempt fails.
                const ArrayRef<ExcludedRangeOffsetAndSize> extraExcludeRanges =
                        isSchedOpWithLastComputeOverlapEnabled &&
                                        (lastComputeOpInBufs.contains(opBuf) || lastComputeOpOutBufs.contains(opBuf))
                                ? ArrayRef<ExcludedRangeOffsetAndSize>(firstInputExcludedRanges)
                                : ArrayRef<ExcludedRangeOffsetAndSize>{};

                AddressType addr = tryAllocTemporary(opBuf, persistentFloor, extraExcludeRanges);

                // Tentative extended attempt bails on any spill need — the whole
                // attempt is redone without the extension.
                if (addr == InvalidAddress && isSchedOpWithLastComputeOverlapEnabled) {
                    _log.trace("Op {0} tentative attempt cannot place value={1} without spill — retry scheduling",
                               opPos, opBuf);
                    retrySchedulingThisOp = true;
                    break;
                }

                // If allocation failed give back the memory reserved by prefetches first. Those
                // buffers carry no data yet, so handing their range back is free — unlike a
                // persistent eviction or a temporary spill, which both cost extra DMA traffic.
                while (addr == InvalidAddress &&
                       cancelPendingPrefetch(pendingPrefetch, liveTemporary, opPos, committedHighWater, result)) {
                    addr = tryAllocTemporary(opBuf, persistentFloor);
                }

                // If allocation failed try to spill to get more available memory and retry
                // TODO: Unify logic for spilling temporary and persistent buffers. There are possible
                // improvements here as it is not guaranteed that spilling persistend buffers will be better than
                // spilling temporary ones, especially if its cost is small or can be parallelized with compute
                //
                // Skipped with per-executor pools: evicting a persistent only lowers the
                // persistent zone, which does not grow any pool, so the retry would fail
                // again and the eviction would be pure loss.
                while (!usePools && addr == InvalidAddress &&
                       findAndSpillPersistentBuffer(result, entry, opPos, info.inBuffers, info.outBuffers,
                                                    admittedPersistentCand, reservedSize, persistentFloor,
                                                    committedHighWater)) {
                    addr = tryAllocTemporary(opBuf, persistentFloor);
                }

                if (addr == InvalidAddress) {
                    while (addr == InvalidAddress &&
                           findAndSpillTemporaryBuffer(opBuf, entry, opPos, info.inBuffers, info.outBuffers,
                                                       liveTemporary, speculativeReservations, pendingPrefetch,
                                                       result)) {
                        addr = tryAllocTemporary(opBuf, persistentFloor);
                    }
                }

                if (addr == InvalidAddress) {
                    // After spilling of all buffers no new op could be scheduled — infeasible under current strategy
                    // parameters.
                    result.persistentReservedBytes = reservedSize;
                    result.stats.persistentRetained = admittedPersistentCand.size();
                    result.peakUsedBytes =
                            reservedSize + effectiveTemporaryHighWater(committedHighWater, pendingPrefetch);
                    if (_log.isActive(LogLevel::Trace) && isDeveloperBuild()) {
                        result.peakLiveTemporaryBytes =
                                computeTruePeakConcurrentBytes(result.iterationSchedule, _classifier, _log);
                    }
                    _log.trace("Infeasible at op {0} (peakUsed={1}, limit={2})", opPos, result.peakUsedBytes,
                               _memoryLimit);
                    return result;  // feasible=false
                }
                // After buffer was allocated successfully update schedule entry allocation data
                liveTemporary.insert(opBuf);
                if (speculativeAttemptBuffers.contains(opBuf) && !producedBuffers.contains(opBuf)) {
                    speculativeReservations.insert(opBuf);
                }
                entry.allocations.push_back({opBuf, addr});
                const auto recSize = _classifier.buffers[recIt->second].size;
                committedHighWater = std::max(committedHighWater, addr + recSize);
                if (firstInputBufsSet.contains(opBuf)) {
                    firstInputExcludedRanges.push_back({addr, recSize});
                }
                _log.trace("Op {0} emit allocation value={1} addr={2} size={3} highWater={4}", opPos, opBuf, addr,
                           recSize, effectiveTemporaryHighWater(committedHighWater, pendingPrefetch));
            }

            if (!retrySchedulingThisOp) {
                break;
            }

            // Undo tentative-attempt allocations in case first attempt failed
            // so that retry is possible
            for (size_t i = allocsSize; i < entry.allocations.size(); ++i) {
                const auto val = entry.allocations[i].first;
                scanHandler.markAsDead(val);
                liveTemporary.erase(val);
                speculativeReservations.erase(val);
            }
            _linearScan.freeDeadRanges();
            entry.allocations.resize(allocsSize);
            firstInputExcludedRanges.resize(excludedRangesSize);
            committedHighWater = committedHighWaterSnapshot;
            // On next iteration try again without the overlap-aware extension. The op's own outputs will be allocated,
            // but the last-compute in/out buffers will be skipped. This is a fallback attempt.
            isSchedOpWithLastComputeOverlapEnabled = false;
        }

        // An early reservation becomes a real allocation once its producer is
        // scheduled; subsequent eviction must therefore spill its contents.
        for (auto outBuf : info.outBuffers) {
            speculativeReservations.erase(outBuf);
            producedBuffers.insert(outBuf);
        }

        // Prefetch: this op is fully scheduled and its buffers are still live, so
        // any range reserved now cannot conflict with them. Reserving ranges for
        // the next COMPUTE op's DATA_IN buffers here is what lets their DMAs
        // overlap with this op instead of reusing the ranges it releases.
        if (isPrefetchEnabled && !prefetchCandidates[opPos].empty()) {
            prefetchNextComputeInputs(opPos, prefetchCandidates[opPos], persistentFloor, overlapSensitiveBufs,
                                      firstInputExcludedRanges, liveTemporary, pendingPrefetch, committedHighWater,
                                      result);
        }

        _log = _log.unnest();

        _log.trace("Op {0} schedule entry ready (allocs={1}, deallocs={2}, liveTemporary={3})", opPos,
                   entry.allocations.size(), entry.deallocations.size(), liveTemporary.size());
        result.iterationSchedule.push_back(std::move(entry));
    }

    // Every prefetch targets a DATA_IN op of the same iteration, so the loop above
    // must have reached each producer and emitted (or cancelled) its allocation.
    VPUX_THROW_UNLESS(pendingPrefetch.empty(), "{0} prefetched buffer(s) left without an allocation entry",
                      pendingPrefetch.size());

    // Confirmed persistents flow into sharedExternalBuffers in deterministic
    // (admitted-order) sequence
    for (const auto& rec : admittedPersistentCand) {
        VPUX_THROW_WHEN(scanHandler.wasEverSpilled(rec.rootValue), "Admitted persistent was spilled (value={0})",
                        rec.rootValue);
        result.sharedExternalBuffers.insert(rec.rootValue);

        // If this persistent is an explicit-external template anchor, also
        // forward all iteration-equivalent SSA values. This preserves group
        // information for downstream schedulers that operate on fully
        // replicated per-iteration values.
        const auto recIt = _classifier.valueToRecord.find(rec.rootValue);
        if (recIt != _classifier.valueToRecord.end()) {
            const auto templateIdx = recIt->second;

            const auto groupIt = llvm::find_if(_classifier.explicitExternalGroups, [&](const auto& group) {
                return group.templateBufferIdx == templateIdx;
            });

            if (groupIt != _classifier.explicitExternalGroups.end()) {
                for (auto iterVal : groupIt->iterationValues) {
                    result.sharedExternalBuffers.insert(iterVal);
                }
            }
        }

        _log.trace("Final sharedExternal add persistent value={0}", rec.rootValue);
    }

    result.feasible = true;
    result.stats.persistentRetained = admittedPersistentCand.size();
    result.persistentReservedBytes = reservedSize;
    // No prefetch is pending at this point, so the committed mark is the final one
    result.peakUsedBytes = reservedSize + committedHighWater;
    if (_log.isActive(LogLevel::Trace) && isDeveloperBuild()) {
        result.peakLiveTemporaryBytes = computeTruePeakConcurrentBytes(result.iterationSchedule, _classifier, _log);
    }

    if (_params.separateDpuAndShvDoubleBuffering ==
        VfSchedStrategyDescriptor::SeparateDpuAndShvDoubleBuffering::ENABLED) {
        size_t carryOverPoolsSize = 0;
        size_t carryOverPoolBase = std::numeric_limits<size_t>::max();
        for (const auto& pool : _executorPools) {
            if (pool.executor.has_value()) {
                result.executorKindToPoolRanges[pool.executor.value()].push_back(pool.window);
            } else {
                // if executor is not assigned its carry over pool
                carryOverPoolsSize += pool.window.end - pool.window.begin;
                carryOverPoolBase = std::min(carryOverPoolBase, pool.window.begin);
            }
        }
        if (carryOverPoolsSize > 0) {
            result.executorKindToPoolRanges[config::ExecutorKind::UNKNOWN].push_back(
                    {carryOverPoolBase, carryOverPoolBase + carryOverPoolsSize});
        }
    }

    VPUX_THROW_WHEN(result.peakUsedBytes > _memoryLimit,
                    "VfAllocateLinear: peakUsed {0} exceeds memoryLimit {1} — invariant violation",
                    result.peakUsedBytes, _memoryLimit);

    _log.trace("Done (feasible={0}, iterationEntries={1}, reserved={2}, peakUsed={3}, sharedExt={4}, "
               "spilledBuffers={5}, temporaryHighWater={6} vs truePeakConcurrentBytes={7} (fragmentation={8}))",
               result.feasible, result.iterationSchedule.size(), result.persistentReservedBytes, result.peakUsedBytes,
               result.sharedExternalBuffers.size(), result.spilledBuffers.size(), committedHighWater,
               result.peakLiveTemporaryBytes,
               static_cast<int64_t>(committedHighWater) - static_cast<int64_t>(result.peakLiveTemporaryBytes));

    return result;
}

// Schedules which can use SHV and DPU double buffering config
bool vpux::isScheduleApprovedForDpuAndShvDoubleBuffering(const ComputeRegion& region) {
    if (region.schedulingLoop == nullptr || region.schedulingLoop->loopBodies.empty()) {
        return false;
    }

    const auto& templateBody = region.schedulingLoop->loopBodies.front();
    size_t dpuComputeCount = 0;
    size_t shvComputeCount = 0;
    for (const auto& info : templateBody) {
        if (info.allocationType != AllocationType::COMPUTE) {
            continue;
        }

        switch (info.queueType.type) {
        case config::ExecutorKind::DPU:
            ++dpuComputeCount;
            break;
        case config::ExecutorKind::SHAVE_ACT:
            ++shvComputeCount;
            break;
        default:
            return false;
        }
    }

    return dpuComputeCount > 0 && shvComputeCount > 0;
}
