//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "vpux/compiler/dialect/VPU/utils/strategy_manager/operation_strategies.hpp"
#include "vpux/utils/core/small_vector.hpp"

#include <llvm/ADT/DenseMap.h>
#include <mlir/IR/Location.h>
#include <mlir/IR/Operation.h>
#include <optional>

namespace vpux {
namespace VPU {

/*
Interval for operation in the timeline
Constructed based on its cost
*/
struct TimelineInterval {
    TimelineInterval(StrategyCost begin, StrategyCost end, mlir::Location location, mlir::Operation* operation,
                     int64_t index, bool isLastInPipeline = false,
                     std::optional<config::ExecutorKind> executor = std::nullopt);
    StrategyCost _mBegin = 0;
    StrategyCost _mEnd = 0;

    mlir::Location _mLoc = nullptr;
    mlir::Operation* _mOperation = nullptr;
    int64_t _mIndex = 0;
    config::ExecutorKind _mExecutor;
    bool _mIsLastInPipeline = false;
};

/*
VF Linear container
*/
class VFLinearContainer {
public:
    VFLinearContainer() = default;

    // add new operation to the container
    void addOperation(mlir::Operation* operation, int64_t index, const StrategyCost& begin,
                      const StrategyCost& duration);

    // add new operation DMA to the container
    void addDMA(mlir::Operation* operation, int64_t index, const StrategyCost begin, const StrategyCost& duration);

    // get all time intervals
    SmallVector<TimelineInterval> getAllIntervals() const;

    // get max cost of operations from the container
    StrategyCost maxCost() const;

    // invalidate time intervals
    void invalidate();

    // is empty
    bool isEmpty() const;

private:
    // insert operation into the timeline
    void setPlaceInTimeline(mlir::Operation* operation, int64_t index, const StrategyCost& begin,
                            const StrategyCost& duration, bool isDMA);

    // timeline intervals
    SmallVector<TimelineInterval> _containerMapper;

    // last interval in the timeline with biggest end value
    std::optional<TimelineInterval> _lastInterval = std::nullopt;
};

/*
Vf pipelining container
Pipelining is based on cost and intervals of operations
*/
class VFPipelineContainer {
public:
    // prefetchDMAWithinTile allows a transfer to start as soon as the DMA engine is free instead of waiting for the
    // previously placed operation of the same tile
    explicit VFPipelineContainer(bool prefetchDMAWithinTile = false);

    // add new operation to the container to be pipelined with current ones
    bool addOperation(mlir::Operation* operation, int64_t index, const StrategyCost& cost);
    bool addDMA(mlir::Operation* operation, int64_t index, const StrategyCost& cost, const bool isLast = false);

    // add DMA of VF inputs from DDR, it does not depend on previous operations of the same tile
    // and starts as soon as the DMA engine is free, also for the tile pipelined with the current one
    bool addPrefetchDMA(mlir::Operation* operation, int64_t index, const StrategyCost& cost);

    // add operation executed by the DMA engine, e.g. SW operation lowered to DMA
    // independentOfTile - the operation reads only VF inputs and waits only for the DMA engine
    bool addDMAOperation(mlir::Operation* operation, int64_t index, const StrategyCost& cost, bool independentOfTile);

    // add operation to the order of the timeline without duration, e.g. operation which result is reused from the
    // previous tile, it does not affect the placement of other operations
    void addTimelineMarker(mlir::Operation* operation, int64_t index);

    // operations of the tile, including DMA of VF inputs, are not placed earlier than the time,
    // e.g. the tile waits until previous tiles release CMX for its buffers
    void setTileStart(int64_t index, StrategyCost time);

    // get max cost of operations from the container
    StrategyCost maxCost() const;

    // getAvailable size for prefetching
    StrategyCost getPrefetchAvailability() const;

    // get the order of operation
    SmallVector<std::pair<int64_t, mlir::Operation*>> getTimeLine() const;

    // get index of last interval
    std::optional<int64_t> getLastIntervalIndex() const;

    // get the latest end among the intervals placed for the tile index
    std::optional<StrategyCost> getLastIntervalEnd(int64_t index) const;

    // check if there is possibility to pipeline operation
    bool isPipelineAvailable(int64_t pipelinedIndex, mlir::Operation* operation, StrategyCost cost) const;

    // get all time intervals
    SmallVector<TimelineInterval> getAllIntervals() const;

private:
    // insert operation into the timeline
    bool setPlaceInTimeline(mlir::Location location, mlir::Operation* operation, int64_t index,
                            const StrategyCost& cost, const bool isLast, const bool prefetchWithinTile,
                            const bool independentOfTile,
                            std::optional<config::ExecutorKind> executorOverride = std::nullopt);

    // add interval to the timeline and update the end of the tile
    void appendInterval(StrategyCost begin, StrategyCost end, mlir::Location location, mlir::Operation* operation,
                        int64_t index, bool isLast, std::optional<config::ExecutorKind> executor);

    // timeline intervals
    SmallVector<TimelineInterval> _containerMapper;

    // the latest end of the intervals for each tile index
    llvm::DenseMap<int64_t, StrategyCost> _tileEnds;

    // the earliest begin of the intervals for each tile index, see setTileStart
    llvm::DenseMap<int64_t, StrategyCost> _tileStarts;

    // last interval in the timeline with biggest end value
    std::optional<TimelineInterval> _lastInterval;

    bool _prefetchDMAWithinTile = false;
};

}  // namespace VPU
}  // namespace vpux
