//
// Copyright (C) 2024-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/vertical_fusion/vertical_fusion_pipeline_container.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops_interfaces.hpp"

using namespace vpux;
using namespace VPU;

config::ExecutorKind getExecutorByOperation(mlir::Operation* operation) {
    if (operation == nullptr) {
        return config::ExecutorKind::DMA_NN;
    }

    return mlir::isa<SWOpInterface>(operation) ? config::ExecutorKind::SHAVE_ACT : config::ExecutorKind::DPU;
}

TimelineInterval::TimelineInterval(StrategyCost begin, StrategyCost end, mlir::Location location,
                                   mlir::Operation* operation, int64_t index, bool isLastInPipeline /*false*/,
                                   std::optional<config::ExecutorKind> executor /*std::nullopt*/)
        : _mBegin(begin),
          _mEnd(end),
          _mLoc(location),
          _mOperation(operation),
          _mIndex(index),
          _mIsLastInPipeline(isLastInPipeline) {
    _mExecutor = executor.value_or(getExecutorByOperation(operation));
}

void VFLinearContainer::addOperation(mlir::Operation* operation, int64_t index, const StrategyCost& begin,
                                     const StrategyCost& duration) {
    setPlaceInTimeline(operation, index, begin, duration, false);
}

void VFLinearContainer::addDMA(mlir::Operation* operation, int64_t index, const StrategyCost begin,
                               const StrategyCost& duration) {
    setPlaceInTimeline(operation, index, begin, duration, true);
}

void VFLinearContainer::setPlaceInTimeline(mlir::Operation* operation, int64_t index, const StrategyCost& begin,
                                           const StrategyCost& duration, bool isDMA) {
    _containerMapper.emplace_back(begin, begin + duration, operation->getLoc(), isDMA ? nullptr : operation, index,
                                  isDMA);
    if (!_lastInterval.has_value() || _lastInterval.value()._mEnd < begin + duration) {
        _lastInterval = _containerMapper.back();
    }
}

StrategyCost VFLinearContainer::maxCost() const {
    if (!_lastInterval.has_value()) {
        return 0;
    }
    return _lastInterval.value()._mEnd;
}

bool VFLinearContainer::isEmpty() const {
    return _containerMapper.empty();
}

void VFLinearContainer::invalidate() {
    _containerMapper.clear();
    _lastInterval = std::nullopt;
}

SmallVector<TimelineInterval> VFLinearContainer::getAllIntervals() const {
    return _containerMapper;
}

VFPipelineContainer::VFPipelineContainer(bool prefetchDMAWithinTile): _prefetchDMAWithinTile(prefetchDMAWithinTile) {
}

bool VFPipelineContainer::setPlaceInTimeline(mlir::Location location, mlir::Operation* operation, int64_t index,
                                             const StrategyCost& cost, const bool isLast, const bool prefetchWithinTile,
                                             const bool independentOfTile,
                                             std::optional<config::ExecutorKind> executorOverride) {
    if (cost == 0) {
        return false;
    }

    const auto tileStart = _tileStarts.lookup(index);

    if (_containerMapper.empty()) {
        appendInterval(tileStart, tileStart + cost, location, operation, index, isLast, executorOverride);
        _lastInterval = _containerMapper.back();
        return true;
    }

    if (!_lastInterval.has_value()) {
        return false;
    }

    auto executor = executorOverride.value_or(getExecutorByOperation(operation));
    auto reversedContainer = llvm::reverse(_containerMapper);
    auto foundExecutor = llvm::find_if(reversedContainer, [&](const auto& item) {
        return item._mExecutor == executor;
    });

    if (_lastInterval.value()._mIndex == index) {
        // add further to the timeline
        auto lastEnd = _lastInterval.value()._mEnd;
        if (!isLast && prefetchWithinTile && executor == config::ExecutorKind::DMA_NN &&
            foundExecutor != reversedContainer.end()) {
            lastEnd = foundExecutor->_mEnd;
        }
        lastEnd = std::max(lastEnd, tileStart);
        appendInterval(lastEnd, lastEnd + cost, location, operation, index, isLast, executorOverride);
        if (lastEnd + cost >= _lastInterval.value()._mEnd) {
            _lastInterval = _containerMapper.back();
        }
        return true;
    }

    // else try to pipeline
    auto foundByIndex = llvm::find_if(reversedContainer, [&](const auto& item) {
        return item._mIndex == index;
    });

    if (foundExecutor == reversedContainer.end() && foundByIndex == reversedContainer.end()) {
        return false;
    }

    // DMA of VF inputs does not depend on the previous operations of the tile, it waits only for the DMA engine
    const auto isIndependentDMA = independentOfTile && !isLast && executor == config::ExecutorKind::DMA_NN &&
                                  foundExecutor != reversedContainer.end();

    auto lastEnd = std::numeric_limits<StrategyCost>::min();
    if (foundExecutor != reversedContainer.end()) {
        lastEnd = std::max(lastEnd, foundExecutor->_mEnd);
        if (!isLast && foundExecutor->_mIsLastInPipeline) {
            foundExecutor = llvm::find_if(reversedContainer, [&](auto item) {
                return !item._mIsLastInPipeline && item._mExecutor == executor;
            });
            if (foundExecutor != reversedContainer.end()) {
                lastEnd = std::min(lastEnd, foundExecutor->_mEnd);
            }
        }
    }
    if (!isIndependentDMA && foundByIndex != reversedContainer.end()) {
        // the latest end among the intervals of the tile, independent DMA may be placed before the previous operation
        lastEnd = std::max(lastEnd, getLastIntervalEnd(index).value_or(foundByIndex->_mEnd));
    }
    lastEnd = std::max(lastEnd, tileStart);

    if (lastEnd + cost >= _lastInterval.value()._mEnd) {
        appendInterval(lastEnd, lastEnd + cost, location, operation, index, isLast, executorOverride);
        _lastInterval = _containerMapper.back();
        return true;
    }

    appendInterval(lastEnd, lastEnd + cost, location, operation, index, isLast, executorOverride);
    return true;
}

std::optional<int64_t> VFPipelineContainer::getLastIntervalIndex() const {
    if (!_lastInterval.has_value()) {
        return std::nullopt;
    }

    return _lastInterval.value()._mIndex;
}

std::optional<StrategyCost> VFPipelineContainer::getLastIntervalEnd(int64_t index) const {
    auto foundTile = _tileEnds.find(index);
    if (foundTile == _tileEnds.end()) {
        return std::nullopt;
    }
    return foundTile->second;
}

void VFPipelineContainer::appendInterval(StrategyCost begin, StrategyCost end, mlir::Location location,
                                         mlir::Operation* operation, int64_t index, bool isLast,
                                         std::optional<config::ExecutorKind> executor) {
    _containerMapper.emplace_back(begin, end, location, operation, index, isLast, executor);
    auto& tileEnd = _tileEnds[index];
    tileEnd = std::max(tileEnd, end);
}

SmallVector<std::pair<int64_t, mlir::Operation*>> VFPipelineContainer::getTimeLine() const {
    SmallVector<std::pair<int64_t, mlir::Operation*>> result;

    const auto filterOperation = [](auto& value) {
        return value._mOperation != nullptr;
    };

    const auto transformOperation = [](auto& value) {
        return std::make_pair(value._mIndex, value._mOperation);
    };

    llvm::transform(_containerMapper | filtered(filterOperation), std::back_inserter(result), transformOperation);

    return result;
}

bool VFPipelineContainer::isPipelineAvailable(int64_t index, mlir::Operation* operation, StrategyCost cost) const {
    if (!_lastInterval.has_value()) {
        return false;
    }

    if (_lastInterval.value()._mIndex == index) {
        return false;
    }

    auto executor = getExecutorByOperation(operation);
    if (_lastInterval.value()._mExecutor == executor) {
        return false;
    }

    auto foundExecutor = llvm::find_if(_containerMapper | reversed, [&](auto item) {
        return item._mExecutor == executor;
    });

    if (foundExecutor == _containerMapper.rend()) {
        return false;
    }

    return foundExecutor->_mEnd + cost <= _lastInterval.value()._mEnd;
}

SmallVector<TimelineInterval> VFPipelineContainer::getAllIntervals() const {
    return _containerMapper;
}

StrategyCost VFPipelineContainer::getPrefetchAvailability() const {
    if (!_lastInterval.has_value()) {
        return 0;
    }

    auto foundExecutor = llvm::find_if(_containerMapper | reversed, [](auto item) {
        return item._mExecutor == config::ExecutorKind::DMA_NN;
    });

    auto currentCost = maxCost();
    auto prefetchedCost = 0;
    if (foundExecutor != _containerMapper.rend()) {
        prefetchedCost = foundExecutor->_mEnd;
    }

    return currentCost - prefetchedCost;
}

bool VFPipelineContainer::addOperation(mlir::Operation* operation, int64_t index, const StrategyCost& cost) {
    return setPlaceInTimeline(operation->getLoc(), operation, index, cost, false, false, false);
}

bool VFPipelineContainer::addDMA(mlir::Operation* operation, int64_t index, const StrategyCost& cost,
                                 const bool isLast) {
    return setPlaceInTimeline(operation->getLoc(), nullptr, index, cost, isLast, _prefetchDMAWithinTile, false);
}

bool VFPipelineContainer::addPrefetchDMA(mlir::Operation* operation, int64_t index, const StrategyCost& cost) {
    return setPlaceInTimeline(operation->getLoc(), nullptr, index, cost, false, true, true);
}

bool VFPipelineContainer::addDMAOperation(mlir::Operation* operation, int64_t index, const StrategyCost& cost,
                                          bool independentOfTile) {
    return setPlaceInTimeline(operation->getLoc(), operation, index, cost, false, independentOfTile, independentOfTile,
                              config::ExecutorKind::DMA_NN);
}

void VFPipelineContainer::addTimelineMarker(mlir::Operation* operation, int64_t index) {
    // the marker has no executor and duration, it is not taken into account for the placement of other intervals
    const auto time = getLastIntervalEnd(index).value_or(0);
    _containerMapper.emplace_back(time, time, operation->getLoc(), operation, index, false,
                                  config::ExecutorKind::UNKNOWN);
}

void VFPipelineContainer::setTileStart(int64_t index, StrategyCost time) {
    auto& tileStart = _tileStarts[index];
    tileStart = std::max(tileStart, time);
}

StrategyCost VFPipelineContainer::maxCost() const {
    if (!_lastInterval.has_value()) {
        return 0;
    }
    return _lastInterval.value()._mEnd;
}
