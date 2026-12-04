//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/utils/partitioner.hpp"

#include "vpux/utils/core/helper_macros.hpp"
#include "vpux/utils/core/numeric.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

#include <cassert>

using namespace vpux;

namespace {

class PartitionerValidator final {
public:
    explicit PartitionerValidator(const Partitioner& p): _p(p) {
        validate();
    }
    PartitionerValidator(const PartitionerValidator& other) = delete;
    PartitionerValidator& operator=(const PartitionerValidator&) = delete;
    ~PartitionerValidator() {
        validate();
    }

    void validate() const {
#ifndef NDEBUG
        const auto& gaps = _p.gaps();
        for (size_t i = 0; i < gaps.size(); ++i) {
            auto& g = gaps[i];

            assert(g.begin != InvalidAddress);
            assert(g.end != InvalidAddress);
            assert(g.end > g.begin);

            if (i != 0) {
                assert(g.begin >= gaps[i - 1].end);
            }
        }
#endif
    }

    void checkNewGap(AddressType addr, AddressType size) const {
        VPUX_UNUSED(addr);
        VPUX_UNUSED(size);

#ifndef NDEBUG
        for (const auto& gap : _p.gaps()) {
            assert(!Partitioner::intersects(addr, size, gap.begin, gap.size()));
        }
#else
        VPUX_UNUSED(_p);
#endif
    }

private:
    const Partitioner& _p;
};

}  // namespace

vpux::Partitioner::Partitioner(AddressType totalSize): _totalSize(totalSize) {
    assert(_totalSize > 0);
    _gaps.push_back({0, _totalSize});
}

AddressType vpux::Partitioner::alloc(AddressType size, AddressType alignment, Direction dir) {
    return allocInRange(size, wholeRange(), alignment, dir);
}

AddressType vpux::Partitioner::allocInRange(AddressType size, Range range, AddressType alignment, Direction dir) {
    assert(size > 0);
    assert(alignment > 0);
    assert(range.begin < range.end);
    assert(range.end <= _totalSize);

    const PartitionerValidator v(*this);

    return chooseMinimalGap(size, alignment, dir, range);
}

void vpux::Partitioner::allocFixed(AddressType addr, AddressType size) {
    assert(addr != InvalidAddress);
    assert(size > 0);
    assert(addr + size <= _totalSize);
    assert(!_gaps.empty());

    const PartitionerValidator v(*this);

    auto it = std::lower_bound(_gaps.begin(), _gaps.end(), Gap{addr, 0}, [](const Gap& g1, const Gap& g2) {
        return g1.begin < g2.begin;
    });

    const bool hasEq = (it != _gaps.end() && it->begin == addr);

    if (hasEq) {
        auto& elem = *it;
        assert(elem.size() >= size);  // client is aware of this demand

        if (elem.size() == size) {
            _gaps.erase(it);
        } else {
            elem.begin += size;
        }
    } else {
        assert(it != _gaps.begin());
        --it;

        auto& elem = *it;
        const auto end = addr + size;

        assert(elem.begin < addr);
        assert(elem.end >= end);

        if (elem.end == end) {
            elem.end = addr;
        } else {
            assert(elem.end >= end);

            const auto tailSize = elem.end - end;
            assert(tailSize > 0);

            elem.end = addr;
            _gaps.insert(it + 1, Gap{end, end + tailSize});
        }
    }
}

void vpux::Partitioner::free(AddressType addr, AddressType size) {
    assert(addr != InvalidAddress);
    assert(size > 0);

    const PartitionerValidator v(*this);

    v.checkNewGap(addr, size);

    const auto end = addr + size;
    if (_gaps.empty()) {
        _gaps.push_back(Gap{addr, end});
        return;
    }

    const auto prepend = [](Gap& gap, AddressType addr, AddressType size) {
        VPUX_UNUSED(addr);

        assert((addr + size) == gap.begin);
        assert(gap.begin >= size);

        gap.begin -= size;
    };
    const auto append = [](Gap& gap, AddressType addr, AddressType size) {
        VPUX_UNUSED(addr);

        assert(addr == gap.end);

        gap.end += size;
    };

    auto& firstGap = _gaps.front();
    if (end == firstGap.begin) {
        prepend(firstGap, addr, size);
        return;
    } else if (end < firstGap.begin) {
        _gaps.insert(_gaps.begin(), Gap{addr, end});
        return;
    }

    for (size_t i = 0; i < _gaps.size() - 1; ++i) {
        auto& gap = _gaps[i];
        auto& nextGap = _gaps[i + 1];

        if (addr >= gap.end) {
            if (end <= nextGap.begin) {
                if (addr == gap.end) {
                    if (end == nextGap.begin) {
                        append(gap, addr, size + nextGap.size());
                        _gaps.erase(_gaps.begin() + static_cast<ptrdiff_t>(i + 1));
                    } else {
                        append(gap, addr, size);
                    }
                } else if (end == nextGap.begin) {
                    prepend(nextGap, addr, size);
                } else {
                    _gaps.insert(_gaps.begin() + static_cast<ptrdiff_t>(i + 1), Gap{addr, end});
                }

                return;
            }
        }
    }

    auto& lastGap = _gaps.back();
    if (end < lastGap.begin) {
        _gaps.insert(_gaps.begin() + static_cast<ptrdiff_t>(_gaps.size() - 1), Gap{addr, end});
    } else if (end == lastGap.begin) {
        prepend(lastGap, addr, size);
    } else if (addr == lastGap.end) {
        append(lastGap, addr, size);
    } else {
        _gaps.push_back(Gap{addr, end});
    }
}

AddressType vpux::Partitioner::totalFreeSize() const {
    return std::accumulate(_gaps.begin(), _gaps.end(), AddressType{0}, [](AddressType res, const Gap& g) {
        return res + g.size();
    });
}

AddressType vpux::Partitioner::maxFreeSize() const {
    return std::accumulate(_gaps.begin(), _gaps.end(), AddressType{0}, [](AddressType res, const Gap& g) {
        return std::max(res, g.size());
    });
}

AddressType vpux::Partitioner::getAddrFromGap(size_t pos, AddressType size, AddressType alignment, Direction dir,
                                              Range range) {
    const auto& g = _gaps[pos];

    // Only the portion of the gap which lies inside the requested range is usable
    const auto begin = std::max(g.begin, range.begin);
    const auto end = std::min(g.end, range.end);

    if (begin >= end || (end - begin) < size) {
        return InvalidAddress;
    }

    if (dir == Direction::Up) {
        const auto alignedBegin = alignValUp(begin, alignment);

        if ((alignedBegin + size) > end) {
            return InvalidAddress;
        }

        return alignedBegin;
    } else {
        auto alignedBegin = alignValUp(end - size, alignment);

        if ((alignedBegin + size) > end) {
            if (begin + alignment > alignedBegin) {
                return InvalidAddress;
            }

            alignedBegin -= alignment;
        }

        if ((alignedBegin + size) > end) {
            return InvalidAddress;
        }

        return alignedBegin;
    }
}

AddressType vpux::Partitioner::useGap(size_t pos, AddressType alignedBegin, AddressType size) {
    auto& g = _gaps[pos];

    assert(alignedBegin >= g.begin);
    assert(alignedBegin + size <= g.end);

    const auto newGapLeft = alignedBegin - g.begin;
    const auto newGapRight = g.end - (alignedBegin + size);

    if (bool allocFitsExactlyIntoThisGap = (newGapLeft == 0 && newGapRight == 0); allocFitsExactlyIntoThisGap) {
        _gaps.erase(_gaps.begin() + static_cast<ptrdiff_t>(pos));
    } else if (bool allocIsAdjacentToRightBorder = (newGapLeft > 0 && newGapRight == 0); allocIsAdjacentToRightBorder) {
        g.end = alignedBegin;
    } else if (bool allocIsAdjacentToLeftBorder = (newGapLeft == 0 && newGapRight > 0); allocIsAdjacentToLeftBorder) {
        g.begin = alignedBegin + size;
    } else {  // add new gap
        const auto origBegin = g.begin;
        g.begin = alignedBegin + size;
        _gaps.insert(_gaps.begin() + static_cast<ptrdiff_t>(pos), Gap{origBegin, alignedBegin});
    }

    return alignedBegin;
}

AddressType vpux::Partitioner::chooseMinimalGap(AddressType size, AddressType alignment, Direction dir, Range range) {
    if (_gaps.empty()) {
        return InvalidAddress;
    }

    // Gaps entirely outside of the requested range cannot host the buffer at all.
    // As gaps are sorted and disjoint, the ones overlapping the range form a
    // contiguous index interval [firstInd, lastInd].
    size_t firstInd = 0;
    size_t lastInd = 0;
    bool hasOverlap = false;
    for (size_t i = 0; i < _gaps.size(); ++i) {
        if (_gaps[i].end <= range.begin) {
            continue;
        }
        if (_gaps[i].begin >= range.end) {
            break;
        }
        if (!hasOverlap) {
            firstInd = i;
            hasOverlap = true;
        }
        lastInd = i;
    }

    if (!hasOverlap) {
        return InvalidAddress;
    }

    // The last gap in current direction has the lowest priority,
    // it is checked only if there is no other suitable gap.
    const auto lowestPriorityInd = (dir == Direction::Up) ? lastInd : firstInd;

    int minGapInd = -1;
    auto minGapSize = std::numeric_limits<AddressType>::max();

    // Gap sizes are compared by their usable (in-range) portion only.
    const auto usableSize = [&](size_t i) {
        return std::min(_gaps[i].end, range.end) - std::max(_gaps[i].begin, range.begin);
    };

    const auto considerGap = [&](size_t i) {
        if (i == lowestPriorityInd) {
            return;
        }

        const auto alignedBegin = getAddrFromGap(i, size, alignment, dir, range);
        if (alignedBegin == InvalidAddress) {
            return;
        }

        const auto gapUsableSize = usableSize(i);
        if (gapUsableSize < minGapSize) {
            minGapInd = static_cast<int>(i);
            minGapSize = gapUsableSize;
        }
    };

    if (dir == Direction::Up) {
        for (size_t i = firstInd; i <= lastInd; ++i) {
            considerGap(i);
        }
    } else {
        for (size_t i = lastInd + 1; i-- > firstInd;) {
            considerGap(i);
        }
    }

    if (minGapInd == -1) {
        const auto alignedBegin = getAddrFromGap(lowestPriorityInd, size, alignment, dir, range);
        if (alignedBegin != InvalidAddress) {
            minGapInd = static_cast<int>(lowestPriorityInd);
        }
    }

    if (minGapInd != -1) {
        const auto alignedBegin = getAddrFromGap(static_cast<size_t>(minGapInd), size, alignment, dir, range);
        return useGap(static_cast<size_t>(minGapInd), alignedBegin, size);
    }

    return InvalidAddress;
}

bool vpux::Partitioner::intersects(AddressType addr1, AddressType size1, AddressType addr2, AddressType size2) {
    assert(size1 > 0);
    assert(size2 > 0);

    const auto end1 = addr1 + size1;
    const auto end2 = addr2 + size2;

    const auto inRange = [](AddressType begin, AddressType end, AddressType val) {
        return val >= begin && val < end;
    };

    return inRange(addr1, end1, addr2) || inRange(addr1, end1, end2 - 1) || inRange(addr2, end2, addr1) ||
           inRange(addr2, end2, end1 - 1);
}
