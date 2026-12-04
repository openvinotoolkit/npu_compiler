//
// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/sw_utils.hpp"
#include "vpux/compiler/core/tiling.hpp"
#include "vpux/compiler/dialect/Shave/IR/ops/meta-ops.hpp"
#include "vpux/compiler/dialect/VPU/IR/attributes.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/activation.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/arithmetic.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/bitwise.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/comparison.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/data_movement.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/eltwise.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/internal.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/logical.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/normalization.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/specialized.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops_interfaces.hpp"
#include "vpux/compiler/dialect/VPU/utils/distributed_tensor_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/nce_invariant.hpp"
#include "vpux/compiler/dialect/VPU/utils/permute_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/tile_utils.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/convert_to_dma_utils.hpp"
#include "vpux/compiler/dialect/config/IR/utils.hpp"
#include "vpux/compiler/utils/attributes.hpp"
#include "vpux/compiler/utils/types.hpp"

#include <llvm/ADT/TypeSwitch.h>

using namespace vpux;
using namespace VPU;

namespace {
/*
Experimental number to avoid performance drop for tiling ConvertOp. ConvertOp will have a performance drop with input
element num less than the threshold. Need to replace it with cost model when the op is supported by VPUNN.
*/
constexpr size_t TILING_THRESHOLD_FOR_CONVERT = 8192;
}  // namespace

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::MultiClusterStrategy strategy) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeightOverlapped:
        return DistributionMode::OVERLAPPED;
    case VPU::MultiClusterStrategy::SplitOverWidth:
    case VPU::MultiClusterStrategy::SplitOverHeight:
    case VPU::MultiClusterStrategy::HKSwitch:
    case VPU::MultiClusterStrategy::SplitOverKernel:
    case VPU::MultiClusterStrategy::SplitOverGroup:
    case VPU::MultiClusterStrategy::SplitOverBatch:
        return DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::InterpolateOp interpolateOp,
                                                             VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeightOverlapped:
        return (operand != interpolateOp.getInput()) ? DistributionMode::DUPLICATED : DistributionMode::OVERLAPPED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::MaxPool8Op, VPU::MultiClusterStrategy strategy) {
    if (strategy == VPU::MultiClusterStrategy::SplitOverKernel ||
        strategy == VPU::MultiClusterStrategy::SplitOverBatch) {
        return DistributionMode::SEGMENTED;
    }
    VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the activation "
               "tensor",
               strategy);
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(LSTMSequenceOp lstmSequenceOp,
                                                             MultiClusterStrategy strategy, mlir::Value operand) {
    VPUX_THROW_WHEN(
            strategy != MultiClusterStrategy::SplitOverBatch && strategy != MultiClusterStrategy::SplitOverKernel,
            "{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
            "activation tensor",
            strategy);

    if (strategy == MultiClusterStrategy::SplitOverBatch) {
        if (operand == lstmSequenceOp.getRecurrenceWeights()) {
            return DistributionMode::DUPLICATED;
        }

        if (operand == lstmSequenceOp.getBiases()) {
            return DistributionMode::DUPLICATED;
        }
    }

    if (operand == lstmSequenceOp.getSyncBuffer()) {
        return DistributionMode::DUPLICATED;
    }

    if (operand == lstmSequenceOp.getSequenceLengthData() && strategy != MultiClusterStrategy::SplitOverBatch) {
        return DistributionMode::DUPLICATED;
    }

    return DistributionMode::SEGMENTED;
}

VPU::DistributionMode vpux::VPU::getSWInputTensorDistributionMode(mlir::Operation* eltwiseOp,
                                                                  VPU::MultiClusterStrategy strategy,
                                                                  vpux::NDTypeInterface inputType) {
    auto isTileAtBroadCastAxis = [&](vpux::Dim tileAxis) {
        if (!eltwiseOp->hasAttr("auto_broadcast")) {
            return false;
        }
        const auto outputShape = getShape(eltwiseOp->getResult(0));
        const auto inputShape = inputType.getShape();
        VPUX_THROW_UNLESS(inputShape.size() == outputShape.size(),
                          "Input tensor rank {0} is mismatched with Output tensor rank {1}", inputShape.size(),
                          outputShape.size());
        return (outputShape[tileAxis] != inputShape[tileAxis]) && (inputShape[tileAxis] == 1);
    };

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return isTileAtBroadCastAxis(Dims4D::Act::W) ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return isTileAtBroadCastAxis(Dims4D::Act::H) ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return isTileAtBroadCastAxis(Dims4D::Act::C) ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::PReluOp preluOp, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value operand) {
    const auto slopeShape = getShape(preluOp.getNegativeSlope());
    const auto isSlopeInput = (operand == preluOp.getNegativeSlope());

    if (!isSlopeInput) {
        // Non-slope input: DUPLICATED for Clustering, SEGMENTED otherwise.
        return strategy == VPU::MultiClusterStrategy::Clustering ? DistributionMode::DUPLICATED
                                                                 : DistributionMode::SEGMENTED;
    }

    // For the slope: if the slope dim on the tiling axis is 1 (broadcast), the slope must be
    // DUPLICATED (it cannot be segmented on that axis). Otherwise SEGMENTED.
    auto slopeBroadcastOnAxis = [&](Dim axis) {
        return slopeShape[axis] == 1;
    };

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return slopeBroadcastOnAxis(Dims4D::Act::W) ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return slopeBroadcastOnAxis(Dims4D::Act::H) ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return slopeBroadcastOnAxis(Dims4D::Act::C) ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::DynamicDequantizeOp dynamicDequantizeOp,
                                                             VPU::MultiClusterStrategy strategy, mlir::Value operand,
                                                             vpux::NDTypeInterface inputType) {
    // Scale and Zp of DynamicDequantizeOp may need broadcast
    // Broadcast dim can't be segmented.
    auto isTileAtBroadCastAxis = [&](vpux::Dim tileAxis) {
        if (dynamicDequantizeOp.isTransposedZp(operand)) {
            tileAxis = swapActChannelAndHeight(tileAxis);
        }
        const auto inputShape = inputType.getShape();
        return (operand == dynamicDequantizeOp.getZp() || operand == dynamicDequantizeOp.getScale()) &&
               (inputShape[tileAxis] == 1);
    };

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return isTileAtBroadCastAxis(Dims4D::Act::W) ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return isTileAtBroadCastAxis(Dims4D::Act::H) ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return isTileAtBroadCastAxis(Dims4D::Act::C) ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::DetectionOutputSortOp /*op*/,
                                                             VPU::MultiClusterStrategy strategy) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return DistributionMode::SEGMENTED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::MatMulOp /*op*/, VPU::MultiClusterStrategy strategy) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return DistributionMode::SEGMENTED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::LSTMGatesOp /*op*/,
                                                             VPU::MultiClusterStrategy strategy) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::GRUGatesOp op, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value operand) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return (operand != op.getBiases()) ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::MVN1NormalizeOp op,
                                                             VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    if (operand == op.getMeanVar()) {
        if (strategy == VPU::MultiClusterStrategy::SplitOverKernel && !op.getAcrossChannels()) {
            return DistributionMode::SEGMENTED;
        }
        return DistributionMode::DUPLICATED;
    }

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverWidth:
    case VPU::MultiClusterStrategy::SplitOverHeight:
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return DistributionMode::SEGMENTED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::MVN6Op op, VPU::MultiClusterStrategy strategy,
                                                             vpux::NDTypeInterface inputType) {
    const auto curShape = inputType.getShape();
    const auto axesVec = parseIntArrayAttr<int64_t>(op.getAxesAttr());

    auto getDistribMode = [&](vpux::Dim dim) -> DistributionMode {
        if (std::find(axesVec.begin(), axesVec.end(), dim.ind()) != axesVec.end()) {
            // Cannot SEGMENT along a normalization axis
            return DistributionMode::DUPLICATED;
        }
        if (curShape[dim] == 1) {
            // Cannot SEGMENT a broadcast dim
            return DistributionMode::DUPLICATED;
        }
        return DistributionMode::SEGMENTED;
    };

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return getDistribMode(Dims4D::Act::W);
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return getDistribMode(Dims4D::Act::H);
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return getDistribMode(Dims4D::Act::C);
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::GatherOp op, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value operand) {
    // GatherOp with 4D Input, Indices, and Output. The data structures must adhere to the following configurations:
    //      Input: [BatchDimsRange, DataBeforeAxisRange, IndicesRange, DataAfterAxisRange]
    //      Indices: [BatchDimsRange, IndicesRange, 1, 1]
    // If 'SplitOverKernel' and 'SplitOverWidth' are enabled, the Input is split while Indices remain intact
    // If 'SplitOverHeight' is enabled, the Indices are split while the Input remains intact
    const auto isIndicesTensor = operand == op.getIndices();

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return isIndicesTensor ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return isIndicesTensor ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::GatherNDOp gatherNDOp,
                                                             VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    // GatherNDOp with 4D Input, Indices, and Output. The data structures must adhere to the following configurations:
    //      Input Data: [fixed_dim, batch_dim_size, coord_dim_size, after_coord_dim_size]
    //      Indice:     [fixed_dim, batch_dim_size, indices_dim_size, coord_rank]
    // If 'SplitOverKernel' is enabled, the Input and Indices are split
    // If 'SplitOverHeight' is enabled, the Indices are split while the Input remains intact
    // If 'SplitOverWidth' is enabled, the Input is split while Indices remain intact
    const auto isIndicesTensor = operand == gatherNDOp.getIndices();

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return isIndicesTensor ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return isIndicesTensor ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::GridSampleOp op, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value operand) {
    // For GridSampleOp, input is [N, C, H, W], grid is [N, H, W, 2], and output is [N, C, H, W]
    // If 'SplitOverKernel' is enabled, the input is segmented (over C) while the grid is duplicated (since grid cannot
    // be tiled this case)
    // If 'SplitOverHeight' or 'SplitOverWidth' is enabled, the input is duplicated(since input cannot be tiled this
    // case) while the grid is segmented (over H or over W)
    const auto isInputTensor = (operand == op.getInput());
    const auto isGridTensor = (operand == op.getGrid());
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return isInputTensor ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return isGridTensor ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return isGridTensor ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverBatch:
        return DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::DeformableConvolutionOp op,
                                                             VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    /* For DeformableConvolutionOp, input is [N, C, H, W], offset is [N,
  deformable_group * kernel_Y * kernel_X * 2, H, W], kernel is [N, C, Y, X], mask
  is [N, deformable_group * kernel_Y * kernel_X, H, W], and output is [N, C, H, W]
  If 'SplitOverBatch' is enabled, input, offset and mask can be tiled on N and will
  be segmented. If 'SplitOverKernel' is enabled, input, offset and mask will be
  duplicated, and kernel will be tiled on N. If 'SplitOverHeight' or
  'SplitOverWidth' is enabled, input and kernel will be duplicated, offset and
  mask will be segmented. */

    const auto isInputTensor = (operand == op.getInput());
    const auto isOffsetTensor = (operand == op.getOffset());
    const auto isKernelTensor = (operand == op.getKernel());
    const auto isMaskTensor = (operand == op.getMask());

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverBatch:
        return (isInputTensor || isOffsetTensor || isMaskTensor) ? DistributionMode::SEGMENTED
                                                                 : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverWidth:
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return (isOffsetTensor || isMaskTensor) ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return isKernelTensor ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster "
                   "strategy, unable to determine "
                   "the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::GatherElementsOp,
                                                             VPU::MultiClusterStrategy strategy) {
    // GatherElementsOp with 4D Input, Indices, and Output. The data structures for inputs and indices must adhere to
    // the following configurations:
    // [1, DataBeforeAxisRange, IndicesRange, DataAfterAxisRange]
    // If 'SplitOverKernel' and 'SplitOverWidth' are enabled, the input and indices are split.
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

template <typename OpType>
DistributionMode getSWInputTensorDistributionModeImpl(OpType /*op*/, VPU::MultiClusterStrategy strategy) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverWidth:
    case VPU::MultiClusterStrategy::SplitOverHeight:
    case VPU::MultiClusterStrategy::SplitOverKernel:
    case VPU::MultiClusterStrategy::SplitOverBatch:
        return DistributionMode::SEGMENTED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode", strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::ReverseOp op, VPU::MultiClusterStrategy strategy) {
    return getSWInputTensorDistributionModeImpl(op, strategy);
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::ReverseSequenceOp op,
                                                             VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    const auto isInputTensor = (operand == op.getData());
    const auto isSeqLengthTensor = (operand == op.getSeqLength());
    // for SeqLengthTensor, if the split axis is batch_axis, then seqLengthTensor is also segmented; otherwise
    // seqLengthTensor is duplicated
    const auto origBatchAxis = op.getBatchAxis();
    bool isSplitBatchAxisWithSOK = isSeqLengthTensor && (origBatchAxis == Dims4D::Act::C.ind());
    bool isSplitBatchAxisWithSOW = isSeqLengthTensor && (origBatchAxis == Dims4D::Act::W.ind());
    bool isSplitBatchAxisWithSOH = isSeqLengthTensor && (origBatchAxis == Dims4D::Act::H.ind());
    bool isSplitBatchAxisWithSOB = isSeqLengthTensor && (origBatchAxis == Dims4D::Act::N.ind());

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return isInputTensor || isSplitBatchAxisWithSOK ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return isInputTensor || isSplitBatchAxisWithSOW ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return isInputTensor || isSplitBatchAxisWithSOH ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverBatch:
        return isInputTensor || isSplitBatchAxisWithSOB ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::ReverseSequenceOp op,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand,
                                                         vpux::NDTypeInterface inputType) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, 1, numClustersAvailableForCompilation};
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverBatch:
        return SmallVector<int64_t>{std::min(numClustersAvailableForCompilation, inputType.getShape()[Dims4D::Act::N]),
                                    1, 1, 1};
    case VPU::MultiClusterStrategy::Clustering:
        return SmallVector<int64_t>{1, 1, 1, 1};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::CumSumOp op, VPU::MultiClusterStrategy strategy) {
    return getSWInputTensorDistributionModeImpl(op, strategy);
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::RMSOp op, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value operand) {
    const auto isInputTensor = operand == op.getInput();

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return isInputTensor ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::RoPEOp op, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value operand) {
    const auto isInputTensor = operand == op.getInput();
    const auto isInputSinOrCosTensor = operand == op.getInputSin() || operand == op.getInputCos();

    const auto operandOrigShape = getShape(operand);
    const auto inputOrigShape = getShape(op.getInput());

    auto cOperand = operandOrigShape[Dims4D::Act::C];
    auto cIn = inputOrigShape[Dims4D::Act::C];
    auto isSameChannelsSinCos = cOperand == cIn && isInputSinOrCosTensor;
    auto isSingleChannelSinCos = cOperand == 1 && isInputSinOrCosTensor;

    auto hOperand = operandOrigShape[Dims4D::Act::H];
    auto hIn = inputOrigShape[Dims4D::Act::H];
    auto isSameHeightSinCos = hOperand == hIn && isInputSinOrCosTensor;
    auto isSingleHeightSinCos = hOperand == 1 && isInputSinOrCosTensor;

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return isInputTensor || (isSameHeightSinCos && !isSingleHeightSinCos) ? DistributionMode::SEGMENTED
                                                                              : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return isInputTensor || (isSameChannelsSinCos && !isSingleChannelSinCos) ? DistributionMode::SEGMENTED
                                                                                 : DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

// Segmented over kernel is legal for Inputs: Q, K, V, 3D Mask, 3D Bias and DataStorage
// Segmented over height is legal for Inputs: Q, 2D Mask, 2D Bias and DataStorage
DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::SDPAOp op, VPU::MultiClusterStrategy strategy,
                                                             mlir::OpOperand& operandUse) {
    const auto operandNo = operandUse.getOperandNumber();
    const auto matchOperand = [operandNo](mlir::OpOperand& other) {
        return operandNo == other.getOperandNumber();
    };
    const auto matchOptionalOperand = [operandNo](mlir::MutableOperandRange other) {
        return !other.empty() && operandNo == other[0].getOperandNumber();
    };

    const auto isInputQTensor = matchOperand(op.getInputQMutable());
    const auto isInputKTensor = matchOperand(op.getInputKMutable());
    const auto isInputVTensor = matchOperand(op.getInputVMutable());
    const auto isDataStorageTensor = matchOperand(op.getDataStorageMutable());

    // Optional inputs distribution mode
    const auto isMaskTensor = matchOptionalOperand(op.getInputMaskMutable());
    const auto isBiasTensor = matchOptionalOperand(op.getInputBiasMutable());
    auto is2DMaskTensor = isMaskTensor && getShape(op.getInputMask())[Dims4D::Act::H] != 1;
    auto is3DMaskTensor = isMaskTensor && getShape(op.getInputMask())[Dims4D::Act::C] != 1;
    auto is2DBiasTensor = isBiasTensor && getShape(op.getInputBias())[Dims4D::Act::H] != 1;
    auto is3DBiasTensor = isBiasTensor && getShape(op.getInputBias())[Dims4D::Act::C] != 1;

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return isInputQTensor || isInputKTensor || isInputVTensor || isDataStorageTensor || is3DMaskTensor ||
                               is3DBiasTensor
                       ? DistributionMode::SEGMENTED
                       : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return isInputQTensor || isDataStorageTensor || is2DMaskTensor || is2DBiasTensor ? DistributionMode::SEGMENTED
                                                                                         : DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::FlashSDPAOp op, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value operand) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        const auto kvHeads = getShape(op.getKey())[Dims4D::Act::C];
        const auto isMaskWithoutBatch =
                (operand == op.getAttentionMask()) && (getShape(op.getAttentionMask())[Dims4D::Act::C] == 1);

        auto isDuplicated = false;
        // When kvHeads == 1 (residual GQA tile), Key and Value are DUPLICATED so Q heads
        // can be SEGMENTED across all clusters instead of collapsing to a single cluster.
        isDuplicated |= (kvHeads == 1) && ((operand == op.getKey()) || (operand == op.getValue()));
        isDuplicated |= isMaskWithoutBatch;
        isDuplicated |= (operand == op.getAuxBuffer());
        isDuplicated |= (operand == op.getDpuDescriptorBuffer());
        isDuplicated |= (operand == op.getDpuWeightsTable0());
        isDuplicated |= (operand == op.getDpuWeightsTable1());

        return isDuplicated ? DistributionMode::DUPLICATED : DistributionMode::SEGMENTED;
    }
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        auto isSegmented = false;
        isSegmented |= (operand == op.getQuery());
        isSegmented |= (operand == op.getAuxBuffer());
        isSegmented |= (operand == op.getAttentionMask());
        isSegmented |= (operand == op.getInputRunningOutput());
        isSegmented |= (operand == op.getInputRunningMax());
        isSegmented |= (operand == op.getInputRunningSum());

        return isSegmented ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::AttentionOp op, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value operand) {
    const auto isInputQTensor = operand == op.getInputQ();
    const auto isInputKTensor = operand == op.getInputK();
    const auto isInputVTensor = operand == op.getInputV();
    const auto isDataStorageTensor = operand == op.getDataStorage();

    // MQA configurations require DUPLICATED for Keys and Values when strategy is over kernel
    const auto qHeads = getShape(op.getInputQ())[Dims4D::Act::C];
    const auto kHeads = getShape(op.getInputK())[Dims4D::Act::C];
    const auto vHeads = getShape(op.getInputV())[Dims4D::Act::C];
    const auto isKSegmentableOnC = isInputKTensor && (qHeads == kHeads);
    const auto isVSegmentableOnC = isInputVTensor && (qHeads == vHeads);

    auto is2DScaleTensor = operand == op.getInputScale() && getShape(op.getInputScale())[Dims4D::Act::H] != 1;
    auto is3DScaleTensor = operand == op.getInputScale() && getShape(op.getInputScale())[Dims4D::Act::C] != 1;
    auto is4DScaleTensor = operand == op.getInputScale() && getShape(op.getInputScale())[Dims4D::Act::N] != 1;

    // Optional inputs distribution mode
    auto is2DMaskTensor = operand == op.getInputMask() && getShape(op.getInputMask())[Dims4D::Act::H] != 1;
    auto is3DMaskTensor = operand == op.getInputMask() && getShape(op.getInputMask())[Dims4D::Act::C] != 1;
    auto is4DMaskTensor = operand == op.getInputMask() && getShape(op.getInputMask())[Dims4D::Act::N] != 1;

    // Optional inputs distribution mode
    auto is2DBiasTensor = operand == op.getInputBias() && getShape(op.getInputBias())[Dims4D::Act::H] != 1;
    auto is3DBiasTensor = operand == op.getInputBias() && getShape(op.getInputBias())[Dims4D::Act::C] != 1;
    auto is4DBiasTensor = operand == op.getInputBias() && getShape(op.getInputBias())[Dims4D::Act::N] != 1;

    auto is2DSinkTensor = operand == op.getInputSink() && getShape(op.getInputSink())[Dims4D::Act::H] != 1;
    auto is3DSinkTensor = operand == op.getInputSink() && getShape(op.getInputSink())[Dims4D::Act::C] != 1;
    auto is4DSinkTensor = operand == op.getInputSink() && getShape(op.getInputSink())[Dims4D::Act::N] != 1;

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverBatch:
        return isInputQTensor || isInputKTensor || isInputVTensor || is4DMaskTensor || is4DBiasTensor ||
                               is4DScaleTensor || is4DSinkTensor
                       ? DistributionMode::SEGMENTED
                       : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return isInputQTensor || isKSegmentableOnC || isVSegmentableOnC || is3DMaskTensor || is3DBiasTensor ||
                               is3DScaleTensor || is3DSinkTensor
                       ? DistributionMode::SEGMENTED
                       : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return isInputQTensor || isDataStorageTensor || is2DMaskTensor || is2DBiasTensor || is2DScaleTensor ||
                               is2DSinkTensor
                       ? DistributionMode::SEGMENTED
                       : DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::RandomUniformOp /*op*/,
                                                             VPU::MultiClusterStrategy strategy) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
    case VPU::MultiClusterStrategy::SplitOverWidth:
    case VPU::MultiClusterStrategy::SplitOverKernel:
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::RollOp op, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value operand) {
    const auto isDataTensor = (operand == op.getData());
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
    case VPU::MultiClusterStrategy::SplitOverWidth:
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return isDataTensor ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::TopKOp op, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value operand) {
    const auto isInputTensor = operand == op.getInput();

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::SplitOverKernel:
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return isInputTensor ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::TopKDmaOp /*op*/, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value /*operand*/) {
    if (strategy == VPU::MultiClusterStrategy::Clustering) {
        return DistributionMode::DUPLICATED;
    }
    VPUX_THROW("TopKDmaOp only supports Clustering strategy, got {0}", strategy);
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::DynamicQuantizeOp dqOp,
                                                             VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    const auto isInputTensor = operand == dqOp.getInput();
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverWidth:
    case VPU::MultiClusterStrategy::SplitOverHeight:
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return isInputTensor ? DistributionMode::SEGMENTED : DistributionMode::DUPLICATED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode", strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::YuvToRgbOp /*op*/, VPU::MultiClusterStrategy strategy,
                                                             mlir::Value /*operand*/) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::ScatterElementsUpdateOp,
                                                             VPU::MultiClusterStrategy strategy, mlir::Value) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
    case VPU::MultiClusterStrategy::SplitOverWidth:
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return DistributionMode::SEGMENTED;
    case VPU::MultiClusterStrategy::Clustering:
        return DistributionMode::DUPLICATED;
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the distribution mode for the "
                   "activation tensor",
                   strategy);
    }
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(VPU::ClusteredOpInterface clusteredOp,
                                                             VPU::MultiClusterStrategy strategy,
                                                             mlir::OpOperand& operandUse,
                                                             vpux::NDTypeInterface inputType) {
    const mlir::Value operand = operandUse.get();
    return llvm::TypeSwitch<mlir::Operation*, VPU::DistributionMode>(clusteredOp.getOperation())
            .Case<VPU::InterpolateOp>([&](VPU::InterpolateOp interpolateOp) {
                return getSWInputTensorDistributionMode(interpolateOp, strategy, operand);
            })
            .Case<VPU::MultiplyOp, VPU::DivideOp, VPU::PowerOp, VPU::MaximumOp, VPU::MinimumOp, VPU::GreaterOp,
                  VPU::GreaterEqualOp, VPU::LessOp, VPU::EqualOp, VPU::NotEqualOp, VPU::LessEqualOp, VPU::IsInfOp,
                  VPU::IsFiniteOp, VPU::AndOp, VPU::LogicalOrOp, VPU::SubtractOp, VPU::AddOp, VPU::FloorOp,
                  VPU::CeilingOp, VPU::FakeQuantizeOp, VPU::SelectOp, VPU::RoundOp, VPU::SinOp, VPU::CosOp, VPU::ExpOp,
                  VPU::MishOp, VPU::NegativeOp, VPU::LogicalNotOp, VPU::SoftPlusOp, VPU::BitwiseOrOp, VPU::BitwiseAndOp,
                  VPU::BitwiseNotOp, VPU::BitwiseXorOp, VPU::BitwiseRightShiftOp, VPU::BitwiseLeftShiftOp,
                  VPU::SquaredDifferenceOp>([&](mlir::Operation* eltwiseOp) {
                return getSWInputTensorDistributionMode(eltwiseOp, strategy, inputType);
            })
            .Case<VPU::PReluOp>([&](VPU::PReluOp preluOp) {
                return getSWInputTensorDistributionMode(preluOp, strategy, operand);
            })
            .Case<VPU::MaxPool8Op>([&](VPU::MaxPool8Op maxpool8Op) {
                return getSWInputTensorDistributionMode(maxpool8Op, strategy);
            })
            .Case<VPU::DetectionOutputSortOp>([&](VPU::DetectionOutputSortOp op) {
                return getSWInputTensorDistributionMode(op, strategy);
            })
            .Case<VPU::MatMulOp>([&](VPU::MatMulOp op) {
                return getSWInputTensorDistributionMode(op, strategy);
            })
            .Case<VPU::LSTMGatesOp>([&](VPU::LSTMGatesOp lstmGatesOp) {
                return getSWInputTensorDistributionMode(lstmGatesOp, strategy);
            })
            .Case<VPU::GRUGatesOp>([&](VPU::GRUGatesOp gruGatesOp) {
                return getSWInputTensorDistributionMode(gruGatesOp, strategy, operand);
            })
            .Case<VPU::LSTMSequenceOp>([&](VPU::LSTMSequenceOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::MVN1NormalizeOp>([&](VPU::MVN1NormalizeOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::MVN6Op>([&](VPU::MVN6Op op) {
                return getSWInputTensorDistributionMode(op, strategy, inputType);
            })
            .Case<VPU::GatherOp>([&](VPU::GatherOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::GatherNDOp>([&](VPU::GatherNDOp gatherNDOp) {
                return getSWInputTensorDistributionMode(gatherNDOp, strategy, operand);
            })
            .Case<VPU::GatherElementsOp>([&](VPU::GatherElementsOp op) {
                return getSWInputTensorDistributionMode(op, strategy);
            })
            .Case<VPU::GridSampleOp>([&](VPU::GridSampleOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::DeformableConvolutionOp>([&](VPU::DeformableConvolutionOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::DynamicDequantizeOp>([&](VPU::DynamicDequantizeOp dynamicDequantizeOp) {
                return getSWInputTensorDistributionMode(dynamicDequantizeOp, strategy, operand, inputType);
            })
            .Case<VPU::ReverseOp>([&](VPU::ReverseOp op) {
                return getSWInputTensorDistributionMode(op, strategy);
            })
            .Case<VPU::ReverseSequenceOp>([&](VPU::ReverseSequenceOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::CumSumOp>([&](VPU::CumSumOp op) {
                return getSWInputTensorDistributionMode(op, strategy);
            })
            .Case<VPU::SoftMaxOp>([&](VPU::SoftMaxOp) {
                // Both 'input' and optional 'max' operands follow the same distribution.
                return getSWInputTensorDistributionMode(strategy);
            })
            .Case<VPU::RMSOp>([&](VPU::RMSOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::RoPEOp>([&](VPU::RoPEOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::RandomUniformOp>([&](VPU::RandomUniformOp randomUniformOp) {
                return getSWInputTensorDistributionMode(randomUniformOp, strategy);
            })
            .Case<VPU::RollOp>([&](VPU::RollOp rollOp) {
                return getSWInputTensorDistributionMode(rollOp, strategy, operand);
            })
            .Case<VPU::TopKOp>([&](VPU::TopKOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::TopKDmaOp>([&](VPU::TopKDmaOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::DynamicQuantizeOp>([&](VPU::DynamicQuantizeOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::SDPAOp>([&](VPU::SDPAOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operandUse);
            })
            .Case<VPU::FlashSDPAOp>([&](VPU::FlashSDPAOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::YuvToRgbOp>([&](VPU::YuvToRgbOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::AttentionOp>([&](VPU::AttentionOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::AttentionDMAOp>([&](VPU::AttentionDMAOp) {
                return getSWInputTensorDistributionMode(strategy);
            })
            .Case<VPU::ScatterElementsUpdateOp>([&](VPU::ScatterElementsUpdateOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::GatedDeltaNetOp>([&](VPU::GatedDeltaNetOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::GroupQuantCorrectionOp>([&](VPU::GroupQuantCorrectionOp op) {
                return getSWInputTensorDistributionMode(op, strategy, operand);
            })
            .Case<VPU::GenericSwLayerOp>([&](VPU::GenericSwLayerOp op) {
                return op.getSWInputTensorDistributionMode(strategy, operandUse, inputType);
            })
            .Default([&](mlir::Operation* op) {
                VPUX_THROW_UNLESS(
                        clusteredOp->getOperands().size() == 1 || mlir::isa<Shave::RepeatedExternalKernelOp>(op),
                        "General method only support SW layer with one operand but got '{0}'",
                        clusteredOp->getOperands().size());
                return getSWInputTensorDistributionMode(strategy);
            });
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::ClusteredOpInterface clusteredOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy) {
    return getActivationTensorNumTiles(clusteredOp, numClustersAvailableForCompilation, strategy);
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::MemPermuteOp mempermuteOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy) {
    SmallVector<int64_t> outputTensorNumTiles;
    if (strategy == VPU::MultiClusterStrategy::Clustering) {
        outputTensorNumTiles = {1, 1, 1, 1};
    } else if (strategy == VPU::MultiClusterStrategy::SplitOverKernel) {
        outputTensorNumTiles = {1, numClustersAvailableForCompilation, 1, 1};
    } else if (strategy == VPU::MultiClusterStrategy::SplitOverHeight) {
        outputTensorNumTiles = {1, 1, numClustersAvailableForCompilation, 1};
    } else {
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for mempermute ",
                   strategy);
    }

    // back infer for input tensor num tiles before permutation
    // outLogicDim -(map)-> outMemDim -(reversed Perm)-> inMemDim -(map)-> inLogicDim
    const auto memPerm = mempermuteOp.getMemPerm();
    const auto perm = DimsOrder::fromAffineMap(memPerm);
    const auto inType = mlir::cast<vpux::NDTypeInterface>(mempermuteOp.getInput().getType());
    const auto outType = mlir::cast<vpux::NDTypeInterface>(mempermuteOp.getOutput().getType());
    const auto inOrder = inType.getDimsOrder();
    const auto outOrder = outType.getDimsOrder();
    SmallVector<int64_t> inputTensorNumTiles(outputTensorNumTiles.size(), 1);
    for (size_t outLogicInd = 0; outLogicInd < outputTensorNumTiles.size(); ++outLogicInd) {
        const auto outMemDim = outOrder.dimAt(outLogicInd);
        const auto inMemDim = perm.dimAt(outMemDim.ind());
        const auto inLogicDim = inOrder.dimAt(inMemDim.ind());
        inputTensorNumTiles[inLogicDim.ind()] = outputTensorNumTiles[outLogicInd];
    }
    return inputTensorNumTiles;
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::InterpolateOp interpolateOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(interpolateOp, strategy, operand);

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeightOverlapped:
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(LSTMSequenceOp lstmSequenceOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         MultiClusterStrategy strategy, mlir::Value operand) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(lstmSequenceOp, strategy, operand);

    if (distributionMode == DistributionMode::SEGMENTED) {
        const auto inputData = mlir::cast<NDTypeInterface>(lstmSequenceOp.getInputData().getType());
        if (strategy == MultiClusterStrategy::SplitOverBatch) {
            const auto batchSize = inputData.getShape()[Dims4D::Act::N];
            const auto numClusters = std::min(batchSize, numClustersAvailableForCompilation);
            return {numClusters, 1, 1, 1};
        } else if (strategy == MultiClusterStrategy::SplitOverKernel) {
            const auto numDirections = inputData.getShape()[Dims4D::Act::C];
            if (operand == lstmSequenceOp.getRecurrenceWeights()) {
                return {numDirections, 1, 1, 1};
            } else {
                return {1, numDirections, 1, 1};
            }
        }
    }

    return {1, 1, 1, 1};
}

int64_t vpux::VPU::getGatedDeltaNetHeadGroupSize(GatedDeltaNetOp gdnOp) {
    const auto qkHeads = getShape(gdnOp.getQuery())[Dims4D::Act::H];
    const auto vHeads = getShape(gdnOp.getValue())[Dims4D::Act::H];
    if (mlir::ShapedType::isDynamic(qkHeads) || mlir::ShapedType::isDynamic(vHeads)) {
        return 0;
    }
    if (qkHeads <= 0 || vHeads % qkHeads != 0) {
        return 0;
    }
    return vHeads / qkHeads;
}

int64_t vpux::VPU::getGatedDeltaNetHeadAxis(GatedDeltaNetOp gdnOp, mlir::Value value) {
    return (value == gdnOp.getRecurrentState() || value == gdnOp.getOutputState()) ? Dims4D::Act::C.ind()
                                                                                   : Dims4D::Act::H.ind();
}

SmallVector<int64_t> vpux::VPU::getGatedDeltaNetHeadAlignment(GatedDeltaNetOp gdnOp, mlir::Value value) {
    const auto groupSize = getGatedDeltaNetHeadGroupSize(gdnOp);
    if (groupSize <= 1 || value == gdnOp.getQuery() || value == gdnOp.getKey() || value == gdnOp.getScratch()) {
        return {};
    }
    const auto rank = mlir::cast<NDTypeInterface>(value.getType()).getShape().size();
    SmallVector<int64_t> alignment(rank, 1);
    alignment[getGatedDeltaNetHeadAxis(gdnOp, value)] = groupSize;
    return alignment;
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(GatedDeltaNetOp gdnOp, MultiClusterStrategy strategy,
                                                             mlir::Value operand) {
    if (operand == gdnOp.getScratch()) {
        return DistributionMode::DUPLICATED;
    }
    return getSWInputTensorDistributionMode(strategy);
}

DistributionMode vpux::VPU::getSWInputTensorDistributionMode(GroupQuantCorrectionOp gqcOp,
                                                             MultiClusterStrategy strategy, mlir::Value operand) {
    if (strategy == MultiClusterStrategy::SplitOverKernel && operand == gqcOp.getActIn()) {
        return DistributionMode::DUPLICATED;
    }
    return getSWInputTensorDistributionMode(strategy);
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(GatedDeltaNetOp gdnOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         MultiClusterStrategy strategy, mlir::Value operand) {
    if (getSWInputTensorDistributionMode(gdnOp, strategy, operand) != DistributionMode::SEGMENTED) {
        return {1, 1, 1, 1};
    }
    const auto rank = mlir::cast<NDTypeInterface>(operand.getType()).getShape().size();
    SmallVector<int64_t> numTiles(rank, 1);
    if (operand == gdnOp.getRecurrentState()) {
        numTiles[Dims4D::Act::C.ind()] = numClustersAvailableForCompilation;
    } else {
        numTiles[Dims4D::Act::H.ind()] = numClustersAvailableForCompilation;
    }
    return numTiles;
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::MVN1NormalizeOp normalizeOpOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand,
                                                         vpux::NDTypeInterface inputType) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(normalizeOpOp, strategy, operand);

    if (distributionMode == VPU::DistributionMode::DUPLICATED) {
        return SmallVector<int64_t>{1, 1, 1, 1};
    }

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        auto IC = inputType.getShape()[Dims4D::Act::C];
        int64_t numClustersToUseForLayer = std::min(numClustersAvailableForCompilation, IC);
        return SmallVector<int64_t>{1, numClustersToUseForLayer, 1, 1};
    }
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return SmallVector<int64_t>{1, 1, 1, numClustersAvailableForCompilation};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::MVN6Op op, int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy,
                                                         vpux::NDTypeInterface inputType) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, inputType);
    if (distributionMode == VPU::DistributionMode::DUPLICATED) {
        return SmallVector<int64_t>{1, 1, 1, 1};
    }

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        auto C = inputType.getShape()[Dims4D::Act::C];
        int64_t clusters = std::min(numClustersAvailableForCompilation, C);
        return SmallVector<int64_t>{1, clusters, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        auto H = inputType.getShape()[Dims4D::Act::H];
        int64_t clusters = std::min(numClustersAvailableForCompilation, H);
        return SmallVector<int64_t>{1, 1, clusters, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverWidth: {
        auto W = inputType.getShape()[Dims4D::Act::W];
        int64_t clusters = std::min(numClustersAvailableForCompilation, W);
        return SmallVector<int64_t>{1, 1, 1, clusters};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(mlir::Operation* eltwiseOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy,
                                                         vpux::NDTypeInterface inputType) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(eltwiseOp, strategy, inputType);

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        auto IC = inputType.getShape()[Dims4D::Act::C];
        int64_t numClustersToUseForLayer = std::min(numClustersAvailableForCompilation, IC);
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, numClustersToUseForLayer, 1, 1};
    }
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, 1, numClustersAvailableForCompilation};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::MaxPool8Op /*maxpool8Op*/,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand,
                                                         vpux::NDTypeInterface inputType) {
    auto type = inputType != nullptr ? inputType : mlir::cast<NDTypeInterface>(operand.getType());
    VPUX_THROW_WHEN(type.getRank() != 4, "Unsupported rank for MaxPool8 Op Multi-Cluster: {0}", type.getRank());

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        const auto channels = inputType.getShape()[Dims4D::Act::C];
        const auto clusters = std::min(numClustersAvailableForCompilation, channels);
        return SmallVector<int64_t>{1, clusters, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverBatch: {
        const auto batch = inputType.getShape()[Dims4D::Act::N];
        const auto clusters = std::min(numClustersAvailableForCompilation, batch);
        return SmallVector<int64_t>{clusters, 1, 1, 1};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::DynamicDequantizeOp dynamicDequantizeOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand,
                                                         vpux::NDTypeInterface inputType) {
    const auto distributionMode =
            VPU::getSWInputTensorDistributionMode(dynamicDequantizeOp, strategy, operand, inputType);
    if (distributionMode == VPU::DistributionMode::DUPLICATED) {
        return {1, 1, 1, 1};
    }

    if (dynamicDequantizeOp.isTransposedZp(operand)) {
        const auto outputAxis = strategy == VPU::MultiClusterStrategy::SplitOverKernel   ? Dims4D::Act::C
                                : strategy == VPU::MultiClusterStrategy::SplitOverHeight ? Dims4D::Act::H
                                                                                         : Dims4D::Act::W;
        const auto axis = swapActChannelAndHeight(outputAxis);
        SmallVector<int64_t> tiles{1, 1, 1, 1};
        tiles[axis.ind()] = std::min(numClustersAvailableForCompilation, inputType.getShape()[axis]);
        return tiles;
    }

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        const auto height = inputType.getShape()[Dims4D::Act::H];
        const auto clusters = std::min(numClustersAvailableForCompilation, height);
        return {1, 1, clusters, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverWidth: {
        const auto width = inputType.getShape()[Dims4D::Act::W];
        const auto clusters = std::min(numClustersAvailableForCompilation, width);
        return {1, 1, 1, clusters};
    }
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        const auto channels = inputType.getShape()[Dims4D::Act::C];
        const auto clusters = std::min(numClustersAvailableForCompilation, channels);
        return {1, clusters, 1, 1};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::DetectionOutputSortOp /*op*/,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::MatMulOp /*op*/,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::LSTMGatesOp /*op*/,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::GRUGatesOp op, int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    if (strategy == MultiClusterStrategy::SplitOverHeight) {
        if (operand == op.getBiases()) {
            return {1, 1, 1, 1};
        }
        return SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    }
    return {1, 1, 1, 1};
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::GatherOp op, int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    // GatherOp with 4D Input, Indices, and Output. The data structures must adhere to the following configurations:
    //      Input: [BatchDimsRange, DataBeforeAxisRange, IndicesRange, DataAfterAxisRange]
    //      Indices: [BatchDimsRange, IndicesRange, 1, 1]
    // If 'SplitOverKernel' and 'SplitOverWidth' are enabled:
    //      - The Input is split, maintaining consistency with the 'C' or 'W'
    //      - Indices remain intact
    // If 'SplitOverHeight' is enabled:
    //      - The Indices is split, specifically at the IndicesRange('C')
    //      - The Input remains intact
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    }
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, 1, numClustersAvailableForCompilation};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::GatherNDOp gatherNDOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    // GatherOp with 4D Input, Indices, and Output. The data structures must adhere to the following configurations:
    //      Input Data: [fixed_dim, batch_dim_size, coord_dim_size, after_coord_dim_size]
    //      Indice:     [fixed_dim, batch_dim_size, indices_dim_size, coord_rank]
    // If 'SplitOverKernel' is enabled, the Input and Indices are split
    // If 'SplitOverHeight' is enabled, the Indices are split while the Input remains intact
    // If 'SplitOverWidth' is enabled, the Input is split while Indices remain intact
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(gatherNDOp, strategy, operand);

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverHeight:
    case VPU::MultiClusterStrategy::SplitOverWidth: {
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    }
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::GroupQuantCorrectionOp gqcOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        if (gqcOp.getActIn() == operand) {
            return SmallVector<int64_t>{1, 1, 1, 1};
        }
        return SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    }
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::ScatterElementsUpdateOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return SmallVector<int64_t>{1, 1, 1, numClustersAvailableForCompilation};
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::GatherElementsOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy) {
    // GatherElementsOp with 4D Input, Indices, and Output. The data structures for inputs and indices must adhere to
    // the following configurations:
    // [1, DataBeforeAxisRange, IndicesRange, DataAfterAxisRange]
    // If 'SplitOverKernel' and 'SplitOverWidth' are enabled:
    //      - The Input/Indice are split, maintaining consistency with the 'C' or 'W'
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        return SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return SmallVector<int64_t>{1, 1, 1, numClustersAvailableForCompilation};
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
    }
}

template <typename OpType>
SmallVector<int64_t> getSWInputTensorNumTilesImpl(OpType op, int64_t numClustersAvailableForCompilation,
                                                  VPU::MultiClusterStrategy strategy, vpux::NDTypeInterface inputType) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy);
    if (distributionMode == VPU::DistributionMode::DUPLICATED) {
        return SmallVector<int64_t>{1, 1, 1, 1};
    }

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverBatch: {
        auto N = inputType.getShape()[Dims4D::Act::N];
        int64_t clusters = std::min(numClustersAvailableForCompilation, N);
        return SmallVector<int64_t>{clusters, 1, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        auto C = inputType.getShape()[Dims4D::Act::C];
        int64_t clusters = std::min(numClustersAvailableForCompilation, C);
        return SmallVector<int64_t>{1, clusters, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        auto H = inputType.getShape()[Dims4D::Act::H];
        int64_t clusters = std::min(numClustersAvailableForCompilation, H);
        return SmallVector<int64_t>{1, 1, clusters, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverWidth: {
        auto W = inputType.getShape()[Dims4D::Act::W];
        int64_t clusters = std::min(numClustersAvailableForCompilation, W);
        return SmallVector<int64_t>{1, 1, 1, clusters};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles", strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::ReverseOp op, int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy,
                                                         vpux::NDTypeInterface inputType) {
    return getSWInputTensorNumTilesImpl(op, numClustersAvailableForCompilation, strategy, inputType);
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::CumSumOp op, int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy,
                                                         vpux::NDTypeInterface inputType) {
    return getSWInputTensorNumTilesImpl(op, numClustersAvailableForCompilation, strategy, inputType);
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::GridSampleOp op,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand,
                                                         vpux::NDTypeInterface inputType) {
    // GirdSample with 4D input, grid and output. The input always has the shape [N, C, H, W], grid has the shape [N,
    // H_out, W_out, 2], and output has the shape [N, C, H_out, W_out]. So for SplitOverHeight/SplitOverWidth, input
    // cannot be tiled over H/W, and for grid H and W is dim 1 and dim 2. And for SplitOverKernel, grid cannot be tiled,
    // input tiled as output.
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverWidth:
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    case VPU::MultiClusterStrategy::SplitOverKernel:
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverBatch:
        return SmallVector<int64_t>{std::min(numClustersAvailableForCompilation, inputType.getShape()[Dims4D::Act::N]),
                                    1, 1, 1};
    case VPU::MultiClusterStrategy::Clustering:
        return SmallVector<int64_t>{1, 1, 1, 1};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::DeformableConvolutionOp op,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    /* DeformableConvolutionOp with 4D input, offset, kernel, mask and
    output.
     Input always has the shape [N, C, H, W], offset has the shape [N,
     deformable_group * kernel_Y * kernel_X * 2, H, W], kernel has the
     shape [N, C, Y, X], mask has the shape [N, deformable_group * kernel_Y
     * kernel_X, H, W], and output has the shape [N, C, H, W].

     For 'SplitOverBatch' input, offset and mask can be tiled on N.
     For 'SplitOverHeight' or 'SplitOverWidth' input and kernel cannot be
     tiled, and offset and mask will be tiled as output. For
     'SplitOverKernel' only the kernel will be tiled on N. */

    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);

    if (distributionMode != DistributionMode::SEGMENTED) {
        return {1, 1, 1, 1};
    }

    const auto inputDataType = mlir::cast<NDTypeInterface>(op.getInput().getType());
    const auto offsetDataType = mlir::cast<NDTypeInterface>(op.getOffset().getType());
    const auto kernelDataType = mlir::cast<NDTypeInterface>(op.getKernel().getType());

    const auto inputData = op.getInput();
    const auto offsetData = op.getOffset();
    const auto kernelData = op.getKernel();
    const auto maskData = op.getMask();

    if (strategy == MultiClusterStrategy::SplitOverBatch) {
        if (operand == inputData || operand == offsetData || operand == maskData) {
            const auto batchSize = inputDataType.getShape()[Dims4D::Act::N];
            const auto numClusters = std::min(batchSize, numClustersAvailableForCompilation);
            return {numClusters, 1, 1, 1};
        }
    } else if (strategy == MultiClusterStrategy::SplitOverHeight) {
        if (operand == offsetData || operand == maskData) {
            const auto heightSize = offsetDataType.getShape()[Dims4D::Act::H];
            const auto numClusters = std::min(heightSize, numClustersAvailableForCompilation);
            return {1, 1, numClusters, 1};
        }
    } else if (strategy == MultiClusterStrategy::SplitOverWidth) {
        if (operand == offsetData || operand == maskData) {
            const auto widthSize = offsetDataType.getShape()[Dims4D::Act::W];
            const auto numClusters = std::min(widthSize, numClustersAvailableForCompilation);
            return {1, 1, 1, numClusters};
        }
    } else if (strategy == MultiClusterStrategy::SplitOverKernel) {
        const auto batchSizeKernel = kernelDataType.getShape()[Dims4D::Act::N];
        const auto numClusters = std::min(batchSizeKernel, numClustersAvailableForCompilation);

        if (operand == kernelData) {
            return {numClusters, 1, 1, 1};
        }
    }

    return {1, 1, 1, 1};
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::RMSOp op, int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    }
    case VPU::MultiClusterStrategy::Clustering: {
        return SmallVector<int64_t>{1, 1, 1, 1};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::RoPEOp op, int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::SDPAOp op, int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy,
                                                         mlir::OpOperand& operandUse, vpux::NDTypeInterface inputType) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operandUse);
    if (distributionMode == VPU::DistributionMode::DUPLICATED) {
        return SmallVector<int64_t>{1, 1, 1, 1};
    }

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering: {
        return SmallVector<int64_t>{1, 1, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        auto C = inputType.getShape()[Dims4D::Act::C];
        int64_t clusters = std::min(numClustersAvailableForCompilation, C);
        return SmallVector<int64_t>{1, clusters, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        auto H = inputType.getShape()[Dims4D::Act::H];
        int64_t clusters = std::min(numClustersAvailableForCompilation, H);
        return SmallVector<int64_t>{1, 1, clusters, 1};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::AttentionOp op,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand,
                                                         vpux::NDTypeInterface inputType) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);
    if (distributionMode == VPU::DistributionMode::DUPLICATED) {
        return SmallVector<int64_t>{1, 1, 1, 1};
    }

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering: {
        return SmallVector<int64_t>{1, 1, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverBatch: {
        auto N = inputType.getShape()[Dims4D::Act::N];
        int64_t clusters = std::min(numClustersAvailableForCompilation, N);
        return SmallVector<int64_t>{clusters, 1, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        auto C = inputType.getShape()[Dims4D::Act::C];
        int64_t clusters = std::min(numClustersAvailableForCompilation, C);
        return SmallVector<int64_t>{1, clusters, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        auto H = inputType.getShape()[Dims4D::Act::H];
        int64_t clusters = std::min(numClustersAvailableForCompilation, H);
        return SmallVector<int64_t>{1, 1, clusters, 1};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::RandomUniformOp /*op*/,
                                                         int64_t /*numClustersAvailableForCompilation*/,
                                                         VPU::MultiClusterStrategy strategy) {
    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
    case VPU::MultiClusterStrategy::SplitOverWidth:
    case VPU::MultiClusterStrategy::SplitOverKernel:
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::RollOp op, int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverWidth: {
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, 1, numClustersAvailableForCompilation};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::TopKOp op, int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        return distributionMode == VPU::DistributionMode::DUPLICATED
                       ? SmallVector<int64_t>{1, 1, 1, 1}
                       : SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::TopKDmaOp /*op*/,
                                                         int64_t /*numClustersAvailableForCompilation*/,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value /*operand*/) {
    if (strategy == VPU::MultiClusterStrategy::Clustering) {
        return {1, 1, 1, 1};
    } else {
        VPUX_THROW("TopKDmaOp only supports Clustering strategy, got {0}", strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::DynamicQuantizeOp op,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);
    if (distributionMode == VPU::DistributionMode::DUPLICATED) {
        return SmallVector<int64_t>{1, 1, 1, 1};
    }

    switch (strategy) {
    case VPU::MultiClusterStrategy::Clustering:
        return {1, 1, 1, 1};
    case VPU::MultiClusterStrategy::SplitOverWidth: {
        return SmallVector<int64_t>{1, 1, 1, numClustersAvailableForCompilation};
    }
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        return SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        return SmallVector<int64_t>{1, numClustersAvailableForCompilation, 1, 1};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::FlashSDPAOp op,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);
    if (distributionMode == VPU::DistributionMode::DUPLICATED) {
        return SmallVector<int64_t>{1, 1, 1, 1};
    }

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        const auto kvHeads = getShape(op.getKey())[Dims4D::Act::C];
        int64_t numClusters;
        if (kvHeads == 1) {
            // K/V is DUPLICATED; Q heads are SEGMENTED across all clusters.
            const auto qHeads = getShape(op.getQuery())[Dims4D::Act::C];
            numClusters = std::min(numClustersAvailableForCompilation, qHeads);
        } else {
            numClusters = std::min(numClustersAvailableForCompilation, kvHeads);
        }
        return SmallVector<int64_t>{1, numClusters, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        return SmallVector<int64_t>{1, 1, numClustersAvailableForCompilation, 1};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::YuvToRgbOp op, int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy, mlir::Value operand) {
    bool singlePlane = (op.getInput2() == nullptr);
    if (singlePlane && strategy != VPU::MultiClusterStrategy::Clustering) {
        VPUX_THROW("SinglePlane YuvToRgbOp is not supported for multi-cluster strategy {0}", strategy);
    }

    const auto distributionMode = VPU::getSWInputTensorDistributionMode(op, strategy, operand);
    if (distributionMode == VPU::DistributionMode::DUPLICATED) {
        return SmallVector<int64_t>{1, 1, 1, 1};
    }

    // We are always tiling based on the second input (UV plane in NV12 or U in i420)
    auto getTiledDimension = [&](Dim dimension) -> int64_t {
        auto input2Type = mlir::cast<vpux::NDTypeInterface>(op.getInput2().getType());
        return getBoundedShape(input2Type)[dimension];
    };

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverKernel: {
        int64_t tiledChannels = getTiledDimension(Dims4D::Act::C);
        int64_t clusters = std::min(numClustersAvailableForCompilation, tiledChannels);
        return SmallVector<int64_t>{1, clusters, 1, 1};
    }
    case VPU::MultiClusterStrategy::SplitOverHeight: {
        int64_t tiledHeight = getTiledDimension(Dims4D::Act::H);
        int64_t clusters = std::min(numClustersAvailableForCompilation, tiledHeight);
        return SmallVector<int64_t>{1, 1, clusters, 1};
    }
    case VPU::MultiClusterStrategy::Clustering: {
        return {1, 1, 1, 1};
    }
    default:
        VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for the "
                   "activation tensor",
                   strategy);
    }
}

SmallVector<int64_t> vpux::VPU::getSWInputTensorNumTiles(VPU::ClusteredOpInterface clusteredOp,
                                                         int64_t numClustersAvailableForCompilation,
                                                         VPU::MultiClusterStrategy strategy,
                                                         mlir::OpOperand& operandUse, vpux::NDTypeInterface inputType) {
    const mlir::Value operand = operandUse.get();
    return llvm::TypeSwitch<mlir::Operation*, SmallVector<int64_t>>(clusteredOp.getOperation())
            .Case<VPU::InterpolateOp>([&](VPU::InterpolateOp interpolateOp) {
                return getSWInputTensorNumTiles(interpolateOp, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::PReluOp>([&](VPU::PReluOp preluOp) {
                const auto distributionMode = VPU::getSWInputTensorDistributionMode(preluOp, strategy, operand);
                if (distributionMode == VPU::DistributionMode::DUPLICATED) {
                    return SmallVector<int64_t>{1, 1, 1, 1};
                }
                switch (strategy) {
                case VPU::MultiClusterStrategy::SplitOverKernel: {
                    auto IC = inputType.getShape()[Dims4D::Act::C];
                    return SmallVector<int64_t>{1, std::min(numClustersAvailableForCompilation, IC), 1, 1};
                }
                case VPU::MultiClusterStrategy::SplitOverHeight: {
                    auto IH = inputType.getShape()[Dims4D::Act::H];
                    return SmallVector<int64_t>{1, 1, std::min(numClustersAvailableForCompilation, IH), 1};
                }
                case VPU::MultiClusterStrategy::SplitOverWidth: {
                    auto IW = inputType.getShape()[Dims4D::Act::W];
                    return SmallVector<int64_t>{1, 1, 1, std::min(numClustersAvailableForCompilation, IW)};
                }
                case VPU::MultiClusterStrategy::Clustering:
                    return SmallVector<int64_t>{1, 1, 1, 1};
                default:
                    VPUX_THROW("{0} is an invalid multi-cluster strategy, unable to determine the number of tiles for "
                               "PRelu operand",
                               strategy);
                }
            })
            .Case<VPU::MultiplyOp, VPU::DivideOp, VPU::PowerOp, VPU::MaximumOp, VPU::MinimumOp, VPU::GreaterOp,
                  VPU::GreaterEqualOp, VPU::LessOp, VPU::EqualOp, VPU::NotEqualOp, VPU::LessEqualOp, VPU::IsInfOp,
                  VPU::IsFiniteOp, VPU::AndOp, VPU::LogicalOrOp, VPU::SubtractOp, VPU::AddOp, VPU::FloorOp,
                  VPU::CeilingOp, VPU::FakeQuantizeOp, VPU::SelectOp, VPU::RoundOp, VPU::SinOp, VPU::CosOp, VPU::ExpOp,
                  VPU::MishOp, VPU::NegativeOp, VPU::LogicalNotOp, VPU::SoftPlusOp, VPU::BitwiseOrOp, VPU::BitwiseAndOp,
                  VPU::BitwiseNotOp, VPU::BitwiseXorOp, VPU::BitwiseRightShiftOp, VPU::BitwiseLeftShiftOp, VPU::ReLUOp,
                  VPU::SquaredDifferenceOp>([&](mlir::Operation* eltwiseOp) {
                return getSWInputTensorNumTiles(eltwiseOp, numClustersAvailableForCompilation, strategy, inputType);
            })
            .Case<VPU::MaxPool8Op>([&](VPU::MaxPool8Op maxpool8Op) {
                return getSWInputTensorNumTiles(maxpool8Op, numClustersAvailableForCompilation, strategy, operand,
                                                inputType);
            })
            .Case<VPU::DetectionOutputSortOp>([&](VPU::DetectionOutputSortOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy);
            })
            .Case<VPU::MatMulOp>([&](VPU::MatMulOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy);
            })
            .Case<VPU::MemPermuteOp>([&](VPU::MemPermuteOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy);
            })
            .Case<VPU::LSTMGatesOp>([&](VPU::LSTMGatesOp lstmGatesOp) {
                return getSWInputTensorNumTiles(lstmGatesOp, numClustersAvailableForCompilation, strategy);
            })
            .Case<VPU::GRUGatesOp>([&](VPU::GRUGatesOp gruGatesOp) {
                return getSWInputTensorNumTiles(gruGatesOp, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::LSTMSequenceOp>([&](VPU::LSTMSequenceOp lstmSequenceOp) {
                return getSWInputTensorNumTiles(lstmSequenceOp, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::GatedDeltaNetOp>([&](VPU::GatedDeltaNetOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::MVN1NormalizeOp>([&](VPU::MVN1NormalizeOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand, inputType);
            })
            .Case<VPU::MVN6Op>([&](VPU::MVN6Op op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, inputType);
            })
            .Case<VPU::GatherOp>([&](VPU::GatherOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::GatherNDOp>([&](VPU::GatherNDOp gatherNDOp) {
                return getSWInputTensorNumTiles(gatherNDOp, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::GridSampleOp>([&](VPU::GridSampleOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand, inputType);
            })
            .Case<VPU::DeformableConvolutionOp>([&](VPU::DeformableConvolutionOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::GatherElementsOp>([&](VPU::GatherElementsOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy);
            })
            .Case<VPU::DynamicDequantizeOp>([&](VPU::DynamicDequantizeOp dynamicDequantizeOp) {
                return getSWInputTensorNumTiles(dynamicDequantizeOp, numClustersAvailableForCompilation, strategy,
                                                operand, inputType);
            })
            .Case<VPU::RMSOp>([&](VPU::RMSOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::RoPEOp>([&](VPU::RoPEOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::RandomUniformOp>([&](VPU::RandomUniformOp randomUniformOp) {
                return getSWInputTensorNumTiles(randomUniformOp, numClustersAvailableForCompilation, strategy);
            })
            .Case<VPU::RollOp>([&](VPU::RollOp rollOp) {
                return getSWInputTensorNumTiles(rollOp, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::TopKOp>([&](VPU::TopKOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::TopKDmaOp>([&](VPU::TopKDmaOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::ReverseOp>([&](VPU::ReverseOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy);
            })
            .Case<VPU::ReverseSequenceOp>([&](VPU::ReverseSequenceOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, inputType);
            })
            .Case<VPU::CumSumOp>([&](VPU::CumSumOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, inputType);
            })
            .Case<VPU::SoftMaxOp>([&](VPU::SoftMaxOp) {
                // Both 'input' and optional 'max' operands use the same num-tiles as activation.
                return getSWInputTensorNumTiles(clusteredOp, numClustersAvailableForCompilation, strategy);
            })
            .Case<VPU::SDPAOp>([&](VPU::SDPAOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operandUse,
                                                inputType);
            })
            .Case<VPU::AttentionOp>([&](VPU::AttentionOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand, inputType);
            })
            .Case<VPU::AttentionDMAOp>([&](VPU::AttentionDMAOp) {
                return getSWInputTensorNumTiles(clusteredOp, numClustersAvailableForCompilation, strategy);
            })
            .Case<VPU::DynamicQuantizeOp>([&](VPU::DynamicQuantizeOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::FlashSDPAOp>([&](VPU::FlashSDPAOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::YuvToRgbOp>([&](VPU::YuvToRgbOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::ScatterElementsUpdateOp>([&](VPU::ScatterElementsUpdateOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::GroupQuantCorrectionOp>([&](VPU::GroupQuantCorrectionOp op) {
                return getSWInputTensorNumTiles(op, numClustersAvailableForCompilation, strategy, operand);
            })
            .Case<VPU::GenericSwLayerOp>([&](VPU::GenericSwLayerOp op) {
                return op.getSWInputTensorNumTiles(numClustersAvailableForCompilation, strategy, operandUse, inputType);
            })
            .Default([&](mlir::Operation* op) {
                VPUX_THROW_UNLESS(
                        clusteredOp->getOperands().size() == 1 || mlir::isa<Shave::RepeatedExternalKernelOp>(op),
                        "General method only support SW layer "
                        "with one operand but got '{0}'",
                        clusteredOp->getOperands().size());
                return getSWInputTensorNumTiles(clusteredOp, numClustersAvailableForCompilation, strategy);
            });
}

namespace {
bool opsNeedInnermostDimAlignment(mlir::Operation* op) {
    return mlir::isa_and_present<VPU::MultiplyOp, VPU::DivideOp, VPU::SubtractOp, VPU::AddOp>(op);
}

std::optional<SmallVector<int64_t>> getSWEltwiseAlignment(mlir::Operation* op, ShapeRef divisors,
                                                          vpux::NDTypeInterface inputType,
                                                          vpux::NDTypeInterface outputType) {
    if (!opsNeedInnermostDimAlignment(op)) {
        return std::nullopt;
    }

    // For eltwise operations whose inputs' innermost dimension size are different,
    // the innermost dimension need alignment for best kernel performance.
    auto eltwiseInType = inputType;
    auto eltwiseOutType =
            outputType != nullptr ? outputType : mlir::cast<vpux::NDTypeInterface>(op->getResult(0).getType());
    const auto outOrder = eltwiseOutType.getDimsOrder();
    const auto outRank = eltwiseOutType.getRank();
    auto innermostDim = outOrder.dimAt(outRank - 1);

    if (divisors[innermostDim] == 1) {
        return std::nullopt;
    }

    const auto arch = config::getArch(op);
    const int64_t alignmentByte = arch >= config::ArchKind::NPU40XX ? 64 : 16;
    auto alignmentValue = alignmentByte * CHAR_BIT / eltwiseOutType.getElemTypeSize().count();

    if (eltwiseInType != nullptr) {
        if (getBoundedShape(eltwiseInType)[innermostDim] < alignmentValue * divisors[innermostDim]) {
            return std::nullopt;
        }
    }
    if (getBoundedShape(eltwiseOutType)[innermostDim] < alignmentValue * divisors[innermostDim]) {
        return std::nullopt;
    }

    SmallVector<int64_t> alignment(outRank, 1);
    alignment[innermostDim.ind()] = alignmentValue;
    return alignment;
}

std::optional<SmallVector<int64_t>> getSubbyteAlignmentForSwEltwiseOp(mlir::Operation* op, ShapeRef divisors,
                                                                      vpux::NDTypeInterface outputType) {
    if (auto dequant = mlir::dyn_cast<VPU::DynamicDequantizeOp>(op); dequant != nullptr && dequant.getTransposeZp()) {
        SmallVector<int64_t> alignment(divisors.size(), 1);
        for (auto dim : irange(divisors.size())) {
            const auto outputDim = Dim(dim);
            if (divisors[outputDim] == 1) {
                continue;
            }
            for (auto operand : op->getOperands()) {
                const auto operandDim =
                        dequant.isTransposedZp(operand) ? swapActChannelAndHeight(outputDim) : outputDim;
                alignment[dim] = std::lcm(alignment[dim], getByteAddressableTileAlignment(operand, operandDim));
            }
        }
        return alignment;
    }

    if (!op->hasTrait<VPU::EltwiseOp>()) {
        return std::nullopt;
    }

    auto tilingIf = mlir::dyn_cast_if_present<VPU::TilingBuilderOpInterface>(op);
    VPUX_THROW_WHEN(tilingIf == nullptr, "Operation '{0}' does not implement TilingBuilderOpInterface", op);

    if (outputType == nullptr) {
        outputType = mlir::cast<vpux::NDTypeInterface>(op->getResult(0).getType());
    }

    // Find the outermost dimension being split (first dim in layout order with divisors != 1).
    // Computed once since divisors and the layout order are fixed for all tiles.
    const auto dimOrder = outputType.getDimsOrder();
    const auto rank = static_cast<int64_t>(dimOrder.numDims());
    int64_t splitPos = rank;
    for (int64_t pos = 0; pos < rank; ++pos) {
        if (divisors[dimOrder.dimAt(pos)] != 1) {
            splitPos = pos;
            break;
        }
    }

    auto localLogger = Logger::global().nest("subbyte-alignment");
    const auto outputShape = getBoundedShape(outputType);

    int64_t smallestBitWidth = CHAR_BIT;
    auto updateSubbyteAlignment = [&](NDTypeInterface type, const TileInfo& tile) -> void {
        if (splitPos == rank) {
            return;
        }

        // Inner sizes must come from this tensor's own shape: a broadcast operand has smaller inner dimensions than
        // the output, so the output's sizes would overestimate the boundary stride and hide a misalignment.
        // innerProducts[pos] = product(typeShape[dimOrder.dimAt(q)] for q in pos+1..rank-1)
        // Using full (non-tiled) inner sizes is correct when multiple dimensions are split simultaneously:
        // the boundary stride for splitting along dim d is tile_size[d] * innerProducts[pos] * bitWidth.
        const auto typeShape = getBoundedShape(type);
        SmallVector<int64_t> innerProducts(rank, 1);
        for (int64_t pos = rank - 2; pos >= 0; --pos) {
            innerProducts[pos] = innerProducts[pos + 1] * typeShape[dimOrder.dimAt(pos + 1)];
        }

        const auto bitWidth = static_cast<int64_t>(type.getElemTypeSize().count());
        const auto tileShape = vpux::ShapeRef(tile.shape);

        // For each split dimension, the cluster boundary must fall on a byte boundary.
        // The boundary stride in bits for splitting along dim d at layout position pos is:
        //   tile_size[d] * innerProducts[pos] * bitWidth.
        for (int64_t pos = splitPos; pos < rank; ++pos) {
            const auto d = dimOrder.dimAt(pos);
            if (divisors[d] == 1) {
                continue;
            }
            if (tileShape[d] * innerProducts[pos] * bitWidth % CHAR_BIT != 0) {
                smallestBitWidth = std::min(smallestBitWidth, bitWidth);
                return;
            }
        }
    };

    // back infer input tiles from provided outputType (which may differ from op->getResult(0), when called from a
    // tiling scenario)
    const auto tileInfo = TileInfo(outputShape);
    const auto inputTiles = tilingIf.backInferTileInfo(tileInfo, localLogger);

    // segment output according to divisors, ignoring alignment of any kind
    const auto outputTiles = fillDividedTiles(divisors, outputShape);
    if (mlir::failed(outputTiles)) {
        return std::nullopt;
    }

    const auto uniqueOutputTiles = VPU::getUniqueShapeTilingCandidates(op, outputTiles.value(), localLogger);
    for (const auto& tile : uniqueOutputTiles) {
        if (vpux::isSubByteType(outputType.getElementType())) {
            updateSubbyteAlignment(outputType, tile);
        }

        const auto inputSubTile = tilingIf.backInferTileInfo(tile, localLogger);
        for (const auto& [idx, operand] : enumerate(op->getOperands())) {
            auto inputType = mlir::cast<vpux::NDTypeInterface>(operand.getType());
            auto elemType = inputType.getElementType();
            if (!vpux::isSubByteType(elemType)) {
                continue;
            }

            // Apply first level of tiling dictated by outputType passed to the function.
            // If outputType is actually untiled, this should result in the same inputType as the original one.
            inputType = inputType.extractDenseTile(inputTiles.tiles[idx].offsets,
                                                   vpux::ShapeRef(inputTiles.tiles[idx].shape));

            // Assess alignment after applying the second level of tiling dictated by the divisors passed to the
            // function.
            // In practice, the divisors may be the result of segmentation done by multiclustering, for example.
            updateSubbyteAlignment(inputType, inputSubTile.tiles[idx]);
        }
    }

    // everything is byte aligned, no alignment needed.
    if (smallestBitWidth == CHAR_BIT) {
        return std::nullopt;
    }

    const auto reqForByteAlignment = CHAR_BIT / smallestBitWidth;
    auto alignment = SmallVector<int64_t>(divisors.size(), 1);

    for (auto dim : irange(divisors.size())) {
        if (divisors[Dim(dim)] != 1) {
            alignment[dim] = reqForByteAlignment;
        }
    }

    return alignment;
}

std::optional<SmallVector<int64_t>> getGroupQuantCorrectionAlignment(ShapeRef divisors) {
    SmallVector<int64_t> alignment(divisors.size(), 1);
    for (auto dim : irange(divisors.size())) {
        // Keeps the op compatible with DPU MatMul for VF
        if (divisors[Dim(dim)] != 1 && Dims4D::Act::C.ind() == dim) {
            alignment[dim] = vpux::VPU::NCEInvariant::VPU_CHANNEL_ALIGNMENT;
        }
    }
    return alignment;
}

}  // namespace

std::optional<SmallVector<int64_t>> vpux::VPU::getSWOpAlignment(mlir::Operation* op, ShapeRef divisors,
                                                                vpux::NDTypeInterface inputType,
                                                                vpux::NDTypeInterface outputType) {
    if (auto memPermuteOp = mlir::dyn_cast<VPU::MemPermuteOp>(op)) {
        return getSubbyteAlignmentForMemPermute(memPermuteOp, divisors);
    } else if (mlir::isa<VPU::GroupQuantCorrectionOp>(op)) {
        return getGroupQuantCorrectionAlignment(divisors);
    }

    auto innermostAlignment = getSWEltwiseAlignment(op, divisors, inputType, outputType);
    auto subbyteAlignment = getSubbyteAlignmentForSwEltwiseOp(op, divisors, outputType);

    if (!innermostAlignment.has_value() && !subbyteAlignment.has_value()) {
        return std::nullopt;
    }

    if (!innermostAlignment.has_value()) {
        return subbyteAlignment;
    }
    if (!subbyteAlignment.has_value()) {
        return innermostAlignment;
    }

    // Merge the two alignments if both are present
    auto& mergedAlignment = innermostAlignment.value();
    for (size_t i = 0; i < mergedAlignment.size(); ++i) {
        mergedAlignment[i] = std::lcm(mergedAlignment[i], subbyteAlignment.value()[i]);
    }

    return mergedAlignment;
}

bool vpux::VPU::isSWOpAndNeedsAlignment(mlir::Operation* op) {
    // For eltwise operations whose inputs' innermost dimension size are different,
    // the innermost dimension need alignment for best kernel performance.
    if (opsNeedInnermostDimAlignment(op)) {
        const auto in1Type = mlir::dyn_cast<vpux::NDTypeInterface>(op->getOperand(0).getType());
        const auto in2Type = mlir::dyn_cast<vpux::NDTypeInterface>(op->getOperand(1).getType());
        const auto outType = mlir::dyn_cast<vpux::NDTypeInterface>(op->getResult(0).getType());
        const auto outOrder = outType.getDimsOrder();
        const auto outRank = outType.getRank();
        auto innermostDim = outOrder.dimAt(outRank - 1);

        if (getBoundedShape(in1Type)[innermostDim] != getBoundedShape(in2Type)[innermostDim]) {
            return true;
        }
    }

    if (op->hasTrait<VPU::EltwiseOp>()) {
        for (auto val : llvm::concat<mlir::Value>(op->getOperands(), op->getResults())) {
            auto type = mlir::cast<vpux::NDTypeInterface>(val.getType());
            auto elemType = type.getElementType();
            if (vpux::isSubByteType(elemType)) {
                return true;
            }
        }
    }

    if (auto memPermuteOp = mlir::dyn_cast<VPU::MemPermuteOp>(op)) {
        return doesMemPermuteNeedAlignment(memPermuteOp);
    } else if (mlir::isa<VPU::GroupQuantCorrectionOp>(op)) {
        return true;
    }

    return false;
}

std::optional<SmallVector<int64_t>> vpux::VPU::getSWAlignment(mlir::Operation* op, ShapeRef divisors, ShapeRef shape,
                                                              bool enableOptimizationAlignment /*true*/) {
    std::optional<SmallVector<int64_t>> optionalAlignment;
    if (isSWOpAndNeedsAlignment(op)) {
        optionalAlignment = getSWOpAlignment(op, divisors);
        if (optionalAlignment.has_value()) {
            return optionalAlignment;
        }
    } else if (VPU::isWeightsDequant(op)) {
        optionalAlignment = SmallVector<int64_t>{VPU::DISTRIBUTED_N_ALIGNMENT, 1, 1, 1};
    } else if (auto d2sOp = mlir::dyn_cast<VPU::DepthToSpaceOp>(op)) {
        if (VPU::satisfiesOptimizedDepthToSpace(d2sOp, config::getArch(op))) {
            SmallVector<int64_t> divSpatialDims;
            llvm::copy_if(irange(divisors.size()), std::back_inserter(divSpatialDims), [&](int64_t i) {
                return divisors[Dim(i)] != 1 && static_cast<size_t>(i) >= Dims4D::Act::numSpatialDims;
            });
            SmallVector<int64_t> d2sAlignment(divisors.size(), 1);
            for (auto dim : divSpatialDims) {
                d2sAlignment[dim] = d2sOp.getBlockSize();
            }
            optionalAlignment = std::move(d2sAlignment);
        }
    }

    if (enableOptimizationAlignment) {
        auto isTiledOverC = divisors.size() == 4 ? divisors[Dims4D::Act::C] > 1 : false;
        if (isTiledOverC) {
            if (shape[Dims4D::Act::C] / divisors[Dims4D::Act::C] > VPU::DISTRIBUTED_C_ALIGNMENT) {
                return SmallVector<int64_t>{1, VPU::DISTRIBUTED_C_ALIGNMENT, 1, 1};
            }
        }
    }
    return optionalAlignment;
}

bool vpux::VPU::isViewOpSupportedForVF(mlir::Operation* op, std::optional<unsigned> operandNumber) {
    auto vfOp = mlir::dyn_cast_or_null<VPU::VerticalFusionOp>(op);
    auto getFirstInnerComputeOpFromVF = [](VPU::VerticalFusionOp vfOp) -> mlir::Operation* {
        auto iter = llvm::find_if(vfOp.getBody()->without_terminator(), [](mlir::Operation& nestedOp) {
            return mlir::isa<VPU::VerticalFusionOpInterface>(nestedOp);
        });
        VPUX_THROW_WHEN(iter == vfOp.getBody()->without_terminator().end(),
                        "No inner compute op found in VerticalFusionOp");
        return &*iter;
    };
    auto actualOp = vfOp != nullptr ? getFirstInnerComputeOpFromVF(vfOp) : op;
    return llvm::TypeSwitch<mlir::Operation*, bool>(actualOp)
            // E#154343: Inaccurate VPUNN cost for those ops when the size is small.
            .Case<VPU::InterpolateOp, VPU::MultiplyOp>([](auto) {
                return false;
            })
            .Case<VPU::DynamicDequantizeOp>([&](auto) {
                // E#227196 Lacking VF loop scheduling support for pattern like below:
                // DynamicDequantizeOp  MaxPool
                //          \            /
                //      DynamicDequantizeOp
                //               |
                //         Convolution
                return !operandNumber.has_value() || operandNumber.value() == 0;
            })
            .Default([](mlir::Operation*) {
                return true;
            });
}

// Check if DepthToSpace satisfies the condition of optimal SW implementation which is fused with convert op
bool vpux::VPU::satisfiesOptimizedDepthToSpace(VPU::DepthToSpaceOp d2sOp, config::ArchKind arch) {
    // DepthToSpace kernel is specially optimized for the conditions below
    auto swOp = mlir::dyn_cast<VPU::SWOpInterface>(d2sOp.getOperation());
    if (swOp.supportLoweringAsDMA()) {
        return false;
    }
    if (arch <= config::ArchKind::NPU40XX) {
        return false;
    }
    if (d2sOp.getMode() != IE::DepthToSpaceMode::BLOCKS_FIRST) {
        return false;
    }

    auto inElemType = mlir::dyn_cast<vpux::NDTypeInterface>(d2sOp.getInput().getType()).getElementType();
    auto outElemType = mlir::dyn_cast<vpux::NDTypeInterface>(d2sOp.getResult().getType()).getElementType();
    return inElemType.isF16() && outElemType.isF32();
}

// Check if Convert operation should use multi-shaves.
// i64/si64/ui64 input is always compute-heavy regardless of size, so it unconditionally uses
// multi-shave. When only the output is int64/uint64 (i.e. a widening convert), a lower threshold
// is applied since such conversions still benefit from multi-shave at a smaller element count
// than other types.
bool vpux::VPU::shouldConvertUseMultiShaves(vpux::NDTypeInterface inputType, vpux::NDTypeInterface outputType) {
    auto isInt64ElemType = [](vpux::NDTypeInterface type) {
        const auto elemType = type.getElementType();
        // isInteger(64) matches i64/si64/ui64 regardless of signedness
        return elemType.isInteger(64);
    };

    if (isInt64ElemType(inputType)) {
        return true;
    }

    const auto shape = getBoundedShape(inputType);
    const auto totalSize = checked_cast<size_t>(shape.totalSize());
    if (isInt64ElemType(outputType)) {
        constexpr size_t TILING_THRESHOLD_FOR_CONVERT_INT64 = 2048;
        return totalSize >= TILING_THRESHOLD_FOR_CONVERT_INT64;
    }

    return totalSize >= TILING_THRESHOLD_FOR_CONVERT;
}
