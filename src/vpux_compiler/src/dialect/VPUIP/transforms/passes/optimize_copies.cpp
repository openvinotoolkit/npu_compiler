//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPUIP/IR/attributes.hpp"
#include "vpux/compiler/dialect/VPUIP/IR/types.hpp"
#include "vpux/compiler/dialect/VPUIP/transforms/passes.hpp"

#include "vpux/compiler/core/attributes/stride_reqs.hpp"
#include "vpux/compiler/dialect/VPU/IR/attributes.hpp"
#include "vpux/compiler/dialect/VPU/utils/distributed_tensor_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/explicit_distribution_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/permute_utils.hpp"
#include "vpux/compiler/dialect/VPUIP/IR/dialect.hpp"
#include "vpux/compiler/dialect/VPUIP/IR/ops.hpp"
#include "vpux/compiler/dialect/VPUIP/transforms/rewriters.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/strides_utils.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/sw_utils.hpp"
#include "vpux/compiler/dialect/VPUIP/utils/utils.hpp"
#include "vpux/compiler/dialect/VPURT/IR/ops.hpp"
#include "vpux/compiler/dialect/const/ops.hpp"
#include "vpux/compiler/utils/permute_utils.hpp"

#include "vpux/compiler/core/aliases_info.hpp"

#include "vpux/compiler/utils/analysis.hpp"
#include "vpux/compiler/utils/rewriter.hpp"
#include "vpux/compiler/utils/types.hpp"

#include "vpux/compiler/dynamic_rewriter/dynamic_rewriter_factory.hpp"
#include "vpux/utils/core/error.hpp"
#include "vpux/utils/core/range.hpp"

#include <llvm/ADT/TypeSwitch.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Support/LogicalResult.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

namespace vpux::VPUIP {
#define GEN_PASS_DECL_OPTIMIZECOPIES
#define GEN_PASS_DEF_OPTIMIZECOPIES
#include "vpux/compiler/dialect/VPUIP/passes.hpp.inc"
}  // namespace vpux::VPUIP

using namespace vpux;

namespace {

bool isCMX2CMXCopy(vpux::VPU::MemoryKind srcMemory, vpux::VPU::MemoryKind dstMemory) {
    return srcMemory == dstMemory && srcMemory == VPU::MemoryKind::CMX_NN;
}

bool isNonDistributedCastCompatible(vpux::NDTypeInterface inType, vpux::NDTypeInterface outType) {
    auto inDistributedType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(inType);
    if (inDistributedType == nullptr || mlir::isa<VPUIP::DistributedBufferType>(outType)) {
        return false;
    }
    const auto mode = inDistributedType.getDistribution().getMode().getValue();
    if (!VPU::bitEnumContainsAny(mode, VPU::DistributionMode::DUPLICATED) &&
        mode != (VPU::DistributionMode::SEGMENTED | VPU::DistributionMode::MULTICASTED)) {
        return false;
    }
    return inDistributedType.getShape() == outType.getShape() &&
           inDistributedType.getElementType() == outType.getElementType() &&
           inDistributedType.getMemoryKind() == outType.getMemoryKind() &&
           inDistributedType.getStrides() == outType.getStrides() &&
           inDistributedType.getDimsOrder() == outType.getDimsOrder();
}

// To explicitly control the patterns exec order to assure dependency
// benefitLevels[0] is highest benefit level and represent the relative pattern is the first one to run
const uint32_t levelCount = 4;
SmallVector<mlir::PatternBenefit> benefitLevels = getBenefitLevels(levelCount);

// Check the user of the copyOp is an EltwiseOp with is_inplace
VPUIP::NCEClusterTaskOp getEltwiseInplaceUser(VPUIP::CopyOp copyOp) {
    mlir::Operation* op = copyOp.getOperation();

    auto opUsers = op->getResult(0).getUsers();
    if (opUsers.empty()) {
        return nullptr;
    }

    if (!op->hasOneUse()) {
        auto firstUserOp = *opUsers.begin();
        for (auto userOp : llvm::make_early_inc_range(opUsers)) {
            if (firstUserOp != userOp) {
                return nullptr;
            }
        }
    }

    auto copyUser = *opUsers.begin();
    auto userClusterTaskOp = mlir::dyn_cast<VPUIP::NCEClusterTaskOp>(copyUser);
    if (userClusterTaskOp != nullptr && userClusterTaskOp.getTaskType() == VPUIP::NCETaskType::ELTWISE &&
        userClusterTaskOp.getIsInplace()) {
        return userClusterTaskOp;
    }

    return nullptr;
}

// Helper function to assert operation dominance in a graph.
// It helps to avoid the following situations:
// %COPY = VPUIP.Copy(%ALLOC)   // operand does not dominate this use
// %ALLOC = memref.alloc
// It is always safe to put allocations in the beginning of the block because they don't have any producers.
// First check if an operation is an allocation. If it is, move it to the beginning of the block.
// If a buffer is not produced by an allocation, check that it comes before its consumer.
// mlir::Operation::isBeforeInBlock is an expensive check, it should be avoided whenever possible.
// useMoveAfter flag determines the method of ordering.
// useMoveAfter = true: place copy operation after the buffer:
// %COPY = VPUIP.Copy(%ALLOC)
// %op1 = ...
// %ALLOC = memref.alloc
// becomes
// %op1 = ...
// %ALLOC = memref.alloc
// %COPY = VPUIP.Copy(%ALLOC)
// useMoveAfter = false: place buffer before the copy operation:
// %COPY = VPUIP.Copy(%ALLOC)
// %op1 = ...
// %ALLOC = memref.alloc
// becomes
// %ALLOC = memref.alloc
// %COPY = VPUIP.Copy(%ALLOC)
// %op1 = ...
void rearrangeOperations(mlir::Operation* buffer, mlir::Operation* copy, const bool useMoveAfter) {
    if (mlir::isa<mlir::memref::AllocOp, VPURT::AllocDistributed>(buffer)) {
        auto& block = buffer->getParentOfType<mlir::func::FuncOp>().getBody().front();
        mlir::Operation& firstOp = block.front();
        VPUIP::moveRootAllocBefore(buffer, &firstOp);
    } else if (copy->isBeforeInBlock(buffer)) {
        if (useMoveAfter) {
            copy->moveAfter(buffer);
        } else {
            VPUIP::moveRootAllocBefore(buffer, copy);
        }
    }
}

// A SubView of a SEGMENTED buffer along its clustering axis, moved by CopyOpSequenceWithSubview from the DDR side
// onto the CMX source, slices the full (global) tensor, so each cluster may start at a different local offset.
// Such a SubView is marked with per_cluster_offsets and lowered with per-cluster buffer offsets, like an OVERLAPPED
// one (see perClusterBufferOffset in ConvertViewOpsToDeclarations). The target buffer is the copy destination of the
// SubView, so it has the SubView's result shape.
//
// The per-cluster offsets are turned into bytes with the strides of the whole buffer, which equal the strides of a
// cluster's segment only when the clustering axis is the outermost non-trivial axis in memory order (e.g. H of NHWC).
// For any other axis the SubView is not marked and the uniform local offset check applies.
//
// Sub-byte element types are not marked either: their strided copies may not be byte aligned, so
// ConvertVPUIPCopyToSWCopy can turn the Copy into a SW.Kernel, which cannot consume per_cluster_offsets.
//
// The same holds for a SubView with non-unit static strides: its result strides already include the step, but the
// per-cluster offsets are in source coordinates, so the byte offsets would be scaled by the step once too often.
bool needsPerClusterOffsets(vpux::VPUIP::DistributedBufferType sourceType,
                            vpux::VPUIP::DistributedBufferType targetType, VPUIP::SubViewOp subViewOp) {
    if (subViewOp == nullptr || sourceType.getDistribution().getMode().getValue() != VPU::DistributionMode::SEGMENTED) {
        return false;
    }
    if (const auto strides = subViewOp.getStaticStrides()) {
        if (llvm::any_of(parseIntArrayAttr<int64_t>(strides.value()), [](int64_t stride) {
                return stride != 1;
            })) {
            return false;
        }
    }
    const auto tileIndex = VPUIP::getTilingDimIndex(sourceType);
    if (!tileIndex.has_value()) {
        return false;
    }
    const auto tilingDim = Dim(tileIndex.value());
    if (sourceType.getShape()[tilingDim] == targetType.getShape()[tilingDim]) {
        return false;
    }
    const auto memShape = sourceType.getDimsOrder().toMemoryOrder(sourceType.getShape());
    const auto tilingMemDim = sourceType.getDimsOrder().toMemDim(tilingDim);
    for (auto idx : irange(tilingMemDim.ind())) {
        if (memShape[MemDim(idx)] != 1) {
            return false;
        }
    }
    return sourceType.getElemTypeSize() >= Byte(1).to<Bit>();
}

bool areDistributedBufferTypesCompatible(vpux::VPUIP::DistributedBufferType inDistributedType,
                                         vpux::VPUIP::DistributedBufferType outDistributedType,
                                         bool allowDifferentPerClusterMemoryView, ArrayRef<int64_t> subViewOffsets = {},
                                         bool perClusterOffsets = false) {
    if (mlir::succeeded(VPU::isDistributedCastCompatible(inDistributedType, outDistributedType))) {
        return true;
    }

    if (!allowDifferentPerClusterMemoryView) {
        return false;
    }

    auto inDistribution = VPU::DistributionInfo::getClassFromAttr(inDistributedType.getDistribution());
    auto outDistribution = VPU::DistributionInfo::getClassFromAttr(outDistributedType.getDistribution());
    auto inType = mlir::cast<vpux::NDTypeInterface>(inDistributedType);
    auto outType = mlir::cast<vpux::NDTypeInterface>(outDistributedType);
    if (mlir::failed(areDistributionsCompatible(inType, inDistribution, outType, outDistribution,
                                                allowDifferentPerClusterMemoryView))) {
        return false;
    }

    SmallVector<Shape> sourceMemoryOffsets = inDistributedType.getPerClusterMemoryShapeOffsets();
    SmallVector<Shape> targetMemoryOffsets = outDistributedType.getPerClusterMemoryShapeOffsets();
    SmallVector<Shape> sourceMemoryShapes = inDistributedType.getPerClusterMemoryShapes();
    SmallVector<Shape> targetMemoryShapes = outDistributedType.getPerClusterMemoryShapes();

    if (sourceMemoryOffsets.size() != targetMemoryOffsets.size() ||
        sourceMemoryShapes.size() != targetMemoryShapes.size()) {
        return false;
    }

    // Check if the data range in target memory is included in the source memory on each cluster.
    // When a SubViewOp sits between source and target, the target's per-cluster offsets are relative
    // to the subview output. Adjust them by the subview's static offsets so the comparison is in the
    // source buffer's coordinate space.
    // For a non-OVERLAPPED source the SubView is lowered to a single base offset (its static offset) shared
    // by all clusters, so the target data must also start at that same local offset inside every cluster's
    // source segment. E.g. source SEGMENTED H [32,30,30] @ [0,32,62], SubView H offset 1, target [31,30,30]
    // @ [0,31,61]: every cluster contains its range, but the local starts are [1,0,0] and clusters 1 and 2
    // would read one row past their start. An OVERLAPPED source, or a SubView that will be marked with
    // per_cluster_offsets (perClusterOffsets), gets per-cluster offsets when lowered (see perClusterBufferOffset in
    // ConvertViewOpsToDeclarations), so different local starts are fine there.
    const auto needsUniformLocalOffset =
            !subViewOffsets.empty() && !perClusterOffsets &&
            inDistributedType.getDistribution().getMode().getValue() != VPU::DistributionMode::OVERLAPPED;
    for (size_t i = 0; i < sourceMemoryOffsets.size(); i++) {
        auto sourceMemoryOffset = sourceMemoryOffsets[i].raw();
        auto targetMemoryOffset = targetMemoryOffsets[i].raw();
        auto sourceMemoryShape = sourceMemoryShapes[i].raw();
        auto targetMemoryShape = targetMemoryShapes[i].raw();
        for (size_t j = 0; j < sourceMemoryOffset.size(); j++) {
            auto adjustedTargetOffset = targetMemoryOffset[j];
            if (j < subViewOffsets.size()) {
                adjustedTargetOffset += subViewOffsets[j];
            }
            if ((sourceMemoryOffset[j] > adjustedTargetOffset) ||
                ((sourceMemoryOffset[j] + sourceMemoryShape[j]) < (adjustedTargetOffset + targetMemoryShape[j]))) {
                return false;
            }
            if (needsUniformLocalOffset && j < subViewOffsets.size() &&
                (adjustedTargetOffset - sourceMemoryOffset[j]) != subViewOffsets[j]) {
                return false;
            }
        }
    }

    return true;
}

bool isLegalAndBenefitCreateCopyFromCMXToCMX(mlir::Operation* grandparentOp, VPUIP::CopyOp parentCopyOp,
                                             VPUIP::CopyOp copyOp, vpux::Logger& nestedLogger,
                                             VPUIP::SubViewOp subViewOp = nullptr) {
    auto availableCMXSize = VPU::getTotalCMXSize(copyOp);
    auto srcDistributedType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(parentCopyOp.getInput().getType());
    auto dstDistributedType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(copyOp.getOutput().getType());

    if (srcDistributedType == nullptr || dstDistributedType == nullptr) {
        return false;
    }

    SmallVector<int64_t> svOffsets;
    if (subViewOp != nullptr) {
        svOffsets = parseIntArrayAttr<int64_t>(subViewOp.getStaticOffsets());
    }
    auto isDistributedTypeCompatibleWithCMXCopy = areDistributedBufferTypesCompatible(
            srcDistributedType, dstDistributedType, true, svOffsets,
            needsPerClusterOffsets(srcDistributedType, dstDistributedType, subViewOp));
    if (!isDistributedTypeCompatibleWithCMXCopy) {
        return false;
    }

    // count all sibling copies that will also keep the source alive
    auto parentOutput = parentCopyOp.getOutput();
    int64_t totalSiblingDstSize = 0;
    for (auto user : parentOutput.getUsers()) {
        if (auto siblingSubView = mlir::dyn_cast<VPUIP::SubViewOp>(user)) {
            for (auto subViewUser : siblingSubView.getResult().getUsers()) {
                if (auto siblingCopy = mlir::dyn_cast<VPUIP::CopyOp>(subViewUser)) {
                    if (auto siblingDstType =
                                mlir::dyn_cast<VPUIP::DistributedBufferType>(siblingCopy.getOutput().getType())) {
                        totalSiblingDstSize += siblingDstType.getTotalAllocSize().count();
                    }
                }
            }
        } else if (auto siblingCopy = mlir::dyn_cast<VPUIP::CopyOp>(user)) {
            if (auto siblingDstType = mlir::dyn_cast<VPUIP::DistributedBufferType>(siblingCopy.getOutput().getType())) {
                totalSiblingDstSize += siblingDstType.getTotalAllocSize().count();
            }
        }
    }

    if ((srcDistributedType.getTotalAllocSize().count() + totalSiblingDstSize) > availableCMXSize.count()) {
        nestedLogger.trace("Cannot create Copy from CMX to CMX because aggregate sibling buffers exceed CMX");
        return false;
    }

    // check CMX
    if ((srcDistributedType.getTotalAllocSize() + dstDistributedType.getTotalAllocSize()) > availableCMXSize) {
        nestedLogger.trace("Cannot create Copy from CMX to CMX because memory is not enough");
        return false;
    }

    // avoid long spilling
    auto module = copyOp->getParentOfType<mlir::ModuleOp>();
    auto thresholdCMXSize = VPU::getTotalCMXFragmentationAwareSize(module);
    auto hasLongSpilling = [&](mlir::Value value) -> bool {
        // If the output buffer has a stride, it indicates that the output buffer is a part of a larger root buffer, and
        // other operations must be filling the remaining parts of the root buffer. Avoid applying the optimization in
        // this case, as the pre-reserved CMX memory could lead to performance issues with other operations, such as
        // causing dynamic spilling.
        const auto strideReqs = StrideReqs::compact(dstDistributedType.getShape().size());
        return !strideReqs.checkStrides(dstDistributedType) || llvm::any_of(value.getUsers(), [&](auto user) {
            auto userClusterTaskOp = mlir::dyn_cast<VPUIP::NCEClusterTaskOp>(user);
            if (userClusterTaskOp != nullptr && userClusterTaskOp.getTaskType() == VPUIP::NCETaskType::ELTWISE) {
                SmallVector<mlir::Operation*> producerChain;
                auto producer = userClusterTaskOp.getInput() == value ? userClusterTaskOp.getWeights().getDefiningOp()
                                                                      : userClusterTaskOp.getInput().getDefiningOp();
                while (producer != nullptr && !producer->isBeforeInBlock(grandparentOp)) {
                    if (auto clusterTaskOp = mlir::dyn_cast<VPUIP::NCEClusterTaskOp>(producer)) {
                        Byte requiredCMX = VPUIP::getRequiredCMXSize(clusterTaskOp);
                        if (requiredCMX + srcDistributedType.getTotalAllocSize() > thresholdCMXSize) {
                            return true;
                        }
                        producer = clusterTaskOp.getInput().getDefiningOp();
                    } else if (auto viewOp = mlir::dyn_cast<mlir::ViewLikeOpInterface>(producer)) {
                        producer = viewOp->getOperand(0).getDefiningOp();
                    } else {
                        break;
                    }
                }
            }

            return false;
        });
    };

    if (hasLongSpilling(copyOp.getOutput())) {
        nestedLogger.trace("Cannot create Copy from CMX to CMX because the copyOp output has long spilling");
        return false;
    }

    if (!parentCopyOp->hasOneUse()) {
        auto allCopyUsersAreCompatible = [&](mlir::Value value) -> bool {
            return llvm::all_of(value.getUsers(), [&](auto user) {
                if (auto userCopyOp = mlir::dyn_cast<VPUIP::CopyOp>(user)) {
                    auto dstDistributedType = mlir::dyn_cast_or_null<VPUIP::DistributedBufferType>(
                            VPUIP::extractDataType(userCopyOp.getResult()));

                    return (dstDistributedType != nullptr) &&
                           areDistributedBufferTypesCompatible(srcDistributedType, dstDistributedType, true);
                }

                if (auto userSubViewOp = mlir::dyn_cast<VPUIP::SubViewOp>(user)) {
                    if (!userSubViewOp->hasOneUse()) {
                        return false;
                    }

                    auto userCopyOp = mlir::dyn_cast<VPUIP::CopyOp>(*userSubViewOp.getResult().getUsers().begin());
                    if (userCopyOp == nullptr) {
                        return false;
                    }

                    auto dstDistributedType = mlir::dyn_cast_or_null<VPUIP::DistributedBufferType>(
                            VPUIP::extractDataType(userCopyOp.getResult()));
                    auto userSvOffsets = parseIntArrayAttr<int64_t>(userSubViewOp.getStaticOffsets());

                    return (dstDistributedType != nullptr) &&
                           areDistributedBufferTypesCompatible(
                                   srcDistributedType, dstDistributedType, true, userSvOffsets,
                                   needsPerClusterOffsets(srcDistributedType, dstDistributedType, userSubViewOp));
                }

                return false;
            });
        };

        if (!allCopyUsersAreCompatible(parentCopyOp.getOutput())) {
            nestedLogger.trace("Cannot create Copy from CMX to CMX because parent CopyOp has multiple uses and not all "
                               "of them are compatible");
            return false;
        }
    }

    return true;
}

//
// RemoveUnusedCopyOp
//

class RemoveUnusedCopyOp final : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    RemoveUnusedCopyOp(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), _log(log) {
    }

    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger _log;
};

mlir::LogicalResult RemoveUnusedCopyOp::matchAndRewrite(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter) const {
    // Only remove copies whose output value has no users.
    if (!copyOp->use_empty()) {
        return mlir::failure();
    }

    // Skip CMX2CMX pattern and process it in CMX2CMXCopy.
    auto inputType = mlir::cast<vpux::NDTypeInterface>(copyOp.getInput().getType());
    auto outputType = mlir::cast<vpux::NDTypeInterface>(copyOp.getOutput().getType());
    if (isCMX2CMXCopy(inputType.getMemoryKind(), outputType.getMemoryKind())) {
        return mlir::failure();
    }

    // Never remove a copy that writes into a BlockArgument buffer.
    auto outputBuff = copyOp.getOutputBuff();
    if (mlir::isa<mlir::BlockArgument>(outputBuff)) {
        return mlir::failure();
    }

    // If there is any intermediate view op between outputBuff and the alloc, do not remove.
    auto rootBuff = VPUIP::getRootBuffer(outputBuff);
    if (rootBuff != outputBuff) {
        return mlir::failure();
    }

    auto allocOp = outputBuff.getDefiningOp<mlir::memref::AllocOp>();
    if (allocOp != nullptr) {
        for (auto& use : allocOp->getUses()) {
            if (use.getOwner() != copyOp.getOperation()) {
                return mlir::failure();
            }
        }
    }

    _log.trace("Removing unused CopyOp at {0}", copyOp->getLoc());

    rewriter.eraseOp(copyOp);
    if (allocOp != nullptr && allocOp->use_empty()) {
        rewriter.eraseOp(allocOp);
    }

    return mlir::success();
}

//
// CopyOpSequence
//

class CopyOpSequence final : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    CopyOpSequence(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger log;
};

mlir::LogicalResult CopyOpSequence::matchAndRewrite(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter) const {
    log.trace("CopyOpSequence: Copy at {0}", copyOp->getLoc());

    auto isCopyOpDistributed = vpux::VPUIP::hasDistributedOperand(copyOp);

    auto nestedLogger = log.nest();
    if (mlir::isa<mlir::BlockArgument>(copyOp.getInput())) {
        nestedLogger.trace("CopyOpSequence: cannot match because the parent is not a CopyOp, but a BlockArgument");
        return mlir::failure();
    }

    auto distributedCastOp = copyOp.getInput().getDefiningOp<VPUIP::DistributedCastOp>();
    auto parentCopyOp = distributedCastOp != nullptr ? distributedCastOp.getInput().getDefiningOp<VPUIP::CopyOp>()
                                                     : copyOp.getInput().getDefiningOp<VPUIP::CopyOp>();
    if (parentCopyOp == nullptr) {
        if (auto parentOp = copyOp.getInput().getDefiningOp()) {
            nestedLogger.trace("CopyOpSequence: cannot match because parent CopyOp is {0}",
                               parentOp->getName().getStringRef());
            return mlir::failure();
        }
        nestedLogger.trace("CopyOpSequence: cannot match because parent CopyOp is nullptr");
        return mlir::failure();
    }
    if (!isCopyOpDistributed && vpux::VPUIP::hasDistributedOperand(parentCopyOp)) {
        nestedLogger.trace("CopyOpSequence: cannot match non-distributed copyOp with a distributed CopyOp parent");
        return mlir::failure();
    }
    if (isCopyOpDistributed && !vpux::VPUIP::hasDistributedOperand(parentCopyOp)) {
        nestedLogger.trace("CopyOpSequence: cannot match distributed copyOp with a non-distributed CopyOp parent");
        return mlir::failure();
    }

    if (mlir::isa<mlir::BlockArgument>(parentCopyOp.getOutputBuff()) ||
        !(isBufAllocOp(parentCopyOp.getOutputBuff().getDefiningOp()) ||
          VPUIP::getRootAlloc<mlir::memref::AllocOp>(parentCopyOp.getOutputBuff()) ||
          VPUIP::getRootAlloc<VPURT::AllocDistributed>(parentCopyOp.getOutputBuff()))) {
        nestedLogger.trace("CopyOpSequence: cannot match because parent's output buffer is not produced by allocation");
        return mlir::failure();
    }

    // Skip CopyOpSequence when this distributed copy writes into a CMX SubView that feeds a ConcatViewOp:
    // fusing would replace the DDR source with a bare SubView.
    if (isCopyOpDistributed && copyOp.getOutputBuff().getDefiningOp<VPUIP::SubViewOp>() != nullptr) {
        for (auto* user : copyOp.getOutput().getUsers()) {
            if (mlir::isa<VPUIP::ConcatViewOp>(user)) {
                nestedLogger.trace(
                        "CopyOpSequence: cannot match because copy feeds a CMX ConcatViewOp via SubView output");
                return mlir::failure();
            }
        }
    }

    if (!vpux::VPUIP::hasDistributedOperand(parentCopyOp)) {
        for (auto user : parentCopyOp.getOutput().getUsers()) {
            if (mlir::isa<VPUIP::SubViewOp>(user)) {
                // if intermediate SubViewOp users, skip due to accuracy loss
                // TODO E#35612: implement support for intermediate SubViewOp users
                nestedLogger.trace(
                        "CopyOpSequence: cannot match because intermediate SubViewOp users, skip due to accuracy loss");
                return mlir::failure();
            }
        }
    }
    auto reduce = [&]() {
        if (!isCopyOpDistributed) {
            rewriter.replaceOpWithNewOp<VPUIP::CopyOp>(copyOp, parentCopyOp.getInput(), copyOp.getOutputBuff());

            // CopyOp can have MemoryEffect so "hanging" unused parentCopyOp might not be erased by MLIR automatically
            if (parentCopyOp->use_empty()) {
                rewriter.eraseOp(parentCopyOp);
            }

            nestedLogger.trace("CopyOpSequence: successfully fused sequence of copies into one op");
        } else {
            rewriter.replaceOp(copyOp, parentCopyOp.getInput());
            if (distributedCastOp && distributedCastOp->use_empty()) {
                rewriter.eraseOp(distributedCastOp);
            }
            if (parentCopyOp->use_empty()) {
                rewriter.eraseOp(parentCopyOp);
            }
            nestedLogger.trace("CopyOpSequence: successfully fused sequence of distributed copies into one op");
        }

        return mlir::success();
    };

    // In case the new copyOp will be eliminated after copyOp sequence optimization, and the user of copyOp is
    // an EltwiseOp with is_inplace, then the inplace buffer for EltwiseOp should be updated.
    auto parentCopyOpInputType = mlir::cast<vpux::NDTypeInterface>(parentCopyOp.getInput().getType());
    auto copyOutput = copyOp.getOutputBuff();
    auto copyOutputType = mlir::cast<vpux::NDTypeInterface>(copyOutput.getType());

    auto areValuesCompatible = [&](mlir::Value input, mlir::Value output, vpux::Logger& nestedLogger,
                                   bool allowDifferentPerClusterMemoryView) -> bool {
        VPUX_THROW_UNLESS(mlir::isa<mlir::MemRefType>(input.getType()) ||
                                  mlir::isa<vpux::VPUIP::DistributedBufferType>(input.getType()),
                          "Unsupported buffer type");

        if (mlir::isa<mlir::MemRefType>(input.getType())) {
            return input.getType() == output.getType();
        }

        auto inDistributedType = mlir::dyn_cast_or_null<VPUIP::DistributedBufferType>(VPUIP::extractDataType(input));
        auto outDistributedType = mlir::dyn_cast_or_null<VPUIP::DistributedBufferType>(VPUIP::extractDataType(output));
        if (inDistributedType == nullptr || outDistributedType == nullptr) {
            nestedLogger.trace("CopyOpSequence: types are not distributed");
            return false;
        }

        return areDistributedBufferTypesCompatible(inDistributedType, outDistributedType,
                                                   allowDifferentPerClusterMemoryView);
    };

    if (!isCopyOpDistributed && !isCMX2CMXCopy(parentCopyOpInputType.getMemoryKind(), copyOutputType.getMemoryKind())) {
        nestedLogger.trace("CopyOpSequence: optimizing non-CMX2CMX copy");
        return reduce();
    }
    if (!isCopyOpDistributed && parentCopyOpInputType != copyOutputType) {
        nestedLogger.trace("CopyOpSequence: optimizing two CMX2DDR/DDR2DDR/DDR2CMX copies");
        return reduce();
    }

    auto grandparentOp = parentCopyOp.getInput().getDefiningOp();
    if (grandparentOp == nullptr) {
        nestedLogger.trace("CopyOpSequence: cannot match because grandparent of current CopyOp is not an operation");
        return mlir::failure();
    }
    auto isGrandparentCompatible =
            areValuesCompatible(grandparentOp->getResult(0), copyOp.getResult(), nestedLogger, false);

    const auto castToType = [&](mlir::Value value, mlir::Type targetType) -> mlir::Value {
        const auto valueNDType = mlir::cast<vpux::NDTypeInterface>(value.getType());
        const auto targetNDType = mlir::cast<vpux::NDTypeInterface>(targetType);
        if (valueNDType.getElementType() != targetNDType.getElementType()) {
            const auto quantizeCastType = valueNDType.changeElemType(targetNDType.getElementType());
            value = VPUIP::QuantizeCastOp::create(rewriter, copyOp.getLoc(), quantizeCastType, value);
        }
        if (value.getType() != targetType) {
            value = VPUIP::DistributedCastOp::create(rewriter, copyOp.getLoc(), targetType, value);
        }
        return value;
    };

    mlir::Value replacement = parentCopyOp.getInput();
    if (auto eltwiseInPlaceUser = getEltwiseInplaceUser(copyOp)) {
        nestedLogger.trace("CopyOpSequence: CopyOp is an eltwise in_place NCEClusterTask user");

        if (isCopyOpDistributed && !vpux::VPUIP::hasDistributedOperand(eltwiseInPlaceUser)) {
            nestedLogger.trace(
                    "CopyOpSequence: cannot fuse a distributed CopyOp with non-distributed user NCEClusterTask");
            return mlir::failure();
        }

        // Found the inplace buffer of nceOp and replace use
        auto nceOutputBuff = vpux::VPUIP::getRootBuffer(eltwiseInPlaceUser.getOutputBuff());
        auto copyOpOutBuff = vpux::VPUIP::getRootBuffer(copyOp.getOutputBuff());

        if (nceOutputBuff == copyOpOutBuff) {
            mlir::Value inPlaceOutput;
            if (isCopyOpDistributed) {
                if (!vpux::VPUIP::hasDistributedOperand(grandparentOp)) {
                    nestedLogger.trace("CopyOpSequence: cannot match because current CopyOp is distributed and its "
                                       "grandparent is non-distributed");
                    return mlir::failure();
                }
                if (mlir::isa<VPUIP::NCEClusterTaskOp, VPUIP::SwKernelOp>(grandparentOp)) {
                    inPlaceOutput = VPUIP::getLayerOutputs(grandparentOp)[0];
                } else if (VPUIP::isPureViewOp(grandparentOp) && grandparentOp->hasOneUse()) {
                    inPlaceOutput = grandparentOp->getResult(0);
                } else {
                    nestedLogger.trace("CopyOpSequence: cannot match because current CopyOp is distributed and its "
                                       "grandparent isn't an NCEClusterTask, SwKernel, or single-use view op");
                    return mlir::failure();
                }
            }

            if (!isGrandparentCompatible) {
                nestedLogger.trace("CopyOpSequence: cannot match because types aren't compatible");
                return mlir::failure();
            }

            if (isCopyOpDistributed) {
                if (!areValuesCompatible(inPlaceOutput, eltwiseInPlaceUser.getOutputBuff(), nestedLogger, false)) {
                    nestedLogger.trace(
                            "CopyOpSequence: cannot replace inplace output because distributed types are incompatible");
                    return mlir::failure();
                }

                if (inPlaceOutput.getType() != nceOutputBuff.getType()) {
                    rewriter.setInsertionPointAfter(grandparentOp);
                    inPlaceOutput = castToType(inPlaceOutput, nceOutputBuff.getType());
                }
                replacement = inPlaceOutput;
                rewriter.replaceAllUsesWith(nceOutputBuff, inPlaceOutput);
            } else {
                nestedLogger.trace("CopyOpSequence: current CopyOp is non-distributed");
                // Check ViewLikeOp without output_buff
                const auto isViewLikeOpWithoutOutputBuff = [&](mlir::Operation* op) -> bool {
                    return mlir::isa<VPUIP::DistributedCastOp, VPUIP::NonDistributedCastOp, VPUIP::SubViewOp,
                                     VPUIP::PermuteCastOp, VPUIP::QuantizeCastOp, VPUIP::GenericReshapeOp,
                                     VPUIP::ShapeCastOp, VPUIP::StubOp, VPUIP::ViewOp, VPUIP::ExtractFlatSliceOp>(op);
                };

                mlir::Value parentCopyOpInputBuff;
                // For view-like ops getLayerOutputs will incorrectly return
                // value that is an input to it rather than returning its own
                // output. Instead just call getResult directly.
                if (isViewLikeOpWithoutOutputBuff(grandparentOp)) {
                    parentCopyOpInputBuff = grandparentOp->getResult(0);
                } else {
                    parentCopyOpInputBuff = VPUIP::getLayerOutputs(grandparentOp)[0];
                }

                //
                // In case there is a ViewOp make ElemType consistent for Inplace buffer
                // After optimize copyOp sequence, need to get the root buffer of Input Buf 1 as new input buffer of
                // ViewOp
                //             |
                //     CMX: Input Buf 1
                //             |
                //     CopyOp (CMX2DDR)
                //             |
                //     CopyOp (DDR2CMX)
                //     (CMX: Input Buf 2)           (CMX: Input Buf 3)
                //                     \                 /
                //             EltwiseOp with Inplace (Input Buf 2)
                //                     /                 |
                //     ViewOp (Input Buf 2)
                //
                mlir::Operation* viewOp = nullptr;
                for (auto user : nceOutputBuff.getUsers()) {
                    if (mlir::isa<VPUIP::ViewOp>(user->getResult(0).getDefiningOp())) {
                        viewOp = mlir::cast<VPUIP::ViewOp>(user->getResult(0).getDefiningOp());
                    }
                }

                if (viewOp == nullptr) {
                    rewriter.replaceAllUsesWith(nceOutputBuff, parentCopyOpInputBuff);
                } else {
                    rewriter.replaceAllUsesExcept(nceOutputBuff, parentCopyOpInputBuff, viewOp);
                    rewriter.replaceOpWithNewOp<VPUIP::ViewOp>(viewOp, viewOp->getResult(0).getType(),
                                                               vpux::VPUIP::getRootBuffer(parentCopyOpInputBuff));
                }
            }
        }
    }

    if (isCopyOpDistributed && grandparentOp->getResult(0).getType() != copyOp.getResult().getType()) {
        if (!isGrandparentCompatible) {
            // Avoid performance regressions on VPUX3xxx
            if (!config::isArchVPUX3XXX(config::getArch(copyOp)) &&
                isLegalAndBenefitCreateCopyFromCMXToCMX(grandparentOp, parentCopyOp, copyOp, nestedLogger)) {
                // rewrite with a new CMX2CMX copy
                rewriter.setInsertionPointAfter(copyOp);
                rewriter.replaceOpWithNewOp<VPUIP::CopyOp>(copyOp, parentCopyOp.getInput(), copyOp.getOutputBuff());

                if (distributedCastOp && distributedCastOp->use_empty()) {
                    rewriter.eraseOp(distributedCastOp);
                }

                if (parentCopyOp->use_empty()) {
                    rewriter.eraseOp(parentCopyOp);
                }

                nestedLogger.trace(
                        "CopyOpSequence: successfully fused sequence of distributed copies into one CMX2CMX "
                        "Copy when the input type and output type have different memory views on each cluster");

                return mlir::success();
            } else {
                nestedLogger.trace("CopyOpSequence: cannot match because types aren't compatible when current CopyOp "
                                   "is distributed");
                return mlir::failure();
            }
        }

        // check CMX
        auto availableCMXSize = VPU::getTotalCMXSize(copyOp);
        auto rootBuffer = vpux::VPUIP::getRootBuffer(parentCopyOp.getInput());
        auto rootBufferType = mlir::dyn_cast<vpux::NDTypeInterface>(rootBuffer.getType());
        auto rootBufferSize = rootBufferType.getTotalAllocSize();
        auto copyOutputType = mlir::dyn_cast<vpux::NDTypeInterface>(copyOp.getOutput().getType());
        auto copyOutputSize = copyOutputType.getTotalAllocSize();

        if (rootBufferSize > copyOutputSize) {
            auto increasedBufferSize = rootBufferSize - copyOutputSize;
            for (auto user : copyOp.getOutput().getUsers()) {
                if (mlir::isa<VPUIP::NCEClusterTaskOp>(user)) {
                    Byte requiredCMX = VPUIP::getRequiredCMXSize(user);
                    if ((requiredCMX + increasedBufferSize) > availableCMXSize) {
                        nestedLogger.trace("CopyOpSequence: cannot match because CMX size is not enough for the "
                                           "increased size from root buffer");
                        return mlir::failure();
                    }
                }
            }
        }

        rewriter.setInsertionPointAfter(parentCopyOp);
        // Restore the eliminated CopyOp result type, including element type and distribution metadata.
        replacement = castToType(replacement, copyOp.getResult().getType());
        rewriter.replaceOp(copyOp, replacement);

        if (distributedCastOp && distributedCastOp->use_empty()) {
            rewriter.eraseOp(distributedCastOp);
        }

        if (parentCopyOp->use_empty()) {
            rewriter.eraseOp(parentCopyOp);
        }
        nestedLogger.trace(
                "CopyOpSequence: successfully fused sequence of distributed copies into one op when producer type does "
                "not match the output type.");
        return mlir::success();
    }
    nestedLogger.trace("CopyOpSequence: didn't find NCEClusterTask eltwise in_place user. Fallback optimization.");

    return reduce();
}

//
// CMXToCMXCopy
//

bool isHighDimInputStrideCopy(VPUIP::CopyOp distributedCopyOp) {
    if (!mlir::isa_and_nonnull<VPUIP::SubViewOp>(distributedCopyOp.getOperand(0).getDefiningOp())) {
        return false;
    }
    // Copy cannot be eliminated for nested SubViewOps
    auto isNestedSubviewUser = llvm::any_of(distributedCopyOp->getUsers(), [](mlir::Operation* user) {
        return mlir::isa<VPUIP::SubViewOp>(user);
    });
    if (isNestedSubviewUser) {
        return false;
    }
    auto inputType = mlir::dyn_cast<vpux::NDTypeInterface>(distributedCopyOp->getOperand(0).getType());
    auto outputType = mlir::dyn_cast<vpux::NDTypeInterface>(distributedCopyOp->getResult(0).getType());
    const auto inputElemSize = inputType.getElemTypeSize();
    const auto inputShape = inputType.getShape();
    const auto inputLayout = inputType.getDimsOrder();
    const auto outputElemSize = outputType.getElemTypeSize();
    const auto outputShape = outputType.getShape();
    const auto outputLayout = outputType.getDimsOrder();
    if (inputElemSize != outputElemSize || inputShape != outputShape || inputLayout != outputLayout) {
        return false;
    }
    auto inputMemShape = inputType.getMemShape().raw();
    auto inputMemStrides = inputType.getMemStrides().raw();
    auto getStrideDim = [&]() -> Dim {
        for (auto ind : irange(inputMemShape.size()) | reversed) {
            auto dim = Dim(ind);
            if (ind == inputMemShape.size() - 1 && inputMemStrides[ind] != inputElemSize) {
                return dim;
            } else if (ind != inputMemShape.size() - 1) {
                const auto prevMemDim = ind + 1;
                if (inputMemStrides[ind] != inputMemStrides[prevMemDim] * inputMemShape[prevMemDim]) {
                    return dim;
                }
            }
        }
        return Dim(0);
    };
    auto strideDim = getStrideDim();
    return strideDim == Dims4D::Act::N;
}

bool isDistributedInOutCompatible(VPUIP::CopyOp distributedCopyOp) {
    const auto distributedCopyInput = distributedCopyOp->getOperand(0);
    const auto distributedCopyOutput = distributedCopyOp->getResult(0);
    const auto inDistributedType =
            mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(VPUIP::extractDataType(distributedCopyInput));
    const auto outDistributedType =
            mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(VPUIP::extractDataType(distributedCopyOutput));
    if (inDistributedType != outDistributedType) {
        if (inDistributedType == nullptr || outDistributedType == nullptr) {
            return false;
        }

        if (VPU::areDistributionAttrsCompatible(inDistributedType, outDistributedType).failed()) {
            return false;
        }
    }

    return true;
}

bool isExcludedUser(mlir::Operation* op) {
    // For normal case, NCE or groupOp conncet to ConcatView directly
    if (mlir::isa<VPUIP::ConcatViewOp>(op)) {
        return true;
    }

    // For sparse with distributedCast case, NCE or groupOp conncet to distributedCastOp
    if (auto castOp = mlir::dyn_cast<VPUIP::DistributedCastOp>(op)) {
        if (castOp->hasOneUse() && mlir::isa<VPUIP::ConcatViewOp>(*castOp.getResult().getUsers().begin())) {
            return true;
        }
    }
    return false;
}

bool needInsertCopies(mlir::Operation* op, size_t resultIndex) {
    if (op->use_empty()) {
        return false;
    }

    for (auto user : op->getResult(resultIndex).getUsers()) {
        if (VPUIP::isPureViewOp(user)) {
            if (isExcludedUser(user)) {
                continue;
            }

            // currently we can only propagate stride through quantizeCast, but could not for other view like. For
            // example: 1x16x32x64 genericReshape to 1x16x16x128(NCHW), if input stride is in H [33280,2080,65,1], don't
            // know how to set output stride. Some special case may work, like input stride in C [34816,2048,64, 1],
            // but haven't been handled.
            if (mlir::isa<VPUIP::QuantizeCastOp>(user)) {
                VPUX_THROW_UNLESS(user->getNumResults() == 1, "QuantizeCastOp must have single output");
                if (needInsertCopies(user, 0)) {
                    return true;
                }
                continue;
            }

            // Insert copies for other view like operation
            return true;
        }

        if (!mlir::isa<VPUIP::CopyOp>(user)) {
            return true;
        }
    }
    return false;
}

void propagateStrideInfo(mlir::Operation* parent, size_t resultIndex, mlir::PatternRewriter& rewriter) {
    if (parent->use_empty()) {
        return;
    }

    auto origOutType = mlir::cast<vpux::NDTypeInterface>(parent->getResult(resultIndex).getType());
    const auto inReqs = StrideReqs::compact(origOutType.getRank());
    if (inReqs.checkStrides(origOutType)) {
        return;
    }
    auto parentStrides = getStrides(parent->getResult(resultIndex));

    for (auto user : llvm::make_early_inc_range(parent->getResult(resultIndex).getUsers())) {
        if (isExcludedUser(user)) {
            continue;
        }

        if (mlir::isa<VPUIP::CopyOp>(user)) {
            continue;
        }

        if (mlir::isa<VPUIP::QuantizeCastOp>(user)) {
            VPUX_THROW_UNLESS(user->getNumResults() == 1, "QuantizeCastOp must have single output");
            auto origType = mlir::cast<vpux::NDTypeInterface>(user->getResult(0).getType());
            auto newType = origType.changeStrides(parentStrides);
            user->getResult(0).setType(newType);
            propagateStrideInfo(user, 0, rewriter);
            continue;
        }

        if (vpux::VPUIP::hasDistributedOperand(user)) {
            // DistrCopy need to re-create to make sure stride info propagated.
            auto copyOp = mlir::dyn_cast<VPUIP::CopyOp>(user);
            rewriter.setInsertionPointAfter(parent);
            auto newCopyOp =
                    VPUIP::CopyOp::create(rewriter, copyOp->getLoc(), copyOp->getOperand(0), copyOp.getOutputBuff());
            auto allocOp = copyOp.getOutputBuff().getDefiningOp();
            rearrangeOperations(allocOp, newCopyOp, true);
            rewriter.replaceOp(copyOp, newCopyOp->getResult(0));
            continue;
        }

        VPUX_THROW("Unsupported operation type {0} to propagate stride info", user->getName());
    }
}

void insertCopiesAfterNCETask(VPUIP::NCEClusterTaskOp parentNCE, size_t resultIndex, mlir::Type origType,
                              mlir::PatternRewriter& rewriter) {
    auto nceOutType = mlir::dyn_cast<vpux::NDTypeInterface>(origType);
    rewriter.setInsertionPointAfter(parentNCE);
    // To DDR
    auto newDDRType = nceOutType.changeMemSpace(VPU::MemoryKind::DDR);
    auto newAllocDDROp = mlir::memref::AllocOp::create(rewriter, appendLoc(parentNCE->getLoc(), "new_DDR_buffer"),
                                                       mlir::cast<mlir::MemRefType>(newDDRType));
    auto newCopyToDDR = VPUIP::CopyOp::create(rewriter, appendLoc(parentNCE->getLoc(), "stride_to_compact"),
                                              parentNCE->getResult(resultIndex), newAllocDDROp);

    // To CMX
    auto newAllocCMXOp = mlir::memref::AllocOp::create(rewriter, appendLoc(parentNCE->getLoc(), "new_CMX_buffer"),
                                                       mlir::cast<mlir::MemRefType>(nceOutType));
    auto newCopyToCMX = VPUIP::CopyOp::create(rewriter, parentNCE->getLoc(), newCopyToDDR.getResult(), newAllocCMXOp);

    rewriter.replaceUsesWithIf(parentNCE->getResult(resultIndex), newCopyToCMX.getResult(),
                               [&](mlir::OpOperand& opOperand) {
                                   return opOperand.getOwner() != newCopyToDDR && !isExcludedUser(opOperand.getOwner());
                               });
}

void insertCopiesAfterNCETaskDistributedBuffer(VPUIP::NCEClusterTaskOp nceTask, size_t resultIndex, mlir::Type origType,
                                               mlir::PatternRewriter& rewriter) {
    auto nceOutDistributedType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(origType);
    auto nceOutType = mlir::dyn_cast<vpux::NDTypeInterface>(nceOutDistributedType.getCompactType());
    rewriter.setInsertionPointAfter(nceTask);
    // To DDR
    auto newDDRType = nceOutType.changeMemSpace(VPU::MemoryKind::DDR);
    auto newAllocDDROp = mlir::memref::AllocOp::create(rewriter, appendLoc(nceTask->getLoc(), "new_DDR_buffer"),
                                                       mlir::cast<mlir::MemRefType>(newDDRType));

    auto newTillingCopyToDDR =
            VPUIP::CopyOp::create(rewriter, appendLoc(nceTask->getLoc(), "stride_to_compact"),
                                  nceTask->getResult(resultIndex), static_cast<mlir::Value>(newAllocDDROp));
    // To CMX
    auto newDistributeBuff = VPURT::AllocDistributed::create(rewriter, appendLoc(nceTask->getLoc(), "new_CMX_buffer"),
                                                             nceOutDistributedType, nullptr, nullptr);
    auto newTillingCopyToCMX = VPUIP::CopyOp::create(rewriter, nceTask->getLoc(), newTillingCopyToDDR->getResult(0),
                                                     static_cast<mlir::Value>(newDistributeBuff.getBuffer()));

    rewriter.replaceUsesWithIf(
            nceTask->getResult(resultIndex), newTillingCopyToCMX->getResult(0), [&](mlir::OpOperand& opOperand) {
                return opOperand.getOwner() != newTillingCopyToDDR && !isExcludedUser(opOperand.getOwner());
            });
}

void handleStrideForOtherUsers(mlir::Operation* parent, size_t resultIndex, mlir::Type origType,
                               mlir::PatternRewriter& rewriter, Logger log) {
    if (needInsertCopies(parent, resultIndex)) {
        if (auto nceTask = mlir::dyn_cast_or_null<VPUIP::NCEClusterTaskOp>(parent)) {
            if (!vpux::VPUIP::hasDistributedOperand(nceTask)) {
                insertCopiesAfterNCETask(nceTask, resultIndex, origType, rewriter);
            } else {
                insertCopiesAfterNCETaskDistributedBuffer(nceTask, resultIndex, origType, rewriter);
            }
        } else {
            VPUX_THROW("Incorrect parent type {0}", parent->getName());
        }
        log.trace("Insert a pair of copy to handle stride");
    } else {
        propagateStrideInfo(parent, resultIndex, rewriter);
        log.trace("Propagate stride info to child");
    }
}

/// Finds an op->getResult(x) that is equal to value. Returns result index.
size_t findMatchingResultIndex(mlir::Value value, mlir::Operation* op) {
    const auto& results = op->getResults();
    auto it = llvm::find(results, value);
    VPUX_THROW_WHEN(it == results.end(), "Failed to find {0} in op's results: {1}", value, op);
    return std::distance(op->getResults().begin(), it);
}

class CMXToCMXCopy final : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    CMXToCMXCopy(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger log;
};

mlir::LogicalResult CMXToCMXCopy::matchAndRewrite(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter) const {
    /*
     Remove CMX2CMX Copy without SubView:
         Copy(DDR2CMX)                    Copy(DDR2CMX)
              |                                |
            NCEOp           =>               NCEOp
              |
         Copy(CMX2CMX)

     Remove CMX2CMX Copy with SubView:
        Copy(DDR2CMX)                Copy(DDR2CMX)  SubView
              |                                \     /
            NCEOp       SubView   =>            NCEOp
               \         /
              Copy(CMX2CMX)

     For Cluster-ed scenario, it is possible to have:
        Copy(DDR2CMX)                Copy(DDR2CMX)  SubView
              |                            |           |
            NCEOp        =>                |    (DistributedCast)
              |                            \        / (output_buff)
    (DistributedCast)  SubView                NCEOp
               \         / (output_buff)
              Copy(CMX2CMX)

    For Cluster-ed scenario with sparsity map, final subgraph should be:
               Alloc Data    Alloc SparsityMap
                    |                |
                 SubView          SubView    -> (if original SubView output had multiple
                    |                |           consumers, this is their new producer)
            (DistributedCast) (DistributedCast)
                    \                /
  (output_data_buff) \              / (output_sparsity_map_buff)
                      \            /
                           NCEOp


     */
    // Check current CopyOp source and destination
    log.trace("CMX2CMXCopy: Copy at {0}", copyOp->getLoc());
    auto nestedLogger = log.nest();

    auto inputType = mlir::cast<vpux::NDTypeInterface>(copyOp.getInput().getType());
    auto outputType = mlir::cast<vpux::NDTypeInterface>(copyOp.getOutput().getType());

    // Only remove redundant CMX2CMX CopyOps
    if (!isCMX2CMXCopy(inputType.getMemoryKind(), outputType.getMemoryKind())) {
        nestedLogger.trace("Cannot match because the transfer is not CMX->CMX");
        return mlir::failure();
    }

    auto distributedCast = copyOp.getInput().getDefiningOp<VPUIP::DistributedCastOp>();

    // if detect the subview before input, remove the copies may cause CMX OOM
    // so check whether removing the CMX2CMX copy will exceed CMX limitation
    auto isInputCompatible = true;
    if (!vpux::VPUIP::hasDistributedOperand(copyOp)) {
        if (auto definingOp = copyOp.getInput().getDefiningOp()) {
            if (auto subViewOpBefore = mlir::dyn_cast<VPUIP::SubViewOp>(definingOp)) {
                // find the pattern: source data -> subview -> copy -> users
                // check for all users, if any user's CMX size exceeds the limitation, then cannot remove the copy
                auto newInputCmxSize =
                        mlir::cast<vpux::NDTypeInterface>(subViewOpBefore.getSource().getType()).getTotalAllocSize();
                for (auto copyOpUser : copyOp.getOutput().getUsers()) {
                    Byte requiredCMX = VPUIP::getRequiredCMXSize(copyOpUser);
                    requiredCMX -= inputType.getTotalAllocSize();
                    requiredCMX += newInputCmxSize;
                    nestedLogger.trace("CMX Demand: {0} -> {1} for {2}", VPUIP::getRequiredCMXSize(copyOpUser),
                                       requiredCMX, copyOpUser->getLoc());
                    if (requiredCMX > VPU::getTotalCMXSize(copyOp)) {
                        isInputCompatible = false;
                        break;
                    }
                }
            }
        }

        // TileOp's required CMX is always bigger than CopyOp.
        // For Dynamic_Tile, its boundary of input and output is same when compiling to looks like needing same CMX.
        // But for runtime, it gets actual shapes. So removing the copies may cause runtime issue.
        for (auto copyOpUser : copyOp->getUsers()) {
            if (auto swKernelOp = mlir::dyn_cast<VPUIP::SwKernelOp>(copyOpUser)) {
                if (getSwKernelEntryName(swKernelOp) == "dynamic_tile") {
                    isInputCompatible = false;
                    break;
                }
            }
        }
    } else {
        isInputCompatible = isDistributedInOutCompatible(copyOp);
    }

    nestedLogger.trace("isInputCompatible={0}", isInputCompatible);

    // CMX Concat case with SubView, update the buffers used
    if (auto copySubView = copyOp.getOutputBuff().getDefiningOp<VPUIP::SubViewOp>()) {
        nestedLogger.trace("Found copySubView: {0}", copySubView);
        // case with SubView - retrieve operations to be re-linked
        auto parentNCE = distributedCast == nullptr ? copyOp.getInput().getDefiningOp()
                                                    : distributedCast.getInput().getDefiningOp();

        if (!vpux::VPUIP::hasDistributedOperand(copyOp) && !mlir::isa<VPUIP::NCEClusterTaskOp>(parentNCE)) {
            nestedLogger.trace("Cannot match because copy operation is non-distributed so it must be a successor of "
                               "NCEClusterTask");
            return mlir::failure();
        }

        if (vpux::VPUIP::hasDistributedOperand(copyOp) && mlir::isa<VPUIP::SubViewOp, VPUIP::ConcatViewOp>(parentNCE)) {
            nestedLogger.trace("Cannot remove Copy because of {0}", parentNCE->getName());
            return mlir::failure();
        }

        auto copySubViewInput = copySubView->getOperand(0);
        auto masterBuffer = llvm::TypeSwitch<mlir::Type, mlir::Operation*>(copySubViewInput.getType())
                                    .Case<mlir::MemRefType>([&copySubViewInput](mlir::Type) {
                                        return VPUIP::getRootAlloc<mlir::memref::AllocOp>(copySubViewInput);
                                    })
                                    .Case<VPUIP::DistributedBufferType>([&copySubViewInput](mlir::Type) {
                                        return VPUIP::getRootAlloc<VPURT::AllocDistributed>(copySubViewInput);
                                    })
                                    .Default([&nestedLogger](mlir::Type type) {
                                        nestedLogger.trace("Unknown buffer type: {0}", type);
                                        return nullptr;
                                    });

        if (masterBuffer == nullptr) {
            nestedLogger.trace("Cannot match because source isn't master buffer");
            return mlir::failure();
        }

        if (!vpux::VPUIP::hasDistributedOperand(copyOp)) {
            VPUIP::moveRootAllocBefore(copySubView, parentNCE);
        }

        const auto updateParentNCEOp = [parentNCE](size_t argIdx, mlir::Value value) {
            // Update result types of NCEClusterTask
            parentNCE->getResult(checked_cast<unsigned int>(argIdx)).setType(value.getType());
            // Update output buffers of NCEClusterTask
            mlir::OperandRange layerOutputs = VPUIP::getLayerOutputs(parentNCE);
            layerOutputs[argIdx].replaceAllUsesWith(value);
            layerOutputs[argIdx].setType(value.getType());
        };

        const auto inputValue = (distributedCast == nullptr) ? copyOp.getInputs()[0] : distributedCast.getInput();
        const auto outputBuffIndex = findMatchingResultIndex(inputValue, parentNCE);
        const auto origType = mlir::dyn_cast<vpux::NDTypeInterface>(parentNCE->getResult(outputBuffIndex).getType());

        // look for unique NCEClusterTaskOp users of the output buffer
        mlir::OperandRange layerOutputs = VPUIP::getLayerOutputs(parentNCE);
        llvm::SetVector<mlir::Operation*> uniqueNCEUsers;
        for (auto* user : layerOutputs[outputBuffIndex].getUsers()) {
            if (auto nceUserOp = mlir::dyn_cast_or_null<VPUIP::NCEClusterTaskOp>(user)) {
                if (nceUserOp.getOutputBuff() == layerOutputs[outputBuffIndex]) {
                    uniqueNCEUsers.insert(user);
                }
            }
        }

        if (llvm::size(uniqueNCEUsers) > 1) {
            nestedLogger.trace("Output buffer has more than one NCEClusterTaskOp user");
            return mlir::failure();
        }

        if (vpux::VPUIP::hasDistributedOperand(copyOp) &&
            VPUIP::getLayerOutputs(parentNCE)[outputBuffIndex].getDefiningOp<VPUIP::SubViewOp>()) {
            nestedLogger.trace("NCE output is already the subview of Concat");
            return mlir::failure();
        }

        auto nceClusterOutput = copySubView.getResult();
        if (vpux::VPUIP::hasDistributedOperand(copyOp)) {
            copySubView->moveBefore(parentNCE);

            // replace the copy with the subView
            if (distributedCast != nullptr) {
                rewriter.setInsertionPointAfter(copySubView);
                auto ndTypeIfValue = mlir::cast<vpux::NDTypeInterface>(copySubView.getType());
                const auto strides = ndTypeIfValue.getStrides();
                auto distributedCastType = mlir::cast<vpux::NDTypeInterface>(distributedCast->getOperand(0).getType())
                                                   .changeStrides(strides);

                nestedLogger.trace("Creating DistributedCastOp with input = {0} and output type = {1}.", copySubView,
                                   distributedCastType);

                auto newDistrCast = VPUIP::DistributedCastOp::create(rewriter, parentNCE->getLoc(), distributedCastType,
                                                                     copySubView);
                nceClusterOutput = newDistrCast.getResult();
            }
        }

        // replace the copy with the subView
        updateParentNCEOp(outputBuffIndex, nceClusterOutput);
        rewriter.replaceAllUsesWith(copyOp->getResult(0), parentNCE->getResult(outputBuffIndex));

        // update IR location of the master buffer
        rearrangeOperations(masterBuffer, copySubView, false);

        rewriter.eraseOp(copyOp);
        if (distributedCast != nullptr) {
            rewriter.eraseOp(distributedCast);
        }

        handleStrideForOtherUsers(parentNCE, outputBuffIndex, origType, rewriter, log);
        nestedLogger.trace("Successfully optimized ConcatView with SubView");
    } else if (inputType == outputType && isInputCompatible &&
               ((!vpux::VPUIP::hasDistributedOperand(copyOp)) ||
                (vpux::VPUIP::hasDistributedOperand(copyOp) && isHighDimInputStrideCopy(copyOp)))) {
        // case with no subView after output
        rewriter.replaceAllUsesWith(copyOp.getOutput(), copyOp.getInput());
        rewriter.eraseOp(copyOp);
        if (distributedCast != nullptr) {
            rewriter.eraseOp(distributedCast);
        }
        nestedLogger.trace("Successfully optimized ConcatView without SubView");
    } else {
        log.trace("Copy not optimized {0}", copyOp->getLoc());
        return mlir::failure();
    }

    nestedLogger.trace("Successfully removed sequence");
    return mlir::success();
}

//
// DDRToDDRCopy
//

class DDRToDDRCopy final : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    DDRToDDRCopy(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger log;
};

bool isDDR2DDRCopyInput(VPUIP::CopyOp copyOp) {
    // ChildOp should be a DDR2CMX copy op
    if (copyOp.getOutput().getUsers().empty()) {
        return false;
    }

    auto isDDR2CMXCopyOp = [](mlir::Operation* user) {
        if (auto copyOp = mlir::dyn_cast<VPUIP::CopyOp>(user)) {
            const auto isDDR2CMX = VPUIP::isCopyFromDDR(copyOp) && !VPUIP::isCopyToDDR(copyOp);
            return isDDR2CMX;
        }
        return false;
    };

    auto isLegalUpdateViewLikeInType = [](mlir::Operation* op, mlir::Value newInput) {
        auto iface = mlir::dyn_cast<mlir::InferTypeOpInterface>(*op);
        SmallVector<mlir::Type> newTypes;
        const auto isLegal =
                iface.inferReturnTypes(op->getContext(), op->getLoc(), mlir::ValueRange{newInput},
                                       op->getAttrDictionary(), op->getPropertiesStorage(), op->getRegions(), newTypes)
                        .succeeded();
        return isLegal;
    };

    for (auto copyOpUser : copyOp.getOutput().getUsers()) {
        // TODO: Extend for other ViewLike ops E#74293
        if (mlir::isa<VPUIP::ShapeCastOp, VPUIP::SubViewOp>(copyOpUser) &&
            mlir::isa<mlir::InferTypeOpInterface>(copyOpUser)) {
            if (!isLegalUpdateViewLikeInType(copyOpUser, copyOp.getInput())) {
                return false;
            }

            for (auto pureViewOpUser : copyOpUser->getResult(0).getUsers()) {
                if (!isDDR2CMXCopyOp(pureViewOpUser)) {
                    return false;
                }
            }
        } else if (!isDDR2CMXCopyOp(copyOpUser)) {
            return false;
        }
    }

    return true;
}

bool hasValidParallelCopyBranchWithSubView(VPUIP::CopyOp copyOp, VPUIP::CopyOp parentOp) {
    if (parentOp->hasOneUse()) {
        return false;
    }

    auto subview = copyOp.getOutputBuff().getDefiningOp<VPUIP::SubViewOp>();
    if (subview == nullptr) {
        return false;
    }

    // If a CMX to DDR copy's input is a subview of SOH's output, the CMX2DDR copy's input tensor will have a SEGMENTED
    // or OVERLAPPED distribution. But the output data of the tensor's subview may be distributed on one cluster or
    // multiple clusters.In the current compiler logic, when calculating DMA cost and unroll DMA, it is assumed that the
    // data of the Tensor with SEGMENTED or OVERLAPPED distribution is distributed on multiple clusters. Therefore, SOH
    // optimization is temporarily turned off and turned on after subsequent compiler support.E60342
    if (auto distType =
                mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(VPUIP::extractDataType(parentOp.getInput()))) {
        if (distType.getDistribution().getMode().getValue() == VPU::DistributionMode::SEGMENTED ||
            distType.getDistribution().getMode().getValue() == VPU::DistributionMode::OVERLAPPED) {
            auto subviewshape = mlir::cast<vpux::NDTypeInterface>(subview.getResult().getType()).getShape().raw();
            auto numTiles = parseIntArrayAttr<int64_t>(distType.getDistribution().getNumTiles());
            if (subviewshape.size() == 4 && subviewshape[Dims4D::Act::H.ind()] % numTiles[Dims4D::Act::H.ind()] != 0) {
                return false;
            }

            // In case of the CMX2DDR copy's input tensor has a SEGMENTED or OVERLAPPED distribution and the tile Axis
            // is H, and if the output data of the tensor's subview has tile offsets including H, then the tile result
            // may be incorrect after SOH optimization (When the offset is a non first cluster / the offset is only
            // used in a single cluster or a few clusters / the offset exists across two consecutive clusters), as
            // current compiler logic not support this case in calculating DMA cost and unroll DMA
            // TODO: Add optimization for this case, #E80157
            for (auto user : llvm::make_early_inc_range(parentOp.getResult().getUsers())) {
                if (auto subview = mlir::dyn_cast<VPUIP::SubViewOp>(*user)) {
                    auto copyOp = mlir::dyn_cast<VPUIP::CopyOp>(*subview.getResult().getUsers().begin());
                    if (vpux::VPUIP::hasDistributedOperand(copyOp)) {
                        continue;
                    }
                    auto offsetAttr = subview.getStaticOffsetsAttr();
                    const auto offsetsArray = parseIntArrayAttr<int64_t>(offsetAttr);
                    const auto tilingScheme = parseIntArrayAttr<int64_t>(distType.getDistribution().getNumTiles());
                    const auto tileAxis = vpux::VPU::getDistributedTilingAxis(tilingScheme);
                    if (copyOp && offsetsArray[tileAxis]) {
                        return false;
                    }
                }
            }
        }
    }

    // check other parallel branch if it's a valid copy branch or not
    for (auto siblingOp : parentOp.getResult().getUsers()) {
        // Considering padding/slice case: distributed copy -> subview -> copy

        if (auto siblingSubview = mlir::dyn_cast<VPUIP::SubViewOp>(*siblingOp)) {
            if (!siblingSubview.getResult().hasOneUse()) {
                return false;
            }

            auto childOp = siblingSubview.getResult().getUsers().begin();
            auto childCopy = mlir::dyn_cast<VPUIP::CopyOp>(*childOp);
            // If childCopy is nullptr or its output buffer is not defined by a SubViewOp, return false.
            if (!childCopy || vpux::VPUIP::hasDistributedOperand(childCopy) ||
                !childCopy.getOutputBuff().getDefiningOp<VPUIP::SubViewOp>()) {
                return false;
            }

        } else if (auto siblingCopy = mlir::dyn_cast<VPUIP::CopyOp>(*siblingOp)) {
            if (vpux::VPUIP::hasDistributedOperand(siblingCopy)) {
                return false;
            }
            // If siblingCopy is not the same as copyOp and its output buffer is not defined by a SubViewOp, return
            // false.
            if (siblingCopy != copyOp && !siblingCopy.getOutputBuff().getDefiningOp<VPUIP::SubViewOp>()) {
                return false;
            }

        } else {
            return false;
        }
    }
    // check all branches and okay
    return true;
}

// For the case: parent of copyOp only have one output branch
// Parallel case should be processed by isParallelDDR2DDROfOutput()
// for clear logic
bool isDDR2DDROutput(VPUIP::CopyOp copyOp) {
    // ParentOp should be a distributed copy op
    // ChildOp should be a concat
    auto parentOp = copyOp->getOperand(0).getDefiningOp<VPUIP::CopyOp>();
    if (parentOp == nullptr || !vpux::VPUIP::hasDistributedOperand(parentOp)) {
        return false;
    }
    if (copyOp.getOutput().getUsers().empty()) {
        return false;
    }
    for (auto user : copyOp.getOutput().getUsers()) {
        if (!mlir::isa<VPUIP::ConcatViewOp>(*user)) {
            return false;
        }
    }

    return parentOp->hasOneUse();
}

bool isParallelDDR2DDROutput(VPUIP::CopyOp copyOp) {
    // ParentOp should be a distributed copy
    // ChildOp should be a concat
    auto parentOp = copyOp->getOperand(0).getDefiningOp<VPUIP::CopyOp>();
    if (parentOp == nullptr || !vpux::VPUIP::hasDistributedOperand(parentOp)) {
        return false;
    }

    if (copyOp.getOutput().getUsers().empty()) {
        return false;
    }
    for (auto user : copyOp.getOutput().getUsers()) {
        if (!mlir::isa<VPUIP::ConcatViewOp>(*user)) {
            return false;
        }
    }

    /*
     Optimize the parallel DDR2DDR copies as CMX2DDR copies:
                 DistributedCopy(CMX2DDR)
                      /        \
            Copy(DDR2DDR)   (SubViews ->) Copy(DDR2DDR)
            /        \                 /       \
        SubView              |               SubView
                             |
                          Concat
    */
    return hasValidParallelCopyBranchWithSubView(copyOp, parentOp);
}

bool isStridedCopy(VPUIP::CopyOp copyOp) {
    // Here we check two options at the same time:
    // 1. Copy op is not strided, in the sense that step for copying dimension is 1
    // 2. Copy can handle full plane without offsets

    const auto outType = mlir::cast<vpux::NDTypeInterface>(copyOp.getOutputBuff().getType());
    const auto order = outType.getDimsOrder();
    const auto memStrides = StrideReqs::compact(order.numDims()).calcStrides(order, outType);
    auto compactStrides = order.toLogicalOrder(memStrides);

    auto actStrides = outType.getStrides();
    VPUX_THROW_UNLESS(compactStrides.size() == actStrides.size(),
                      "Compact ({0}) and actual ({1}) strides size mismatch", compactStrides.size(), actStrides.size());

    for (size_t i = 1; i < compactStrides.size(); i++) {
        if (compactStrides[Dim(i)] != actStrides[Dim(i)]) {
            return true;
        }
    }

    return false;
}

bool isDDR2DDRConcatInput(VPUIP::CopyOp copyOp) {
    // ParentOp should be a concatView op
    // ChildOp should be a concatView too
    auto parentConcatOp = copyOp.getInput().getDefiningOp<VPUIP::ConcatViewOp>();
    if (parentConcatOp == nullptr) {
        return false;
    }
    if (!copyOp.getOutput().hasOneUse()) {
        return false;
    }

    auto childConcatOp = mlir::dyn_cast<VPUIP::ConcatViewOp>(*copyOp.getOutput().getUsers().begin());
    if (childConcatOp == nullptr) {
        return false;
    }

    // Exclude strided dma case
    size_t constCopyCnt = 0;
    auto predicteChildConcatInput = [&](mlir::Value op) {
        auto copy = op.getDefiningOp<VPUIP::CopyOp>();
        if (copy == nullptr || isStridedCopy(copy) || vpux::VPUIP::hasDistributedOperand(copy)) {
            return false;
        }

        auto concat = copy.getInput().getDefiningOp<VPUIP::ConcatViewOp>();
        if (concat == nullptr) {
            auto subView = copy.getInput().getDefiningOp<VPUIP::SubViewOp>();
            if (subView == nullptr) {
                auto parentCopyInputConst = VPUIP::getRootConst(copy.getInput());
                if (parentCopyInputConst) {
                    constCopyCnt++;
                    return true;
                }
                return false;
            } else if (!subView.getResult().hasOneUse()) {
                return false;
            }
            concat = subView.getSource().getDefiningOp<VPUIP::ConcatViewOp>();
        }

        return concat == parentConcatOp;
    };

    /*
     E.g., Optimize the left DDR2DDR copy in below case:
     case 1:
                      ConcatView
                      /         \
             Copy(DDR2DDR)      SubView
                     \            \
                      \        Copy(DDR2DDR)
                       \        /
                           |
                           |
                       ConcatView
    case 2:
                ConcatView
                    |
             Copy(DDR2DDR)      const.Declare
                     \            |
                      \        Copy(DDR2DDR)
                       \        /
                           |
                           |
                       ConcatView
    */
    if (!llvm::all_of(childConcatOp.getInputs(), predicteChildConcatInput)) {
        return false;
    }

    const auto childConcatInputsNum = childConcatOp.getInputs().size();

    const auto parentConcatUsers = parentConcatOp.getOutput().getUsers();
    const auto parentConcatUsersNum = std::distance(parentConcatUsers.begin(), parentConcatUsers.end());

    return (childConcatInputsNum - constCopyCnt) == static_cast<size_t>(parentConcatUsersNum);
}

mlir::LogicalResult removeDDR2DDRCopyInput(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter, Logger log) {
    rewriter.replaceAllUsesWith(copyOp.getOutput(), copyOp.getInput());

    // Update ViewLike Op Output Type
    SmallVector<mlir::Operation*> viewLikeOps;
    for (auto copyOpUser : copyOp.getInput().getUsers()) {
        if (mlir::isa<VPUIP::ShapeCastOp, VPUIP::SubViewOp>(copyOpUser)) {
            viewLikeOps.push_back(copyOpUser);
        }
    }

    for (auto viewLikeOp : viewLikeOps) {
        vpux::inferReturnTypes(viewLikeOp, vpux::InferShapedTypeMode::ALL);
    }

    log.trace("Successfully removed DDRToDDR input copy {0} at {1}", copyOp->getName(), copyOp->getLoc());
    rewriter.eraseOp(copyOp);
    return mlir::success();
}

mlir::LogicalResult removeDDR2DDROutput(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter, Logger log) {
    // CMX Concat case with subView, update the buffers used
    if (auto subViewOp = copyOp.getOutputBuff().getDefiningOp<VPUIP::SubViewOp>()) {
        // case with subView - retrieve operations to be re-linked
        auto masterBuffer = VPUIP::getRootAlloc<mlir::memref::AllocOp>(subViewOp->getOperand(0));
        if (masterBuffer == nullptr) {
            log.trace("Cannot match because source isn't master buffer");
            return mlir::failure();
        }
        auto parentOp = copyOp.getInput().getDefiningOp();

        // replace the copy with VPUIP subView
        rewriter.setInsertionPoint(parentOp);
        auto newSubViewOp = VPUIP::SubViewOp::create(rewriter, subViewOp->getLoc(), subViewOp.getSource(),
                                                     subViewOp.getStaticOffsetsAttr(), subViewOp.getStaticSizesAttr(),
                                                     subViewOp.getStaticStridesAttr());
        rewriter.replaceAllUsesWith(VPUIP::getLayerOutputs(parentOp)[0], newSubViewOp->getResult(0));
        parentOp->getResult(0).setType(newSubViewOp->getResult(0).getType());

        // update IR location of the master buffer
        rearrangeOperations(masterBuffer, newSubViewOp, false);
    } else {
        auto parentOp = copyOp.getInput().getDefiningOp();
        VPUX_THROW_WHEN(!vpux::VPUIP::hasDistributedOperand(parentOp), "Expected a distributed op.");
        auto allocOp = VPUIP::getRootAlloc<mlir::memref::AllocOp>(VPUIP::getLayerOutputs(parentOp)[0]);
        if (allocOp == nullptr) {
            log.trace("Cannot match because source isn't master buffer");
            return mlir::failure();
        }

        for (auto user : copyOp.getOutput().getUsers()) {
            auto concatOp = mlir::dyn_cast<VPUIP::ConcatViewOp>(user);
            concatOp.getOutputBuff().replaceAllUsesWith(allocOp->getResult(0));
        }
    }

    rewriter.replaceAllUsesWith(copyOp.getOutput(), copyOp.getInput());
    log.trace("Successfully removed DDRToDDR output copy {0} at {1}", copyOp->getName(), copyOp->getLoc());
    rewriter.eraseOp(copyOp);
    return mlir::success();
}

mlir::LogicalResult removeParallelDDR2DDROutput(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter, Logger log) {
    auto parentOp = copyOp->getOperand(0).getDefiningOp();

    for (auto user : llvm::make_early_inc_range(parentOp->getResult(0).getUsers())) {
        if (auto copyOp = mlir::dyn_cast<VPUIP::CopyOp>(*user)) {
            auto subview = copyOp.getOutputBuff().getDefiningOp<VPUIP::SubViewOp>();

            rewriter.setInsertionPointAfter(subview);
            auto newCopyInCluster =
                    VPUIP::CopyOp::create(rewriter, parentOp->getLoc(), parentOp->getOperand(0), subview.getResult());

            rewriter.replaceAllUsesWith(copyOp.getOutput(), newCopyInCluster->getResult(0));

            log.trace("Successfully removed Parallel DDRToDDR output copy {0} at {1}", copyOp->getName(),
                      copyOp->getLoc());
            rewriter.eraseOp(copyOp);
        }
    }

    for (auto user : llvm::make_early_inc_range(parentOp->getResult(0).getUsers())) {
        if (auto subview = mlir::dyn_cast<VPUIP::SubViewOp>(*user)) {
            auto copyOp = mlir::dyn_cast<VPUIP::CopyOp>(*subview.getResult().getUsers().begin());
            if (copyOp == nullptr) {
                log.trace("CopyOp is null");
                continue;
            }
            auto outputSubview = copyOp.getOutputBuff().getDefiningOp<VPUIP::SubViewOp>();
            if (outputSubview == nullptr) {
                log.trace("Output subview is null");
                continue;
            }

            rewriter.setInsertionPointAfter(copyOp);
            // New a new subview for copy output
            auto newSubView = VPUIP::SubViewOp::create(rewriter, subview->getLoc(), parentOp->getOperand(0),
                                                       subview.getStaticOffsetsAttr(), subview.getStaticSizesAttr(),
                                                       subview.getStaticStridesAttr());

            auto newCopyInCluster = VPUIP::CopyOp::create(rewriter, parentOp->getLoc(), newSubView.getResult(),
                                                          outputSubview.getResult());

            rewriter.replaceAllUsesWith(copyOp.getOutput(), newCopyInCluster->getResult(0));
            log.trace("Successfully removed Parallel DDRToDDR output copy (with input subview) {0} at {1}",
                      copyOp->getName(), copyOp->getLoc());
            rewriter.eraseOp(copyOp);
            rewriter.eraseOp(subview);
        }
    }

    if (parentOp->use_empty()) {
        rewriter.eraseOp(parentOp);
    }
    return mlir::success();
}

static inline bool checkOpsSupportInferType(mlir::Operation* startOp, mlir::Operation* endOp, Logger log) {
    auto currentOp = startOp;

    while (currentOp != endOp) {
        if (!mlir::isa<mlir::InferTypeOpInterface, mlir::memref::AllocOp>(currentOp)) {
            log.trace("Unexpected op {0} at {1}", currentOp->getName(), currentOp->getLoc());
            return false;
        }
        currentOp = currentOp->getNextNode();
    }
    return true;
}

static inline void inferOpsTypeBetween(mlir::Operation* startOp, mlir::Operation* endOp) {
    auto currentOp = startOp;

    while (currentOp != endOp) {
        // In case the currentOp doesn't support mlir::InferTypeOpInterface,
        // then will setType based on the SubViewOp of this CopyOp,
        // no adapt to set the inner type as only the strides changed.

        // Only AllocOp and CopyOp will call this if func after checkOpsSupportInferType func
        // no need to infer AllocOp's type
        if (!mlir::isa<mlir::InferTypeOpInterface>(currentOp)) {
            auto distributedCopyOp = mlir::dyn_cast<VPUIP::CopyOp>(currentOp);
            if (distributedCopyOp != nullptr && vpux::VPUIP::hasDistributedOperand(distributedCopyOp)) {
                for (auto result : currentOp->getResults() | indexed) {
                    result.value().setType(distributedCopyOp.getOutputBuff().getType());
                }
                currentOp = currentOp->getNextNode();
            } else if (mlir::isa<mlir::memref::AllocOp>(currentOp)) {
                currentOp = currentOp->getNextNode();
                continue;
            } else {
                VPUX_THROW("Unexpected op type '{0}' at '{1}'", currentOp->getName(), currentOp->getLoc());
            }
        } else {
            vpux::inferReturnTypes(currentOp, vpux::InferShapedTypeMode::ALL);
            currentOp = currentOp->getNextNode();
        }
    }
}

mlir::LogicalResult removeDDR2DDRConcatInput(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter, Logger log) {
    auto parentConcatOp = copyOp.getInput().getDefiningOp<VPUIP::ConcatViewOp>();
    auto parentMemAlloc = VPUIP::getRootAlloc<mlir::memref::AllocOp>(parentConcatOp.getOutputBuff());
    if (parentMemAlloc == nullptr) {
        log.trace("Cannot match because parentConcatOp output isn't master buffer");
        return mlir::failure();
    }

    auto childConcatOp = mlir::dyn_cast<VPUIP::ConcatViewOp>(*copyOp.getOutput().getUsers().begin());
    auto childMemAlloc = VPUIP::getRootAlloc<mlir::memref::AllocOp>(childConcatOp.getOutputBuff());
    if (childMemAlloc == nullptr) {
        log.trace("Cannot match because childConcatOp output isn't master buffer");
        return mlir::failure();
    }

    auto childMemSize = vpux::getTotalSize(childMemAlloc->getResult(0));
    auto parentMemSize = vpux::getTotalSize(parentMemAlloc->getResult(0));
    if (childMemSize <= parentMemSize) {
        log.error("There is no redundant Copy operation since the child size ({0}) <= parent size ({1})", childMemSize,
                  parentMemSize);
        return mlir::failure();
    }

    if (!checkOpsSupportInferType(parentMemAlloc, childConcatOp, log)) {
        log.trace("Cannot match because some Ops doesn't support InferTypeOpInterface");
        return mlir::failure();
    }

    log.trace("Successfully removed DDRToDDR output copy {0} at {1} for Concat", copyOp->getName(), copyOp->getLoc());
    auto childCopySubview = copyOp.getOutputBuff().getDefiningOp<VPUIP::SubViewOp>();

    auto newSubViewOp =
            VPUIP::SubViewOp::create(rewriter, parentMemAlloc->getLoc(), childCopySubview.getSource(),
                                     childCopySubview.getStaticOffsetsAttr(), childCopySubview.getStaticSizesAttr());

    // update IR location of the master buffer
    if (parentMemAlloc->isBeforeInBlock(newSubViewOp)) {
        VPUIP::moveRootAllocBefore(newSubViewOp, parentMemAlloc);
    }
    // update IR location of the master buffer
    if (newSubViewOp->isBeforeInBlock(childMemAlloc)) {
        VPUIP::moveRootAllocBefore(childMemAlloc, newSubViewOp);
    }

    rewriter.replaceAllUsesWith(parentMemAlloc->getResult(0), newSubViewOp.getResult());
    rewriter.eraseOp(parentMemAlloc);
    // Re-Infer the Type of the Ops
    inferOpsTypeBetween(newSubViewOp, childConcatOp);

    rewriter.replaceAllUsesWith(copyOp.getOutput(), copyOp.getInput());
    rewriter.eraseOp(copyOp);
    return mlir::success();
}

mlir::LogicalResult DDRToDDRCopy::matchAndRewrite(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter) const {
    if (vpux::VPUIP::hasDistributedOperand(copyOp)) {
        return mlir::failure();
    }
    /*
     Remove redundant DDR2DDR Copy of the NCECluster's input:
DistributedCopy                    ...        SubView
   (CMX2DDR)        SubView             \         /
          \         /              DistributedCopy(CMX2DDR)
          Copy(DDR2DDR)        =>            |
               |                           Concat
            Concat

     Remove redundant DDR2DDR Copy of the NCECluster's output:
          Copy(DDR2DDR)                                PureViewOp(Optional)
                |                                             |
        PureViewOp(Optional: ShapeCast, SubView)       DistributedCopy
                |                                         (DDR2CMX)
        DistributedCopy              =>                    |
            (DDR2CMX)                                  DistributedNCE
                |                                             |
        DistributedNCE
                |

     Optimize the parallel DDR2DDR copies as CMX2DDR copies:
                DistributedCopy(CMX2DDR)
                      /        \
            Copy(DDR2DDR)       Copy(DDR2DDR)       =>
            /        \          /       \
        SubView           |            SubView
                          |
                        Concat

                         ...
                     /          \
DistributedCopy(CMX2DDR)   DistributedCopy(CMX2DDR)
            /        \          /       \
        SubView           |            SubView
                          |
                        Concat
     */
    log.trace("DDRToDDRCopy: Copy at {0}", copyOp->getLoc());
    auto nestedLogger = log.nest();
    if (!VPUIP::isCopyFromDDR(copyOp) || !VPUIP::isCopyToDDR(copyOp)) {
        nestedLogger.trace("Cannot match because isn't DDR->DDR copy");
        return mlir::failure();
    }

    if (isDDR2DDRCopyInput(copyOp)) {
        return removeDDR2DDRCopyInput(copyOp, rewriter, nestedLogger);
    } else if (isDDR2DDROutput(copyOp)) {
        return removeDDR2DDROutput(copyOp, rewriter, nestedLogger);
    } else if (isParallelDDR2DDROutput(copyOp)) {
        return removeParallelDDR2DDROutput(copyOp, rewriter, nestedLogger);
    } else if (isDDR2DDRConcatInput(copyOp)) {
        return removeDDR2DDRConcatInput(copyOp, rewriter, nestedLogger);
    }
    std::string possibleReason;
    if (copyOp.getInput().getDefiningOp<Const::DeclareOp>()) {
        possibleReason = " Copy from Constant isn't optimizable";
    }
    nestedLogger.trace("Unsupported pattern.{0}", possibleReason);
    return mlir::failure();
}

//
// ConcatViewWithCopy
//

class ConcatViewWithCopy : public mlir::OpRewritePattern<VPUIP::ConcatViewOp> {
public:
    ConcatViewWithCopy(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::ConcatViewOp>(ctx, benefit), log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::ConcatViewOp origOp, mlir::PatternRewriter& rewriter) const final;

protected:
    Logger log;

private:
    bool hasDuplicatedCopyOutput(VPUIP::ConcatViewOp origOp) const;
};

mlir::FailureOr<VPU::DistributionInfoAttr> deducePermuteCastInputDistributionInfoAttr(
        VPUIP::PermuteCastOp permuteCast, VPUIP::DistributedBufferType outputDistributedType) {
    auto perm = permuteCast.getMemPerm();
    auto inversePerm = mlir::inversePermutation(perm);

    auto inPermuteType = mlir::cast<vpux::NDTypeInterface>(permuteCast->getOperand(0).getType());
    auto outPermuteType = mlir::cast<vpux::NDTypeInterface>(permuteCast->getResult(0).getType());

    return VPU::applyPermutationOnDistributionInfoAttr(outputDistributedType, inversePerm,
                                                       outPermuteType.getDimsOrder(), inPermuteType.getDimsOrder(),
                                                       outPermuteType.getShape(), inPermuteType.getShape());
}

mlir::FailureOr<mlir::Type> getPermuteCastInputBufferType(mlir::Value buffer, VPUIP::PermuteCastOp permuteCastOp,
                                                          Logger log) {
    const auto bufferType = buffer.getType();
    return llvm::TypeSwitch<mlir::Type, mlir::FailureOr<mlir::Type>>(bufferType)
            .Case<mlir::MemRefType>([&](mlir::Type) -> mlir::FailureOr<mlir::Type> {
                log.trace("Adapting memref type");
                if (VPUIP::getRootAlloc<mlir::memref::AllocOp>(buffer) == nullptr) {
                    log.trace("Cannot match because buffer isn't master buffer");
                    return mlir::FailureOr<mlir::Type>(mlir::failure());
                }

                const auto permuteCastInputType =
                        mlir::cast<vpux::NDTypeInterface>(permuteCastOp.getSource().getType());
                const auto permuteCastInputOrder = permuteCastInputType.getDimsOrder();
                const auto permuteCastInputShape = permuteCastInputType.getShape();
                const auto outputType = mlir::cast<vpux::NDTypeInterface>(buffer.getType());
                return mlir::Type(outputType.changeDimsOrder(permuteCastInputOrder).changeShape(permuteCastInputShape));
            })
            .Case<VPUIP::DistributedBufferType>([&](mlir::Type) -> mlir::FailureOr<mlir::Type> {
                log.trace("Adapting DistributedBufferType");
                if (VPUIP::getRootAlloc<VPURT::AllocDistributed>(buffer) == nullptr) {
                    log.trace("Cannot match because buffer isn't master buffer");
                    return mlir::FailureOr<mlir::Type>(mlir::failure());
                }

                const auto getNewDistributedType = [&](VPUIP::DistributedBufferType origType, ShapeRef newShape,
                                                       DimsOrder newOrder) -> VPUIP::DistributedBufferType {
                    const auto ctx = permuteCastOp->getContext();
                    const auto newDistribution =
                            deducePermuteCastInputDistributionInfoAttr(permuteCastOp, origType).value();
                    const auto newOrderMap = mlir::AffineMapAttr::get(newOrder.toAffineMap(ctx));
                    return VPUIP::DistributedBufferType::get(ctx, newShape.raw(), origType.getElementType(),
                                                             newOrderMap, origType.getMemSpace(), newDistribution);
                };

                const auto origDistributedBufferType = mlir::cast<VPUIP::DistributedBufferType>(bufferType);
                const auto permuteCastInputType =
                        mlir::cast<vpux::NDTypeInterface>(permuteCastOp.getSource().getType());
                const auto permuteCastInputShape = permuteCastInputType.getShape();
                const auto permuteCastInputOrder = permuteCastInputType.getDimsOrder();
                const auto newBufferType =
                        getNewDistributedType(origDistributedBufferType, permuteCastInputShape, permuteCastInputOrder);
                return mlir::Type(newBufferType);
            })
            .Default([&](mlir::Type) -> mlir::FailureOr<mlir::Type> {
                log.trace("Unknown buffer type {0}", bufferType);
                return mlir::FailureOr<mlir::Type>(mlir::failure());
            });
}

bool hasLayerOutputUser(mlir::Value rootBuffer, mlir::Operation* ignoredUser) {
    SmallVector<mlir::Value> pendingValues{rootBuffer};
    llvm::DenseSet<mlir::Value> visitedValues;

    while (!pendingValues.empty()) {
        const auto value = pendingValues.pop_back_val();
        if (!visitedValues.insert(value).second) {
            continue;
        }

        for (auto* user : value.getUsers()) {
            if (user == ignoredUser) {
                continue;
            }

            if (auto layerOp = mlir::dyn_cast<VPUIP::LayerOpInterface>(user)) {
                if (llvm::is_contained(layerOp.getOutputs(), value) || llvm::is_contained(layerOp.getInputs(), value)) {
                    return true;
                }
                continue;
            }

            if (mlir::isa<mlir::ViewLikeOpInterface>(user)) {
                llvm::append_range(pendingValues, user->getResults());
                continue;
            }

            // Non-view users, such as func.return, retain the original buffer type.
            return true;
        }
    }

    return false;
}

/*
  Copy (DDR -> DDR)  ...  Copy (DDR -> DDR)
                \               /
                Concat View (DDR)             =>           Copy (DDR -> CMX) ... Copy (DDR -> CMX)
                        |                                           \               /
                  [PermuteCast]                                     Concat View (CMX)
                        |                                                   |
                Copy (DDR -> CMX)                                     [PermuteCast]
*/

/*
 Copy (DDR -> DDR)  ...  Copy (DDR -> DDR)
                \               /
                Concat View (DDR)             =>  Cluster Copy (DDR -> CMX) ... Cluster Copy (DDR -> CMX)
                        |                                           \               /
                  [PermuteCast]                                     Concat View (CMX)
                        |                                                   |
              Cluster Copy (DDR -> CMX)                             [PermuteCast]
*/

bool hasLegalCopyUser(VPUIP::ConcatViewOp sourceOp, vpux::Logger log) {
    auto copyOp = mlir::dyn_cast<VPUIP::CopyOp>(*sourceOp->getUsers().begin());
    VPUIP::PermuteCastOp maybePermuteCast = nullptr;
    if (copyOp == nullptr) {
        maybePermuteCast = mlir::dyn_cast<VPUIP::PermuteCastOp>(*sourceOp->getUsers().begin());
        if (maybePermuteCast == nullptr || !maybePermuteCast->hasOneUse()) {
            return false;
        }

        copyOp = mlir::dyn_cast<VPUIP::CopyOp>(*maybePermuteCast->getUsers().begin());
    }
    if (copyOp == nullptr || !vpux::VPUIP::hasDistributedOperand(copyOp)) {
        return copyOp != nullptr && VPUIP::isCopyFromDDR(copyOp) && !VPUIP::isCopyToDDR(copyOp) &&
               !VPUIP::isCopyWithStaticStrides(copyOp);
    }
    VPUX_THROW_UNLESS(vpux::VPUIP::hasDistributedOperand(copyOp), "The VPUIP.CopyOp must be distributed");
    if (isStridedCopy(copyOp)) {
        return false;
    }

    // Get the concat dims
    const auto inputType = mlir::cast<vpux::NDTypeInterface>(sourceOp.getInputs()[0].getType());
    const auto outputType = mlir::cast<vpux::NDTypeInterface>(sourceOp.getOutput().getType());
    const auto inShape = inputType.getShape();
    const auto outShape = outputType.getShape();
    VPUX_THROW_UNLESS(inShape.size() == outShape.size(), "Input shape size {0} is not equal to output shape size {1}",
                      inShape.size(), outShape.size());
    SmallVector<Dim> concatDims;
    for (auto idx : irange(inShape.size())) {
        if (inShape[Dim(idx)] != outShape[Dim(idx)]) {
            concatDims.push_back(Dim(idx));
        }
    }
    VPUX_THROW_WHEN(concatDims.empty(), "ConcatView inShape '{0}' same with the outShape '{1}'", inputType.getShape(),
                    outputType.getShape());

    const auto distributedType =
            mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(VPUIP::extractDataType(copyOp.getOutputBuff()));
    if (distributedType == nullptr) {
        log.trace("Cannot get distributedType");
        return false;
    }

    auto distribution = distributedType.getDistribution();
    if (maybePermuteCast != nullptr) {
        const auto result = deducePermuteCastInputDistributionInfoAttr(maybePermuteCast, distributedType);
        if (mlir::failed(result)) {
            return false;
        }

        distribution = result.value();
    }

    // For Overlapped mode, use compute_shape and compute_offset to unroll the DMA copy in unroll cluster copy
    // Then we will lost the stride info of the input. It will cause result incorrect
    //     DistrCopy (1x16x8x8)      DistrCopy(1x16x8x8)
    //                      \           /
    //                    Concat(1x32x8x8) (shape[1,32,5,8][1,32,5,8], offset[0,0,0,0][0,0,3,0])
    // TODO: E#78122 remove the checking after the jira fixed
    if (distribution.getMode().getValue() == VPU::DistributionMode::OVERLAPPED) {
        return false;
    }
    if (distribution.getNumTiles() != nullptr) {
        const auto tilingScheme = parseIntArrayAttr<int64_t>(distribution.getNumTiles());
        const auto tileAxis = vpux::VPU::getDistributedTilingAxis(tilingScheme);
        auto outputLayout = outputType.getDimsOrder();
        auto tileAxisIndex = outputLayout.dimPos(Dim(tileAxis));
        auto isOutmostDimension = [&]() {
            for (auto i : concatDims) {
                if (tileAxisIndex > outputLayout.dimPos(i)) {
                    return false;
                }
            }
            return true;
        };
        if (llvm::find(concatDims, Dim(tileAxis)) != concatDims.end() ||
            (outShape[Dim(tileAxis)] % tilingScheme[tileAxis] != 0 && !isOutmostDimension())) {
            // If the output buffer on tile dim can not be divided evenly on each tile, the buffer will be discontinous
            // after concat, so need to avoid such tranform.
            // E.g.:
            // VPUIP.SubView %source [0, 0, 0, 0] [1, 512, 35, 36] ->SEGMENTED with numTiles = [1, 1, 4, 1]
            // VPUIP.SubView %source [0, 128, 0, 0] [1, 512, 35, 36] -> SEGMENTED with numTiles = [1, 1, 4, 1]
            // The distribution in memory for this example would be:
            //             Cluster 0        Cluster 1        Cluster 2        Cluster 3
            // offset0  x_______________________________________________________________
            //          |  9 lines of   |  9 lines of   |  9 lines of   |  8 lines of   |
            //          | actual data   | actual data   | actual data   | actual data   |
            //          |               |               |               |---------------|
            // offset1  x---------------|---------------|---------------|---------------|
            //          |  9 lines of   |  9 lines of   |  9 lines of   |  8 lines of   |
            //          | actual data   | actual data   | actual data   | actual data   |
            //          |_______________|_______________|_______________|_______________|
            // Unexpected concat on cluster3
            //
            // Particularly case be accept concats if the concat dim is more inner compared to the clustering dim
            // E.g.:
            // VPUIP.SubView %source [0, 0, 0, 0] [1, 35, 36, 512] ->SEGMENTED with numTiles = [1, 4, 1, 1]
            // VPUIP.SubView %source [0, 0, 0, 128] [1, 35, 36, 512] -> SEGMENTED with numTiles = [1, 4, 1, 1]
            // The distribution in memory for this example would be((data arranged on vertical axis)):
            //             Cluster 0        Cluster 1        Cluster 2        Cluster 3
            // offset0  x_______________________________________________________________
            //          |  9 lines of   |  9 lines of   |  9 lines of   |  8 lines of   |
            //          | actual data   | actual data   | actual data   | actual data   |
            //          |               |               |               |---------------|
            // offset1  x---------------|---------------|---------------|---------------|
            //          |  9 lines of   |  9 lines of   |  9 lines of   |  8 lines of   |
            //          | actual data   | actual data   | actual data   | actual data   |
            //          |_______________|_______________|_______________|_______________|
            //  the data in the last cluster is indeed contiguous
            return false;
        }
    }

    return VPUIP::isCopyFromDDR(copyOp) && !VPUIP::isCopyToDDR(copyOp);
}

bool hasDuplicatedCopyOutput(VPUIP::ConcatViewOp origOp) {
    if (origOp.use_empty()) {
        return false;
    }
    auto isSameCopyType = [](mlir::Operation* preOp, mlir::Operation* nextOp) {
        auto preCopyOp = mlir::dyn_cast<VPUIP::CopyOp>(preOp);
        auto nextCopyOp = mlir::dyn_cast<VPUIP::CopyOp>(nextOp);
        if (preCopyOp == nullptr || nextCopyOp == nullptr) {
            return false;
        }
        auto preOutType = mlir::dyn_cast<vpux::NDTypeInterface>(preCopyOp.getOutput().getType());
        auto nextOutType = mlir::dyn_cast<vpux::NDTypeInterface>(nextCopyOp.getOutput().getType());
        return preOutType == nextOutType;
    };

    auto firstUser = *origOp.getOutput().getUsers().begin();
    return llvm::all_of(origOp.getOutput().getUsers(), [&](auto user) {
        return isSameCopyType(firstUser, user);
    });
}

VPUIP::CopyOp getUniqueDistributedInputCopy(VPUIP::ConcatViewOp origOp) {
    VPUIP::CopyOp uniqueDistributedInputCopy = nullptr;
    for (auto input : origOp.getInputs()) {
        auto op = mlir::dyn_cast_or_null<VPUIP::CopyOp>(input.getDefiningOp());
        if (op == nullptr || !op.getResult().hasOneUse()) {
            return nullptr;
        }

        if (vpux::VPUIP::hasDistributedOperand(op)) {
            if (uniqueDistributedInputCopy != nullptr) {
                return nullptr;
            }

            uniqueDistributedInputCopy = op;
        }
    }

    return uniqueDistributedInputCopy;
}

/*
  Check pattern:
  Copy (DDR/CMX2DDR)  ...  Copy (DDR2DDR)
            \               /
             Concat View (DDR)
                  |
             [PermuteCast]
                  |
             Copy(DDR2CMX)
*/
bool isLegalConcatViewPattern(VPUIP::ConcatViewOp origOp, vpux::Logger nestedLogger) {
    if (!origOp.getOutput().hasOneUse() && !hasDuplicatedCopyOutput(origOp)) {
        nestedLogger.trace("Cannot find user copy op at '{0}'", origOp);
        return false;
    }

    auto numOfDistributedInputCopy = 0;
    for (auto input : origOp.getInputs()) {
        auto op = mlir::dyn_cast_or_null<VPUIP::CopyOp>(input.getDefiningOp());
        if (op == nullptr || !op.getResult().hasOneUse()) {
            return false;
        }

        bool isLegalInputCopy =
                VPUIP::isCopyToDDR(op) && (VPUIP::isCopyFromDDR(op) || vpux::VPUIP::hasDistributedOperand(op));
        if (!isLegalInputCopy) {
            return false;
        }

        if (vpux::VPUIP::hasDistributedOperand(op)) {
            numOfDistributedInputCopy++;
        }
    }

    if (numOfDistributedInputCopy > 1) {
        nestedLogger.trace("Cannot match because more than one input copy is distributed");
        return false;
    }

    return hasLegalCopyUser(origOp, nestedLogger);
}

mlir::LogicalResult ConcatViewWithCopy::matchAndRewrite(VPUIP::ConcatViewOp origOp,
                                                        mlir::PatternRewriter& rewriter) const {
    log.trace("ConcatViewWithCopy: got VPUIP.ConcatViewOp at {0}", origOp.getLoc());
    auto nestedLogger = log.nest();
    if (!isLegalConcatViewPattern(origOp, nestedLogger)) {
        nestedLogger.trace("Cannot fuse this ConcatView Op {0}", origOp.getLoc());
        return mlir::failure();
    }

    mlir::Operation* firstCopyOp;
    auto* childOp = getFirstUser(origOp.getResult());
    auto permuteCastOp = mlir::dyn_cast<VPUIP::PermuteCastOp>(childOp);
    if (permuteCastOp != nullptr) {
        firstCopyOp = getFirstUser(permuteCastOp.getResult());
    } else {
        firstCopyOp = childOp;
    }
    VPUX_THROW_WHEN(firstCopyOp == nullptr, "Cannot get the first user Op");

    log.trace("Got ConcatView Op at '{0}'", origOp.getLoc());

    SmallVector<mlir::Value> concatInputs;
    auto outBuffer = mlir::dyn_cast<VPUIP::CopyOp>(firstCopyOp).getOutputBuff();

    const auto concatOutputSize = vpux::getTotalSize(outBuffer);
    constexpr Byte concatOutputSizeThreshold = Byte(32_KB);
    auto distributedInputCopy = getUniqueDistributedInputCopy(origOp);
    if (distributedInputCopy != nullptr && concatOutputSize < concatOutputSizeThreshold) {
        // Track E#233388. Regressions caused by bad DMA scheduling
        return mlir::failure();
    }

    // Record original buffer type before adapting it to the PermuteCast input.
    auto origBufferType = outBuffer.getType();
    auto origOutBuffer = outBuffer;
    bool replaceOriginalBuffer = false;

    // update buffer type if there is PermuteCastOp after ConcatViewOp
    if (permuteCastOp != nullptr) {
        const auto adaptedBufferType = getPermuteCastInputBufferType(outBuffer, permuteCastOp, log);
        if (mlir::failed(adaptedBufferType)) {
            log.nest().trace("Failed to adapt buffer type to PermuteCast input at '{0}'", origOp.getLoc());
            return mlir::failure();
        }

        const auto rootBuffer = VPUIP::getRootBuffer(outBuffer);
        if (hasLayerOutputUser(rootBuffer, firstCopyOp)) {
            // Keep the original allocation type for its layer user and use dedicated allocation for the adapted layout
            auto* rootBufferDefiningOp = rootBuffer.getDefiningOp();
            VPUX_THROW_WHEN(rootBufferDefiningOp == nullptr, "Cannot get defining op for {0}", rootBuffer);
            rewriter.setInsertionPoint(rootBufferDefiningOp);
            auto* adaptedBufferDefiningOp = rewriter.clone(*rootBufferDefiningOp);
            outBuffer = adaptedBufferDefiningOp->getResult(0);
            outBuffer.setType(adaptedBufferType.value());
            replaceOriginalBuffer = true;
        }

        if (!replaceOriginalBuffer) {
            outBuffer.setType(adaptedBufferType.value());
        }
    }

    auto outBufferDefiningOp = outBuffer.getDefiningOp();
    VPUX_THROW_WHEN(outBufferDefiningOp == nullptr, "Cannot get defining op for {0}", outBuffer);
    rewriter.setInsertionPointAfter(outBufferDefiningOp);
    for (auto input : origOp.getInputs()) {
        auto copyOp = input.getDefiningOp<VPUIP::CopyOp>();
        auto subViewOp = copyOp.getOutputBuff().getDefiningOp<VPUIP::SubViewOp>();

        auto newSubView =
                VPUIP::SubViewOp::create(rewriter, copyOp.getLoc(), outBuffer, subViewOp.getStaticOffsetsAttr(),
                                         subViewOp.getStaticSizesAttr(), subViewOp.getStaticStridesAttr());

        mlir::Value newInput;
        if (vpux::VPUIP::hasDistributedOperand(copyOp)) {
            /*
                Copy (CMX2DDR)  ...  Copy (DDR2DDR)      Copy (CMX2DDR)
                            \               /                |
                            ConcatView (DDR)         =>  Copy (DDR2CMX)  ...  Copy (DDR2CMX)
                                  |                                  \            /
                            Copy(DDR2CMX)                            ConcatView (CMX)
             */
            mlir::Value ddrBuffer = copyOp.getOutput();
            const auto copyLoc = copyOp.getLoc();
            const auto outNDType = mlir::cast<vpux::NDTypeInterface>(copyOp.getOutput().getType());
            const auto compactReqs = StrideReqs::compact(outNDType.getRank());
            if (!compactReqs.checkStrides(outNDType)) {
                const auto inDistType = mlir::cast<VPUIP::DistributedBufferType>(copyOp.getInput().getType());
                const auto compactDDRType =
                        mlir::cast<mlir::MemRefType>(mlir::cast<vpux::NDTypeInterface>(inDistType.getCompactType())
                                                             .changeMemSpace(VPU::MemoryKind::DDR));
                auto compactAlloc =
                        mlir::memref::AllocOp::create(rewriter, appendLoc(copyLoc, "_compact_ddr"), compactDDRType);
                ddrBuffer =
                        rewriter.replaceOpWithNewOp<VPUIP::CopyOp>(copyOp, copyOp.getInput(), compactAlloc.getResult())
                                .getResult();
            }

            newInput = VPUIP::CopyOp::create(rewriter, appendLoc(copyLoc, "_to_cmx"), ddrBuffer, newSubView.getResult())
                               .getResult();
        } else {
            newInput = rewriter.replaceOpWithNewOp<VPUIP::CopyOp>(copyOp, copyOp.getInput(), newSubView.getResult())
                               .getResult();
        }

        concatInputs.push_back(newInput);
    }

    rewriter.setInsertionPointAfter(firstCopyOp);
    auto newConcatOp = VPUIP::ConcatViewOp::create(rewriter, firstCopyOp->getLoc(), concatInputs, outBuffer);
    if (permuteCastOp != nullptr) {
        auto newPermuteCastOutputType = origBufferType;
        if (auto inDistributedType =
                    mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(newConcatOp.getOutput().getType())) {
            auto perm = permuteCastOp.getMemPerm();
            auto inPermuteType = mlir::cast<vpux::NDTypeInterface>(permuteCastOp->getOperand(0).getType());
            auto outPermuteType = mlir::cast<vpux::NDTypeInterface>(permuteCastOp->getResult(0).getType());

            auto outDistribution = applyPermutationOnDistributionInfoAttr(
                    inDistributedType, perm, inPermuteType.getDimsOrder(), outPermuteType.getDimsOrder(),
                    inPermuteType.getShape(), outPermuteType.getShape());
            VPUX_THROW_WHEN(mlir::failed(outDistribution), "Failed to infer output distribution");
            const auto orderMap =
                    mlir::AffineMapAttr::get(outPermuteType.getDimsOrder().toAffineMap(rewriter.getContext()));
            newPermuteCastOutputType = VPUIP::DistributedBufferType::get(
                    rewriter.getContext(), outPermuteType.getShape().raw(), outPermuteType.getElementType(), orderMap,
                    inDistributedType.getMemSpace(), outDistribution.value());
        }

        auto newPermuteCastOp =
                VPUIP::PermuteCastOp::create(rewriter, permuteCastOp->getLoc(), newPermuteCastOutputType, newConcatOp,
                                             permuteCastOp.getDstOrderAttr(), permuteCastOp.getMemPermAttr());
        auto distributedCast = rewriter.createOrFold<VPUIP::DistributedCastOp>(permuteCastOp->getLoc(), origBufferType,
                                                                               newPermuteCastOp.getResult());

        for (auto userCopyOp : llvm::make_early_inc_range(permuteCastOp.getResult().getUsers())) {
            rewriter.replaceOp(userCopyOp, distributedCast);
        }

        if (replaceOriginalBuffer) {
            rewriter.replaceAllUsesWith(origOutBuffer, distributedCast);
            if (auto* origBufferDefiningOp = origOutBuffer.getDefiningOp(); origBufferDefiningOp->use_empty()) {
                rewriter.eraseOp(origBufferDefiningOp);
            }
        }
    } else {
        for (auto userCopyOp : llvm::make_early_inc_range(origOp.getOutput().getUsers())) {
            rewriter.replaceOp(userCopyOp, newConcatOp.getOutput());
        }
    }

    log.nest().trace("Successfully simplified ConcatView {0}", origOp->getLoc());
    return mlir::success();
}

//
// FuseCopyToTheFrontOfDistributedCopy
//
/*
 Fuse copy into the front of distributed copy
          |                |
  DistributedCopy    =>  DistributedCopy
          |                |
         Copy
          |
*/

class FuseCopyToTheFrontOfDistributedCopy final : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    FuseCopyToTheFrontOfDistributedCopy(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp distributedCopyOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger log;
};

mlir::LogicalResult FuseCopyToTheFrontOfDistributedCopy::matchAndRewrite(VPUIP::CopyOp copyOp,
                                                                         mlir::PatternRewriter& rewriter) const {
    /*
    case 1:
              |                          |
      DistributedCopy(CMX2DDR)    =>     DistributedCopy(CMX2CMX)
              |                          |
           Copy(DDR2CMX)
              |

    case 2:
              |                          |
      DistributedCopy(CMX2DDR)    =>     DistributedCopy(CMX2DDR)
              |                          |
           Copy(DDR2DDR)
              |
    */

    if (copyOp == nullptr || VPUIP::isCopyFromDDR(copyOp) || !VPUIP::isCopyToDDR(copyOp) ||
        !vpux::VPUIP::hasDistributedOperand(copyOp)) {
        return mlir::failure();
    }

    if (!copyOp->hasOneUse()) {
        return mlir::failure();
    }

    auto distributedCopyOutput = copyOp.getResult();
    auto outType = mlir::dyn_cast<vpux::NDTypeInterface>(distributedCopyOutput.getType());
    auto userCopyOp = mlir::dyn_cast<VPUIP::CopyOp>(*(distributedCopyOutput.getUsers().begin()));
    if (userCopyOp == nullptr || vpux::VPUIP::hasDistributedOperand(userCopyOp)) {
        return mlir::failure();
    }

    auto userOutType = mlir::dyn_cast<vpux::NDTypeInterface>(userCopyOp.getOutputBuff().getType());
    if (userOutType.changeMemSpace(VPU::MemoryKind::DDR) != outType) {
        return mlir::failure();
    }

    auto distributedCopyInput = copyOp.getInput();
    if (isNonDistributedCastCompatible(VPUIP::extractDataType(distributedCopyInput), userOutType)) {
        // In this case the pattern will be optimized as a NonDistributedCast op
        return mlir::failure();
    }

    auto userOutputMemKind = userOutType.getMemoryKind();
    if (userOutputMemKind == VPU::MemoryKind::CMX_NN) {
        auto inputType = mlir::dyn_cast<vpux::NDTypeInterface>(copyOp.getInput().getType());
        if (auto subviewOp = copyOp.getInput().getDefiningOp<VPUIP::SubViewOp>()) {
            inputType = mlir::cast<vpux::NDTypeInterface>(subviewOp.getViewSource().getType());
        }

        Byte requiredCMX(0);
        requiredCMX += inputType.getTotalAllocSize();
        requiredCMX += userOutType.getTotalAllocSize();
        if (requiredCMX > VPU::getTotalCMXSize(userCopyOp)) {
            log.trace("Available CMX size is {0}, but need {1}", VPU::getTotalCMXSize(userCopyOp), requiredCMX);
            return mlir::failure();
        }
    }

    rewriter.setInsertionPointAfter(userCopyOp);
    auto newDistributedCopyOp =
            VPUIP::CopyOp::create(rewriter, copyOp->getLoc(), copyOp.getInput(), userCopyOp.getOutputBuff());
    rewriter.replaceAllUsesWith(userCopyOp->getResults(), newDistributedCopyOp->getResults());
    rewriter.eraseOp(userCopyOp);
    rewriter.eraseOp(copyOp);
    return mlir::success();
}

// FuseCopyToTheBackOfDistributedCopy
//
/*
 Fuse copy into the back Tilling copy
          |
         Copy
          |
    DistributedCopy   =>   DistributedCopy
          |
*/

class FuseCopyToTheBackOfDistributedCopy final : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    FuseCopyToTheBackOfDistributedCopy(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger log;
};

mlir::LogicalResult FuseCopyToTheBackOfDistributedCopy::matchAndRewrite(VPUIP::CopyOp copyOp,
                                                                        mlir::PatternRewriter& rewriter) const {
    /*
              |
        Copy(CMX2DDR)
              |                          |
      DistributedCopy(DDR2CMX)    =>     DistributedCopy(CMX2CMX)
              |                          |
    */

    if (vpux::VPUIP::hasDistributedOperand(copyOp)) {
        return mlir::failure();
    }

    if (!copyOp.getOutput().hasOneUse()) {
        return mlir::failure();
    }

    auto userOfDistributedCopyOp = mlir::dyn_cast<VPUIP::CopyOp>(*copyOp.getOutput().getUsers().begin());
    if (userOfDistributedCopyOp == nullptr || !vpux::VPUIP::hasDistributedOperand(userOfDistributedCopyOp)) {
        return mlir::failure();
    }

    if (isCopyFromDDR(copyOp) || !isCopyToDDR(copyOp)) {
        return mlir::failure();
    }
    auto inType = mlir::dyn_cast<vpux::NDTypeInterface>(copyOp.getInput().getType());
    auto userInType = mlir::dyn_cast<vpux::NDTypeInterface>(userOfDistributedCopyOp.getOperand(0).getType());
    auto userOutType = mlir::dyn_cast<vpux::NDTypeInterface>(userOfDistributedCopyOp.getResult().getType());
    if (inType.changeMemSpace(VPU::MemoryKind::DDR) != userInType) {
        return mlir::failure();
    }

    auto userOutputMemKind = userOutType.getMemoryKind();
    if (userOutputMemKind == VPU::MemoryKind::CMX_NN) {
        auto inputType = mlir::dyn_cast<vpux::NDTypeInterface>(copyOp.getOperand(0).getType());
        Byte requiredCMX(0);
        requiredCMX += inputType.getTotalAllocSize();
        requiredCMX += userOutType.getTotalAllocSize();
        if (requiredCMX > VPU::getTotalCMXSize(userOfDistributedCopyOp)) {
            log.trace("Available CMX size is {0}, but need {1}", VPU::getTotalCMXSize(userOfDistributedCopyOp),
                      requiredCMX);
            return mlir::failure();
        }
    }

    rewriter.setInsertionPointAfter(userOfDistributedCopyOp);
    auto newDistributedCopyOp =
            VPUIP::CopyOp::create(rewriter, copyOp->getLoc(), copyOp.getInput(), userOfDistributedCopyOp.getOperand(1));
    copyOp->dropAllUses();
    rewriter.eraseOp(copyOp);
    userOfDistributedCopyOp->replaceAllUsesWith(newDistributedCopyOp);
    rewriter.eraseOp(userOfDistributedCopyOp);

    return mlir::success();
}

//
// SubViewWithDistributedCopy
//
/*
 Move SubView after DistributedCopy, the assumption is to reduce copy op numbers if subview have multi distributed copy
users buffer
            /                            \
      subview(Tile on N)               subview(Tile on N)
           |                               |
DistrCopy(Segmented on N)       DistrCopy(Segmented on N)
           |                               |
         MatMul                         MatMul

                           =>

                       buffer
                         |
                   DistrCopy(Duplicated)
               /                            \
      subview(Tile on N)                 subview(Tile on N)
              |                              |
DistributedCast(Duplicated|Segmented)    DistributedCast(Duplicated|Segmented)
              |                              |
           MatMul                          MatMul

*/

class SubViewWithDistributedCopy : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    SubViewWithDistributedCopy(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp origOp, mlir::PatternRewriter& rewriter) const final;
    mlir::Value getSuitableSubViewPattern(VPUIP::CopyOp origOp, vpux::Logger log) const;
    bool checkCMXFit(Byte cmxSize, mlir::Value topBuffer) const;

private:
    // Cache top buffers whose user matmul does not fit cmx
    //  to avoid duplicated calculation on other subview branches
    mutable llvm::SetVector<mlir::Value> _failedTopBuffers{};
    Logger log;
};

// Builds the DUPLICATED|SEGMENTED counterpart of a SEGMENTED distributed buffer: the memory view
// stays full (duplicated) while the compute view keeps the segmentation of `segType`. Shared by both
// the SubView and the SubView-less variants of SubViewWithDistributedCopy.
VPUIP::DistributedBufferType buildDuplicatedSegmentedType(mlir::MLIRContext* ctx,
                                                          VPUIP::DistributedBufferType segType) {
    const auto segDistribution = segType.getDistribution();
    const auto dupSegModeAttr =
            VPU::DistributionModeAttr::get(ctx, VPU::DistributionMode::DUPLICATED | VPU::DistributionMode::SEGMENTED);

    // If the distribution has explicit per-cluster shapes/offsets, recompute them for DUP|SEG;
    // otherwise leave them null.
    VPU::DistributionInfoAttr targetDistributedAttr = nullptr;
    if (VPU::isDistributedAttrWithExplicitShapesAndOffsets(segDistribution)) {
        targetDistributedAttr = VPU::getNonOverlappedDistributedAttr(
                segType.getShape(), dupSegModeAttr, segDistribution.getNumTiles(), segDistribution.getNumClusters(),
                segDistribution.getAlignment(), segDistribution.getUniformDistributedSegments(), ctx);
    } else {
        targetDistributedAttr = VPU::DistributionInfoAttr::get(
                ctx, dupSegModeAttr, segDistribution.getNumTiles(), segDistribution.getKernel(),
                segDistribution.getPads(), segDistribution.getStrides(), segDistribution.getNumClusters(),
                segDistribution.getAlignment(), segDistribution.getUniformDistributedSegments(), nullptr, nullptr,
                nullptr, nullptr, segDistribution.getEqualMemoryAndComputeView(), segDistribution.getMemoryNumTiles());
    }

    return VPUIP::DistributedBufferType::get(ctx, segType.getShape().raw(), segType.getElementType(),
                                             segType.getLayout(), segType.getMemSpace(), targetDistributedAttr);
}

bool SubViewWithDistributedCopy::checkCMXFit(Byte cmxSize, mlir::Value topBuffer) const {
    auto type = mlir::dyn_cast<vpux::NDTypeInterface>(topBuffer.getType());
    // buffer will keep duplicated in cmx after distributed copy, so need to check the required cmx
    Byte requiredSize = type.getTotalAllocSize();
    if (type.getMemoryKind() == VPU::MemoryKind::CMX_NN) {
        requiredSize += type.getTotalAllocSize();
    }
    return cmxSize >= requiredSize;
}

mlir::LogicalResult SubViewWithDistributedCopy::matchAndRewrite(VPUIP::CopyOp origOp,
                                                                mlir::PatternRewriter& rewriter) const {
    auto nestedLogger = log.nest();
    auto topBuffer = getSuitableSubViewPattern(origOp, nestedLogger);
    if (topBuffer == nullptr) {
        return mlir::failure();
    }

    log.trace("SubViewWithCopyBase");
    auto ctx = origOp->getContext();
    const auto topBufferType = mlir::cast<vpux::NDTypeInterface>(topBuffer.getType());
    const auto copyOutputType = mlir::cast<vpux::NDTypeInterface>(origOp->getResult(0).getType());
    const auto layout = mlir::AffineMapAttr::get(topBufferType.getDimsOrder().toAffineMap(origOp->getContext()));

    auto distributedType = mlir::cast<vpux::VPUIP::DistributedBufferType>(origOp.getResult().getType());
    auto distribution = distributedType.getDistribution();

    // create duplicated type
    const auto distributionModeAttr = VPU::DistributionModeAttr::get(ctx, VPU::DistributionMode::DUPLICATED);
    const auto distributedAttr = VPU::DistributionInfoAttr::get(
            ctx, distributionModeAttr, distribution.getNumTiles(), nullptr, nullptr, nullptr,
            distribution.getNumClusters(), distribution.getAlignment(), nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, distribution.getMemoryNumTiles());

    auto distributedBufferType = VPUIP::DistributedBufferType::get(origOp->getContext(), topBufferType.getShape().raw(),
                                                                   topBufferType.getElementType(), layout,
                                                                   copyOutputType.getMemSpace(), distributedAttr);

    rewriter.setInsertionPointAfterValue(topBuffer);
    auto newBuffer = VPURT::AllocDistributed::create(rewriter, appendLoc(origOp->getLoc(), "extract"),
                                                     distributedBufferType, nullptr, nullptr);
    nestedLogger.trace("create new buff {0}", newBuffer);

    auto newCopy = VPUIP::CopyOp::create(rewriter, appendLoc(origOp->getLoc(), "extract"), topBuffer, newBuffer);
    nestedLogger.trace("Created ops '{0}'", newCopy);

    for (auto siblingOp : llvm::make_early_inc_range(topBuffer.getUsers())) {
        auto siblingSubViewOp = mlir::dyn_cast<VPUIP::SubViewOp>(siblingOp);
        if (siblingSubViewOp == nullptr) {
            continue;
        }
        VPUX_THROW_UNLESS(siblingSubViewOp.getResult().hasOneUse(), "subview should has one use");
        auto siblingCopyOp = *siblingSubViewOp.getResult().getUsers().begin();

        rewriter.setInsertionPoint(siblingSubViewOp);
        nestedLogger.trace("Creating VPUIP.SubView '{0}' at '{1}'", siblingSubViewOp->getName(),
                           siblingSubViewOp->getLoc());
        auto newSliceOp = VPUIP::SubViewOp::create(rewriter, appendLoc(siblingSubViewOp->getLoc(), "CMX"),
                                                   newCopy->getResult(0), siblingSubViewOp.getStaticOffsetsAttr(),
                                                   siblingSubViewOp.getStaticSizesAttr());

        auto siblingCopyOutType =
                mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(siblingCopyOp->getResult(0).getType());
        auto targetDistributedBufferType = buildDuplicatedSegmentedType(ctx, siblingCopyOutType);

        nestedLogger.trace("create new subview {0}", newSliceOp);
        auto distributedCastOp = VPUIP::DistributedCastOp::create(rewriter, newSliceOp->getLoc(),
                                                                  targetDistributedBufferType, newSliceOp.getResult());
        nestedLogger.trace("create new cast {0}", distributedCastOp);

        rewriter.replaceAllUsesWith(siblingCopyOp->getResult(0), distributedCastOp.getResult());

        rewriter.eraseOp(siblingCopyOp);
        rewriter.eraseOp(siblingSubViewOp);
    }

    return mlir::success();
}

//
// DuplicatedCopyWithSegmentedCopy
//
/*
  Collapse a DUPLICATED spill + SEGMENTED reload (with no SubView in between) into a single zero-copy
  DistributedCast:

      DUPLICATED buffer (in CMX)
             |
       DistrCopy(CMX2DDR)                       (spill)
             |                                          =>   DistributedCast(DUPLICATED|SEGMENTED)
       DistrCopy(DDR2CMX, Segmented on dim N)   (reload)               |
             |                                                     consumers
          consumers

  Because the source is already DUPLICATED, every cluster physically holds the full data, so the
  spill+reload is redundant and can be replaced by a DistributedCast to DUPLICATED|SEGMENTED.
*/
class DuplicatedCopyWithSegmentedCopy final : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    DuplicatedCopyWithSegmentedCopy(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), log(log) {
    }

    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp origOp, mlir::PatternRewriter& rewriter) const final;

private:
    mlir::Value getDuplicatedReloadSource(VPUIP::CopyOp origOp, vpux::Logger log) const;
    Logger log;
};

mlir::LogicalResult DuplicatedCopyWithSegmentedCopy::matchAndRewrite(VPUIP::CopyOp origOp,
                                                                     mlir::PatternRewriter& rewriter) const {
    auto nestedLogger = log.nest();

    auto dupSource = getDuplicatedReloadSource(origOp, nestedLogger);
    if (dupSource == nullptr) {
        return mlir::failure();
    }

    auto ctx = origOp->getContext();
    auto reloadType = mlir::cast<vpux::VPUIP::DistributedBufferType>(origOp.getResult().getType());
    rewriter.setInsertionPoint(origOp);
    auto distributedCastOp = VPUIP::DistributedCastOp::create(rewriter, origOp->getLoc(),
                                                              buildDuplicatedSegmentedType(ctx, reloadType), dupSource);
    nestedLogger.trace("Replaced DUPLICATED spill + SEGMENTED reload with cast '{0}'", distributedCastOp);
    rewriter.replaceAllUsesWith(origOp.getResult(), distributedCastOp.getResult());

    auto spillCopy = mlir::cast<VPUIP::CopyOp>(origOp.getInput().getDefiningOp());
    auto reloadOutBuff = origOp.getOutputBuff();
    rewriter.eraseOp(origOp);
    if (spillCopy->use_empty()) {
        auto spillOutBuff = spillCopy.getOutputBuff();
        rewriter.eraseOp(spillCopy);
        if (auto spillAlloc = spillOutBuff.getDefiningOp(); spillAlloc != nullptr && spillAlloc->use_empty()) {
            rewriter.eraseOp(spillAlloc);
        }
    }
    if (auto reloadAlloc = reloadOutBuff.getDefiningOp(); reloadAlloc != nullptr && reloadAlloc->use_empty()) {
        rewriter.eraseOp(reloadAlloc);
    }
    return mlir::success();
}

/*
  Match-only helper: the whole DUPLICATED buffer is spilled to DDR and reloaded as SEGMENTED, without
  any SubView in between. Returns the DUPLICATED CMX source on a match, else null.
*/
mlir::Value DuplicatedCopyWithSegmentedCopy::getDuplicatedReloadSource(VPUIP::CopyOp origOp, vpux::Logger log) const {
    // The reload output must be a distributed buffer, SEGMENTED over dim N.
    auto outDistrType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(origOp.getResult().getType());
    if (outDistrType == nullptr || !VPU::isSegmentedOverN(outDistrType.getDistribution())) {
        return nullptr;
    }

    // Full-buffer reload only (no SubView slicing): the input must be produced directly by a
    // CMX2DDR spill copy. A SubView-defined input is not a CopyOp, so it is rejected here too.
    auto spillCopy = origOp.getInput().getDefiningOp<VPUIP::CopyOp>();
    if (spillCopy == nullptr || !spillCopy->hasOneUse() || !VPUIP::isCopyToDDR(spillCopy)) {
        return nullptr;
    }

    // The spilled buffer must originate from a DUPLICATED distributed buffer in CMX.
    auto srcValue = spillCopy.getInput();
    auto srcDistrType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(VPUIP::extractDataType(srcValue));
    if (srcDistrType == nullptr ||
        srcDistrType.getDistribution().getMode().getValue() != VPU::DistributionMode::DUPLICATED) {
        return nullptr;
    }

    // Full-buffer reload only: source and reload must share shape / element type / order.
    const auto outNdType = mlir::cast<vpux::NDTypeInterface>(outDistrType);
    if (srcDistrType.getShape() != outNdType.getShape() ||
        srcDistrType.getElementType() != outNdType.getElementType() ||
        srcDistrType.getDimsOrder() != outNdType.getDimsOrder()) {
        return nullptr;
    }

    // The reinterpretation is only valid if the DUPLICATED source can be cast to DUPLICATED|SEGMENTED.
    auto targetType = buildDuplicatedSegmentedType(origOp->getContext(), outDistrType);
    if (mlir::failed(VPU::isDistributedCastCompatible(srcDistrType, targetType))) {
        log.trace("DUPLICATED source is not cast-compatible with DUPLICATED|SEGMENTED target");
        return nullptr;
    }

    // Keeping the full duplicated buffer alive until the consumers costs more CMX than the segmented
    // reload. Only NCEClusterTask/SW.Kernel consumers have a well-defined CMX footprint that is worth
    // checking here; any other consumer (SubView, plain Copy, ConcatView, etc.) is out of scope and is
    // conservatively rejected.
    auto module = origOp->getParentOfType<mlir::ModuleOp>();
    const auto cmxSize = VPU::getTotalCMXSize(module);
    const auto segSize = getTotalSize(origOp.getResult());
    const auto dupSize = getTotalSize(srcValue);
    for (auto* user : origOp.getResult().getUsers()) {
        if (!mlir::isa<VPUIP::NCEClusterTaskOp, VPUIP::SwKernelOp>(user)) {
            log.trace("Consumer '{0}' is not a NCEClusterTask/SW.Kernel, skipping the CMX-fit optimization",
                      user->getName());
            return nullptr;
        }

        if (auto nceTask = mlir::dyn_cast<VPUIP::NCEClusterTaskOp>(user)) {
            // UnrollDistributedOps does not support unrolling the activation input operand for DUPLICATED|SEGMENTED
            if (nceTask.getInput() == origOp.getResult()) {
                log.trace("Consumer '{0}' uses the reload as the activation input, which is not unrolled "
                          "correctly for DUPLICATED|SEGMENTED",
                          user->getName());
                return nullptr;
            }
        }

        Byte requiredCMX = VPUIP::getRequiredCMXSize(user);
        requiredCMX -= segSize;
        requiredCMX += dupSize;
        if (requiredCMX > cmxSize) {
            log.trace("Consumer does not fit in CMX after keeping the duplicated buffer");
            return nullptr;
        }
    }

    return srcValue;
}

/*
  Check pattern:
          TopBuffer
             |
          SubView
             |
    DistrCopy(Segmented on dim N)
*/

mlir::Value SubViewWithDistributedCopy::getSuitableSubViewPattern(VPUIP::CopyOp origOp, vpux::Logger log) const {
    auto isDistributedCopyOpSegmentedOnN = [log](VPUIP::CopyOp copyOp) {
        if (copyOp == nullptr) {
            log.trace("Not distributed Copy");
            return false;
        }
        auto outType = mlir::cast<NDTypeInterface>(copyOp.getResult().getType());
        const auto distributedType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(outType);
        if (distributedType == nullptr) {
            return false;
        }

        return VPU::isSegmentedOverN(distributedType.getDistribution());
    };

    auto doesDistributedCopyOpHasStridedOuput = [](VPUIP::CopyOp distributedCopy) {
        if (distributedCopy == nullptr || !vpux::VPUIP::hasDistributedOperand(distributedCopy)) {
            return false;
        }
        auto distributedCopyOutput = distributedCopy.getOutputs()[0];
        auto distributedCopyOutputType =
                mlir::cast<vpux::NDTypeInterface>(VPUIP::extractDataType(distributedCopyOutput));

        const auto outReqs = StrideReqs::compact(distributedCopyOutputType.getRank());
        return !outReqs.checkStrides(distributedCopyOutputType);
    };

    auto module = origOp->getParentOfType<mlir::ModuleOp>();
    auto cmxSize = VPU::getTotalCMXSize(module);
    auto parentSubViewOp = origOp.getInput().getDefiningOp<VPUIP::SubViewOp>();
    if (parentSubViewOp == nullptr) {
        return nullptr;
    }
    mlir::Value topBuffer = parentSubViewOp.getSource();
    if (_failedTopBuffers.contains(topBuffer)) {
        return nullptr;
    }

    if (!checkCMXFit(cmxSize, topBuffer)) {
        return nullptr;
    }

    if (topBuffer.hasOneUse()) {
        return nullptr;
    }

    // Calculate the new required cmx size for user op on each subview branch, since the new input will be
    // changed into SEG|DUP instead of SEG
    auto doesBranchHaveProperUsersAndFitCMX = [&](VPUIP::CopyOp subviewCopy) {
        return llvm::all_of(subviewCopy->getUsers(), [&](auto user) {
            Byte requiredCMX = VPUIP::getRequiredCMXSize(user);
            // replace the original operand's required cmx size with new one
            requiredCMX -= getTotalSize(subviewCopy->getResult(0));
            requiredCMX += getTotalSize(topBuffer);

            // Look ahead: if user results feed into a ConcatViewOp, the concat output buffer
            // must be contiguous in CMX, inflating memory beyond the per-slice result size.
            auto getConcatViewUser = [](mlir::Operation* op) -> VPUIP::ConcatViewOp {
                if (auto concatViewOp = mlir::dyn_cast_or_null<VPUIP::ConcatViewOp>(op)) {
                    return concatViewOp;
                }
                if (auto copyOp = mlir::dyn_cast_or_null<VPUIP::CopyOp>(op)) {
                    if (copyOp->hasOneUse() &&
                        isCMX2CMXCopy(
                                mlir::cast<vpux::NDTypeInterface>(copyOp.getInput().getType()).getMemoryKind(),
                                mlir::cast<vpux::NDTypeInterface>(copyOp.getOutput().getType()).getMemoryKind())) {
                        return mlir::dyn_cast_or_null<VPUIP::ConcatViewOp>(*copyOp->getUsers().begin());
                    }
                }
                return nullptr;
            };

            llvm::DenseSet<mlir::Value> accountedConcatViews;
            for (auto& use : user->getUses()) {
                auto* resUser = use.getOwner();
                if (auto concatViewOp = getConcatViewUser(resUser)) {
                    mlir::Value concatOutBuff = concatViewOp.getOutputBuff();
                    if (!accountedConcatViews.insert(concatOutBuff).second) {
                        continue;
                    }
                    auto concatType = mlir::cast<vpux::NDTypeInterface>(concatOutBuff.getType());
                    auto resultType = mlir::cast<vpux::NDTypeInterface>(use.get().getType());
                    auto extraSize = concatType.getTotalAllocSize() - resultType.getTotalAllocSize();

                    if (extraSize > Byte(0)) {
                        requiredCMX += extraSize;
                    }
                }
            }

            // Reserve a fraction of the available CMX to preserve DMA/DPU overlap when deciding whether to merge
            // subView branches into a single copy. If the merged buffer would consume more than half of the available
            // CMX, the merge is refused to avoid blocking DMA prefetching for overlap with DPU execution.
            static constexpr int64_t RESERVE_CMX_RATIO_FOR_OVERLAP = 2;
            if (requiredCMX > cmxSize / RESERVE_CMX_RATIO_FOR_OVERLAP) {
                return false;
            }

            // Because of SEG|DUP instead of SEG, a SubView user with explicit-output-shape would become illegal.
            // So stop the optimization once hit this case.
            // Track #E125638
            if (auto userSubView = mlir::dyn_cast<VPUIP::SubViewOp>(user)) {
                return !userSubView.getExplicitOutputShapes().has_value();
            }
            return true;
        });
    };

    auto topBufferUsers = topBuffer.getUsers();
    for (auto user : topBufferUsers) {
        if (!user->hasOneUse()) {
            return nullptr;
        }
        auto anotherSubView = mlir::dyn_cast<VPUIP::SubViewOp>(user);
        if (anotherSubView == nullptr || !VPUIP::isOpOnlySplitOnDim(anotherSubView, Dims4D::Act::N)) {
            return nullptr;
        }
        auto distributedCopy = mlir::dyn_cast<VPUIP::CopyOp>(*anotherSubView.getResult().getUsers().begin());
        if (distributedCopy == nullptr || !vpux::VPUIP::hasDistributedOperand(distributedCopy) ||
            !isDistributedCopyOpSegmentedOnN(distributedCopy) ||
            doesDistributedCopyOpHasStridedOuput(distributedCopy)) {
            return nullptr;
        }
        if (!doesBranchHaveProperUsersAndFitCMX(distributedCopy)) {
            _failedTopBuffers.insert(topBuffer);
            return nullptr;
        }
    }

    return topBuffer;
}

//
// DuplicatedCopyWithCMXCopy
//

/*
Remove copy op by change duplicated buffer into non-distributed buffer

       Distributed Buffer(Duplicated)                   Distributed Buffer(Duplicated)
             |                                                 |
       DistrCopy(CMX2DDR)                               NonDistributedCast
              |                       ==>                      |
         [PureViewLikeOps]                                [PureViewLikeOps]
              |
         Copy(DDR2CMX)
              |

*/

class DuplicatedCopyWithCMXCopy : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    DuplicatedCopyWithCMXCopy(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp distributedCopy, mlir::PatternRewriter& rewriter) const final;

private:
    Logger log;
};

mlir::LogicalResult DuplicatedCopyWithCMXCopy::matchAndRewrite(VPUIP::CopyOp copyOp,
                                                               mlir::PatternRewriter& rewriter) const {
    if (!copyOp->hasOneUse()) {
        return mlir::failure();
    }
    auto distributedCopyInput = copyOp.getInput();
    auto inType = mlir::dyn_cast<VPUIP::DistributedBufferType>(VPUIP::extractDataType(distributedCopyInput));
    if (inType == nullptr) {
        return mlir::failure();
    }
    if (inType.getDistribution().getNumTiles() == nullptr) {
        return mlir::failure();
    }
    auto mode = inType.getDistribution().getMode().getValue();
    if (!VPU::bitEnumContainsAny(mode, VPU::DistributionMode::DUPLICATED)) {
        return mlir::failure();
    }

    auto inStrides = inType.getStrides();
    auto outStrides = mlir::dyn_cast<vpux::NDTypeInterface>(VPUIP::extractDataType(copyOp.getOutput())).getStrides();
    if (inStrides != outStrides) {
        return mlir::failure();
    }

    SmallVector<mlir::Operation*> viewLikeOps;
    auto userOp = *copyOp->getUsers().begin();
    while (mlir::isa<VPUIP::GenericReshapeOp, VPUIP::ShapeCastOp, VPUIP::PermuteCastOp>(userOp) &&
           userOp->hasOneUse()) {
        viewLikeOps.push_back(userOp);
        userOp = *userOp->getUsers().begin();
    }
    auto userCopy = mlir::dyn_cast<VPUIP::CopyOp>(userOp);
    if (userCopy == nullptr || VPUIP::isCopyToDDR(userCopy)) {
        return mlir::failure();
    }

    auto userInType = mlir::cast<vpux::NDTypeInterface>(VPUIP::extractDataType(userCopy.getInput()));
    auto userOutType = mlir::cast<vpux::NDTypeInterface>(VPUIP::extractDataType(userCopy.getOutput()));
    if (userInType.changeMemSpace(userOutType.getMemSpace()) != userOutType) {
        return mlir::failure();
    }
    auto symbolAttr = userOutType.getMemSpace();
    auto innerOutputType = mlir::dyn_cast<vpux::NDTypeInterface>(VPUIP::extractDataType(copyOp.getOutput()));
    auto newOutType = innerOutputType.changeMemSpace(symbolAttr);
    rewriter.setInsertionPointAfter(copyOp);
    auto castOp = VPUIP::NonDistributedCastOp::create(rewriter, copyOp->getLoc(), newOutType, copyOp.getInput());

    log.trace("Create NonDistributedCast op at '{0}'", copyOp->getLoc());
    auto newOutput = castOp.getOutput();
    for (auto viewLikeOp : viewLikeOps) {
        mlir::IRMapping mapper;
        mapper.map(viewLikeOp->getOperands(), ArrayRef({newOutput}));
        auto* newViewLikeOp = rewriter.clone(*viewLikeOp, mapper);
        auto viewLikeOutType = mlir::cast<vpux::NDTypeInterface>(VPUIP::extractDataType(viewLikeOp->getResult(0)));
        auto newViewLikeOutType = viewLikeOutType.changeMemSpace(newOutType.getMemSpace());
        newViewLikeOp->getResult(0).setType(newViewLikeOutType);
        newOutput = newViewLikeOp->getResult(0);
    }
    for (auto viewLikeOp : viewLikeOps) {
        viewLikeOp->dropAllUses();
        rewriter.eraseOp(viewLikeOp);
    }
    copyOp->dropAllUses();
    rewriter.eraseOp(copyOp);
    rewriter.replaceOp(userCopy, {newOutput});

    return mlir::success();
}

//
// FuseCopiesThroughReshape
//

/*
    Fuse copy(with strided input) with distributed copy through view-like ops

    SubView(Strided input)                            SubView(Strided input)
              |                                                |
        Copy(DDR2DDR)                               DistributedCopy(DDR2CMX)
              |                       ==>                      |
    ShapeCast/PermuteCast/GenericReshape        ShapeCast/PermuteCast/GenericReshape
              |
     DistributedCopy(DDR2CMX)

*/

class FuseCopiesThroughReshape : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    FuseCopiesThroughReshape(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger log;
};

mlir::LogicalResult FuseCopiesThroughReshape::matchAndRewrite(VPUIP::CopyOp copyOp,
                                                              mlir::PatternRewriter& rewriter) const {
    if (vpux::VPUIP::hasDistributedOperand(copyOp)) {
        return mlir::failure();
    }

    auto copyOpInput = copyOp.getInput();
    auto copyOpInputType = mlir::cast<vpux::NDTypeInterface>(copyOpInput.getType());
    if (copyOpInputType.getShape().isDynamic()) {
        // Compact stride calculation (used by checkStrides below) requires a fully static shape;
        // dynamic memrefs (e.g. HostCompile outlined kernel results) aren't supported by this pattern.
        return mlir::failure();
    }
    const auto inReqs = StrideReqs::compact(copyOpInputType.getRank());
    if (inReqs.checkStrides(copyOpInputType)) {
        log.trace("The input has no strides");
        return mlir::failure();
    }
    if (!copyOp->hasOneUse()) {
        return mlir::failure();
    }

    auto isSupportedViewLikeOp = [](mlir::Operation* op) {
        if (mlir::isa<VPUIP::GenericReshapeOp, VPUIP::ShapeCastOp>(op)) {
            return true;
        }

        auto permuteOp = mlir::dyn_cast<VPUIP::PermuteCastOp>(op);
        if (permuteOp == nullptr) {
            return false;
        }

        // PermuteCast is only supported if it's a trivial reorder or a pure reshape in memory
        const auto dstOrder = DimsOrder::fromAffineMap(permuteOp.getDstOrder());
        return vpux::isPermuteCastCompatible(mlir::cast<NDTypeInterface>(permuteOp.getSource().getType()),
                                             mlir::cast<NDTypeInterface>(permuteOp.getResult().getType()), dstOrder);
    };

    SmallVector<mlir::Operation*> viewLikeOps;
    auto currentOutput = copyOp.getOutput();
    VPUIP::CopyOp userClusterCopyOp = nullptr;
    bool isContainPermuteCast = false;
    while (currentOutput.hasOneUse()) {
        auto* userOp = *currentOutput.getUsers().begin();
        if (auto userCopyOp = mlir::dyn_cast<VPUIP::CopyOp>(userOp)) {
            userClusterCopyOp = userCopyOp;
            break;
        }

        if (!isSupportedViewLikeOp(userOp)) {
            return mlir::failure();
        }

        if (mlir::isa_and_present<VPUIP::PermuteCastOp>(userOp)) {
            isContainPermuteCast = true;
        }

        viewLikeOps.push_back(userOp);
        currentOutput = userOp->getResult(0);
    }

    // The loop above stops at a fan-out point. Only one fused chain is created for compatible
    // distributed-copy consumers, while other consumers keep the original DDR view-like chain.
    SmallVector<VPUIP::CopyOp> siblingCopyOps;
    bool hasUnfusedUsers = false;
    if (userClusterCopyOp == nullptr) {
        for (auto* userOp : currentOutput.getUsers()) {
            auto siblingCopyOp = mlir::dyn_cast<VPUIP::CopyOp>(userOp);
            if (siblingCopyOp == nullptr || !vpux::VPUIP::hasDistributedOperand(siblingCopyOp) ||
                VPUIP::getRootAlloc<VPURT::AllocDistributed>(siblingCopyOp.getOutputBuff()) == nullptr) {
                hasUnfusedUsers = true;
                continue;
            }

            if (userClusterCopyOp == nullptr) {
                userClusterCopyOp = siblingCopyOp;
                continue;
            }

            if (siblingCopyOp.getOutput().getType() != userClusterCopyOp.getOutput().getType()) {
                return mlir::failure();
            }

            siblingCopyOps.push_back(siblingCopyOp);
        }
    }

    if (userClusterCopyOp == nullptr || !vpux::VPUIP::hasDistributedOperand(userClusterCopyOp)) {
        log.trace("Found no user cluster copy op");
        return mlir::failure();
    }
    if (viewLikeOps.empty()) {
        return mlir::failure();
    }

    if (viewLikeOps.size() > 1 || isContainPermuteCast) {
        auto userCopyOpOutput = userClusterCopyOp.getOutput();
        auto outputDistType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(userCopyOpOutput.getType());
        if (outputDistType != nullptr) {
            auto outputMode = outputDistType.getDistribution().getMode().getValue();
            if (outputMode != VPU::DistributionMode::SEGMENTED && outputMode != VPU::DistributionMode::OVERLAPPED) {
                log.trace("Only support viewLikeOp chain for segmented and overlapped now");
                return mlir::failure();
            }
        } else {
            return mlir::failure();
        }
    }

    auto outBuffer = userClusterCopyOp.getOutputBuff();
    auto outBufAlloc = VPUIP::getRootAlloc<VPURT::AllocDistributed>(outBuffer);
    if (outBufAlloc == nullptr) {
        // The case with pure view-like ops chain is not supported yet.
        // E#122314: support the pure view-like ops chain
        return mlir::failure();
    }

    auto origDistrType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(outBuffer.getType());
    if (origDistrType == nullptr) {
        return mlir::failure();
    }

    auto ctx = copyOp->getContext();

    // Set only when the fusion collapses an OVERLAPPED tiling-axis resize
    bool isOverlappedResizeFusion = false;

    // ========== Distribution inference helper ==========
    // Infer distribution through view-like op from sourceType to targetType
    // Backward: call with (viewOutputType, viewInputType, outputDistType)
    // Forward:  call with (viewInputType, viewOutputType, inputDistType)
    auto inferDistributionThroughViewLikeOp =
            [&](mlir::Operation* viewLikeOp, vpux::NDTypeInterface sourceType, vpux::NDTypeInterface targetType,
                VPUIP::DistributedBufferType sourceDistributedType) -> mlir::FailureOr<VPU::DistributionInfoAttr> {
        auto viewInputType = mlir::cast<vpux::NDTypeInterface>(viewLikeOp->getOperand(0).getType());

        if (auto permuteCastOp = mlir::dyn_cast<VPUIP::PermuteCastOp>(viewLikeOp)) {
            auto perm = permuteCastOp.getMemPerm();
            bool isForward = (sourceType == viewInputType);
            // Use inverse perm for backward (source is output), forward perm for forward (source is input)
            auto effectivePerm = isForward ? perm : mlir::inversePermutation(perm);
            return VPU::applyPermutationOnDistributionInfoAttr(sourceDistributedType, effectivePerm,
                                                               sourceType.getDimsOrder(), targetType.getDimsOrder(),
                                                               sourceType.getShape(), targetType.getShape());
        } else if (mlir::isa<VPUIP::GenericReshapeOp, VPUIP::ShapeCastOp>(viewLikeOp)) {
            // Distributed Overlapped mode only support rank 4D/5D
            const int rank4D = 4;
            const int rank5D = 5;
            auto sourceDistribution = sourceDistributedType.getDistribution();
            const auto mode = sourceDistribution.getMode().getValue();
            const auto sourceShape = sourceType.getShape();
            const auto targetShape = targetType.getShape();
            if (mode == VPU::DistributionMode::OVERLAPPED && targetShape.size() != rank4D &&
                targetShape.size() != rank5D) {
                return mlir::failure();
            }

            const auto arch = config::getArch(copyOp.getOperation());
            const auto newDistInfo = VPUIP::tryInferNewDistInfoAfterShapeChange<VPUIP::DistributedBufferType>(
                    sourceDistributedType, targetShape, targetType.getDimsOrder(), arch);
            if (mlir::failed(newDistInfo)) {
                return mlir::failure();
            }

            if (mode == VPU::DistributionMode::OVERLAPPED && VPU::isOverlappedOverH(sourceDistribution)) {
                const auto axesMapping = VPUIP::getDistributedAxesMappingAfterShapeChanged(
                        sourceDistributedType, targetShape, targetType.getDimsOrder(), sourceDistribution, log);
                VPUX_THROW_UNLESS(mlir::succeeded(axesMapping) && axesMapping->first != -1 && axesMapping->second != -1,
                                  "Failed to get axes mapping after shape change for overlapped distribution");
                if (sourceShape[Dim(axesMapping->first)] != targetShape[Dim(axesMapping->second)]) {
                    isOverlappedResizeFusion = true;
                }
            }

            return newDistInfo.value();
        }

        return mlir::failure();
    };

    // Prepare starting distribution for backward inference
    // If mode adjustment is needed, change output distribution mode to SEGMENTED
    auto backwardStartDistribution = origDistrType.getDistribution();

    // Backward inference: traverse viewLikeOps in reverse to derive all distributed types
    // distributedTypes[0] = copy1 output type (first viewLikeOp's input)
    // distributedTypes[i+1] = viewLikeOps[i]'s output type
    SmallVector<VPUIP::DistributedBufferType> distributedTypes(viewLikeOps.size() + 1);

    // Initialize the last element with the (adjusted) output distribution
    auto lastViewOpOutputType = mlir::cast<vpux::NDTypeInterface>(viewLikeOps.back()->getResult(0).getType());
    auto lastOrder = mlir::AffineMapAttr::get(lastViewOpOutputType.getDimsOrder().toAffineMap(ctx));
    distributedTypes.back() = VPUIP::DistributedBufferType::get(ctx, lastViewOpOutputType.getShape().raw(),
                                                                lastViewOpOutputType.getElementType(), lastOrder,
                                                                origDistrType.getMemSpace(), backwardStartDistribution);

    // Track if mode changed during backward inference, i.e. PermuteCast may transform overlapped to segmented
    bool modeChangedDuringBackward = false;
    // Backward traverse: for each viewLikeOp, derive its input type from its output type
    for (int64_t i = static_cast<int64_t>(viewLikeOps.size()) - 1; i >= 0; --i) {
        auto viewLikeOp = viewLikeOps[i];
        auto viewInputType = mlir::cast<vpux::NDTypeInterface>(viewLikeOp->getOperand(0).getType());
        auto viewOutputType = mlir::cast<vpux::NDTypeInterface>(viewLikeOp->getResult(0).getType());

        // Backward: source=output, target=input
        auto inputDistribution =
                inferDistributionThroughViewLikeOp(viewLikeOp, viewOutputType, viewInputType, distributedTypes[i + 1]);
        if (mlir::failed(inputDistribution)) {
            return mlir::failure();
        }

        auto inputOrderAttr = mlir::AffineMapAttr::get(viewInputType.getDimsOrder().toAffineMap(ctx));
        distributedTypes[i] = VPUIP::DistributedBufferType::get(ctx, viewInputType.getShape().raw(),
                                                                viewInputType.getElementType(), inputOrderAttr,
                                                                origDistrType.getMemSpace(), inputDistribution.value());
        if (!modeChangedDuringBackward) {
            // Check if output mode of this viewLikeOp differs from its input mode
            auto outputMode = distributedTypes[i + 1].getDistribution().getMode().getValue();
            auto inputMode = distributedTypes[i].getDistribution().getMode().getValue();
            if (outputMode != inputMode) {
                modeChangedDuringBackward = true;
            }
        }
    }

    // If mode changed during backward inference, we need to forward propagate
    // from distributedTypes[0] to get consistent types
    // Because current overlapped clusterd tiling only support on H/W, when it's equal to segmented, it will be casted.
    // e.g. overlapped -> ViewLikeOp1 -> ViewLikeOp2 -> overlapped
    // after back infer, overlapped -> segmented -> overlapped -> ViewLikeOp1 -> ViewLikeOp2
    // however, segmented will forward infer to segmented
    if (modeChangedDuringBackward) {
        for (size_t j = 0; j < viewLikeOps.size(); ++j) {
            auto fwdViewLikeOp = viewLikeOps[j];
            auto fwdViewInputType = mlir::cast<vpux::NDTypeInterface>(fwdViewLikeOp->getOperand(0).getType());
            auto fwdViewOutputType = mlir::cast<vpux::NDTypeInterface>(fwdViewLikeOp->getResult(0).getType());

            // Forward: source=input, target=output
            auto outputDistribution = inferDistributionThroughViewLikeOp(fwdViewLikeOp, fwdViewInputType,
                                                                         fwdViewOutputType, distributedTypes[j]);
            if (mlir::failed(outputDistribution)) {
                return mlir::failure();
            }

            auto outputOrderAttr = mlir::AffineMapAttr::get(fwdViewOutputType.getDimsOrder().toAffineMap(ctx));
            distributedTypes[j + 1] = VPUIP::DistributedBufferType::get(
                    ctx, fwdViewOutputType.getShape().raw(), fwdViewOutputType.getElementType(), outputOrderAttr,
                    origDistrType.getMemSpace(), outputDistribution.value());
        }
    }

    // distributedTypes[0] is now the startDistrType (copy1 output type)
    auto finalInferredType = distributedTypes.back();
    // Need DistributedCast if we adjusted mode (SEGMENTED -> original mode) or types differ
    bool needDistributedCast = (finalInferredType != origDistrType);
    if (needDistributedCast) {
        // Check if the types are compatible for DistributedCast
        if (mlir::failed(VPU::isDistributedCastCompatible(finalInferredType, origDistrType))) {
            return mlir::failure();
        }
    }

    // Create a new allocation for the new distributed copy output
    // Cannot reuse outBuffer because shape may differ (viewLikeOps change shape)
    rewriter.setInsertionPoint(copyOp);

    if (isOverlappedResizeFusion &&
        VPUIP::isEffectivelyStrided(mlir::cast<vpux::NDTypeInterface>(distributedTypes.front()))) {
        log.trace("Skip: OVERLAPPED resize fusion would make the fused Copy destination effectively strided");
        return mlir::failure();
    }

    auto newAllocDistributed =
            VPURT::AllocDistributed::create(rewriter, copyOp->getLoc(), distributedTypes.front(), nullptr, nullptr);

    auto newDistributedOp =
            VPUIP::CopyOp::create(rewriter, copyOp->getLoc(), copyOpInput, newAllocDistributed.getResult());
    mlir::Value newOutput = newDistributedOp->getResult(0);
    rewriter.setInsertionPointAfter(newDistributedOp);
    for (auto viewLikeOp : viewLikeOps | indexed) {
        mlir::IRMapping mapper;
        mapper.map(viewLikeOp.value()->getOperand(0), newOutput);
        auto* newViewLikeOp = rewriter.clone(*viewLikeOp.value(), mapper);
        rewriter.modifyOpInPlace(newViewLikeOp, [&]() {
            newViewLikeOp->getResult(0).setType(distributedTypes[viewLikeOp.index() + 1]);
        });
        newOutput = newViewLikeOp->getResult(0);
        rewriter.setInsertionPointAfter(newViewLikeOp);
    }

    if (needDistributedCast) {
        auto distributedCast =
                VPUIP::DistributedCastOp::create(rewriter, userClusterCopyOp->getLoc(), origDistrType, newOutput);
        newOutput = distributedCast.getResult();
    }

    rewriter.replaceOp(userClusterCopyOp, newOutput);
    // Replace all uses of outBufAlloc with newOutput before erasing
    rewriter.replaceAllUsesWith(outBufAlloc->getResult(0), newOutput);
    rewriter.eraseOp(outBufAlloc);
    for (auto siblingCopyOp : siblingCopyOps) {
        auto siblingAlloc = VPUIP::getRootAlloc<VPURT::AllocDistributed>(siblingCopyOp.getOutputBuff());
        rewriter.replaceOp(siblingCopyOp, newOutput);
        if (siblingAlloc != nullptr && siblingAlloc != outBufAlloc) {
            rewriter.replaceAllUsesWith(siblingAlloc->getResult(0), newOutput);
            rewriter.eraseOp(siblingAlloc);
        }
    }
    if (!hasUnfusedUsers) {
        for (auto it = viewLikeOps.rbegin(); it != viewLikeOps.rend(); ++it) {
            VPUX_THROW_UNLESS((*it)->use_empty(), "All view-like operations must have no uses before erasing");
            rewriter.eraseOp(*it);
        }
        auto origAlloc = VPUIP::getRootAlloc<mlir::memref::AllocOp>(copyOp.getOutputBuff());
        rewriter.eraseOp(copyOp);
        if (origAlloc != nullptr) {
            rewriter.eraseOp(origAlloc);
        }
    }
    log.trace("Successfully fused copies through view-like ops");
    return mlir::success();
}

class SubViewWithCopy : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    SubViewWithCopy(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), log(log) {
    }

    enum class OutputBuffPattern { INVALID, ONE_CONSUMER, IN_PLACE_ELTWISE };

    struct SubviewPattern {
        VPUIP::SubViewOp subviewOp;
        mlir::Operation* reshapeOp{};
        bool hasInPlaceEltwise = false;
    };

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp origOp, mlir::PatternRewriter& rewriter) const final;

private:
    bool hasTrivialStrides(vpux::NDTypeInterface ndType) const;
    SmallVector<int64_t> trimTrivialDims(vpux::NDTypeInterface ndType) const;
    bool isCompactSubview(vpux::NDTypeInterface inType, vpux::NDTypeInterface outType) const;
    std::optional<SubviewPattern> getSuitableSubViewPattern(VPUIP::CopyOp copyOp) const;
    OutputBuffPattern getOutputBuffPatternType(VPUIP::CopyOp copyOp) const;

    Logger log;
};

bool SubViewWithCopy::hasTrivialStrides(vpux::NDTypeInterface ndType) const {
    const auto elemTypeBitWidth = ndType.getElemTypeSize();
    const auto actStrides = ndType.getMemStrides();
    for (size_t i = 1; i < actStrides.size(); i++) {
        if (actStrides[MemDim(i)] != elemTypeBitWidth) {
            return false;
        }
    }

    return true;
}

SubViewWithCopy::OutputBuffPattern SubViewWithCopy::getOutputBuffPatternType(VPUIP::CopyOp copyOp) const {
    auto copyOutputRootBuff = VPUIP::getRootBuffer(copyOp.getOutputBuff());
    auto nestedLog = log.nest();

    // DFS through ViewOp/ShapeCastOp chains to find an in-place eltwise NCEClusterTaskOp that
    // uses copyOutputRootBuff as its output buffer.
    // Intermediate ViewOp/ShapeCastOp nodes must have exactly one use so the chain is unambiguous.
    // If copyOutputRootBuff has an in-place eltwise user, it must have exactly one other user
    // (the CopyOp itself); more users make the pattern too complex to transform.
    std::function<std::optional<VPUIP::NCEClusterTaskOp>(mlir::Operation*)> dfs =
            [&](mlir::Operation* op) -> std::optional<VPUIP::NCEClusterTaskOp> {
        if (auto nceOp = mlir::dyn_cast<VPUIP::NCEClusterTaskOp>(op)) {
            if (nceOp.getTaskType() == VPUIP::NCETaskType::ELTWISE && nceOp.getIsInplace().value_or(false)) {
                auto nceOutRootBuff = VPUIP::getRootBuffer(nceOp.getOutputBuff());
                if (nceOutRootBuff == copyOutputRootBuff) {
                    return nceOp;
                }
            }
            return std::nullopt;
        }

        if (!mlir::isa<VPUIP::ViewOp, VPUIP::ShapeCastOp>(op)) {
            return std::nullopt;
        }

        if (!VPUIP::hasOneDistinctUser(op)) {
            // ViewOp/ShapeCastOp must have exactly one use to avoid complex aliasing.
            nestedLog.trace("ViewOp/ShapeCastOp '{0}' has no use or more one, skipping DFS branch.", op->getName());
            return std::nullopt;
        }

        return dfs(*op->getUsers().begin());
    };

    VPUIP::NCEClusterTaskOp inPlaceEltwise = nullptr;
    for (auto* rootBuffUser : copyOutputRootBuff.getUsers()) {
        // Skip the CopyOp itself — it is the op being pattern-matched.
        if (rootBuffUser == copyOp.getOperation()) {
            continue;
        }

        auto result = dfs(rootBuffUser);

        // If an in-place eltwise was found, copyOutputRootBuff must have exactly two users:
        // the CopyOp and the in-place eltwise (possibly through a ViewOp/ShapeCastOp chain).
        // More users introduce aliases that cannot be safely resolved.
        if (!result.has_value()) {
            nestedLog.trace("Copy op shares output buffer with another operation. Eliminating CopyOp may not be valid. "
                            "Pattern will not be optimized.");
            return OutputBuffPattern::INVALID;
        }

        if (inPlaceEltwise != nullptr && inPlaceEltwise != result.value()) {
            nestedLog.trace("Copy op shares output buffer with more than one in-place "
                            "NCE.ClusterTask<ELTWISE>. Pattern will not be optimized.");
            return OutputBuffPattern::INVALID;
        }

        inPlaceEltwise = result.value();
    }

    return inPlaceEltwise != nullptr ? OutputBuffPattern::IN_PLACE_ELTWISE : OutputBuffPattern::ONE_CONSUMER;
}

SmallVector<int64_t> SubViewWithCopy::trimTrivialDims(vpux::NDTypeInterface ndType) const {
    const auto shape = ndType.getMemShape();
    const auto isTrivialDim = [](const int64_t dim) -> bool {
        return dim != 1;
    };
    const auto firstNonTrivialDim = std::find_if(shape.begin(), shape.end(), isTrivialDim);
    return SmallVector<int64_t>(firstNonTrivialDim, shape.end());
}

// This check must be less strict.
// The rewriter must be able to process copies of 3-d compact (non-strided) tensors.
// However, the measurements show that the performance is even worse in that case.
// The root cause is unclear. Once it is identified, isEffectivelyStrided could be
// used on Subview output type.
// [Track number: E#139988]
bool SubViewWithCopy::isCompactSubview(vpux::NDTypeInterface inType, vpux::NDTypeInterface outType) const {
    const auto inMemShape = trimTrivialDims(inType);
    const auto outMemShape = trimTrivialDims(outType);

    if (inMemShape.size() != outMemShape.size()) {
        return false;
    }
    for (size_t idx = 1; idx < inMemShape.size(); idx++) {
        if (inMemShape[idx] != outMemShape[idx]) {
            return false;
        }
    }

    // hasTrivialStrides only checks dims 1..n, so a SubView with strides on dim 0
    // (e.g. shape [4352,1,1,1] with stride=[4,1,1,1]) was incorrectly considered compact.
    // Use isEffectivelyStrided on outType to correctly reject any SubView whose output
    // is non-contiguous; replacing such a Copy with ViewOp would reinterpret the strided
    // buffer as contiguous memory and produce wrong data.
    return hasTrivialStrides(inType) && !VPUIP::isEffectivelyStrided(inType) && hasTrivialStrides(outType) &&
           !VPUIP::isEffectivelyStrided(outType);
}

std::optional<SubViewWithCopy::SubviewPattern> SubViewWithCopy::getSuitableSubViewPattern(VPUIP::CopyOp copyOp) const {
    auto nestedLog = log.nest();
    auto subviewOp = copyOp.getInput().getDefiningOp<VPUIP::SubViewOp>();
    mlir::Operation* reshapeOp = nullptr;
    if (subviewOp == nullptr) {
        reshapeOp = copyOp.getInput().getDefiningOp();
        if (!mlir::isa_and_present<VPUIP::GenericReshapeOp, VPUIP::ShapeCastOp>(reshapeOp)) {
            nestedLog.trace("SubViewWithCopy::getSuitableSubViewPattern: input producer is not "
                            "SubView/GenericReshape/ShapeCast.");
            return std::nullopt;
        }

        subviewOp = reshapeOp->getOperand(0).getDefiningOp<VPUIP::SubViewOp>();
        if (subviewOp == nullptr) {
            nestedLog.trace(
                    "SubViewWithCopy::getSuitableSubViewPattern: cannot find SubView producer in the view-like op "
                    "chain.");
            return std::nullopt;
        }

        nestedLog.trace("SubViewWithCopy::getSuitableSubViewPattern: Found Subview -> (ReshapeOp) -> Copy pattern.");
    }

    auto inType = mlir::cast<vpux::NDTypeInterface>(subviewOp.getSource().getType());
    auto outType = mlir::cast<vpux::NDTypeInterface>(subviewOp.getResult().getType());
    if (!isCompactSubview(inType, outType)) {
        nestedLog.trace("SubViewWithCopy::getSuitableSubViewPattern: strided copies cannot be replaced with a "
                        "ViewOp.");
        return std::nullopt;
    }

    const auto inputType = mlir::cast<vpux::NDTypeInterface>(copyOp.getInput().getType());
    const auto outputType = mlir::cast<vpux::NDTypeInterface>(copyOp.getOutput().getType());
    if (inputType.getMemSpace() != outputType.getMemSpace()) {
        nestedLog.trace("SubViewWithCopy::getSuitableSubViewPattern: CMX <-> DRAM transfers cannot be replaced "
                        "with a ViewOp.");
        return std::nullopt;
    }

    if (VPUIP::hasDistributedOperand(copyOp)) {
        nestedLog.trace("SubViewWithCopy::getSuitableSubViewPattern: CopyOp has distributed operand.");
        return std::nullopt;
    }

    if (VPUIP::isEffectivelyStrided(outputType)) {
        nestedLog.trace("SubViewWithCopy::getSuitableSubViewPattern: Copy op output is strided, cannot be replaced "
                        "with a ViewOp.");
        return std::nullopt;
    }

    // eltwiseInPlaceUser may have 3 values:
    // * std::nullopt -> CopyOp's output_buff is part of a complex pattern and cannot be safely optimized
    // * nullptr -> there is no in-place Eltwise user of CopyOp's output_buff, but pattern is valid
    // * an NCEClusterTask<ELTWISE> op -> pattern is valid; when replacing Copy we must take care to update in-place
    //                                    eltwise's output_buff as well
    auto outputBuffPattern = getOutputBuffPatternType(copyOp);
    if (outputBuffPattern == OutputBuffPattern::INVALID) {
        nestedLog.trace("SubViewWithCopy::getSuitableSubViewPattern: CopyOp's output_buff has other, invalid, users. "
                        "Transformation cannot be done safely.");
        return std::nullopt;
    }

    SubViewWithCopy::SubviewPattern pattern;
    pattern.subviewOp = subviewOp;
    pattern.reshapeOp = reshapeOp;
    pattern.hasInPlaceEltwise = outputBuffPattern == OutputBuffPattern::IN_PLACE_ELTWISE;
    return pattern;
}

mlir::LogicalResult SubViewWithCopy::matchAndRewrite(VPUIP::CopyOp origOp, mlir::PatternRewriter& rewriter) const {
    log.trace("SubviewWithCopy: Found CopyOp at {0}", origOp->getLoc());
    auto pattern = getSuitableSubViewPattern(origOp);
    if (!pattern.has_value()) {
        return mlir::failure();
    }
    auto [subviewOp, reshapeOp, hasInPlaceEltwise] = pattern.value();

    auto copyOutputRootBuff = VPUIP::getRootBuffer(origOp.getOutputBuff());
    if (reshapeOp == nullptr) {
        auto viewOp = rewriter.replaceOpWithNewOp<VPUIP::ViewOp>(origOp, origOp.getType(), subviewOp.getResult());
        if (hasInPlaceEltwise) {
            rewriter.replaceUsesWithIf(copyOutputRootBuff, viewOp->getResult(0), [&](mlir::OpOperand& opOperand) {
                return opOperand.getOwner() != origOp;
            });
        }
        log.trace("SubViewWithCopy: Replaced with ViewOp.");
        return mlir::success();
    }

    const auto subviewOutShape = getShape(subviewOp.getResult());
    auto viewOpType = mlir::cast<NDTypeInterface>(origOp.getType()).changeShape(subviewOutShape);
    mlir::Operation* viewOp = VPUIP::ViewOp::create(rewriter, origOp->getLoc(), viewOpType, subviewOp.getResult());
    auto replacementOp = viewOp;

    mlir::IRMapping mapping;
    mapping.map(reshapeOp->getOperand(0), viewOp->getResult(0));
    replacementOp = rewriter.clone(*reshapeOp, mapping);
    rewriter.modifyOpInPlace(replacementOp, [&]() {
        replacementOp->getResult(0).setType(origOp.getType());
    });

    rewriter.replaceOp(origOp, replacementOp->getResults());
    if (hasInPlaceEltwise) {
        rewriter.replaceUsesWithIf(copyOutputRootBuff, replacementOp->getResult(0), [&](mlir::OpOperand& opOperand) {
            return opOperand.getOwner() != origOp;
        });
    }
    log.trace("SubViewWithCopy: Replaced with ViewOp.");
    return mlir::success();
}

//
// CopyOpSequenceWithSubview
//
/*
Convert DistributedCopy(CMX2DDR) -> SubView -> DistributedCopy(DDR2CMX) to SubView -> DistributedCopy(CMX2CMX)

DistributedCopy(CMX2DDR)
           |
        subview
           |
DistributedCopy(DDR2CMX)
           |
         Conv

            =>

        subview
           |
DistributedCopy(CMX2CMX)
           |
         Conv

*/

class CopyOpSequenceWithSubview final : public mlir::OpRewritePattern<VPUIP::CopyOp> {
public:
    CopyOpSequenceWithSubview(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::CopyOp>(ctx, benefit), log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::CopyOp copyOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger log;
};

mlir::LogicalResult CopyOpSequenceWithSubview::matchAndRewrite(VPUIP::CopyOp copyOp,
                                                               mlir::PatternRewriter& rewriter) const {
    log.trace("CopyOpSequenceWithSubview: Copy at {0}", copyOp->getLoc());
    auto nestedLogger = log.nest();

    // Avoid performance regressions on VPUX3xxx
    if (config::isArchVPUX3XXX(config::getArch(copyOp))) {
        return mlir::failure();
    }

    auto outputDistributedType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(copyOp.getOutput().getType());
    if (outputDistributedType == nullptr) {
        nestedLogger.trace("CopyOpSequenceWithSubview: Copy has no distributed output, skipping");
        return mlir::failure();
    }

    auto subViewOp = copyOp.getInput().getDefiningOp<VPUIP::SubViewOp>();
    if (subViewOp == nullptr) {
        return mlir::failure();
    }

    auto parentCopyOp = subViewOp.getSource().getDefiningOp<VPUIP::CopyOp>();
    if (parentCopyOp == nullptr) {
        return mlir::failure();
    }

    // A SubView with per_cluster_offsets may only be used by DMAs, so it cannot become the source of a new SubView
    auto parentInputSubViewOp = parentCopyOp.getInput().getDefiningOp<VPUIP::SubViewOp>();
    if (parentInputSubViewOp != nullptr && parentInputSubViewOp.getPerClusterOffsets()) {
        nestedLogger.trace(
                "CopyOpSequenceWithSubview: Parent copy input is a SubView with per-cluster offsets, skipping");
        return mlir::failure();
    }

    auto inputDistributedType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(parentCopyOp.getInput().getType());
    if (inputDistributedType == nullptr) {
        nestedLogger.trace("CopyOpSequenceWithSubview: Parent copy has no distributed input, skipping");
        return mlir::failure();
    }

    auto grandparentOp = parentCopyOp.getInput().getDefiningOp();
    if (grandparentOp == nullptr) {
        nestedLogger.trace(
                "CopyOpSequenceWithSubview: cannot match because grandparent of current CopyOp is not an operation");
        return mlir::failure();
    }

    // perform this optimization only when distributed buffer is compatible with subview
    // otherwise an accuracy degradation may occur
    if (!isSubViewCompatibleWithDistributedBuffer(subViewOp, inputDistributedType, true)) {
        nestedLogger.trace(
                "CopyOpSequenceWithSubview: cannot match because subview is not compatible with distributed buffer");
        return mlir::failure();
    }

    if (isLegalAndBenefitCreateCopyFromCMXToCMX(grandparentOp, parentCopyOp, copyOp, nestedLogger, subViewOp)) {
        rewriter.setInsertionPointAfter(copyOp);
        // create and insert a new subview
        auto newSubViewOp = VPUIP::SubViewOp::create(
                rewriter, subViewOp->getLoc(), parentCopyOp.getInput(), subViewOp.getStaticOffsetsAttr(),
                subViewOp.getStaticSizesAttr(), subViewOp.getStaticStridesAttr(),
                vpux::getIntArrayOfArray(rewriter.getContext(), outputDistributedType.getPerClusterMemoryShapes()),
                vpux::getIntArrayOfArray(rewriter.getContext(),
                                         outputDistributedType.getPerClusterMemoryShapeOffsets()));
        if (needsPerClusterOffsets(inputDistributedType, outputDistributedType, subViewOp)) {
            newSubViewOp.setPerClusterOffsets(true);
        }
        nestedLogger.trace("CopyOpSequenceWithSubview: created new subview at '{0}' with type {1}",
                           newSubViewOp->getLoc(), newSubViewOp->getResult(0).getType());

        // rewrite with a new CMX2CMX copy
        rewriter.replaceOpWithNewOp<VPUIP::CopyOp>(copyOp, newSubViewOp->getResult(0), copyOp.getOutputBuff());

        if (subViewOp->use_empty()) {
            rewriter.eraseOp(subViewOp);
        }

        if (parentCopyOp->use_empty()) {
            rewriter.eraseOp(parentCopyOp);
        }

        nestedLogger.trace(
                "CopyOpSequenceWithSubview: successfully fused sequence of distributed copies into one CMX2CMX "
                "Copy when the input type and output type have different memory views on each cluster");
        return mlir::success();
    }

    nestedLogger.trace("CopyOpSequenceWithSubview: cannot match because distributed types are incompatible with "
                       "CMX2CMX Copy: '{0}' != '{1}'",
                       inputDistributedType, outputDistributedType);
    return mlir::failure();
}

// Optimize below pattern:

//   Input    Indices
//      |      |
//     GatherDMA (DDR->Distributed CMX)
//          |
//        PermuteCast
//          |
//        Copy (Distributed CMX -> DDR)
//          |
//       SubView
//          |
//       Copy(DDR->Distributed CMX)
//          |
//         NCE

// To:
//              Indices
//                |
//     Input    Subview
//         |      |
//        GatherDMA (DDR->Distributed CMX, indices subviewed)
//           |
//       PermuteCast
//           |
//          NCE

class GatherDMAWithSubview : public mlir::OpRewritePattern<VPUIP::GatherDMAOp> {
public:
    GatherDMAWithSubview(mlir::MLIRContext* ctx, mlir::PatternBenefit benefit, Logger log)
            : mlir::OpRewritePattern<VPUIP::GatherDMAOp>(ctx, benefit), log(log) {
    }

public:
    mlir::LogicalResult matchAndRewrite(VPUIP::GatherDMAOp gatherDMAOp, mlir::PatternRewriter& rewriter) const final;

private:
    Logger log;
    // GatherDMA multi cluster only support SOB now.
    const Dim SUPPORTED_AXIS = Dim(0);
};

mlir::LogicalResult GatherDMAWithSubview::matchAndRewrite(VPUIP::GatherDMAOp gatherDMAOp,
                                                          mlir::PatternRewriter& rewriter) const {
    const auto gatherOutType = mlir::cast<vpux::NDTypeInterface>(gatherDMAOp.getOutput().getType());
    const auto gatherOutDistributedType = mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(gatherOutType);
    if (gatherOutDistributedType == nullptr ||
        gatherOutDistributedType.getDistribution().getMode().getValue() != VPU::DistributionMode::SEGMENTED) {
        return mlir::failure();
    }

    if (!gatherDMAOp->hasOneUse()) {
        return mlir::failure();
    }

    auto permuteCastOp = mlir::dyn_cast_or_null<VPUIP::PermuteCastOp>(*gatherDMAOp->getUsers().begin());
    if (permuteCastOp == nullptr || !permuteCastOp->hasOneUse()) {
        return mlir::failure();
    }

    // PermuteCast has the same logic shape
    if (getShape(permuteCastOp->getOperand(0)) != getShape(permuteCastOp->getResult(0))) {
        return mlir::failure();
    }

    auto copyToDDROp = mlir::dyn_cast_or_null<VPUIP::CopyOp>(*permuteCastOp->getUsers().begin());
    if (copyToDDROp == nullptr || copyToDDROp->use_empty()) {
        return mlir::failure();
    }

    auto indiceInputCopyOp = mlir::dyn_cast_or_null<VPUIP::CopyOp>(gatherDMAOp.getIndices().getDefiningOp());
    if (indiceInputCopyOp != nullptr && !indiceInputCopyOp->hasOneUse()) {
        return mlir::failure();
    }

    auto indicesDistributedType =
            mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(gatherDMAOp.getIndices().getType());
    if (indicesDistributedType == nullptr ||
        indicesDistributedType.getDistribution().getMode().getValue() != VPU::DistributionMode::SEGMENTED) {
        return mlir::failure();
    }

    auto getSubViewCopyPairs = [&](VPUIP::CopyOp copyToDDROp) {
        SmallVector<std::pair<VPUIP::SubViewOp, VPUIP::CopyOp>> subViewCopyPairs;

        auto getSubviewAxis = [](VPUIP::SubViewOp subview) {
            auto inShape = getShape(subview.getSource());
            auto outShape = getShape(subview.getResult());
            SmallVector<Dim> subviewAxes = {};
            for (auto idx : irange(inShape.size())) {
                const auto dim = Dim(idx);
                if (inShape[dim] != outShape[dim]) {
                    subviewAxes.push_back(dim);
                }
            }
            return subviewAxes;
        };

        for (auto user : copyToDDROp->getUsers()) {
            auto subViewOp = mlir::dyn_cast_or_null<VPUIP::SubViewOp>(user);
            VPUIP::CopyOp copyOp;
            if (subViewOp != nullptr) {
                if (!subViewOp->hasOneUse()) {
                    continue;
                }
                auto subviewAxis = getSubviewAxis(subViewOp);
                if (subviewAxis.size() != 1 || subviewAxis.front() != SUPPORTED_AXIS) {
                    continue;
                }
                copyOp = mlir::dyn_cast_or_null<VPUIP::CopyOp>(*subViewOp->getUsers().begin());
            } else {
                // No SubView between copyToDDROp and the downstream copy-to-CMX op:
                // subViewOp is null and the full DDR output is consumed by a direct distributed copy.
                copyOp = mlir::dyn_cast_or_null<VPUIP::CopyOp>(user);
            }
            if (copyOp == nullptr || !copyOp->hasOneUse()) {
                continue;
            }
            auto copyOutDistributedType =
                    mlir::dyn_cast<vpux::VPUIP::DistributedBufferType>(copyOp.getOutput().getType());
            if (copyOutDistributedType == nullptr ||
                copyOutDistributedType.getDistribution().getMode().getValue() != VPU::DistributionMode::SEGMENTED) {
                continue;
            }
            subViewCopyPairs.push_back(std::make_pair(subViewOp, copyOp));
        }
        return subViewCopyPairs;
    };

    auto subViewCopyPairs = getSubViewCopyPairs(copyToDDROp);
    if (subViewCopyPairs.empty()) {
        return mlir::failure();
    }

    // If there is no indiceInputCopyOp, we need to create a new copy to DDR for the indices, so that we can create
    // subviews on it.
    mlir::Value ddrIndicesSource;
    if (indiceInputCopyOp != nullptr) {
        ddrIndicesSource = indiceInputCopyOp.getInput();
    } else {
        auto ddrMemSpace = mlir::cast<vpux::NDTypeInterface>(copyToDDROp.getOutput().getType()).getMemSpace();
        auto ddrIndicesType = mlir::MemRefType::get(
                to_small_vector(indicesDistributedType.getShape().raw()), indicesDistributedType.getElementType(),
                mlir::AffineMapAttr::get(indicesDistributedType.getDimsOrder().toAffineMap(rewriter.getContext())),
                ddrMemSpace);
        rewriter.setInsertionPoint(gatherDMAOp);
        auto ddrAlloc = mlir::memref::AllocOp::create(rewriter, appendLoc(gatherDMAOp->getLoc(), "_indices_ddr_buf"),
                                                      ddrIndicesType);
        auto indicesToDDRCopy = VPUIP::CopyOp::create(rewriter, appendLoc(gatherDMAOp->getLoc(), "_indices_to_ddr"),
                                                      gatherDMAOp.getIndices(), ddrAlloc.getResult());
        ddrIndicesSource = indicesToDDRCopy.getOutput();
    }

    for (auto [subViewOp, copyOp] : subViewCopyPairs) {
        auto copyOutDistributedType = mlir::cast<vpux::VPUIP::DistributedBufferType>(copyOp.getOutput().getType());
        const auto opLoc = subViewOp ? subViewOp->getLoc() : copyOp->getLoc();

        rewriter.setInsertionPointAfter(copyOp);

        // Create new indices
        Shape newIndicesShape(indicesDistributedType.getShape().raw());
        newIndicesShape[SUPPORTED_AXIS] = subViewOp ? parseIntArrayAttr<int64_t>(subViewOp.getStaticSizes()).front()
                                                    : indicesDistributedType.getShape()[SUPPORTED_AXIS];

        const auto origDistribution = indicesDistributedType.getDistribution();
        // Use the output distribution's alignment for indices so that per-cluster
        // indices dim-0 sizes match per-cluster output dim-0 sizes.  The output
        // type (copyOutDistributedType) may carry an alignment (e.g. [16,1,1,1])
        // inherited from a downstream NCE Conv, while the original indices type
        // has no alignment.  Mismatched sizes cause the DMA composer to compute a
        // non-byte-aligned NF4 element size (e.g. 773*4 = 3092 bits).
        const auto outDistribution = copyOutDistributedType.getDistribution();
        auto newDistributedAttr = VPU::getNonOverlappedDistributedAttr(
                newIndicesShape, origDistribution.getMode(), origDistribution.getNumTiles(),
                origDistribution.getNumClusters(), outDistribution.getAlignment(),
                origDistribution.getUniformDistributedSegments(), gatherDMAOp->getContext());

        auto newIndicesType =
                indicesDistributedType.changeShapeForExplicitDistribution(newIndicesShape, newDistributedAttr);
        auto newIndicesBuffer = VPURT::AllocDistributed::create(rewriter, appendLoc(opLoc, "_new_indices_buffer"),
                                                                newIndicesType, nullptr, nullptr);

        // When a subview is present, slice the DDR indices; otherwise use the full DDR indices buffer directly.
        mlir::Value indicesInput;
        if (subViewOp) {
            SmallVector<int64_t> newCopyOffsets(gatherOutType.getShape().size());
            newCopyOffsets.front() = parseIntArrayAttr<int64_t>(subViewOp.getStaticOffsets()).front();
            indicesInput =
                    VPUIP::SubViewOp::create(rewriter, opLoc, ddrIndicesSource, newCopyOffsets, newIndicesShape.raw());
        } else {
            indicesInput = ddrIndicesSource;
        }
        auto newIndicesCopyOp = VPUIP::CopyOp::create(rewriter, copyOp->getLoc(), indicesInput, newIndicesBuffer);

        // Create new GatherDMA with new indices
        auto newGatherOutType = copyOutDistributedType.changeDimsOrder(gatherOutType.getDimsOrder());
        auto newGatherOutBuffer = VPURT::AllocDistributed::create(
                rewriter, appendLoc(copyOp->getLoc(), "_new_CMX_buffer"), newGatherOutType, nullptr, nullptr);

        auto newGatherDMAOp = VPUIP::GatherDMAOp::create(rewriter, appendLoc(opLoc, "_new_gatherDMA"),
                                                         gatherDMAOp.getInput(), newIndicesCopyOp.getOutput(),
                                                         newGatherOutBuffer, gatherDMAOp.getElementSize(),
                                                         gatherDMAOp.getPadding(), gatherDMAOp.getPort().value());
        if (auto addressingMode = gatherDMAOp.getAddressingModeAttr()) {
            newGatherDMAOp.setAddressingModeAttr(addressingMode);
        }
        if (auto listOOBMode = gatherDMAOp.getListOOBModeAttr()) {
            newGatherDMAOp.setListOOBModeAttr(listOOBMode);
        }
        auto newPermuteCastOp = VPUIP::PermuteCastOp::create(
                rewriter, appendLoc(opLoc, "_new_permuteCast"), copyOutDistributedType, newGatherDMAOp.getOutput(),
                permuteCastOp.getDstOrderAttr(), permuteCastOp.getMemPermAttr());

        rewriter.replaceOp(copyOp, newPermuteCastOp->getResult(0));
        if (subViewOp && subViewOp->use_empty()) {
            rewriter.eraseOp(subViewOp);
        }
    }

    if (copyToDDROp->use_empty()) {
        rewriter.eraseOp(copyToDDROp);
    }
    if (permuteCastOp->use_empty()) {
        rewriter.eraseOp(permuteCastOp);
    }
    if (gatherDMAOp->use_empty()) {
        rewriter.eraseOp(gatherDMAOp);
    }
    if (indiceInputCopyOp != nullptr && indiceInputCopyOp->use_empty()) {
        rewriter.eraseOp(indiceInputCopyOp);
    }

    return mlir::success();
}

//
// OptimizeCopiesPass
//

class OptimizeCopiesPass final : public VPUIP::impl::OptimizeCopiesBase<OptimizeCopiesPass> {
public:
    explicit OptimizeCopiesPass(Logger log) {
        Base::initLogger(log, Base::getArgumentName());
    }

private:
    void safeRunOnFunc() final;
};

//
// safeRunOnFunc
//

void OptimizeCopiesPass::safeRunOnFunc() {
    auto& ctx = getContext();
    auto func = getOperation();

    // Note the below patterns exec order is defined by "benefitLevels" at the head
    mlir::RewritePatternSet patterns(&ctx);
    patterns.add<RemoveUnusedCopyOp>(&ctx, benefitLevels[0], _log);
    patterns.add<CopyOpSequence>(&ctx, benefitLevels[0], _log);
    patterns.add<CMXToCMXCopy>(&ctx, benefitLevels[1], _log);
    patterns.add<DDRToDDRCopy>(&ctx, benefitLevels[2], _log);
    patterns.add<ConcatViewWithCopy>(&ctx, benefitLevels[3], _log);
    patterns.add<FuseCopyToTheFrontOfDistributedCopy>(&ctx, benefitLevels[3], _log);
    patterns.add<FuseCopyToTheBackOfDistributedCopy>(&ctx, benefitLevels[3], _log);
    patterns.add<SubViewWithDistributedCopy>(&ctx, benefitLevels[3], _log);
    patterns.add<DuplicatedCopyWithSegmentedCopy>(&ctx, benefitLevels[3], _log);
    patterns.add<DuplicatedCopyWithCMXCopy>(&ctx, benefitLevels[3], _log);
    patterns.add<FuseCopiesThroughReshape>(&ctx, benefitLevels[3], _log);
    patterns.add<SubViewWithCopy>(&ctx, benefitLevels[3], _log);

    if (mlir::failed(mlir::applyPatternsGreedily(func, std::move(patterns), getDefaultGreedyRewriteConfig()))) {
        signalPassFailure();
    }

    // Please note that the following optimization must be applied after the above patterns, as some condition checks
    // depend on the results of the previous optimizations. For example, determining if a buffer has a stride.
    mlir::RewritePatternSet patternsCopyOpSequenceWithSubview(&ctx);
    patternsCopyOpSequenceWithSubview.add<CopyOpSequenceWithSubview>(&ctx, benefitLevels[0], _log);
    patternsCopyOpSequenceWithSubview.add<GatherDMAWithSubview>(&ctx, benefitLevels[1], _log);
    if (mlir::failed(mlir::applyPatternsGreedily(func, std::move(patternsCopyOpSequenceWithSubview),
                                                 getDefaultGreedyRewriteConfig()))) {
        signalPassFailure();
    }
}

}  // namespace

void vpux::VPUIP::registerOptimizeCopiesRewriters(vpux::RewriterRegistry& registry, Logger log) {
    registry.registerRewriter<RemoveUnusedCopyOp>("remove-unused-copy", benefitLevels[0], log);
    registry.registerRewriter<CopyOpSequence>("copy-sequence", benefitLevels[0], log);
    registry.registerRewriter<CMXToCMXCopy>("cmx-to-cmx", benefitLevels[1], log);
    registry.registerRewriter<DDRToDDRCopy>("ddr-to-ddr", benefitLevels[2], log);
    registry.registerRewriter<ConcatViewWithCopy>("concat-view-copy", benefitLevels[3], log);
    registry.registerRewriter<FuseCopyToTheFrontOfDistributedCopy>("fuse-copy-front-distributed", benefitLevels[3],
                                                                   log);
    registry.registerRewriter<FuseCopyToTheBackOfDistributedCopy>("fuse-copy-back-distributed", benefitLevels[3], log);
    registry.registerRewriter<SubViewWithDistributedCopy>("subview-distributed-copy", benefitLevels[3], log);
    registry.registerRewriter<DuplicatedCopyWithSegmentedCopy>("duplicated-copy-to-segmented-copy", benefitLevels[3],
                                                               log);
    registry.registerRewriter<DuplicatedCopyWithCMXCopy>("duplicated-copy-cmx-copy", benefitLevels[3], log);
    registry.registerRewriter<FuseCopiesThroughReshape>("fuse-copies-through-reshape", benefitLevels[3], log);
    registry.registerRewriter<SubViewWithCopy>("subview-copy", benefitLevels[3], log);
    registry.registerRewriter<CopyOpSequenceWithSubview>("copy-op-sequence-with-subview", benefitLevels[0], log);
    registry.registerRewriter<GatherDMAWithSubview>("gather-dma-with-subview", benefitLevels[1], log);
}

void vpux::VPUIP::registerOptimizeCopiesSection(vpux::RewriterRegistry& registry) {
    registry.registerRewriterSet(
            "optimize-copies-set",
            [&](Logger log) {
                registerOptimizeCopiesRewriters(registry, log);
            },
            // E-184017: Support testing different arguments in cmd line
            Logger("OptimizeCopies", LogLevel::Trace));
}

//
// createOptimizeCopiesPass
//

std::unique_ptr<mlir::Pass> vpux::VPUIP::createOptimizeCopiesPass(Logger log) {
    return std::make_unique<OptimizeCopiesPass>(log);
}
