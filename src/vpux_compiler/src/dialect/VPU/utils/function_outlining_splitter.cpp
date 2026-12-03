//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/function_outlining_splitter.hpp"
#include <llvm/ADT/ArrayRef.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>
#include <mlir/Support/LLVM.h>
#include "vpux/compiler/core/attributes/shape.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/data_movement.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/data_type.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/internal.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/shape_manipulation.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/specialized.hpp"
#include "vpux/compiler/dialect/VPU/utils/outlining_utils.hpp"
#include "vpux/compiler/dialect/const/ops.hpp"
#include "vpux/compiler/dialect/const/utils/utils.hpp"
#include "vpux/compiler/utils/stl_extras.hpp"

using namespace vpux;

namespace {

//
// VFOutliningSplitter
//

class VFOutliningSplitter {
public:
    VFOutliningSplitter(size_t verticalFusionTileThreshold, Logger log)
            : _verticalFusionTileThreshold(verticalFusionTileThreshold), _log(log) {
    }
    SmallVector<OutliningInstance> getOutliningInstances(mlir::func::FuncOp mainFunction);

private:
    // checks for supported patterns which will be added with root op
    bool isProcessInputOp(mlir::Operation* op);
    bool isConcatWithOutlinedInputs(mlir::Operation* op);
    bool isProcessOutputOp(mlir::Operation* op);

    // recursively process operations on the input, add supported ops to the outlining instance
    void processInputsRecursively(mlir::Operation& op, OpOrderedSet& storedOperations);
    // add operation with inputs and outputs to outlining instance
    void processOperation(mlir::Operation& op, OpOrderedSet& storedOperations);
    // recursively process operations on the output, add supported ops to the outlining instance
    void processOutputsRecursively(mlir::Operation& op, OpOrderedSet& storedOperations);

    // Move storage op to instance
    void moveOpsToInstance(OpOrderedSet& instanceOps, SmallVector<OpOrderedSet>& instances, bool target = false);
    // Place concat/view-only helpers with the unique VF consumer without merging compute instances.
    void placeConcatViewProducersWithConsumers(SmallVector<OpOrderedSet>& instances);
    void placeSharedProducersWithConsumers(mlir::func::FuncOp mainFunction, SmallVector<OpOrderedSet>& instances);
    void placeSlicesWithConsumers(SmallVector<OpOrderedSet>& instances);
    // Convert stored operations to outlining instance
    void createOutliningInstanceFromStorage(ValueOrderedSet& storedInputs, ValueOrderedSet& storedOutputs,
                                            OpOrderedSet& storedOperations, SmallVector<OutliningInstance>& instances);

private:
    mlir::DenseSet<mlir::Operation*> _outlinedOperations;
    // Thresholds for outlining, avoid creating very small functions
    size_t _verticalFusionTileThreshold;
    Logger _log;
};

bool isSupportedOutliningViewOp(mlir::Operation* op) {
    return mlir::isa<VPU::QuantizeCastOp, VPU::ShapeCastOp, VPU::AffineReshapeOp, VPU::ReshapeOp, VPU::PermuteCastOp>(
            op);
}

bool isSupportedSliceTensorType(mlir::Operation* op) {
    const auto isStaticTensor = [](mlir::Type type) {
        const auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(type);
        return tensor != nullptr && tensor.hasStaticShape();
    };
    return llvm::all_of(op->getOperandTypes(), isStaticTensor) && llvm::all_of(op->getResultTypes(), isStaticTensor);
}

mlir::DenseMap<mlir::Operation*, size_t> getOutliningInstanceIndices(ArrayRef<OpOrderedSet> instances) {
    mlir::DenseMap<mlir::Operation*, size_t> instanceIndices;
    for (const auto& [index, instance] : instances | indexed) {
        for (auto op : instance) {
            instanceIndices[op] = index;
        }
    }
    return instanceIndices;
}

bool canMoveOpsToOutliningInstance(const mlir::DenseSet<mlir::Operation*>& movedOps, size_t targetIndex,
                                   const mlir::DenseMap<mlir::Operation*, size_t>& instanceIndices) {
    for (auto op : movedOps) {
        // Input producers outside movedOps must belong to the target instance or an earlier instance.
        // Block arguments need no producer check.
        for (auto operand : op->getOperands()) {
            auto parent = operand.getDefiningOp();
            if (parent != nullptr && !movedOps.contains(parent) &&
                (!instanceIndices.contains(parent) || instanceIndices.lookup(parent) > targetIndex)) {
                return false;
            }
        }
        // Users outside movedOps must belong to the target instance or a later instance.
        // Function returns need no instance check.
        for (auto user : op->getUsers()) {
            if (!movedOps.contains(user) && !mlir::isa<mlir::func::ReturnOp>(user) &&
                (!instanceIndices.contains(user) || instanceIndices.lookup(user) < targetIndex)) {
                return false;
            }
        }
    }
    return true;
}

void moveOpsToOutliningInstance(const mlir::DenseSet<mlir::Operation*>& movedOps, size_t targetIndex,
                                SmallVector<OpOrderedSet>& instances,
                                mlir::DenseMap<mlir::Operation*, size_t>& instanceIndices) {
    auto& target = instances[targetIndex];
    for (auto op : movedOps) {
        const auto erasedCount = instances[instanceIndices.lookup(op)].erase(op);
        VPUX_THROW_UNLESS(erasedCount == 1, "Failed to remove operation at '{0}' from its source outlining instance",
                          op->getLoc());
        target.insert(op);
        instanceIndices[op] = targetIndex;
    }
}

bool isSupportedSkipOp(mlir::Operation* op) {
    // TODO: E#140556 include more view ops
    return mlir::isa<VPU::QuantizeCastOp, VPU::ShapeCastOp, VPU::AffineReshapeOp, VPU::PermuteCastOp, VPU::ExpandOp>(
            op);
}

mlir::Operation* trySearchForRootOp(mlir::Operation* op) {
    if (!isSupportedSkipOp(op)) {
        return nullptr;
    }
    if (!op->getResult(0).hasOneUse()) {
        return nullptr;
    }
    return *op->getResult(0).getUsers().begin();
}

bool VFOutliningSplitter::isProcessInputOp(mlir::Operation* op) {
    if (op == nullptr) {
        return false;
    }

    // Returning such a view from another function would force a DDR2DDR copy of the whole argument.
    // Views shared by several compute consumers are excluded: duplication would multiply DDR reads.
    if (VPU::isDuplicableFunctionArgumentViewOp(op)) {
        return true;
    }

    if (mlir::isa<VPU::SliceOp>(op)) {
        return isProcessInputOp(op->getOperand(0).getDefiningOp());
    }

    if (VPU::isConstOperandOp(op)) {
        return true;
    }

    if (_outlinedOperations.find(op) != _outlinedOperations.end()) {
        return false;
    }

    if (auto tryOp = trySearchForRootOp(op)) {
        // Do no add 'ViewOp -> Return' to current outlining instance
        return !mlir::isa<mlir::func::ReturnOp>(tryOp);
    }

    // TODO: E#140556 generic view ops
    if (mlir::isa<VPU::SliceOp>(op)) {
        // Only add 'BlockArg -> Slice' to current outlining instance
        return mlir::isa<mlir::BlockArgument>(op->getOperand(0));
    }

    return false;
}

bool VFOutliningSplitter::isConcatWithOutlinedInputs(mlir::Operation* op) {
    if (!mlir::isa<VPU::ConcatOp>(op)) {
        return false;
    }
    for (auto operand : op->getOperands()) {
        auto parentOp = operand.getDefiningOp();
        if (parentOp == nullptr) {
            continue;
        }
        if (_outlinedOperations.contains(parentOp)) {
            continue;
        }
        return false;
    }
    return true;
}

bool VFOutliningSplitter::isProcessOutputOp(mlir::Operation* op) {
    // skip supported ops, search for root op
    while (auto tryOp = trySearchForRootOp(op)) {
        if (mlir::isa<mlir::func::ReturnOp>(tryOp)) {
            return true;
        }
        op = tryOp;
    }

    // TODO: E#140556 generic view ops
    if (mlir::isa<VPU::SliceOp>(op)) {
        // 'BlockArg -> Slice' case handled in 'isProcessInputOp'
        if (mlir::isa<mlir::BlockArgument>(op->getOperand(0))) {
            return false;
        }
        if (op->getOperand(0).getDefiningOp<VPU::ConcatOp>() != nullptr) {
            // 'Concat -> Slice' or 'Concat -> Concat' patterns will
            // be processed recursively
            for (auto userOp : op->getOperand(0).getUsers()) {
                if (!mlir::isa<VPU::SliceOp, VPU::ConcatOp>(userOp)) {
                    // slice input has other uses, do not process
                    return false;
                }
            }
        }
        return true;
    }
    return false;
}

void VFOutliningSplitter::processOperation(mlir::Operation& op, OpOrderedSet& storedOperations) {
    if (storedOperations.find(&op) != storedOperations.end()) {
        return;
    }
    storedOperations.insert(&op);
    _outlinedOperations.insert(&op);
}

void VFOutliningSplitter::processInputsRecursively(mlir::Operation& op, OpOrderedSet& storedOperations) {
    // recursively add supported ops to the outlining instance
    for (auto operand : op.getOperands()) {
        auto parentOp = operand.getDefiningOp();
        if (parentOp == nullptr) {
            continue;
        }
        if (isProcessInputOp(parentOp)) {
            processInputsRecursively(*parentOp, storedOperations);
            processOperation(*parentOp, storedOperations);
        }
    }
}

void VFOutliningSplitter::processOutputsRecursively(mlir::Operation& op, OpOrderedSet& storedOperations) {
    // recursively add supported ops to the outlining instance
    mlir::SmallVector<mlir::Operation*> stepOps;
    for (auto result : op.getResults()) {
        for (auto userOp : result.getUsers()) {
            if (_outlinedOperations.find(userOp) != _outlinedOperations.end()) {
                continue;
            }
            if (isProcessOutputOp(userOp)) {
                stepOps.push_back(userOp);
            } else if (isConcatWithOutlinedInputs(userOp)) {
                stepOps.push_back(userOp);
            }
        }
    }
    // BFS to preserve order of operations
    for (auto stepOp : stepOps) {
        processOperation(*stepOp, storedOperations);
        processOutputsRecursively(*stepOp, storedOperations);
    }
}

void VFOutliningSplitter::createOutliningInstanceFromStorage(ValueOrderedSet& storedInputs,
                                                             ValueOrderedSet& storedOutputs,
                                                             OpOrderedSet& storedOperations,
                                                             SmallVector<OutliningInstance>& instances) {
    auto currentSlice = IRSlice();
    for (auto op : storedOperations) {
        currentSlice.operations.push_back(op);
    }

    for (auto operand : llvm::make_early_inc_range(storedInputs)) {
        if (storedOutputs.find(operand) != storedOutputs.end()) {
            storedInputs.erase(operand);
        }
    }

    for (auto operand : llvm::make_early_inc_range(storedOutputs)) {
        const auto hasOutsideUser = llvm::any_of(operand.getUsers(), [&](mlir::Operation* op) {
            return storedOperations.find(op) == storedOperations.end();
        });
        if (!hasOutsideUser) {
            storedOutputs.erase(operand);
        } else if (mlir::isa<VPU::SparseTensorType>(operand.getType())) {
            // TODO: E#140551 support GroupSparseTensorOp as function arg
            return;
        } else if (auto constOp = operand.getDefiningOp<Const::DeclareOp>()) {
            if (Const::hasSparsifyTransformation(constOp)) {
                // If a constant op has sparsify transformation, its user must be the VPU.GroupSparseTensor op
                // TODO: E#173628 duplicating the Const::DeclareOp and VPU.GroupSparseTensorOp for function outlining
                return;
            }
        }
    }

    for (auto inputs : storedInputs) {
        currentSlice.inputs.push_back(inputs);
    }
    for (auto outputs : storedOutputs) {
        currentSlice.outputs.push_back(outputs);
    }

    if (currentSlice.operations.empty() || currentSlice.inputs.empty() || currentSlice.outputs.empty()) {
        _log.error("At least one instance has no outputs values, which results in an empty function");
        return;
    }

    // stored ops moved into outlined instance
    storedInputs.clear();
    storedOutputs.clear();
    storedOperations.clear();
    instances.push_back(OutliningInstance{std::move(currentSlice)});
}

void VFOutliningSplitter::moveOpsToInstance(OpOrderedSet& instanceOps, SmallVector<OpOrderedSet>& instances,
                                            bool target) {
    if (!target) {
        // check if only skip ops in instance
        const auto onlySkipOps = llvm::all_of(instanceOps, [&](mlir::Operation* op) {
            return isSupportedSkipOp(op);
        });

        // try to add ops to parent instances
        if (onlySkipOps) {
            auto firstOp = *instanceOps.begin();
            if (auto parentOp = firstOp->getOperand(0).getDefiningOp()) {
                for (auto& instance : instances) {
                    if (instance.find(parentOp) != instance.end()) {
                        // found parent instance
                        instance.insert(instanceOps.begin(), instanceOps.end());
                        instanceOps.clear();
                        return;
                    }
                }
            }
        }
    }

    // move to new instance
    instances.push_back(instanceOps);
    instanceOps.clear();
}

void VFOutliningSplitter::placeConcatViewProducersWithConsumers(SmallVector<OpOrderedSet>& instances) {
    // Move one concat and its view graph into the unique VF consumer to expose inputs to local copy optimization.
    // Compute producers and intervening VF instances remain separate; no computation or DMA is removed here.
    // Expand and Slice are deliberately excluded: only metadata-only casts/reshapes can cross instances here.
    auto instanceIndices = getOutliningInstanceIndices(instances);

    for (const auto sourceIndex : irange(instances.size())) {
        auto& source = instances[sourceIndex];
        VPU::ConcatOp concatOp = nullptr;
        // Require exactly one Concat and otherwise only supported casts or reshapes.
        // Handle Concat separately to save the operation and reject a second Concat; the null check below rejects none.
        const auto isConcatViewHelper = llvm::all_of(source, [&](mlir::Operation* op) {
            if (auto concat = mlir::dyn_cast<VPU::ConcatOp>(op)) {
                if (concatOp != nullptr) {
                    return false;
                }
                concatOp = concat;
                return true;
            }
            return isSupportedOutliningViewOp(op);
        });
        if (!isConcatViewHelper || concatOp == nullptr) {
            continue;
        }

        // Do not move this Concat if another Concat uses the same input.
        const auto hasParallelConcat = llvm::any_of(concatOp.getInputs(), [&](mlir::Value input) {
            return llvm::any_of(input.getUsers(), [&](mlir::Operation* user) {
                return user != concatOp && mlir::isa<VPU::ConcatOp>(user);
            });
        });
        if (hasParallelConcat) {
            continue;
        }

        // Follow the Concat output through supported views to one VF consumer.
        // Do not move it if the output is returned or used by another compute operation.
        mlir::DenseSet<mlir::Operation*> movedOps;
        SmallVector<mlir::Operation*> worklist{concatOp};
        VPU::VerticalFusionOp consumer = nullptr;
        bool legal = true;
        while (!worklist.empty() && legal) {
            auto op = worklist.pop_back_val();
            if (!movedOps.insert(op).second) {
                continue;
            }
            for (auto user : op->getUsers()) {
                if (auto vfOp = mlir::dyn_cast<VPU::VerticalFusionOp>(user)) {
                    if (consumer != nullptr && consumer != vfOp) {
                        legal = false;
                        break;
                    }
                    consumer = vfOp;
                } else if (isSupportedOutliningViewOp(user) && user->getBlock() == concatOp->getBlock()) {
                    worklist.push_back(user);
                } else {
                    legal = false;
                    break;
                }
            }
        }
        if (!legal || consumer == nullptr || !instanceIndices.contains(consumer)) {
            continue;
        }
        const auto targetIndex = instanceIndices.lookup(consumer);
        // Only move the Concat to a later instance.
        if (targetIndex <= sourceIndex) {
            continue;
        }

        // Also move supported input views from the source instance.
        // Leave compute operations in their original instances.
        worklist.assign(movedOps.begin(), movedOps.end());
        while (!worklist.empty()) {
            auto op = worklist.pop_back_val();
            for (auto operand : op->getOperands()) {
                auto parent = operand.getDefiningOp();
                if (parent != nullptr && source.find(parent) != source.end() && isSupportedOutliningViewOp(parent) &&
                    !VPU::isDuplicableFunctionArgumentViewOp(parent) && movedOps.insert(parent).second) {
                    worklist.push_back(parent);
                }
            }
        }
        // Skip the move if the source instance contains views unrelated to the Concat.
        if (!llvm::all_of(source, [&](mlir::Operation* op) {
                return movedOps.contains(op);
            })) {
            continue;
        }

        if (!canMoveOpsToOutliningInstance(movedOps, targetIndex, instanceIndices)) {
            continue;
        }

        moveOpsToOutliningInstance(movedOps, targetIndex, instances, instanceIndices);
        _log.trace("Placed concat/view helper with VF consumer at '{0}'", consumer->getLoc());
    }

    llvm::erase_if(instances, [](const OpOrderedSet& instance) {
        return instance.empty();
    });
}

// Move untiled shared producers into the first consumer instance.
// Merge instances from the first consumer through the last, without copying operations.
void VFOutliningSplitter::placeSharedProducersWithConsumers(mlir::func::FuncOp mainFunction,
                                                            SmallVector<OpOrderedSet>& instances) {
    // Require no regions, no memory effects, one statically shaped result, and no tiling.
    // Dependency order is checked separately before moving.
    const auto isMovable = [](mlir::Operation* op) {
        if (op->getNumRegions() != 0 || !mlir::isMemoryEffectFree(op) || op->getNumResults() != 1) {
            return false;
        }
        const auto type = mlir::dyn_cast<NDTypeInterface>(op->getResult(0).getType());
        if (type == nullptr || !type.getShape().isStatic()) {
            return false;
        }
        if (auto tiling = op->getAttrOfType<mlir::ArrayAttr>("tilingStrategy")) {
            return llvm::all_of(parseIntArrayAttr<int64_t>(tiling), [](int64_t tiles) {
                return tiles == 1;
            });
        }
        return true;
    };

    auto instanceIndices = getOutliningInstanceIndices(instances);

    for (auto& producer : mainFunction.getOps()) {
        // Start from movable compute producers in known instances, not constants, Concat, or supported views.
        // Constant sharing alone must not trigger instance merging; eligible constants can be collected as parents.
        // Concat placement uses placeConcatViewProducersWithConsumers instead of this shared-producer merge policy.
        // Supported views are followed from the producer to find consumers, rather than used as starting producers.
        // Duplicable argument views are copied into each consumer instance and need no merging. An argument-view
        // Slice shared by several compute consumers is not duplicable and acts as a merge producer here, so its
        // consumers end up in one instance sharing a single DDR2CMX load of the slice data.
        if (!instanceIndices.contains(&producer) || mlir::isa<Const::DeclareOp, VPU::ConcatOp>(&producer) ||
            isSupportedOutliningViewOp(&producer) || VPU::isDuplicableFunctionArgumentViewOp(&producer) ||
            !isMovable(&producer)) {
            continue;
        }
        const auto sourceIndex = instanceIndices.lookup(&producer);
        mlir::DenseSet<mlir::Operation*> movedOps;
        mlir::DenseSet<mlir::Operation*> consumers;
        SmallVector<mlir::Operation*> worklist{&producer};
        bool legal = true;
        // Follow movable supported views and collect the remaining users as consumers.
        // Ignore function returns; reject users that do not belong to a known instance.
        while (!worklist.empty() && legal) {
            auto op = worklist.pop_back_val();
            if (!movedOps.insert(op).second) {
                continue;
            }
            for (auto user : op->getUsers()) {
                if (mlir::isa<mlir::func::ReturnOp>(user)) {
                    continue;
                }
                if (!instanceIndices.contains(user)) {
                    legal = false;
                    break;
                }
                if (isSupportedOutliningViewOp(user) && isMovable(user)) {
                    worklist.push_back(user);
                } else {
                    consumers.insert(user);
                }
            }
        }
        // Only handle producers shared by at least two distinct consumer operations.
        if (!legal || consumers.size() < 2) {
            continue;
        }

        // Find the first and last instances containing consumers.
        size_t firstConsumer = instances.size();
        size_t lastConsumer = 0;
        for (auto consumer : consumers) {
            const auto index = instanceIndices.lookup(consumer);
            firstConsumer = std::min(firstConsumer, index);
            lastConsumer = std::max(lastConsumer, index);
        }
        // Require all consumers to be in later instances; the earliest consumer instance is the move destination.
        // Restrict this optimization to destinations already containing a VF, even if a later consumer contains one.
        // This VF requirement limits the merge policy, not dependency legality; non-VF destinations are not attempted.
        if (firstConsumer <= sourceIndex || !llvm::any_of(instances[firstConsumer], [](mlir::Operation* op) {
                return mlir::isa<VPU::VerticalFusionOp>(op);
            })) {
            continue;
        }

        // Also collect movable parents from the producer's instance, excluding Concat.
        // Only collect parents whose users are already being moved or are function returns.
        worklist.assign(movedOps.begin(), movedOps.end());
        while (!worklist.empty()) {
            auto op = worklist.pop_back_val();
            for (auto operand : op->getOperands()) {
                auto parent = operand.getDefiningOp();
                if (parent == nullptr || movedOps.contains(parent) || !instanceIndices.contains(parent) ||
                    instanceIndices.lookup(parent) != sourceIndex || mlir::isa<VPU::ConcatOp>(parent) ||
                    !isMovable(parent)) {
                    continue;
                }
                if (llvm::all_of(parent->getUsers(), [&](mlir::Operation* user) {
                        return movedOps.contains(user) || mlir::isa<mlir::func::ReturnOp>(user);
                    })) {
                    movedOps.insert(parent);
                    worklist.push_back(parent);
                }
            }
        }

        // Skip the move if dependency order would break.
        if (!canMoveOpsToOutliningInstance(movedOps, firstConsumer, instanceIndices)) {
            continue;
        }

        // Consumers share a producer, but unrelated compute can appear between their instances.
        // Merging includes every instance from the first consumer to the last, not just the consumers.
        // Recheck the whole range after earlier merges: reject unrelated compute, but allow consumer output processing.
        if (firstConsumer != lastConsumer) {
            // Track consumers and allowed operations that process their outputs, in order.
            mlir::DenseSet<mlir::Operation*> dependentOps;
            const auto isLocalConsumerGroup = llvm::all_of(irange(firstConsumer, lastConsumer + 1), [&](size_t index) {
                return llvm::all_of(instances[index], [&](mlir::Operation* op) {
                    if (movedOps.contains(op)) {
                        return true;
                    }
                    // Extend the chain only through untiled, side-effect-free operations; handle Concat separately.
                    const auto isDependent = isMovable(op) && !mlir::isa<VPU::ConcatOp>(op) &&
                                             llvm::any_of(op->getOperands(), [&](mlir::Value operand) {
                                                 return dependentOps.contains(operand.getDefiningOp());
                                             });
                    // Argument views duplicated into consumer instances (including Slice) stay with their consumer.
                    if (!consumers.contains(op) && !isSupportedOutliningViewOp(op) &&
                        !VPU::isDuplicableFunctionArgumentViewOp(op) && !mlir::isa<Const::DeclareOp>(op) &&
                        !isDependent) {
                        return false;
                    }
                    if (llvm::any_of(op->getOperands(), [&](mlir::Value operand) {
                            auto parent = operand.getDefiningOp();
                            // Reading the same constant does not make one consumer depend on another.
                            if (parent == nullptr || movedOps.contains(parent) || !instanceIndices.contains(parent) ||
                                mlir::isa<Const::DeclareOp>(parent)) {
                                return false;
                            }
                            // Operations duplicated into several instances keep only the last index; a parent
                            // already present in this instance is a local dependency, not a cross-instance read.
                            if (instances[index].find(parent) != instances[index].end()) {
                                return false;
                            }
                            const auto parentIndex = instanceIndices.lookup(parent);
                            // Two consumers may share an input, but one may also need the other's output.
                            // Keep such stages separate instead of merging just because of the shared input.
                            // For a result read from another instance in this range, the source must be tracked,
                            // and the reader must process consumer outputs, not be another direct consumer.
                            return parentIndex >= firstConsumer && parentIndex <= lastConsumer &&
                                   parentIndex != index && (consumers.contains(op) || !dependentOps.contains(parent));
                        })) {
                        return false;
                    }
                    if (consumers.contains(op) || isDependent) {
                        dependentOps.insert(op);
                    }
                    return true;
                });
            });
            if (!isLocalConsumerGroup) {
                continue;
            }
        }

        // Keep at least one nonempty instance outside the merged consumer range.
        // Operations being moved do not count because the source instance may become empty.
        const auto hasOtherInstance = llvm::any_of(instances | indexed, [&](const auto& indexedInstance) {
            if (indexedInstance.index() >= firstConsumer && indexedInstance.index() <= lastConsumer) {
                return false;
            }
            return llvm::any_of(indexedInstance.value(), [&](mlir::Operation* op) {
                return !movedOps.contains(op);
            });
        });
        if (!hasOtherInstance) {
            continue;
        }

        // Move the producer group into the first consumer instance, then merge through the last consumer.
        // Include all operations in the instances between consumers, not just the consumers themselves.
        moveOpsToOutliningInstance(movedOps, firstConsumer, instances, instanceIndices);
        auto& target = instances[firstConsumer];
        for (auto index = firstConsumer + 1; index <= lastConsumer; ++index) {
            for (auto op : instances[index]) {
                target.insert(op);
                instanceIndices[op] = firstConsumer;
            }
            instances[index].clear();
        }
        _log.trace("Kept shared producer at '{0}' with its consumers", producer.getLoc());
    }

    // Remove instances emptied by moving producers or merging consumers.
    llvm::erase_if(instances, [](const OpOrderedSet& instance) {
        return instance.empty();
    });
}

void VFOutliningSplitter::placeSlicesWithConsumers(SmallVector<OpOrderedSet>& instances) {
    // {{op, newPlacementInstanceIdx}}: used to record where to relocate the operation
    using OpRelocationMap = OpOrderedMap<size_t>;
    // The shared index records the last instance containing each operation.
    auto instanceIndices = getOutliningInstanceIndices(instances);
    // Operations belonging to multiple instances are excluded from relocation.
    mlir::DenseSet<mlir::Operation*> opsInMultipleInstances;
    // {{Slice.getSource(), sliceOp}}: used to record the slice and its sourceOp
    ValueOrderedMap<SmallVector<VPU::SliceOp>> slicesBySource;

    // Record the original slice ops and their source map and their original instance index
    for (const auto& [index, instance] : instances | indexed) {
        for (auto op : instance) {
            if (instanceIndices.lookup(op) != index) {
                opsInMultipleInstances.insert(op);
            }
            if (auto slice = mlir::dyn_cast<VPU::SliceOp>(op)) {
                if (isSupportedSliceTensorType(op)) {
                    slicesBySource[slice.getSource()].push_back(slice);
                }
            }
        }
    }

    // Try to move SliceOp and its consumer view operations
    // 1. If the sliceOp and view chain consumers are in the same instance, relocate sliceOp and its view chain to that
    // instance
    // 2. If the sliceOp and view chain consumers are in different instance, reject to relocation.
    const auto tryPlanSliceWithConsumerViews = [&](VPU::SliceOp slice, OpRelocationMap& relocationPlan) {
        if (opsInMultipleInstances.contains(slice)) {
            return;
        }
        OpOrderedSet sliceAndConsumerViews;
        SmallVector<mlir::Operation*> worklist{slice};
        std::optional<size_t> targetIndex;
        while (!worklist.empty()) {
            auto op = worklist.pop_back_val();
            if (!sliceAndConsumerViews.insert(op).second) {
                continue;
            }
            for (auto user : op->getUsers()) {
                if (user->getBlock() != slice->getBlock() || !instanceIndices.contains(user) ||
                    opsInMultipleInstances.contains(user)) {
                    return;
                }
                if (isSupportedOutliningViewOp(user) && isSupportedSliceTensorType(user)) {
                    worklist.push_back(user);
                    continue;
                }
                // If users are in differnet instance, early return
                const auto userInstanceIdx = instanceIndices.lookup(user);
                if (targetIndex.has_value() && targetIndex.value() != userInstanceIdx) {
                    return;
                }
                targetIndex = userInstanceIdx;
            }
        }
        const auto sourceIndex = instanceIndices.lookup(slice);
        if (!targetIndex.has_value() || targetIndex.value() <= sourceIndex) {
            return;
        }
        if (llvm::any_of(sliceAndConsumerViews, [&](mlir::Operation* op) {
                return instanceIndices.lookup(op) > targetIndex.value() ||
                       (relocationPlan.count(op) != 0 && relocationPlan.at(op) != targetIndex.value());
            })) {
            return;
        }
        // Record the relocation plan for sliceOp and its consumer view
        for (auto op : sliceAndConsumerViews) {
            relocationPlan[op] = targetIndex.value();
        }
    };

    // If the SliceOp producer operation's consumers are all in the same instance, move producer operations to the same
    // instance where their consumers belong to
    const auto extendPlanWithExclusiveProducerViews = [&](OpRelocationMap& relocationPlan) {
        OpOrderedSet producerViews;
        SmallVector<mlir::Operation*> worklist;
        for (const auto& [op, targetIndex] : relocationPlan) {
            worklist.push_back(op);
        }
        while (!worklist.empty()) {
            auto op = worklist.pop_back_val();
            for (auto operand : op->getOperands()) {
                auto parent = operand.getDefiningOp();
                if (parent != nullptr && parent->getBlock() == op->getBlock() && instanceIndices.contains(parent) &&
                    !opsInMultipleInstances.contains(parent) && isSupportedOutliningViewOp(parent) &&
                    isSupportedSliceTensorType(parent) && producerViews.insert(parent).second) {
                    worklist.push_back(parent);
                }
            }
        }
        // Decide user destinations before considering each producer view.
        for (auto op : llvm::reverse(producerViews)) {
            if (relocationPlan.count(op) != 0) {
                continue;
            }
            std::optional<size_t> targetIndex;
            bool exclusive = true;
            for (auto user : op->getUsers()) {
                auto newPlacement = relocationPlan.find(user);
                if (newPlacement == relocationPlan.end() ||
                    (targetIndex.has_value() && targetIndex.value() != newPlacement->second)) {
                    exclusive = false;
                    break;
                }
                targetIndex = newPlacement->second;
            }
            if (exclusive && targetIndex.has_value() && instanceIndices.lookup(op) <= targetIndex.value()) {
                relocationPlan[op] = targetIndex.value();
            }
        }
    };

    const auto isInsideInstance = [&instances](mlir::Operation* op, size_t index, const OpRelocationMap& relocationPlan,
                                               bool applyOpRelocationMap) {
        auto newPlacement = relocationPlan.find(op);
        if (applyOpRelocationMap && newPlacement != relocationPlan.end()) {
            return newPlacement->second == index;
        }
        return instances[index].find(op) != instances[index].end();
    };

    // Accept when each operand is a block argument, available inside the planned destination instance, or produced
    // in an earlier instance, and every user belongs to the same destination instance after applying the plan.
    // Unlike general dependency-order validation, Slice relocation forbids external users and supports multiple
    // targets.
    const auto validateRelocationPlan = [&](const OpRelocationMap& relocationPlan) {
        const auto getNewInstanceIdx = [&](mlir::Operation* op) -> std::optional<size_t> {
            auto newPlacement = relocationPlan.find(op);
            if (newPlacement != relocationPlan.end()) {
                return newPlacement->second;
            }
            auto index = instanceIndices.find(op);
            return index == instanceIndices.end() ? std::nullopt : std::optional<size_t>(index->second);
        };
        for (const auto& [op, targetIndex] : relocationPlan) {
            for (auto operand : op->getOperands()) {
                auto parent = operand.getDefiningOp();
                if (parent == nullptr) {
                    continue;
                }
                auto index = getNewInstanceIdx(parent);
                if (!isInsideInstance(parent, targetIndex, relocationPlan, true) &&
                    (!index.has_value() || index.value() > targetIndex)) {
                    return false;
                }
            }
            for (auto user : op->getUsers()) {
                auto index = getNewInstanceIdx(user);
                if (!index.has_value() || index.value() != targetIndex) {
                    return false;
                }
            }
        }
        return true;
    };

    // Find the instance output buffer and calculate the amount of data transfering at the function return boundary
    const auto getBoundaryOutputBytes = [&](const OpRelocationMap& relocationPlan,
                                            bool applyOpRelocationMap) -> std::optional<Byte> {
        mlir::DenseSet<size_t> affectedInstanceIdx;
        for (const auto& [op, targetIndex] : relocationPlan) {
            affectedInstanceIdx.insert(instanceIndices.lookup(op));
            affectedInstanceIdx.insert(targetIndex);
        }
        Byte bytes(0);
        for (auto index : affectedInstanceIdx) {
            ValueOrderedSet outputs;
            const auto collectOutputs = [&](mlir::Operation* op) {
                for (auto result : op->getResults()) {
                    if (llvm::any_of(result.getUsers(), [&](mlir::Operation* user) {
                            return !isInsideInstance(user, index, relocationPlan, applyOpRelocationMap);
                        })) {
                        outputs.insert(result);
                    }
                }
            };
            for (auto op : instances[index]) {
                if (isInsideInstance(op, index, relocationPlan, applyOpRelocationMap)) {
                    collectOutputs(op);
                }
            }
            if (applyOpRelocationMap) {
                for (const auto& [op, targetIndex] : relocationPlan) {
                    if (targetIndex == index && instanceIndices.lookup(op) != index) {
                        collectOutputs(op);
                    }
                }
            }
            for (auto output : outputs) {
                const auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(output.getType());
                if (tensor == nullptr || !tensor.hasStaticShape()) {
                    return std::nullopt;
                }
                if (auto constant = output.getDefiningOp<Const::DeclareOp>()) {
                    if (Const::hasSparsifyTransformation(constant)) {
                        return std::nullopt;
                    }
                }
                bytes += mlir::cast<NDTypeInterface>(tensor).getTotalAllocSize();
            }
        }
        return bytes;
    };

    // Evaluate each source group against the current partitioning
    for (const auto& [source, slices] : slicesBySource) {
        // 1. Plan eligible Slices and output views for their consumer instances, without moving consumers.
        OpRelocationMap relocationPlan;
        for (auto slice : slices) {
            tryPlanSliceWithConsumerViews(slice, relocationPlan);
        }
        if (relocationPlan.empty()) {
            continue;
        }

        // 2. Extend the plan with input views whose users are all planned for one target instance.
        extendPlanWithExclusiveProducerViews(relocationPlan);

        // 3. Validate dependencies under the complete plan, without changing instance.
        // Reject the group if an operand is unavailable or a planned operation has an external user.
        if (!validateRelocationPlan(relocationPlan)) {
            _log.trace("Kept slice group at '{0}': unavailable operand or external user", source.getLoc());
            continue;
        }

        // 4. Compare boundary output allocation bytes for the whole group, not individual Slices.
        // Reject unsupported estimates or an increase; equal sizes are accepted.
        const auto boundaryBytesBefore = getBoundaryOutputBytes(relocationPlan, /*applyOpRelocationMap=*/false);
        const auto boundaryBytesAfter = getBoundaryOutputBytes(relocationPlan, /*applyOpRelocationMap=*/true);
        if (!boundaryBytesBefore.has_value() || !boundaryBytesAfter.has_value() ||
            boundaryBytesAfter.value() > boundaryBytesBefore.value()) {
            _log.trace("Kept slice group at '{0}': unsupported or larger output boundary", source.getLoc());
            continue;
        }

        // Equal bytes: move only if the new output left in the source instance is a compute result.
        // A compute op writes its result directly into the output buffer; returning a view or Slice result needs an
        // extra DDR2DDR copy into the output buffer.
        //
        // Reject example (the copy is only merged, not removed):
        //   vf1: %view = AffineReshape(%arg)        // used by both Slices, stays in vf1
        //        %a = Slice %view [0, 0, 0, 0]      // 12 MB, consumed by vf2
        //        %b = Slice %view [0, 0, 8192, 0]   // 12 MB, consumed by vf3
        //   before: vf1 returns %a, %b -> two 12 MB copies， using two DMA ports in parallel
        //   after:  vf1 returns %view  -> one 24 MB copy, using one DMA port
        //
        // Accept example (the copy is removed):
        //   vf1: %full = SoftMax(%arg)
        //        %a = Slice %full [0, 0, 0, 0]      // consumed by vf2
        //        %b = Slice %full [0, 8, 0, 0]      // consumed by vf3
        //   before: vf1 returns %a, %b -> two copies
        //   after:  vf1 returns %full  -> SoftMax writes directly into the output buffer, no DDR2DDR copy
        if (boundaryBytesAfter.value() == boundaryBytesBefore.value()) {
            const auto remainingOutputNeedsCopy = llvm::any_of(relocationPlan, [&](const auto& placement) {
                return llvm::any_of(placement.first->getOperands(), [&](mlir::Value operand) {
                    auto producer = operand.getDefiningOp();
                    if (producer == nullptr || relocationPlan.count(producer) != 0) {
                        return false;
                    }
                    return instanceIndices.count(producer) != 0 &&
                           (isSupportedOutliningViewOp(producer) || mlir::isa<VPU::SliceOp>(producer));
                });
            });
            if (remainingOutputNeedsCopy) {
                _log.trace("Kept slice group at '{0}': no boundary copy removed", source.getLoc());
                continue;
            }
        }

        // 5. Commit the validated plan by target instance and update the current instance indices.
        std::map<size_t, mlir::DenseSet<mlir::Operation*>> opsByDestination;
        for (const auto& [op, targetIndex] : relocationPlan) {
            opsByDestination[targetIndex].insert(op);
        }
        for (const auto& [targetIndex, movedOps] : opsByDestination) {
            moveOpsToOutliningInstance(movedOps, targetIndex, instances, instanceIndices);
        }
        _log.trace("Placed slice group at '{0}' with consumers; boundary bytes {1} -> {2}", source.getLoc(),
                   boundaryBytesBefore.value(), boundaryBytesAfter.value());
    }
    // Remove empty instances only after all groups are processed.
    llvm::erase_if(instances, [](const OpOrderedSet& instance) {
        return instance.empty();
    });
}

SmallVector<OutliningInstance> VFOutliningSplitter::getOutliningInstances(mlir::func::FuncOp netFunc) {
    // High level overview:
    // Walk though operations in IR and add them to stored ops with inputs and outputs
    // Recursively add supported inputs and outputs for the operations to storage.
    // If outlining instance was found (vertical fusion operation satisfying tile threshold),
    // outlining instance need to be created, creating outlining instance can have 3 cases:

    // CASE1. There are some operation stored and current operation is vertical fusion outlining instance
    //          1. Create outlining instance for the stored operations
    //          2. Add VF operation to storage, recursively add supported input and output ops
    //          3. Create outlining instance for the VF operation

    // CASE3. Current operation is vertical fusion outlining instance
    //          1. Add VF operation to storage, recursively add supported input and output ops
    //          2. Create outlining instance for the VF operation

    // CASE2. ReturnOp is reached in the main function:
    //          1. Recursively add supported input operations to the ReturnOp
    //          2. If there are any operations stored - create outlining instance for the last operations.

    SmallVector<OpOrderedSet> opInstances;
    OpOrderedSet instanceOps;

    const auto isOpInCurrentOutliningInstance = [&](mlir::Operation* op) {
        return instanceOps.find(op) != instanceOps.end();
    };

    const auto isParallelConcatInput = [&](mlir::Operation* op, bool tiledOnMultiDims) {
        /*                          ... ...  Op
                                      \  |  /  \
        Check for pattern:      ...    Concat  Concat
                                  \    /
                                   VFOp
        */
        // parallel concat sequences can be well optimized, but require:
        // "producers and consumers in the same function"
        // TODO: E#140555 optimize concat across functions
        const bool vfOpInStorage = isOpInCurrentOutliningInstance(op);
        for (auto input : op->getOperands()) {
            if (auto concatOp = input.getDefiningOp<VPU::ConcatOp>()) {
                const bool concatOpInStorage = isOpInCurrentOutliningInstance(concatOp);
                for (auto concatInput : concatOp.getInputs()) {
                    for (auto user : concatInput.getUsers()) {
                        if (user == concatOp || !mlir::isa_and_nonnull<VPU::ConcatOp>(user)) {
                            continue;
                        }
                        if (!tiledOnMultiDims && vfOpInStorage == concatOpInStorage &&
                            concatOpInStorage == isOpInCurrentOutliningInstance(user)) {
                            // if VF is tiled on multiple dimensions, need to further avoid separating VF ops into
                            // different function ops
                            continue;
                        }
                        // VFOp is a consumer of parallel concat, can not outline since
                        // would result in parallel concat consumers in different function
                        return true;
                    }
                }
            }
        }
        return false;
    };

    /*
        Given pattern:
            -> Concat / tiled compute op -> Slice (on K) -> VerticalFusion tiling-on-K { ... }
        If we outline right between the Slice and the Verticalfusion block we may lose the opportunity to optimize
        a DDR2DDR DMA transaction.

        At VPUIP, this pattern may translate to:
            outlined func {n x Copy -> Concat -> Slice -> Copy (DDR2DDR, remove strides) } -> outlined VF func

        The DDR2DDR copy that removes the strides cannot be optimized out, as the outlined block should return compact
        strides.

        Without outlining, the pattern may translate to:
            n x Copy -> Concat -> Slice (on K) -> Copy (DDR2DDR, remove strides) -> Slice (for tiling, on K) -> Copy
       (DDR2CMX)

        Copy optimization patterns should be able to merge the Slice -> Copy -> Slice pattern, thus removing
        the DDR2DDR copy.

        Other VF blocks can appear between the slice producer and the VF consumer. Keep this whole interval
        together. Rejecting only the consumer as an outlining candidate does not prevent an earlier split.

        Ticket for improvement: E#215360
    */
    const auto getPotentialDDR2DDRCopyProducers = [&](VPU::VerticalFusionOp vfOp) {
        OpOrderedSet sliceProducers;
        const auto tilingStrategy = parseIntArrayAttr<size_t>(vfOp.getTilingStrategy());
        for (auto operand : vfOp.getOperands()) {
            auto sliceOp = mlir::dyn_cast_if_present<VPU::SliceOp>(operand.getDefiningOp());
            if (sliceOp == nullptr) {
                continue;
            }

            auto sourceOp = sliceOp.getSource().getDefiningOp();
            if (auto concatOp = mlir::dyn_cast_if_present<VPU::ConcatOp>(sourceOp)) {
                // If Concat can fit in CMX, there is a good chance it will be moved. Thus, the DDR2DDR copy
                // could be optimized out by fusing it to the CMX2DDR transaction.
                if (concatOp.fitIntoCMX(mlir::cast<NDTypeInterface>(concatOp.getOutput().getType()))) {
                    continue;
                }
            } else if (auto tilingOp = mlir::dyn_cast_if_present<VPU::TilingBuilderOpInterface>(sourceOp)) {
                auto producerTilingAttr = tilingOp->getAttrOfType<mlir::ArrayAttr>("tilingStrategy");
                if (producerTilingAttr == nullptr) {
                    continue;
                }
                const auto producerTiling = parseIntArrayAttr<size_t>(producerTilingAttr);
                if (llvm::none_of(producerTiling, [](auto tiles) {
                        return tiles > 1;
                    })) {
                    continue;
                }
            } else {
                continue;
            }

            auto inputShape = getShape(sliceOp.getSource());
            auto outputShape = getShape(sliceOp.getResult());

            SmallVector<Dim> diffInOutSizeDims;
            const auto ioShapes = zip(inputShape, outputShape);
            for (const auto& ioShape : ioShapes | indexed) {
                const auto inSize = std::get<0>(ioShape.value());
                const auto outSize = std::get<1>(ioShape.value());
                if (inSize != outSize) {
                    diffInOutSizeDims.push_back(Dim(ioShape.index()));
                }
            }

            for (const auto& sliceDim : diffInOutSizeDims) {
                if (tilingStrategy[sliceDim.ind()] > 1) {
                    // slice is on the same axis as tiling, can not outline since would result in slice and VF ops
                    // in different functions
                    sliceProducers.insert(sourceOp);
                    break;
                }
            }
        }
        return sliceProducers;
    };

    const auto isVfOutliningInstanceCandidate = [&](mlir::Operation* op, VPU::VerticalFusionOp lastDependentVF) {
        auto vfOp = mlir::dyn_cast_if_present<VPU::VerticalFusionOp>(op);
        if (vfOp == nullptr) {
            return false;
        }

        const auto tilingStrategy = parseIntArrayAttr<size_t>(vfOp.getTilingStrategy());
        const auto numTiles =
                std::accumulate(tilingStrategy.begin(), tilingStrategy.end(), size_t(1), std::multiplies<size_t>());
        if (numTiles < _verticalFusionTileThreshold) {
            return false;
        }

        // An active slice dependency blocks outlining until the walk passes its last VF consumer.
        const bool hasPendingSliceConsumer = lastDependentVF != nullptr && !lastDependentVF->isBeforeInBlock(vfOp);
        if (hasPendingSliceConsumer) {
            _log.nest().trace("Outlining VerticalFusion block may potentially leave DDR to DDR copies unoptimized; "
                              "do not outline.");
            return false;
        }

        const auto tiledOnMultiDims = llvm::count_if(tilingStrategy, [](auto value) {
                                          return value > 1;
                                      }) > 1;
        return !isParallelConcatInput(op, tiledOnMultiDims);
    };

    // Discover dependencies before outlining: a slice consumer can appear much later than its producer.
    // Block-order iteration makes the last assignment record the latest consumer for each producer.
    mlir::DenseMap<mlir::Operation*, VPU::VerticalFusionOp> lastDependentVFs;
    for (auto vfOp : netFunc.getOps<VPU::VerticalFusionOp>()) {
        for (auto producer : getPotentialDDR2DDRCopyProducers(vfOp)) {
            lastDependentVFs[producer] = vfOp;
        }
    }

    // Activate protection at the producer and extend the endpoint when dependency intervals overlap.
    const auto updateLastDependentVF = [&lastDependentVFs](mlir::Operation* op,
                                                           VPU::VerticalFusionOp& lastDependentVF) {
        const auto dependentVF = lastDependentVFs.find(op);
        if (dependentVF == lastDependentVFs.end()) {
            return;
        }
        if (lastDependentVF == nullptr || lastDependentVF->isBeforeInBlock(dependentVF->second)) {
            lastDependentVF = dependentVF->second;
        }
    };

    // Track the furthest consumer of any producer encountered by the main walk.
    // No reset is needed: candidates strictly after this consumer are no longer protected.
    VPU::VerticalFusionOp lastDependentVF = nullptr;
    for (auto& op : netFunc.getOps()) {
        // Update before skipping processed operations: recursive collection may have visited the producer already.
        updateLastDependentVF(&op, lastDependentVF);

        if (_outlinedOperations.find(&op) != _outlinedOperations.end()) {
            // skip already outlined operations
            continue;
        }
        if (isProcessInputOp(&op) || isProcessOutputOp(&op)) {
            // process input and output operations will be added
            // with their root operation to outlining instance
            continue;
        }

        // Building outlining instance CASE 1
        if (!instanceOps.empty() && isVfOutliningInstanceCandidate(&op, lastDependentVF)) {
            // operation exist in outlining instance and current op is target for outlining
            // need to add new instance from the previous operations in storage
            // and instance for current op will be build in CASE 3
            moveOpsToInstance(instanceOps, opInstances);
        }

        // Building outlining instance CASE 2
        if (mlir::isa<mlir::func::ReturnOp>(op)) {
            // recurse and add input ops
            processInputsRecursively(op, instanceOps);
            if (!instanceOps.empty()) {
                // add final outlining instance for operations linked to results of function
                moveOpsToInstance(instanceOps, opInstances);
            }
            // result op does not need to be added, new ops will be created during outlining
            continue;
        }

        // add operation(s) to storage of current outlining instance
        processInputsRecursively(op, instanceOps);
        processOperation(op, instanceOps);
        processOutputsRecursively(op, instanceOps);

        // Building outlining instance CASE 3
        if (isVfOutliningInstanceCandidate(&op, lastDependentVF)) {
            // current op is target for outlining, add new instance
            moveOpsToInstance(instanceOps, opInstances, true);
        }
    }

    placeConcatViewProducersWithConsumers(opInstances);
    placeSharedProducersWithConsumers(netFunc, opInstances);

    placeSlicesWithConsumers(opInstances);

    // convert to outlining instances
    SmallVector<OutliningInstance> instances;
    OpOrderedSet storedOperations;
    ValueOrderedSet storedInputs;
    ValueOrderedSet storedOutputs;

    for (auto& opInstance : opInstances) {
        storedOperations.insert(opInstance.begin(), opInstance.end());
        for (auto& op : storedOperations) {
            for (auto operand : op->getOperands()) {
                storedInputs.insert(operand);
            }
            for (auto result : op->getResults()) {
                storedOutputs.insert(result);
            }
        }
        createOutliningInstanceFromStorage(storedInputs, storedOutputs, storedOperations, instances);
    }

    return instances;
}

}  // namespace

vpux::VPU::FunctionOutlinerVerticalFusion::FunctionOutlinerVerticalFusion(size_t numInstanceThreshold,
                                                                          size_t verticalFusionTileThreshold,
                                                                          Logger log)
        : _numInstanceThreshold(numInstanceThreshold),
          _verticalFusionTileThreshold(verticalFusionTileThreshold),
          _log(log) {
    _log.setName("function-outliner-vertical-fusion");
}

SmallVector<OutliningInstance> vpux::VPU::FunctionOutlinerVerticalFusion::getOutliningTargets(
        mlir::func::FuncOp mainFunction) {
    _log.debug("Searching for outlining targets with a vertical fusion split strategy");
    VFOutliningSplitter vfSplitter(_verticalFusionTileThreshold, _log);
    const auto outliningInstances = vfSplitter.getOutliningInstances(mainFunction);
    if (outliningInstances.size() < _numInstanceThreshold) {
        return {};
    }
    printOutliningInstances(outliningInstances, _log);
    return outliningInstances;
}
