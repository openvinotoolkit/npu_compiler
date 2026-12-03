//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPUIP/IR/ops.hpp"
#include "vpux/compiler/dialect/VPUIP/transforms/passes.hpp"

#include "vpux/compiler/core/async_deps_info.hpp"

#include "vpux/utils/core/range.hpp"
namespace vpux::VPUIP {
#define GEN_PASS_DECL_ADDASYNCSCHEDULINGDEPENDENCIES
#define GEN_PASS_DEF_ADDASYNCSCHEDULINGDEPENDENCIES
#include "vpux/compiler/dialect/VPUIP/passes.hpp.inc"
}  // namespace vpux::VPUIP

using namespace vpux;

namespace {

bool containsDynamicDequantize(mlir::async::ExecuteOp execOp) {
    const auto walkResult = execOp.getBody()->walk([](VPUIP::SwKernelOp swKernelOp) {
        if (swKernelOp.getKernelFunction().getLeafReference() == "builtin_DynamicDequantize") {
            return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
    });
    return walkResult.wasInterrupted();
}

bool containsConvolution(mlir::async::ExecuteOp execOp) {
    const auto walkResult = execOp.getBody()->walk([](VPUIP::NCEClusterTaskOp nceTaskOp) {
        if (nceTaskOp.getTaskType() == VPUIP::NCETaskType::CONV) {
            return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
    });
    return walkResult.wasInterrupted();
}

class AddAsyncSchedulingDependenciesPass final :
        public VPUIP::impl::AddAsyncSchedulingDependenciesBase<AddAsyncSchedulingDependenciesPass> {
public:
    explicit AddAsyncSchedulingDependenciesPass(Logger log) {
        Base::initLogger(log, Base::getArgumentName());
    }

private:
    void safeRunOnFunc() final;
};

void AddAsyncSchedulingDependenciesPass::safeRunOnFunc() {
    auto func = getOperation();
    auto& depsInfo = getAnalysis<AsyncDepsInfo>();
    depsInfo.buildConsMap();

    // convolution consumers of the previous DynamicDequantize
    SmallVector<mlir::async::ExecuteOp> prevConvolutionConsumers;
    const auto execOps = to_small_vector(func.getOps<mlir::async::ExecuteOp>());
    for (auto dynamicDequantizeExecOp : execOps) {
        if (!containsDynamicDequantize(dynamicDequantizeExecOp)) {
            continue;
        }

        // Pipelined VF tiling places the DynamicDequantize before some consumers of the previous one to execute them in
        // parallel. The dependency would serialize them and break the order, so it is added only when all consumers
        // of the previous DynamicDequantize are placed before it in IR.
        const auto isPlacedAfterPrevConsumers = llvm::all_of(prevConvolutionConsumers, [&](auto consumerExecOp) {
            return consumerExecOp->isBeforeInBlock(dynamicDequantizeExecOp);
        });
        if (!isPlacedAfterPrevConsumers) {
            _log.trace("DynamicDequantize '{0}' is pipelined with the consumers of the previous one, skip it",
                       dynamicDequantizeExecOp.getLoc());
        } else if (!prevConvolutionConsumers.empty()) {
            auto lastConsumer = *llvm::max_element(prevConvolutionConsumers, [](auto lhs, auto rhs) {
                return lhs->isBeforeInBlock(rhs);
            });
            depsInfo.addDependency(lastConsumer, dynamicDequantizeExecOp);
        }

        prevConvolutionConsumers.clear();
        for (const auto consumerIdx : depsInfo.getConsumerOps(depsInfo.getIndex(dynamicDequantizeExecOp))) {
            auto consumerExecOp = depsInfo.getExecuteOpAtIndex(consumerIdx);
            if (containsConvolution(consumerExecOp)) {
                prevConvolutionConsumers.push_back(consumerExecOp);
            }
        }
    }

    depsInfo.updateTokenDependencies();
}

}  // namespace

std::unique_ptr<mlir::Pass> vpux::VPUIP::createAddAsyncSchedulingDependenciesPass(Logger log) {
    return std::make_unique<AddAsyncSchedulingDependenciesPass>(log);
}
