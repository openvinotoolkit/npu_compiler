//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPUIP/IR/attributes.hpp"
#include "vpux/compiler/dialect/VPUIP/IR/dialect.hpp"
#include "vpux/compiler/dialect/VPUIP/transforms/passes.hpp"
#include "vpux/compiler/dialect/core/interfaces/attr_interfaces.hpp"

#include <mlir/Analysis/CallGraph.h>
#include <mlir/Transforms/Inliner.h>

namespace vpux::VPUIP {
#define GEN_PASS_DECL_DISPATCHEDINLINER
#define GEN_PASS_DEF_DISPATCHEDINLINER
#include "vpux/compiler/dialect/VPUIP/passes.hpp.inc"
}  // namespace vpux::VPUIP

using namespace vpux;

namespace {

class DispatchedInlinerPass final : public VPUIP::impl::DispatchedInlinerBase<DispatchedInlinerPass> {
public:
    explicit DispatchedInlinerPass(vpux::Logger log) {
        Base::initLogger(log, Base::getArgumentName());
    }

private:
    void safeRunOnModule() final;

    static mlir::LogicalResult runPipelineHelper(Pass& pass, mlir::OpPassManager& pipeline, mlir::Operation* op) {
        return mlir::cast<DispatchedInlinerPass>(pass).runPipeline(pipeline, op);
    }
};

bool doesIRContainCallOps(mlir::ModuleOp moduleOp) {
    const auto walkResult = moduleOp.walk([](mlir::CallOpInterface) {
        return mlir::WalkResult::interrupt();
    });
    return walkResult.wasInterrupted();
}

void DispatchedInlinerPass::safeRunOnModule() {
    // MLIR's inliner pass is very expensive. We can return early if there are no call operations in the IR.
    if (!doesIRContainCallOps(getOperation())) {
        return;
    }

    Core::setInlinerDispatchAttr(getOperation(), VPUIP::VPUIPInlinerDispatchAttr::get(&getContext()));

    static_assert(mlir::ModuleOp::hasTrait<mlir::OpTrait::SymbolTable>(), "Inliner only works for symbol tables");

    mlir::InlinerConfig config;
    // Note: in case of inlining everything, the expectation is that a single
    // iteration is enough:
    config.setMaxInliningIterations(1);

    auto& cg = getAnalysis<mlir::CallGraph>();
    const auto alwaysInline = [](const mlir::Inliner::ResolvedCall&) {
        return true;
    };
    mlir::Inliner inliner(getOperation(), cg, *this, getAnalysisManager(), runPipelineHelper, config, alwaysInline);
    if (mlir::failed(inliner.doInlining())) {
        signalPassFailure();
    }
}

}  // namespace

std::unique_ptr<mlir::Pass> VPUIP::createDispatchedInlinerPass(Logger log) {
    return std::make_unique<DispatchedInlinerPass>(log);
}
