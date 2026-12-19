//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/IE/IR/dialect.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/arithmetic.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/bitwise.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/comparison.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/control_flow.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/data_movement.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/data_type.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/eltwise.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/image.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/logical.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/normalization.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/reduce.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/shape_manipulation.hpp"
#include "vpux/compiler/dialect/IE/IR/ops/specialized.hpp"
#include "vpux/compiler/dialect/IE/transforms/passes.hpp"
#include "vpux/compiler/dialect/IE/utils/convert_op_types.hpp"
#include "vpux/compiler/dialect/IE/utils/interpolate_utils.hpp"
#include "vpux/compiler/dialect/IE/utils/power_utils.hpp"
#include "vpux/compiler/dialect/const/attributes/content.hpp"
#include "vpux/compiler/dialect/const/dialect.hpp"
#include "vpux/compiler/dialect/const/ops.hpp"
#include "vpux/compiler/dialect/const/utils/utils.hpp"
#include "vpux/compiler/dialect/net/utils/network_info_utils.hpp"
#include "vpux/compiler/dialect/net/utils/precision_info_utils.hpp"
#include "vpux/compiler/utils/quantization.hpp"
#include "vpux/compiler/utils/rewriter.hpp"

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/TypeSwitch.h>
#include <mlir/Transforms/DialectConversion.h>

#include <optional>
#include <utility>

namespace vpux::IE {
#define GEN_PASS_DECL_CONVERTPRECISIONTOFP
#define GEN_PASS_DEF_CONVERTPRECISIONTOFP
#include "vpux/compiler/dialect/IE/passes.hpp.inc"
}  // namespace vpux::IE

using namespace vpux;
using namespace IE;

namespace {

// E#160872: The compiler must have a much more general solution: either all
// fp16 values must come out as HALF_MAX / HALF_MIN or none. the preferred way
// seems to be "all". However, clamping non-splats produced inaccurate results
// according to tests. This needs to be debugged properly to understand why. The
// logic here is a *workaround* to have sustainable development in the meantime.
Const::ContentAttr clampF16(const Const::ContentAttr& input) {
    // For splat constants only apply the clamp when the value overflows to ±inf in f16,
    // to avoid adding a no-op #const.Clamp to in-range splat constants.
    if (input.isSplat()) {
        const auto splatValue = input.fold().getSplatValue<float>();
        if (!std::isinf(vpux::type::float16(splatValue))) {
            return nullptr;
        }
    }
    const auto f16Lowest = static_cast<double>(std::numeric_limits<vpux::type::float16>::lowest());
    const auto f16Max = static_cast<double>(std::numeric_limits<vpux::type::float16>::max());
    return input.transform().clamp(f16Lowest, f16Max).get();
}

// Returns true when the constant feeds a SelectOp as a data input (input2 or input3),
// or a GatherElementsOp as its data operand (not indices).
// E#236826: GatherElementsOp data input added to catch anchor/lookup tables with
// dummy ±inf rows picked out via indices.
bool isOverflowSensitiveDataInput(Const::DeclareOp constOp) {
    for (auto& use : constOp.getResult().getUses()) {
        const auto operandIdx = use.getOperandNumber();
        const auto isDataOperand = llvm::TypeSwitch<mlir::Operation*, bool>(use.getOwner())
                                           .Case<IE::SelectOp>([&](IE::SelectOp) {
                                               return operandIdx != 0;  // operand 0 is the condition
                                           })
                                           .Case<IE::GatherElementsOp>([&](IE::GatherElementsOp) {
                                               return operandIdx == 0;  // operand 0 is the data input
                                           })
                                           .Default(false);
        if (isDataOperand) {
            return true;
        }
    }
    return false;
}

void insertEpsilonClamp(mlir::OpBuilder& builder, mlir::Operation* divLikeOp, mlir::Operation* op) {
    // Return if there is a subsequent Select designed to screen out Inf/NaN,
    // possibly through a chain of ConvertOps between divide and Select.
    if (divLikeOp != nullptr && divLikeOp->hasOneUse()) {
        mlir::OpOperand* dataOperand = &*divLikeOp->getUses().begin();
        // Walk through any number of ConvertOps to find the Select
        auto* user = dataOperand->getOwner();
        while (mlir::isa_and_nonnull<IE::ConvertOp>(user) && user->hasOneUse()) {
            dataOperand = &*user->getUses().begin();
            user = dataOperand->getOwner();
        }
        if (auto selOp = mlir::dyn_cast_or_null<IE::SelectOp>(dataOperand->getOwner())) {
            auto dataIndex = dataOperand->getOperandNumber();
            auto maybeZeros = dataIndex == 1 ? selOp.getInput3().getDefiningOp<Const::DeclareOp>()
                                             : selOp.getInput2().getDefiningOp<Const::DeclareOp>();
            if (dataIndex > 0 && maybeZeros != nullptr && Const::hasAllZeroValues(maybeZeros.getContent())) {
                return;
            }
        }
    }

    if (auto sqrtOp = mlir::dyn_cast_or_null<IE::SqrtOp>(op)) {
        // Skip over Sqrt Op since epsilon Add/Max/Clamp Op is usually located before it.
        op = sqrtOp.getInput().getDefiningOp();
    }

    if (op == nullptr || !op->hasOneUse() || mlir::isa_and_nonnull<Const::DeclareOp>(op)) {
        return;
    }

    if (auto inputVal = op->getOperands().front()) {
        if (inputVal.getDefiningOp<Const::DeclareOp>() != nullptr) {
            return;
        }
    }

    // When the type-conversion phase inserts a ConvertOp after
    // a constant-derived op (e.g. DynamicDequantize of compile-time weights), the Divide's
    // denominator becomes ConvertOp -> DynDeq(const) instead of FQ(const). Only skip ops
    // known to wrap a compile-time-constant input this way; a generic "first operand is
    // const" check would also match non-constant producers (e.g. Add(const, var)).
    if (auto cvtOp = mlir::dyn_cast<IE::ConvertOp>(op)) {
        if (auto* srcOp = cvtOp.getInput().getDefiningOp()) {
            if (mlir::isa<Const::DeclareOp>(srcOp)) {
                return;
            }
            if (auto dynDQ = mlir::dyn_cast<IE::DynamicDequantizeOp>(srcOp)) {
                if (dynDQ.getInput().getDefiningOp<Const::DeclareOp>() != nullptr) {
                    return;
                }
            }
            if (auto fq = mlir::dyn_cast<IE::FakeQuantizeOp>(srcOp)) {
                if (fq.getInput().getDefiningOp<Const::DeclareOp>() != nullptr) {
                    return;
                }
            }
        }
    }

    const auto outputType = mlir::cast<vpux::NDTypeInterface>(op->getResult(0).getType());
    if (!outputType.getElementType().isF16()) {
        return;
    }

    // Insert a new Clamp op to prevent float16 precision divide-by-zero in subsequent Op.
    builder.setInsertionPointAfter(op);
    auto& useResult = *op->getUses().begin();

    auto ctx = op->getContext();
    auto clampMin = getFPAttr(ctx, std::numeric_limits<type::float16>::nearest_non_zero_positive_value);
    auto clampMax = getFPAttr(ctx, static_cast<double>(std::numeric_limits<type::float16>::max()));
    auto newClampOp = IE::ClampOp::create(builder, takeOpLoc(op, "epsilon"), op->getResult(0), clampMin, clampMax);

    useResult.assign(newClampOp.getResult());
}

// Check if the given AddOp output feeds into an IE.RMSOp (fused RMSNorm).
bool isAddBeforeRMSNorm(IE::AddOp addOp) {
    const auto addOutput = addOp.getOutput();

    for (auto* user : addOp->getUsers()) {
        auto rmsOp = mlir::dyn_cast_or_null<IE::RMSOp>(user);
        if (rmsOp != nullptr && rmsOp.getInput() == addOutput) {
            return true;
        }
    }

    return false;
}

// Keeps precision-sensitive runtime scales and their consumers at f32 through
// the precision conversion instead of round-tripping it via f16.
//
// Why f32 matters: InterpolateDMA mirrors OpenVINO's epsilon-tolerant shape
// inference outShape = floor((scale + 1e-6) * inShape); an fp16 scale loses
// the epsilon (e.g. fp16(1.1) * 320 = 351.87 -> 351 instead of 352).
//
// Preservation only applies when the scales root at an originally-f32 network
// input whose forward uses are exclusively Interpolate scales operands, possibly
// relayed through func.call chains (e.g. after outlining), or shared with a
// Multiply already protected against large-constant overflow. Protected shape
// views may forward these scales too. Every func arg and call operand on that
// chain stays f32; other consumers disqualify Interpolate preservation.
// Large-constant Multiply preservation also applies independently of Interpolate.
//
// Collection records, per func, the preserved arg indices and, per Interpolate/
// CallOp, the preserved operand indices. These feed:
//   - PreserveArgType / PreserveOperand callbacks driving the rewrite,
//   - getInterpolateLegality / getCallLegality / getFuncSignatureLegality driving
//     dynamic legality.
// Legality is keyed structurally (operand precision + callee symbol, not op
// pointers), so it stays correct for the clones the dialect-conversion driver
// produces, and the f32 scales is never materialized as f16.
// Preserver functionality can be optimized further - TODO: E#221311
class ScalePrecisionPreserver {
public:
    ScalePrecisionPreserver(mlir::ModuleOp module, Logger log): _log(log) {
        collectOverflowScaleMultiplies(module);
        collectPreservedScales(module);
    }

    bool isPreservedF32Op(mlir::Operation* op) const {
        return _preservedF32Ops.contains(op);
    }

    bool isPreservedF32Constant(Const::DeclareOp op) const {
        return _preservedF32Constants.contains(op.getOperation());
    }

    // Original (f32) type for a preserved scales argument; nullptr otherwise.
    // Consumed by the function-signature conversion (PreserveArgTypeCb).
    mlir::Type getPreservedArgType(mlir::func::FuncOp funcOp, unsigned argIdx) const {
        const auto it = _preservedArgIndices.find(funcOp.getOperation());
        if (it != _preservedArgIndices.end() && it->second.contains(argIdx)) {
            return funcOp.getFunctionType().getInput(argIdx);
        }
        return nullptr;
    }

    // Whether an Interpolate or call operand forwards preserved f32 scales.
    // Consumed by the operand conversion (PreserveOperandCb).
    bool isPreservedScalesOperand(mlir::Operation* op, unsigned operandIdx) const {
        const auto it = _preservedScalesOperandIdx.find(op);
        return it != _preservedScalesOperandIdx.end() && it->second.contains(operandIdx);
    }

    // Legality of an Interpolate during conversion: nullopt when its scales is not a
    // preserved f32 value (caller defers to the default type-legality check),
    // otherwise legal once data and output are f16 with scales kept f32.
    std::optional<bool> getInterpolateLegality(IE::InterpolateOp interpOp) const {
        const auto scalesVal = interpOp.getScales();
        // Interpolate may carry scales as an attribute instead of an operand, leaving getScales() null.
        // Such ops are never preserved, so defer to the default type-legality check.
        if (scalesVal == nullptr) {
            return std::nullopt;
        }
        const auto scalesElem = mlir::cast<NDTypeInterface>(scalesVal.getType()).getElementType();
        // Preserved arguments and shape views retain their f32 scales type.
        if (!scalesElem.isF32() || !IE::isScalesAsParameter(scalesVal, interpOp.getScalesAttr())) {
            return std::nullopt;
        }
        const auto inElem = mlir::cast<NDTypeInterface>(interpOp.getInput().getType()).getElementType();
        const auto outElem = mlir::cast<NDTypeInterface>(interpOp.getOutput().getType()).getElementType();
        return inElem.isF16() && outElem.isF16();
    }

    // Legality of a CallOp forwarding preserved f32 scales: defers to the default
    // type-legality check when the callee has no preserved argument; otherwise legal
    // once every operand feeding a preserved callee argument stays f32 and every
    // other operand/result is converted.
    bool getCallLegality(mlir::func::CallOp callOp, const mlir::TypeConverter& typeConverter) const {
        auto module = callOp->getParentOfType<mlir::ModuleOp>();
        auto callee = module.lookupSymbol<mlir::func::FuncOp>(callOp.getCallee());
        VPUX_THROW_WHEN(callee == nullptr, "CallOp callee '{0}' not found in module", callOp.getCallee());
        const auto entry = _preservedArgIndices.find(callee.getOperation());
        if (entry == _preservedArgIndices.end()) {
            return typeConverter.isLegal(callOp);
        }
        const auto& preservedIndices = entry->second;
        for (const auto& operand : llvm::enumerate(callOp.getOperands())) {
            const auto operandIdx = static_cast<unsigned>(operand.index());
            const auto operandType = operand.value().getType();
            if (preservedIndices.contains(operandIdx)) {
                const auto ndType = mlir::dyn_cast<NDTypeInterface>(operandType);
                if (ndType == nullptr || !ndType.getElementType().isF32()) {
                    return false;
                }
            } else if (!typeConverter.isLegal(operandType)) {
                return false;
            }
        }
        return llvm::all_of(callOp.getResultTypes(), [&](mlir::Type resultType) {
            return typeConverter.isLegal(resultType);
        });
    }

    // Legality of a func during conversion: defers to the default signature legality
    // when it has no preserved args; otherwise legal once preserved inputs stay f32
    // and every other input/result is converted.
    bool getFuncSignatureLegality(mlir::func::FuncOp funcOp, const mlir::TypeConverter& typeConverter) const {
        const auto entry = _preservedArgIndices.find(funcOp.getOperation());
        if (entry == _preservedArgIndices.end()) {
            return typeConverter.isSignatureLegal(funcOp.getFunctionType());
        }
        const auto& preservedIndices = entry->second;
        const auto funcType = funcOp.getFunctionType();
        for (const auto& [funcInputIndex, funcInputType] : llvm::enumerate(funcType.getInputs())) {
            if (preservedIndices.contains(static_cast<unsigned>(funcInputIndex))) {
                const auto ndType = mlir::dyn_cast<NDTypeInterface>(funcInputType);
                if (ndType == nullptr || !ndType.getElementType().isF32()) {
                    return false;
                }
            } else if (!typeConverter.isLegal(funcInputType)) {
                return false;
            }
        }
        return llvm::all_of(funcType.getResults(), [&](mlir::Type resultType) {
            return typeConverter.isLegal(resultType);
        });
    }

private:
    using ArgIndexMap = mlir::DenseMap<mlir::Operation*, llvm::SmallDenseSet<unsigned>>;
    using OperandIndexMap = mlir::DenseMap<mlir::Operation*, llvm::SmallDenseSet<unsigned>>;
    using VisitedSet = llvm::DenseSet<std::pair<mlir::Operation*, unsigned>>;
    using CallSiteMap = llvm::StringMap<SmallVector<mlir::func::CallOp>>;

    // A large constant times a runtime scale must be multiplied in f32. Lowering
    // either operand first can overflow the constant or flush a subnormal scale
    // to zero even when their product is an ordinary, representable f16 value.
    // Constants converted from u16 (e.g. norm gamma=65535) reach this pass as f32.
    void collectOverflowScaleMultiplies(mlir::ModuleOp module) {
        // Index callers once and visit each preserved argument once, even when
        // several multiplies share a scale or several functions forward it.
        CallSiteMap callSites;
        module.walk([&](mlir::func::CallOp call) {
            callSites[call.getCallee()].push_back(call);
        });
        VisitedSet visited;
        module.walk([&](IE::MultiplyOp mul) {
            if (!mlir::cast<NDTypeInterface>(mul.getOutput().getType()).getElementType().isF32()) {
                return;
            }
            for (unsigned constIdx = 0; constIdx < 2; ++constIdx) {
                auto constant = mul->getOperand(constIdx).getDefiningOp<Const::DeclareOp>();
                if (constant == nullptr || !constant.getContentAttr().isSplat() ||
                    !mlir::cast<NDTypeInterface>(constant.getType()).getElementType().isF32()) {
                    continue;
                }
                const auto scale = mul->getOperand(1 - constIdx);
                SmallVector<mlir::Operation*> views;
                auto root = scale;
                while (auto* producer = root.getDefiningOp()) {
                    if (!mlir::isa<IE::AffineReshapeOp, IE::ReshapeOp, IE::SqueezeOp, IE::UnsqueezeOp>(producer)) {
                        break;
                    }
                    views.push_back(producer);
                    root = producer->getOperand(0);
                }
                if (!mlir::isa<mlir::BlockArgument>(root) ||
                    !mlir::cast<NDTypeInterface>(root.getType()).getElementType().isF32()) {
                    continue;
                }
                const auto value = constant.getContentAttr().fold().getSplatValue<float>();
                if (!std::isfinite(value) ||
                    std::abs(value) <= static_cast<float>(std::numeric_limits<vpux::type::float16>::max())) {
                    continue;
                }

                // Only shared constants need a private copy: other consumers
                // may still need the original clamped for f16 computation.
                if (!constant.getOutput().hasOneUse()) {
                    mlir::OpBuilder builder(mul);
                    constant = mlir::cast<Const::DeclareOp>(builder.clone(*constant.getOperation()));
                    mul->setOperand(constIdx, constant.getOutput());
                }
                _preservedF32Constants.insert(constant.getOperation());
                _preservedF32Ops.insert(mul.getOperation());
                _preservedF32Ops.insert(views.begin(), views.end());
                preserveF32Argument(mlir::cast<mlir::BlockArgument>(root), callSites, visited);
                break;
            }
        });
    }

    void preserveF32Argument(mlir::BlockArgument arg, const CallSiteMap& callSites, VisitedSet& visited) {
        // Region arguments (e.g. IE.If branches) end the trace, like any other
        // producer: the scale is widened back to f32 at the region boundary.
        auto func = mlir::dyn_cast<mlir::func::FuncOp>(arg.getOwner()->getParentOp());
        if (func == nullptr) {
            return;
        }
        const auto index = arg.getArgNumber();
        if (!visited.insert({func.getOperation(), index}).second) {
            return;
        }
        _preservedArgIndices[func.getOperation()].insert(index);
        const auto callers = callSites.find(func.getSymName());
        if (callers == callSites.end()) {
            return;
        }
        for (auto call : callers->second) {
            _preservedScalesOperandIdx[call.getOperation()].insert(index);
            auto source = call.getOperand(index);
            while (auto* producer = source.getDefiningOp()) {
                if (!mlir::isa<IE::AffineReshapeOp, IE::ReshapeOp, IE::SqueezeOp, IE::UnsqueezeOp>(producer)) {
                    break;
                }
                _preservedF32Ops.insert(producer);
                source = producer->getOperand(0);
            }
            if (auto callerArg = mlir::dyn_cast<mlir::BlockArgument>(source)) {
                preserveF32Argument(callerArg, callSites, visited);
            }
        }
    }

    // For each originally-f32 entry input, trace its forward uses and commit
    // the marks all-or-nothing.
    void collectPreservedScales(mlir::ModuleOp module) {
        // Cheap guard: inspect the network signature only when at least one SAP
        // Interpolate reads its scales from a block argument or protected view.
        bool hasInterpolateSAP = false;
        module.walk([&](IE::InterpolateOp interpOp) {
            const auto scales = interpOp.getScales();
            auto* producer = scales != nullptr ? scales.getDefiningOp() : nullptr;
            const auto protectedView =
                    producer != nullptr &&
                    mlir::isa<IE::AffineReshapeOp, IE::ReshapeOp, IE::SqueezeOp, IE::UnsqueezeOp>(producer) &&
                    _preservedF32Ops.contains(producer);
            if (IE::isScalesAsParameter(scales, interpOp.getScalesAttr()) &&
                (mlir::isa_and_nonnull<mlir::BlockArgument>(scales) || protectedView)) {
                hasInterpolateSAP = true;
                return mlir::WalkResult::interrupt();
            }
            return mlir::WalkResult::advance();
        });
        if (!hasInterpolateSAP) {
            return;
        }

        auto [netInfo, netFunc] = net::getFromModule(module);
        auto inputsInfo = netInfo.getInputsDataInfo();
        for (unsigned inputIdx = 0; inputIdx < netFunc.getNumArguments(); ++inputIdx) {
            VPUX_THROW_UNLESS(inputIdx < inputsInfo.size(), "Input index {0} out of range {1}", inputIdx,
                              inputsInfo.size());
            const auto userType = mlir::cast<vpux::NDTypeInterface>(inputsInfo[inputIdx].getUserType());
            if (!userType.getElementType().isF32()) {
                continue;
            }
            // Stage the marks; commit only when every forward use qualifies.
            ArgIndexMap argMarks;
            OperandIndexMap operandMarks;
            VisitedSet visited;
            if (tryTraceScalesCone(netFunc, inputIdx, module, visited, argMarks, operandMarks)) {
                for (const auto& [op, indices] : argMarks) {
                    _preservedArgIndices[op].insert(indices.begin(), indices.end());
                }
                for (const auto& [op, indices] : operandMarks) {
                    _preservedScalesOperandIdx[op].insert(indices.begin(), indices.end());
                }
            } else {
                _log.trace("Network input #{0} feeds an unprotected consumer; skipping Interpolate preservation",
                           inputIdx);
            }
        }
    }

    // Stage all marks while tracing calls and already-protected shape views.
    // Overflow Multiply collection runs first, so the result is independent of
    // whether a shared Interpolate or Multiply call is visited first.
    bool tryTraceScalesCone(mlir::func::FuncOp funcOp, unsigned argIdx, mlir::ModuleOp module, VisitedSet& visited,
                            ArgIndexMap& argMarks, OperandIndexMap& operandMarks) const {
        if (!visited.insert({funcOp.getOperation(), argIdx}).second) {
            return true;
        }
        if (!tryTraceScalesUses(funcOp.getArgument(argIdx), module, visited, argMarks, operandMarks)) {
            return false;
        }
        argMarks[funcOp.getOperation()].insert(argIdx);
        return true;
    }

    bool tryTraceScalesUses(mlir::Value value, mlir::ModuleOp module, VisitedSet& visited, ArgIndexMap& argMarks,
                            OperandIndexMap& operandMarks) const {
        if (value.use_empty()) {
            return false;
        }
        for (mlir::OpOperand& use : value.getUses()) {
            auto* owner = use.getOwner();
            const auto operandIdx = use.getOperandNumber();
            if (auto interpOp = mlir::dyn_cast<IE::InterpolateOp>(owner)) {
                if (interpOp.getScales() == value &&
                    IE::isScalesAsParameter(interpOp.getScales(), interpOp.getScalesAttr())) {
                    operandMarks[owner].insert(operandIdx);
                    continue;
                }
                return false;
            }
            if (_preservedF32Ops.contains(owner)) {
                if (mlir::isa<IE::MultiplyOp>(owner)) {
                    continue;
                }
                if (mlir::isa<IE::AffineReshapeOp, IE::ReshapeOp, IE::SqueezeOp, IE::UnsqueezeOp>(owner) &&
                    tryTraceScalesUses(owner->getResult(0), module, visited, argMarks, operandMarks)) {
                    continue;
                }
                return false;
            }
            if (auto callOp = mlir::dyn_cast<mlir::func::CallOp>(owner)) {
                auto callee = module.lookupSymbol<mlir::func::FuncOp>(callOp.getCallee());
                if (callee == nullptr || callee.isExternal() || operandIdx >= callee.getNumArguments() ||
                    !tryTraceScalesCone(callee, operandIdx, module, visited, argMarks, operandMarks)) {
                    return false;
                }
                operandMarks[owner].insert(operandIdx);
                continue;
            }
            return false;
        }
        return true;
    }

    Logger _log;
    llvm::DenseSet<mlir::Operation*> _preservedF32Ops;
    llvm::DenseSet<mlir::Operation*> _preservedF32Constants;
    ArgIndexMap _preservedArgIndices;
    OperandIndexMap _preservedScalesOperandIdx;
};

//
// ConvertPrecisionToFPPass
//

class ConvertPrecisionToFPPass final : public IE::impl::ConvertPrecisionToFPBase<ConvertPrecisionToFPPass> {
public:
    explicit ConvertPrecisionToFPPass(Logger log, StringRef computeLayersWithHigherPrecision)
            : _computeLayersWithHigherPrecision(computeLayersWithHigherPrecision.str()) {
        Base::initLogger(log, Base::getArgumentName());
    }

    mlir::LogicalResult initialize(mlir::MLIRContext* ctx) final;

private:
    void safeRunOnModule() final;

    std::string _computeLayersWithHigherPrecision;
};

mlir::LogicalResult ConvertPrecisionToFPPass::initialize(mlir::MLIRContext* ctx) {
    if (mlir::failed(Base::initialize(ctx))) {
        return mlir::failure();
    }

    if (computeLayersWithHigherPrecision.hasValue()) {
        _computeLayersWithHigherPrecision = computeLayersWithHigherPrecision.getValue();
    }

    return mlir::success();
}

void ConvertPrecisionToFPPass::safeRunOnModule() {
    auto& ctx = getContext();

    const auto convertElemType = [](mlir::Type elemType) -> mlir::Type {
        if (elemType.isF32() || elemType.isF64() || elemType.isSignlessInteger(8)) {
            return mlir::Float16Type::get(elemType.getContext());
        } else if (const auto qType = mlir::dyn_cast<mlir::quant::QuantizedType>(elemType);
                   qType != nullptr && qType.getExpressedType().isF32()) {
            return changeExpressedType(qType, mlir::Float16Type::get(qType.getContext()));
        } else {
            return elemType;
        }
    };

    mlir::TypeConverter fp16TypeConverter;
    setupConvertPrecision(fp16TypeConverter, convertElemType);
    auto module = getOperation();
    auto rtPrecision = net::PrecisionSensitiveOps{module, _log};

    // Keeps scales-as-parameter Interpolate inputs at f32 across the conversion.
    // Owns the function arguments and operands to preserve, plus the legality
    // predicates that protect them.
    const ScalePrecisionPreserver scalesPreserver{module, _log};

    const auto isLegalOp = [&](mlir::Operation* op) {
        if (scalesPreserver.isPreservedF32Op(op)) {
            return true;
        }
        if (rtPrecision.isPrecisionSensitiveOp(op)) {
            return true;
        }
        if (auto interpOp = mlir::dyn_cast<IE::InterpolateOp>(op)) {
            if (const auto legal = scalesPreserver.getInterpolateLegality(interpOp)) {
                return *legal;
            }
        }
        if (auto callOp = mlir::dyn_cast<mlir::func::CallOp>(op)) {
            return scalesPreserver.getCallLegality(callOp, fp16TypeConverter);
        }
        return fp16TypeConverter.isLegal(op);
    };

    const auto hasDynamicDequantizeUser = [](mlir::Operation* op) {
        return llvm::any_of(op->getUsers(), [](const auto user) {
            return mlir::isa<IE::DynamicDequantizeOp>(user);
        });
    };

    mlir::ConversionTarget target(ctx);
    target.addLegalDialect<Const::ConstDialect>();
    target.addDynamicallyLegalDialect<IE::IEDialect>(isLegalOp);
    target.addDynamicallyLegalOp<IE::GroupQuantCorrectionOp>([&](IE::GroupQuantCorrectionOp op) {
        return llvm::all_of(op->getOperandTypes(),
                            [&](mlir::Type type) {
                                return fp16TypeConverter.isLegal(type);
                            }) &&
               mlir::cast<NDTypeInterface>(op.getOutput().getType()).getElementType().isF32();
    });
    target.addDynamicallyLegalOp<mlir::func::ReturnOp>(isLegalOp);
    target.addDynamicallyLegalOp<IE::OneHotOp>(isLegalOp);
    target.addDynamicallyLegalOp<mlir::func::CallOp>(isLegalOp);
    target.addLegalOp<mlir::ModuleOp>();
    target.addLegalOp<IE::DynamicQuantizeOp>();
    target.addLegalOp<IE::DynamicDequantizeOp>();
    target.addDynamicallyLegalOp<IE::QuantizeCastOp>([&](mlir::Operation* op) {
        return isLegalOp(op) || hasDynamicDequantizeUser(op);
    });
    target.addDynamicallyLegalOp<IE::QuantizeOp>([&](mlir::Operation* op) {
        return isLegalOp(op) || hasDynamicDequantizeUser(op);
    });
    target.addLegalOp<IE::IfOp>();
    target.addLegalOp<IE::YieldOp>();
    target.addLegalOp<IE::LoopSelectOp>();
    target.addLegalOp<IE::EqualOp>();
    target.addLegalOp<IE::LessOp>();
    target.addLegalOp<IE::LessEqualOp>();
    target.addLegalOp<IE::GreaterOp>();
    target.addLegalOp<IE::GreaterEqualOp>();
    target.addLegalOp<IE::NotEqualOp>();
    target.addLegalOp<IE::IsInfOp>();
    target.addLegalOp<IE::IsFiniteOp>();
    // AssignOp & ReadValueOp represent inputs/outputs. Cannot convert their type internally.
    target.addLegalOp<IE::AssignOp>();
    target.addLegalOp<IE::ReadValueOp>();
    target.addLegalOp<IE::BitwiseAndOp>();
    target.addLegalOp<IE::BitwiseOrOp>();
    target.addLegalOp<IE::BitwiseXorOp>();
    target.addLegalOp<IE::BitwiseNotOp>();
    target.addLegalOp<IE::BitwiseRightShiftOp>();
    target.addLegalOp<IE::BitwiseLeftShiftOp>();
    target.addLegalOp<IE::RangeOp>();
    target.addLegalOp<IE::InverseOp>();
    target.addLegalOp<IE::SelectOp>();
    target.addDynamicallyLegalOp<mlir::func::FuncOp>([&](mlir::func::FuncOp funcOp) {
        return scalesPreserver.getFuncSignatureLegality(funcOp, fp16TypeConverter);
    });

    SmallVector<mlir::OperationName> highPrecisionOps;
    const auto internalHintPrefix = "internal_";
    auto internalMvnHighNorm = false;

    // Supported Add-related values for compute-layers-with-higher-precision:
    //   "Add"               — keep ALL Add ops in f32
    //   "Add_RMSNorm"       — keep only the epsilon Add inside RMS decomposition
    //                         (ReduceMean -> Add -> Sqrt)
    //   "Add_BeforeRMSNorm" — keep only the residual Add whose output feeds into
    //                         IE.RMSOp. Should be used together with "RMS" to
    //                         ensure the full Add -> RMS path stays in f32.

    if (!_computeLayersWithHigherPrecision.empty()) {
        std::istringstream optionsStream(_computeLayersWithHigherPrecision);
        std::string dialectNamespace = IE::IEDialect::getDialectNamespace().str() + ".";
        const std::string addRMSNormOption = "Add_RMSNorm";
        const std::string addBeforeRMSNormOption = "Add_BeforeRMSNorm";
        std::string option;
        while (std::getline(optionsStream, option, ',')) {
            bool isAddRMSNorm = option == addRMSNormOption;
            bool isAddBeforeRMSNormOption = option == addBeforeRMSNormOption;
            // Both Add_RMSNorm and Add_BeforeRMSNorm are sub-options of "Add" op,
            // so map them to "Add" for opname validation
            if (isAddRMSNorm || isAddBeforeRMSNormOption) {
                option = std::string("Add");
            }

            if (option.find(internalHintPrefix, 0) != std::string::npos) {
                const auto internalMvnOption = std::string(internalHintPrefix) + "MvnNormalize";
                if (option.find(internalMvnOption, 0) != std::string::npos) {
                    internalMvnHighNorm = true;
                }
                continue;
            }

            std::string fullOption = dialectNamespace + option;
            StringRef opnameRef(fullOption);
            auto opname = mlir::OperationName(opnameRef, &ctx);
            VPUX_THROW_UNLESS(opname.isRegistered(), "Invalid input layer '{0}'", opname);
            // Keep the original precision for all instances of specified layer name(s) during the conversion to FP16

            // If AddOp is listed into computeLayersWithHigherPrecision list,
            // keep precision only in RMSNorm pattern
            if (isAddRMSNorm) {
                target.addDynamicallyLegalOp<IE::AddOp>([&](IE::AddOp op) {
                    // Try to find RMSNorm pattern
                    // ReaduceMeanOp -> AddOp -> SqrtOp
                    if ((op.getInput1().getDefiningOp<IE::ReduceMeanOp>() != nullptr ||
                         op.getInput2().getDefiningOp<IE::ReduceMeanOp>() != nullptr) &&
                        mlir::isa_and_nonnull<IE::SqrtOp>(*op.getOutput().getUsers().begin())) {
                        return true;
                    }
                    return isLegalOp(op);
                });
            } else if (isAddBeforeRMSNormOption) {
                // Add_BeforeRMSNorm: keep the residual Add whose output feeds into RMS
                target.addDynamicallyLegalOp<IE::AddOp>([&](IE::AddOp op) {
                    if (isAddBeforeRMSNorm(op)) {
                        return true;
                    }
                    return isLegalOp(op);
                });
            } else {
                target.addLegalOp(opname);
                highPrecisionOps.push_back(opname);
            }
        }
    }

    // E#160869: Splat floating-point constants must be clamped, not converted,
    // to ensure accurate results (e.g. when comparing to CPU inference).
    // - Splat constants: always clamped when the value overflows to ±inf in f16.
    // - Non-splat constants: clamped when fed as a data input to SelectOp, or
    //   (E#236826) as the data operand of a GatherElementsOp.
    module.walk([&](Const::DeclareOp op) {
        if (scalesPreserver.isPreservedF32Constant(op)) {
            return;
        }
        const auto inElemType = op.getContentAttr().getType().getElementType();
        const auto precisionLoweringToF16 =
                mlir::isa<mlir::FloatType>(inElemType) && (inElemType.getIntOrFloatBitWidth() >= (sizeof(float) * 8));
        if (!precisionLoweringToF16) {
            return;
        }
        const auto& contentAttr = op.getContentAttr();
        const bool shouldClamp = contentAttr.isSplat() || isOverflowSensitiveDataInput(op);
        const Const::ContentAttr newContentAttr = shouldClamp ? clampF16(contentAttr) : nullptr;
        if (newContentAttr != nullptr) {
            VPUX_THROW_WHEN(op.getType() != newContentAttr.getType(),
                            "Const op type {0} must match new content attribute type {1}", op.getType(),
                            newContentAttr.getType());
            op.setContentAttr(newContentAttr);
        }
    });

    // Some ops infer their output type based on a member type attribute, which should also be converted.
    module.walk([&](mlir::Operation* op) {
        if (!target.isIllegal(op)) {
            return;
        }

        mlir::TypeSwitch<mlir::Operation*, void>(op)
                .Case<IE::DequantizeOp, IE::QuantizeCastOp, IE::QuantizeOp>([&](auto op) {
                    op.setDstElemType(convertElemType(op.getDstElemType()));
                })
                .Case<IE::OneHotOp, IE::RandomUniformOp, IE::EyeOp>([&](auto op) {
                    op.setOutputType(convertElemType(op.getOutputType()));
                })
                .Case<IE::MVNOp>([&](auto op) {
                    if (internalMvnHighNorm) {
                        // fp16 buffs with f32 internal processing for normalization
                        op.setHighPrecisionNormalize(true);
                    }
                })
                .Case<IE::DynamicDataMaskOp>([&](auto op) {
                    auto outTensorType = mlir::cast<NDTypeInterface>(op.getOutputTensorType());
                    op.setOutputTensorType(
                            outTensorType.changeElemType(convertElemType(outTensorType.getElementType())));
                });
    });

    const auto getPreservedArgType = [&](mlir::func::FuncOp funcOp, unsigned argIdx) {
        return scalesPreserver.getPreservedArgType(funcOp, argIdx);
    };
    const auto shouldPreserveOperand = [&](mlir::Operation* op, unsigned operandIdx) {
        return scalesPreserver.isPreservedScalesOperand(op, operandIdx);
    };
    const auto getPreservedResultType = [&](mlir::Operation* op, unsigned resultIdx) -> mlir::Type {
        if (mlir::isa<IE::GroupQuantCorrectionOp>(op)) {
            return mlir::cast<NDTypeInterface>(op->getResult(resultIdx).getType())
                    .changeElemType(mlir::Float32Type::get(&ctx));
        }
        return nullptr;
    };

    if (mlir::failed(runConvertPrecision(module, fp16TypeConverter, target, _log, getPreservedArgType,
                                         shouldPreserveOperand, getPreservedResultType))) {
        signalPassFailure();
    }

    // Since we could not support FP64, so for ops listed in computeLayersWithHigherPrecision,
    // we need to convert them from FP64 to FP32.
    if (!highPrecisionOps.empty()) {
        mlir::TypeConverter fp32TypeConverter;
        setupConvertPrecision(fp32TypeConverter, [](mlir::Type elemType) -> mlir::Type {
            if (elemType.isF64()) {
                return mlir::Float32Type::get(elemType.getContext());
            }
            return elemType;
        });
        mlir::ConversionTarget fp32Target(ctx);
        fp32Target.markUnknownOpDynamicallyLegal([](mlir::Operation*) {
            return true;
        });
        for (const auto& opname : highPrecisionOps) {
            fp32Target.addDynamicallyLegalOp(opname, [&fp32TypeConverter](mlir::Operation* op) {
                return fp32TypeConverter.isLegal(op);
            });
        }
        if (mlir::failed(runConvertPrecision(module, fp32TypeConverter, fp32Target, _log))) {
            signalPassFailure();
        }
    }

    mlir::TypeConverter uniquifyPrecisionTypeConverter;
    setupConvertPrecision(uniquifyPrecisionTypeConverter, [](mlir::Type elemType) -> mlir::Type {
        return mlir::Float16Type::get(elemType.getContext());
    });
    const auto isPrecisionUniquifiedOp = [](mlir::Operation* op) {
        auto operandTypes = op->getOperandTypes();
        return std::all_of(operandTypes.begin() + 1, operandTypes.end(), [&](auto operandType) {
            return mlir::cast<NDTypeInterface>(operandType).getElementType() ==
                   mlir::cast<NDTypeInterface>(operandTypes.front()).getElementType();
        });
    };
    mlir::ConversionTarget uniquifyPrecisionTarget(ctx);
    uniquifyPrecisionTarget.markUnknownOpDynamicallyLegal([](mlir::Operation*) {
        return true;
    });
    uniquifyPrecisionTarget.addDynamicallyLegalOp<IE::AndOp>(isPrecisionUniquifiedOp);
    if (mlir::failed(runConvertPrecision(module, uniquifyPrecisionTypeConverter, uniquifyPrecisionTarget, _log))) {
        signalPassFailure();
    }

    mlir::TypeConverter additionalTypeConverter;
    setupConvertPrecision(additionalTypeConverter, [](mlir::Type elemType) -> mlir::Type {
        if (elemType.isF32() || elemType.isF64() || elemType.isSignedInteger(64)) {
            return mlir::Float16Type::get(elemType.getContext());
        } else {
            return elemType;
        }
    });

    mlir::Operation* consumerOp = nullptr;
    auto walkThroughViewLikeOps = [&consumerOp](mlir::Operation* currentOp) -> mlir::FailureOr<mlir::Operation*> {
        while (mlir::isa_and_nonnull<IE::ViewLikeOpInterface>(currentOp)) {
            if (!currentOp->hasOneUse()) {
                return mlir::failure();
            }
            consumerOp = currentOp;
            currentOp = *currentOp->getUsers().begin();
        }
        return currentOp;
    };

    const auto isLegalAdditionalOp = [&](mlir::Operation* op) {
        if (rtPrecision.isPrecisionSensitiveOp(op)) {
            return true;
        }

        if (mlir::isa_and_nonnull<IE::ClampOp>(op) && op->hasOneUse()) {
            // Not convert I64 ClampOp to FP16 if it is used as indices of GatherOp
            // TODO: E#208331 Remove check for pattern "ClampOp + GatherOp" once isPrecisionSensitiveOp supported
            consumerOp = op;
            auto implicitOpOrFailure = walkThroughViewLikeOps(*op->getUsers().begin());
            if (mlir::succeeded(implicitOpOrFailure)) {
                if (auto gatherOp = mlir::dyn_cast<IE::GatherOp>(*implicitOpOrFailure.value())) {
                    auto indicesOp = gatherOp.getIndices().getDefiningOp();
                    auto outputElemType = mlir::cast<NDTypeInterface>(op->getResult(0).getType()).getElementType();
                    if (indicesOp == consumerOp && outputElemType.isSignedInteger(64)) {
                        return true;
                    }
                }
            }
        }

        return additionalTypeConverter.isLegal(op);
    };

    mlir::ConversionTarget additionalTarget(ctx);
    additionalTarget.addDynamicallyLegalOp<IE::LessOp>(isLegalAdditionalOp);
    additionalTarget.addDynamicallyLegalOp<IE::LessEqualOp>(isLegalAdditionalOp);
    additionalTarget.addDynamicallyLegalOp<IE::GreaterOp>(isLegalAdditionalOp);
    additionalTarget.addDynamicallyLegalOp<IE::GreaterEqualOp>(isLegalAdditionalOp);
    additionalTarget.addDynamicallyLegalOp<IE::ClampOp>(isLegalAdditionalOp);
    additionalTarget.addLegalOp<mlir::ModuleOp>();
    if (mlir::failed(runConvertPrecision(module, additionalTypeConverter, additionalTarget, _log))) {
        signalPassFailure();
    }

    // SelectOp
    mlir::TypeConverter selectOpConverter;
    setupConvertPrecision(selectOpConverter, [](mlir::Type elemType) -> mlir::Type {
        return mlir::Float16Type::get(elemType.getContext());
    });

    const auto isLegalSelectOp = [&](IE::SelectOp op) {
        if (rtPrecision.isPrecisionSensitiveOp(op.getOperation())) {
            return true;
        }
        const auto dataElemType = mlir::cast<vpux::NDTypeInterface>(op.getOutput().getType()).getElementType();
        if (dataElemType.isFloat()) {
            return selectOpConverter.isLegal(op.getOperation());
        }
        return true;
    };

    mlir::ConversionTarget selectOpTarget(ctx);
    selectOpTarget.addDynamicallyLegalOp<IE::SelectOp>(isLegalSelectOp);
    selectOpTarget.markUnknownOpDynamicallyLegal([](mlir::Operation*) {
        return true;
    });
    if (mlir::failed(runConvertPrecision(module, selectOpConverter, selectOpTarget, _log))) {
        signalPassFailure();
    }

    mlir::OpBuilder builder(module);
    // Insert Clamp Ops to prevent divide-by-zero in low precision Divide and Divide-like Power Ops
    // to ensure accurate results (e.g. when comparing to CPU inference).
    module.walk([&](IE::DivideOp divideOp) {
        insertEpsilonClamp(builder, divideOp, divideOp.getInput2().getDefiningOp());
    });

    module.walk([&](IE::PowerOp powerOp) {
        auto exponent = IE::getExponentSplatVal(powerOp);
        const bool powerIsDivisionLike = (exponent.has_value() && exponent.value() < 0.f);
        if (!powerIsDivisionLike) {
            return;
        }

        insertEpsilonClamp(builder, powerOp, powerOp.getInput1().getDefiningOp());
    });
}

}  // namespace

//
// createConvertPrecisionToFPPass
//

std::unique_ptr<mlir::Pass> vpux::IE::createConvertPrecisionToFPPass(Logger log,
                                                                     StringRef computeLayersWithHigherPrecision) {
    return std::make_unique<ConvertPrecisionToFPPass>(log, computeLayersWithHigherPrecision);
}
