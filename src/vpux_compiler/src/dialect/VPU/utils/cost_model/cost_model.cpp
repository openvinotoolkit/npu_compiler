//
// Copyright (C) 2022-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/dialect/VPU/utils/cost_model/cost_model.hpp"
#include "vpux/compiler/core/attributes/shape.hpp"
#include "vpux/compiler/core/cost_model_utils.hpp"
#include "vpux/compiler/core/interfaces/dialect_cache.hpp"
#include "vpux/compiler/dialect/VPU/IR/dialect.hpp"
#include "vpux/compiler/dialect/VPU/IR/ops/internal.hpp"
#include "vpux/compiler/dialect/VPU/utils/auto_padding_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/cost_model/layer_vpunn_cost.hpp"
#include "vpux/compiler/dialect/VPU/utils/distributed_tensor_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/nce_invariant.hpp"
#include "vpux/compiler/dialect/VPU/utils/nce_reduce_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/nce_sparsity.hpp"
#include "vpux/compiler/dialect/VPU/utils/nce_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/odu_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/scf/scf_analysis_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/scf/scf_multicluster_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/singleton_cache.hpp"
#include "vpux/compiler/dialect/VPU/utils/sparsity_utils.hpp"
#include "vpux/compiler/dialect/VPU/utils/workload_split_utils.hpp"
#include "vpux/compiler/dialect/config/IR/resources.hpp"
#include "vpux/compiler/dialect/config/IR/utils.hpp"
#include "vpux/compiler/utils/attributes.hpp"

#include <llvm/ADT/TypeSwitch.h>
#include <mlir/Dialect/Quant/IR/QuantTypes.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>

#include <vpu/layer.h>
#include <vpu_cost_model.h>
#include <vpu_layer_strategy.h>

using namespace vpux;

vpux::VPU::ScopedProfilingForAutoHint::ScopedProfilingForAutoHint(const std::shared_ptr<VPUNN::VPUCostModel>& costModel)
        : _costModel(costModel) {
    if (_costModel != nullptr) {
        _prevEnabled = _costModel->isProfilingEnabledForAutoHint();
        _costModel->setProfilingEnabledForAutoHint(true);
    }
}

vpux::VPU::ScopedProfilingForAutoHint::~ScopedProfilingForAutoHint() {
    if (_costModel != nullptr) {
        _costModel->setProfilingEnabledForAutoHint(_prevEnabled);
    }
}

std::shared_ptr<VPUNN::VPUCostModel> vpux::VPU::CostModelConfig::createCostModel(mlir::MLIRContext* context) {
    const auto& costModelFactory = getCostModelFactory(context);
    return costModelFactory.createCostModel();
}

std::shared_ptr<VPUNN::VPUCostModel> vpux::VPU::CostModelConfig::createCostModel(mlir::Operation* op) {
    return createCostModel(op->getContext());
}

///@brief Validate vpunn cost. If cost is not the defined error code then return it
/// Else print and return error code (an uint32 value in [max-100, max]) to user.
/// Please report to E#80022 if any error code found in compilation log.
uint32_t vpux::VPU::checkAndReturnCost(const VPUNN::CyclesInterfaceType& cost, vpux::Logger log, bool beSilent) {
    if (VPUNN::Cycles::isErrorCode(cost)) {
        auto errorCode = VPUNN::Cycles::toErrorText(cost);
        if (beSilent) {
            log.trace("VPUNN error code {0} is caught, code val {1}", errorCode, cost);
        } else {
            log.warning("VPUNN error code {0} is caught, code val {1}", errorCode, cost);
        }
        return (cost == VPUNN::Cycles::ERROR_INPUT_TOO_BIG) ? VPU::ERROR_INPUT_TOO_BIG : VPU::INVALID_COST_BASE;
    }
    return cost;
}

///@brief Print vpunn config info
void vpux::VPU::printVPUNNLayerConfig(const VPUNN::DPULayer& layer, const VPUNN::VPULayerStrategy& strategy,
                                      vpux::Logger log) {
    std::ostringstream layerStream;
    layerStream << layer;
    log.trace("[VPUNN LOG] Layer config: {0}", layerStream.str());
    std::ostringstream strategyStream;
    strategyStream << strategy;
    log.trace("[VPUNN LOG] Strategy config: {0}", strategyStream.str());
}

///@brief Print vpunn layers
void vpux::VPU::printVPUNNLayers(ArrayRef<VPUNN::DPULayer> layers, vpux::Logger log) {
    for (auto& layer : layers) {
        std::ostringstream layerStream;
        layerStream << layer;
        log.warning("[VPUNN LOG] Layer config: {0}", layerStream.str());
    }
}
void vpux::VPU::printVPUNNLayers(ArrayRef<VPUNN::SHAVEWorkload> layers, vpux::Logger log) {
    for (auto& layer : layers) {
        std::ostringstream layerStream;
        layerStream << layer;
        log.warning("[VPUNN LOG] Layer config: {0}", layerStream.str());
    }
}

/// @brief Print vpunn dpu workload for debug
/// @warning Default logCb is Trace level
void vpux::VPU::printVPUNNWorkloadConfig(const VPUNN::DPUWorkload& wl, LogCb logCb) {
    std::ostringstream wlStream;
    wlStream << wl;
    logCb(formatv("[VPUNN LOG] DPU workload config: {0}", wlStream.str()));
}

/// @brief Print vpunn shave workload for debug
/// @warning Default logCb is Trace level
void vpux::VPU::printVPUNNWorkloadConfig(const VPUNN::SHAVEWorkload& wl, LogCb logCb) {
    std::ostringstream wlStream;
    wlStream << wl;
    logCb(formatv("[VPUNN LOG] SHAVE workload config: {0}", wlStream.str()));
}

///@brief Print vpunn workload split info
void vpux::VPU::printLayerSplitInfo(const VPUNN::LayerSplitInfo& info, const Logger& log) {
    log.trace("[VPUNN LOG] split info of size {0}", info.size());
    for (auto item : info) {
        auto workloadCost = item.best_intra_tile_split;
        log.nest(1).trace("[VPUNN LOG] cost {0} with MPEMode {1}", checkAndReturnCost(workloadCost.first, log),
                          getMPEMode(workloadCost.second[0].execution_order));
        for (auto perClusterSplit : workloadCost.second) {
            log.nest(2).trace("[VPUNN LOG] split offsets {0}", perClusterSplit.offsets);
            log.nest(2).trace("[VPUNN LOG] split shape {0}", perClusterSplit.outputs[0].get_shape());
        }
    }
}

///@brief Map VPU::MPEMode from VPUNN::ExecutionMode
VPU::MPEMode vpux::VPU::getMPEMode(VPUNN::ExecutionMode executionMode) {
    switch (executionMode) {
    case VPUNN::ExecutionMode::VECTOR:
        return MPEMode::VECTOR;
    case VPUNN::ExecutionMode::MATRIX:
        return MPEMode::MATRIX;
    case VPUNN::ExecutionMode::VECTOR_FP16:
        return MPEMode::VECTOR_FP16;
    case VPUNN::ExecutionMode::CUBOID_16x16:
        return MPEMode::CUBOID_16x16;
    case VPUNN::ExecutionMode::CUBOID_8x16:
        return MPEMode::CUBOID_8x16;
    case VPUNN::ExecutionMode::CUBOID_4x16:
        return MPEMode::CUBOID_4x16;
    case VPUNN::ExecutionMode::dCIM_32x128:
        return MPEMode::DCIM_IC128;
    default:  // do not handle __size
        return MPEMode::NOP;
    }
}

float vpux::getWeightsSparsityRatio(vpux::NDTypeInterface weightsType, int64_t compressedSize) {
    auto originalSize = weightsType.getShape().totalSize();
    auto elemType = weightsType.getElementType();
    auto elemByteSize = vpux::getElemTypeSize(elemType).to<Byte>().count();
    auto originalAllocSize = originalSize * elemByteSize;

    // This check is to pass UNINIT.STACK.MUST check for "weightsSparsityRatio" in klocwork
    VPUX_THROW_WHEN(originalAllocSize == 0, "Denominator should be non-zero when doing division");
    float weightsSparsityRatio = 1.0F - (checked_cast<float>(compressedSize) / checked_cast<float>(originalAllocSize));

    VPUX_THROW_UNLESS(weightsSparsityRatio >= 0.0 && weightsSparsityRatio <= 1.0,
                      "weightsSparsityRatio should be in range [0.0 , 1.0] however get {0}", weightsSparsityRatio);
    return weightsSparsityRatio;
}

///@brief Weights sparsity ratio basically is the math sparsity (the ratio of zero values) but considering the 16 Bytes
/// alignment for weights sets.
///@details A storage element is allocated to a weights set (ICxHxW), which has 16 Bytes alignment HW constraint.
/// Each weights set will be compressed to only include dense values and align to 16 B
/// And the total compressed_size stored in sparsityCompressionAttr, which is calculated by sparsify-weights pass.
/// So ratio can be calculated by 1 - (compressed_size / total_size)
float vpux::VPU::getWeightsSparsityRatio(mlir::Value weights) {
    const auto sparseType = mlir::dyn_cast<vpux::VPU::SparseTensorType>(weights.getType());
    VPUX_THROW_WHEN(sparseType == nullptr, "Not a sparse type");
    const auto sparsityCompressionAttr = sparseType.getSparsityCompression();
    VPUX_THROW_WHEN(sparsityCompressionAttr == nullptr, "sparsity_compressionAttr shouldn't be a nullptr");

    auto log = vpux::Logger("[calculate-sparstiy-ratio-vpunn]", LogLevel::None);
    log.trace("Calculate weights sparsity ratio for Weights {0}", weights.getLoc());
    auto weightsType = mlir::cast<vpux::NDTypeInterface>(weights.getType());
    auto elemType = weightsType.getElementType();
    auto compressedSize = sparsityCompressionAttr.getAllocSize(elemType).count();

    auto weightsSparsityRatio = getWeightsSparsityRatio(weightsType, compressedSize);

    log.trace(" Sparsity ratio: {0}", weightsSparsityRatio);
    return weightsSparsityRatio;
}

VPUNN::VPUDevice vpux::VPU::getVPUDeviceType(config::Platform platform) {
    switch (platform) {
    case config::Platform::NPU3720:
        return VPUNN::VPUDevice::VPU_2_7;
    case config::Platform::NPU4000:
        return VPUNN::VPUDevice::VPU_4_0;
    case config::Platform::NPU5010:
        return VPUNN::VPUDevice::NPU_5_0;
    case config::Platform::NPU5020:
        return VPUNN::VPUDevice::NPU_5_0_W;
    case config::Platform::NPU6010:
        return VPUNN::VPUDevice::NPU_6_0;
    default:
        VPUX_THROW("Unsupported VPU Platform type: '{0}'", platform);
    }
}

// add it as fallback function for getVPUDeviceType
VPUNN::VPUDevice vpux::VPU::getVPUDeviceType(config::ArchKind archKind) {
    switch (archKind) {
    case config::ArchKind::NPU37XX:
        return VPUNN::VPUDevice::VPU_2_7;
    case config::ArchKind::NPU40XX:
        return VPUNN::VPUDevice::VPU_4_0;
    case config::ArchKind::NPU50XX:
        return VPUNN::VPUDevice::NPU_5_0;
    case config::ArchKind::NPU60XX:
        return VPUNN::VPUDevice::NPU_6_0;
    default:
        VPUX_THROW("Unsupported VPU arch type: '{0}'", archKind);
    }
}

VPUNN::VPUDevice vpux::VPU::getVPUDeviceType(mlir::Operation* op) {
    auto platform = config::getPlatform(op);
    return vpux::VPU::getVPUDeviceType(platform);
}

namespace {

std::optional<VPUNN::DataType> getVPUNNFloatType(mlir::Type type) {
    if (type.isBF16()) {
        return VPUNN::DataType::BFLOAT16;
    } else if (type.isF16()) {
        return VPUNN::DataType::FLOAT16;
    } else if (type.isF32()) {
        return VPUNN::DataType::FLOAT32;
    } else if (type.isF64()) {
        return VPUNN::DataType::FLOAT64;
    } else if (mlir::isa<mlir::Float8E5M2Type>(type)) {
        return VPUNN::DataType::BF8;
    } else if (mlir::isa<mlir::Float8E4M3Type, mlir::Float8E4M3FNType>(type)) {
        // VPUNN models both E4M3 encodings with the same HF8 performance class.
        return VPUNN::DataType::HF8;
    } else if (mlir::isa<mlir::Float4E2M1FNType>(type)) {
        return VPUNN::DataType::FLOAT4;
    }
    return std::nullopt;
}

std::optional<VPUNN::DataType> getVPUNNIntegerType(unsigned width, bool isSigned) {
    switch (width) {
    case 1:
        return isSigned ? VPUNN::DataType::INT1 : VPUNN::DataType::UINT1;
    case 2:
        return isSigned ? VPUNN::DataType::INT2 : VPUNN::DataType::UINT2;
    case 4:
        return isSigned ? VPUNN::DataType::INT4 : VPUNN::DataType::UINT4;
    case 8:
        return isSigned ? VPUNN::DataType::INT8 : VPUNN::DataType::UINT8;
    case 16:
        return isSigned ? VPUNN::DataType::INT16 : VPUNN::DataType::UINT16;
    case 32:
        return isSigned ? VPUNN::DataType::INT32 : VPUNN::DataType::UINT32;
    case 64:
        return isSigned ? VPUNN::DataType::INT64 : VPUNN::DataType::UINT64;
    default:
        return std::nullopt;
    }
}

std::optional<VPUNN::DataType> getLegacyVPUNNElementType(mlir::Type type) {
    if (type.isBF16()) {
        return VPUNN::DataType::BFLOAT16;
    } else if (type.isF16()) {
        return VPUNN::DataType::FLOAT16;
    } else if (type.isInteger(CHAR_BIT * sizeof(int8_t))) {
        return VPUNN::DataType::INT8;
    } else if (type.isUnsignedInteger(CHAR_BIT * sizeof(int8_t))) {
        return VPUNN::DataType::UINT8;
    } else if (auto qType = mlir::dyn_cast<mlir::quant::QuantizedType>(type)) {
        auto storageType = qType.getStorageType();
        if (mlir::isa<mlir::Float8E5M2Type>(storageType)) {
            return VPUNN::DataType::BF8;
        } else if (mlir::isa<mlir::Float8E4M3FNType>(storageType)) {
            return VPUNN::DataType::HF8;
        }

        if (qType.getStorageTypeIntegralWidth() == 8) {
            return qType.isSigned() ? VPUNN::DataType::INT8 : VPUNN::DataType::UINT8;
        } else if (qType.getStorageTypeIntegralWidth() == 4) {
            return qType.isSigned() ? VPUNN::DataType::INT4 : VPUNN::DataType::UINT4;
        } else if (qType.getStorageTypeIntegralWidth() == 2) {
            return qType.isSigned() ? VPUNN::DataType::INT2 : VPUNN::DataType::UINT2;
        } else if (qType.getStorageTypeIntegralWidth() == 16) {
            return qType.isSigned() ? VPUNN::DataType::INT16 : VPUNN::DataType::UINT16;
        }
    } else if (type.isF32()) {
        return VPUNN::DataType::FLOAT32;
    } else if (mlir::isa<mlir::Float8E5M2Type>(type)) {
        return VPUNN::DataType::BF8;
    } else if (mlir::isa<mlir::Float8E4M3FNType>(type)) {
        return VPUNN::DataType::HF8;
    } else if (mlir::isa<mlir::quant::QuantileType>(type)) {
        return VPUNN::DataType::INT4;
    }

    // Specifics needed for Shave
    else if (type.isInteger(4)) {
        return VPUNN::DataType::INT4;
    } else if (type.isInteger(CHAR_BIT * sizeof(int32_t))) {
        return VPUNN::DataType::INT32;
    }

    return std::nullopt;
}

bool isLegacyWorkloadType(VPUNN::DataType dataType) {
    switch (dataType) {
    case VPUNN::DataType::BFLOAT16:
    case VPUNN::DataType::FLOAT16:
    case VPUNN::DataType::INT8:
    case VPUNN::DataType::UINT8:
    case VPUNN::DataType::BF8:
    case VPUNN::DataType::HF8:
        return true;
    default:
        return false;
    }
}

bool usesLegacyMapping(VPUNN::VPUDevice device) {
    return device < VPUNN::VPUDevice::NPU_5_0;
}

}  // namespace

std::optional<VPUNN::DataType> vpux::VPU::getVPUNNElementType(mlir::Type type) {
    if (const auto floatType = getVPUNNFloatType(type); floatType.has_value()) {
        return floatType;
    }

    if (const auto qType = mlir::dyn_cast<mlir::quant::QuantizedType>(type)) {
        // The storage type describes the bit pattern the IDU reads; low-precision float storage
        // must not be reported as an integer of the same width.
        if (const auto floatStorage = getVPUNNFloatType(qType.getStorageType()); floatStorage.has_value()) {
            return floatStorage;
        }
        if (const auto intStorage = mlir::dyn_cast<mlir::IntegerType>(qType.getStorageType())) {
            return getVPUNNIntegerType(intStorage.getWidth(), qType.isSigned());
        }
        // Palletized (quantile LUT) storage, including NF4, has no dedicated VPUNN data type on any
        // device; fall back to the plain integer of the same LUT-index storage width.
        if (const auto quantileStorage = mlir::dyn_cast<mlir::quant::QuantileType>(qType.getStorageType())) {
            return getVPUNNIntegerType(quantileStorage.getStorageWidth(), qType.isSigned());
        }
        return std::nullopt;
    }

    // Bare (unwrapped) quantile LUT storage, same rationale as above.
    if (const auto quantileType = mlir::dyn_cast<mlir::quant::QuantileType>(type)) {
        return getVPUNNIntegerType(quantileType.getStorageWidth(), /*isSigned=*/false);
    }

    // Signless integers follow the MLIR convention of being interpreted as signed.
    if (const auto intType = mlir::dyn_cast<mlir::IntegerType>(type)) {
        return getVPUNNIntegerType(intType.getWidth(), !intType.isUnsigned());
    }

    return std::nullopt;
}

std::optional<VPUNN::DataType> vpux::VPU::getVPUNNElementType(mlir::Type type, VPUNN::VPUDevice device) {
    return usesLegacyMapping(device) ? getLegacyVPUNNElementType(type) : VPU::getVPUNNElementType(type);
}

VPUNN::DataType vpux::VPU::getVPUNNWorkloadElementType(mlir::Type type, VPUNN::VPUDevice device) {
    const auto vpunnType = VPU::getVPUNNElementType(type, device);
    if (usesLegacyMapping(device)) {
        return vpunnType.has_value() && isLegacyWorkloadType(vpunnType.value()) ? vpunnType.value()
                                                                                : VPUNN::DataType::BFLOAT16;
    }
    // SE tables (i32), weight tables (si32) and sparsity maps (i1) keep the legacy BF16 DMA cost workaround
    if (device < VPUNN::VPUDevice::NPU_6_0 &&
        (type.isSignlessInteger(32) || type.isSignedInteger(32) || type.isInteger(1))) {
        return VPUNN::DataType::BFLOAT16;
    }
    if (!vpunnType.has_value()) {
        Logger::global().trace("Unsupported data type '{0}' for VPUNN workload; falling back to BFLOAT16", type);
        return VPUNN::DataType::BFLOAT16;
    }
    return vpunnType.value();
}

bool vpux::VPU::isVPUNNSupportedElementType(mlir::Type type, config::ArchKind arch) {
    const auto device = VPU::getVPUDeviceType(arch);
    const auto vpunnType = VPU::getVPUNNElementType(type, device);
    if (!vpunnType.has_value() || !usesLegacyMapping(device)) {
        return vpunnType.has_value();
    }
    // Temporary enablement of 4-bit quantized types; follow up E#103211
    const bool isQuant4 = mlir::isa<mlir::quant::QuantizedType>(type) &&
                          (vpunnType.value() == VPUNN::DataType::INT4 || vpunnType.value() == VPUNN::DataType::UINT4);
    return isQuant4 || isLegacyWorkloadType(vpunnType.value());
}

VPUNN::VPUDevice vpux::VPU::getVPUNNShaveMappingDevice(VPUNN::VPUDevice device) {
    return device < VPUNN::VPUDevice::NPU_6_0 ? VPUNN::VPUDevice::VPU_4_0 : device;
}

VPUNN::Layout vpux::VPU::getVPUNNLayout(const vpux::DimsOrder& vpuxLayout) {
    if (vpuxLayout == vpux::DimsOrder::NHWC || vpuxLayout == vpux::DimsOrder::GNHWC) {
        return VPUNN::Layout::ZXY;
    } else if (vpuxLayout == vpux::DimsOrder::NWHC) {
        return VPUNN::Layout::ZYX;
    } else if (vpuxLayout == vpux::DimsOrder::NWCH) {
        return VPUNN::Layout::YZX;
    } else if (vpuxLayout == vpux::DimsOrder::NCWH) {
        return VPUNN::Layout::YXZ;
    } else if (vpuxLayout == vpux::DimsOrder::NHCW) {
        return VPUNN::Layout::XZY;
    } else if (vpuxLayout == vpux::DimsOrder::NCHW) {
        return VPUNN::Layout::XYZ;
    } else {
        Logger::global().warning("Unsupported vpux layout '{0}' is detected, use default VPUNN Layout 'ZXY'",
                                 vpuxLayout);
    }

    return VPUNN::Layout::ZXY;
}

VPUNN::VPUTensor vpux::VPU::getVPUTensor(ShapeRef shape, mlir::Type elemType, VPUNN::VPUDevice device,
                                         const DimsOrder& layout) {
    const auto nnType = VPU::getVPUNNElementType(elemType, device);
    VPUX_THROW_UNLESS(nnType.has_value(), "Unsupported data type: '{0}'", elemType);
    return VPU::getVPUTensor(shape, nnType.value(), layout);
}

VPUNN::VPUTensor vpux::VPU::getVPUTensor(ShapeRef shape, VPUNN::DataType dataType, const DimsOrder& layout) {
    if (shape.size() == 5) {
        return VPUNN::VPUTensor(
                {
                        static_cast<unsigned int>(shape[DimsGroups5D::Act::W]),
                        static_cast<unsigned int>(shape[DimsGroups5D::Act::H]),
                        static_cast<unsigned int>(shape[DimsGroups5D::Act::C]),
                        static_cast<unsigned int>(shape[DimsGroups5D::Act::G] * shape[DimsGroups5D::Act::N]),
                },
                dataType, getVPUNNLayout(layout));
    } else if (shape.size() == 4) {
        return VPUNN::VPUTensor(
                {
                        static_cast<unsigned int>(shape[Dims4D::Act::W]),
                        static_cast<unsigned int>(shape[Dims4D::Act::H]),
                        static_cast<unsigned int>(shape[Dims4D::Act::C]),
                        static_cast<unsigned int>(shape[Dims4D::Act::N]),
                },
                dataType, getVPUNNLayout(layout));
    } else {
        VPUX_THROW("Not supported shape, with number of dimensions = {0}", shape.size());
    }
}

VPUNN::ExecutionMode vpux::VPU::getExecutionMode(VPU::MPEMode mpeMode) {
    switch (mpeMode) {
    case VPU::MPEMode::VECTOR:
        return VPUNN::ExecutionMode::VECTOR;
    case VPU::MPEMode::MATRIX:
        return VPUNN::ExecutionMode::MATRIX;
    case VPU::MPEMode::VECTOR_FP16:
        return VPUNN::ExecutionMode::VECTOR_FP16;
    case VPU::MPEMode::CUBOID_16x16:
        return VPUNN::ExecutionMode::CUBOID_16x16;
    case VPU::MPEMode::CUBOID_8x16:
        return VPUNN::ExecutionMode::CUBOID_8x16;
    case VPU::MPEMode::CUBOID_4x16:
        return VPUNN::ExecutionMode::CUBOID_4x16;
    case VPU::MPEMode::DCIM_IC128:
        return VPUNN::ExecutionMode::dCIM_32x128;
    default:
        VPUX_THROW("Unsupported MPE mode type: '{0}'", mpeMode);
    }
}

namespace {

VPUNN::MPEEngine mapMPEEngine(vpux::VPU::MPEEngine60XXMode value) {
    return (value == vpux::VPU::MPEEngine60XXMode::DCIM) ? VPUNN::MPEEngine::DCIM : VPUNN::MPEEngine::SCL;
}

}  // namespace

VPUNN::MPEEngine vpux::VPU::getVPUNNMPEEngine(std::optional<VPU::MPEEngineAttr> mpeEngine) {
    // Default if attribute absent
    if (!mpeEngine.has_value()) {
        return VPUNN::MPEEngine::SCL;
    }

    VPU::MPEEngineAttr attr = mpeEngine.value();

    if (attr == nullptr) {
        return VPUNN::MPEEngine::SCL;
    }

    return llvm::TypeSwitch<VPU::MPEEngineAttr, VPUNN::MPEEngine>(attr)
            .Case<vpux::VPU::MPEEngine60XXAttr>([](vpux::VPU::MPEEngine60XXAttr mpeEngineAttr) {
                auto mode = mpeEngineAttr.getMode();
                VPUX_THROW_WHEN(mode == nullptr, "MPEEngine60XXAttr has null mode");
                return mapMPEEngine(mode.getValue());
            })
            .Case<vpux::VPU::MPEEngine37XXAttr>([](vpux::VPU::MPEEngine37XXAttr mpeEngineAttr) {
                auto mode = mpeEngineAttr.getMode();
                VPUX_THROW_WHEN(mode == nullptr, "MPEEngine37XXAttr has null mode");
                return VPUNN::MPEEngine::SCL;
            })
            .Default([](VPU::MPEEngineAttr unknown) -> VPUNN::MPEEngine {
                VPUX_THROW("Unsupported MPEEngineAttr kind: '{0}'", unknown);
            });
}

namespace {

/*
 * Determines the appropriate SOK layer strategy based on the distribution mode and architecture.
 *
 * SOK_NO_BROADCAST is used for specific architectures (>NPU40XX) to provide more accurate cost calculations
 * Mode DistributionMode::DUPLICATED | DistributionMode::SEGMENTED maps to VPUNN::VPUTilingStrategy::SOK
 * Mode DistributionMode::SEGMENTED maps to VPUNN::VPUTilingStrategy::SOK_NO_BROADCAST
 *
 * For other architectures, both SOK modes map to VPUNN::VPUTilingStrategy::SOK
 * SOK_NO_BROADCAST is only utilized when the VPUNN cost is invalid for SOK to avoid performance regressions
 */
VPUNN::VPUTilingStrategy getSOKLayerStrategy(vpux::VPU::DistributionMode distributionMode,
                                             vpux::config::ArchKind arch) {
    if (distributionMode == vpux::VPU::DistributionMode::SEGMENTED && arch > vpux::config::ArchKind::NPU40XX) {
        return VPUNN::VPUTilingStrategy::SOK_NO_BROADCAST;
    }
    return VPUNN::VPUTilingStrategy::SOK;
}

}  // namespace

/**
 * @param nTiles the number of CMX tiles
 * @param nDPUs Number of DPU per CMX tile
 * @param nSHVs the number of Act_Shave per CMX tiles
 * @param prefetching a boolean to determine whether to prefetch
 * @param distributionMode the tensor distribution mode
 */
VPUNN::VPULayerStrategy vpux::VPU::getVPULayerStrategy(VPU::MultiClusterStrategy strategy, size_t nDPUs, size_t nTiles,
                                                       config::ArchKind arch, size_t nSHVs, bool prefetching,
                                                       DistributionMode distributionMode, mlir::Operation* op) {
    VPUNN::VPULayerStrategy VPUNNStrategy;
    VPUNNStrategy.nDPUs = static_cast<unsigned int>(nDPUs);
    VPUNNStrategy.nSHVs = static_cast<unsigned int>(nSHVs);
    VPUNNStrategy.nTiles = static_cast<unsigned int>(nTiles);
    VPUNNStrategy.prefetching = prefetching;

    switch (strategy) {
    case VPU::MultiClusterStrategy::SplitOverHeight:
    case VPU::MultiClusterStrategy::SplitOverHeightOverlapped:
    case VPU::MultiClusterStrategy::HKSwitch:
    // TODO:[E-122321] Investigate if VPUNN Cost Model supports multiple batch query.
    // As a workaround, we set SOB MC to SOH tiling strategy for now.
    case VPU::MultiClusterStrategy::SplitOverBatch:
        VPUNNStrategy.tiling_strategy = mlir::isa_and_nonnull<VPU::NCEPermuteOp>(op)
                                                ? VPUNN::VPUTilingStrategy::SOW
                                                : VPUNN::VPUTilingStrategy::SOH_Overlapped;
        return VPUNNStrategy;
    case VPU::MultiClusterStrategy::SplitOverKernel:
        VPUNNStrategy.tiling_strategy = mlir::isa_and_nonnull<VPU::NCEPermuteOp>(op)
                                                ? VPUNN::VPUTilingStrategy::SOH_Overlapped
                                                : getSOKLayerStrategy(distributionMode, arch);
        return VPUNNStrategy;
    case VPU::MultiClusterStrategy::Clustering:
        VPUNNStrategy.tiling_strategy = VPUNN::VPUTilingStrategy::NONE;
        return VPUNNStrategy;
    case VPU::MultiClusterStrategy::SplitOverWidth:
        VPUNNStrategy.tiling_strategy = VPUNN::VPUTilingStrategy::SOW;
        return VPUNNStrategy;
    case VPU::MultiClusterStrategy::SplitOverHeightKernel:
        VPUNNStrategy.tiling_strategy = VPUNN::VPUTilingStrategy::SOHK;
        return VPUNNStrategy;
    case VPU::MultiClusterStrategy::SplitOverHeightWidth:
        VPUNNStrategy.tiling_strategy = VPUNN::VPUTilingStrategy::SOHW;
        return VPUNNStrategy;
    // TODO: [E-126102] Cost model for Grouped MatMul
    case VPU::MultiClusterStrategy::SplitOverGroup:
        VPUNNStrategy.tiling_strategy = VPUNN::VPUTilingStrategy::NONE;
        return VPUNNStrategy;
    default:
        VPUX_THROW("Unsupported cluster-tiling strategy: '{0}' in VPUNN", strategy);
    }
}

namespace {

void correctParamsForNcePermute(Shape& inputShape, Shape& outputShape, PadInfo& padding) {
    // Bottom_pad is for output channel alignment(align to 4/16) in NCE Permute
    // workloads. We don't need it in final workloads and must set zero before passing to VPUNN
    padding.bottom = 0;

    // IC is the true compute shape for NCE Permute workloads
    // Need keep OC == IC for eltwise workloads check in VPUNN
    // E.g., nce permute : in {6, 120, 640} out {16, 120, 640}. The real OC = IC = 6
    auto IH = inputShape[Dims4D::Act::H];
    auto IW = inputShape[Dims4D::Act::W];
    auto IC = inputShape[Dims4D::Act::C];

    auto OH = outputShape[Dims4D::Act::H];
    auto OW = outputShape[Dims4D::Act::W];
    auto OC = IC;

    // Correct input and output compute shape for NCE.Permute workloads
    // The original input&output layouts are NCHW->NHWC. We need to use the shape casting
    // to NHWC->NWCH for VPUNN cost calculation.
    inputShape[Dims4D::Act::C] = IW;
    inputShape[Dims4D::Act::H] = IC;
    inputShape[Dims4D::Act::W] = IH;
    outputShape[Dims4D::Act::C] = OW;
    outputShape[Dims4D::Act::H] = OC;
    outputShape[Dims4D::Act::W] = OH;
}

void setAutopadFields(VPUNN::DPUWorkload& workload, const VPUIP::WorkloadCostParams& params) {
    // The workloads that use the IDU / ODU autopad features must be explicitly marked for VPUNN to correctly calculate
    // their cost.
    // Note: Compressed Convolutions are an alternative way to avoid padding the input channels to 16, by only
    // padding them to 4. For these workloads, VPUNN does not expect the IDU autopad to be marked as enabled
    const auto usesIDUAutopad =
            workload.inputs[0].z() < VPU::NCEInvariant::VPU_CHANNEL_ALIGNMENT && !params.isNceCompressConv;
    const auto usesODUAutopad = workload.outputs[0].z() % VPU::NCEInvariant::VPU_CHANNEL_ALIGNMENT != 0;
    if (usesIDUAutopad) {
        workload.input_autopad = true;
    }
    if (usesODUAutopad) {
        workload.output_autopad = true;
    }
}

}  // namespace

VPUNN::DPULayer vpux::VPU::getDPULayer(const VPUIP::WorkloadCostParams& params) {
    VPUX_THROW_WHEN(params.kernelSize.size() < 2, "Kernel array size less than 2");
    const unsigned int KY = checked_cast<unsigned int>(params.kernelSize[Dims4D::Kernel::Y.ind()]);
    const unsigned int KX = checked_cast<unsigned int>(params.kernelSize[Dims4D::Kernel::X.ind()]);

    VPUX_THROW_WHEN(params.kernelStride.size() < 2, "Kernel stride array size less than 2");
    const unsigned int SY = checked_cast<unsigned int>(params.kernelStride[Dims4D::Strides::Y.ind()]);
    const unsigned int SX = checked_cast<unsigned int>(params.kernelStride[Dims4D::Strides::X.ind()]);

    const auto opType = getOperationType(params.nceTaskType);

    auto padsConf = params.padInfo;

    const auto OW = params.outputShape[Dims4D::Act::W];
    const auto OH = params.outputShape[Dims4D::Act::H];
    auto OC = params.outputShape[Dims4D::Act::C];
    const auto ON = params.outputShape[Dims4D::Act::N];

    const auto IW = (OW - 1) * SX + KX - padsConf.left - padsConf.right;
    const auto IH = (OH - 1) * SY + KY - padsConf.top - padsConf.bottom;
    auto IC = params.inputShape[Dims4D::Act::C];
    const auto IN = ON;

    auto inputTensorShape = Shape({IN, IC, IH, IW});
    auto outputTensorShape = Shape({ON, OC, OH, OW});

    // [VPUNN error code fix] Correct pad and align compute shape for NCE.Permute workloads
    if (params.isNcePermute) {
        correctParamsForNcePermute(inputTensorShape, outputTensorShape, padsConf);
    }

    const auto outputTensor =
            VPU::getVPUTensor(outputTensorShape, params.outDataType, params.vpuDevice, params.outOrder);
    const auto inputTensor = VPU::getVPUTensor(inputTensorShape, params.inDataType, params.vpuDevice, params.inOrder);

    auto vpunnLayer =
            VPUNN::DPULayer(params.vpuDevice, opType, {inputTensor}, {outputTensor}, {KX, KY}, {SX, SY},
                            {static_cast<unsigned int>(padsConf.top), static_cast<unsigned int>(padsConf.bottom),
                             static_cast<unsigned int>(padsConf.left), static_cast<unsigned int>(padsConf.right)});

    VPUX_THROW_WHEN(params.isWeightsSparsityEnabled && (params.weightsSparsityRatio == 0.),
                    "Invalid sparsity ratio zero");
    vpunnLayer.set_weight_sparsity(params.isWeightsSparsityEnabled, params.weightsSparsityRatio);

    if (params.weightsDataType.has_value()) {
        const auto weightsType = getVPUNNElementType(params.weightsDataType.value(), params.vpuDevice);
        // U2 is not supported in NPU40XX cost model, so use U4 to avoid invalid cost
        vpunnLayer.weight_type = params.arch == config::ArchKind::NPU40XX && weightsType == VPUNN::DataType::UINT2
                                         ? VPUNN::DataType::UINT4
                                         : weightsType;
    }

    if (params.sepInfo.has_value()) {
        vpunnLayer.sep_activators = getSEPModeInfo(params.sepInfo.value());
    }

    // set superdense
    if (vpux::VPU::NCESparsity::isSuperdenseRequired(params.outOrder, params.outputShape, params.outDataType)) {
        vpunnLayer.superdense_memory = true;
    }

    setAutopadFields(vpunnLayer, params);

    vpunnLayer.mpe_engine = getVPUNNMPEEngine(params.mpeEngine);

    return vpunnLayer;
}

std::vector<VPUNN::DPULayer> vpux::VPU::getPerClusterDPULayers(VPU::NCEOpInterface nceOp,
                                                               const VPUIP::WorkloadCostParams& params, Logger log) {
    VPUX_THROW_WHEN(params.kernelSize.size() < 2, "Kernel array size less than 2");
    const auto KY = params.kernelSize[Dims4D::Kernel::Y.ind()];
    const auto KX = params.kernelSize[Dims4D::Kernel::X.ind()];

    VPUX_THROW_WHEN(params.kernelStride.size() < 2, "Kernel stride array size less than 2");
    const auto SY = params.kernelStride[Dims4D::Strides::Y.ind()];
    const auto SX = params.kernelStride[Dims4D::Strides::X.ind()];

    const auto opType = getOperationType(params.nceTaskType);

    const auto getPerClusterShapes = [&](VPU::DistributedTensorType distributedType,
                                         bool isOutput = false) -> SmallVector<Shape> {
        if (distributedType != nullptr) {
            // For output tensor, compute shape is required to get correct shapes for computation
            // For input tensor, memory shape is required to ignore HALO region
            return isOutput ? distributedType.getPerClusterComputeShapes()
                            : distributedType.getPerClusterMemoryShapes();
        }
        return isOutput ? SmallVector({params.outputShape}) : SmallVector({params.inputShape});
    };

    // OutputTensors and InputTensors
    auto clusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(nceOp.getOperation());
    if (clusteredOp == nullptr) {
        return std::vector<VPUNN::DPULayer>({getDPULayer(params)});
    }
    auto outputDistributedType = getDistributedTensor(clusteredOp->getResult(0));
    auto actInputDistributedType = getDistributedTensor(clusteredOp->getOperand(0));
    if (outputDistributedType == nullptr || actInputDistributedType == nullptr) {
        // When the distributedTypes are not created, generate distributedTypes from strategy
        auto strategy = params.layerStrategy;
        const auto offsets = Shape(params.outputShape.size(), 0);
        auto outType = mlir::cast<vpux::NDTypeInterface>(clusteredOp->getResult(0).getType());
        if (mlir::isa<VPU::SparseTensorType, VPUIP::SparseBufferType>(outType)) {
            outType = mlir::cast<vpux::NDTypeInterface>(getEffectiveSparseOutputType(outType));
        }
        outType = outType.extractDenseTile(offsets, params.outputShape);

        // Adjust numClusters based on the tiled output shape
        // When tiling occurs, the tile shape may be smaller than the full output shape.
        // For strategies that distribute along a specific dimension, numClusters should be
        // limited by the size of that dimension in the tile.
        // For example: SOB splits over batch, SOH splits over height, SOK splits over channels
        auto numClusters = VPU::getOptimalNumClusters(clusteredOp, params.outputShape, strategy);

        outputDistributedType = mlir::cast<VPU::DistributedTensorType>(
                getDistributedOutputTypeFromOp(clusteredOp, outType, numClusters, strategy));
        auto inType = mlir::cast<vpux::NDTypeInterface>(clusteredOp->getOperand(0).getType());
        if (mlir::isa<VPU::SparseTensorType, VPUIP::SparseBufferType>(inType)) {
            inType = mlir::cast<vpux::NDTypeInterface>(getEffectiveSparseOutputType(inType));
        }
        inType = inType.extractDenseTile(offsets, params.inputShape);
        actInputDistributedType = mlir::cast<VPU::DistributedTensorType>(getDistributedActivationTypeFromOp(
                clusteredOp, clusteredOp->getOpOperand(0), inType, numClusters, strategy));
    }
    auto outputPerClusterShapes = getPerClusterShapes(outputDistributedType, true);
    auto actInputPerClusterShapes = getPerClusterShapes(actInputDistributedType);
    auto outputPerClusterPaddings = SmallVector<PadInfo>(outputPerClusterShapes.size(), params.padInfo);
    const auto numClusters = outputPerClusterShapes.size();

    // For ops with active ODU transforms (S2D/D2S), track per-cluster pre-ODU shapes
    // so the VPUNN output tensors reflect what the hardware actually processes.
    auto outputPerClusterPreODUShapes =
            SmallVector<Shape>(outputPerClusterShapes.begin(), outputPerClusterShapes.end());
    const auto oduScalesForClusters = VPU::getODUScaling(nceOp.getOperation());

    if (outputDistributedType.getDistribution().getMode().getValue() != VPU::DistributionMode::DUPLICATED) {
        auto outputPerClusterOffsets = outputDistributedType.getPerClusterComputeShapeOffsets();
        auto numTiles = vpux::parseIntArrayAttr<int64_t>(outputDistributedType.getDistribution().getNumTiles());
        auto numTilesShape = Shape(numTiles);

        for (auto index : irange(numClusters)) {
            TileInfo outputTile(outputPerClusterShapes[index], outputPerClusterOffsets[index], numTilesShape);
            auto result = VPU::invertODUScaling(oduScalesForClusters, outputTile, nceOp->getLoc());
            // We should never generate a tile that cannot be inverted to pre-ODU tile
            VPUX_THROW_WHEN(mlir::failed(result), "Failed to invert to pre-ODU tile at cluster {0}, op '{1}' at '{2}'",
                            index, nceOp->getName(), nceOp.getLoc());
            outputTile = result.value();
            outputPerClusterPreODUShapes[index] = outputTile.shape;
            auto padsTileConf = backInferPadsTile(outputTile, params.fullInputShape, params.padInfo, ArrayRef({KY, KX}),
                                                  ArrayRef({SY, SX}));
            outputPerClusterPaddings[index] = padsTileConf;
        }
    } else if (!oduScalesForClusters.empty()) {
        // DUPLICATED: all clusters share the same full output; still need pre-ODU shape.
        for (auto index : irange(numClusters)) {
            const auto result = VPU::invertODUScaling(
                    oduScalesForClusters, SmallVector<int64_t>(outputPerClusterShapes[index].raw()), nceOp->getLoc());
            VPUX_THROW_WHEN(mlir::failed(result), "Failed to invert to pre-ODU tile at cluster {0}, op '{1}' at '{2}'",
                            index, nceOp->getName(), nceOp.getLoc());
            outputPerClusterPreODUShapes[index] = Shape(result.value());
        }
    }

    // From this point onwards, use only preODU shapes for output tensors, as they reflect the actual compute shapes for
    // the DPU.

    auto adjustInputOutputShape = [&]() {
        // For non-conv operations, the compute IC equal to OC
        // Input memory shapes' IC might be bigger than actual compute IC because of possible broadcast
        const auto useOCAsIC =
                (!mlir::isa<VPU::NCEConvolutionOp, VPU::NCECompressConvolutionOp, VPU::NCEPermuteOp>(
                        nceOp.getOperation())) &&
                (outputPerClusterPreODUShapes[0][Dims4D::Act::C] != actInputPerClusterShapes[0][Dims4D::Act::C]) &&
                !canAutopadOutput(nceOp.getOperation());
        const auto inputMode = actInputDistributedType.getDistribution().getMode().getValue();
        // Only have memory shapes for input
        // Memory shapes could be bigger than actual compute shapes because of possible broadcast
        // Back infer input shapes from output shapes for these cases
        const auto useBackInferredHW =
                inputMode == VPU::DistributionMode::OVERLAPPED || inputMode == VPU::DistributionMode::DUPLICATED;
        for (auto clusterId : irange(outputPerClusterPreODUShapes.size())) {
            if (useOCAsIC) {
                actInputPerClusterShapes[clusterId][Dims4D::Act::C] =
                        outputPerClusterPreODUShapes[clusterId][Dims4D::Act::C];
            }
            if (useBackInferredHW) {
                // Use pre-ODU output shape so that the back-inferred input H/W matches
                // the actual DPU computation dimensions rather than the post-transform values.
                actInputPerClusterShapes[clusterId][Dims4D::Act::W] =
                        (outputPerClusterPreODUShapes[clusterId][Dims4D::Act::W] - 1) * SX + KX -
                        outputPerClusterPaddings[clusterId].left - outputPerClusterPaddings[clusterId].right;
                actInputPerClusterShapes[clusterId][Dims4D::Act::H] =
                        (outputPerClusterPreODUShapes[clusterId][Dims4D::Act::H] - 1) * SY + KY -
                        outputPerClusterPaddings[clusterId].top - outputPerClusterPaddings[clusterId].bottom;
            }

            // [VPUNN error code fix] Correct pad and align compute shape for NCE.Permute workloads
            if (params.isNcePermute) {
                auto adjustActInputShape = actInputPerClusterShapes[clusterId];
                auto adjustOutputShape = outputPerClusterPreODUShapes[clusterId];
                auto adjustPadding = outputPerClusterPaddings[clusterId];
                correctParamsForNcePermute(adjustActInputShape, adjustOutputShape, adjustPadding);
                outputPerClusterPaddings[clusterId] = std::move(adjustPadding);
                actInputPerClusterShapes[clusterId] = std::move(adjustActInputShape);
                outputPerClusterPreODUShapes[clusterId] = std::move(adjustOutputShape);
            }
        }
    };

    adjustInputOutputShape();

    VPUX_THROW_UNLESS(outputPerClusterPreODUShapes.size() == outputPerClusterPaddings.size() &&
                              outputPerClusterPreODUShapes.size() == actInputPerClusterShapes.size(),
                      "Invalid per cluster split, shape size {0} but padding size {1}, act input size {2}",
                      outputPerClusterPreODUShapes.size(), outputPerClusterPaddings.size(),
                      actInputPerClusterShapes.size());

    log.trace("Split op {0} into {1} clusters", nceOp->getName(), numClusters);

    std::vector<VPUNN::VPUTensor> outputTensors;
    std::vector<VPUNN::VPUTensor> actInputTensors;
    std::vector<PadInfo> outputPaddings;
    outputTensors.reserve(numClusters);
    actInputTensors.reserve(numClusters);
    outputPaddings.reserve(numClusters);

    for (auto index : irange(numClusters)) {
        const auto& outputOneClusterShape = outputPerClusterPreODUShapes[index];
        auto inputOneClusterShape = actInputPerClusterShapes[index];
        outputTensors.push_back(
                VPU::getVPUTensor(outputOneClusterShape, params.outDataType, params.vpuDevice, params.outOrder));
        actInputTensors.push_back(
                VPU::getVPUTensor(inputOneClusterShape, params.inDataType, params.vpuDevice, params.inOrder));
        outputPaddings.push_back(outputPerClusterPaddings[index]);
    }

    std::vector<VPUNN::DPULayer> vpunnLayers;
    vpunnLayers.reserve(numClusters);

    // Set VPUNN layer attributes
    unsigned int outputWriteTiles = 1;  // how many clusters the workload is broadcast to. 1 if no broadcast
    VPUNN::ISIStrategy isiStrategy = getISIStrategyForType(
            outputDistributedType, outputWriteTiles);  // if the workload's output needs broadcast per channel

    for (auto index : irange(numClusters)) {
        auto vpunnLayer = VPUNN::DPULayer(params.vpuDevice, opType, {actInputTensors[index]}, {outputTensors[index]},
                                          {static_cast<unsigned int>(KX), static_cast<unsigned int>(KY)},
                                          {static_cast<unsigned int>(SX), static_cast<unsigned int>(SY)},
                                          {static_cast<unsigned int>(outputPerClusterPaddings[index].top),
                                           static_cast<unsigned int>(outputPerClusterPaddings[index].bottom),
                                           static_cast<unsigned int>(outputPerClusterPaddings[index].left),
                                           static_cast<unsigned int>(outputPerClusterPaddings[index].right)});
        // act_sparsity is not set in compiler, because the act input sparsity is unknown to compiler
        // SEP attributes unset. Track E#158943
        // halo not required for accurate cost, but better to have it. Track E#158946
        vpunnLayer.set_weight_sparsity(params.isWeightsSparsityEnabled, params.weightsSparsityRatio);
        vpunnLayer.isi_strategy = isiStrategy;
        vpunnLayer.output_write_tiles = outputWriteTiles;
        auto inputTwoType = nceOp->getNumOperands() > 1 ? nceOp->getOperand(1).getType() : nullptr;
        auto input1Swizzling = getVPUNNSwizzlingKey(actInputDistributedType);
        auto input2Swizzling = getVPUNNSwizzlingKey(inputTwoType);
        vpunnLayer.input_swizzling = {input1Swizzling, input2Swizzling};
        vpunnLayer.output_swizzling = {getVPUNNSwizzlingKey(outputDistributedType)};
        if (params.weightsDataType.has_value()) {
            vpunnLayer.weight_type = getVPUNNElementType(params.weightsDataType.value(), params.vpuDevice);
        }
        if (params.ppeAttr != nullptr) {
            vpunnLayer.activation_function = getVPUNNActivationFunction(params.ppeAttr);
        }
        if (VPU::NCESparsity::isSuperdenseRequired(params.outOrder, outputPerClusterPreODUShapes[index],
                                                   params.outDataType)) {
            vpunnLayer.superdense_memory = true;
        }

        setAutopadFields(vpunnLayer, params);

        vpunnLayer.mpe_engine = getVPUNNMPEEngine(params.mpeEngine);

        vpunnLayers.push_back(std::move(vpunnLayer));
    }
    return vpunnLayers;
}

std::vector<VPUNN::SHAVEWorkload> vpux::VPU::getPerClusterShaveWorkloads(
        VPU::SWOpInterface swOp, const VPUIP::ShaveWorkloadCostParams& params, Logger log,
        std::vector<std::pair<NDTypeInterface, TensorDistributionMap>> tileTypes) {
    VPUX_THROW_WHEN(tileTypes.empty(), "getPerClusterShaveWorkloads: tileTypes can't be empty for op '{0}' at '{1}'",
                    swOp->getName(), swOp->getLoc());

    const auto numClusters = params.numTiles;

    const auto getPerClusterShape = [&](const VPU::DistributionInfo& distributedInfo, size_t inputIndex = 0,
                                        bool isOutput = false) -> SmallVector<Shape> {
        // For output tensor, compute shape is required to get correct shapes for computation
        // For input tensor, memory shape is required to ignore HALO region
        SmallVector<Shape> shapes;
        if (isOutput) {
            for (auto shape : distributedInfo.getComputeShapes()) {
                shapes.push_back(Shape(shape));
            }
        } else {
            for (auto shape : distributedInfo.getMemoryShapes()) {
                shapes.push_back(Shape(shape));
            }
        }
        if (shapes.empty()) {
            return isOutput ? SmallVector(numClusters, params.outputShapes[0])
                            : SmallVector(numClusters, params.inputShapes[inputIndex]);
        }
        return shapes;
    };

    SmallVector<SmallVector<Shape>> inputsPerClusterShapes;
    SmallVector<SmallVector<Shape>> outputsPerClusterShapes;

    for (const auto& tileTypeIdx : irange(tileTypes.size())) {
        const auto& tileType = tileTypes[tileTypeIdx];
        if (tileTypeIdx < tileTypes.size() - 1) {
            // input shapes
            if (tileType.second.empty()) {
                const auto shape = Shape(tileType.first.getShape().raw());
                inputsPerClusterShapes.push_back(SmallVector(numClusters, shape));
            } else {
                for (const auto& [_, distribution] : tileType.second) {
                    inputsPerClusterShapes.push_back(getPerClusterShape(distribution, tileTypeIdx, false));
                }
            }
        } else {
            // output shapes
            if (tileType.second.empty()) {
                const auto shape = Shape(tileType.first.getShape().raw());
                outputsPerClusterShapes.push_back(SmallVector(numClusters, shape));
            } else {
                for (const auto& [_, distribution] : tileType.second) {
                    outputsPerClusterShapes.push_back(getPerClusterShape(distribution, tileTypeIdx, true));
                }
            }
        }
    }

    log.trace("Split op {0} into {1} clusters", swOp->getName(), numClusters);

    std::vector<VPUNN::SHAVEWorkload> vpunnLayers;
    const auto vpuDevice = getVPUNNShaveMappingDevice(getVPUDeviceType(params.arch));

    for (auto clusterIdx : irange(numClusters)) {
        std::vector<VPUNN::VPUTensor> outputTensors;
        std::vector<VPUNN::VPUTensor> actInputTensors;

        for (size_t i = 0; i < outputsPerClusterShapes.size(); i++) {
            const auto& outType = outputsPerClusterShapes[i][clusterIdx];
            outputTensors.push_back(VPU::getVPUTensor(outType, params.outDataTypes[i], vpuDevice, params.outOrders[i]));
        }

        for (size_t i = 0; i < inputsPerClusterShapes.size(); i++) {
            const auto& inType = inputsPerClusterShapes[i][clusterIdx];
            actInputTensors.push_back(VPU::getVPUTensor(inType, params.inDataTypes[i], vpuDevice, params.inOrders[i]));
        }

        auto vpunnLayer = getVPUNNSWKernelOp(swOp, std::move(outputTensors), std::move(actInputTensors));
        if (vpunnLayer) {
            vpunnLayers.push_back(std::move(*vpunnLayer));
        }
    }

    return vpunnLayers;
}

std::vector<VPUNN::SHAVEWorkload> vpux::VPU::getPerClusterShaveWorkloads(VPU::SWOpInterface swOp,
                                                                         const VPUIP::ShaveWorkloadCostParams& params,
                                                                         Logger log) {
    const auto getPerClusterShapes = [&](VPU::DistributedTensorType distributedType, int index,
                                         bool isOutput = false) -> SmallVector<Shape> {
        if (distributedType != nullptr) {
            // For output tensor, compute shape is required to get correct shapes for computation
            // For input tensor, memory shape is required to ignore HALO region
            return isOutput ? distributedType.getPerClusterComputeShapes()
                            : distributedType.getPerClusterMemoryShapes();
        }
        return isOutput ? SmallVector({params.outputShapes[index]}) : SmallVector({params.inputShapes[index]});
    };

    const auto getPerClusterShape = [&](VPU::DistributedTensorType distributedType,
                                        bool isOutput = false) -> SmallVector<Shape> {
        return getPerClusterShapes(distributedType, 0, isOutput);
    };

    // OutputTensors and InputTensors
    auto clusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(swOp.getOperation());
    if (clusteredOp == nullptr) {
        std::vector<VPUNN::SHAVEWorkload> workloads;
        auto workloadPtr = getVPUNNSWKernelOp(swOp);
        if (workloadPtr) {
            workloads.push_back(std::move(*workloadPtr));
        }
        return workloads;
    }

    auto strategy = params.layerStrategy;
    auto numClusters = params.numTiles;
    auto archKind = config::getArch(swOp.getOperation());

    SmallVector<VPU::DistributedTensorType> outputDistributedTypes;
    // For devices up to 40XX, preserve old behavior: only process first output (index 0)
    const size_t numOutputs = (archKind <= config::ArchKind::NPU40XX) ? 1 : params.outputShapes.size();
    for (size_t outIdx = 0; outIdx < numOutputs; outIdx++) {
        const auto offsets = Shape(params.outputShapes[outIdx].size(), 0);
        auto outputDistributedType = getDistributedTensor(clusteredOp->getResult(outIdx));
        if (outputDistributedType == nullptr) {
            // When the distributedTypes are not created, generate distributedTypes from strategy
            auto outType = mlir::cast<vpux::NDTypeInterface>(clusteredOp->getResult(outIdx).getType());
            outType = outType.extractDenseTile(offsets, params.outputShapes[outIdx]);
            outputDistributedType = mlir::cast<VPU::DistributedTensorType>(
                    getDistributedOutputTypeFromOp(clusteredOp, outType, numClusters, strategy));
        }
        outputDistributedTypes.push_back(outputDistributedType);
    }

    SmallVector<VPU::DistributedTensorType> actInputDistributedTypes;
    for (size_t i = 0; i < params.inputShapes.size(); i++) {
        const auto offsets = Shape(params.inputShapes[i].size(), 0);
        auto& operand = clusteredOp->getOpOperand(i);
        auto distributedType = getDistributedTensor(operand.get());
        if (distributedType == nullptr) {
            auto inType = mlir::cast<vpux::NDTypeInterface>(operand.get().getType());
            inType = inType.extractDenseTile(offsets, params.inputShapes[i]);
            distributedType = mlir::cast<VPU::DistributedTensorType>(
                    getDistributedActivationTypeFromOp(clusteredOp, operand, inType, numClusters, strategy));
        }
        actInputDistributedTypes.push_back(distributedType);
    }
    log.trace("Number of input distributed types: {0}", actInputDistributedTypes.size());
    log.trace("Number of output distributed types: {0}", outputDistributedTypes.size());

    std::vector<SmallVector<Shape>> outputPerClusterShapes;
    // For devices up to 40XX, preserve old behavior: use getPerClusterShape (single output)
    if (archKind <= config::ArchKind::NPU40XX) {
        auto perClusterShapes = getPerClusterShape(outputDistributedTypes[0], true);
        outputPerClusterShapes.push_back(std::move(perClusterShapes));
    } else {
        for (size_t outIdx = 0; outIdx < outputDistributedTypes.size(); outIdx++) {
            auto perClusterShapes = getPerClusterShapes(outputDistributedTypes[outIdx], outIdx, true);
            outputPerClusterShapes.push_back(std::move(perClusterShapes));
        }
    }

    std::vector<SmallVector<Shape>> actInputPerClusterShapes;
    for (size_t i = 0; i < actInputDistributedTypes.size(); i++) {
        auto inputPerClusterShapes = getPerClusterShapes(actInputDistributedTypes[i], i);
        actInputPerClusterShapes.push_back(std::move(inputPerClusterShapes));
    }

    log.trace("Split op {0} into {1} clusters", swOp->getName(), numClusters);

    std::vector<VPUNN::VPUTensor> outputTensors;
    std::vector<VPUNN::VPUTensor> actInputTensors;
    int number_of_tensors = archKind <= config::ArchKind::NPU40XX ? 1 : params.outDataTypes.size();
    outputTensors.reserve(numClusters * number_of_tensors);
    const auto vpuDevice = getVPUNNShaveMappingDevice(getVPUDeviceType(params.arch));
    actInputTensors.reserve(numClusters * actInputPerClusterShapes.size());

    for (auto index : irange(numClusters)) {
        for (size_t j = 0; j < params.outDataTypes.size(); ++j) {
            const auto& outputOneClusterShape = outputPerClusterShapes[j][index];
            outputTensors.push_back(
                    VPU::getVPUTensor(outputOneClusterShape, params.outDataTypes[j], vpuDevice, params.outOrders[j]));
        }

        for (size_t i = 0; i < (actInputPerClusterShapes.size()); i++) {
            const auto& inType = actInputPerClusterShapes[i][index];
            actInputTensors.push_back(VPU::getVPUTensor(inType, params.inDataTypes[i], vpuDevice, params.inOrders[i]));
        }
    }

    std::vector<VPUNN::SHAVEWorkload> vpunnLayers;
    vpunnLayers.reserve(numClusters);

    for (auto index : irange(numClusters)) {
        std::vector<VPUNN::VPUTensor> inputsVector;
        std::vector<VPUNN::VPUTensor> outputsVector;

        for (size_t i = 0; i < actInputPerClusterShapes.size(); i++) {
            inputsVector.push_back(actInputTensors[index * actInputPerClusterShapes.size() + i]);
        }

        for (size_t j = 0; j < params.outDataTypes.size(); j++) {
            outputsVector.push_back(outputTensors[index * params.outDataTypes.size() + j]);
        }

        // For devices up to 40XX, preserve old behavior: pass single output tensor at index
        std::optional<VPUNN::SHAVEWorkload> vpunnLayer;
        if (archKind <= config::ArchKind::NPU40XX) {
            auto workloadPtr = getVPUNNSWKernelOp(swOp, {outputTensors[index]}, std::move(inputsVector));
            if (workloadPtr) {
                vpunnLayer = std::move(*workloadPtr);
            }
        } else {
            auto workloadPtr = getVPUNNSWKernelOp(swOp, std::move(outputsVector), std::move(inputsVector));
            if (workloadPtr) {
                vpunnLayer = std::move(*workloadPtr);
            }
        }

        if (vpunnLayer) {
            vpunnLayers.push_back(std::move(*vpunnLayer));
        }
    }
    return vpunnLayers;
}

/// @brief Build VPUNN DPUWorkload
/// @param tileParams WorkloadCostParams inputShape & outputShape items are per tile.
/// @param wl A workload
/// @return VPUNN DPUWorkload
VPUNN::DPUWorkload vpux::VPU::getDPUWorkload(const VPUIP::WorkloadCostParams& tileParams,
                                             const VPUIP::WorkloadTile& wl) {
    VPUX_THROW_WHEN(tileParams.kernelSize.size() < 2, "Kernel array size less than 2");
    const auto KY = tileParams.kernelSize[Dims4D::Kernel::Y.ind()];
    const auto KX = tileParams.kernelSize[Dims4D::Kernel::X.ind()];

    VPUX_THROW_WHEN(tileParams.kernelStride.size() < 2, "Kernel stride array size less than 2");
    const auto SY = tileParams.kernelStride[Dims4D::Strides::Y.ind()];
    const auto SX = tileParams.kernelStride[Dims4D::Strides::X.ind()];

    const auto opType = getOperationType(tileParams.nceTaskType);

    const auto& outputTile = std::get<0>(wl);
    const auto mpeMode = std::get<1>(wl);

    auto padsTileConf = backInferPadsTile(outputTile, tileParams.fullInputShape, tileParams.padInfo, ArrayRef({KY, KX}),
                                          ArrayRef({SY, SX}));

    const auto OW = outputTile.shape[Dims4D::Act::W];
    const auto OH = outputTile.shape[Dims4D::Act::H];
    auto OC = outputTile.shape[Dims4D::Act::C];
    const auto ON = outputTile.shape[Dims4D::Act::N];

    const auto IW = (OW - 1) * SX + KX - padsTileConf.left - padsTileConf.right;
    const auto IH = (OH - 1) * SY + KY - padsTileConf.top - padsTileConf.bottom;
    auto IC = tileParams.inputShape[Dims4D::Act::C];
    const auto IN = ON;

    auto inputTensorShape = Shape({IN, IC, IH, IW});
    auto outputTensorShape = Shape({ON, OC, OH, OW});

    // [VPUNN error code fix] Correct pad and align compute shape for NCE.Permute workloads
    if (tileParams.isNcePermute) {
        correctParamsForNcePermute(inputTensorShape, outputTensorShape, padsTileConf);
    }

    // TODO: Input and output VPUTensor need set corresponding layout & activation sparsity fields once VPUNN
    // support them. See ticket E#89715 & E#90004
    const auto inputTensor =
            getVPUTensor(inputTensorShape, tileParams.inDataType, tileParams.vpuDevice, tileParams.inOrder);
    const auto outputTensor =
            getVPUTensor(outputTensorShape, tileParams.outDataType, tileParams.vpuDevice, tileParams.outOrder);

    VPUNN::DPUWorkload vpunnDPUWorkload{
            tileParams.vpuDevice,
            opType,
            {inputTensor},
            {outputTensor},
            {static_cast<unsigned int>(KX), static_cast<unsigned int>(KY)},
            {static_cast<unsigned int>(SX), static_cast<unsigned int>(SY)},
            {static_cast<unsigned int>(padsTileConf.top), static_cast<unsigned int>(padsTileConf.bottom),
             static_cast<unsigned int>(padsTileConf.left), static_cast<unsigned int>(padsTileConf.right)},
            getExecutionMode(mpeMode)};

    vpunnDPUWorkload.weight_sparsity_enabled = tileParams.isWeightsSparsityEnabled;
    vpunnDPUWorkload.weight_sparsity = tileParams.weightsSparsityRatio;

    if (tileParams.weightsDataType.has_value()) {
        vpunnDPUWorkload.weight_type = getVPUNNElementType(tileParams.weightsDataType.value(), tileParams.vpuDevice);
    }

    auto getISIStrategy = [&](VPU::MultiClusterStrategy layerStrategy) {
        if (layerStrategy == VPU::MultiClusterStrategy::HKSwitch) {
            if (tileParams.arch >= config::ArchKind::NPU40XX) {
                layerStrategy = VPU::MultiClusterStrategy::SplitOverHeightOverlapped;
            } else {
                layerStrategy = VPU::MultiClusterStrategy::SplitOverHeight;
            }
        }

        switch (layerStrategy) {
        // Tile_input which has halos need map to SPLIT_OVER_H
        case VPU::MultiClusterStrategy::SplitOverHeight:
            return VPUNN::ISIStrategy::SPLIT_OVER_H;
        case VPU::MultiClusterStrategy::SplitOverHeightOverlapped:
        case VPU::MultiClusterStrategy::Clustering:
            return VPUNN::ISIStrategy::CLUSTERING;
        case VPU::MultiClusterStrategy::SplitOverKernel:
            return VPUNN::ISIStrategy::SPLIT_OVER_K;
        default:
            VPUX_THROW("Unsupported strategy {0} to convert to ISI_Strategy", layerStrategy);
        }
    };
    vpunnDPUWorkload.isi_strategy = getISIStrategy(tileParams.layerStrategy);

    if (tileParams.layerStrategy == MultiClusterStrategy::SplitOverKernel ||
        tileParams.layerStrategy == MultiClusterStrategy::HKSwitch) {
        // Assign actual used tiles in parent layer especially for SOK
        vpunnDPUWorkload.output_write_tiles = checked_cast<unsigned int>(tileParams.numTiles);
    }

    // set activation
    if (tileParams.ppeAttr != nullptr) {
        vpunnDPUWorkload.activation_function = getVPUNNActivationFunction(tileParams.ppeAttr);
    }

    // set sep
    if (tileParams.sepInfo.has_value()) {
        vpunnDPUWorkload.sep_activators = getSEPModeInfo(tileParams.sepInfo.value());
    }

    // set superdense
    if (vpux::VPU::NCESparsity::isSuperdenseRequired(tileParams.outOrder, tileParams.outputShape,
                                                     tileParams.outDataType)) {
        vpunnDPUWorkload.superdense_memory = true;
    }

    setAutopadFields(vpunnDPUWorkload, tileParams);

    vpunnDPUWorkload.mpe_engine = getVPUNNMPEEngine(tileParams.mpeEngine);

    return vpunnDPUWorkload;
}

Shape vpux::VPU::stripGroupDim(ShapeRef s) {
    VPUX_THROW_UNLESS(s.size() == 5, "Expect 5D shape, but got {0}D", s.size());
    return Shape({s[DimsGroups5D::Act::N], s[DimsGroups5D::Act::C], s[DimsGroups5D::Act::H], s[DimsGroups5D::Act::W]});
}

VPUIP::WorkloadCostParams vpux::VPU::getWorkloadCostParam(VPU::NCEOpInterface nceOp, config::ArchKind arch,
                                                          int64_t numDPU, int64_t numTiles,
                                                          std::optional<VPU::MultiClusterStrategy> mcStrategy) {
    const auto inputType = mlir::cast<vpux::NDTypeInterface>(nceOp->getOperand(0).getType());
    const auto outputType = mlir::cast<vpux::NDTypeInterface>(nceOp->getResult(0).getType());
    const auto inElemType = inputType.getElementType();
    const auto outElemType = outputType.getElementType();

    const auto inputOrder = inputType.getDimsOrder();
    const auto outputOrder = outputType.getDimsOrder();

    const auto inputShape = getBoundedShape(inputType);
    const auto outputShape = getBoundedShape(outputType);

    const auto pads = nceOp.getPad();

    const auto vpuDevice = getVPUDeviceType(nceOp.getOperation());

    VPUIP::WorkloadCostParams params = {};
    params.inDataType = inElemType;
    params.outDataType = outElemType;
    if (nceOp.getWeightsOperand() != nullptr) {
        params.weightsDataType =
                mlir::cast<vpux::NDTypeInterface>(nceOp.getWeightsOperand().getType()).getElementType();
    }
    params.inOrder = inputOrder;
    params.outOrder = outputOrder;
    params.numDPU = numDPU;
    params.numTiles = numTiles;
    params.arch = arch;
    params.vpuDevice = vpuDevice;
    // preODUShape holds the shape the DPU actually computed: equals nceOutShape when no ODU
    // transform is configured, otherwise the spatial/channel-inverted pre-transform shape.
    const auto nceOutShape = vpux::getShape(nceOp->getResult(0));
    const auto preODUShapeResult = VPU::invertODUScaling(VPU::getODUScaling(nceOp.getOperation()), nceOutShape);
    VPUX_THROW_UNLESS(mlir::succeeded(preODUShapeResult), "Failed to invert ODU scaling for pre-ODU shape");
    const auto& preODUShape = preODUShapeResult.value();
    params.fullInputShape = inputShape.raw();
    params.inputShape = inputShape.raw();
    params.outputShape = outputShape.raw();
    params.preODUShape = preODUShape;
    params.padInfo = VPU::toPadInfo(pads);
    params.kernelSize = nceOp.getKernelSizeVal();
    params.kernelStride = nceOp.getStridesVal();
    params.weightsSparsityRatio = 0;
    params.isWeightsSparsityEnabled = false;

    // set ppe for workload activation
    params.ppeAttr = nceOp.getPPE();

    params.mpeEngine = nceOp.getMpeEngine();

    // set sep
    if (VPU::isNCEWithSEPActivation(nceOp.getOperation())) {
        auto input = nceOp->getOperand(0);
        auto inputSparseTensorOp = input.getDefiningOp<VPU::GroupSparseTensorOp>();
        auto inputs = inputSparseTensorOp.getOperands();
        auto sepDataShape = mlir::cast<vpux::NDTypeInterface>((*inputs.begin()).getType()).getShape();
        auto sepTableShape = mlir::cast<vpux::NDTypeInterface>((*std::prev(inputs.end())).getType()).getShape();
        SmallVector<int64_t> sepDataShapeVec(sepDataShape.begin(), sepDataShape.end());
        SmallVector<int64_t> sepTableShapeVec(sepTableShape.begin(), sepTableShape.end());

        // Check if sparsity map is present
        bool hasSparseMap = inputSparseTensorOp.getSparsityMap() != nullptr;

        params.sepInfo = VPUIP::SEPInfo{vpux::Shape(sepTableShape.begin(), sepTableShape.end()),
                                        vpux::Shape(sepDataShapeVec.begin(), sepDataShapeVec.end()), hasSparseMap};
    }

    // set MC strategy
    auto op = nceOp.getOperation();
    if (auto clusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(op)) {
        auto strategy = mcStrategy.has_value() ? mcStrategy : clusteredOp.getMultiClusterStrategy();
        if (strategy.has_value()) {
            params.layerStrategy = strategy.value();
        } else if (hasDistributedTypesIO(op)) {
            // It shows this is a cluster tiling op and its MC strategy attribute has been removed
            // We need evaluate it from the input/ output distributed mode
            auto inputType = mlir::cast<vpux::VPU::DistributedTypeInterface>((*op->getOperands().begin()).getType());
            auto outputType = mlir::cast<vpux::VPU::DistributedTypeInterface>((*op->getResults().begin()).getType());
            auto distributedInput =
                    mlir::cast<vpux::VPU::DistributedTensorType>(inputType.getDistributedTypes().front());
            auto distributedOutput =
                    mlir::cast<vpux::VPU::DistributedTensorType>(outputType.getDistributedTypes().front());
            VPUX_THROW_WHEN(distributedInput == nullptr || distributedOutput == nullptr,
                            "Input or output type should be DistributedTensorType but got input type - {0}, output "
                            "type - {1}",
                            inputType, outputType);
            auto distributionInAttr = distributedInput.getDistribution();
            auto distributionOutAttr = distributedOutput.getDistribution();
            SmallVector<int64_t> numTilesIn = {1, 1, 1, 1}, numTilesOut = {1, 1, 1, 1};
            // DUPLICATED tensor has no numTiles item
            if (distributionInAttr.getNumTiles() != nullptr) {
                numTilesIn = vpux::parseIntArrayAttr<int64_t>(distributionInAttr.getNumTiles());
            }
            if (distributionOutAttr.getNumTiles() != nullptr) {
                numTilesOut = vpux::parseIntArrayAttr<int64_t>(distributionOutAttr.getNumTiles());
            }
            auto modeIn = distributionInAttr.getMode().getValue();
            auto modeOut = distributionOutAttr.getMode().getValue();

            // Consider SOK on DW conv ops, the modes may also be SEGMENTED
            // We need distinguish it with numTiles.
            if (modeIn == VPU::DistributionMode::SEGMENTED && modeOut == VPU::DistributionMode::SEGMENTED &&
                (numTilesIn[Dims4D::Act::H.ind()] > 1)) {
                params.layerStrategy = VPU::MultiClusterStrategy::SplitOverHeight;
            } else if (modeIn == VPU::DistributionMode::OVERLAPPED) {
                // Set SplitOverHeightOverlapped to be different from SplitOverHeight for VPUNN even on VPUX40XX
                params.layerStrategy = VPU::MultiClusterStrategy::SplitOverHeightOverlapped;
            } else if (modeOut == (VPU::DistributionMode::SEGMENTED | VPU::DistributionMode::MULTICASTED)) {
                params.layerStrategy = VPU::MultiClusterStrategy::HKSwitch;
            } else if (modeOut == (VPU::DistributionMode::SEGMENTED | VPU::DistributionMode::DUPLICATED) ||
                       (numTilesOut[Dims4D::Act::C.ind()] > 1)) {
                params.layerStrategy = VPU::MultiClusterStrategy::SplitOverKernel;
            }
        }
    }

    // Considering weights sparsity. For CONV, DW_CONV ops
    const auto weights = nceOp.getWeightsOperand();
    if (weights != nullptr && mlir::isa<vpux::VPU::SparseTensorType>(weights.getType())) {
        params.weightsSparsityRatio = getWeightsSparsityRatio(weights);
        params.isWeightsSparsityEnabled = true;
    }

    llvm::TypeSwitch<mlir::Operation*, void>(nceOp.getOperation())
            .Case<VPU::NCEConvolutionOp>([&](VPU::NCEConvolutionOp) {
                params.nceTaskType = VPUIP::NCETaskType::CONV;
            })
            .Case<VPU::NCECompressConvolutionOp>([&](VPU::NCECompressConvolutionOp) {
                params.nceTaskType = VPUIP::NCETaskType::CONV;
                params.isNceCompressConv = true;
            })
            .Case<VPU::NCEDepthConvolutionOp>([&](VPU::NCEDepthConvolutionOp) {
                params.nceTaskType = VPUIP::NCETaskType::DWCONV;
            })
            .Case<VPU::NCEMaxPoolOp>([&](VPU::NCEMaxPoolOp) {
                params.nceTaskType = VPUIP::NCETaskType::MAXPOOL;
            })
            .Case<VPU::NCEAveragePoolOp>([&](VPU::NCEAveragePoolOp) {
                params.nceTaskType = VPUIP::NCETaskType::AVEPOOL;
            })
            .Case<VPU::NCEEltwiseOp>([&](VPU::NCEEltwiseOp) {
                params.nceTaskType = VPUIP::NCETaskType::ELTWISE;
            })
            .Case<VPU::NCEInterpolateOp>([&](VPU::NCEInterpolateOp) {
                params.nceTaskType = VPUIP::NCETaskType::CONV;
            })
            .Case<VPU::NCEMatMulOp>([&](auto) {
                params.nceTaskType = VPUIP::NCETaskType::CONV;
            })
            .Case<VPU::NCEReduceOp>([&](VPU::NCEReduceOp origOp) {
                params.nceTaskType = VPU::configureNCEReduceTaskType(origOp);
            })
            // Only for VPUNN L1 DPU API
            // For L2 API, the strategy SOW is not supported by VPUNN, refer to #86188
            .Case<VPU::NCEPermuteOp>([&](VPU::NCEPermuteOp) {
                params.nceTaskType = VPUIP::NCETaskType::ELTWISE;
                params.isNcePermute = true;
                // NCEPermuteOp is an intermediate representation of eltwise-add with ODU permute
                // The input layout is NHWC and output layout is NWCH after lowering to eltwise-add
                params.inOrder = DimsOrder::NHWC;
                params.outOrder = DimsOrder::NWCH;
            })
            .Default([](mlir::Operation* op) {
                VPUX_THROW("Unsupported NCE operation '{0}' at '{1}'", op->getName(), op->getLoc());
            });
    return params;
}

namespace {

// Single definition of how a multiclustering strategy maps onto the DPU cost params. The cluster
// count is derived differently depending on the enclosing loop form (see fillInMCParams), but the
// resulting (layerStrategy, numTiles) pair must obey the same rules either way, so both paths
// funnel through here.
void applyMCStrategy(VPUIP::WorkloadCostParams& params, VPU::MultiClusterStrategy strategy, int64_t numTiles,
                     vpux::Logger log) {
    // A single CMX tile has no inter-cluster behaviour to model. Leaving e.g. SplitOverHeight in
    // layerStrategy while output_write_tiles is 1 would hand VPUNN an ISI strategy that
    // contradicts the tile count, so collapse to Clustering.
    if (numTiles <= 1) {
        params.numTiles = 1;
        params.layerStrategy = VPU::MultiClusterStrategy::Clustering;
        log.trace("Multiclustering strategy {0} resolves to a single CMX tile. Costing as Clustering.", strategy);
        return;
    }

    params.numTiles = numTiles;

    // SplitOverBatch → each cluster processes a different batch element independently. For DPU
    // workload cost estimation this is equivalent to Clustering (no inter-cluster communication)
    // and not supported by the ISI strategy mapping in getDPUWorkload, so remap.
    if (strategy == VPU::MultiClusterStrategy::SplitOverBatch) {
        log.trace("Multiclustering strategy SplitOverBatch. Remapping to Clustering");
        params.layerStrategy = VPU::MultiClusterStrategy::Clustering;
        return;
    }

    params.layerStrategy = strategy;
    log.trace("Multiclustering strategy={0}, numTiles={1}", strategy, numTiles);
}

// Infer the multi-cluster strategy for the SCF workload-cost computation.
// Inside scf.forall the distribution is derived from the loop structure (analyzes which output
// dim's offset in parallel_insert_slice depends on the forall IV); outside it the strategy
// declared on the op is used.
// Throws an error when the op is multiclustered but strategy could not be inferred.
void fillInMCParams(VPUIP::WorkloadCostParams& params, VPU::NCEOpInterface nceOp, vpux::Logger log) {
    params.numTiles = 1;
    auto clusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(nceOp.getOperation());
    if (!clusteredOp) {
        params.numTiles = 1;
        log.nest().trace("Op is not a ClusteredOpInterface, filling in single cluster params.");
        return;
    }

    auto forallOp = nceOp->getParentOfType<mlir::scf::ForallOp>();
    if (!forallOp) {
        // Vertical Fusion tiles into a sequential scf.for rather than a parallel scf.forall, so the
        // distribution cannot be inferred from the loop structure. The op still carries the
        // multiClusterStrategy it will actually be lowered with, so use that for the cost query.
        // Without this a VF chain op is costed as single cluster with an ISI strategy of CLUSTERING
        // even when it is explicitly marked SplitOverHeight.
        const auto declaredStrategy = clusteredOp.getMultiClusterStrategy();
        if (!declaredStrategy.has_value()) {
            params.numTiles = 1;
            log.trace("Op is not multiclustered. No scf.forall parent and no multiClusterStrategy attribute.");
            return;
        }

        // Outside scf.forall the multiclustering split is not materialized as a loop yet, so the
        // cluster count is what the shape being costed can be distributed over. `params.outputShape`
        // is the per-iteration tile shape, which is the quantity each iteration actually spreads
        // across clusters — same convention as the non-SCF getWorkloadCostParams.
        const auto numTiles =
                VPU::getOptimalNumClusters(nceOp.getOperation(), params.outputShape, declaredStrategy.value());
        log.trace("No scf.forall parent. Using the multiclustering strategy declared on the op.");
        applyMCStrategy(params, declaredStrategy.value(), numTiles, log);
        return;
    }

    auto analysis = VPU::OpChainAnalysis(log.nest());
    const auto numTiles = computeNumTilesForDistribution(analysis, nceOp->getResult(0));
    const auto tilingAxes = VPU::getNonOneDimInds(numTiles);
    VPUX_THROW_WHEN(tilingAxes.size() != 1, "Currently only supporting strategies with single multiclustering axis");

    const auto strategy = VPU::getMulticlusteringStrategy(nceOp.getOperation(), tilingAxes.front());
    log.trace("Inferred multiclustering strategy from the scf.forall structure.");
    applyMCStrategy(params, strategy, numTiles[tilingAxes.front()], log);
}

}  // namespace

VPUIP::WorkloadCostParams vpux::VPU::getWorkloadCostParamForSCF(VPU::NCEOpInterface nceOp, config::ArchKind arch,
                                                                int64_t numDPU, ShapeRef inputShape,
                                                                ShapeRef outputShape, Logger log) {
    // Populate WorkloadCostParams directly from the provided shapes
    // rather than reading them from the op's types/attributes. This avoids the need to
    // temporarily mutate the op's types in the SCF workload pass.
    //
    // Differences from getWorkloadCostParam:
    //   - Shapes: taken from parameters (pre-computed static shapes for the current tile)
    //   - Pads: derived from the op's pad attribute, with consistency check vs. tensor.pad
    //     on the activation (SCF tiling sets op pad to [0,0,0,0] when tensor.pad is present)
    //   - MC strategy: derived from the enclosing scf.forall structure (with fallback to the
    //     op's MultiClusterStrategy attribute when not inside scf.forall)
    //   - SEP info: skipped (not supported in SCF flow yet — see #E218003)
    //   - Task type: same as existing getWorkloadCostParam

    const auto inputType = mlir::cast<vpux::NDTypeInterface>(nceOp->getOperand(0).getType());
    const auto outputType = mlir::cast<vpux::NDTypeInterface>(nceOp->getResult(0).getType());
    const auto inElemType = inputType.getElementType();
    const auto outElemType = outputType.getElementType();

    const auto inputOrder = inputType.getDimsOrder();
    const auto outputOrder = outputType.getDimsOrder();

    const auto vpuDevice = getVPUDeviceType(nceOp.getOperation());

    VPUIP::WorkloadCostParams params = {};
    params.inDataType = inElemType;
    params.outDataType = outElemType;
    if (nceOp.getWeightsOperand() != nullptr) {
        params.weightsDataType =
                mlir::cast<vpux::NDTypeInterface>(nceOp.getWeightsOperand().getType()).getElementType();
    }
    params.inOrder = inputOrder;
    params.outOrder = outputOrder;
    params.numDPU = numDPU;

    params.arch = arch;
    params.vpuDevice = vpuDevice;

    // Use explicitly provided shapes (pre-computed for the current SCF tile)
    params.fullInputShape = Shape(inputShape.raw());
    params.inputShape = Shape(inputShape.raw());
    params.outputShape = Shape(outputShape.raw());
    // Compute preODUShape by inverting ODU scaling. For ops with active ODU transforms
    // (e.g., NCEPermute), the DPU operates in a different coordinate space than the output.
    const auto preODUShapeResult =
            VPU::invertODUScaling(VPU::getODUScaling(nceOp.getOperation()), outputShape, nceOp->getLoc());
    VPUX_THROW_UNLESS(mlir::succeeded(preODUShapeResult),
                      "Failed to invert ODU scaling for SCF workload cost parameters for op at '{0}'", nceOp->getLoc());
    params.preODUShape = preODUShapeResult.value();

    // Derive pad info from the op itself. In the SCF tiling flow, when tensor.pad
    // handles boundary padding, the NCE op's pad attribute is [0,0,0,0] and the actual
    // padding is in the input data. Enforce that invariant here.
    if (nceOp->getOperand(0).getDefiningOp<mlir::tensor::PadOp>() != nullptr) {
        auto nceOpPad = VPU::toPadInfo(nceOp.getPad());
        VPUX_THROW_WHEN(nceOpPad.enabled(),
                        "NCE op at '{0}' has tensor.pad on activation but non-zero pad attribute {1}. "
                        "The SCF tiling infrastructure should set pad to [0,0,0,0] when tensor.pad is present.",
                        nceOp->getLoc(), nceOpPad);
    }
    params.padInfo = VPU::toPadInfo(nceOp.getPad());

    params.kernelSize = nceOp.getKernelSizeVal();
    params.kernelStride = nceOp.getStridesVal();
    params.weightsSparsityRatio = 0;
    params.isWeightsSparsityEnabled = false;

    // PPE and MPE engine from op
    params.ppeAttr = nceOp.getPPE();
    params.mpeEngine = nceOp.getMpeEngine();

    // SEP info: skipped in SCF flow (no SparseTensor support yet).
    // TODO: #E218003 add SEP support when SparseTensor is available in SCF flow.

    // Fill in the cost model parameters related to multiclustering (strategy and numTiles).
    fillInMCParams(params, nceOp, log);

    // Weights sparsity
    const auto weights = nceOp.getWeightsOperand();
    if (weights != nullptr && mlir::isa<vpux::VPU::SparseTensorType>(weights.getType())) {
        params.weightsSparsityRatio = getWeightsSparsityRatio(weights);
        params.isWeightsSparsityEnabled = true;
    }

    // Task type — same logic as getWorkloadCostParam
    llvm::TypeSwitch<mlir::Operation*, void>(nceOp.getOperation())
            .Case<VPU::NCEConvolutionOp>([&](VPU::NCEConvolutionOp) {
                params.nceTaskType = VPUIP::NCETaskType::CONV;
            })
            .Case<VPU::NCECompressConvolutionOp>([&](VPU::NCECompressConvolutionOp) {
                params.nceTaskType = VPUIP::NCETaskType::CONV;
                params.isNceCompressConv = true;
            })
            .Case<VPU::NCEDepthConvolutionOp>([&](VPU::NCEDepthConvolutionOp) {
                params.nceTaskType = VPUIP::NCETaskType::DWCONV;
            })
            .Case<VPU::NCEMaxPoolOp>([&](VPU::NCEMaxPoolOp) {
                params.nceTaskType = VPUIP::NCETaskType::MAXPOOL;
            })
            .Case<VPU::NCEAveragePoolOp>([&](VPU::NCEAveragePoolOp) {
                params.nceTaskType = VPUIP::NCETaskType::AVEPOOL;
            })
            .Case<VPU::NCEEltwiseOp>([&](VPU::NCEEltwiseOp) {
                params.nceTaskType = VPUIP::NCETaskType::ELTWISE;
            })
            .Case<VPU::NCEInterpolateOp>([&](VPU::NCEInterpolateOp) {
                params.nceTaskType = VPUIP::NCETaskType::CONV;
            })
            .Case<VPU::NCEMatMulOp>([&](auto) {
                params.nceTaskType = VPUIP::NCETaskType::CONV;
            })
            .Case<VPU::NCEReduceOp>([&](VPU::NCEReduceOp origOp) {
                params.nceTaskType = VPU::configureNCEReduceTaskType(origOp);
            })
            .Case<VPU::NCEPermuteOp>([&](VPU::NCEPermuteOp) {
                params.nceTaskType = VPUIP::NCETaskType::ELTWISE;
                params.isNcePermute = true;
                params.inOrder = DimsOrder::NHWC;
                params.outOrder = DimsOrder::NWCH;
            })
            .Default([](mlir::Operation* op) {
                VPUX_THROW("Unsupported NCE operation '{0}' at '{1}'", op->getName(), op->getLoc());
            });
    return params;
}

VPUIP::ShaveWorkloadCostParams vpux::VPU::getShaveWorkloadCostParam(VPU::SWOpInterface swOp, config::ArchKind arch,
                                                                    int64_t numSHV, int64_t numTiles) {
    VPUIP::ShaveWorkloadCostParams params{};
    params.arch = arch;
    params.numSHV = numSHV;
    params.numTiles = numTiles;
    for (const auto& input : swOp->getOperands()) {
        const auto inType = mlir::dyn_cast<vpux::NDTypeInterface>(input.getType());
        params.inDataTypes.push_back(inType.getElementType());
        params.inOrders.push_back(inType.getDimsOrder());
        params.inputShapes.push_back(inType.getShape().raw());
    }

    for (const auto& output : swOp->getResults()) {
        const auto outType = mlir::dyn_cast<vpux::NDTypeInterface>(output.getType());
        params.outDataTypes.push_back(outType.getElementType());
        params.outOrders.push_back(outType.getDimsOrder());
        params.outputShapes.emplace_back(outType.getShape().raw());
    }
    auto op = swOp.getOperation();
    if (auto clusteredOp = mlir::dyn_cast<VPU::ClusteredOpInterface>(op)) {
        auto strategy = clusteredOp.getMultiClusterStrategy();

        if (strategy.has_value()) {
            params.layerStrategy = strategy.value();
            // Derive effective numTiles from output distribution if available on IR,
            // otherwise fall back to getOptimalNumClusters
            // E-216912: consider multi-output ops in numTiles calculation
            auto outputDistType = getDistributedTensor(op->getResult(0));
            if (outputDistType != nullptr) {
                params.numTiles = outputDistType.getDistribution().getNumClusters().getInt();
            } else if (auto outDistIf = mlir::dyn_cast<VPU::DistributedTypeInterface>(op->getResult(0).getType());
                       outDistIf != nullptr && outDistIf.containsDistributedTypes()) {
                auto distributedOutput =
                        mlir::cast<VPU::DistributedTensorType>(outDistIf.getDistributedTypes().front());
                params.numTiles = distributedOutput.getDistribution().getNumClusters().getInt();
            } else {
                const auto& outputShape = params.outputShapes[0];
                params.numTiles = VPU::getOptimalNumClusters(op, ShapeRef(outputShape), strategy.value());
            }
        } else if (hasDistributedTypesIO(op)) {
            // It shows this is a cluster tiling op and its MC strategy attribute has been removed
            // We need evaluate it from the input/ output distributed mode
            auto inputType = mlir::cast<vpux::VPU::DistributedTypeInterface>((*op->getOperands().begin()).getType());
            auto outputType = mlir::cast<vpux::VPU::DistributedTypeInterface>((*op->getResults().begin()).getType());
            auto distributedInput =
                    mlir::cast<vpux::VPU::DistributedTensorType>(inputType.getDistributedTypes().front());
            auto distributedOutput =
                    mlir::cast<vpux::VPU::DistributedTensorType>(outputType.getDistributedTypes().front());
            VPUX_THROW_WHEN(distributedInput == nullptr || distributedOutput == nullptr,
                            "Input or output type should be DistributedTensorType but got input type - {0}, output "
                            "type - {1}",
                            inputType, outputType);
            auto distributionInAttr = distributedInput.getDistribution();
            auto distributionOutAttr = distributedOutput.getDistribution();
            // Override numTiles with actual cluster count from output distribution
            params.numTiles = distributionOutAttr.getNumClusters().getInt();
            SmallVector<int64_t> numTilesIn = {1, 1, 1, 1}, numTilesOut = {1, 1, 1, 1};
            // DUPLICATED tensor has no numTiles item
            if (distributionInAttr.getNumTiles() != nullptr) {
                numTilesIn = vpux::parseIntArrayAttr<int64_t>(distributionInAttr.getNumTiles());
            }
            if (distributionOutAttr.getNumTiles() != nullptr) {
                numTilesOut = vpux::parseIntArrayAttr<int64_t>(distributionOutAttr.getNumTiles());
            }
            auto modeIn = distributionInAttr.getMode().getValue();
            auto modeOut = distributionOutAttr.getMode().getValue();

            // Consider SOK on DW conv ops, the modes may also be SEGMENTED
            // We need distinguish it with numTiles.
            if (modeIn == VPU::DistributionMode::SEGMENTED && modeOut == VPU::DistributionMode::SEGMENTED &&
                (numTilesIn[Dims4D::Act::H.ind()] > 1)) {
                params.layerStrategy = VPU::MultiClusterStrategy::SplitOverHeight;
            } else if (modeIn == VPU::DistributionMode::OVERLAPPED) {
                // Set SplitOverHeightOverlapped to be different from SplitOverHeight for VPUNN even on VPUX40XX
                params.layerStrategy = VPU::MultiClusterStrategy::SplitOverHeightOverlapped;
            } else if (modeOut == (VPU::DistributionMode::SEGMENTED | VPU::DistributionMode::MULTICASTED)) {
                params.layerStrategy = VPU::MultiClusterStrategy::HKSwitch;
            } else if (modeOut == (VPU::DistributionMode::SEGMENTED | VPU::DistributionMode::DUPLICATED) ||
                       (numTilesOut[Dims4D::Act::C.ind()] > 1)) {
                params.layerStrategy = VPU::MultiClusterStrategy::SplitOverKernel;
            }
        }
    } else {
        // Not a clustered op, single cluster execution
        params.numTiles = 1;
    }
    return params;
}

//
// CostModelAnalysis
//

vpux::VPU::CostModelAnalysis::CostModelAnalysis(mlir::ModuleOp module) {
    _costModel = VPU::CostModelConfig::createCostModel(module->getContext());
}

std::shared_ptr<VPUNN::VPUCostModel> vpux::VPU::CostModelAnalysis::getVPUNNCostModel() {
    return _costModel;
}

bool vpux::VPU::CostModelAnalysis::isInvalidated(const mlir::AnalysisManager::PreservedAnalyses&) {
    return !_preserved;
}

void vpux::VPU::CostModelAnalysis::invalidate() {
    _preserved = false;
}

std::shared_ptr<VPUNN::VPUCostModel> vpux::VPU::CostModelAnalysis::getOrCreateCostModel(
        std::optional<std::reference_wrapper<vpux::VPU::CostModelAnalysis>> analysis, mlir::MLIRContext* ctx,
        Logger log) {
    if (analysis.has_value()) {
        log.debug("Load preserved cost model");
        return analysis.value().get().getVPUNNCostModel();
    }
    log.warning("Create new cost model instance");
    return VPU::CostModelConfig::createCostModel(ctx);
}

vpux::VPU::ICostModelUtilsInterface& vpux::VPU::getICostModelUtilsInterface(mlir::MLIRContext* ctx) {
    return getCache<vpux::VPU::ICostModelUtilsInterface, vpux::VPU::VPUDialect>(ctx);
}
