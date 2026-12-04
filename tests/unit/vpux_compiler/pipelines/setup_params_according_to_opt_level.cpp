//
// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpux/compiler/NPU40XX/dialect_pipeline_strategy.hpp"
#include "vpux/compiler/NPU40XX/pipeline_options.hpp"
#include "vpux/compiler/pipelines/options_setup.hpp"
#include "vpux/utils/ov/config.hpp"
#include "vpux/utils/ov/options.hpp"

#include <gtest/gtest.h>

using namespace vpux;

// Local test helper that mimics DefaultHWSetup40XX::setupOptionsImpl logic
class TestDefaultHWSetup40XX : public OptionsSetupBase<TestDefaultHWSetup40XX, DefaultHWOptions40XX> {
public:
    static void setupOptionsImpl(DefaultHWOptions40XX& options, const vpux::OV::Config& config) {
        if (config.get<vpux::OV::TURBO>()) {
            overwriteIfUnset(options.optimizationLevel, 3);
        }
        setupParamsAccordingToOptimizationLevel(options.optimizationLevel, options,
                                                getCompilerDynamicQuantization(config).value_or(false));
    }
};

class OptionsSetupTurboTest : public ::testing::Test {
public:
    void SetUp() override {
        _optionDesc = std::make_shared<vpux::OV::OptionsDesc>();
        _optionDesc->add<vpux::OV::PLATFORM>();
        _optionDesc->add<vpux::OV::TURBO>();
        _optionDesc->add<vpux::OV::COMPILER_DYNAMIC_QUANTIZATION>();
        _config = vpux::OV::Config(_optionDesc);
        _config->update(
                {{std::string(vpux::OV::PLATFORM::key()), "NPU4000"}, {std::string(vpux::OV::TURBO::key()), "YES"}});
    }

    std::shared_ptr<vpux::OV::OptionsDesc> _optionDesc;
    std::optional<vpux::OV::Config> _config;
};

TEST_F(OptionsSetupTurboTest, UserSetEnableReduceNumTilesForSmallModelsPassIsNotOverriddenByTurbo) {
    DefaultHWOptions40XX options;
    options.enableReduceNumTilesForSmallModelsPass = false;  // user sets explicitly

    ASSERT_TRUE(_config.has_value());
    TestDefaultHWSetup40XX::setupOptionsImpl(options, _config.value());

    // Should remain as set by user, not overridden by TURBO logic
    EXPECT_FALSE(options.enableReduceNumTilesForSmallModelsPass);
}

TEST_F(OptionsSetupTurboTest, DynamicQuantizationControlsO3Defaults) {
    ASSERT_TRUE(_config.has_value());
    DefaultHWOptions40XX disabledOptions;
    TestDefaultHWSetup40XX::setupOptionsImpl(disabledOptions, _config.value());
    EXPECT_FALSE(disabledOptions.weightsTableReuseMode.hasValue());
    EXPECT_FALSE(disabledOptions.enableLoopAllocation.hasValue());

    _config->update({{std::string(vpux::OV::COMPILER_DYNAMIC_QUANTIZATION::key()), "YES"}});
    DefaultHWOptions40XX enabledOptions;
    TestDefaultHWSetup40XX::setupOptionsImpl(enabledOptions, _config.value());
    EXPECT_EQ(enabledOptions.weightsTableReuseMode.getValue(), WeightsTableReuseMode::ENABLED);
    EXPECT_TRUE(enabledOptions.enableLoopAllocation.getValue());

    DefaultHWOptions40XX explicitOptions;
    explicitOptions.weightsTableReuseMode = WeightsTableReuseMode::DISABLED;
    explicitOptions.enableLoopAllocation = false;
    TestDefaultHWSetup40XX::setupOptionsImpl(explicitOptions, _config.value());
    EXPECT_EQ(explicitOptions.weightsTableReuseMode.getValue(), WeightsTableReuseMode::DISABLED);
    EXPECT_FALSE(explicitOptions.enableLoopAllocation.getValue());

    DefaultHWOptions40XX lowerLevelOptions;
    lowerLevelOptions.optimizationLevel = 2;
    TestDefaultHWSetup40XX::setupOptionsImpl(lowerLevelOptions, _config.value());
    EXPECT_FALSE(lowerLevelOptions.weightsTableReuseMode.hasValue());
    EXPECT_FALSE(lowerLevelOptions.enableLoopAllocation.hasValue());

    DefaultHWOptions40XX litOptions;
    setupParamsAccordingToOptimizationLevel(3, litOptions, true);
    EXPECT_EQ(litOptions.weightsTableReuseMode.getValue(), WeightsTableReuseMode::ENABLED);
    EXPECT_TRUE(litOptions.enableLoopAllocation.getValue());
}

TEST_F(OptionsSetupTurboTest, DynamicQuantizationReachesPipelineDefaults) {
    ASSERT_TRUE(_config.has_value());
    _config->update({{std::string(vpux::OV::COMPILER_DYNAMIC_QUANTIZATION::key()), "NO"}});
    auto [disabledInit, disabledOptions] = createOptionsDefaultHW<DefaultHWOptions40XX>(_config.value());
    EXPECT_FALSE(disabledInit->enableWeightsDynamicDequantization.getValue());
    EXPECT_EQ(disabledOptions->weightsTableReuseMode.getValue(), WeightsTableReuseMode::DISABLED);
    EXPECT_FALSE(disabledOptions->enableLoopAllocation.getValue());

    _config->update({{std::string(vpux::OV::COMPILER_DYNAMIC_QUANTIZATION::key()), "YES"}});
    auto [enabledInit, enabledOptions] = createOptionsDefaultHW<DefaultHWOptions40XX>(_config.value());
    EXPECT_TRUE(enabledInit->enableWeightsDynamicDequantization.getValue());
    EXPECT_EQ(enabledOptions->weightsTableReuseMode.getValue(), WeightsTableReuseMode::ENABLED);
    EXPECT_TRUE(enabledOptions->enableLoopAllocation.getValue());
}

TEST_F(OptionsSetupTurboTest, ResolvedOptimizationLevelReachesInitCompilerOptions) {
    auto optionDesc = std::make_shared<vpux::OV::OptionsDesc>();
    optionDesc->add<vpux::OV::PLATFORM>();
    optionDesc->add<vpux::OV::TURBO>();
    optionDesc->add<vpux::OV::OPTIMIZATION_LEVEL>();
    optionDesc->add<vpux::OV::COMPILATION_MODE_PARAMS>();

    const auto checkLevel = [&](vpux::OV::Config::ConfigMap values, int expectedLevel) {
        values.emplace(std::string(vpux::OV::PLATFORM::key()), "NPU4000");
        vpux::OV::Config config(optionDesc);
        config.update(values);
        auto [initOptions, pipelineOptions] = createOptionsDefaultHW<DefaultHWOptions40XX>(config);
        EXPECT_EQ(pipelineOptions->optimizationLevel.getValue(), expectedLevel);
        EXPECT_EQ(initOptions->optimizationLevel.getValue(), expectedLevel);
    };

    checkLevel({}, 1);
    checkLevel({{std::string(vpux::OV::TURBO::key()), "YES"}}, 3);
    checkLevel({{std::string(vpux::OV::TURBO::key()), "YES"},
                {std::string(vpux::OV::COMPILATION_MODE_PARAMS::key()), "optimization-level=2"}},
               2);
    checkLevel({{std::string(vpux::OV::TURBO::key()), "YES"},
                {std::string(vpux::OV::COMPILATION_MODE_PARAMS::key()), "optimization-level=2"},
                {std::string(vpux::OV::OPTIMIZATION_LEVEL::key()), "0"}},
               0);
}
