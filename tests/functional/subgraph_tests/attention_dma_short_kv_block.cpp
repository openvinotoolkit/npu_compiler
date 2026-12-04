//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <openvino/core/type/float16.hpp>
#include <openvino/op/group_query_attention.hpp>
#include <openvino/opsets/opset1.hpp>
#include <openvino/pass/manager.hpp>
#include <transformations/op_conversions/group_query_attention_decomposition.hpp>

#include <common/tensor_comparison.hpp>
#include <common_test_utils/ov_tensor_utils.hpp>
#include <vpu_ov2_layer_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <sstream>
#include <string_view>
#include <vector>

namespace ov::test::subgraph {

namespace {

constexpr size_t HIDDEN = 2048;
constexpr size_t NUM_HEADS = 24;
constexpr size_t KV_NUM_HEADS = 8;
constexpr size_t HEAD_SIZE = 128;
constexpr size_t MAX_SEQ_LEN = 32768;
constexpr uint32_t SEED = 243200;

struct ShortKvBlockParams {
    size_t rows;      // query rows per call: 8 lowers to attention_dma_flash_tsl8, 1 to attention_dma_flash_tsl1
    size_t seqLensK;  // seqlens_k = past rows + rows - 1; the kernel attends seqLensK + 1 keys
};

}  // namespace

// A decoder layer with int8 q/k/v/o projections around GroupQueryAttention on a large f16 KV cache. The int8 weights
// must stay in the graph: their bytes are what the attention kernel finds in CMX, and some read back as fp16 Inf/NaN.
// With the keys split into two KV blocks and the second shorter than its 32-aligned width, the TSL kernels read V
// padding columns of ping-pong slot 1, so stale Inf/NaN there turns the whole output into NaN unless it is zeroed.
class AttentionDmaShortKvBlockTest : public VpuOv2LayerTest, public testing::WithParamInterface<ShortKvBlockParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ShortKvBlockParams>& obj) {
        std::ostringstream result;
        result << "TestKind" << ov::test::utils::testKind(__FILE__) << "_Rows=" << obj.param.rows
               << "_SeqLensK=" << obj.param.seqLensK;
        return result.str();
    }

protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto [rows, seqLensK] = GetParam();
        const size_t pastRows = seqLensK + 1 - rows;

        std::mt19937 rng(SEED + static_cast<uint32_t>(seqLensK));
        std::normal_distribution<float> normal(0.0f, 1.0f);

        const auto& modelInputs = function->inputs();
        for (size_t i = 0; i < modelInputs.size(); ++i) {
            const auto& input = modelInputs[i];
            const auto& name = input.get_node_shared_ptr()->get_friendly_name();
            ov::Tensor tensor(input.get_element_type(), targetInputStaticShapes[i]);
            std::memset(tensor.data(), 0, tensor.get_byte_size());

            if (name == "hidden") {
                auto* data = tensor.data<ov::float16>();
                for (size_t idx = 0; idx < tensor.get_size(); ++idx) {
                    data[idx] = static_cast<ov::float16>(normal(rng));
                }
            } else if (name == "past_key") {
                // [1, kv_heads, MAX_SEQ_LEN, head_size]; rows past the valid ones stay zero, like a fresh cache.
                auto* data = tensor.data<ov::float16>();
                for (size_t h = 0; h < KV_NUM_HEADS; ++h) {
                    for (size_t row = 0; row < pastRows; ++row) {
                        for (size_t e = 0; e < HEAD_SIZE; ++e) {
                            data[(h * MAX_SEQ_LEN + row) * HEAD_SIZE + e] =
                                    static_cast<ov::float16>(0.5f * normal(rng));
                        }
                    }
                }
            } else if (name == "past_value") {
                // [1, kv_heads, head_size, MAX_SEQ_LEN]
                auto* data = tensor.data<ov::float16>();
                for (size_t h = 0; h < KV_NUM_HEADS; ++h) {
                    for (size_t e = 0; e < HEAD_SIZE; ++e) {
                        for (size_t row = 0; row < pastRows; ++row) {
                            data[(h * HEAD_SIZE + e) * MAX_SEQ_LEN + row] =
                                    static_cast<ov::float16>(0.5f * normal(rng));
                        }
                    }
                }
            } else if (name == "seqlens_k") {
                tensor.data<int32_t>()[0] = static_cast<int32_t>(seqLensK);
            } else if (name == "total_sequence_length") {
                tensor.data<int32_t>()[0] = static_cast<int32_t>(seqLensK + 1);
            } else if (name == "position_ids") {
                // A speculative-decoding verifier pads its last row by repeating the previous position.
                auto* data = tensor.data<int64_t>();
                for (size_t row = 0; row < rows; ++row) {
                    data[row] = static_cast<int64_t>(pastRows + std::min(row, rows > 1 ? rows - 2 : 0));
                }
            } else if (name == "attention_bias") {
                // [1, 1, rows, MAX_SEQ_LEN]: a chain mask over the new rows, the pad row unmasked.
                auto* data = tensor.data<ov::float16>();
                for (size_t row = 0; row + 1 < rows; ++row) {
                    for (size_t col = row + 1; col + 1 < rows; ++col) {
                        data[row * MAX_SEQ_LEN + pastRows + col] = static_cast<ov::float16>(-5000.0f);
                    }
                }
            }
            inputs.insert({input.get_node_shared_ptr(), tensor});
        }
    }

    void compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) override {
        init_thresholds();
        ASSERT_EQ(expected.size(), actual.size());

        constexpr std::array<std::string_view, 4> outNames{"attention", "present_key", "present_value", "output"};
        std::ostringstream failures;
        size_t failureCount = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            const auto result = ov::test::utils::compareTensors(expected[i], actual[i], abs_threshold, rel_threshold);
            if (!result.passed()) {
                ++failureCount;
                failures << "\n" << ov::test::utils::formatComparisonResult(result, outNames[i]);
            }
        }
        ASSERT_EQ(failureCount, 0) << failures.str();
    }

    void SetUp() override {
        const auto [rows, seqLensK] = GetParam();
        configuration["NPU_QDQ_OPTIMIZATION"] = "YES";
        abs_threshold = 0.012;

        const std::vector<ov::Shape> inputShapes{
                {1, rows, HIDDEN},                          // hidden
                {1, KV_NUM_HEADS, MAX_SEQ_LEN, HEAD_SIZE},  // past_key
                {1, KV_NUM_HEADS, HEAD_SIZE, MAX_SEQ_LEN},  // past_value, transposed
                {1, 1},                                     // seqlens_k
                {1},                                        // total_sequence_length
                {1, rows},                                  // position_ids
                {1, 1, rows, MAX_SEQ_LEN},                  // attention_bias
        };
        init_input_shapes(ov::test::static_shapes_to_test_representation(inputShapes));

        const std::array<std::pair<ov::element::Type, std::string_view>, 7> paramTypes{{
                {ov::element::f16, "hidden"},
                {ov::element::f16, "past_key"},
                {ov::element::f16, "past_value"},
                {ov::element::i32, "seqlens_k"},
                {ov::element::i32, "total_sequence_length"},
                {ov::element::i64, "position_ids"},
                {ov::element::f16, "attention_bias"},
        }};
        ov::ParameterVector params;
        for (size_t i = 0; i < paramTypes.size(); ++i) {
            auto param = std::make_shared<ov::opset1::Parameter>(paramTypes[i].first, inputShapes[i]);
            param->set_friendly_name(std::string(paramTypes[i].second));
            params.push_back(param);
        }

        std::mt19937 weightRng(SEED);
        const auto hidden = params[0]->output(0);
        const auto query = toHeads(int8Projection(hidden, HIDDEN, NUM_HEADS * HEAD_SIZE, weightRng), rows, NUM_HEADS);
        const auto key =
                toHeads(int8Projection(hidden, HIDDEN, KV_NUM_HEADS * HEAD_SIZE, weightRng), rows, KV_NUM_HEADS);
        const auto value =
                toHeads(int8Projection(hidden, HIDDEN, KV_NUM_HEADS * HEAD_SIZE, weightRng), rows, KV_NUM_HEADS);

        const auto vCacheTransposeOrder = ov::opset1::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
        const auto pastValue = std::make_shared<ov::opset1::Transpose>(params[2], vCacheTransposeOrder);

        const auto [cosCache, sinCache] = rotaryCaches();
        const ov::OutputVector gqaInputs{query,     key,      value,    params[1], pastValue, params[3],
                                         params[4], cosCache, sinCache, params[5], params[6]};
        const auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(
                gqaInputs, static_cast<int64_t>(NUM_HEADS), static_cast<int64_t>(KV_NUM_HEADS),
                1.0f / std::sqrt(static_cast<float>(HEAD_SIZE)), /*do_rotary=*/true, /*rotary_interleaved=*/false,
                /*kv_cache_bit_width=*/0, ov::op::internal::GroupQueryAttentionQuantType::NONE,
                ov::op::internal::GroupQueryAttentionQuantType::NONE, /*local_window_size=*/-1,
                /*sliding_window_cache=*/false, /*smooth_softmax=*/false);
        gqa->set_friendly_name("gqa");

        const auto presentValue = std::make_shared<ov::opset1::Transpose>(gqa->output(2), vCacheTransposeOrder);
        const auto output = int8Projection(gqa->output(0), NUM_HEADS * HEAD_SIZE, HIDDEN, weightRng);

        const ov::ResultVector results{std::make_shared<ov::opset1::Result>(gqa->output(0)),
                                       std::make_shared<ov::opset1::Result>(gqa->output(1)),
                                       std::make_shared<ov::opset1::Result>(presentValue),
                                       std::make_shared<ov::opset1::Result>(output)};
        function = std::make_shared<ov::Model>(results, params, "AttentionDmaShortKvBlock");

        functionRefs = function->clone();
        ov::pass::Manager manager;
        manager.register_pass<ov::pass::GroupQueryAttentionDecomposition>();
        manager.run_passes(functionRefs);
    }

private:
    // Symmetric per-output-channel int8 weights, dequantized in the graph; unit-variance input gives outputs of
    // standard deviation about 0.5.
    static ov::Output<ov::Node> int8Projection(const ov::Output<ov::Node>& input, size_t inChannels, size_t outChannels,
                                               std::mt19937& rng) {
        std::uniform_int_distribution<int> byteDist(-127, 127);
        std::vector<int8_t> weights(inChannels * outChannels);
        for (auto& w : weights) {
            w = static_cast<int8_t>(byteDist(rng));
        }
        const float scale = 0.5f / (std::sqrt(static_cast<float>(inChannels)) * 127.0f / std::sqrt(3.0f));

        const auto weightsI8 = ov::opset1::Constant::create(ov::element::i8, {inChannels, outChannels}, weights);
        const auto weightsF16 = std::make_shared<ov::opset1::Convert>(weightsI8, ov::element::f16);
        const auto scales = ov::opset1::Constant::create(ov::element::f16, {1, outChannels},
                                                         std::vector<ov::float16>(outChannels, scale));
        const auto dequantized = std::make_shared<ov::opset1::Multiply>(weightsF16, scales);
        return std::make_shared<ov::opset1::MatMul>(input, dequantized, false, false);
    }

    // [1, rows, heads * head_size] -> [1, heads, rows, head_size]
    static ov::Output<ov::Node> toHeads(const ov::Output<ov::Node>& input, size_t rows, size_t heads) {
        const auto shape = ov::opset1::Constant::create(
                ov::element::i64, ov::Shape{4},
                std::vector<int64_t>{1, static_cast<int64_t>(rows), static_cast<int64_t>(heads),
                                     static_cast<int64_t>(HEAD_SIZE)});
        const auto reshaped = std::make_shared<ov::opset1::Reshape>(input, shape, false);
        const auto order = ov::opset1::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        return std::make_shared<ov::opset1::Transpose>(reshaped, order);
    }

    static std::pair<ov::Output<ov::Node>, ov::Output<ov::Node>> rotaryCaches() {
        constexpr size_t half = HEAD_SIZE / 2;
        std::vector<ov::float16> cosData(MAX_SEQ_LEN * half);
        std::vector<ov::float16> sinData(MAX_SEQ_LEN * half);
        for (size_t pos = 0; pos < MAX_SEQ_LEN; ++pos) {
            for (size_t i = 0; i < half; ++i) {
                const double invFreq = std::pow(10000.0, -static_cast<double>(2 * i) / HEAD_SIZE);
                const double angle = static_cast<double>(pos) * invFreq;
                cosData[pos * half + i] = static_cast<ov::float16>(static_cast<float>(std::cos(angle)));
                sinData[pos * half + i] = static_cast<ov::float16>(static_cast<float>(std::sin(angle)));
            }
        }
        const ov::Shape shape{MAX_SEQ_LEN, half};
        return {ov::opset1::Constant::create(ov::element::f16, shape, cosData),
                ov::opset1::Constant::create(ov::element::f16, shape, sinData)};
    }
};

class AttentionDmaShortKvBlockTestNPU5010 : public AttentionDmaShortKvBlockTest {};

TEST_P(AttentionDmaShortKvBlockTestNPU5010, NPU5010_HW) {
    setDefaultHardwareMode();
    run(Platform::NPU5010);
}

// Two KV blocks with a short second block on NPU5010: seqLensK + 1 in (2176, 2240] for 8 rows, (1184, 1216] for
// 1 row. Each value leaves 27 to 31 padding columns in the second block.
INSTANTIATE_TEST_SUITE_P(smoke_ShortKvBlock, AttentionDmaShortKvBlockTestNPU5010,
                         ::testing::Values(ShortKvBlockParams{8, 2176}, ShortKvBlockParams{8, 2208},
                                           ShortKvBlockParams{1, 1184}, ShortKvBlockParams{1, 1188}),
                         AttentionDmaShortKvBlockTest::getTestCaseName);

class AttentionDmaShortKvBlockTestNPU6010 : public AttentionDmaShortKvBlockTest {};

TEST_P(AttentionDmaShortKvBlockTestNPU6010, NPU6010_HW) {
    setDefaultHardwareMode();
    run(Platform::NPU6010);
}

// The same on NPU6010: (2976, 3136] for 8 rows, (1632, 1664] for 1 row.
INSTANTIATE_TEST_SUITE_P(smoke_ShortKvBlock, AttentionDmaShortKvBlockTestNPU6010,
                         ::testing::Values(ShortKvBlockParams{8, 2976}, ShortKvBlockParams{8, 3008},
                                           ShortKvBlockParams{1, 1632}, ShortKvBlockParams{1, 1636}),
                         AttentionDmaShortKvBlockTest::getTestCaseName);

}  // namespace ov::test::subgraph
