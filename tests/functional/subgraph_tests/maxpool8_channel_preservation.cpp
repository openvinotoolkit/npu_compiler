//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <vector>

#include <vpu_ov2_layer_test.hpp>

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/relu.hpp"

namespace ov::test {

// Regression for #480. Zero input leaves each convolution plane equal to its
// positive bias. Pooling and ReLU must preserve that channel ID at every pixel.
class MaxPool8ChannelPreservation : public VpuOv2LayerTest {
    void SetUp() override {
        inType = outType = ov::element::f32;
        const ov::Shape inputShape{1, 3, 224, 224};
        init_input_shapes(static_shapes_to_test_representation({inputShape}));
        const auto input = std::make_shared<ov::op::v0::Parameter>(inType, inputShape);
        const auto weights = ov::op::v0::Constant::create(inType, ov::Shape{64, 3, 3, 3}, {1.0f});
        const auto conv =
                std::make_shared<ov::op::v1::Convolution>(input, weights, ov::Strides{2, 2}, ov::CoordinateDiff{0, 0},
                                                          ov::CoordinateDiff{0, 0}, ov::Strides{1, 1});

        std::vector<float> ids(64);
        for (size_t c = 0; c < ids.size(); ++c) {
            ids[c] = static_cast<float>(8 * (c + 1));
        }
        const auto bias = ov::op::v0::Constant::create(inType, ov::Shape{1, 64, 1, 1}, ids);
        const auto add = std::make_shared<ov::op::v1::Add>(conv, bias);
        const auto pool = std::make_shared<ov::op::v14::MaxPool>(
                add, ov::Strides{2, 2}, ov::Strides{1, 1}, ov::Shape{0, 0}, ov::Shape{0, 0}, ov::Shape{3, 3},
                ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT, ov::element::i64, 2);
        const auto relu = std::make_shared<ov::op::v0::Relu>(pool->output(0));
        function = std::make_shared<ov::Model>(ov::OutputVector{relu}, ov::ParameterVector{input});
        abs_threshold = 0.0f;
        rel_threshold = 0.0f;
    }

    void generate_inputs(const std::vector<ov::Shape>& shapes) override {
        inputs.clear();
        ov::Tensor zeros(inType, shapes.at(0));
        std::fill_n(zeros.data<float>(), zeros.get_size(), 0.0f);
        inputs.emplace(function->input(0).get_node_shared_ptr(), zeros);
    }
};

TEST_F(MaxPool8ChannelPreservation, NPU3720_TestKindSubgraph) {
    setDefaultHardwareMode();
    run(Platform::NPU3720);
}

}  // namespace ov::test
