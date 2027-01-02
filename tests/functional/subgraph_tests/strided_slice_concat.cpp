//
// Copyright (C) 2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vpu_ov2_layer_test.hpp"

#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/strided_slice.hpp"

#include <numeric>
#include <vector>

namespace ov::test::subgraph {
namespace {

struct Crop {
    ov::Shape input;
    std::vector<int64_t> end;
    std::vector<int64_t> steps = {1, 1, 1, 1};
    bool appendChannel = true;
};

class StridedSliceConcat : public VpuOv2LayerTest, public testing::WithParamInterface<Crop> {
public:
    void SetUp() override {
        const auto& [inputShape, end, steps, appendChannel] = GetParam();
        init_input_shapes({{ov::PartialShape(inputShape), {inputShape}}});
        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes.at(0));
        const auto makeIndex = [](const std::vector<int64_t>& values) {
            return ov::op::v0::Constant::create(ov::element::i64, {values.size()}, values);
        };
        const std::vector<int64_t> zeros(inputShape.size(), 0);
        const auto slice = std::make_shared<ov::op::v1::StridedSlice>(input, makeIndex(zeros), makeIndex(end),
                                                                      makeIndex(steps), zeros, zeros);
        ov::Output<ov::Node> result = slice;
        if (appendChannel) {
            auto padShape = slice->get_output_shape(0);
            padShape[1] = 1;
            const auto pad = ov::op::v0::Constant::create(ov::element::f32, padShape, {0.0f});
            result = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{slice, pad}, 1);
        }
        const ov::ResultVector outputs{std::make_shared<ov::op::v0::Result>(result)};
        function = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input}, "StridedSliceConcat");
    }

    void generate_inputs(const std::vector<ov::Shape>& shapes) override {
        inputs.clear();
        ov::Tensor input(ov::element::f32, shapes.at(0));
        auto* data = input.data<float>();
        // Make misplaced values visible even when the DMA row widths are valid.
        std::iota(data, data + input.get_size(), 1.0f);
        inputs[function->input().get_node_shared_ptr()] = input;
    }
};

TEST_P(StridedSliceConcat, NPU3720_HW_TestKindSubgraph) {
    setDefaultHardwareMode();
    run(Platform::NPU3720);
}

const std::vector<Crop> crops = {
        {{2, 1, 3, 2}, {2, 1, 2, 1}},
        {{2, 2, 3, 2}, {2, 1, 2, 1}},
        {{2, 3, 6, 6}, {2, 1, 4, 4}},
        {{2, 3, 3, 2}, {2, 2, 2, 1}},
        // The next row starts after five elements, even though three steps of two span six.
        {{1, 3, 3, 5}, {1, 3, 3, 5}, {1, 1, 1, 2}, false},
        // A singleton channel sorts after the batch dimension by stride.
        {{2, 2, 7, 3}, {2, 2, 7, 3}, {1, 3, 3, 1}},
};

INSTANTIATE_TEST_SUITE_P(smoke_DMA, StridedSliceConcat, testing::ValuesIn(crops));

}  // namespace
}  // namespace ov::test::subgraph
