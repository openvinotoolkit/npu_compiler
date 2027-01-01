//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/divide.hpp"
#include "openvino/op/floor_mod.hpp"
#include "openvino/op/mod.hpp"
#include "vpu_ov2_layer_test.hpp"

#include <sstream>

namespace ov {
namespace test {

// Operations that differ in how integer division and remainder round:
//  - FloorDivide: Divide with pythondiv=true (default), rounds down
//  - TruncDivide: Divide with pythondiv=false, rounds toward zero
//  - FloorMod: remainder with the sign of the divisor
//  - TruncMod: Mod, remainder with the sign of the dividend
enum class IntegerDivisionKind { FloorDivide, TruncDivide, FloorMod, TruncMod };

std::ostream& operator<<(std::ostream& os, IntegerDivisionKind kind) {
    switch (kind) {
    case IntegerDivisionKind::FloorDivide:
        return os << "FloorDivide";
    case IntegerDivisionKind::TruncDivide:
        return os << "TruncDivide";
    case IntegerDivisionKind::FloorMod:
        return os << "FloorMod";
    case IntegerDivisionKind::TruncMod:
        return os << "TruncMod";
    }
    return os;
}

using EltwiseIntegerFloorParams = std::tuple<ov::element::Type, IntegerDivisionKind, std::vector<ov::Shape>>;

// Test purpose: signed integer Divide (pythondiv true and false), FloorMod and Mod must round as OpenVINO specifies
// when the operands have opposite signs and the division has a remainder. The inputs contain all sign combinations.
class EltwiseIntegerFloorLayerTest :
        virtual public VpuOv2LayerTest,
        public testing::WithParamInterface<EltwiseIntegerFloorParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<EltwiseIntegerFloorParams>& obj) {
        const auto& [precision, kind, shapes] = obj.param;

        std::ostringstream result;
        result << kind << "_" << precision << "_";
        for (const auto& shape : shapes) {
            for (size_t dimIdx = 0; dimIdx < shape.size(); ++dimIdx) {
                result << (dimIdx == 0 ? "" : "x") << shape[dimIdx];
            }
            result << "_";
        }

        auto name = result.str();
        name.pop_back();
        return name;
    }

protected:
    void SetUp() override {
        const auto& [precision, kind, shapes] = GetParam();
        inType = outType = precision;

        init_input_shapes(static_shapes_to_test_representation(shapes));

        ov::ParameterVector params;
        for (const auto& shape : inputDynamicShapes) {
            params.push_back(std::make_shared<ov::op::v0::Parameter>(precision, shape));
        }

        std::shared_ptr<ov::Node> op;
        switch (kind) {
        case IntegerDivisionKind::FloorDivide:
            op = std::make_shared<ov::op::v1::Divide>(params[0], params[1], /*pythondiv=*/true);
            break;
        case IntegerDivisionKind::TruncDivide:
            op = std::make_shared<ov::op::v1::Divide>(params[0], params[1], /*pythondiv=*/false);
            break;
        case IntegerDivisionKind::FloorMod:
            op = std::make_shared<ov::op::v1::FloorMod>(params[0], params[1]);
            break;
        case IntegerDivisionKind::TruncMod:
            op = std::make_shared<ov::op::v1::Mod>(params[0], params[1]);
            break;
        }

        const ov::ResultVector results{std::make_shared<ov::op::v0::Result>(op)};
        function = std::make_shared<ov::Model>(results, params, "EltwiseIntegerFloor");

        // Integer results must match exactly, a result that is off by one is the bug that is tested here
        abs_threshold = 0.0f;
        rel_threshold = 0.0f;
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        // The pattern lengths are coprime, so that cycling through both patterns covers all sign combinations.
        // The first values are the ones from the bug report. Divisors are never zero, the dividend and divisor never
        // form INT_MIN / -1, and all values fit in i32 because i64 is converted to i32 by the compiler.
        static const std::vector<int32_t> dividends = {-5, 5,   -1, -64, -65, 7,     0,      -7,         64,
                                                       65, -63, 63, -1,  1,   -1000, 999999, 2147483647, -2147483647};
        static const std::vector<int32_t> divisors = {2, -2, 64, 64, 64, -7, 1, -1, 3, -3, 250007, -250007, 1073741824};

        inputs.clear();
        const auto& params = function->get_parameters();
        for (size_t inputIdx = 0; inputIdx < params.size(); ++inputIdx) {
            const auto& pattern = inputIdx == 0 ? dividends : divisors;
            ov::Tensor tensor(inType, targetInputStaticShapes[inputIdx]);

            const auto fill = [&](auto* data) {
                for (size_t i = 0; i < tensor.get_size(); ++i) {
                    data[i] = static_cast<std::remove_pointer_t<decltype(data)>>(pattern[i % pattern.size()]);
                }
            };
            if (inType == ov::element::i64) {
                fill(tensor.data<int64_t>());
            } else {
                fill(tensor.data<int32_t>());
            }

            inputs.insert({params[inputIdx], tensor});
        }
    }
};

TEST_P(EltwiseIntegerFloorLayerTest, NPU3720_SW) {
    setReferenceSoftwareMode();
    run(Platform::NPU3720);
}

TEST_P(EltwiseIntegerFloorLayerTest, NPU4000_SW) {
    setReferenceSoftwareMode();
    run(Platform::NPU4000);
}

TEST_P(EltwiseIntegerFloorLayerTest, NPU5010_SW) {
    setReferenceSoftwareMode();
    run(Platform::NPU5010);
}

TEST_P(EltwiseIntegerFloorLayerTest, NPU5020_SW) {
    setReferenceSoftwareMode();
    run(Platform::NPU5020);
}

TEST_P(EltwiseIntegerFloorLayerTest, NPU6010_SW) {
    setReferenceSoftwareMode();
    run(Platform::NPU6010);
}

}  // namespace test
}  // namespace ov

namespace {

using namespace ov::test;

const std::vector<ov::element::Type> integerPrecisions = {ov::element::i32, ov::element::i64};

const std::vector<IntegerDivisionKind> divisionKinds = {IntegerDivisionKind::FloorDivide,
                                                        IntegerDivisionKind::TruncDivide, IntegerDivisionKind::FloorMod,
                                                        IntegerDivisionKind::TruncMod};

const std::vector<std::vector<ov::Shape>> integerFloorShapes = {
        {{24}, {24}},                  // 1D, eltwise
        {{1, 3, 4, 5}, {1, 3, 4, 5}},  // NCHW, eltwise
        {{1, 3, 4, 5}, {1, 1, 1, 5}},  // divisor is broadcast over NCH
        {{1, 3, 4, 5}, {1, 1, 1, 1}},  // scalar divisor
        {{1, 1, 1, 1}, {1, 3, 4, 5}},  // scalar dividend
        {{1, 3, 1, 5}, {1, 1, 4, 1}},  // both inputs are broadcast
};

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseIntegerFloor, EltwiseIntegerFloorLayerTest,
                         ::testing::Combine(::testing::ValuesIn(integerPrecisions), ::testing::ValuesIn(divisionKinds),
                                            ::testing::ValuesIn(integerFloorShapes)),
                         EltwiseIntegerFloorLayerTest::getTestCaseName);

}  // namespace
