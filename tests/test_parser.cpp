#include <gtest/gtest.h>
#include "parser/graph_parser.hpp"

using namespace npu;

TEST(GraphParserTest, ParseSimpleJSON) {
    std::string json = R"({
        "nodes": [
            {"id": 1, "op": "Conv2D"},
            {"id": 2, "op": "ReLU"}
        ],
        "edges": [
            {"from": 1, "to": 2}
        ]
    })";

    auto graph = GraphParser::parse_string(json, "test");
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(graph->node_count(), 2u);
    EXPECT_EQ(graph->edge_count(), 1u);
    EXPECT_EQ(graph->get_node(1)->op(), OpType::Conv2D);
    EXPECT_EQ(graph->get_node(2)->op(), OpType::ReLU);
}

TEST(GraphParserTest, ParseWithAttributes) {
    std::string json = R"({
        "nodes": [
            {
                "id": 1,
                "op": "Conv2D",
                "name": "my_conv",
                "attrs": {
                    "kernel_size": [3, 3],
                    "stride": [1, 1],
                    "out_channels": 64
                }
            }
        ]
    })";

    auto graph = GraphParser::parse_string(json);
    auto node = graph->get_node(1);
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->name(), "my_conv");
    EXPECT_EQ(node->attributes().int_attrs.at("out_channels"), 64);
}

TEST(GraphParserTest, ParseWithShapes) {
    std::string json = R"({
        "nodes": [
            {
                "id": 1,
                "op": "MatMul",
                "input_shapes": [[1, 128, 512]],
                "output_shapes": [[1, 128, 256]]
            }
        ]
    })";

    auto graph = GraphParser::parse_string(json);
    auto node = graph->get_node(1);
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->input_tensors().size(), 1u);
    EXPECT_EQ(node->output_tensors().size(), 1u);
    EXPECT_EQ(node->input_tensors()[0]->shape().dims.size(), 3u);
}

TEST(GraphParserTest, ImplicitEdges) {
    std::string json = R"({
        "nodes": [
            {"id": 1, "op": "Conv2D"},
            {"id": 2, "op": "ReLU"},
            {"id": 3, "op": "Pooling"}
        ]
    })";

    auto graph = GraphParser::parse_string(json);
    EXPECT_EQ(graph->edge_count(), 2u);
    EXPECT_EQ(graph->get_node(1)->outputs().size(), 1u);
    EXPECT_EQ(graph->get_node(3)->inputs().size(), 1u);
}

TEST(GraphParserTest, InvalidJSONThrows) {
    EXPECT_THROW(GraphParser::parse_string("not json"), GraphError);
}

TEST(GraphParserTest, MissingNodesThrows) {
    EXPECT_THROW(GraphParser::parse_string(R"({"edges": []})"), GraphError);
}

TEST(GraphParserTest, AllOpTypes) {
    std::string json = R"({
        "nodes": [
            {"id": 1, "op": "MatMul"},
            {"id": 2, "op": "Conv2D"},
            {"id": 3, "op": "ReLU"},
            {"id": 4, "op": "Add"},
            {"id": 5, "op": "BatchNorm"},
            {"id": 6, "op": "Pooling"},
            {"id": 7, "op": "Softmax"},
            {"id": 8, "op": "Reshape"},
            {"id": 9, "op": "Flatten"}
        ],
        "edges": [
            {"from": 1, "to": 2},
            {"from": 2, "to": 3},
            {"from": 3, "to": 4},
            {"from": 4, "to": 5},
            {"from": 5, "to": 6},
            {"from": 6, "to": 7},
            {"from": 7, "to": 8},
            {"from": 8, "to": 9}
        ]
    })";

    auto graph = GraphParser::parse_string(json);
    EXPECT_EQ(graph->node_count(), 9u);
    EXPECT_EQ(graph->get_node(1)->op(), OpType::MatMul);
    EXPECT_EQ(graph->get_node(9)->op(), OpType::Flatten);
}
