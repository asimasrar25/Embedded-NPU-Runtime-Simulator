#include <gtest/gtest.h>
#include "graph/graph.hpp"
#include "graph/graph_validator.hpp"
#include "graph/graph_optimizer.hpp"
#include "graph/graph_executor.hpp"

using namespace npu;

class GraphTest : public ::testing::Test {
protected:
    Graph make_linear_graph(size_t n) {
        Graph g("linear");
        for (size_t i = 1; i <= n; ++i) {
            g.add_node(std::make_shared<Node>(
                static_cast<NodeId>(i), OpType::ReLU));
        }
        for (size_t i = 1; i < n; ++i) {
            g.add_edge(static_cast<NodeId>(i), static_cast<NodeId>(i + 1));
        }
        return g;
    }
};

TEST_F(GraphTest, AddNode) {
    Graph g;
    auto node = std::make_shared<Node>(1, OpType::Conv2D, "conv1");
    g.add_node(node);
    EXPECT_EQ(g.node_count(), 1u);
    EXPECT_EQ(g.get_node(1)->op(), OpType::Conv2D);
}

TEST_F(GraphTest, AddEdge) {
    Graph g;
    g.add_node(std::make_shared<Node>(1, OpType::Conv2D));
    g.add_node(std::make_shared<Node>(2, OpType::ReLU));
    g.add_edge(1, 2);

    EXPECT_EQ(g.edge_count(), 1u);
    EXPECT_EQ(g.get_node(1)->outputs().size(), 1u);
    EXPECT_EQ(g.get_node(2)->inputs().size(), 1u);
}

TEST_F(GraphTest, DuplicateNodeThrows) {
    Graph g;
    g.add_node(std::make_shared<Node>(1, OpType::ReLU));
    EXPECT_THROW(g.add_node(std::make_shared<Node>(1, OpType::ReLU)), GraphError);
}

TEST_F(GraphTest, TopologicalOrder) {
    auto g = make_linear_graph(5);
    auto order = g.topological_order();

    ASSERT_EQ(order.size(), 5u);
    for (size_t i = 0; i < order.size(); ++i) {
        EXPECT_EQ(order[i], static_cast<NodeId>(i + 1));
    }
}

TEST_F(GraphTest, CycleDetection) {
    Graph g;
    g.add_node(std::make_shared<Node>(1, OpType::ReLU));
    g.add_node(std::make_shared<Node>(2, OpType::ReLU));
    g.add_node(std::make_shared<Node>(3, OpType::ReLU));
    g.add_edge(1, 2);
    g.add_edge(2, 3);
    g.add_edge(3, 1);

    EXPECT_TRUE(g.has_cycle());
}

TEST_F(GraphTest, SourceAndSinkNodes) {
    Graph g;
    g.add_node(std::make_shared<Node>(1, OpType::Conv2D));
    g.add_node(std::make_shared<Node>(2, OpType::ReLU));
    g.add_node(std::make_shared<Node>(3, OpType::Softmax));
    g.add_edge(1, 2);
    g.add_edge(2, 3);

    auto sources = g.source_nodes();
    auto sinks = g.sink_nodes();

    EXPECT_EQ(sources.size(), 1u);
    EXPECT_EQ(sources[0], 1u);
    EXPECT_EQ(sinks.size(), 1u);
    EXPECT_EQ(sinks[0], 3u);
}

TEST_F(GraphTest, DiamondDAG) {
    Graph g;
    g.add_node(std::make_shared<Node>(1, OpType::Conv2D));
    g.add_node(std::make_shared<Node>(2, OpType::ReLU));
    g.add_node(std::make_shared<Node>(3, OpType::ReLU));
    g.add_node(std::make_shared<Node>(4, OpType::Add));
    g.add_edge(1, 2);
    g.add_edge(1, 3);
    g.add_edge(2, 4);
    g.add_edge(3, 4);

    EXPECT_FALSE(g.has_cycle());
    auto order = g.topological_order();
    EXPECT_EQ(order.size(), 4u);
    EXPECT_EQ(order[0], 1u);
    EXPECT_EQ(order[3], 4u);
}

TEST(GraphValidatorTest, ValidGraph) {
    Graph g;
    g.add_node(std::make_shared<Node>(1, OpType::Conv2D));
    g.add_node(std::make_shared<Node>(2, OpType::ReLU));
    g.add_edge(1, 2);

    GraphValidator validator;
    auto result = validator.validate(g);
    EXPECT_TRUE(result.valid);
    EXPECT_TRUE(result.errors.empty());
}

TEST(GraphValidatorTest, EmptyGraphInvalid) {
    Graph g;
    GraphValidator validator;
    auto result = validator.validate(g);
    EXPECT_FALSE(result.valid);
}

TEST(GraphValidatorTest, CyclicGraphInvalid) {
    Graph g;
    g.add_node(std::make_shared<Node>(1, OpType::ReLU));
    g.add_node(std::make_shared<Node>(2, OpType::ReLU));
    g.add_edge(1, 2);
    g.add_edge(2, 1);

    GraphValidator validator;
    auto result = validator.validate(g);
    EXPECT_FALSE(result.valid);
}

TEST(GraphOptimizerTest, ReluFusion) {
    Graph g;
    g.add_node(std::make_shared<Node>(1, OpType::Conv2D, "conv1"));
    g.add_node(std::make_shared<Node>(2, OpType::ReLU, "relu1"));
    g.add_edge(1, 2);

    GraphOptimizer optimizer;
    optimizer.register_pass("fuse_relu", GraphOptimizer::fuse_relu_pass());
    size_t applied = optimizer.optimize(g);

    EXPECT_EQ(applied, 1u);
    auto node = g.get_node(1);
    EXPECT_TRUE(node->attributes().string_attrs.contains("fused_activation"));
}

TEST(GraphExecutorTest, ExecuteLinearGraph) {
    Graph g;
    g.add_node(std::make_shared<Node>(1, OpType::Conv2D));
    g.add_node(std::make_shared<Node>(2, OpType::ReLU));
    g.add_node(std::make_shared<Node>(3, OpType::Softmax));
    g.add_edge(1, 2);
    g.add_edge(2, 3);

    GraphExecutor executor;
    auto stats = executor.execute(g);

    EXPECT_EQ(stats.nodes_executed, 3u);
    EXPECT_GT(stats.total_cycles, 0u);
}
