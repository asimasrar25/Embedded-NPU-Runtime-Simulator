#include <gtest/gtest.h>
#include "runtime/npu_core.hpp"
#include "runtime/execution_engine.hpp"
#include "graph/graph.hpp"

using namespace npu;

class NPUCoreTest : public ::testing::Test {
protected:
    NPUCore core{0, 1000, 4};

    TaskPtr make_task(TaskId id, uint64_t cycles) {
        TaskDescriptor desc{
            .id = id,
            .name = "task_" + std::to_string(id),
            .compute_estimate = cycles
        };
        return std::make_shared<Task>(std::move(desc));
    }
};

TEST_F(NPUCoreTest, IdleByDefault) {
    EXPECT_TRUE(core.is_idle());
    EXPECT_EQ(core.state(), CoreState::Idle);
}

TEST_F(NPUCoreTest, ExecuteTask) {
    auto task = make_task(1, 100);
    core.enqueue_task(task);

    for (int i = 0; i < 101; ++i) {
        core.tick(1);
    }

    EXPECT_TRUE(core.is_idle());
    EXPECT_EQ(core.metrics().tasks_completed, 1u);
    EXPECT_EQ(task->state(), TaskState::Completed);
}

TEST_F(NPUCoreTest, MultipleTasksSequential) {
    core.enqueue_task(make_task(1, 50));
    core.enqueue_task(make_task(2, 50));

    for (int i = 0; i < 200; ++i) {
        core.tick(1);
    }

    EXPECT_EQ(core.metrics().tasks_completed, 2u);
}

TEST_F(NPUCoreTest, StallInjection) {
    core.enqueue_task(make_task(1, 100));
    core.tick(10);  // Start executing

    core.inject_stall(20);
    EXPECT_EQ(core.state(), CoreState::Stalled);

    for (int i = 0; i < 20; ++i) {
        core.tick(1);
    }
    EXPECT_EQ(core.state(), CoreState::Executing);
    EXPECT_EQ(core.metrics().stall_cycles, 20u);
}

TEST_F(NPUCoreTest, Utilization) {
    core.enqueue_task(make_task(1, 50));
    for (int i = 0; i < 100; ++i) {
        core.tick(1);
    }

    EXPECT_NEAR(core.metrics().utilization(), 0.5, 0.01);
}

TEST_F(NPUCoreTest, CompletionCallback) {
    TaskId completed_id = 0;
    core.set_completion_callback([&completed_id](TaskPtr t) {
        completed_id = t->id();
    });

    core.enqueue_task(make_task(42, 10));
    for (int i = 0; i < 20; ++i) {
        core.tick(1);
    }

    EXPECT_EQ(completed_id, 42u);
}

TEST_F(NPUCoreTest, QueueSaturation) {
    core.set_max_queue_depth(4);
    for (int i = 0; i < 4; ++i) {
        core.enqueue_task(make_task(static_cast<TaskId>(i + 1), 100));
    }
    EXPECT_TRUE(core.is_saturated());
}

class ExecutionEngineTest : public ::testing::Test {
protected:
    RuntimeConfig config{.num_cores = 2, .scheduler_mode = SchedulerMode::AdaptiveHybrid};
};

TEST_F(ExecutionEngineTest, ExecuteSimpleGraph) {
    ExecutionEngine engine(config);
    Graph g("simple");

    g.add_node(std::make_shared<Node>(1, OpType::Conv2D, "conv"));
    g.add_node(std::make_shared<Node>(2, OpType::ReLU, "relu"));
    g.add_node(std::make_shared<Node>(3, OpType::Softmax, "softmax"));
    g.add_edge(1, 2);
    g.add_edge(2, 3);

    auto result = engine.execute_graph(g);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.tasks_executed, 3u);
    EXPECT_GT(result.total_cycles, 0u);
}

TEST_F(ExecutionEngineTest, ParallelExecution) {
    RuntimeConfig parallel_config{.num_cores = 4};
    ExecutionEngine engine(parallel_config);

    Graph g("parallel");
    g.add_node(std::make_shared<Node>(1, OpType::Conv2D));
    g.add_node(std::make_shared<Node>(2, OpType::Conv2D));
    g.add_node(std::make_shared<Node>(3, OpType::Conv2D));
    g.add_node(std::make_shared<Node>(4, OpType::Add));
    g.add_edge(1, 4);
    g.add_edge(2, 4);
    g.add_edge(3, 4);

    auto result = engine.execute_graph(g);
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.tasks_executed, 4u);
}

TEST_F(ExecutionEngineTest, CoreMetrics) {
    ExecutionEngine engine(config);
    Graph g("metrics");
    g.add_node(std::make_shared<Node>(1, OpType::MatMul));
    g.add_node(std::make_shared<Node>(2, OpType::ReLU));
    g.add_edge(1, 2);

    auto result = engine.execute_graph(g);
    EXPECT_FALSE(result.core_metrics.empty());

    uint64_t total_tasks = 0;
    for (const auto& cm : result.core_metrics) {
        total_tasks += cm.tasks_completed;
    }
    EXPECT_EQ(total_tasks, 2u);
}
