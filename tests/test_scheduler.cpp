#include <gtest/gtest.h>
#include "scheduler/scheduler.hpp"
#include "scheduler/dispatch_policy.hpp"
#include "scheduler/load_balancer.hpp"

using namespace npu;

class SchedulerTest : public ::testing::Test {
protected:
    RuntimeConfig config{.num_cores = 4, .scheduler_mode = SchedulerMode::AdaptiveHybrid};

    TaskPtr make_task(TaskId id, uint32_t priority = 5, uint64_t compute = 100,
                     uint64_t deadline = UINT64_MAX, std::vector<TaskId> deps = {}) {
        TaskDescriptor desc{
            .id = id,
            .name = "task_" + std::to_string(id),
            .priority = priority,
            .deadline_cycle = deadline,
            .compute_estimate = compute,
            .memory_requirement = 1024,
            .dependencies = std::move(deps),
            .associated_node = 0,
            .assigned_core = UINT32_MAX
        };
        return std::make_shared<Task>(std::move(desc));
    }
};

TEST_F(SchedulerTest, SubmitAndDispatch) {
    Scheduler scheduler(config);
    scheduler.submit_task(make_task(1));
    scheduler.submit_task(make_task(2));

    auto dispatched = scheduler.dispatch(0);
    EXPECT_EQ(dispatched.size(), 2u);
}

TEST_F(SchedulerTest, DependencyOrdering) {
    Scheduler scheduler(config);
    scheduler.submit_task(make_task(1));
    scheduler.submit_task(make_task(2, 5, 100, UINT64_MAX, {1}));

    auto d1 = scheduler.dispatch(0);
    EXPECT_EQ(d1.size(), 1u);
    EXPECT_EQ(d1[0].first->id(), 1u);

    scheduler.notify_completion(1, 100);
    auto d2 = scheduler.dispatch(100);
    EXPECT_EQ(d2.size(), 1u);
    EXPECT_EQ(d2[0].first->id(), 2u);
}

TEST_F(SchedulerTest, EDFOrdering) {
    RuntimeConfig edf_config{.num_cores = 4, .scheduler_mode = SchedulerMode::EDF};
    Scheduler scheduler(edf_config);

    scheduler.submit_task(make_task(1, 5, 100, 500));
    scheduler.submit_task(make_task(2, 5, 100, 200));
    scheduler.submit_task(make_task(3, 5, 100, 1000));

    auto dispatched = scheduler.dispatch(0);
    ASSERT_GE(dispatched.size(), 2u);
    EXPECT_EQ(dispatched[0].first->id(), 2u);
}

TEST_F(SchedulerTest, FixedPriorityOrdering) {
    RuntimeConfig fp_config{.num_cores = 4, .scheduler_mode = SchedulerMode::FixedPriority};
    Scheduler scheduler(fp_config);

    scheduler.submit_task(make_task(1, 3, 100));
    scheduler.submit_task(make_task(2, 10, 100));
    scheduler.submit_task(make_task(3, 7, 100));

    auto dispatched = scheduler.dispatch(0);
    ASSERT_GE(dispatched.size(), 2u);
    EXPECT_EQ(dispatched[0].first->id(), 2u);
}

TEST_F(SchedulerTest, CompletionMetrics) {
    Scheduler scheduler(config);
    scheduler.submit_task(make_task(1));
    scheduler.dispatch(0);
    scheduler.notify_completion(1, 100);

    auto metrics = scheduler.metrics();
    EXPECT_EQ(metrics.total_dispatched, 1u);
    EXPECT_EQ(metrics.total_completed, 1u);
}

TEST_F(SchedulerTest, DeadlineTracking) {
    Scheduler scheduler(config);
    scheduler.submit_task(make_task(1, 5, 100, 200));
    scheduler.dispatch(0);
    scheduler.notify_completion(1, 150);

    auto metrics = scheduler.metrics();
    EXPECT_EQ(metrics.deadlines_met, 1u);
    EXPECT_EQ(metrics.deadlines_missed, 0u);
}

TEST_F(SchedulerTest, DeadlineMissed) {
    Scheduler scheduler(config);
    scheduler.submit_task(make_task(1, 5, 100, 50));
    scheduler.dispatch(0);
    scheduler.notify_completion(1, 100);

    auto metrics = scheduler.metrics();
    EXPECT_EQ(metrics.deadlines_missed, 1u);
}

TEST_F(SchedulerTest, LoadBalancing) {
    Scheduler scheduler(config);

    for (TaskId i = 1; i <= 8; ++i) {
        scheduler.submit_task(make_task(i, 5, 100));
    }

    auto dispatched = scheduler.dispatch(0);
    EXPECT_EQ(dispatched.size(), 8u);

    std::vector<uint32_t> core_counts(4, 0);
    for (const auto& [task, core] : dispatched) {
        core_counts[core]++;
    }

    for (auto count : core_counts) {
        EXPECT_EQ(count, 2u);
    }
}

TEST_F(SchedulerTest, WeightedFairnessAging) {
    RuntimeConfig wf_config{.num_cores = 1, .scheduler_mode = SchedulerMode::WeightedFairness};
    Scheduler scheduler(wf_config);

    scheduler.submit_task(make_task(1, 1, 100));
    scheduler.submit_task(make_task(2, 10, 100));

    auto dispatched = scheduler.dispatch(0);
    ASSERT_EQ(dispatched.size(), 2u);
    // Higher priority task should be dispatched first (sorted order)
    EXPECT_EQ(dispatched[0].first->id(), 2u);
    EXPECT_EQ(dispatched[1].first->id(), 1u);
}

TEST(LoadBalancerTest, SelectLeastLoaded) {
    LoadBalancer lb(4);
    lb.record_dispatch(0, 100);
    lb.record_dispatch(1, 200);
    lb.record_dispatch(2, 50);
    lb.record_dispatch(3, 300);

    auto task = std::make_shared<Task>(TaskDescriptor{.id = 1, .name = "t"});
    CoreId selected = lb.select_core(task);
    EXPECT_EQ(selected, 2u);
}

TEST(LoadBalancerTest, LoadImbalance) {
    LoadBalancer lb(4);
    lb.record_dispatch(0, 100);
    lb.record_dispatch(1, 100);
    lb.record_dispatch(2, 100);
    lb.record_dispatch(3, 400);

    EXPECT_GT(lb.load_imbalance(), 0.0);
}
