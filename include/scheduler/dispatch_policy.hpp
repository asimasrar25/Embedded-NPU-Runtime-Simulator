#pragma once

#include "scheduler/task.hpp"
#include <vector>
#include <algorithm>

namespace npu {

class DispatchPolicy {
public:
    virtual ~DispatchPolicy() = default;
    virtual void sort_ready_queue(std::vector<TaskPtr>& tasks, uint64_t current_cycle) = 0;
    [[nodiscard]] virtual std::string name() const = 0;
};

class EDFPolicy : public DispatchPolicy {
public:
    void sort_ready_queue(std::vector<TaskPtr>& tasks, uint64_t) override {
        std::sort(tasks.begin(), tasks.end(),
            [](const TaskPtr& a, const TaskPtr& b) {
                return a->deadline() < b->deadline();
            });
    }
    [[nodiscard]] std::string name() const override { return "EDF"; }
};

class FixedPriorityPolicy : public DispatchPolicy {
public:
    void sort_ready_queue(std::vector<TaskPtr>& tasks, uint64_t) override {
        std::sort(tasks.begin(), tasks.end(),
            [](const TaskPtr& a, const TaskPtr& b) {
                return a->priority() > b->priority();
            });
    }
    [[nodiscard]] std::string name() const override { return "FixedPriority"; }
};

class WeightedFairnessPolicy : public DispatchPolicy {
public:
    void sort_ready_queue(std::vector<TaskPtr>& tasks, uint64_t) override {
        std::sort(tasks.begin(), tasks.end(),
            [](const TaskPtr& a, const TaskPtr& b) {
                return a->effective_priority() > b->effective_priority();
            });
        for (auto& t : tasks) {
            t->increment_age();
        }
    }
    [[nodiscard]] std::string name() const override { return "WeightedFairness"; }
};

class AdaptiveHybridPolicy : public DispatchPolicy {
public:
    void sort_ready_queue(std::vector<TaskPtr>& tasks, uint64_t current_cycle) override {
        std::sort(tasks.begin(), tasks.end(),
            [current_cycle](const TaskPtr& a, const TaskPtr& b) {
                return compute_score(a, current_cycle) > compute_score(b, current_cycle);
            });
        for (auto& t : tasks) {
            t->increment_age();
        }
    }
    [[nodiscard]] std::string name() const override { return "AdaptiveHybrid"; }

private:
    static double compute_score(const TaskPtr& task, uint64_t current_cycle) {
        double priority_score = static_cast<double>(task->effective_priority()) * 0.3;

        double deadline_urgency = 0.0;
        if (task->deadline() != UINT64_MAX) {
            int64_t slack = static_cast<int64_t>(task->deadline()) -
                           static_cast<int64_t>(current_cycle) -
                           static_cast<int64_t>(task->compute_estimate());
            if (slack <= 0) {
                deadline_urgency = 100.0;
            } else {
                deadline_urgency = 1000.0 / static_cast<double>(slack);
            }
        }
        double deadline_score = deadline_urgency * 0.5;

        double age_score = static_cast<double>(task->age()) * 0.2;

        return priority_score + deadline_score + age_score;
    }
};

inline std::unique_ptr<DispatchPolicy> create_policy(SchedulerMode mode) {
    switch (mode) {
        case SchedulerMode::EDF:              return std::make_unique<EDFPolicy>();
        case SchedulerMode::FixedPriority:    return std::make_unique<FixedPriorityPolicy>();
        case SchedulerMode::WeightedFairness: return std::make_unique<WeightedFairnessPolicy>();
        case SchedulerMode::AdaptiveHybrid:   return std::make_unique<AdaptiveHybridPolicy>();
    }
    return std::make_unique<AdaptiveHybridPolicy>();
}

}  // namespace npu
