#pragma once

#include "scheduler/task.hpp"
#include "scheduler/dispatch_policy.hpp"
#include "scheduler/load_balancer.hpp"
#include "core/config.hpp"
#include "utils/logger.hpp"
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <vector>

namespace npu {

struct SchedulerMetrics {
    uint64_t total_dispatched = 0;
    uint64_t total_completed = 0;
    uint64_t total_starvation_events = 0;
    uint64_t deadlines_met = 0;
    uint64_t deadlines_missed = 0;
    double average_wait_time = 0.0;
    double average_turnaround_time = 0.0;
    double throughput = 0.0;
};

class Scheduler {
public:
    explicit Scheduler(const RuntimeConfig& config)
        : policy_(create_policy(config.scheduler_mode)),
          load_balancer_(config.num_cores),
          num_cores_(config.num_cores) {}

    void submit_task(TaskPtr task) {
        std::lock_guard lock(mutex_);
        task->set_state(TaskState::Pending);
        all_tasks_[task->id()] = task;

        if (dependencies_met(task)) {
            task->set_state(TaskState::Ready);
            ready_queue_.push_back(task);
        } else {
            pending_queue_.push_back(task);
        }
    }

    std::vector<std::pair<TaskPtr, CoreId>> dispatch(uint64_t current_cycle) {
        std::lock_guard lock(mutex_);
        promote_pending_tasks();

        policy_->sort_ready_queue(ready_queue_, current_cycle);

        std::vector<std::pair<TaskPtr, CoreId>> dispatched;
        auto it = ready_queue_.begin();

        while (it != ready_queue_.end()) {
            auto& task = *it;
            CoreId core = load_balancer_.select_core(task);

            task->set_state(TaskState::Dispatched);
            task->set_dispatch_cycle(current_cycle);
            task->set_assigned_core(core);
            load_balancer_.record_dispatch(core, task->compute_estimate());

            dispatched.emplace_back(task, core);
            it = ready_queue_.erase(it);
            ++metrics_.total_dispatched;

            NPU_LOG_DEBUG("Dispatched task {} to core {} (priority={}, deadline={})",
                         task->name(), core, task->priority(), task->deadline());
        }

        check_starvation(current_cycle);
        return dispatched;
    }

    void notify_completion(TaskId id, uint64_t completion_cycle) {
        std::lock_guard lock(mutex_);
        auto it = all_tasks_.find(id);
        if (it == all_tasks_.end()) return;

        auto& task = it->second;
        task->set_state(TaskState::Completed);
        task->set_complete_cycle(completion_cycle);
        completed_set_.insert(id);
        ++metrics_.total_completed;

        if (task->assigned_core() != UINT32_MAX) {
            load_balancer_.record_completion(task->assigned_core(), task->execution_time());
        }

        if (task->deadline_met()) {
            ++metrics_.deadlines_met;
        } else if (task->deadline() != UINT64_MAX) {
            ++metrics_.deadlines_missed;
        }

        update_average_metrics(task);
    }

    void notify_failure(TaskId id) {
        std::lock_guard lock(mutex_);
        auto it = all_tasks_.find(id);
        if (it == all_tasks_.end()) return;
        it->second->set_state(TaskState::Failed);
    }

    [[nodiscard]] SchedulerMetrics metrics() const {
        std::lock_guard lock(mutex_);
        return metrics_;
    }

    [[nodiscard]] const LoadBalancer& load_balancer() const { return load_balancer_; }
    [[nodiscard]] size_t pending_count() const { return pending_queue_.size(); }
    [[nodiscard]] size_t ready_count() const { return ready_queue_.size(); }
    [[nodiscard]] const std::string& policy_name() const { return policy_->name(); }

    void set_policy(SchedulerMode mode) {
        std::lock_guard lock(mutex_);
        policy_ = create_policy(mode);
    }

    void reset() {
        std::lock_guard lock(mutex_);
        ready_queue_.clear();
        pending_queue_.clear();
        all_tasks_.clear();
        completed_set_.clear();
        metrics_ = {};
        load_balancer_.reset();
    }

private:
    [[nodiscard]] bool dependencies_met(const TaskPtr& task) const {
        for (auto dep : task->dependencies()) {
            if (!completed_set_.contains(dep)) return false;
        }
        return true;
    }

    void promote_pending_tasks() {
        auto it = pending_queue_.begin();
        while (it != pending_queue_.end()) {
            if (dependencies_met(*it)) {
                (*it)->set_state(TaskState::Ready);
                ready_queue_.push_back(*it);
                it = pending_queue_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void check_starvation(uint64_t current_cycle) {
        constexpr uint32_t starvation_threshold = 100;
        for (auto& task : ready_queue_) {
            if (task->age() > starvation_threshold) {
                ++metrics_.total_starvation_events;
                NPU_LOG_WARN("Task {} is starving (age={})", task->name(), task->age());
            }
        }
        (void)current_cycle;
    }

    void update_average_metrics(const TaskPtr& task) {
        double n = static_cast<double>(metrics_.total_completed);
        metrics_.average_wait_time =
            ((n - 1.0) * metrics_.average_wait_time + static_cast<double>(task->wait_time())) / n;
        metrics_.average_turnaround_time =
            ((n - 1.0) * metrics_.average_turnaround_time + static_cast<double>(task->turnaround_time())) / n;
    }

    std::unique_ptr<DispatchPolicy> policy_;
    LoadBalancer load_balancer_;
    uint32_t num_cores_;
    std::vector<TaskPtr> ready_queue_;
    std::vector<TaskPtr> pending_queue_;
    std::unordered_map<TaskId, TaskPtr> all_tasks_;
    std::unordered_set<TaskId> completed_set_;
    SchedulerMetrics metrics_;
    mutable std::mutex mutex_;
};

}  // namespace npu
