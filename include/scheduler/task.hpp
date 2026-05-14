#pragma once

#include "core/types.hpp"
#include <vector>
#include <string>
#include <atomic>

namespace npu {

struct TaskDescriptor {
    TaskId id = 0;
    std::string name;
    uint32_t priority = 0;
    uint64_t deadline_cycle = UINT64_MAX;
    uint64_t compute_estimate = 0;
    size_t memory_requirement = 0;
    std::vector<TaskId> dependencies;
    NodeId associated_node = 0;
    CoreId assigned_core = UINT32_MAX;
};

class Task {
public:
    explicit Task(TaskDescriptor desc)
        : desc_(std::move(desc)) {}

    [[nodiscard]] TaskId id() const { return desc_.id; }
    [[nodiscard]] const std::string& name() const { return desc_.name; }
    [[nodiscard]] uint32_t priority() const { return desc_.priority; }
    [[nodiscard]] uint64_t deadline() const { return desc_.deadline_cycle; }
    [[nodiscard]] uint64_t compute_estimate() const { return desc_.compute_estimate; }
    [[nodiscard]] size_t memory_requirement() const { return desc_.memory_requirement; }
    [[nodiscard]] const std::vector<TaskId>& dependencies() const { return desc_.dependencies; }
    [[nodiscard]] NodeId associated_node() const { return desc_.associated_node; }
    [[nodiscard]] CoreId assigned_core() const { return desc_.assigned_core; }

    [[nodiscard]] TaskState state() const { return state_.load(); }
    void set_state(TaskState s) { state_.store(s); }
    void set_assigned_core(CoreId core) { desc_.assigned_core = core; }

    void set_dispatch_cycle(uint64_t cycle) { dispatch_cycle_ = cycle; }
    void set_start_cycle(uint64_t cycle) { start_cycle_ = cycle; }
    void set_complete_cycle(uint64_t cycle) { complete_cycle_ = cycle; }

    [[nodiscard]] uint64_t dispatch_cycle() const { return dispatch_cycle_; }
    [[nodiscard]] uint64_t start_cycle() const { return start_cycle_; }
    [[nodiscard]] uint64_t complete_cycle() const { return complete_cycle_; }
    [[nodiscard]] uint64_t wait_time() const { return start_cycle_ > dispatch_cycle_ ? start_cycle_ - dispatch_cycle_ : 0; }
    [[nodiscard]] uint64_t execution_time() const { return complete_cycle_ > start_cycle_ ? complete_cycle_ - start_cycle_ : 0; }
    [[nodiscard]] uint64_t turnaround_time() const { return complete_cycle_ > dispatch_cycle_ ? complete_cycle_ - dispatch_cycle_ : 0; }

    [[nodiscard]] bool deadline_met() const {
        return state_.load() == TaskState::Completed && complete_cycle_ <= desc_.deadline_cycle;
    }

    void increment_age() { ++age_; }
    [[nodiscard]] uint32_t age() const { return age_; }

    [[nodiscard]] uint32_t effective_priority() const {
        return desc_.priority + age_;
    }

private:
    TaskDescriptor desc_;
    std::atomic<TaskState> state_{TaskState::Pending};
    uint64_t dispatch_cycle_ = 0;
    uint64_t start_cycle_ = 0;
    uint64_t complete_cycle_ = 0;
    uint32_t age_ = 0;
};

using TaskPtr = std::shared_ptr<Task>;

}  // namespace npu
