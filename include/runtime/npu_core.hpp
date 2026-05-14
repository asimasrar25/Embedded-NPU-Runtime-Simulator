#pragma once

#include "core/types.hpp"
#include "core/config.hpp"
#include "scheduler/task.hpp"
#include "utils/logger.hpp"
#include <queue>
#include <optional>
#include <functional>

namespace npu {

enum class CoreState : uint8_t {
    Idle,
    Executing,
    Stalled,
    Flushing
};

struct CoreMetrics {
    uint64_t total_cycles = 0;
    uint64_t busy_cycles = 0;
    uint64_t stall_cycles = 0;
    uint64_t idle_cycles = 0;
    uint64_t tasks_completed = 0;
    uint64_t instructions_retired = 0;

    [[nodiscard]] double utilization() const {
        if (total_cycles == 0) return 0.0;
        return static_cast<double>(busy_cycles) / static_cast<double>(total_cycles);
    }
};

class NPUCore {
public:
    NPUCore(CoreId id, uint64_t frequency_mhz, uint64_t throughput_ops_per_cycle)
        : id_(id), frequency_mhz_(frequency_mhz),
          throughput_(throughput_ops_per_cycle) {}

    void enqueue_task(TaskPtr task) {
        task_queue_.push(std::move(task));
    }

    void tick(uint64_t cycles = 1) {
        metrics_.total_cycles += cycles;

        switch (state_) {
            case CoreState::Idle:
                if (!task_queue_.empty()) {
                    begin_execution();
                } else {
                    metrics_.idle_cycles += cycles;
                }
                break;

            case CoreState::Executing:
                execute_cycles(cycles);
                break;

            case CoreState::Stalled:
                metrics_.stall_cycles += cycles;
                stall_remaining_ = stall_remaining_ > cycles ? stall_remaining_ - cycles : 0;
                if (stall_remaining_ == 0) {
                    state_ = CoreState::Executing;
                }
                break;

            case CoreState::Flushing:
                state_ = CoreState::Idle;
                break;
        }
    }

    void inject_stall(uint64_t stall_cycles) {
        if (state_ == CoreState::Executing) {
            state_ = CoreState::Stalled;
            stall_remaining_ = stall_cycles;
        }
    }

    [[nodiscard]] CoreId id() const { return id_; }
    [[nodiscard]] CoreState state() const { return state_; }
    [[nodiscard]] const CoreMetrics& metrics() const { return metrics_; }
    [[nodiscard]] size_t queue_depth() const { return task_queue_.size(); }
    [[nodiscard]] bool is_idle() const { return state_ == CoreState::Idle && task_queue_.empty(); }
    [[nodiscard]] uint64_t frequency_mhz() const { return frequency_mhz_; }

    [[nodiscard]] bool is_saturated() const {
        return task_queue_.size() >= max_queue_depth_;
    }

    void set_completion_callback(std::function<void(TaskPtr)> cb) {
        completion_callback_ = std::move(cb);
    }

    void set_max_queue_depth(size_t depth) { max_queue_depth_ = depth; }

    void reset() {
        while (!task_queue_.empty()) task_queue_.pop();
        current_task_.reset();
        state_ = CoreState::Idle;
        remaining_cycles_ = 0;
        stall_remaining_ = 0;
        metrics_ = {};
    }

private:
    void begin_execution() {
        current_task_ = task_queue_.front();
        task_queue_.pop();
        current_task_->set_state(TaskState::Running);
        current_task_->set_start_cycle(metrics_.total_cycles);
        state_ = CoreState::Executing;

        remaining_cycles_ = current_task_->compute_estimate();
        if (remaining_cycles_ == 0) remaining_cycles_ = 1;

        NPU_LOG_DEBUG("Core {} started task {} ({} cycles)",
                     id_, current_task_->name(), remaining_cycles_);
    }

    void execute_cycles(uint64_t cycles) {
        uint64_t executed = std::min(cycles, remaining_cycles_);
        remaining_cycles_ -= executed;
        metrics_.busy_cycles += executed;
        metrics_.instructions_retired += executed * throughput_;

        if (remaining_cycles_ == 0) {
            complete_current_task();
            if (cycles > executed) {
                metrics_.idle_cycles += (cycles - executed);
            }
        }
    }

    void complete_current_task() {
        current_task_->set_state(TaskState::Completed);
        current_task_->set_complete_cycle(metrics_.total_cycles);
        ++metrics_.tasks_completed;

        NPU_LOG_DEBUG("Core {} completed task {}", id_, current_task_->name());

        if (completion_callback_) {
            completion_callback_(current_task_);
        }

        current_task_.reset();
        state_ = CoreState::Idle;
    }

    CoreId id_;
    uint64_t frequency_mhz_;
    uint64_t throughput_;
    CoreState state_ = CoreState::Idle;
    size_t max_queue_depth_ = 16;

    std::queue<TaskPtr> task_queue_;
    TaskPtr current_task_;
    uint64_t remaining_cycles_ = 0;
    uint64_t stall_remaining_ = 0;
    CoreMetrics metrics_;
    std::function<void(TaskPtr)> completion_callback_;
};

}  // namespace npu
