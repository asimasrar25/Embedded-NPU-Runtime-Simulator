#pragma once

#include "runtime/npu_core.hpp"
#include "scheduler/scheduler.hpp"
#include "memory/tensor_allocator.hpp"
#include "dma/dma_engine.hpp"
#include "graph/graph.hpp"
#include "core/config.hpp"
#include "utils/logger.hpp"
#include <vector>
#include <memory>
#include <atomic>

namespace npu {

struct ExecutionResult {
    bool success = false;
    uint64_t total_cycles = 0;
    uint64_t tasks_executed = 0;
    uint64_t deadlines_met = 0;
    uint64_t deadlines_missed = 0;
    std::vector<CoreMetrics> core_metrics;
    SchedulerMetrics scheduler_metrics;
};

class ExecutionEngine {
public:
    explicit ExecutionEngine(const RuntimeConfig& config)
        : config_(config),
          scheduler_(config),
          allocator_(config),
          dma_engine_(config) {
        for (uint32_t i = 0; i < config.num_cores; ++i) {
            auto core = std::make_unique<NPUCore>(
                i, config.clock_frequency_mhz, throughput_for_core(i));
            core->set_completion_callback([this](TaskPtr task) {
                on_task_completed(std::move(task));
            });
            cores_.push_back(std::move(core));
        }
    }

    ExecutionResult execute_graph(const Graph& graph) {
        NPU_LOG_INFO("Beginning graph execution: {} ({} nodes)",
                    graph.name(), graph.node_count());

        auto order = graph.topological_order();
        submit_graph_tasks(graph, order);

        uint64_t cycle = 0;
        constexpr uint64_t max_cycles = 10'000'000;

        while (!all_complete() && cycle < max_cycles) {
            auto dispatched = scheduler_.dispatch(cycle);
            for (auto& [task, core_id] : dispatched) {
                if (core_id < cores_.size()) {
                    cores_[core_id]->enqueue_task(task);
                }
            }

            for (auto& core : cores_) {
                core->tick(1);
            }
            dma_engine_.tick(1);
            ++cycle;
        }

        return build_result(cycle);
    }

    void cancel() { cancelled_.store(true); }
    [[nodiscard]] bool is_running() const { return running_.load(); }

    Scheduler& scheduler() { return scheduler_; }
    TensorAllocator& allocator() { return allocator_; }
    DMAEngine& dma_engine() { return dma_engine_; }
    [[nodiscard]] const std::vector<std::unique_ptr<NPUCore>>& cores() const { return cores_; }

    void reset() {
        scheduler_.reset();
        allocator_.reset();
        dma_engine_.reset();
        for (auto& core : cores_) core->reset();
        completed_count_.store(0);
        total_tasks_.store(0);
        cancelled_.store(false);
        running_.store(false);
    }

private:
    void submit_graph_tasks(const Graph& graph, const std::vector<NodeId>& order) {
        TaskId next_id = 1;
        std::unordered_map<NodeId, TaskId> node_task_map;

        for (NodeId nid : order) {
            auto node = graph.get_node(nid);
            if (!node) continue;

            std::vector<TaskId> deps;
            for (auto input : node->inputs()) {
                auto it = node_task_map.find(input);
                if (it != node_task_map.end()) {
                    deps.push_back(it->second);
                }
            }

            TaskDescriptor desc{
                .id = next_id,
                .name = node->name(),
                .priority = compute_priority(node->op()),
                .deadline_cycle = UINT64_MAX,
                .compute_estimate = node->compute_cost_estimate(),
                .memory_requirement = node->memory_requirement_estimate(),
                .dependencies = std::move(deps),
                .associated_node = nid,
                .assigned_core = UINT32_MAX
            };

            auto task = std::make_shared<Task>(std::move(desc));
            scheduler_.submit_task(task);
            node_task_map[nid] = next_id;
            ++next_id;
        }

        total_tasks_.store(next_id - 1);
        running_.store(true);
    }

    void on_task_completed(TaskPtr task) {
        scheduler_.notify_completion(task->id(), task->complete_cycle());
        ++completed_count_;
    }

    [[nodiscard]] bool all_complete() const {
        return completed_count_.load() >= total_tasks_.load() || cancelled_.load();
    }

    ExecutionResult build_result(uint64_t total_cycles) {
        running_.store(false);
        ExecutionResult result;
        result.success = !cancelled_.load();
        result.total_cycles = total_cycles;
        result.tasks_executed = completed_count_.load();
        result.scheduler_metrics = scheduler_.metrics();
        result.deadlines_met = result.scheduler_metrics.deadlines_met;
        result.deadlines_missed = result.scheduler_metrics.deadlines_missed;

        for (const auto& core : cores_) {
            result.core_metrics.push_back(core->metrics());
        }
        return result;
    }

    static uint32_t compute_priority(OpType op) {
        switch (op) {
            case OpType::Conv2D:    return 10;
            case OpType::MatMul:    return 10;
            case OpType::BatchNorm: return 7;
            case OpType::Pooling:   return 6;
            case OpType::Softmax:   return 8;
            case OpType::ReLU:      return 5;
            case OpType::Add:       return 5;
            case OpType::Reshape:   return 3;
            case OpType::Flatten:   return 3;
        }
        return 5;
    }

    static uint64_t throughput_for_core(uint32_t) {
        return 4;
    }

    RuntimeConfig config_;
    Scheduler scheduler_;
    TensorAllocator allocator_;
    DMAEngine dma_engine_;
    std::vector<std::unique_ptr<NPUCore>> cores_;
    std::atomic<uint64_t> completed_count_{0};
    std::atomic<uint64_t> total_tasks_{0};
    std::atomic<bool> cancelled_{false};
    std::atomic<bool> running_{false};
};

}  // namespace npu
