#pragma once

#include "telemetry/metrics_collector.hpp"
#include "runtime/npu_core.hpp"
#include "scheduler/scheduler.hpp"
#include "memory/tensor_allocator.hpp"
#include "dma/dma_engine.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <string>

namespace npu {

class TelemetryExporter {
public:
    void collect_runtime_stats(const std::vector<std::unique_ptr<NPUCore>>& cores,
                              const Scheduler& scheduler,
                              const TensorAllocator& allocator,
                              const DMAEngine& dma,
                              const MetricsCollector& metrics,
                              uint64_t total_cycles) {
        stats_.task_latency = metrics.compute_latency_stats();
        stats_.average_queue_depth = metrics.average_queue_depth();
        stats_.throughput_tasks_per_second = metrics.average_throughput();
        stats_.total_cycles = total_cycles;

        stats_.core_utilizations.clear();
        for (const auto& core : cores) {
            stats_.core_utilizations.push_back(core->metrics().utilization());
        }

        size_t total_mem = allocator.sram().total_size() + allocator.dram().total_size();
        size_t used_mem = allocator.sram().used_bytes() + allocator.dram().used_bytes();
        stats_.memory_utilization_percent = total_mem > 0 ?
            (static_cast<double>(used_mem) / static_cast<double>(total_mem)) * 100.0 : 0.0;

        stats_.dma_bandwidth_utilization = dma.bandwidth_utilization();

        auto sched_metrics = scheduler.metrics();
        stats_.total_tasks = sched_metrics.total_completed;
        if (sched_metrics.total_dispatched > 0) {
            stats_.scheduler_efficiency = static_cast<double>(sched_metrics.total_completed) /
                                         static_cast<double>(sched_metrics.total_dispatched);
        }
    }

    [[nodiscard]] nlohmann::json to_json() const {
        nlohmann::json j;
        j["total_cycles"] = stats_.total_cycles;
        j["total_tasks"] = stats_.total_tasks;
        j["throughput_tasks_per_sec"] = stats_.throughput_tasks_per_second;
        j["memory_utilization_percent"] = stats_.memory_utilization_percent;
        j["dma_bandwidth_utilization"] = stats_.dma_bandwidth_utilization;
        j["average_queue_depth"] = stats_.average_queue_depth;
        j["scheduler_efficiency"] = stats_.scheduler_efficiency;

        j["latency"]["min_ns"] = stats_.task_latency.min_ns;
        j["latency"]["max_ns"] = stats_.task_latency.max_ns;
        j["latency"]["mean_ns"] = stats_.task_latency.mean_ns;
        j["latency"]["p50_ns"] = stats_.task_latency.p50_ns;
        j["latency"]["p90_ns"] = stats_.task_latency.p90_ns;
        j["latency"]["p99_ns"] = stats_.task_latency.p99_ns;
        j["latency"]["stddev_ns"] = stats_.task_latency.stddev_ns;

        j["core_utilizations"] = stats_.core_utilizations;
        return j;
    }

    [[nodiscard]] std::string to_csv() const {
        std::string csv;
        csv += "metric,value\n";
        csv += "total_cycles," + std::to_string(stats_.total_cycles) + "\n";
        csv += "total_tasks," + std::to_string(stats_.total_tasks) + "\n";
        csv += "throughput," + std::to_string(stats_.throughput_tasks_per_second) + "\n";
        csv += "memory_util_pct," + std::to_string(stats_.memory_utilization_percent) + "\n";
        csv += "dma_bandwidth_util," + std::to_string(stats_.dma_bandwidth_utilization) + "\n";
        csv += "scheduler_efficiency," + std::to_string(stats_.scheduler_efficiency) + "\n";
        csv += "latency_mean_ns," + std::to_string(stats_.task_latency.mean_ns) + "\n";
        csv += "latency_p99_ns," + std::to_string(stats_.task_latency.p99_ns) + "\n";

        for (size_t i = 0; i < stats_.core_utilizations.size(); ++i) {
            csv += "core_" + std::to_string(i) + "_util," +
                   std::to_string(stats_.core_utilizations[i]) + "\n";
        }
        return csv;
    }

    bool export_json(const std::string& path) const {
        std::ofstream file(path);
        if (!file.is_open()) return false;
        file << to_json().dump(2);
        return file.good();
    }

    bool export_csv(const std::string& path) const {
        std::ofstream file(path);
        if (!file.is_open()) return false;
        file << to_csv();
        return file.good();
    }

    [[nodiscard]] const RuntimeStats& stats() const { return stats_; }

private:
    RuntimeStats stats_;
};

}  // namespace npu
