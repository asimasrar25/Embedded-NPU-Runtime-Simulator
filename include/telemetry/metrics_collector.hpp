#pragma once

#include "core/types.hpp"
#include <nlohmann/json.hpp>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <string>
#include <mutex>

namespace npu {

struct LatencyStats {
    double min_ns = 0;
    double max_ns = 0;
    double mean_ns = 0;
    double p50_ns = 0;
    double p90_ns = 0;
    double p99_ns = 0;
    double stddev_ns = 0;
};

struct RuntimeStats {
    LatencyStats task_latency;
    double throughput_tasks_per_second = 0.0;
    double memory_utilization_percent = 0.0;
    double dma_bandwidth_utilization = 0.0;
    std::vector<double> core_utilizations;
    double average_queue_depth = 0.0;
    double scheduler_efficiency = 0.0;
    uint64_t total_cycles = 0;
    uint64_t total_tasks = 0;
};

class MetricsCollector {
public:
    void record_task_latency(double latency_ns) {
        std::lock_guard lock(mutex_);
        task_latencies_.push_back(latency_ns);
    }

    void record_queue_depth(double depth) {
        std::lock_guard lock(mutex_);
        queue_depths_.push_back(depth);
    }

    void record_throughput_sample(double tasks_per_second) {
        std::lock_guard lock(mutex_);
        throughput_samples_.push_back(tasks_per_second);
    }

    [[nodiscard]] LatencyStats compute_latency_stats() const {
        std::lock_guard lock(mutex_);
        if (task_latencies_.empty()) return {};

        auto sorted = task_latencies_;
        std::sort(sorted.begin(), sorted.end());

        LatencyStats stats;
        stats.min_ns = sorted.front();
        stats.max_ns = sorted.back();
        stats.mean_ns = std::accumulate(sorted.begin(), sorted.end(), 0.0) /
                        static_cast<double>(sorted.size());
        stats.p50_ns = percentile(sorted, 0.50);
        stats.p90_ns = percentile(sorted, 0.90);
        stats.p99_ns = percentile(sorted, 0.99);

        double variance = 0.0;
        for (double v : sorted) {
            double diff = v - stats.mean_ns;
            variance += diff * diff;
        }
        variance /= static_cast<double>(sorted.size());
        stats.stddev_ns = std::sqrt(variance);

        return stats;
    }

    [[nodiscard]] double average_queue_depth() const {
        std::lock_guard lock(mutex_);
        if (queue_depths_.empty()) return 0.0;
        return std::accumulate(queue_depths_.begin(), queue_depths_.end(), 0.0) /
               static_cast<double>(queue_depths_.size());
    }

    [[nodiscard]] double average_throughput() const {
        std::lock_guard lock(mutex_);
        if (throughput_samples_.empty()) return 0.0;
        return std::accumulate(throughput_samples_.begin(), throughput_samples_.end(), 0.0) /
               static_cast<double>(throughput_samples_.size());
    }

    void clear() {
        std::lock_guard lock(mutex_);
        task_latencies_.clear();
        queue_depths_.clear();
        throughput_samples_.clear();
    }

private:
    static double percentile(const std::vector<double>& sorted, double p) {
        if (sorted.empty()) return 0.0;
        double idx = p * static_cast<double>(sorted.size() - 1);
        auto lower = static_cast<size_t>(std::floor(idx));
        auto upper = static_cast<size_t>(std::ceil(idx));
        if (lower == upper) return sorted[lower];
        double frac = idx - static_cast<double>(lower);
        return sorted[lower] * (1.0 - frac) + sorted[upper] * frac;
    }

    std::vector<double> task_latencies_;
    std::vector<double> queue_depths_;
    std::vector<double> throughput_samples_;
    mutable std::mutex mutex_;
};

}  // namespace npu
