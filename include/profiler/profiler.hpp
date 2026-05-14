#pragma once

#include "core/types.hpp"
#include <nlohmann/json.hpp>
#include <vector>
#include <string>
#include <mutex>
#include <chrono>
#include <fstream>

namespace npu {

enum class TraceEventType : uint8_t {
    TaskDispatch,
    TaskStart,
    TaskComplete,
    DMAStart,
    DMAComplete,
    MemoryAlloc,
    MemoryFree,
    CoreStall,
    SchedulerDecision
};

struct TraceEvent {
    std::string name;
    TraceEventType type;
    uint64_t timestamp_cycle;
    uint64_t duration_cycles = 0;
    uint32_t core_id = 0;
    uint64_t task_id = 0;
    std::string category;
    nlohmann::json args;
};

class Profiler {
public:
    Profiler() = default;
    explicit Profiler(bool enabled) : enabled_(enabled) {}

    void set_enabled(bool enabled) { enabled_ = enabled; }
    [[nodiscard]] bool enabled() const { return enabled_; }

    void record_event(TraceEvent event) {
        if (!enabled_) return;
        std::lock_guard lock(mutex_);
        events_.push_back(std::move(event));
    }

    void record_task_dispatch(TaskId task_id, CoreId core_id, uint64_t cycle, const std::string& name) {
        record_event({
            .name = name,
            .type = TraceEventType::TaskDispatch,
            .timestamp_cycle = cycle,
            .duration_cycles = 0,
            .core_id = core_id,
            .task_id = task_id,
            .category = "scheduler",
            .args = {{"task_id", task_id}, {"core_id", core_id}}
        });
    }

    void record_task_start(TaskId task_id, CoreId core_id, uint64_t cycle, const std::string& name) {
        record_event({
            .name = name,
            .type = TraceEventType::TaskStart,
            .timestamp_cycle = cycle,
            .duration_cycles = 0,
            .core_id = core_id,
            .task_id = task_id,
            .category = "execution",
            .args = {{"task_id", task_id}}
        });
    }

    void record_task_complete(TaskId task_id, CoreId core_id, uint64_t start, uint64_t end,
                             const std::string& name) {
        record_event({
            .name = name,
            .type = TraceEventType::TaskComplete,
            .timestamp_cycle = start,
            .duration_cycles = end - start,
            .core_id = core_id,
            .task_id = task_id,
            .category = "execution",
            .args = {{"task_id", task_id}, {"duration", end - start}}
        });
    }

    void record_dma_transfer(uint64_t transfer_id, uint64_t start, uint64_t end, size_t bytes) {
        record_event({
            .name = "DMA_Transfer_" + std::to_string(transfer_id),
            .type = TraceEventType::DMAStart,
            .timestamp_cycle = start,
            .duration_cycles = end - start,
            .core_id = 0,
            .task_id = transfer_id,
            .category = "dma",
            .args = {{"bytes", bytes}, {"duration", end - start}}
        });
    }

    void record_memory_alloc(TensorId tensor_id, size_t size, MemoryRegion region, uint64_t cycle) {
        record_event({
            .name = "MemAlloc_" + std::to_string(tensor_id),
            .type = TraceEventType::MemoryAlloc,
            .timestamp_cycle = cycle,
            .duration_cycles = 0,
            .core_id = 0,
            .task_id = tensor_id,
            .category = "memory",
            .args = {{"size", size}, {"region", static_cast<int>(region)}}
        });
    }

    void record_stall(CoreId core_id, uint64_t cycle, uint64_t duration) {
        record_event({
            .name = "Stall_Core_" + std::to_string(core_id),
            .type = TraceEventType::CoreStall,
            .timestamp_cycle = cycle,
            .duration_cycles = duration,
            .core_id = core_id,
            .task_id = 0,
            .category = "stall",
            .args = {{"core_id", core_id}, {"duration", duration}}
        });
    }

    [[nodiscard]] nlohmann::json export_chrome_trace() const {
        std::lock_guard lock(mutex_);
        nlohmann::json trace;
        trace["traceEvents"] = nlohmann::json::array();

        for (const auto& event : events_) {
            nlohmann::json te;
            te["name"] = event.name;
            te["cat"] = event.category;
            te["pid"] = 1;
            te["tid"] = event.core_id;
            te["ts"] = event.timestamp_cycle;
            te["args"] = event.args;

            if (event.duration_cycles > 0) {
                te["ph"] = "X";
                te["dur"] = event.duration_cycles;
            } else {
                te["ph"] = "i";
                te["s"] = "t";
            }

            trace["traceEvents"].push_back(te);
        }

        return trace;
    }

    bool export_to_file(const std::string& path) const {
        auto trace = export_chrome_trace();
        std::ofstream file(path);
        if (!file.is_open()) return false;
        file << trace.dump(2);
        return file.good();
    }

    [[nodiscard]] size_t event_count() const {
        std::lock_guard lock(mutex_);
        return events_.size();
    }

    void clear() {
        std::lock_guard lock(mutex_);
        events_.clear();
    }

private:
    bool enabled_ = true;
    std::vector<TraceEvent> events_;
    mutable std::mutex mutex_;
};

}  // namespace npu
