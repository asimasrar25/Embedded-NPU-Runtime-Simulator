#pragma once

#include "scheduler/task.hpp"
#include "core/types.hpp"
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <numeric>

namespace npu {

struct CoreLoad {
    CoreId id;
    uint64_t pending_cycles = 0;
    uint32_t queued_tasks = 0;
    double utilization = 0.0;
};

class LoadBalancer {
public:
    explicit LoadBalancer(uint32_t num_cores) {
        for (uint32_t i = 0; i < num_cores; ++i) {
            core_loads_.push_back(CoreLoad{.id = i});
        }
    }

    [[nodiscard]] CoreId select_core(const TaskPtr& /*task*/) {
        auto it = std::min_element(core_loads_.begin(), core_loads_.end(),
            [](const CoreLoad& a, const CoreLoad& b) {
                if (a.pending_cycles != b.pending_cycles)
                    return a.pending_cycles < b.pending_cycles;
                return a.queued_tasks < b.queued_tasks;
            });
        return it->id;
    }

    void record_dispatch(CoreId core, uint64_t estimated_cycles) {
        if (core < core_loads_.size()) {
            core_loads_[core].pending_cycles += estimated_cycles;
            core_loads_[core].queued_tasks++;
        }
    }

    void record_completion(CoreId core, uint64_t actual_cycles) {
        if (core < core_loads_.size()) {
            auto& load = core_loads_[core];
            load.pending_cycles = load.pending_cycles > actual_cycles ?
                                  load.pending_cycles - actual_cycles : 0;
            if (load.queued_tasks > 0) load.queued_tasks--;
        }
    }

    void update_utilization(CoreId core, double util) {
        if (core < core_loads_.size()) {
            core_loads_[core].utilization = util;
        }
    }

    [[nodiscard]] double average_utilization() const {
        if (core_loads_.empty()) return 0.0;
        double sum = 0.0;
        for (const auto& c : core_loads_) sum += c.utilization;
        return sum / static_cast<double>(core_loads_.size());
    }

    [[nodiscard]] double load_imbalance() const {
        if (core_loads_.size() < 2) return 0.0;
        auto [min_it, max_it] = std::minmax_element(core_loads_.begin(), core_loads_.end(),
            [](const CoreLoad& a, const CoreLoad& b) {
                return a.pending_cycles < b.pending_cycles;
            });
        if (max_it->pending_cycles == 0) return 0.0;
        return static_cast<double>(max_it->pending_cycles - min_it->pending_cycles) /
               static_cast<double>(max_it->pending_cycles);
    }

    [[nodiscard]] const std::vector<CoreLoad>& core_loads() const { return core_loads_; }

    void reset() {
        for (auto& c : core_loads_) {
            c.pending_cycles = 0;
            c.queued_tasks = 0;
            c.utilization = 0.0;
        }
    }

private:
    std::vector<CoreLoad> core_loads_;
};

}  // namespace npu
