#pragma once

#include "memory/memory_arena.hpp"
#include "memory/tensor_allocator.hpp"
#include <nlohmann/json.hpp>
#include <vector>

namespace npu {

struct MemorySnapshot {
    uint64_t cycle;
    size_t sram_used;
    size_t dram_used;
    size_t cache_used;
    size_t sram_peak;
    size_t dram_peak;
    size_t cache_peak;
    double sram_fragmentation;
    double dram_fragmentation;
};

class MemoryProfiler {
public:
    void capture(const TensorAllocator& allocator, uint64_t cycle) {
        MemorySnapshot snap{
            .cycle = cycle,
            .sram_used = allocator.sram().used_bytes(),
            .dram_used = allocator.dram().used_bytes(),
            .cache_used = allocator.cache().used_bytes(),
            .sram_peak = allocator.sram().peak_bytes(),
            .dram_peak = allocator.dram().peak_bytes(),
            .cache_peak = allocator.cache().peak_bytes(),
            .sram_fragmentation = allocator.sram().fragmentation_ratio(),
            .dram_fragmentation = allocator.dram().fragmentation_ratio()
        };
        snapshots_.push_back(snap);
    }

    [[nodiscard]] nlohmann::json to_json() const {
        nlohmann::json j = nlohmann::json::array();
        for (const auto& s : snapshots_) {
            j.push_back({
                {"cycle", s.cycle},
                {"sram_used", s.sram_used},
                {"dram_used", s.dram_used},
                {"cache_used", s.cache_used},
                {"sram_peak", s.sram_peak},
                {"dram_peak", s.dram_peak},
                {"cache_peak", s.cache_peak},
                {"sram_fragmentation", s.sram_fragmentation},
                {"dram_fragmentation", s.dram_fragmentation}
            });
        }
        return j;
    }

    [[nodiscard]] const std::vector<MemorySnapshot>& snapshots() const { return snapshots_; }
    void clear() { snapshots_.clear(); }

private:
    std::vector<MemorySnapshot> snapshots_;
};

}  // namespace npu
