#pragma once

#include "core/types.hpp"
#include <string>

namespace npu {

struct RuntimeConfig {
    uint32_t num_cores = 4;
    uint64_t clock_frequency_mhz = 1000;
    size_t sram_size_bytes = 2 * 1024 * 1024;
    size_t dram_size_bytes = 512 * 1024 * 1024;
    size_t cache_size_bytes = 256 * 1024;
    size_t dma_bandwidth_bytes_per_cycle = 32;
    uint32_t dma_latency_cycles = 10;
    uint32_t dma_queue_depth = 64;
    SchedulerMode scheduler_mode = SchedulerMode::AdaptiveHybrid;
    bool profiling_enabled = true;
    std::string telemetry_export_path = "telemetry.json";
    std::string profile_export_path = "profile.json";
    size_t memory_alignment = 64;
};

}  // namespace npu
