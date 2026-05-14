#pragma once

#include "core/types.hpp"
#include <atomic>

namespace npu {

class SimulationClock {
public:
    explicit SimulationClock(uint64_t frequency_mhz = 1000)
        : frequency_mhz_(frequency_mhz) {}

    void advance(Cycle cycles = 1) { current_cycle_ += cycles; }
    void reset() { current_cycle_ = 0; }

    [[nodiscard]] Cycle current() const { return current_cycle_.load(); }
    [[nodiscard]] uint64_t frequency_mhz() const { return frequency_mhz_; }

    [[nodiscard]] Duration cycles_to_duration(Cycle cycles) const {
        uint64_t ns = (cycles * 1000) / frequency_mhz_;
        return Duration(ns);
    }

    [[nodiscard]] Cycle duration_to_cycles(Duration dur) const {
        auto ns = static_cast<uint64_t>(dur.count());
        return (ns * frequency_mhz_) / 1000;
    }

private:
    std::atomic<Cycle> current_cycle_{0};
    uint64_t frequency_mhz_;
};

}  // namespace npu
