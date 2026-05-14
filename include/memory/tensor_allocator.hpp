#pragma once

#include "core/types.hpp"
#include "core/tensor.hpp"
#include "core/config.hpp"
#include "memory/memory_arena.hpp"
#include "utils/logger.hpp"
#include <unordered_map>
#include <memory>
#include <mutex>

namespace npu {

struct TensorPlacement {
    TensorId tensor_id;
    MemoryRegion region;
    size_t offset;
    size_t size;
};

class TensorAllocator {
public:
    explicit TensorAllocator(const RuntimeConfig& config)
        : sram_(MemoryRegion::SRAM, config.sram_size_bytes, config.memory_alignment),
          dram_(MemoryRegion::DRAM, config.dram_size_bytes, config.memory_alignment),
          cache_(MemoryRegion::Cache, config.cache_size_bytes, config.memory_alignment) {}

    [[nodiscard]] bool allocate_tensor(TensorPtr tensor, MemoryRegion preferred_region = MemoryRegion::SRAM) {
        std::lock_guard lock(mutex_);
        size_t size = tensor->byte_size();

        auto try_alloc = [&](MemoryArena& arena) -> bool {
            auto result = arena.allocate(size, tensor->id());
            if (result) {
                tensor->set_region(arena.region());
                tensor->set_offset(result->offset);
                placements_[tensor->id()] = TensorPlacement{
                    tensor->id(), arena.region(), result->offset, result->size
                };
                NPU_LOG_DEBUG("Allocated tensor {} ({} bytes) in {} at offset {}",
                             tensor->name(), size,
                             static_cast<int>(arena.region()), result->offset);
                return true;
            }
            return false;
        };

        switch (preferred_region) {
            case MemoryRegion::SRAM:
                if (try_alloc(sram_)) return true;
                if (try_alloc(dram_)) return true;
                break;
            case MemoryRegion::DRAM:
                if (try_alloc(dram_)) return true;
                break;
            case MemoryRegion::Cache:
                if (try_alloc(cache_)) return true;
                if (try_alloc(sram_)) return true;
                if (try_alloc(dram_)) return true;
                break;
        }

        NPU_LOG_ERROR("Failed to allocate tensor {} ({} bytes)", tensor->name(), size);
        return false;
    }

    bool deallocate_tensor(TensorId id) {
        std::lock_guard lock(mutex_);
        auto it = placements_.find(id);
        if (it == placements_.end()) return false;

        auto& placement = it->second;
        bool success = false;
        switch (placement.region) {
            case MemoryRegion::SRAM:  success = sram_.deallocate(placement.offset); break;
            case MemoryRegion::DRAM:  success = dram_.deallocate(placement.offset); break;
            case MemoryRegion::Cache: success = cache_.deallocate(placement.offset); break;
        }

        if (success) {
            placements_.erase(it);
        }
        return success;
    }

    [[nodiscard]] std::optional<TensorPlacement> get_placement(TensorId id) const {
        auto it = placements_.find(id);
        if (it != placements_.end()) return it->second;
        return std::nullopt;
    }

    [[nodiscard]] const MemoryArena& sram() const { return sram_; }
    [[nodiscard]] const MemoryArena& dram() const { return dram_; }
    [[nodiscard]] const MemoryArena& cache() const { return cache_; }

    void set_cycle(uint64_t cycle) {
        sram_.set_current_cycle(cycle);
        dram_.set_current_cycle(cycle);
        cache_.set_current_cycle(cycle);
    }

    void reset() {
        std::lock_guard lock(mutex_);
        sram_.reset();
        dram_.reset();
        cache_.reset();
        placements_.clear();
    }

private:
    MemoryArena sram_;
    MemoryArena dram_;
    MemoryArena cache_;
    std::unordered_map<TensorId, TensorPlacement> placements_;
    std::mutex mutex_;
};

}  // namespace npu
