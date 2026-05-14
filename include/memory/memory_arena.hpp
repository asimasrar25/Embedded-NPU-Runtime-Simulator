#pragma once

#include "core/types.hpp"
#include "core/error.hpp"
#include <vector>
#include <map>
#include <mutex>
#include <optional>

namespace npu {

enum class AllocationPolicy : uint8_t {
    FirstFit,
    BestFit,
    LifetimeAwareReuse
};

struct AllocationRecord {
    size_t offset;
    size_t size;
    size_t alignment;
    TensorId tensor_id;
    bool in_use;
    uint64_t alloc_cycle;
    uint64_t free_cycle;
};

class MemoryArena {
public:
    MemoryArena(MemoryRegion region, size_t total_size, size_t alignment = 64)
        : region_(region), total_size_(total_size), alignment_(alignment) {
        free_blocks_.emplace(0, total_size);
    }

    struct Allocation {
        size_t offset;
        size_t size;
    };

    [[nodiscard]] std::optional<Allocation> allocate(size_t size, TensorId tensor_id,
                                                      AllocationPolicy policy = AllocationPolicy::BestFit) {
        std::lock_guard lock(mutex_);
        size_t aligned_size = align_up(size);

        std::optional<std::map<size_t, size_t>::iterator> chosen;

        switch (policy) {
            case AllocationPolicy::FirstFit:
                chosen = find_first_fit(aligned_size);
                break;
            case AllocationPolicy::BestFit:
                chosen = find_best_fit(aligned_size);
                break;
            case AllocationPolicy::LifetimeAwareReuse:
                chosen = find_reuse_fit(aligned_size, tensor_id);
                break;
        }

        if (!chosen.has_value()) {
            return std::nullopt;
        }

        auto it = chosen.value();
        size_t block_offset = it->first;
        size_t block_size = it->second;
        free_blocks_.erase(it);

        if (block_size > aligned_size) {
            free_blocks_.emplace(block_offset + aligned_size, block_size - aligned_size);
        }

        AllocationRecord record{
            .offset = block_offset,
            .size = aligned_size,
            .alignment = alignment_,
            .tensor_id = tensor_id,
            .in_use = true,
            .alloc_cycle = current_cycle_,
            .free_cycle = 0
        };
        allocations_[block_offset] = record;
        used_bytes_ += aligned_size;
        peak_bytes_ = std::max(peak_bytes_, used_bytes_);
        ++allocation_count_;

        return Allocation{block_offset, aligned_size};
    }

    bool deallocate(size_t offset) {
        std::lock_guard lock(mutex_);
        auto it = allocations_.find(offset);
        if (it == allocations_.end() || !it->second.in_use) {
            return false;
        }

        it->second.in_use = false;
        it->second.free_cycle = current_cycle_;
        size_t size = it->second.size;
        used_bytes_ -= size;

        free_blocks_.emplace(offset, size);
        coalesce_free_blocks(offset);
        ++deallocation_count_;
        return true;
    }

    void set_current_cycle(uint64_t cycle) { current_cycle_ = cycle; }

    [[nodiscard]] MemoryRegion region() const { return region_; }
    [[nodiscard]] size_t total_size() const { return total_size_; }
    [[nodiscard]] size_t used_bytes() const { return used_bytes_; }
    [[nodiscard]] size_t free_bytes() const { return total_size_ - used_bytes_; }
    [[nodiscard]] size_t peak_bytes() const { return peak_bytes_; }
    [[nodiscard]] size_t allocation_count() const { return allocation_count_; }
    [[nodiscard]] size_t deallocation_count() const { return deallocation_count_; }
    [[nodiscard]] size_t fragment_count() const { return free_blocks_.size(); }

    [[nodiscard]] double fragmentation_ratio() const {
        if (free_blocks_.empty()) return 0.0;
        size_t largest_free = 0;
        for (const auto& [_, size] : free_blocks_) {
            largest_free = std::max(largest_free, size);
        }
        size_t total_free = total_size_ - used_bytes_;
        if (total_free == 0) return 0.0;
        return 1.0 - (static_cast<double>(largest_free) / static_cast<double>(total_free));
    }

    [[nodiscard]] const std::map<size_t, AllocationRecord>& allocations() const {
        return allocations_;
    }

    void reset() {
        std::lock_guard lock(mutex_);
        free_blocks_.clear();
        allocations_.clear();
        free_blocks_.emplace(0, total_size_);
        used_bytes_ = 0;
        peak_bytes_ = 0;
        allocation_count_ = 0;
        deallocation_count_ = 0;
    }

private:
    [[nodiscard]] size_t align_up(size_t size) const {
        return (size + alignment_ - 1) & ~(alignment_ - 1);
    }

    std::optional<std::map<size_t, size_t>::iterator> find_first_fit(size_t size) {
        for (auto it = free_blocks_.begin(); it != free_blocks_.end(); ++it) {
            if (it->second >= size) return it;
        }
        return std::nullopt;
    }

    std::optional<std::map<size_t, size_t>::iterator> find_best_fit(size_t size) {
        std::optional<std::map<size_t, size_t>::iterator> best;
        size_t best_diff = SIZE_MAX;
        for (auto it = free_blocks_.begin(); it != free_blocks_.end(); ++it) {
            if (it->second >= size) {
                size_t diff = it->second - size;
                if (diff < best_diff) {
                    best_diff = diff;
                    best = it;
                }
            }
        }
        return best;
    }

    std::optional<std::map<size_t, size_t>::iterator> find_reuse_fit(size_t size, TensorId tensor_id) {
        for (const auto& [offset, record] : allocations_) {
            if (!record.in_use && record.tensor_id == tensor_id && record.size >= size) {
                auto it = free_blocks_.find(offset);
                if (it != free_blocks_.end()) return it;
            }
        }
        return find_best_fit(size);
    }

    void coalesce_free_blocks(size_t offset) {
        auto it = free_blocks_.find(offset);
        if (it == free_blocks_.end()) return;

        auto next = std::next(it);
        if (next != free_blocks_.end() && it->first + it->second == next->first) {
            it->second += next->second;
            free_blocks_.erase(next);
        }

        if (it != free_blocks_.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second == it->first) {
                prev->second += it->second;
                free_blocks_.erase(it);
            }
        }
    }

    MemoryRegion region_;
    size_t total_size_;
    size_t alignment_;
    size_t used_bytes_ = 0;
    size_t peak_bytes_ = 0;
    size_t allocation_count_ = 0;
    size_t deallocation_count_ = 0;
    uint64_t current_cycle_ = 0;
    std::map<size_t, size_t> free_blocks_;
    std::map<size_t, AllocationRecord> allocations_;
    std::mutex mutex_;
};

}  // namespace npu
