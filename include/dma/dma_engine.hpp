#pragma once

#include "core/types.hpp"
#include "core/config.hpp"
#include "core/error.hpp"
#include "utils/logger.hpp"
#include <queue>
#include <vector>
#include <functional>
#include <mutex>
#include <atomic>
#include <optional>

namespace npu {

enum class TransferState : uint8_t {
    Queued,
    InProgress,
    Completed,
    Failed,
    Cancelled
};

enum class TransferPriority : uint8_t {
    Low = 0,
    Normal = 1,
    High = 2,
    Critical = 3
};

struct TransferDescriptor {
    uint64_t id;
    MemoryRegion src_region;
    size_t src_offset;
    MemoryRegion dst_region;
    size_t dst_offset;
    size_t size;
    TransferPriority priority = TransferPriority::Normal;
    TransferState state = TransferState::Queued;
    uint64_t submit_cycle = 0;
    uint64_t start_cycle = 0;
    uint64_t complete_cycle = 0;
    std::function<void(const TransferDescriptor&)> completion_callback;
    bool blocking = false;
};

class InterruptController {
public:
    using Handler = std::function<void(uint64_t transfer_id)>;

    void register_handler(Handler handler) {
        std::lock_guard lock(mutex_);
        handlers_.push_back(std::move(handler));
    }

    void fire(uint64_t transfer_id) {
        std::lock_guard lock(mutex_);
        for (auto& h : handlers_) {
            h(transfer_id);
        }
        ++interrupt_count_;
    }

    [[nodiscard]] uint64_t interrupt_count() const { return interrupt_count_; }

private:
    std::vector<Handler> handlers_;
    std::mutex mutex_;
    uint64_t interrupt_count_ = 0;
};

class DMAEngine {
public:
    explicit DMAEngine(const RuntimeConfig& config)
        : bandwidth_bytes_per_cycle_(config.dma_bandwidth_bytes_per_cycle),
          base_latency_cycles_(config.dma_latency_cycles),
          max_queue_depth_(config.dma_queue_depth) {}

    uint64_t submit_transfer(TransferDescriptor desc) {
        std::lock_guard lock(mutex_);
        if (queue_.size() >= max_queue_depth_) {
            NPU_LOG_WARN("DMA queue full, rejecting transfer");
            throw DMAError("DMA queue saturated");
        }

        desc.id = next_id_++;
        desc.state = TransferState::Queued;
        desc.submit_cycle = current_cycle_;
        queue_.push(desc);
        ++total_submitted_;

        NPU_LOG_DEBUG("DMA transfer {} queued: {} bytes from {}:{} to {}:{}",
                     desc.id, desc.size,
                     static_cast<int>(desc.src_region), desc.src_offset,
                     static_cast<int>(desc.dst_region), desc.dst_offset);
        return desc.id;
    }

    void tick(uint64_t cycles = 1) {
        std::lock_guard lock(mutex_);
        current_cycle_ += cycles;

        if (active_transfer_.has_value()) {
            auto& t = active_transfer_.value();
            if (current_cycle_ >= t.complete_cycle) {
                t.state = TransferState::Completed;
                completed_transfers_.push_back(t);
                total_bytes_transferred_ += t.size;
                ++total_completed_;

                if (t.completion_callback) {
                    t.completion_callback(t);
                }
                interrupt_controller_.fire(t.id);

                active_transfer_.reset();
            }
        }

        if (!active_transfer_.has_value() && !queue_.empty()) {
            start_next_transfer();
        }
    }

    bool cancel_transfer(uint64_t transfer_id) {
        std::lock_guard lock(mutex_);
        if (active_transfer_.has_value() && active_transfer_->id == transfer_id) {
            active_transfer_->state = TransferState::Cancelled;
            completed_transfers_.push_back(active_transfer_.value());
            active_transfer_.reset();
            ++total_cancelled_;
            return true;
        }
        return false;
    }

    [[nodiscard]] bool is_idle() const {
        std::lock_guard lock(mutex_);
        return !active_transfer_.has_value() && queue_.empty();
    }

    [[nodiscard]] size_t queue_depth() const {
        std::lock_guard lock(mutex_);
        return queue_.size();
    }

    [[nodiscard]] uint64_t total_bytes_transferred() const { return total_bytes_transferred_; }
    [[nodiscard]] uint64_t total_submitted() const { return total_submitted_; }
    [[nodiscard]] uint64_t total_completed() const { return total_completed_; }
    [[nodiscard]] uint64_t total_cancelled() const { return total_cancelled_; }
    [[nodiscard]] uint64_t current_cycle() const { return current_cycle_; }

    [[nodiscard]] double bandwidth_utilization() const {
        if (current_cycle_ == 0) return 0.0;
        double max_throughput = static_cast<double>(current_cycle_ * bandwidth_bytes_per_cycle_);
        return static_cast<double>(total_bytes_transferred_) / max_throughput;
    }

    InterruptController& interrupt_controller() { return interrupt_controller_; }
    [[nodiscard]] const std::vector<TransferDescriptor>& completed_transfers() const { return completed_transfers_; }

    void reset() {
        std::lock_guard lock(mutex_);
        while (!queue_.empty()) queue_.pop();
        active_transfer_.reset();
        completed_transfers_.clear();
        current_cycle_ = 0;
        total_bytes_transferred_ = 0;
        total_submitted_ = 0;
        total_completed_ = 0;
        total_cancelled_ = 0;
    }

private:
    void start_next_transfer() {
        auto desc = queue_.top();
        queue_.pop();
        desc.state = TransferState::InProgress;
        desc.start_cycle = current_cycle_;

        uint64_t transfer_cycles = base_latency_cycles_ +
            (desc.size / bandwidth_bytes_per_cycle_);

        if (desc.src_region != desc.dst_region) {
            transfer_cycles += base_latency_cycles_;
        }

        desc.complete_cycle = current_cycle_ + transfer_cycles;
        active_transfer_ = desc;

        NPU_LOG_DEBUG("DMA transfer {} started, will complete at cycle {}",
                     desc.id, desc.complete_cycle);
    }

    struct PriorityCompare {
        bool operator()(const TransferDescriptor& a, const TransferDescriptor& b) const {
            return static_cast<uint8_t>(a.priority) < static_cast<uint8_t>(b.priority);
        }
    };

    size_t bandwidth_bytes_per_cycle_;
    uint32_t base_latency_cycles_;
    size_t max_queue_depth_;
    uint64_t current_cycle_ = 0;
    uint64_t next_id_ = 1;
    uint64_t total_bytes_transferred_ = 0;
    uint64_t total_submitted_ = 0;
    uint64_t total_completed_ = 0;
    uint64_t total_cancelled_ = 0;

    std::priority_queue<TransferDescriptor, std::vector<TransferDescriptor>, PriorityCompare> queue_;
    std::optional<TransferDescriptor> active_transfer_;
    std::vector<TransferDescriptor> completed_transfers_;
    InterruptController interrupt_controller_;
    mutable std::mutex mutex_;
};

}  // namespace npu
