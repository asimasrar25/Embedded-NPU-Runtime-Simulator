#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <variant>

namespace npu {

using NodeId = uint32_t;
using TensorId = uint32_t;
using CoreId = uint32_t;
using TaskId = uint64_t;
using Cycle = uint64_t;
using Timestamp = std::chrono::steady_clock::time_point;
using Duration = std::chrono::nanoseconds;

enum class DataType : uint8_t {
    Float32,
    Float16,
    Int8,
    Int16,
    Int32,
    UInt8
};

enum class OpType : uint8_t {
    MatMul,
    Conv2D,
    ReLU,
    Add,
    BatchNorm,
    Pooling,
    Softmax,
    Reshape,
    Flatten
};

enum class MemoryRegion : uint8_t {
    SRAM,
    DRAM,
    Cache
};

enum class TaskState : uint8_t {
    Pending,
    Ready,
    Dispatched,
    Running,
    Completed,
    Failed,
    Cancelled
};

enum class SchedulerMode : uint8_t {
    EDF,
    FixedPriority,
    WeightedFairness,
    AdaptiveHybrid
};

struct Shape {
    std::vector<uint32_t> dims;

    [[nodiscard]] size_t element_count() const {
        size_t count = 1;
        for (auto d : dims) count *= d;
        return count;
    }

    [[nodiscard]] size_t rank() const { return dims.size(); }
};

[[nodiscard]] inline size_t datatype_size(DataType dt) {
    switch (dt) {
        case DataType::Float32: return 4;
        case DataType::Float16: return 2;
        case DataType::Int8:    return 1;
        case DataType::Int16:   return 2;
        case DataType::Int32:   return 4;
        case DataType::UInt8:   return 1;
    }
    return 0;
}

[[nodiscard]] inline std::string optype_to_string(OpType op) {
    switch (op) {
        case OpType::MatMul:    return "MatMul";
        case OpType::Conv2D:    return "Conv2D";
        case OpType::ReLU:      return "ReLU";
        case OpType::Add:       return "Add";
        case OpType::BatchNorm: return "BatchNorm";
        case OpType::Pooling:   return "Pooling";
        case OpType::Softmax:   return "Softmax";
        case OpType::Reshape:   return "Reshape";
        case OpType::Flatten:   return "Flatten";
    }
    return "Unknown";
}

[[nodiscard]] inline OpType string_to_optype(const std::string& s) {
    if (s == "MatMul")    return OpType::MatMul;
    if (s == "Conv2D")    return OpType::Conv2D;
    if (s == "ReLU")      return OpType::ReLU;
    if (s == "Add")       return OpType::Add;
    if (s == "BatchNorm") return OpType::BatchNorm;
    if (s == "Pooling")   return OpType::Pooling;
    if (s == "Softmax")   return OpType::Softmax;
    if (s == "Reshape")   return OpType::Reshape;
    if (s == "Flatten")   return OpType::Flatten;
    return OpType::ReLU;
}

[[nodiscard]] inline std::string scheduler_mode_to_string(SchedulerMode mode) {
    switch (mode) {
        case SchedulerMode::EDF:              return "edf";
        case SchedulerMode::FixedPriority:    return "fixed_priority";
        case SchedulerMode::WeightedFairness: return "weighted_fairness";
        case SchedulerMode::AdaptiveHybrid:   return "adaptive_hybrid";
    }
    return "unknown";
}

[[nodiscard]] inline SchedulerMode string_to_scheduler_mode(const std::string& s) {
    if (s == "edf")               return SchedulerMode::EDF;
    if (s == "fixed_priority")    return SchedulerMode::FixedPriority;
    if (s == "weighted_fairness") return SchedulerMode::WeightedFairness;
    if (s == "adaptive_hybrid")   return SchedulerMode::AdaptiveHybrid;
    return SchedulerMode::AdaptiveHybrid;
}

}  // namespace npu
