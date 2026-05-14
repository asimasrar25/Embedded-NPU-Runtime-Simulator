#pragma once

#include "core/types.hpp"
#include <memory>
#include <vector>
#include <string>
#include <cstring>

namespace npu {

class Tensor {
public:
    Tensor(TensorId id, std::string name, Shape shape, DataType dtype)
        : id_(id), name_(std::move(name)), shape_(std::move(shape)), dtype_(dtype) {
        data_.resize(byte_size(), 0);
    }

    Tensor(TensorId id, std::string name, Shape shape, DataType dtype, MemoryRegion region)
        : id_(id), name_(std::move(name)), shape_(std::move(shape)), dtype_(dtype), region_(region) {
        data_.resize(byte_size(), 0);
    }

    [[nodiscard]] TensorId id() const { return id_; }
    [[nodiscard]] const std::string& name() const { return name_; }
    [[nodiscard]] const Shape& shape() const { return shape_; }
    [[nodiscard]] DataType dtype() const { return dtype_; }
    [[nodiscard]] MemoryRegion region() const { return region_; }
    [[nodiscard]] size_t element_count() const { return shape_.element_count(); }
    [[nodiscard]] size_t byte_size() const { return element_count() * datatype_size(dtype_); }
    [[nodiscard]] const uint8_t* data() const { return data_.data(); }
    [[nodiscard]] uint8_t* mutable_data() { return data_.data(); }
    [[nodiscard]] bool is_allocated() const { return !data_.empty(); }

    void set_region(MemoryRegion region) { region_ = region; }
    void set_offset(size_t offset) { memory_offset_ = offset; }
    [[nodiscard]] size_t memory_offset() const { return memory_offset_; }

    void fill_zero() { std::memset(data_.data(), 0, data_.size()); }

    template<typename T>
    void fill(T value) {
        auto* ptr = reinterpret_cast<T*>(data_.data());
        size_t count = data_.size() / sizeof(T);
        for (size_t i = 0; i < count; ++i) {
            ptr[i] = value;
        }
    }

private:
    TensorId id_;
    std::string name_;
    Shape shape_;
    DataType dtype_;
    MemoryRegion region_ = MemoryRegion::DRAM;
    size_t memory_offset_ = 0;
    std::vector<uint8_t> data_;
};

using TensorPtr = std::shared_ptr<Tensor>;

}  // namespace npu
