#pragma once

#include "core/types.hpp"
#include "core/tensor.hpp"
#include <vector>
#include <string>
#include <unordered_map>

namespace npu {

struct NodeAttributes {
    std::unordered_map<std::string, std::string> string_attrs;
    std::unordered_map<std::string, int64_t> int_attrs;
    std::unordered_map<std::string, double> float_attrs;
    std::unordered_map<std::string, std::vector<int64_t>> int_array_attrs;
};

class Node {
public:
    Node(NodeId id, OpType op, std::string name = "")
        : id_(id), op_(op), name_(name.empty() ? optype_to_string(op) + "_" + std::to_string(id) : std::move(name)) {}

    [[nodiscard]] NodeId id() const { return id_; }
    [[nodiscard]] OpType op() const { return op_; }
    [[nodiscard]] const std::string& name() const { return name_; }

    void add_input(NodeId input_id) { inputs_.push_back(input_id); }
    void add_output(NodeId output_id) { outputs_.push_back(output_id); }
    void set_input_tensors(std::vector<TensorPtr> tensors) { input_tensors_ = std::move(tensors); }
    void set_output_tensors(std::vector<TensorPtr> tensors) { output_tensors_ = std::move(tensors); }

    [[nodiscard]] const std::vector<NodeId>& inputs() const { return inputs_; }
    [[nodiscard]] const std::vector<NodeId>& outputs() const { return outputs_; }
    [[nodiscard]] const std::vector<TensorPtr>& input_tensors() const { return input_tensors_; }
    [[nodiscard]] const std::vector<TensorPtr>& output_tensors() const { return output_tensors_; }

    [[nodiscard]] NodeAttributes& attributes() { return attrs_; }
    [[nodiscard]] const NodeAttributes& attributes() const { return attrs_; }

    [[nodiscard]] uint64_t compute_cost_estimate() const {
        switch (op_) {
            case OpType::MatMul:    return 1000;
            case OpType::Conv2D:    return 2000;
            case OpType::ReLU:      return 50;
            case OpType::Add:       return 50;
            case OpType::BatchNorm: return 200;
            case OpType::Pooling:   return 300;
            case OpType::Softmax:   return 150;
            case OpType::Reshape:   return 10;
            case OpType::Flatten:   return 10;
        }
        return 100;
    }

    [[nodiscard]] size_t memory_requirement_estimate() const {
        size_t total = 0;
        for (const auto& t : input_tensors_) total += t->byte_size();
        for (const auto& t : output_tensors_) total += t->byte_size();
        return total;
    }

private:
    NodeId id_;
    OpType op_;
    std::string name_;
    std::vector<NodeId> inputs_;
    std::vector<NodeId> outputs_;
    std::vector<TensorPtr> input_tensors_;
    std::vector<TensorPtr> output_tensors_;
    NodeAttributes attrs_;
};

using NodePtr = std::shared_ptr<Node>;

}  // namespace npu
