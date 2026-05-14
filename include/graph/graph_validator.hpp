#pragma once

#include "graph/graph.hpp"
#include <vector>
#include <string>

namespace npu {

struct ValidationResult {
    bool valid = true;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;

    void add_error(std::string msg) {
        valid = false;
        errors.push_back(std::move(msg));
    }

    void add_warning(std::string msg) {
        warnings.push_back(std::move(msg));
    }
};

class GraphValidator {
public:
    [[nodiscard]] ValidationResult validate(const Graph& graph) const {
        ValidationResult result;

        if (graph.node_count() == 0) {
            result.add_error("Graph has no nodes");
            return result;
        }

        check_connectivity(graph, result);
        check_cycles(graph, result);
        check_dangling_edges(graph, result);
        check_node_io_consistency(graph, result);

        return result;
    }

private:
    void check_connectivity(const Graph& graph, ValidationResult& result) const {
        auto sources = graph.source_nodes();
        if (sources.empty()) {
            result.add_error("Graph has no source nodes (possible cycle)");
        }
        auto sinks = graph.sink_nodes();
        if (sinks.empty()) {
            result.add_error("Graph has no sink nodes (possible cycle)");
        }
    }

    void check_cycles(const Graph& graph, ValidationResult& result) const {
        if (graph.has_cycle()) {
            result.add_error("Graph contains a cycle");
        }
    }

    void check_dangling_edges(const Graph& graph, ValidationResult& result) const {
        for (const auto& [id, node] : graph.nodes()) {
            for (auto input_id : node->inputs()) {
                if (!graph.get_node(input_id)) {
                    result.add_error("Node " + std::to_string(id) +
                                    " references non-existent input " + std::to_string(input_id));
                }
            }
            for (auto output_id : node->outputs()) {
                if (!graph.get_node(output_id)) {
                    result.add_error("Node " + std::to_string(id) +
                                    " references non-existent output " + std::to_string(output_id));
                }
            }
        }
    }

    void check_node_io_consistency(const Graph& graph, ValidationResult& result) const {
        for (const auto& [id, node] : graph.nodes()) {
            switch (node->op()) {
                case OpType::Add:
                    if (node->inputs().size() < 2) {
                        result.add_warning("Add node " + std::to_string(id) + " has fewer than 2 inputs");
                    }
                    break;
                case OpType::ReLU:
                case OpType::Softmax:
                case OpType::Reshape:
                case OpType::Flatten:
                case OpType::BatchNorm:
                    if (node->inputs().size() < 1) {
                        result.add_warning(optype_to_string(node->op()) + " node " +
                                         std::to_string(id) + " has no inputs");
                    }
                    break;
                default:
                    break;
            }
        }
    }
};

}  // namespace npu
