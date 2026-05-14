#pragma once

#include "graph/graph.hpp"
#include "utils/logger.hpp"
#include <functional>
#include <vector>
#include <string>

namespace npu {

using OptimizationPass = std::function<bool(Graph&)>;

class GraphOptimizer {
public:
    void register_pass(std::string name, OptimizationPass pass) {
        passes_.emplace_back(std::move(name), std::move(pass));
    }

    size_t optimize(Graph& graph) {
        size_t total_applied = 0;
        for (const auto& [name, pass] : passes_) {
            if (pass(graph)) {
                NPU_LOG_DEBUG("Optimization pass '{}' applied", name);
                ++total_applied;
            }
        }
        return total_applied;
    }

    static OptimizationPass fuse_relu_pass() {
        return [](Graph& graph) -> bool {
            bool modified = false;
            auto order = graph.topological_order();
            for (size_t i = 0; i + 1 < order.size(); ++i) {
                auto node = graph.get_node(order[i]);
                auto next = graph.get_node(order[i + 1]);
                if (node && next &&
                    (node->op() == OpType::Conv2D || node->op() == OpType::MatMul) &&
                    next->op() == OpType::ReLU &&
                    next->inputs().size() == 1 &&
                    next->inputs()[0] == node->id()) {
                    node->attributes().string_attrs["fused_activation"] = "relu";
                    modified = true;
                    NPU_LOG_DEBUG("Fused ReLU into node {}", node->name());
                }
            }
            return modified;
        };
    }

    static OptimizationPass constant_folding_pass() {
        return [](Graph&) -> bool {
            // Placeholder for constant folding - would eliminate constant subgraphs
            return false;
        };
    }

    static OptimizationPass dead_node_elimination_pass() {
        return [](Graph& graph) -> bool {
            auto sinks = graph.sink_nodes();
            // In a real implementation, would remove nodes not on path to any sink
            (void)sinks;
            return false;
        };
    }

private:
    std::vector<std::pair<std::string, OptimizationPass>> passes_;
};

}  // namespace npu
