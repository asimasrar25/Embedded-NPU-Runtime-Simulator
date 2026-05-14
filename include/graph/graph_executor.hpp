#pragma once

#include "graph/graph.hpp"
#include "graph/graph_validator.hpp"
#include "core/tensor.hpp"
#include "utils/logger.hpp"
#include <functional>
#include <unordered_map>
#include <chrono>

namespace npu {

struct ExecutionStats {
    uint64_t total_cycles = 0;
    uint64_t nodes_executed = 0;
    std::unordered_map<NodeId, uint64_t> node_cycles;
    std::chrono::nanoseconds wall_time{0};
};

using NodeExecutor = std::function<uint64_t(const Node&)>;

class GraphExecutor {
public:
    void register_op_handler(OpType op, NodeExecutor executor) {
        op_handlers_[op] = std::move(executor);
    }

    [[nodiscard]] ExecutionStats execute(const Graph& graph) {
        GraphValidator validator;
        auto validation = validator.validate(graph);
        if (!validation.valid) {
            throw GraphError("Cannot execute invalid graph: " + validation.errors[0]);
        }

        auto start = std::chrono::steady_clock::now();
        ExecutionStats stats;
        auto order = graph.topological_order();

        for (NodeId id : order) {
            auto node = graph.get_node(id);
            if (!node) continue;

            uint64_t cycles = execute_node(*node);
            stats.node_cycles[id] = cycles;
            stats.total_cycles += cycles;
            stats.nodes_executed++;

            NPU_LOG_DEBUG("Executed node {} ({}) in {} cycles",
                         node->name(), optype_to_string(node->op()), cycles);
        }

        auto end = std::chrono::steady_clock::now();
        stats.wall_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
        return stats;
    }

private:
    uint64_t execute_node(const Node& node) {
        auto it = op_handlers_.find(node.op());
        if (it != op_handlers_.end()) {
            return it->second(node);
        }
        return node.compute_cost_estimate();
    }

    std::unordered_map<OpType, NodeExecutor> op_handlers_;
};

}  // namespace npu
