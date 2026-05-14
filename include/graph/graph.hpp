#pragma once

#include "graph/node.hpp"
#include "core/error.hpp"
#include <unordered_map>
#include <algorithm>
#include <queue>

namespace npu {

class Graph {
public:
    explicit Graph(std::string name = "unnamed") : name_(std::move(name)) {}

    void add_node(NodePtr node) {
        if (nodes_.contains(node->id())) {
            throw GraphError("Duplicate node id: " + std::to_string(node->id()));
        }
        node_order_.push_back(node->id());
        nodes_[node->id()] = std::move(node);
    }

    void add_edge(NodeId from, NodeId to) {
        if (!nodes_.contains(from) || !nodes_.contains(to)) {
            throw GraphError("Edge references non-existent node");
        }
        nodes_[from]->add_output(to);
        nodes_[to]->add_input(from);
        edges_.emplace_back(from, to);
    }

    [[nodiscard]] NodePtr get_node(NodeId id) const {
        auto it = nodes_.find(id);
        if (it == nodes_.end()) return nullptr;
        return it->second;
    }

    [[nodiscard]] const std::unordered_map<NodeId, NodePtr>& nodes() const { return nodes_; }
    [[nodiscard]] size_t node_count() const { return nodes_.size(); }
    [[nodiscard]] size_t edge_count() const { return edges_.size(); }
    [[nodiscard]] const std::string& name() const { return name_; }

    [[nodiscard]] std::vector<NodeId> topological_order() const {
        std::unordered_map<NodeId, uint32_t> in_degree;
        for (const auto& [id, _] : nodes_) {
            in_degree[id] = 0;
        }
        for (const auto& [id, node] : nodes_) {
            for (auto out : node->outputs()) {
                in_degree[out]++;
            }
        }

        std::queue<NodeId> ready;
        for (const auto& [id, deg] : in_degree) {
            if (deg == 0) ready.push(id);
        }

        std::vector<NodeId> order;
        order.reserve(nodes_.size());

        while (!ready.empty()) {
            NodeId current = ready.front();
            ready.pop();
            order.push_back(current);

            for (auto out : nodes_.at(current)->outputs()) {
                if (--in_degree[out] == 0) {
                    ready.push(out);
                }
            }
        }

        if (order.size() != nodes_.size()) {
            throw GraphError("Graph contains a cycle");
        }
        return order;
    }

    [[nodiscard]] std::vector<NodeId> source_nodes() const {
        std::vector<NodeId> sources;
        for (const auto& [id, node] : nodes_) {
            if (node->inputs().empty()) sources.push_back(id);
        }
        return sources;
    }

    [[nodiscard]] std::vector<NodeId> sink_nodes() const {
        std::vector<NodeId> sinks;
        for (const auto& [id, node] : nodes_) {
            if (node->outputs().empty()) sinks.push_back(id);
        }
        return sinks;
    }

    [[nodiscard]] bool has_cycle() const {
        try {
            (void)topological_order();
            return false;
        } catch (const GraphError&) {
            return true;
        }
    }

private:
    std::string name_;
    std::unordered_map<NodeId, NodePtr> nodes_;
    std::vector<NodeId> node_order_;
    std::vector<std::pair<NodeId, NodeId>> edges_;
};

using GraphPtr = std::shared_ptr<Graph>;

}  // namespace npu
