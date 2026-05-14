#pragma once

#include "graph/graph.hpp"
#include "core/error.hpp"
#include "utils/logger.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <string>

namespace npu {

class GraphParser {
public:
    [[nodiscard]] static GraphPtr parse_file(const std::string& path) {
        std::ifstream file(path);
        if (!file.is_open()) {
            throw GraphError("Cannot open graph file: " + path);
        }

        nlohmann::json j;
        try {
            file >> j;
        } catch (const nlohmann::json::parse_error& e) {
            throw GraphError("JSON parse error in " + path + ": " + e.what());
        }

        return parse_json(j, path);
    }

    [[nodiscard]] static GraphPtr parse_string(const std::string& json_str,
                                               const std::string& name = "inline") {
        nlohmann::json j;
        try {
            j = nlohmann::json::parse(json_str);
        } catch (const nlohmann::json::parse_error& e) {
            throw GraphError(std::string("JSON parse error: ") + e.what());
        }
        return parse_json(j, name);
    }

    [[nodiscard]] static GraphPtr parse_json(const nlohmann::json& j,
                                             const std::string& name = "parsed") {
        auto graph = std::make_shared<Graph>(name);

        if (!j.contains("nodes") || !j["nodes"].is_array()) {
            throw GraphError("Graph JSON must contain a 'nodes' array");
        }

        for (const auto& node_json : j["nodes"]) {
            NodeId id = node_json.at("id").get<NodeId>();
            std::string op_str = node_json.at("op").get<std::string>();
            OpType op = string_to_optype(op_str);

            std::string node_name = op_str + "_" + std::to_string(id);
            if (node_json.contains("name")) {
                node_name = node_json["name"].get<std::string>();
            }

            auto node = std::make_shared<Node>(id, op, node_name);

            if (node_json.contains("attrs")) {
                auto& attrs = node->attributes();
                for (auto& [key, val] : node_json["attrs"].items()) {
                    if (val.is_string()) {
                        attrs.string_attrs[key] = val.get<std::string>();
                    } else if (val.is_number_integer()) {
                        attrs.int_attrs[key] = val.get<int64_t>();
                    } else if (val.is_number_float()) {
                        attrs.float_attrs[key] = val.get<double>();
                    } else if (val.is_array()) {
                        std::vector<int64_t> arr;
                        for (const auto& elem : val) {
                            arr.push_back(elem.get<int64_t>());
                        }
                        attrs.int_array_attrs[key] = arr;
                    }
                }
            }

            if (node_json.contains("input_shapes")) {
                std::vector<TensorPtr> inputs;
                uint32_t tensor_id_counter = id * 100;
                for (const auto& shape_json : node_json["input_shapes"]) {
                    Shape shape;
                    for (const auto& dim : shape_json) {
                        shape.dims.push_back(dim.get<uint32_t>());
                    }
                    auto tensor = std::make_shared<Tensor>(
                        tensor_id_counter++, node_name + "_in", shape, DataType::Float32);
                    inputs.push_back(tensor);
                }
                node->set_input_tensors(std::move(inputs));
            }

            if (node_json.contains("output_shapes")) {
                std::vector<TensorPtr> outputs;
                uint32_t tensor_id_counter = id * 100 + 50;
                for (const auto& shape_json : node_json["output_shapes"]) {
                    Shape shape;
                    for (const auto& dim : shape_json) {
                        shape.dims.push_back(dim.get<uint32_t>());
                    }
                    auto tensor = std::make_shared<Tensor>(
                        tensor_id_counter++, node_name + "_out", shape, DataType::Float32);
                    outputs.push_back(tensor);
                }
                node->set_output_tensors(std::move(outputs));
            }

            graph->add_node(node);
        }

        if (j.contains("edges") && j["edges"].is_array()) {
            for (const auto& edge_json : j["edges"]) {
                NodeId from = edge_json.at("from").get<NodeId>();
                NodeId to = edge_json.at("to").get<NodeId>();
                graph->add_edge(from, to);
            }
        } else {
            auto nodes_array = j["nodes"];
            for (size_t i = 0; i + 1 < nodes_array.size(); ++i) {
                NodeId from = nodes_array[i].at("id").get<NodeId>();
                NodeId to = nodes_array[i + 1].at("id").get<NodeId>();
                if (graph->get_node(from) && graph->get_node(to)) {
                    graph->add_edge(from, to);
                }
            }
        }

        NPU_LOG_INFO("Parsed graph '{}': {} nodes, {} edges",
                    graph->name(), graph->node_count(), graph->edge_count());
        return graph;
    }
};

}  // namespace npu
