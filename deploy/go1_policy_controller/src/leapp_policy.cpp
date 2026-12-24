// Copyright (c) 2026, The go1_offroad authors.
// SPDX-License-Identifier: BSD-3-Clause
#include "go1_policy_controller/leapp_policy.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

namespace go1_policy_controller
{
namespace
{
[[noreturn]] void fail(const std::string & what) {throw std::runtime_error("LEAPP bundle: " + what);}

struct TypeInfo {const char * name; ONNXTensorElementDataType type; size_t bytes;};
constexpr TypeInfo kTypes[] = {
  {"float32", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 4}, {"float64", ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE, 8},
  {"int64", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 8}, {"int32", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, 4},
  {"uint8", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1}, {"bool", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, 1}};

TypeInfo type_info(const std::string & name)
{
  for (const auto & t : kTypes) {if (name == t.name) {return t;}}
  fail("unsupported data type " + name);
}

void copy(const std::pair<Tensor *, Tensor *> & edge)
{
  std::memcpy(edge.second->data.data(), edge.first->data.data(), edge.second->data.size());
}
}  // namespace

size_t Tensor::size() const
{
  size_t n = 1;
  for (const auto d : shape) {n *= static_cast<size_t>(d);}
  return n;
}

double Tensor::get(size_t i) const
{
  const auto as = [&](auto zero) {return static_cast<double>(reinterpret_cast<const decltype(zero) *>(data.data())[i]);};
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return as(float{});
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return as(double{});
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return as(int64_t{});
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return as(int32_t{});
    default: return as(uint8_t{});
  }
}

void Tensor::set(size_t i, double value)
{
  const auto as = [&](auto zero) {
      reinterpret_cast<decltype(zero) *>(data.data())[i] = static_cast<decltype(zero)>(value);
    };
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: as(float{}); break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: as(double{}); break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: as(int64_t{}); break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: as(int32_t{}); break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: data[i] = value != 0.0; break;
    default: data[i] = static_cast<uint8_t>(std::clamp(value, 0.0, 255.0)); break;
  }
}

Tensor * LeappPolicy::find(const std::string & path, bool input)
{
  for (const auto & m : models_) {
    for (const auto & t : input ? m->inputs : m->outputs) {
      if (m->name + "/" + t->name == path) {return t.get();}
    }
  }
  fail("no tensor " + path);
}

LeappPolicy::LeappPolicy(const std::string & yaml_path, int threads)
{
  const YAML::Node root = YAML::LoadFile(yaml_path);
  const auto folder = std::filesystem::path(yaml_path).parent_path();
  const YAML::Node pipeline = root["pipeline"];
  if (!root["models"] || root["models"].size() == 0) {fail("no models in " + yaml_path);}
  if (!pipeline["configs"] || !pipeline["configs"]["frequency"]) {fail("pipeline.configs.frequency is missing");}
  frequency_ = pipeline["configs"]["frequency"].as<double>();

  for (const auto & entry : root["models"]) {
    auto model = std::make_unique<Model>();
    model->name = entry.first.as<std::string>();
    const auto read = [&](const YAML::Node & nodes, std::vector<std::unique_ptr<Tensor>> & list) {
        for (const auto & node : nodes) {
          auto t = std::make_unique<Tensor>();
          t->model = model->name;
          t->name = node["name"].as<std::string>();
          t->kind = node["kind"] ? node["kind"].as<std::string>() : "";
          const TypeInfo info = type_info(node["dtype"] ? node["dtype"].as<std::string>() : "float32");
          t->type = info.type;
          t->shape = node["shape"].as<std::vector<int64_t>>();
          for (const auto d : t->shape) {if (d < 1) {fail(t->name + " has a variable size. Export it with a fixed one");}}
          for (const auto & names : node["element_names"]) {  // one list per axis; take the one naming every value
            if (names.IsSequence() && names.size() == t->size()) {t->elements = names.as<std::vector<std::string>>();}
          }
          t->data.assign(t->size() * info.bytes, 0);
          t->initial = t->data;
          list.push_back(std::move(t));
        }
      };
    read(entry.second["inputs"], model->inputs);
    read(entry.second["outputs"], model->outputs);
    const auto parameters = entry.second["parameters"];
    if (parameters["backend"] && parameters["backend"].as<std::string>() != "onnx") {
      fail(model->name + " is not an ONNX model. Export with the onnx backend");
    }
    Ort::SessionOptions options;  // no spinning: idle inference threads would steal time from the motor loop
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    const auto file = folder / (parameters["model_path"] ? parameters["model_path"].as<std::string>() : model->name + ".onnx");
    model->session = std::make_unique<Ort::Session>(env_, file.c_str(), options);
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const auto bind = [&](auto & list, auto & names, auto & values) {
        for (auto & t : list) {
          names.push_back(t->name.c_str());
          values.push_back(
            Ort::Value::CreateTensor(memory, t->data.data(), t->data.size(), t->shape.data(), t->shape.size(), t->type));
        }
      };
    bind(model->inputs, model->input_names, model->input_values);
    bind(model->outputs, model->output_names, model->output_values);
    models_.push_back(std::move(model));
  }

  // Connections: "model/output: [model/input, ...]"
  std::set<const Tensor *> used;
  const auto connect = [&](const YAML::Node & edges, const auto & add) {
      for (const auto & edge : edges) {
        auto * from = find(edge.first.as<std::string>(), false);
        for (const auto & target : edge.second) {
          auto * to = find(target.as<std::string>(), true);
          if (from->data.size() != to->data.size() || from->type != to->type) {fail("size mismatch at " + to->name);}
          add(from, to);
          used.insert({from, to});
        }
      }
    };
  std::vector<std::pair<std::string, std::string>> before;
  connect(pipeline["data_flow"], [&](Tensor * from, Tensor * to) {
      for (auto & m : models_) {if (m->name == from->model) {m->next.emplace_back(from, to);}}
      before.emplace_back(from->model, to->model);
    });
  connect(pipeline["feedback_flow"], [&](Tensor * from, Tensor * to) {feedback_.emplace_back(from, to);});

  // Order the networks so that each runs after those that feed it.
  std::vector<std::unique_ptr<Model>> ordered;
  while (!models_.empty()) {
    const auto ready = std::find_if(models_.begin(), models_.end(), [&](const auto & m) {
          return std::none_of(before.begin(), before.end(), [&](const auto & b) {
                   return b.second == m->name && std::any_of(models_.begin(), models_.end(), [&](const auto & other) {
                            return other->name == b.first;
                          });
                 });
        });
    if (ready == models_.end()) {fail("data_flow runs in a circle");}
    ordered.push_back(std::move(*ready));
    models_.erase(ready);
  }
  models_ = std::move(ordered);

  // An input nobody fills must come from the robot. An output matters to the robot if the bundle says so or it has a kind.
  std::set<std::string> listed;
  for (const auto & model : pipeline["outputs"]) {
    for (const auto & name : model.second) {listed.insert(model.first.as<std::string>() + "/" + name.as<std::string>());}
  }
  for (const auto & m : models_) {
    for (const auto & t : m->inputs) {if (!used.count(t.get())) {external_inputs_.push_back(t.get());}}
    for (const auto & t : m->outputs) {
      if (listed.count(m->name + "/" + t->name) || (listed.empty() && !used.count(t.get()))) {
        external_outputs_.push_back(t.get());
      }
    }
  }
  if (pipeline["initial_values"]) {
    load_initial_values((folder / pipeline["initial_values"].as<std::string>()).string());
  }

  // Warm up, so that the first real step is not slower than the rest. Also proves that names and shapes match.
  reset();
  for (int i = 0; i < 5; ++i) {step();}
  reset();
}

// Safetensors: 8-byte header length, JSON header, raw data. JSON is valid YAML, so yaml-cpp can read the header.
void LeappPolicy::load_initial_values(const std::string & path)
{
  std::ifstream file(path, std::ios::binary);
  if (!file) {fail("cannot open " + path);}
  const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
  uint64_t header = 0;
  if (bytes.size() < 8) {fail("start values are truncated");}
  std::memcpy(&header, bytes.data(), 8);
  if (header > bytes.size() - 8) {fail("start values are truncated");}
  const YAML::Node index = YAML::Load(std::string(bytes.data() + 8, header));
  const size_t base = 8 + header;
  for (const auto & entry : index) {
    const auto key = entry.first.as<std::string>();
    if (key == "__metadata__") {continue;}
    auto * t = find(key, true);
    const auto range = entry.second["data_offsets"].as<std::vector<size_t>>();
    if (range.size() != 2 || range[1] < range[0] || range[1] - range[0] != t->initial.size() ||
      base + range[1] > bytes.size())
    {
      fail("start value has the wrong size: " + key);
    }
    std::memcpy(t->initial.data(), bytes.data() + base + range[0], t->initial.size());
  }
}

void LeappPolicy::reset()
{
  for (auto & m : models_) {for (auto & t : m->inputs) {t->data.assign(t->initial.begin(), t->initial.end());}}
}

void LeappPolicy::step()
{
  for (auto & m : models_) {
    m->session->Run(
      Ort::RunOptions{nullptr}, m->input_names.data(), m->input_values.data(), m->input_values.size(),
      m->output_names.data(), m->output_values.data(), m->output_values.size());
    for (const auto & edge : m->next) {copy(edge);}
  }
  for (const auto & edge : feedback_) {copy(edge);}
}

}  // namespace go1_policy_controller
