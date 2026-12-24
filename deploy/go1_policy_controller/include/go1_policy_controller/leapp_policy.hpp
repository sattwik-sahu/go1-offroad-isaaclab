// Copyright (c) 2026, The go1_offroad authors.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace go1_policy_controller
{

/// One input or output of the network.
struct Tensor
{
  std::string model, name, kind;         ///< kind: LEAPP's word for the meaning, e.g. "state/joint/position"
  ONNXTensorElementDataType type;
  std::vector<int64_t> shape;
  std::vector<std::string> elements;     ///< names of the values (joints, x/y/z ...). Empty if the bundle has none
  std::vector<uint8_t> data, initial;

  size_t size() const;
  double get(size_t i) const;            ///< value as double, whatever the stored type is
  void set(size_t i, double value);
};

/// Runs a LEAPP bundle: YAML description, one or more ONNX networks, start values. Knows nothing about ROS or robots.
///
/// The bundle already contains observation scaling, history, network and action scaling. Outputs that feed back into
/// the next step (history, recurrent state, last action) and data passed between networks are copied in here.
/// What is left over has to be wired to the robot: `external_inputs` and `external_outputs`.
class LeappPolicy
{
public:
  explicit LeappPolicy(const std::string & yaml_path, int threads = 1);

  void reset();  ///< Forget all history. Call before the first step of every run.
  void step();   ///< Run every network once. Fill the external inputs first.

  double frequency() const {return frequency_;}
  const std::vector<Tensor *> & external_inputs() const {return external_inputs_;}
  const std::vector<Tensor *> & external_outputs() const {return external_outputs_;}

private:
  struct Model
  {
    std::string name;
    std::vector<std::unique_ptr<Tensor>> inputs, outputs;
    std::unique_ptr<Ort::Session> session;
    std::vector<const char *> input_names, output_names;
    std::vector<Ort::Value> input_values, output_values;
    std::vector<std::pair<Tensor *, Tensor *>> next;  ///< own output -> input of a later network, same step
  };

  Tensor * find(const std::string & path, bool input);  ///< "model/tensor"
  void load_initial_values(const std::string & path);

  double frequency_{0.0};
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "leapp_policy"};
  std::vector<std::unique_ptr<Model>> models_;          ///< in the order they run
  std::vector<std::pair<Tensor *, Tensor *>> feedback_;  ///< output -> input of the next step
  std::vector<Tensor *> external_inputs_, external_outputs_;
};

}  // namespace go1_policy_controller
