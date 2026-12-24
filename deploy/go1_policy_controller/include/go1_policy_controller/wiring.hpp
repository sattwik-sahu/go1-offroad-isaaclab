// Copyright (c) 2026, The go1_offroad authors.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <yaml-cpp/yaml.h>

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "go1_policy_controller/leapp_policy.hpp"
#include "go1_policy_controller/topic_input.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"

namespace go1_policy_controller
{

/// What a motor can be told. The order is the order of the claimed command interfaces.
enum Command : size_t {kPosition, kVelocity, kEffort, kKp, kKd, kCommands};
constexpr std::array<const char *, kCommands> kCommandNames = {"position", "velocity", "effort", "kp", "kd"};

/// value -> limited to [low, high], then * scale + offset (inputs). Outputs: scaled first, then limited.
struct Transform {std::vector<double> scale, offset, low, high;};

struct InputWire
{
  enum class OnTimeout {kDefault, kHold, kDamp};
  Tensor * tensor;
  std::vector<size_t> states;             ///< positions in Wiring::state_names, if it comes from the robot
  std::unique_ptr<TopicInput> topic;      ///< or from here. Neither: a constant
  std::string topic_name;
  std::vector<double> values, fallback;
  Transform transform;
  double timeout{0.25};
  OnTimeout on_timeout{OnTimeout::kDefault};
};

struct OutputWire
{
  Tensor * tensor;
  Command command{kCommands};
  std::vector<size_t> joints;             ///< positions in Wiring::joints, if it goes to the motors
  rclcpp_lifecycle::LifecyclePublisher<std_msgs::msg::Float32MultiArray>::SharedPtr topic;  ///< or it goes here
  Transform transform;
};

struct Defaults
{
  std::vector<std::string> joints;
  std::string imu, command_topic;
  std::vector<double> max_command;
  double command_timeout{};
  std::map<std::string, double> start_pose;
  double start_tolerance{}, blend_time{}, start_kp{}, start_kd{}, max_tilt{};
};

/// Connects every open input and output of a policy to the robot or to ROS topics.
///
/// What the bundle says (LEAPP's `kind` and element names) is enough for the usual ones. deploy.yaml, next to the
/// bundle, adds or replaces connections. Anything that stays open is an error, with a hint how to fill it in.
struct Wiring
{
  Wiring(
    rclcpp_lifecycle::LifecycleNode & node, const LeappPolicy & policy, const YAML::Node & deploy,
    const Defaults & defaults);

  std::vector<std::string> joints;        ///< every joint of the robot
  std::vector<std::string> state_names;   ///< robot values to read, each once
  std::vector<InputWire> inputs;
  std::vector<OutputWire> outputs;
  std::string summary;                    ///< one line per connection, for the log

  std::array<std::vector<double>, kCommands> start;  ///< holds the start pose
  std::array<std::vector<double>, kCommands> base;   ///< values for what the policy does not command
  std::vector<size_t> position_states;    ///< joint positions in state_names
  std::array<size_t, 4> orientation_states{};
  double start_tolerance, blend_time, max_tilt;

private:
  size_t state(const std::string & name);
  std::vector<double> values(
    const YAML::Node & node, const std::vector<std::string> & names, size_t size, double otherwise) const;
  Transform transform(const YAML::Node & node, const std::vector<std::string> & names, size_t size) const;
  std::string robot_name(const std::string & joint) const;
  void add_input(rclcpp_lifecycle::LifecycleNode & node, Tensor & t, const YAML::Node & entry, const Defaults & defaults);
  void add_output(rclcpp_lifecycle::LifecycleNode & node, Tensor & t, const YAML::Node & entry);

  std::map<std::string, std::string> renamed_;
};

}  // namespace go1_policy_controller
