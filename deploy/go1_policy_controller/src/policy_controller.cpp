// Copyright (c) 2026, The go1_offroad authors.
// SPDX-License-Identifier: BSD-3-Clause
#include "go1_policy_controller/policy_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>

#include "pluginlib/class_list_macros.hpp"

namespace go1_policy_controller
{
namespace
{
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
}  // namespace

using controller_interface::InterfaceConfiguration;
using controller_interface::interface_configuration_type;
using controller_interface::return_type;

PolicyController::~PolicyController() {stop_worker();}

PolicyController::CallbackReturn PolicyController::on_init()
{
  std::vector<std::string> joints;
  for (const auto * leg : {"FR", "FL", "RR", "RL"}) {
    for (const auto * part : {"hip", "thigh", "calf"}) {joints.push_back(std::string(leg) + "_" + part + "_joint");}
  }
  auto_declare<std::string>("bundle", "");
  auto_declare<std::vector<std::string>>("joints", joints);
  auto_declare<std::string>("imu_sensor", "imu_sensor");
  auto_declare<std::string>("command_topic", "cmd_vel");
  auto_declare<std::vector<double>>("start_pose", {0.0, 0.9, -1.8});
  auto_declare<double>("start_tolerance", 0.3);
  auto_declare<double>("blend_time", 1.0);
  auto_declare<double>("start_kp", 80.0);
  auto_declare<double>("start_kd", 3.0);
  auto_declare<double>("damping_kd", 1.0);
  auto_declare<double>("max_tilt", 0.9);
  auto_declare<std::vector<double>>("max_command", {1.0, 0.5, 1.0});
  auto_declare<double>("command_timeout", 0.25);
  auto_declare<int>("max_late_steps", 5);
  return CallbackReturn::SUCCESS;
}

PolicyController::CallbackReturn PolicyController::on_configure(const rclcpp_lifecycle::State &)
{
  stop_worker();
  const auto node = get_node();
  const auto logger = node->get_logger();
  Defaults defaults;
  defaults.joints = node->get_parameter("joints").as_string_array();
  defaults.imu = node->get_parameter("imu_sensor").as_string();
  defaults.command_topic = node->get_parameter("command_topic").as_string();
  defaults.max_command = node->get_parameter("max_command").as_double_array();
  defaults.command_timeout = node->get_parameter("command_timeout").as_double();
  defaults.start_tolerance = node->get_parameter("start_tolerance").as_double();
  defaults.blend_time = node->get_parameter("blend_time").as_double();
  defaults.start_kp = node->get_parameter("start_kp").as_double();
  defaults.start_kd = node->get_parameter("start_kd").as_double();
  defaults.max_tilt = node->get_parameter("max_tilt").as_double();
  damping_kd_ = node->get_parameter("damping_kd").as_double();
  max_late_steps_ = static_cast<int>(node->get_parameter("max_late_steps").as_int());
  const auto pose = node->get_parameter("start_pose").as_double_array();
  if (pose.size() != 3 || defaults.max_command.size() != 3) {
    RCLCPP_ERROR(logger, "start_pose (hip, thigh, calf) and max_command (vx, vy, wz) need 3 values");
    return CallbackReturn::ERROR;
  }
  defaults.start_pose = {{"hip", pose[0]}, {"thigh", pose[1]}, {"calf", pose[2]}};

  try {
    const std::filesystem::path bundle = node->get_parameter("bundle").as_string();
    const auto deploy_file = bundle.parent_path() / "deploy.yaml";
    const bool exists = std::filesystem::exists(deploy_file);
    YAML::Node deploy = exists ? YAML::LoadFile(deploy_file.string()) : YAML::Node();
    if (deploy.IsNull()) {deploy = YAML::Node(YAML::NodeType::Map);}
    const YAML::Node inference = deploy["inference"] ? deploy["inference"] : YAML::Node(YAML::NodeType::Map);
    for (const auto & entry : inference) {
      if (entry.first.as<std::string>() != "threads") {throw std::runtime_error("inference has only: threads");}
    }
    wiring_.reset();
    policy_ = std::make_unique<LeappPolicy>(bundle.string(), inference["threads"] ? inference["threads"].as<int>() : 1);
    wiring_ = std::make_unique<Wiring>(*node, *policy_, deploy, defaults);
    RCLCPP_INFO(
      logger, "Policy connected (%s):%s", exists ? deploy_file.c_str() : "no deploy.yaml", wiring_->summary.c_str());
  } catch (const std::exception & e) {
    RCLCPP_ERROR(logger, "Cannot load the policy: %s", e.what());
    return CallbackReturn::ERROR;
  }

  const double ratio = get_update_rate() / policy_->frequency();
  cycles_per_step_ = static_cast<int>(std::lround(ratio));
  if (cycles_per_step_ < 1 || std::abs(ratio - cycles_per_step_) > 1e-6) {
    RCLCPP_ERROR(
      logger, "The controller rate (%u Hz) must be a multiple of the policy rate (%.1f Hz)", get_update_rate(),
      policy_->frequency());
    return CallbackReturn::ERROR;
  }

  states_.assign(wiring_->state_names.size(), kNaN);
  snapshot_ = states_;
  targets_ = wiring_->base;
  // Transient local: a tool that connects later still gets the last message.
  status_ = node->create_publisher<std_msgs::msg::String>("~/status", rclcpp::QoS(1).transient_local());
  worker_state_ = Worker::kIdle;
  quit_ = false;
  sem_init(&wake_, 0, 0);
  thread_ = std::thread([this] {work();});
  RCLCPP_INFO(logger, "Policy loaded: %.0f Hz, one step every %d cycles", policy_->frequency(), cycles_per_step_);
  return CallbackReturn::SUCCESS;
}

InterfaceConfiguration PolicyController::command_interface_configuration() const
{
  // Claim everything a motor accepts, also what this policy does not use. Otherwise the driver would fill in its own
  // defaults, for example gains of 80 / 3 instead of the trained ones.
  InterfaceConfiguration config{interface_configuration_type::INDIVIDUAL, {}};
  for (const auto * kind : kCommandNames) {
    for (const auto & joint : wiring_->joints) {config.names.push_back(joint + "/" + kind);}
  }
  return config;
}

InterfaceConfiguration PolicyController::state_interface_configuration() const
{
  return {interface_configuration_type::INDIVIDUAL, wiring_->state_names};
}

bool PolicyController::read_sensors()
{
  for (size_t i = 0; i < states_.size(); ++i) {
    const auto latest = state_interfaces_[i].get_optional();
    if (latest) {states_[i] = *latest;}  // a locked value keeps its previous reading for one cycle
    if (!std::isfinite(states_[i])) {return false;}
  }
  return true;
}

double PolicyController::tilt() const
{
  std::array<double, 4> q;
  for (size_t i = 0; i < 4; ++i) {q[i] = states_[wiring_->orientation_states[i]];}
  const double norm = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
  if (norm < 0.5) {return M_PI;}  // no valid orientation
  return std::acos(std::clamp(1.0 - 2.0 * (q[0] * q[0] + q[1] * q[1]) / norm, -1.0, 1.0));
}

PolicyController::CallbackReturn PolicyController::on_activate(const rclcpp_lifecycle::State &)
{
  // FAILURE keeps the controller loaded, so it can be started again after the robot stands up. ERROR would unload it.
  const auto logger = get_node()->get_logger();
  if (computing()) {
    RCLCPP_ERROR(logger, "Not starting: the network is still busy with the previous run. Try again");
    return CallbackReturn::FAILURE;
  }
  std::fill(states_.begin(), states_.end(), kNaN);
  if (!read_sensors()) {
    RCLCPP_ERROR(logger, "Not starting: sensor values are missing");
    return CallbackReturn::FAILURE;
  }
  if (tilt() > wiring_->max_tilt / 2.0) {
    RCLCPP_ERROR(logger, "Not starting: the robot is tilted by %.2f rad", tilt());
    return CallbackReturn::FAILURE;
  }
  for (size_t j = 0; j < wiring_->joints.size(); ++j) {
    const double q = states_[wiring_->position_states[j]], wanted = wiring_->start[kPosition][j];
    if (std::abs(q - wanted) > wiring_->start_tolerance) {
      RCLCPP_ERROR(
        logger, "Not starting: %s is at %.2f rad, the start pose is %.2f. Stand up first.",
        wiring_->joints[j].c_str(), q, wanted);
      return CallbackReturn::FAILURE;
    }
  }
  for (auto & input : wiring_->inputs) {
    if (!input.topic || input.on_timeout != InputWire::OnTimeout::kDamp) {continue;}
    rclcpp::Time stamp(0, 0, RCL_STEADY_TIME);
    input.topic->read(input.values, stamp);
    if (stamp.nanoseconds() == 0 || (steady_.now() - stamp).seconds() > input.timeout) {
      RCLCPP_ERROR(
        logger, "Not starting: no data for %s on topic %s", input.tensor->name.c_str(), input.topic_name.c_str());
      return CallbackReturn::FAILURE;
    }
  }
  policy_->reset();
  worker_state_ = Worker::kIdle;
  targets_ = wiring_->start;  // until the first result is there
  cycle_ = 0;
  blend_ = 0.0;
  faulted_ = false;
  late_steps_ = 0;
  steps_ = late_total_ = 0;
  total_ms_ = worst_ms_ = 0.0;
  for (auto & output : wiring_->outputs) {if (output.topic) {output.topic->on_activate();}}
  for (auto & input : wiring_->inputs) {if (input.topic) {input.topic->restart_statistics();}}
  RCLCPP_INFO(logger, "Policy started, blending in over %.1f s", wiring_->blend_time);
  publish_status("running");
  return CallbackReturn::SUCCESS;
}

PolicyController::CallbackReturn PolicyController::on_deactivate(const rclcpp_lifecycle::State &)
{
  damp();
  publish_status("stopped");
  if (steps_ > 0) {
    RCLCPP_INFO(
      get_node()->get_logger(), "%zu policy steps, inference %.3f ms on average, %.3f ms at worst, %zu late", steps_,
      total_ms_ / static_cast<double>(steps_), worst_ms_, late_total_);
    for (auto & input : wiring_->inputs) {
      if (!input.topic) {continue;}
      RCLCPP_INFO(
        get_node()->get_logger(), "topic %s: %s", input.topic_name.c_str(), input.topic->statistics().c_str());
    }
  }
  return CallbackReturn::SUCCESS;
}

void PolicyController::stop_worker()
{
  if (!thread_.joinable()) {return;}
  quit_ = true;
  sem_post(&wake_);
  thread_.join();
  sem_destroy(&wake_);
}

void PolicyController::work()
{
  while (true) {
    while (sem_wait(&wake_) != 0) {}  // interrupted by a signal: wait on
    if (quit_) {return;}
    try {
      const auto begin = std::chrono::steady_clock::now();
      compute();
      worker_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
      worker_state_ = Worker::kDone;
    } catch (const std::exception & e) {
      worker_error_ = e.what();
      worker_state_ = Worker::kFailed;
    }
  }
}

void PolicyController::compute()
{
  for (auto & input : wiring_->inputs) {
    const auto * values = &input.values;
    if (!input.states.empty()) {
      for (size_t i = 0; i < input.states.size(); ++i) {input.values[i] = snapshot_[input.states[i]];}
    } else if (input.topic) {
      rclcpp::Time stamp(0, 0, RCL_STEADY_TIME);
      input.topic->read(input.values, stamp);
      const bool never = stamp.nanoseconds() == 0;
      if (never || (steady_.now() - stamp).seconds() > input.timeout) {
        if (input.on_timeout == InputWire::OnTimeout::kDamp) {
          throw std::runtime_error("No data for " + input.tensor->name + " on topic " + input.topic_name);
        }
        if (never || input.on_timeout == InputWire::OnTimeout::kDefault) {values = &input.fallback;}
      }
    }
    const auto & t = input.transform;
    for (size_t i = 0; i < values->size(); ++i) {
      input.tensor->set(i, std::clamp((*values)[i], t.low[i], t.high[i]) * t.scale[i] + t.offset[i]);
    }
  }
  policy_->step();
  for (auto & output : wiring_->outputs) {
    const auto & t = output.transform;
    if (!output.topic || !output.topic->is_activated()) {continue;}
    std_msgs::msg::Float32MultiArray msg;
    msg.data.resize(output.tensor->size());
    for (size_t i = 0; i < msg.data.size(); ++i) {
      msg.data[i] = static_cast<float>(
        std::clamp(output.tensor->get(i) * t.scale[i] + t.offset[i], t.low[i], t.high[i]));
    }
    output.topic->publish(msg);
  }
}

bool PolicyController::collect()
{
  const Worker state = worker_state_;
  if (state == Worker::kFailed) {
    fault(worker_error_);
    return false;
  }
  if (state != Worker::kDone) {return true;}
  ++steps_;
  total_ms_ += worker_ms_;
  worst_ms_ = std::max(worst_ms_, worker_ms_);
  targets_ = wiring_->base;
  for (const auto & output : wiring_->outputs) {
    const auto & t = output.transform;
    for (size_t i = 0; i < output.joints.size(); ++i) {
      const double raw = output.tensor->get(i) * t.scale[i] + t.offset[i];
      if (!std::isfinite(raw) || ((output.command == kKp || output.command == kKd) && raw < 0.0)) {
        fault("Invalid policy output " + output.tensor->name);
        return false;
      }
      targets_[output.command][output.joints[i]] = std::clamp(raw, t.low[i], t.high[i]);
    }
  }
  worker_state_ = Worker::kIdle;
  return true;
}

void PolicyController::set_command(Command command, size_t joint, double value)
{
  std::ignore = command_interfaces_[command * wiring_->joints.size() + joint].set_value(value);
}

void PolicyController::damp()
{
  // NaN means "not commanded" to the Go1 driver, which leaves only the damping term.
  for (size_t j = 0; j < wiring_->joints.size(); ++j) {
    set_command(kPosition, j, kNaN);
    set_command(kVelocity, j, kNaN);
    set_command(kEffort, j, kNaN);
    set_command(kKp, j, 0.0);
    set_command(kKd, j, damping_kd_);
  }
}

void PolicyController::fault(const std::string & reason)
{
  faulted_ = true;
  damp();
  RCLCPP_ERROR(get_node()->get_logger(), "%s - damping. Deactivate and activate to start again.", reason.c_str());
  publish_status("fault: " + reason);
}

void PolicyController::publish_status(const std::string & text)
{
  std_msgs::msg::String msg;
  msg.data = text;
  status_->publish(msg);
}

void PolicyController::write_targets()
{
  const double a = blend_;
  for (size_t c = 0; c < kCommands; ++c) {
    for (size_t j = 0; j < wiring_->joints.size(); ++j) {
      set_command(static_cast<Command>(c), j, (1.0 - a) * wiring_->start[c][j] + a * targets_[c][j]);
    }
  }
}

return_type PolicyController::update(const rclcpp::Time &, const rclcpp::Duration &)
{
  if (faulted_) {
    damp();
    return return_type::OK;
  }
  // Checked every cycle (500 Hz), not only when the policy runs.
  if (!read_sensors()) {
    fault("Invalid sensor value");
    return return_type::OK;
  }
  if (tilt() > wiring_->max_tilt) {
    fault("Tilted too far");
    return return_type::OK;
  }
  if (!collect()) {return return_type::OK;}

  if (cycle_ == 0) {
    if (worker_state_ == Worker::kIdle) {
      late_steps_ = 0;
      std::copy(states_.begin(), states_.end(), snapshot_.begin());
      worker_state_ = Worker::kBusy;
      sem_post(&wake_);
    } else {
      ++late_total_;
      if (++late_steps_ >= max_late_steps_) {
        fault("Inference is too slow");
        return return_type::OK;
      }
    }
  }
  cycle_ = (cycle_ + 1) % cycles_per_step_;
  write_targets();
  blend_ = wiring_->blend_time > 0.0 ? std::min(1.0, blend_ + 1.0 / get_update_rate() / wiring_->blend_time) : 1.0;
  return return_type::OK;
}

}  // namespace go1_policy_controller

PLUGINLIB_EXPORT_CLASS(
  go1_policy_controller::PolicyController, controller_interface::ControllerInterface)
