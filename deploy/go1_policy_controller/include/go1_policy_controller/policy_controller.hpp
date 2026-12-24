// Copyright (c) 2026, The go1_offroad authors.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <semaphore.h>

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "go1_policy_controller/leapp_policy.hpp"
#include "go1_policy_controller/wiring.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"

namespace go1_policy_controller
{

/// Runs any LEAPP policy as a ros2_control controller. Which numbers go in and out is decided by `Wiring`.
///
/// Every control cycle (500 Hz): read the sensors, check safety, send the newest targets.
/// Every policy period (e.g. 50 Hz): hand the sensor values to a separate thread, which runs the network. So a slow
/// network never delays the motor loop. If it is not done when the next period begins, that counts as late.
class PolicyController : public controller_interface::ControllerInterface
{
public:
  ~PolicyController() override;
  using CallbackReturn = controller_interface::CallbackReturn;

  CallbackReturn on_init() override;
  CallbackReturn on_configure(const rclcpp_lifecycle::State &) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State &) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override;
  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::return_type update(const rclcpp::Time &, const rclcpp::Duration &) override;

  bool computing() const {return worker_state_ == Worker::kBusy;}  ///< for tests

private:
  enum class Worker {kIdle, kBusy, kDone, kFailed};

  void work();                   ///< the inference thread
  void compute();                ///< inputs -> network -> topics, in that thread
  void stop_worker();
  bool read_sensors();           ///< false if any value is missing or not finite
  double tilt() const;           ///< angle between the robot's and the world's up axis [rad]
  bool collect();                ///< take over finished results. false if they are unusable
  void write_targets();
  void damp();
  void fault(const std::string & reason);
  void publish_status(const std::string & text);  ///< "running", "stopped" or "fault: <reason>"
  void set_command(Command command, size_t joint, double value);

  std::unique_ptr<LeappPolicy> policy_;
  std::unique_ptr<Wiring> wiring_;

  // The thread owns policy_, wiring_->inputs and the three values below while the state is kBusy, the control loop
  // owns them otherwise. Nobody ever waits for the other.
  std::thread thread_;
  sem_t wake_;
  std::atomic<bool> quit_{false};
  std::atomic<Worker> worker_state_{Worker::kIdle};
  std::vector<double> snapshot_;  ///< sensor values at the beginning of the period
  std::string worker_error_;
  double worker_ms_{0.0};

  int cycles_per_step_{1};
  int cycle_{0};
  double blend_{0.0};
  bool faulted_{false};
  std::vector<double> states_;                           ///< newest sensor values, as in Wiring::state_names
  std::array<std::vector<double>, kCommands> targets_;   ///< what the policy wants

  double damping_kd_{};
  int max_late_steps_{};
  int late_steps_{0};
  size_t steps_{0}, late_total_{0};
  double total_ms_{0.0}, worst_ms_{0.0};

  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_;
  rclcpp::Clock steady_{RCL_STEADY_TIME};
};

}  // namespace go1_policy_controller
