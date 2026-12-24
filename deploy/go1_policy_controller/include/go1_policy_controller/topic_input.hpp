// Copyright (c) 2026, The go1_offroad authors.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <yaml-cpp/yaml.h>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace go1_policy_controller
{

/// How an image becomes a tensor. All optional, see docs/deploy_yaml.md.
struct ImageOptions
{
  std::vector<int> crop{0, 0, 0, 0};  ///< pixels to cut off: top, bottom, left, right
  int height{0}, width{0};            ///< size after resizing. 0: no resizing
  bool bilinear{false};               ///< otherwise the nearest pixel
  bool channels_first{true};
  bool bgr{false};                    ///< order of the colour channels in the tensor
  double invalid{0.0};                ///< replaces NaN, infinity, and 0 in depth images (no measurement)
  size_t channels{1};
  explicit ImageOptions(const YAML::Node & node = {});
  void convert(const sensor_msgs::msg::Image & image, std::vector<double> & out) const;  ///< throws if unsupported
};

/// Keeps the newest numbers of a ROS topic of ANY message type, without code for that type.
///
/// `fields` are paths into the message, e.g. "linear.x", "pose.pose.position.z", "ranges", "data", "position[3]".
/// A path that ends at an array gives all its values. Messages with a different number of values are ignored.
class TopicInput
{
public:
  TopicInput(
    rclcpp_lifecycle::LifecycleNode & node, const std::string & topic, const std::string & type,
    const std::vector<std::string> & fields, size_t size, bool reliable);
  TopicInput(
    rclcpp_lifecycle::LifecycleNode & node, const std::string & topic, const ImageOptions & image, size_t size,
    bool reliable);

  /// Copy the newest values and when they arrived. Nothing changes if no message has come yet.
  void read(std::vector<double> & out, rclcpp::Time & stamp);

  void restart_statistics();
  std::string statistics();  ///< how often data came since then, e.g. "29.8 per second, longest gap 0.07 s"

private:
  /// Shared with the callback, which may still be running in another thread while this object is deleted.
  struct Buffer
  {
    rclcpp::Logger logger;
    std::string topic;
    size_t size;
    rclcpp::Clock steady{RCL_STEADY_TIME};
    std::mutex mutex;
    std::vector<double> values;
    rclcpp::Time stamp{0, 0, RCL_STEADY_TIME};  ///< when it arrived, on this computer's clock
    rclcpp::Time begin{0, 0, RCL_STEADY_TIME};  ///< of the statistics
    size_t count{0};
    double longest_gap{0.0};
    Buffer(const rclcpp::Logger & l, const std::string & t, size_t s)
    : logger(l), topic(t), size(s) {}
    void store(std::vector<double> && v);
  };
  std::shared_ptr<Buffer> buffer_;
  rclcpp::SubscriptionBase::SharedPtr subscription_;
};

}  // namespace go1_policy_controller
