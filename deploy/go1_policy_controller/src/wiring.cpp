// Copyright (c) 2026, The go1_offroad authors.
// SPDX-License-Identifier: BSD-3-Clause
#include "go1_policy_controller/wiring.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace go1_policy_controller
{
namespace
{
constexpr double kInf = std::numeric_limits<double>::infinity();
using Strings = std::vector<std::string>;

[[noreturn]] void fail(const std::string & what) {throw std::runtime_error(what);}

/// A typing mistake in a setting must never be ignored.
void check_keys(const YAML::Node & node, const std::set<std::string> & allowed, const std::string & where)
{
  if (node && !node.IsNull() && !node.IsMap()) {fail(where + " must be a list of 'name: value' entries");}
  for (const auto & entry : node) {
    const auto key = entry.first.as<std::string>();
    if (!allowed.count(key)) {
      std::string list;
      for (const auto & a : allowed) {list += " " + a;}
      fail("unknown setting '" + key + "' in " + where + ". Possible:" + list);
    }
  }
}

/// A part of the settings. Empty if it is not there (yaml-cpp would throw when looking into a missing one).
YAML::Node part(const YAML::Node & node, const std::string & key)
{
  return node[key] && !node[key].IsNull() ? YAML::Node(node[key]) : YAML::Node(YAML::NodeType::Map);
}

Strings strings(const YAML::Node & node) {return node.IsSequence() ? node.as<Strings>() : Strings{node.as<std::string>()};}

std::string shape_text(const Tensor & t)
{
  std::string s = "[";
  for (size_t i = 0; i < t.shape.size(); ++i) {s += (i ? ", " : "") + std::to_string(t.shape[i]);}
  return s + "]";
}

std::string title(const Tensor & t)
{
  return t.name + " " + shape_text(t) + (t.kind.empty() ? "" : " (" + t.kind + ")");
}
}  // namespace

Wiring::Wiring(
  rclcpp_lifecycle::LifecycleNode & node, const LeappPolicy & policy, const YAML::Node & deploy,
  const Defaults & defaults)
: joints(defaults.joints), start_tolerance(defaults.start_tolerance), blend_time(defaults.blend_time),
  max_tilt(defaults.max_tilt)
{
  check_keys(deploy, {"inputs", "outputs", "start", "gains", "safety", "joint_names", "inference"}, "deploy.yaml");
  if (deploy["joint_names"]) {renamed_ = deploy["joint_names"].as<std::map<std::string, std::string>>();}

  // The controller itself needs these, whatever the policy reads.
  for (const auto & joint : joints) {position_states.push_back(state(joint + "/position"));}
  const char * axes[] = {"x", "y", "z", "w"};
  for (size_t i = 0; i < 4; ++i) {orientation_states[i] = state(defaults.imu + "/orientation." + axes[i]);}

  // Start pose and gains
  const auto s = part(deploy, "start"), safety = part(deploy, "safety"), gains = part(deploy, "gains");
  check_keys(s, {"pose", "tolerance", "blend_time", "kp", "kd"}, "start");
  YAML::Node pose = s["pose"] ? YAML::Clone(s["pose"]) : YAML::Node(YAML::NodeType::Map);
  if (pose.IsMap()) {
    for (const auto & [name, value] : defaults.start_pose) {if (!pose[name]) {pose[name] = value;}}
  }
  start[kPosition] = values(pose, joints, joints.size(), 0.0);
  start[kVelocity] = start[kEffort] = std::vector<double>(joints.size(), 0.0);
  start[kKp] = values(s["kp"], joints, joints.size(), defaults.start_kp);
  start[kKd] = values(s["kd"], joints, joints.size(), defaults.start_kd);
  if (s["tolerance"]) {start_tolerance = s["tolerance"].as<double>();}
  if (s["blend_time"]) {blend_time = s["blend_time"].as<double>();}
  check_keys(safety, {"max_tilt"}, "safety");
  if (safety["max_tilt"]) {max_tilt = safety["max_tilt"].as<double>();}

  // Connections. Collect all problems, so that one attempt shows everything that is missing.
  std::string problems;
  std::set<std::string> known;
  const auto connect = [&](const char * section, const std::vector<Tensor *> & tensors, const auto & add) {
      const auto entries = part(deploy, section);
      for (auto * t : tensors) {
        YAML::Node entry(YAML::NodeType::Map);
        for (const auto & key : {t->kind, t->name}) {  // an entry for the name wins over one for the kind
          if (!key.empty() && entries[key]) {
            entry.reset(entries[key]);
            known.insert(std::string(section) + "." + key);
          }
        }
        try {
          add(*t, entry);
        } catch (const std::exception & e) {
          problems += "\n  - " + std::string(section) + ": " + title(*t) + ": " + e.what();
        }
      }
      for (const auto & entry : entries) {
        const auto key = entry.first.as<std::string>();
        if (!known.count(std::string(section) + "." + key)) {
          problems += "\n  - " + std::string(section) + ": the policy has nothing called '" + key + "'";
        }
      }
    };
  connect("inputs", policy.external_inputs(), [&](Tensor & t, const YAML::Node & e) {add_input(node, t, e, defaults);});
  connect("outputs", policy.external_outputs(), [&](Tensor & t, const YAML::Node & e) {add_output(node, t, e);});

  // What the policy leaves open: gains from deploy.yaml. Never the driver's defaults without saying so.
  std::array<std::vector<bool>, kCommands> has;
  for (auto & h : has) {h.assign(joints.size(), false);}
  for (const auto & o : outputs) {
    for (const auto j : o.joints) {
      if (has[o.command][j]) {problems += "\n  - two outputs command " + joints[j] + "/" + kCommandNames[o.command];}
      has[o.command][j] = true;
    }
  }
  base = start;
  check_keys(gains, {"kp", "kd"}, "gains");
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto kp = values(gains["kp"], joints, joints.size(), nan);
  const auto kd = values(gains["kd"], joints, joints.size(), nan);
  bool moves = false;
  for (size_t j = 0; j < joints.size(); ++j) {
    const bool position = has[kPosition][j], velocity = has[kVelocity][j], effort = has[kEffort][j];
    if (!position && !velocity && !effort) {continue;}  // the policy leaves this joint alone: keep the start pose
    moves = true;
    base[kKp][j] = std::isfinite(kp[j]) ? kp[j] : 0.0;
    base[kKd][j] = std::isfinite(kd[j]) ? kd[j] : 0.0;
    const bool need_kp = position && !has[kKp][j] && !std::isfinite(kp[j]);
    const bool need_kd = (position || velocity) && !has[kKd][j] && !std::isfinite(kd[j]);
    if (need_kp || need_kd) {
      problems += "\n  - the bundle has no motor gains for " + joints[j] +
        ". Add the ones used in training:  gains: {kp: ..., kd: ...}";
      break;
    }
  }
  if (!moves) {problems += "\n  - no output moves a joint";}
  if (!problems.empty()) {fail("This policy is not fully connected. Edit deploy.yaml next to it:" + problems);}
}

size_t Wiring::state(const std::string & name)
{
  const auto it = std::find(state_names.begin(), state_names.end(), name);
  if (it != state_names.end()) {return static_cast<size_t>(it - state_names.begin());}
  state_names.push_back(name);
  return state_names.size() - 1;
}

std::string Wiring::robot_name(const std::string & joint) const
{
  const auto it = renamed_.find(joint);
  return it == renamed_.end() ? joint : it->second;
}

/// One number for all, a list with one number each, or numbers by name: {hip: 0.0, thigh: 0.9, FL_calf_joint: -1.8}.
std::vector<double> Wiring::values(
  const YAML::Node & node, const Strings & names, size_t size, double otherwise) const
{
  std::vector<double> out(size, otherwise);
  if (!node || node.IsNull()) {return out;}
  if (node.IsScalar()) {
    std::fill(out.begin(), out.end(), node.as<double>());
  } else if (node.IsSequence()) {
    if (node.size() != size) {
      fail("a list has " + std::to_string(node.size()) + " numbers, needed are " + std::to_string(size));
    }
    out = node.as<std::vector<double>>();
  } else {
    if (names.size() != size) {fail("numbers by name need a tensor with element names");}
    for (const bool exact : {false, true}) {  // the full name wins over a part of it
      for (const auto & entry : node) {
        const auto key = entry.first.as<std::string>();
        bool found = false;
        for (size_t i = 0; i < size; ++i) {
          const bool same = names[i] == key;
          if (same || names[i].find(key) != std::string::npos) {
            found = true;
            if (same == exact) {out[i] = entry.second.as<double>();}
          }
        }
        if (!found) {fail("'" + key + "' matches no name");}
      }
    }
  }
  return out;
}

Transform Wiring::transform(const YAML::Node & node, const Strings & names, size_t size) const
{
  Transform t;
  t.scale = values(node["scale"], names, size, 1.0);
  t.offset = values(node["offset"], names, size, 0.0);
  t.low = values(node["min"], names, size, -kInf);
  t.high = values(node["max"], names, size, kInf);
  if (node["limit"]) {
    t.high = values(node["limit"], names, size, kInf);
    for (size_t i = 0; i < size; ++i) {t.low[i] = -t.high[i];}
  }
  for (size_t i = 0; i < size; ++i) {if (!(t.low[i] <= t.high[i])) {fail("min is larger than max");}}
  return t;
}

void Wiring::add_input(
  rclcpp_lifecycle::LifecycleNode & node, Tensor & t, const YAML::Node & entry, const Defaults & defaults)
{
  check_keys(
    entry, {"interfaces", "topic", "type", "fields", "image", "constant", "scale", "offset", "limit", "min", "max",
      "timeout", "on_timeout", "default", "reliable"}, t.name);
  const size_t n = t.size();
  const auto & names = t.elements;
  InputWire w;
  w.tensor = &t;
  w.values.assign(n, 0.0);
  w.fallback = values(entry["default"], names, n, 0.0);
  w.transform = transform(entry, names, n);
  w.timeout = entry["timeout"] ? entry["timeout"].as<double>() : defaults.command_timeout;
  if (entry["on_timeout"]) {
    const auto text = entry["on_timeout"].as<std::string>();
    using On = InputWire::OnTimeout;
    if (text != "default" && text != "hold" && text != "damp") {fail("on_timeout must be default, hold or damp");}
    w.on_timeout = text == "default" ? On::kDefault : text == "hold" ? On::kHold : On::kDamp;
  }
  Strings interfaces;
  std::string from;
  const bool velocity_command = t.kind == "command/body/velocity" && n == 3;
  const bool use_topic = entry["topic"] || entry["type"] || entry["fields"] || entry["image"];
  if ((entry["interfaces"] ? 1 : 0) + (entry["constant"] ? 1 : 0) + (use_topic ? 1 : 0) > 1) {
    fail("give only one of: interfaces, topic, constant");
  }
  if (entry["interfaces"]) {
    for (const auto & pattern : strings(entry["interfaces"])) {
      const auto at = pattern.find("{joint}");
      if (at == std::string::npos) {interfaces.push_back(pattern); continue;}
      if (names.empty()) {fail("{joint} needs joint names, but the bundle has none. List the interfaces one by one");}
      for (const auto & name : names) {interfaces.push_back(std::string(pattern).replace(at, 7, robot_name(name)));}
    }
  } else if (entry["constant"]) {
    w.values = values(entry["constant"], names, n, 0.0);
    from = "constant";
  } else if (use_topic || velocity_command) {
    const bool reliable = entry["reliable"] && entry["reliable"].as<bool>();
    w.topic_name = entry["topic"] ? entry["topic"].as<std::string>() : velocity_command ? defaults.command_topic : "";
    if (w.topic_name.empty()) {fail("topic is missing");}
    if (entry["image"]) {
      if (entry["type"] || entry["fields"]) {fail("image needs no type and no fields");}
      ImageOptions image(entry["image"]);
      if (t.shape.size() < 2) {fail("an image needs a tensor with height and width");}
      const auto & s = t.shape;
      const size_t d = s.size();
      if (d == 2 || (d == 3 && s[0] == 1)) {  // [H, W] or [1, H, W]
        image.channels = 1;
        if (!image.height) {image.height = s[d - 2]; image.width = s[d - 1];}
      } else {
        image.channels = image.channels_first ? s[d - 3] : s[d - 1];
        if (!image.height) {
          image.height = image.channels_first ? s[d - 2] : s[d - 3];
          image.width = image.channels_first ? s[d - 1] : s[d - 2];
        }
      }
      if (static_cast<size_t>(image.height) * image.width * image.channels != n) {
        fail("image size does not match the tensor. Check resize and layout (chw or hwc)");
      }
      w.topic = std::make_unique<TopicInput>(node, w.topic_name, image, n, reliable);
      from = "image " + std::to_string(image.height) + "x" + std::to_string(image.width) + " from ";
    } else {
      std::string type = entry["type"] ? entry["type"].as<std::string>() : "";
      Strings fields = entry["fields"] ? strings(entry["fields"]) : Strings{};
      if (type.empty()) {type = velocity_command ? "geometry_msgs/msg/Twist" : "std_msgs/msg/Float32MultiArray";}
      if (fields.empty() && velocity_command && type.rfind("geometry_msgs/msg/Twist", 0) == 0) {
        const std::string stamped = type == "geometry_msgs/msg/TwistStamped" ? "twist." : "";
        const std::map<std::string, std::string> known = {
          {"lin_vel_x", "linear.x"}, {"lin_vel_y", "linear.y"}, {"ang_vel_z", "angular.z"}};
        for (const auto & name : names.empty() ? Strings{"lin_vel_x", "lin_vel_y", "ang_vel_z"} : names) {
          if (!known.count(name)) {fail("unknown velocity command '" + name + "'. Give the message's fields");}
          fields.push_back(stamped + known.at(name));
        }
      }
      if (fields.empty() && type.find("MultiArray") != std::string::npos) {fields = {"data"};}
      if (fields.empty()) {fail("fields is missing, for example  fields: [pose.position.z]");}
      w.topic = std::make_unique<TopicInput>(node, w.topic_name, type, fields, n, reliable);
      from = type + " from ";
    }
    from += node.get_node_topics_interface()->resolve_topic_name(w.topic_name);
    // Walking commands are always limited, unless deploy.yaml says otherwise.
    if (velocity_command && !entry["limit"] && !entry["min"] && !entry["max"]) {
      w.transform.high = defaults.max_command;
      for (size_t i = 0; i < n; ++i) {w.transform.low[i] = -w.transform.high[i];}
    }
  } else if (t.kind.rfind("state/joint/", 0) == 0) {
    const auto what = t.kind.substr(12);
    if (what != "position" && what != "velocity" && what != "effort") {fail("give interfaces or a topic");}
    if (names.empty()) {fail("the bundle names no joints. Give interfaces");}
    for (const auto & name : names) {interfaces.push_back(robot_name(name) + "/" + what);}
  } else if (t.kind == "state/body/rotation" && names.size() == 4) {
    for (const auto & name : names) {  // qx, qy, qz, qw in any order
      const char axis = name.back();
      if (std::string("xyzw").find(axis) == std::string::npos) {fail("unknown quaternion element " + name);}
      interfaces.push_back(defaults.imu + "/orientation." + axis);
    }
  } else if (t.kind == "state/body/angular_velocity" && n == 3) {
    for (const char * axis : {"x", "y", "z"}) {interfaces.push_back(defaults.imu + "/angular_velocity." + axis);}
  } else {
    fail(
      "not known where this comes from. Add an entry, for example\n        inputs:\n          " + t.name +
      ": {topic: /my_topic, type: std_msgs/msg/Float32MultiArray, fields: [data], timeout: 0.2, on_timeout: damp}");
  }
  if (!interfaces.empty()) {
    if (interfaces.size() != n) {
      fail(std::to_string(interfaces.size()) + " interfaces for " + std::to_string(n) + " values");
    }
    for (const auto & name : interfaces) {w.states.push_back(state(name));}
    from = "robot: " + interfaces.front() + (n > 1 ? " ... " + interfaces.back() : "");
  }
  summary += "\n  " + title(t) + "  <-  " + from;
  inputs.push_back(std::move(w));
}

void Wiring::add_output(rclcpp_lifecycle::LifecycleNode & node, Tensor & t, const YAML::Node & entry)
{
  check_keys(entry, {"command", "joints", "topic", "ignore", "scale", "offset", "limit", "min", "max"}, t.name);
  const size_t n = t.size();
  if (entry["ignore"] && entry["ignore"].as<bool>()) {
    summary += "\n  " + title(t) + "  ->  ignored";
    return;
  }
  OutputWire w;
  w.tensor = &t;
  if (entry["topic"]) {
    if (entry["command"] || entry["joints"]) {fail("give only one of: command, topic");}
    const auto name = entry["topic"].as<std::string>();
    w.transform = transform(entry, t.elements, n);
    w.topic = node.create_publisher<std_msgs::msg::Float32MultiArray>(name, rclcpp::QoS(1));
    summary += "\n  " + title(t) + "  ->  topic " + w.topic->get_topic_name();
  } else {
    static const std::map<std::string, std::string> kinds = {
      {"target/joint/position", "position"}, {"target/joint/velocity", "velocity"}, {"target/joint/effort", "effort"},
      {"target/joint/torques", "effort"}, {"kp", "kp"}, {"kd", "kd"}};
    const auto known = kinds.find(t.kind);
    const auto command = entry["command"] ? entry["command"].as<std::string>() :
      known != kinds.end() ? known->second : "";
    const auto it = std::find(kCommandNames.begin(), kCommandNames.end(), command);
    if (it == kCommandNames.end()) {
      fail(
        "not known where this goes. Add an entry, for example\n        outputs:\n          " + t.name +
        ": {command: position}     # or velocity, effort, kp, kd; or {topic: name}; or {ignore: true}");
    }
    w.command = static_cast<Command>(it - kCommandNames.begin());
    Strings names = entry["joints"] ? strings(entry["joints"]) : t.elements;
    if (names.size() != n) {fail("needs one joint name per value:  joints: [...]");}
    w.transform = transform(entry, names, n);
    for (const auto & name : names) {
      const auto j = std::find(joints.begin(), joints.end(), robot_name(name));
      if (j == joints.end()) {fail("the robot has no joint " + name + ". Translate it with  joint_names: {" + name + ": ...}");}
      w.joints.push_back(static_cast<size_t>(j - joints.begin()));
    }
    summary += "\n  " + title(t) + "  ->  " + command + " of " + std::to_string(n) + " joints";
  }
  outputs.push_back(std::move(w));
}

}  // namespace go1_policy_controller
