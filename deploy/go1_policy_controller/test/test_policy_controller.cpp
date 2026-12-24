// Copyright (c) 2026, The go1_offroad authors.
// SPDX-License-Identifier: BSD-3-Clause
//
// Safety behaviour of the controller, with made-up sensor values. Needs GO1_POLICY_BUNDLE=<...>.yaml.
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <thread>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "sensor_msgs/msg/image.hpp"

#include "go1_policy_controller/policy_controller.hpp"
#include "lifecycle_msgs/msg/state.hpp"

using lifecycle_msgs::msg::State;

class Controller : public ::testing::Test
{
protected:
  void SetUp() override
  {
    const auto path = bundle();
    if (path.empty()) {GTEST_SKIP() << "GO1_POLICY_BUNDLE is not set";}
    rclcpp::NodeOptions options = controller_.define_custom_node_options();
    options.parameter_overrides({{"bundle", path}});
    ASSERT_EQ(controller_.init("policy", "", 500, "", options), controller_interface::return_type::OK);
    ASSERT_EQ(controller_.configure().id(), State::PRIMARY_STATE_INACTIVE);

    std::vector<hardware_interface::LoanedStateInterface> states;
    std::vector<hardware_interface::LoanedCommandInterface> commands;
    for (const auto & name : controller_.state_interface_configuration().names) {
      state_[name] = std::make_shared<hardware_interface::StateInterface>(describe(name));
      states.emplace_back(state_[name], nullptr);
      const bool thigh = name.find("thigh_joint/position") != std::string::npos;
      const bool calf = name.find("calf_joint/position") != std::string::npos;
      set(name, thigh ? 0.9 : calf ? -1.8 : name.find("orientation.w") != std::string::npos ? 1.0 : 0.0);
    }
    for (const auto & name : controller_.command_interface_configuration().names) {
      command_[name] = std::make_shared<hardware_interface::CommandInterface>(describe(name));
      commands.emplace_back(command_[name], nullptr);
    }
    controller_.assign_interfaces(std::move(commands), std::move(states));
  }

  virtual std::string bundle() const
  {
    const char * path = std::getenv("GO1_POLICY_BUNDLE");
    return path ? path : "";
  }

  static hardware_interface::InterfaceDescription describe(const std::string & name)
  {
    hardware_interface::InterfaceInfo info;
    info.name = name.substr(name.find('/') + 1);
    info.data_type = "double";
    return {name.substr(0, name.find('/')), info};
  }

  void set(const std::string & name, double v) {ASSERT_TRUE(state_.at(name)->set_value(v));}
  double get(const std::string & name) {return command_.at(name)->get_optional().value();}
  bool activate() {return controller_.get_node()->activate().id() == State::PRIMARY_STATE_ACTIVE;}
  void run(int cycles)
  {
    for (int i = 0; i < cycles; ++i) {
      ASSERT_EQ(
        controller_.update(rclcpp::Time(0), rclcpp::Duration::from_seconds(0.002)),
        controller_interface::return_type::OK);
      while (wait_ && controller_.computing()) {std::this_thread::sleep_for(std::chrono::microseconds(20));}
    }
  }
  bool wait_{true};  // give the network all the time it needs, however busy the test computer is
  void expect_damping()
  {
    for (const auto & [name, handle] : command_) {
      const double v = handle->get_optional().value();
      if (name.find("/position") != std::string::npos) {EXPECT_TRUE(std::isnan(v)) << name;}
      if (name.find("/kp") != std::string::npos) {EXPECT_EQ(v, 0.0) << name;}
      if (name.find("/kd") != std::string::npos) {EXPECT_EQ(v, 1.0) << name;}
    }
  }

  go1_policy_controller::PolicyController controller_;
  std::map<std::string, std::shared_ptr<hardware_interface::StateInterface>> state_;
  std::map<std::string, std::shared_ptr<hardware_interface::CommandInterface>> command_;
};

TEST_F(Controller, RefusesUnlessStandingThenRecovers)
{
  set("FR_calf_joint/position", -2.65);
  EXPECT_FALSE(activate());
  EXPECT_EQ(controller_.get_node()->get_current_state().id(), State::PRIMARY_STATE_INACTIVE);
  set("FR_calf_joint/position", -1.8);
  EXPECT_TRUE(activate());
}

TEST_F(Controller, BlendsFromStandingPoseToTrainedGains)
{
  ASSERT_TRUE(activate());
  run(1);
  EXPECT_NEAR(get("FL_calf_joint/position"), -1.8, 1e-9);
  EXPECT_NEAR(get("FL_calf_joint/kp"), 80.0, 1e-9);
  run(600);
  EXPECT_NEAR(get("FL_calf_joint/kp"), 25.0, 1e-3);
  EXPECT_NEAR(get("FL_calf_joint/kd"), 0.5, 1e-3);
  EXPECT_TRUE(std::isfinite(get("FL_calf_joint/position")));
}

TEST_F(Controller, DampsWhenTiltedAndStaysThere)
{
  ASSERT_TRUE(activate());
  run(600);
  set("imu_sensor/orientation.x", std::sin(0.6));  // 1.2 rad roll
  set("imu_sensor/orientation.w", std::cos(0.6));
  run(1);
  expect_damping();
  set("imu_sensor/orientation.x", 0.0);
  set("imu_sensor/orientation.w", 1.0);
  run(50);
  expect_damping();
}

TEST_F(Controller, DampsOnInvalidSensor)
{
  ASSERT_TRUE(activate());
  run(3);  // not a policy cycle: checked anyway
  set("RL_hip_joint/velocity", std::numeric_limits<double>::quiet_NaN());
  run(1);
  expect_damping();
}

TEST_F(Controller, DampsOnDeactivate)
{
  ASSERT_TRUE(activate());
  run(20);
  controller_.get_node()->deactivate();
  expect_damping();
}

TEST_F(Controller, ClaimsEverythingAndHoldsWhatThePolicyLeavesOpen)
{
  EXPECT_EQ(command_.size(), 60u);
  ASSERT_TRUE(activate());
  run(600);
  EXPECT_EQ(get("FL_calf_joint/velocity"), 0.0);
  EXPECT_EQ(get("FL_calf_joint/effort"), 0.0);
}

TEST_F(Controller, SlowNetworkNeverBlocksAndDampsOnlyAfterSeveralLateSteps)
{
  ASSERT_TRUE(activate());
  wait_ = false;  // 500 cycles take microseconds here, so the network cannot keep up
  const auto begin = std::chrono::steady_clock::now();
  run(1);
  EXPECT_TRUE(std::isfinite(get("FL_calf_joint/position")));
  run(500);
  EXPECT_LT(std::chrono::steady_clock::now() - begin, std::chrono::milliseconds(200));
  expect_damping();
  wait_ = true;
  run(1);
  controller_.get_node()->deactivate();
  ASSERT_TRUE(activate());
  run(20);
  EXPECT_TRUE(std::isfinite(get("FL_calf_joint/position")));
}

/// The made-up policy of make_test_policy.py: camera, foot force, other command, torque output, two networks.
class OtherPolicy : public Controller
{
protected:
  std::string bundle() const override {return std::string(TEST_DATA) + "/camera_torque/camera_torque.yaml";}
  void publish(uint16_t millimetres, const std::string & encoding = "16UC1")
  {
    if (!camera_) {
      node_ = std::make_shared<rclcpp::Node>("sensors");
      camera_ = node_->create_publisher<sensor_msgs::msg::Image>("/camera/depth", rclcpp::SensorDataQoS());
      height_ = node_->create_publisher<geometry_msgs::msg::PoseStamped>("height", 10);
      executor_.add_node(controller_.get_node()->get_node_base_interface());
      for (int i = 0; i < 200 && !(camera_->get_subscription_count() && height_->get_subscription_count()); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    }
    sensor_msgs::msg::Image image;
    image.height = 4;
    image.width = 6;
    image.encoding = encoding;
    image.step = 12;
    image.data.resize(48);
    for (int i = 0; i < 24; ++i) {std::memcpy(&image.data[2 * i], &millimetres, 2);}
    camera_->publish(image);
    geometry_msgs::msg::PoseStamped pose;
    pose.pose.position.z = 0.25;
    height_->publish(pose);
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    while (std::chrono::steady_clock::now() < end) {executor_.spin_some(std::chrono::milliseconds(10));}
  }
  rclcpp::Node::SharedPtr node_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr camera_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr height_;
  rclcpp::executors::SingleThreadedExecutor executor_;
};

TEST_F(OtherPolicy, RefusesWithoutCamera) {EXPECT_FALSE(activate());}

TEST_F(OtherPolicy, RefusesUnusableImage)
{
  publish(1500, "yuv422");
  EXPECT_FALSE(activate());
}

TEST_F(OtherPolicy, ConnectsEverythingByConfig)
{
  publish(1500);
  set("FL_hip_joint/velocity", 2.0);
  ASSERT_TRUE(activate());
  run(1);  // the first step is computed, its result is used in the next cycle
  run(1);
  // 1.5 m + 0.25 m + step 0 (- 0.1 * 2 rad/s). Blending has just begun: 1/500 of the way.
  EXPECT_NEAR(get("RR_calf_joint/effort"), 1.75 * 0.002, 1e-6);
  EXPECT_NEAR(get("FL_hip_joint/effort"), 1.55 * 0.002, 1e-6);
  run(498);  // 100 steps at 100 Hz: the counter reaches 99, the torque its limit
  run(2);
  EXPECT_NEAR(get("RR_calf_joint/effort"), 15.0, 1e-6);
  EXPECT_NEAR(get("RR_calf_joint/kp"), 0.0, 1e-6);   // pure torque control
  EXPECT_NEAR(get("RR_calf_joint/kd"), 0.2, 1e-6);   // from deploy.yaml
}

TEST_F(OtherPolicy, DampsWhenTheCameraStops)
{
  publish(1500);
  ASSERT_TRUE(activate());
  run(10);
  EXPECT_TRUE(std::isfinite(get("FL_hip_joint/effort")));
  std::this_thread::sleep_for(std::chrono::milliseconds(600));
  run(10);
  expect_damping();
}

/// Settings that must be refused, and what the message must mention.
TEST(Settings, MistakesAreRefusedWithAHint)
{
  const std::string data = std::string(TEST_DATA) + "/camera_torque/";
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("settings");
  const go1_policy_controller::LeappPolicy policy(data + "camera_torque.yaml");
  go1_policy_controller::Defaults defaults;
  for (const auto * leg : {"FL", "FR", "RL", "RR"}) {
    for (const auto * part : {"hip", "thigh", "calf"}) {
      defaults.joints.push_back(std::string(leg) + "_" + part + "_joint");
    }
  }
  defaults.imu = "imu_sensor";
  defaults.max_command = {1.0, 0.5, 1.0};
  const auto problem = [&](const std::function<void(YAML::Node &)> & change) {
      auto deploy = YAML::LoadFile(data + "deploy.yaml");
      change(deploy);
      try {
        go1_policy_controller::Wiring wiring(*node, policy, deploy, defaults);
      } catch (const std::exception & e) {return std::string(e.what());}
      return std::string();
    };
  const auto expect = [&](const std::string & text, const std::function<void(YAML::Node &)> & change) {
      const auto message = problem(change);
      EXPECT_NE(message.find(text), std::string::npos) << "expected '" << text << "' in: " << message;
    };
  EXPECT_EQ(problem([](auto &) {}), "");
  expect("body_height", [](auto & d) {d["inputs"].remove("body_height");});
  expect("feet", [](auto & d) {d["inputs"].remove("feet");});
  expect("feet_sum", [](auto & d) {d["outputs"].remove("feet_sum");});
  expect("no field 'pose.position.q'", [](auto & d) {d["inputs"]["body_height"]["fields"][0] = "pose.position.q";});
  expect("timeoutt", [](auto & d) {d["inputs"]["depth"]["timeoutt"] = 1.0;});
  expect("nothing called 'dept'", [](auto & d) {d["inputs"]["dept"]["topic"] = "/x";});
  expect("3 interfaces for 4 values", [](auto & d) {d["inputs"]["feet"]["interfaces"].remove(3);});
  expect("no joint", [](auto & d) {d.remove("joint_names");});
  expect("no motor gains", [](auto & d) {d["outputs"]["torque"]["command"] = "position";});
  expect("image size", [](auto & d) {d["inputs"]["depth"]["image"]["resize"][0] = 5;});
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
