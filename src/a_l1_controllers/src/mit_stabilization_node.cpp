#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "a_l1_controllers/kinematics.hpp"
#include "a_l1_msgs/msg/al1_joint_command.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/string.hpp"

// Joint-space form of the tuned MIT stabilizer in
// arm/windylab_ws/src/arm-platform/src/controller/mit_stabilization_controller.cc.
// The motor still closes the position loop. This node only supplies the
// setpoint, the tuned kp/kd, and a gravity feed-forward.

namespace
{
constexpr std::size_t kJointCount = 6;
const char * kJointNames[kJointCount] = {
  "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"};

std::array<double, kJointCount> read_six(
  rclcpp::Node & node,
  const std::string & name,
  const std::array<double, kJointCount> & fallback)
{
  const std::vector<double> values = node.declare_parameter<std::vector<double>>(
    name, std::vector<double>(fallback.begin(), fallback.end()));
  if (values.size() != kJointCount) {
    throw std::runtime_error(name + " must contain six values");
  }
  std::array<double, kJointCount> output{};
  for (std::size_t joint = 0; joint < kJointCount; ++joint) {
    if (!std::isfinite(values[joint])) {
      throw std::runtime_error(name + " must be finite");
    }
    output[joint] = values[joint];
  }
  return output;
}
}  // namespace

class MitStabilizationNode : public rclcpp::Node
{
public:
  MitStabilizationNode()
  : Node("mit_stabilization_node")
  {
    q_des_ = read_six(*this, "q_des", {});
    kp_ = read_six(*this, "kp", {60.0, 60.0, 60.0, 2.5, 2.5, 2.5});
    kd_ = read_six(*this, "kd", {2.2, 2.2, 2.2, 0.45, 0.45, 0.45});
    torque_limit_ = read_six(*this, "torque_limit", {9.0, 9.0, 9.0, 1.6, 1.6, 1.6});
    lower_limit_ = read_six(*this, "lower_limit", {-4.0, -3.14, -1.57, -4.0, -2.0, -4.0});
    upper_limit_ = read_six(*this, "upper_limit", {4.0, 1.57, 1.57, 4.0, 2.0, 4.0});
    approach_duration_ = declare_parameter<double>("approach_duration", 2.0);
    joint_state_timeout_ = declare_parameter<double>("joint_state_timeout", 0.1);
    const double publish_rate = declare_parameter<double>("publish_rate", 100.0);
    const std::string description_share =
      ament_index_cpp::get_package_share_directory("a_l1_description");
    const std::string urdf_path = declare_parameter<std::string>(
      "urdf_path", description_share + "/urdf/a_l1_sim.urdf");
    const std::string tip_frame = declare_parameter<std::string>("tip_frame", "tool");

    if (approach_duration_ <= 0.0 || publish_rate <= 0.0) {
      throw std::runtime_error("approach_duration and publish_rate must be positive");
    }
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      if (kp_[joint] < 0.0 || kd_[joint] < 0.0 || torque_limit_[joint] <= 0.0) {
        throw std::runtime_error("kp and kd must be nonnegative and torque_limit positive");
      }
      q_des_[joint] = std::clamp(q_des_[joint], lower_limit_[joint], upper_limit_[joint]);
    }

    kinematics_ = std::make_unique<a_l1_controllers::ArmKinematics>(urdf_path, tip_frame);

    joint_state_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::SensorDataQoS(),
      std::bind(&MitStabilizationNode::on_joint_state, this, std::placeholders::_1));
    state_sub_ = create_subscription<std_msgs::msg::String>(
      "/a_l1_real_robot/state",
      rclcpp::QoS(1).reliable().transient_local(),
      std::bind(&MitStabilizationNode::on_arm_state, this, std::placeholders::_1));
    command_pub_ = create_publisher<a_l1_msgs::msg::Al1JointCommand>(
      "/a_l1/joint_command", rclcpp::SensorDataQoS().keep_last(10));
    timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / publish_rate),
      std::bind(&MitStabilizationNode::on_timer, this));

    RCLCPP_INFO(
      get_logger(),
      "MIT stabilization ready: kp=[%.1f %.1f %.1f %.2f %.2f %.2f] "
      "kd=[%.2f %.2f %.2f %.2f %.2f %.2f]",
      kp_[0], kp_[1], kp_[2], kp_[3], kp_[4], kp_[5],
      kd_[0], kd_[1], kd_[2], kd_[3], kd_[4], kd_[5]);
  }

private:
  void on_joint_state(const sensor_msgs::msg::JointState::SharedPtr message)
  {
    std::array<int, kJointCount> index{};
    index.fill(-1);
    for (std::size_t i = 0; i < message->name.size(); ++i) {
      for (std::size_t joint = 0; joint < kJointCount; ++joint) {
        if (message->name[i] == kJointNames[joint]) {
          index[joint] = static_cast<int>(i);
        }
      }
    }
    if (std::any_of(index.begin(), index.end(), [](int value) {return value < 0;})) {
      return;
    }
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const auto sample = static_cast<std::size_t>(index[joint]);
      if (sample >= message->position.size() || !std::isfinite(message->position[sample])) {
        return;
      }
      measured_[joint] = message->position[sample];
    }
    last_feedback_time_ = now();
    have_feedback_ = true;
  }

  void on_arm_state(const std_msgs::msg::String::SharedPtr message)
  {
    armed_ = message->data == "ARMED";
  }

  void on_timer()
  {
    if (!have_feedback_) {
      return;
    }
    if ((now() - last_feedback_time_).seconds() > joint_state_timeout_) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Joint state is stale. Continuing to command the preset position.");
    }

    if (!armed_) {
      anchor_ = measured_;
      approaching_ = false;
      holding_ = false;
    } else if (!approaching_) {
      anchor_ = measured_;
      approach_start_ = now();
      approaching_ = true;
      RCLCPP_INFO(get_logger(), "Armed. Approaching the preset joint position.");
    }

    double blend = 0.0;
    double blend_rate = 0.0;
    if (approaching_) {
      const double elapsed = (now() - approach_start_).seconds();
      const double u = std::clamp(elapsed / approach_duration_, 0.0, 1.0);
      blend = u * u * (3.0 - 2.0 * u);
      blend_rate = (6.0 * u - 6.0 * u * u) / approach_duration_;
      if (u >= 1.0 && !holding_) {
        holding_ = true;
        RCLCPP_INFO(get_logger(), "Holding the preset joint position.");
      }
    }

    Eigen::VectorXd measured(static_cast<Eigen::Index>(kJointCount));
    a_l1_msgs::msg::Al1JointCommand command;
    command.header.stamp = now();
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const double q_des = std::clamp(
        anchor_[joint] + blend * (q_des_[joint] - anchor_[joint]),
        lower_limit_[joint], upper_limit_[joint]);
      const double dq_des = approaching_ && blend < 1.0 ?
        (q_des_[joint] - anchor_[joint]) * blend_rate : 0.0;
      measured(static_cast<Eigen::Index>(joint)) = measured_[joint];
      command.q_des[joint] = q_des;
      command.dq_des[joint] = dq_des;
      command.kp[joint] = kp_[joint];
      command.kd[joint] = kd_[joint];
    }

    Eigen::VectorXd gravity = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(kJointCount));
    try {
      gravity = kinematics_->gravity(measured);
    } catch (const std::exception & error) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Gravity feed-forward unavailable: %s", error.what());
    }
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const double tau = std::isfinite(gravity(static_cast<Eigen::Index>(joint))) ?
        gravity(static_cast<Eigen::Index>(joint)) : 0.0;
      command.tau_ff[joint] = std::clamp(tau, -torque_limit_[joint], torque_limit_[joint]);
    }
    command_pub_->publish(command);
  }

  std::array<double, kJointCount> q_des_{};
  std::array<double, kJointCount> kp_{};
  std::array<double, kJointCount> kd_{};
  std::array<double, kJointCount> torque_limit_{};
  std::array<double, kJointCount> lower_limit_{};
  std::array<double, kJointCount> upper_limit_{};
  std::array<double, kJointCount> measured_{};
  std::array<double, kJointCount> anchor_{};
  double approach_duration_{2.0};
  double joint_state_timeout_{0.1};
  bool have_feedback_{false};
  bool armed_{false};
  bool approaching_{false};
  bool holding_{false};
  rclcpp::Time last_feedback_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time approach_start_{0, 0, RCL_ROS_TIME};
  std::unique_ptr<a_l1_controllers::ArmKinematics> kinematics_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr state_sub_;
  rclcpp::Publisher<a_l1_msgs::msg::Al1JointCommand>::SharedPtr command_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<MitStabilizationNode>());
  rclcpp::shutdown();
  return 0;
}
