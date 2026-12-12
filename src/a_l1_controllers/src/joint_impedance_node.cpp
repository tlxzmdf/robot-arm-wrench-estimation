#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "a_l1_msgs/msg/al1_joint_command.hpp"
#include "kdl/chain.hpp"
#include "kdl/chaindynparam.hpp"
#include "kdl/jntarray.hpp"
#include "kdl_parser/kdl_parser.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/string.hpp"

using namespace std::chrono_literals;

class JointImpedanceNode : public rclcpp::Node
{
public:
  JointImpedanceNode()
  : Node("joint_impedance_node")
  {
    q_des_ = declare_parameter<std::vector<double>>(
      "q_des",
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});

    dq_des_ = declare_parameter<std::vector<double>>(
      "dq_des",
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});

    kp_ = declare_parameter<std::vector<double>>(
      "kp",
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});

    kd_ = declare_parameter<std::vector<double>>(
      "kd",
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});

    ki_ = declare_parameter<std::vector<double>>(
      "ki",
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});

    integral_torque_limit_ = declare_parameter<std::vector<double>>(
      "integral_torque_limit",
      {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});

    integral_activation_error_ =
      declare_parameter<double>("integral_activation_error", 0.2);
    integral_dead_zone_ =
      declare_parameter<double>("integral_dead_zone", 0.03);
    joint_state_timeout_ =
      declare_parameter<double>("joint_state_timeout", 0.1);

    const double publish_rate =
      declare_parameter<double>("publish_rate", 200.0);

    const std::string description_share =
      ament_index_cpp::get_package_share_directory(
        "a_l1_description");

    urdf_path_ = declare_parameter<std::string>(
      "urdf_path",
      description_share + "/urdf/a_l1_sim.urdf");

    initialize_gravity_model();

    joint_state_sub_ =
      create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states",
        rclcpp::SensorDataQoS(),
        std::bind(
          &JointImpedanceNode::joint_state_callback,
          this,
          std::placeholders::_1));

    arm_state_sub_ =
      create_subscription<std_msgs::msg::String>(
        "/a_l1_real_robot/state",
        rclcpp::QoS(1).reliable().transient_local(),
        std::bind(
          &JointImpedanceNode::arm_state_callback,
          this,
          std::placeholders::_1));

    command_pub_ =
      create_publisher<a_l1_msgs::msg::Al1JointCommand>(
        "/a_l1/joint_command",
        rclcpp::QoS(10));

    const auto period =
      std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(1.0 / publish_rate));

    timer_ = create_wall_timer(
      period,
      std::bind(
        &JointImpedanceNode::publish_command,
        this));

    RCLCPP_INFO(
      get_logger(),
      "Joint impedance node started.");
  }

private:
  void initialize_gravity_model()
  {
    KDL::Tree tree;

    if (!kdl_parser::treeFromFile(urdf_path_, tree)) {
      RCLCPP_ERROR(
        get_logger(),
        "Could not parse URDF: %s",
        urdf_path_.c_str());
      return;
    }

    if (!tree.getChain("base_link", "link6", gravity_chain_)) {
      RCLCPP_ERROR(
        get_logger(),
        "Could not create KDL chain from base_link to link6.");
      return;
    }

    gravity_solver_ =
      std::make_unique<KDL::ChainDynParam>(
        gravity_chain_,
        KDL::Vector(0.0, 0.0, -9.81));

    gravity_model_ready_ = true;

    RCLCPP_INFO(
      get_logger(),
      "Gravity model initialized.");

    RCLCPP_INFO(
      get_logger(),
      "Gravity chain: %u segments, %u joints.",
      gravity_chain_.getNrOfSegments(),
      gravity_chain_.getNrOfJoints());
  }

  void joint_state_callback(
    const sensor_msgs::msg::JointState::SharedPtr message)
  {
    for (size_t i = 0; i < message->name.size(); ++i) {
      for (size_t j = 0; j < 6; ++j) {
        if (message->name[i] == "joint" + std::to_string(j + 1)) {
          if (i < message->position.size()) {
            q_[j] = message->position[i];
          }

          if (i < message->velocity.size()) {
            dq_[j] = message->velocity[i];
          }

          joint_received_[j] = true;
        }
      }
    }

    have_joint_state_ = true;
    last_joint_state_time_ = now();
  }

  void arm_state_callback(const std_msgs::msg::String::SharedPtr message)
  {
    const bool armed = message->data == "ARMED";
    if (arm_is_armed_ && !armed) {
      reset_integral();
      RCLCPP_INFO(get_logger(), "Integral controller reset: robot is no longer ARMED.");
    }
    arm_is_armed_ = armed;
  }

  std::array<double, 6> gravity_torque()
  {
    std::array<double, 6> torque{
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (!gravity_model_ready_) {
      return torque;
    }

    KDL::JntArray q(6);
    KDL::JntArray gravity(6);

    for (size_t i = 0; i < 6; ++i) {
      q(i) = q_[i];
    }

    const int result =
      gravity_solver_->JntToGravity(q, gravity);

    if (result != 0) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(),
        *get_clock(),
        2000,
        "KDL gravity calculation failed: code=%d, reason=%s",
        result,
        gravity_solver_->strError(result));

      return torque;
    }

    for (size_t i = 0; i < 6; ++i) {
      torque[i] = 1.0*gravity(i);
    }

    return torque;
  }

  void publish_command()
  {
    if (!have_joint_state_) {
      return;
    }

    for (const bool received : joint_received_) {
      if (!received) {
        return;
      }
    }

    if (q_des_.size() != 6 ||
        dq_des_.size() != 6 ||
        kp_.size() != 6 ||
        kd_.size() != 6 ||
        ki_.size() != 6 ||
        integral_torque_limit_.size() != 6) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(),
        *get_clock(),
        2000,
        "All command and integral arrays must contain six values.");

      return;
    }

    if (!integral_parameters_valid()) {
      reset_integral();
      return;
    }

    const auto gravity = gravity_torque();
    const auto integral_torque = update_integral_torque();

    a_l1_msgs::msg::Al1JointCommand command;
    command.header.stamp = now();

    for (size_t i = 0; i < 6; ++i) {
      command.q_des[i] = q_des_[i];
      command.dq_des[i] = dq_des_[i];
      command.kp[i] = kp_[i];
      command.kd[i] = kd_[i];
      command.tau_ff[i] = gravity[i] + integral_torque[i];
    }

    command_pub_->publish(command);
  }

  bool integral_parameters_valid()
  {
    if (!std::isfinite(integral_activation_error_) ||
      integral_activation_error_ <= 0.0 ||
      !std::isfinite(integral_dead_zone_) ||
      integral_dead_zone_ < 0.0 ||
      integral_dead_zone_ >= integral_activation_error_ ||
      !std::isfinite(joint_state_timeout_) ||
      joint_state_timeout_ <= 0.0)
    {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "integral_dead_zone must be finite, nonnegative, and smaller than "
        "integral_activation_error; other integral timing parameters must be finite and positive.");
      return false;
    }

    for (size_t i = 0; i < 6; ++i) {
      if (!std::isfinite(ki_[i]) || ki_[i] < 0.0 ||
        !std::isfinite(integral_torque_limit_[i]) || integral_torque_limit_[i] < 0.0)
      {
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "ki and integral_torque_limit values must be finite and nonnegative.");
        return false;
      }
    }
    return true;
  }

  std::array<double, 6> update_integral_torque()
  {
    std::array<double, 6> torque{};
    const auto steady_now = std::chrono::steady_clock::now();

    bool all_errors_within_limit = true;
    for (size_t i = 0; i < 6; ++i) {
      if (std::abs(q_des_[i] - q_[i]) > integral_activation_error_) {
        all_errors_within_limit = false;
        break;
      }
    }

    const bool feedback_is_fresh =
      have_joint_state_ &&
      (now() - last_joint_state_time_).seconds() >= 0.0 &&
      (now() - last_joint_state_time_).seconds() <= joint_state_timeout_;
    const bool gate_open = arm_is_armed_ && feedback_is_fresh && all_errors_within_limit;

    if (!gate_open) {
      if (integral_gate_open_) {
        RCLCPP_INFO(
          get_logger(),
          "Integral controller disabled and reset (armed=%s, feedback_fresh=%s, errors_within_limit=%s).",
          arm_is_armed_ ? "true" : "false",
          feedback_is_fresh ? "true" : "false",
          all_errors_within_limit ? "true" : "false");
      }
      reset_integral();
      last_integral_update_ = steady_now;
      return torque;
    }

    if (!integral_gate_open_) {
      reset_integral();
      integral_gate_open_ = true;
      last_integral_update_ = steady_now;
      RCLCPP_INFO(
        get_logger(),
        "Integral controller enabled: robot is ARMED and all joint errors are within %.3f rad.",
        integral_activation_error_);
      return torque;
    }

    const double dt =
      std::chrono::duration<double>(steady_now - last_integral_update_).count();
    last_integral_update_ = steady_now;
    if (!std::isfinite(dt) || dt <= 0.0 || dt > joint_state_timeout_) {
      reset_integral();
      return torque;
    }

    for (size_t i = 0; i < 6; ++i) {
      const double position_error = q_des_[i] - q_[i];
      if (std::abs(position_error) < integral_dead_zone_) {
        integral_error_[i] = 0.0;
        torque[i] = 0.0;
        continue;
      }

      integral_error_[i] += position_error * dt;
      const double requested_torque = ki_[i] * integral_error_[i];
      torque[i] = std::clamp(
        requested_torque,
        -integral_torque_limit_[i],
        integral_torque_limit_[i]);

      if (ki_[i] > 0.0 && torque[i] != requested_torque) {
        integral_error_[i] = torque[i] / ki_[i];
      }
    }
    return torque;
  }

  void reset_integral()
  {
    integral_error_.fill(0.0);
    integral_gate_open_ = false;
  }

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr
    joint_state_sub_;

  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr
    arm_state_sub_;

  rclcpp::Publisher<a_l1_msgs::msg::Al1JointCommand>::SharedPtr
    command_pub_;

  rclcpp::TimerBase::SharedPtr timer_;

  std::array<double, 6> q_{};
  std::array<double, 6> dq_{};
  std::array<bool, 6> joint_received_{};
  std::array<double, 6> integral_error_{};

  bool have_joint_state_{false};
  bool arm_is_armed_{false};
  bool integral_gate_open_{false};

  rclcpp::Time last_joint_state_time_;
  std::chrono::steady_clock::time_point last_integral_update_{};

  std::vector<double> q_des_;
  std::vector<double> dq_des_;
  std::vector<double> kp_;
  std::vector<double> kd_;
  std::vector<double> ki_;
  std::vector<double> integral_torque_limit_;

  double integral_activation_error_{0.2};
  double integral_dead_zone_{0.03};
  double joint_state_timeout_{0.1};

  std::string urdf_path_;

  // This chain must live longer than gravity_solver_.
  KDL::Chain gravity_chain_;
  std::unique_ptr<KDL::ChainDynParam> gravity_solver_;

  bool gravity_model_ready_{false};
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);

  rclcpp::spin(
    std::make_shared<JointImpedanceNode>());

  rclcpp::shutdown();

  return 0;
}
