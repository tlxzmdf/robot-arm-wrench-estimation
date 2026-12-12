#include "a_l1_controllers/kinematics.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <a_l1_msgs/msg/al1_joint_command.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace a_l1_controllers
{

class CartesianImpedanceNode : public rclcpp::Node
{
public:
  CartesianImpedanceNode()
  : Node("cartesian_impedance_node")
  {
    const std::string default_urdf =
      ament_index_cpp::get_package_share_directory("a_l1_description") +
      "/urdf/a_l1_sim.urdf";

    const std::string urdf_path = declare_parameter("urdf_path", default_urdf);
    base_frame_ = declare_parameter("base_frame", "base_link");
    tip_frame_ = declare_parameter("tip_frame", "tool");
    const std::string joint_state_topic =
      declare_parameter("joint_state_topic", "/joint_states");
    const std::string desired_pose_topic =
      declare_parameter("desired_pose_topic", "/a_l1/cartesian/desired_pose");
    const std::string desired_twist_topic =
      declare_parameter("desired_twist_topic", "/a_l1/cartesian/desired_twist");
    const std::string command_topic =
      declare_parameter("command_topic", "/a_l1/joint_command");

    control_rate_ = declare_parameter("control_rate", 200.0);
    integration_dt_ = declare_parameter("integration_dt", 0.005);
    joint_state_timeout_ = declare_parameter("joint_state_timeout", 0.1);
    desired_twist_timeout_ = declare_parameter("desired_twist_timeout", 0.1);
    kp_position_ = declare_parameter("kp_position", 3.0);
    kp_orientation_ = declare_parameter("kp_orientation", 0.2);
    kd_linear_ = declare_parameter("kd_linear", 1.0);
    kd_angular_ = declare_parameter("kd_angular", 0.02);
    damping_ = declare_parameter("damping", 0.1);
    max_joint_velocity_ = declare_parameter("max_joint_velocity", 1.0);
    max_position_error_ = declare_parameter("max_position_error", 0.05);
    max_orientation_error_ = declare_parameter("max_orientation_error", 0.20);
    model_gravity_scale_ = declare_parameter("model_gravity_scale", 1.0);
    velocity_filter_cutoff_hz_ = declare_parameter("velocity_filter_cutoff_hz", 5.0);
    velocity_conversion_enabled_ = declare_parameter(
      "velocity_unit_conversion_enabled", false);
    velocity_conversion_coefficients_ = read_six_values(
      "velocity_conversion_coefficients",
      {1.0, 1.0, 1.0, 0.0174532925199433, 0.0174532925199433, 0.0174532925199433},
      true);
    sensor_delay_compensation_enabled_ =
      declare_parameter("sensor_delay_compensation_enabled", false);
    sensor_delay_ = declare_parameter("sensor_delay", 0.020);
    sensor_prediction_max_time_ = declare_parameter("sensor_prediction_max_time", 0.050);
    sensor_prediction_max_delta_ = read_six_values(
      "sensor_prediction_max_delta", {0.03, 0.03, 0.03, 0.03, 0.03, 0.03}, true);
    ku_ = read_six_values("ku", {3.0, 3.0, 3.0, 0.3, 0.3, 0.3}, true);
    joint_damping_ = read_six_values(
      "joint_damping", {0.15, 0.15, 0.15, 0.1, 0.1, 0.1}, true);
    max_torque_ = read_six_values(
      "max_torque", {9.0, 9.0, 9.0, 1.6, 1.6, 1.6}, true);
    max_torque_rate_ = read_six_values(
      "max_torque_rate", {20.0, 20.0, 20.0, 5.0, 5.0, 5.0}, true);
    static_friction_torque_ = read_six_values(
      "static_friction_torque", {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, true);
    friction_velocity_epsilon_ = declare_parameter("friction_velocity_epsilon", 0.02);
    friction_velocity_deadband_ = declare_parameter("friction_velocity_deadband", 0.01);
    friction_window_size_ = declare_parameter("friction_window_size", 8);
    friction_intent_on_threshold_ =
      declare_parameter("friction_intent_on_threshold", 0.02);
    friction_intent_off_threshold_ =
      declare_parameter("friction_intent_off_threshold", 0.008);
    friction_intent_consistency_ratio_ =
      declare_parameter("friction_intent_consistency_ratio", 0.75);
    const auto integral_position_gain = read_three_values(
      "integral_position_gain", {0.0, 0.0, 0.0}, true);
    const auto integral_orientation_gain = read_three_values(
      "integral_orientation_gain", {0.0, 0.0, 0.0}, true);
    integral_position_gain_ = Eigen::Map<const Eigen::Vector3d>(integral_position_gain.data());
    integral_orientation_gain_ =
      Eigen::Map<const Eigen::Vector3d>(integral_orientation_gain.data());
    integral_position_activation_error_ =
      declare_parameter("integral_position_activation_error", 0.05);
    integral_orientation_activation_error_ =
      declare_parameter("integral_orientation_activation_error", 0.5235987756);
    integral_position_deadzone_ = declare_parameter("integral_position_deadzone", 0.005);
    integral_orientation_deadzone_ =
      declare_parameter("integral_orientation_deadzone", 0.0349065850);
    integral_position_limit_ = declare_parameter("integral_position_limit", 0.02);
    integral_orientation_limit_ = declare_parameter("integral_orientation_limit", 0.10);
    integral_jump_guard_enabled_ = declare_parameter("integral_jump_guard_enabled", true);
    integral_jump_velocity_threshold_ = read_six_values(
      "integral_jump_velocity_threshold", {0.30, 0.30, 0.30, 0.50, 0.50, 0.50}, true);
    integral_jump_recovery_velocity_ = read_six_values(
      "integral_jump_recovery_velocity", {0.05, 0.05, 0.05, 0.10, 0.10, 0.10}, true);
    integral_jump_holdoff_ = declare_parameter("integral_jump_holdoff", 0.20);
    integral_jump_recovery_time_ = declare_parameter("integral_jump_recovery_time", 0.10);

    validate_parameters();
    kinematics_ = std::make_unique<ArmKinematics>(urdf_path, tip_frame_);

    command_publisher_ = create_publisher<a_l1_msgs::msg::Al1JointCommand>(
      command_topic, rclcpp::QoS(10).reliable());
    current_pose_publisher_ = create_publisher<geometry_msgs::msg::PoseStamped>(
      "/a_l1/cartesian/current_pose", rclcpp::QoS(10));
    task_torque_publisher_ = create_publisher<sensor_msgs::msg::JointState>(
      "/a_l1/cartesian/task_torque", rclcpp::QoS(10));
    gravity_torque_publisher_ = create_publisher<sensor_msgs::msg::JointState>(
      "/a_l1/cartesian/gravity_torque", rclcpp::QoS(10));
    commanded_torque_publisher_ = create_publisher<sensor_msgs::msg::JointState>(
      "/a_l1/cartesian/commanded_torque", rclcpp::QoS(10));
    friction_torque_publisher_ = create_publisher<sensor_msgs::msg::JointState>(
      "/a_l1/cartesian/friction_torque", rclcpp::QoS(10));
    desired_joint_state_publisher_ = create_publisher<sensor_msgs::msg::JointState>(
      "/a_l1/cartesian/desired_joint_state", rclcpp::QoS(10));
    filtered_state_publisher_ = create_publisher<sensor_msgs::msg::JointState>(
      "/a_l1/cartesian/filtered_joint_state", rclcpp::QoS(10));
    predicted_state_publisher_ = create_publisher<sensor_msgs::msg::JointState>(
      "/a_l1/cartesian/predicted_joint_state", rclcpp::QoS(10));

    joint_state_subscription_ = create_subscription<sensor_msgs::msg::JointState>(
      joint_state_topic, rclcpp::SensorDataQoS(),
      std::bind(&CartesianImpedanceNode::joint_state_callback, this, std::placeholders::_1));
    desired_pose_subscription_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      desired_pose_topic, rclcpp::QoS(10),
      std::bind(&CartesianImpedanceNode::desired_pose_callback, this, std::placeholders::_1));
    desired_twist_subscription_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      desired_twist_topic, rclcpp::QoS(10),
      std::bind(&CartesianImpedanceNode::desired_twist_callback, this, std::placeholders::_1));
    arm_state_subscription_ = create_subscription<std_msgs::msg::String>(
      "/a_l1_real_robot/state", rclcpp::QoS(1).reliable().transient_local(),
      std::bind(&CartesianImpedanceNode::arm_state_callback, this, std::placeholders::_1));

    const auto period = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::duration<double>(1.0 / control_rate_));
    control_timer_ = create_wall_timer(
      std::max(period, std::chrono::milliseconds(1)),
      std::bind(&CartesianImpedanceNode::control_callback, this));

    RCLCPP_INFO(
      get_logger(),
      "Resolved-rate Cartesian controller started at %.1f Hz; "
      "tau = G(q) + Ku*dq_des - D*dq; output is enabled only while ARMED",
      control_rate_);
  }

private:
  static constexpr std::size_t kJointCount = 6;
  static constexpr std::array<const char *, kJointCount> joint_names_ = {
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"};

  std::array<double, kJointCount> read_six_values(
    const std::string & parameter_name,
    const std::array<double, kJointCount> & defaults,
    bool require_nonnegative)
  {
    const std::vector<double> default_values(defaults.begin(), defaults.end());
    const auto values = declare_parameter<std::vector<double>>(parameter_name, default_values);
    if (values.size() != kJointCount) {
      throw std::runtime_error(parameter_name + " must contain exactly six values");
    }

    std::array<double, kJointCount> result{};
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      if (!std::isfinite(values[joint]) || (require_nonnegative && values[joint] < 0.0)) {
        throw std::runtime_error(parameter_name + " contains an invalid value");
      }
      result[joint] = values[joint];
    }
    return result;
  }

  std::array<double, 3> read_three_values(
    const std::string & parameter_name,
    const std::array<double, 3> & defaults,
    bool require_nonnegative)
  {
    const std::vector<double> default_values(defaults.begin(), defaults.end());
    const auto values = declare_parameter<std::vector<double>>(parameter_name, default_values);
    if (values.size() != 3) {
      throw std::runtime_error(parameter_name + " must contain exactly three values");
    }

    std::array<double, 3> result{};
    for (std::size_t index = 0; index < result.size(); ++index) {
      if (!std::isfinite(values[index]) ||
        (require_nonnegative && values[index] < 0.0))
      {
        throw std::runtime_error(parameter_name + " contains an invalid value");
      }
      result[index] = values[index];
    }
    return result;
  }

  void validate_parameters() const
  {
    if (!std::isfinite(sensor_delay_) || sensor_delay_ < 0.0 ||
      !std::isfinite(sensor_prediction_max_time_) || sensor_prediction_max_time_ <= 0.0 ||
      sensor_delay_ > sensor_prediction_max_time_)
    {
      throw std::runtime_error("Require 0 <= sensor_delay <= sensor_prediction_max_time > 0");
    }
    const std::array<double, 27> scalar_parameters = {
      control_rate_, integration_dt_, joint_state_timeout_, desired_twist_timeout_,
      kp_position_, kp_orientation_, kd_linear_, kd_angular_, damping_,
      max_joint_velocity_, max_position_error_, max_orientation_error_,
      model_gravity_scale_, velocity_filter_cutoff_hz_, friction_velocity_epsilon_,
      friction_velocity_deadband_, friction_intent_on_threshold_,
      friction_intent_off_threshold_, friction_intent_consistency_ratio_,
      integral_position_activation_error_, integral_orientation_activation_error_,
      integral_position_deadzone_, integral_orientation_deadzone_, integral_position_limit_,
      integral_orientation_limit_, integral_jump_holdoff_, integral_jump_recovery_time_};
    for (const double value : scalar_parameters) {
      if (!std::isfinite(value) || value < 0.0) {
        throw std::runtime_error("Controller gains and limits must be finite and nonnegative");
      }
    }
    if (control_rate_ <= 0.0 || integration_dt_ <= 0.0 || joint_state_timeout_ <= 0.0 ||
      desired_twist_timeout_ <= 0.0 || damping_ <= 0.0 || max_joint_velocity_ <= 0.0 ||
      max_position_error_ <= 0.0 || max_orientation_error_ <= 0.0)
    {
      throw std::runtime_error("Controller rates, limits, and damping must be positive");
    }
    if (friction_velocity_epsilon_ <= 0.0 || friction_velocity_deadband_ < 0.0) {
      throw std::runtime_error("Friction smoothing parameters are inconsistent");
    }
    if (friction_window_size_ < 1 || friction_window_size_ > 100 ||
      friction_intent_on_threshold_ <= friction_intent_off_threshold_ ||
      friction_intent_off_threshold_ < 0.0 || friction_intent_consistency_ratio_ < 0.5 ||
      friction_intent_consistency_ratio_ > 1.0)
    {
      throw std::runtime_error("Friction intent parameters are inconsistent");
    }
    if (integral_position_activation_error_ <= 0.0 ||
      integral_orientation_activation_error_ <= 0.0 ||
      integral_position_deadzone_ < 0.0 || integral_orientation_deadzone_ < 0.0 ||
      integral_position_limit_ <= 0.0 || integral_orientation_limit_ <= 0.0 ||
      integral_position_deadzone_ >= integral_position_activation_error_ ||
      integral_orientation_deadzone_ >= integral_orientation_activation_error_)
    {
      throw std::runtime_error(
          "Integral activation, deadzone, and limit parameters are inconsistent");
    }
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      if (integral_jump_velocity_threshold_[joint] <= 0.0 ||
        integral_jump_recovery_velocity_[joint] < 0.0 ||
        integral_jump_recovery_velocity_[joint] >= integral_jump_velocity_threshold_[joint])
      {
        throw std::runtime_error("Integral jump velocity parameters are inconsistent");
      }
    }
    if (integral_jump_holdoff_ < 0.0 || integral_jump_recovery_time_ < 0.0) {
      throw std::runtime_error("Integral jump timing parameters are inconsistent");
    }
  }

  bool read_joint_state(
    const sensor_msgs::msg::JointState & message,
    Eigen::VectorXd & position,
    Eigen::VectorXd & velocity) const
  {
    position.resize(static_cast<Eigen::Index>(kJointCount));
    velocity = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(kJointCount));

    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      std::size_t index = joint;
      if (!message.name.empty()) {
        index = message.name.size();
        for (std::size_t candidate = 0; candidate < message.name.size(); ++candidate) {
          if (message.name[candidate] == joint_names_[joint]) {
            index = candidate;
            break;
          }
        }
      }

      if (index >= message.position.size() || !std::isfinite(message.position[index])) {
        return false;
      }
      position(static_cast<Eigen::Index>(joint)) = message.position[index];
      if (index < message.velocity.size() && std::isfinite(message.velocity[index])) {
        velocity(static_cast<Eigen::Index>(joint)) = message.velocity[index];
      }
    }
    return true;
  }

  static Eigen::Vector3d orientation_error(
    const Eigen::Matrix3d & current_rotation,
    const geometry_msgs::msg::Quaternion & desired_orientation)
  {
    Eigen::Quaterniond current(current_rotation);
    Eigen::Quaterniond desired(
      desired_orientation.w, desired_orientation.x,
      desired_orientation.y, desired_orientation.z);

    if (desired.norm() < 1e-9) {
      desired = Eigen::Quaterniond::Identity();
    } else {
      desired.normalize();
    }
    current.normalize();

    Eigen::Quaterniond error = desired * current.conjugate();
    error.normalize();
    if (error.w() < 0.0) {
      error.coeffs() *= -1.0;
    }

    const Eigen::Vector3d imaginary = error.vec();
    const double sin_half_angle = imaginary.norm();
    if (sin_half_angle < 1e-9) {
      return 2.0 * imaginary;
    }

    const double angle = 2.0 * std::atan2(sin_half_angle, error.w());
    return (angle / sin_half_angle) * imaginary;
  }

  void joint_state_callback(const sensor_msgs::msg::JointState::SharedPtr message)
  {
    Eigen::VectorXd position;
    Eigen::VectorXd velocity;
    if (!read_joint_state(*message, position, velocity)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Ignoring JointState: expected finite joint1 through joint6 positions");
      return;
    }
    current_position_ = position;
    last_feedback_receive_time_ = std::chrono::steady_clock::now();
    last_feedback_header_ = message->header;
    if (velocity_conversion_enabled_) {
      for (std::size_t joint = 0; joint < kJointCount; ++joint) {
        velocity(static_cast<Eigen::Index>(joint)) *= velocity_conversion_coefficients_[joint];
      }
    }
    update_filtered_velocity(velocity);
    last_joint_state_time_ = now();
    have_current_state_ = true;
  }

  void update_filtered_velocity(const Eigen::VectorXd & raw_velocity)
  {
    const auto sample_time = std::chrono::steady_clock::now();
    if (!velocity_filter_initialized_ || velocity_filter_cutoff_hz_ <= 0.0) {
      current_velocity_ = raw_velocity;
      last_velocity_sample_time_ = sample_time;
      velocity_filter_initialized_ = true;
      return;
    }

    const double sample_period =
      std::chrono::duration<double>(sample_time - last_velocity_sample_time_).count();
    last_velocity_sample_time_ = sample_time;

    // Reinitialize after a long feedback gap instead of filtering a stale value.
    if (!std::isfinite(sample_period) || sample_period <= 0.0 || sample_period > 0.5) {
      current_velocity_ = raw_velocity;
      return;
    }

    constexpr double kTwoPi = 6.28318530717958647692;
    const double alpha = std::clamp(
      -std::expm1(-kTwoPi * velocity_filter_cutoff_hz_ * sample_period), 0.0, 1.0);
    current_velocity_ += alpha * (raw_velocity - current_velocity_);
  }

  void desired_pose_callback(const geometry_msgs::msg::PoseStamped::SharedPtr message)
  {
    if (!message->header.frame_id.empty() && message->header.frame_id != base_frame_) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Rejected desired pose in frame '%s'; expected '%s'",
        message->header.frame_id.c_str(), base_frame_.c_str());
      return;
    }
    if (!arm_is_armed_) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Ignoring desired pose while the robot is not ARMED");
      return;
    }
    Eigen::Quaterniond orientation(
      message->pose.orientation.w, message->pose.orientation.x,
      message->pose.orientation.y, message->pose.orientation.z);
    if (!std::isfinite(orientation.norm()) || orientation.norm() < 1.0e-9 ||
      !std::isfinite(message->pose.position.x) ||
      !std::isfinite(message->pose.position.y) ||
      !std::isfinite(message->pose.position.z))
    {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Rejected desired pose with invalid values");
      return;
    }
    orientation.normalize();
    desired_pose_ = *message;
    desired_pose_.pose.orientation.x = orientation.x();
    desired_pose_.pose.orientation.y = orientation.y();
    desired_pose_.pose.orientation.z = orientation.z();
    desired_pose_.pose.orientation.w = orientation.w();
    have_desired_pose_ = true;
  }

  void desired_twist_callback(const geometry_msgs::msg::TwistStamped::SharedPtr message)
  {
    if (!message->header.frame_id.empty() && message->header.frame_id != base_frame_) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Rejected desired twist in frame '%s'; expected '%s'",
        message->header.frame_id.c_str(), base_frame_.c_str());
      return;
    }
    desired_twist_ = *message;
    last_desired_twist_time_ = now();
    have_desired_twist_ = true;
  }

  void arm_state_callback(const std_msgs::msg::String::SharedPtr message)
  {
    const bool armed = message->data == "ARMED";
    if (armed != arm_is_armed_) {
      have_desired_pose_ = false;
      have_desired_twist_ = false;
      desired_twist_ = geometry_msgs::msg::TwistStamped();
      torque_command_initialized_ = false;
      reset_friction_intent();
      reset_integral_terms();
      reset_integral_jump_guard();
      RCLCPP_INFO(
        get_logger(), "Cartesian control %s; target will reset to the current tool pose",
        armed ? "enabled" : "disabled");
    }
    arm_is_armed_ = armed;
  }

  static Eigen::Vector3d limit_norm(const Eigen::Vector3d & value, double limit)
  {
    const double norm = value.norm();
    return norm > limit ? value * (limit / norm) : value;
  }

  bool joint_state_is_fresh() const
  {
    if (!have_current_state_) {
      return false;
    }
    const double age = (now() - last_joint_state_time_).seconds();
    return age >= 0.0 && age <= joint_state_timeout_;
  }

  geometry_msgs::msg::Twist fresh_desired_twist() const
  {
    if (!have_desired_twist_) {
      return geometry_msgs::msg::Twist();
    }
    const double age = (now() - last_desired_twist_time_).seconds();
    return age >= 0.0 && age <= desired_twist_timeout_ ?
           desired_twist_.twist : geometry_msgs::msg::Twist();
  }

  Eigen::VectorXd rate_limit_torque(const Eigen::VectorXd & requested, double dt)
  {
    if (!torque_command_initialized_) {
      previous_torque_command_ = requested;
      torque_command_initialized_ = true;
      return requested;
    }
    Eigen::VectorXd limited = requested;
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const auto index = static_cast<Eigen::Index>(joint);
      const double step = max_torque_rate_[joint] * dt;
      limited(index) = previous_torque_command_(index) + std::clamp(
        requested(index) - previous_torque_command_(index), -step, step);
    }
    previous_torque_command_ = limited;
    return limited;
  }

  void reset_friction_intent()
  {
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      friction_velocity_history_[joint].clear();
      friction_intent_active_[joint] = false;
      friction_intent_sign_[joint] = 0.0;
    }
  }

  void reset_integral_terms()
  {
    integral_position_error_.setZero();
    integral_orientation_error_.setZero();
  }

  void reset_integral_jump_guard()
  {
    integral_jump_active_ = false;
    integral_output_scale_ = 1.0;
    integral_jump_holdoff_remaining_ = 0.0;
    integral_jump_recovery_elapsed_ = 0.0;
  }

  bool update_integral_jump_guard(double dt)
  {
    if (!integral_jump_guard_enabled_) {
      reset_integral_jump_guard();
      return false;
    }

    bool jump_detected = false;
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const auto index = static_cast<Eigen::Index>(joint);
      if (std::abs(current_velocity_(index)) >= integral_jump_velocity_threshold_[joint]) {
        jump_detected = true;
        break;
      }
    }

    if (jump_detected) {
      integral_jump_active_ = true;
      integral_output_scale_ = 0.0;
      integral_jump_holdoff_remaining_ = integral_jump_holdoff_;
      integral_jump_recovery_elapsed_ = 0.0;
      return true;
    }

    // Recovery thresholds apply only after a detected jump.
    if (!integral_jump_active_) {
      return false;
    }

    if (integral_jump_holdoff_remaining_ > 0.0) {
      integral_jump_holdoff_remaining_ = std::max(
        0.0, integral_jump_holdoff_remaining_ - dt);
      integral_jump_recovery_elapsed_ = 0.0;
      return true;
    }

    bool velocity_is_stable = true;
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const auto index = static_cast<Eigen::Index>(joint);
      if (std::abs(current_velocity_(index)) > integral_jump_recovery_velocity_[joint]) {
        velocity_is_stable = false;
        break;
      }
    }
    if (!velocity_is_stable) {
      integral_output_scale_ = 0.0;
      integral_jump_recovery_elapsed_ = 0.0;
      return true;
    }

    integral_jump_recovery_elapsed_ += dt;
    // First require a stable interval, then ramp the retained integral back in
    // over another recovery_time interval. No new YAML parameter is needed.
    const double duration = integral_jump_recovery_time_;
    integral_output_scale_ = duration > 0.0 ? std::clamp(
      (integral_jump_recovery_elapsed_ - duration) / duration, 0.0, 1.0) : 1.0;
    if (integral_output_scale_ >= 1.0) {
      integral_jump_active_ = false;
      return false;
    }
    return true;
  }

  static Eigen::Vector3d clamp_vector_norm(
    const Eigen::Vector3d & value, double limit)
  {
    const double norm = value.norm();
    return norm > limit ? value * (limit / norm) : value;
  }

  void update_integral_terms(
    const Eigen::Vector3d & position_error,
    const Eigen::Vector3d & orientation_error,
    double dt,
    bool jump_guard_blocked)
  {
    const bool inside_activation_region =
      position_error.norm() < integral_position_activation_error_ &&
      orientation_error.norm() < integral_orientation_activation_error_;
    if (!arm_is_armed_) {
      reset_integral_terms();
      return;
    }
    // Preserve accumulated compensation throughout jump suppression/recovery.
    if (jump_guard_blocked) {
      return;
    }
    if (!inside_activation_region) {
      reset_integral_terms();
      return;
    }

    const Eigen::Vector3d bounded_position_error = limit_norm(
      position_error, max_position_error_);
    const Eigen::Vector3d bounded_orientation_error = limit_norm(
      orientation_error, max_orientation_error_);
    if (bounded_position_error.norm() >= integral_position_deadzone_) {
      integral_position_error_ += bounded_position_error * dt;
    }
    if (bounded_orientation_error.norm() >= integral_orientation_deadzone_) {
      integral_orientation_error_ += bounded_orientation_error * dt;
    }

    integral_position_error_ = clamp_vector_norm(
      integral_position_error_, integral_position_limit_);
    integral_orientation_error_ = clamp_vector_norm(
      integral_orientation_error_, integral_orientation_limit_);
  }

  double soft_static_friction(double desired_velocity, std::size_t joint)
  {
    if (static_friction_torque_[joint] <= 0.0) {
      return 0.0;
    }

    auto & history = friction_velocity_history_[joint];
    history.push_back(desired_velocity);
    while (history.size() > static_cast<std::size_t>(friction_window_size_)) {
      history.pop_front();
    }

    double mean_velocity = 0.0;
    std::size_t positive_count = 0;
    std::size_t negative_count = 0;
    for (const double value : history) {
      mean_velocity += value;
      if (value > 0.0) {
        ++positive_count;
      } else if (value < 0.0) {
        ++negative_count;
      }
    }
    mean_velocity /= static_cast<double>(history.size());

    const std::size_t dominant_count = std::max(positive_count, negative_count);
    const double consistency =
      static_cast<double>(dominant_count) / static_cast<double>(history.size());
    const double mean_speed = std::abs(mean_velocity);
    const double mean_sign = mean_velocity >= 0.0 ? 1.0 : -1.0;

    if (friction_intent_active_[joint]) {
      const bool stopped = mean_speed <= friction_intent_off_threshold_;
      const bool direction_changed = friction_intent_sign_[joint] != 0.0 &&
        mean_sign != friction_intent_sign_[joint] &&
        consistency >= friction_intent_consistency_ratio_;
      if (stopped || direction_changed) {
        friction_intent_active_[joint] = false;
        friction_intent_sign_[joint] = 0.0;
      }
    } else if (mean_speed >= friction_intent_on_threshold_ &&
      consistency >= friction_intent_consistency_ratio_)
    {
      friction_intent_active_[joint] = true;
      friction_intent_sign_[joint] = mean_sign;
    }

    if (!friction_intent_active_[joint] || mean_speed <= friction_velocity_deadband_) {
      return 0.0;
    }
    const double smooth_speed = mean_speed - friction_velocity_deadband_;
    return friction_intent_sign_[joint] * static_friction_torque_[joint] *
           std::tanh(smooth_speed / friction_velocity_epsilon_);
  }

  void control_callback()
  {
    const auto prediction_now = std::chrono::steady_clock::now();
    const double receive_age = std::chrono::duration<double>(
      prediction_now - last_feedback_receive_time_).count();
    if (!joint_state_is_fresh() || receive_age < 0.0 || receive_age > joint_state_timeout_) {
      reset_integral_terms();
      reset_integral_jump_guard();
      return;
    }

    try {
      const auto steady_now = std::chrono::steady_clock::now();
      double dt = 1.0 / control_rate_;
      if (control_time_initialized_) {
        const double measured_dt =
          std::chrono::duration<double>(steady_now - last_control_time_).count();
        if (std::isfinite(measured_dt) && measured_dt > 0.0 && measured_dt <= 0.1) {
          dt = measured_dt;
        }
      }
      last_control_time_ = steady_now;
      control_time_initialized_ = true;

      // Always restart from the latest measured position, never integrate the prediction.
      // sensor_delay includes acquisition through callback receipt; header.stamp may only
      // represent bridge publication, so it is not used to infer acquisition latency.
      const double horizon = std::min(sensor_delay_ + receive_age, sensor_prediction_max_time_);
      Eigen::VectorXd predicted_position = current_position_;
      for (std::size_t joint = 0; joint < kJointCount; ++joint) {
        const auto i = static_cast<Eigen::Index>(joint);
        predicted_position(i) += std::clamp(current_velocity_(i) * horizon,
          -sensor_prediction_max_delta_[joint], sensor_prediction_max_delta_[joint]);
      }
      const Eigen::VectorXd control_position = sensor_delay_compensation_enabled_ ?
        predicted_position : current_position_;

      sensor_msgs::msg::JointState diagnostic;
      diagnostic.header = last_feedback_header_;
      diagnostic.name.assign(joint_names_.begin(), joint_names_.end());
      diagnostic.position.assign(current_position_.data(), current_position_.data() + kJointCount);
      diagnostic.velocity.assign(current_velocity_.data(), current_velocity_.data() + kJointCount);
      filtered_state_publisher_->publish(diagnostic);
      diagnostic.header.stamp = now();
      diagnostic.position.assign(predicted_position.data(), predicted_position.data() + kJointCount);
      predicted_state_publisher_->publish(diagnostic);

      const KinematicsResult current = kinematics_->compute(control_position, current_velocity_);
      const Eigen::Matrix<double, 6, 6> frame_jacobian =
        kinematics_->jacobian(control_position);

      if (!have_desired_pose_) {
        desired_pose_.header.frame_id = base_frame_;
        desired_pose_.pose.position.x = current.pose.translation().x();
        desired_pose_.pose.position.y = current.pose.translation().y();
        desired_pose_.pose.position.z = current.pose.translation().z();
        const Eigen::Quaterniond orientation(current.pose.rotation());
        desired_pose_.pose.orientation.x = orientation.x();
        desired_pose_.pose.orientation.y = orientation.y();
        desired_pose_.pose.orientation.z = orientation.z();
        desired_pose_.pose.orientation.w = orientation.w();
        have_desired_pose_ = true;
      }

      const Eigen::Vector3d desired_position(
        desired_pose_.pose.position.x,
        desired_pose_.pose.position.y,
        desired_pose_.pose.position.z);
      const geometry_msgs::msg::Twist desired_twist = fresh_desired_twist();
      const Eigen::Vector3d desired_linear_velocity(
        desired_twist.linear.x, desired_twist.linear.y, desired_twist.linear.z);
      const Eigen::Vector3d desired_angular_velocity(
        desired_twist.angular.x, desired_twist.angular.y, desired_twist.angular.z);

      const Eigen::Vector3d raw_position_error =
        desired_position - current.pose.translation();
      const Eigen::Vector3d raw_attitude_error =
        orientation_error(current.pose.rotation(), desired_pose_.pose.orientation);
      const Eigen::Vector3d position_error = limit_norm(
        raw_position_error, max_position_error_);
      const Eigen::Vector3d attitude_error = limit_norm(
        raw_attitude_error, max_orientation_error_);
      const Eigen::Vector3d linear_velocity_error =
        desired_linear_velocity - current.linear_velocity;
      const Eigen::Vector3d angular_velocity_error =
        desired_angular_velocity - current.angular_velocity;

      const bool jump_guard_blocked = update_integral_jump_guard(dt);
      update_integral_terms(raw_position_error, raw_attitude_error, dt, jump_guard_blocked);

      Eigen::Matrix<double, 6, 1> task_velocity = Eigen::Matrix<double, 6, 1>::Zero();
      if (arm_is_armed_) {
        task_velocity.head<3>() = desired_linear_velocity +
          kp_position_ * position_error + kd_linear_ * linear_velocity_error +
          integral_output_scale_ * integral_position_gain_.cwiseProduct(integral_position_error_);
        task_velocity.tail<3>() = desired_angular_velocity +
          kp_orientation_ * attitude_error + kd_angular_ * angular_velocity_error +
          integral_output_scale_ * integral_orientation_gain_.cwiseProduct(integral_orientation_error_);
      }

      const Eigen::Matrix<double, 6, 6> regularized =
        frame_jacobian * frame_jacobian.transpose() +
        damping_ * damping_ * Eigen::Matrix<double, 6, 6>::Identity();
      Eigen::VectorXd desired_joint_velocity = frame_jacobian.transpose() *
        regularized.ldlt().solve(task_velocity);
      desired_joint_velocity = desired_joint_velocity.cwiseMax(-max_joint_velocity_)
        .cwiseMin(max_joint_velocity_);

      Eigen::VectorXd desired_joint_position = control_position +
        desired_joint_velocity * integration_dt_;
      desired_joint_position = desired_joint_position.cwiseMax(kinematics_->lower_limits())
        .cwiseMin(kinematics_->upper_limits());

      const Eigen::VectorXd gravity_torque =
        model_gravity_scale_ * kinematics_->gravity(control_position);
      Eigen::VectorXd task_torque = Eigen::VectorXd::Zero(kJointCount);
      Eigen::VectorXd friction_torque = Eigen::VectorXd::Zero(kJointCount);
      Eigen::VectorXd commanded_torque(static_cast<Eigen::Index>(kJointCount));
      for (std::size_t joint = 0; joint < kJointCount; ++joint) {
        const auto index = static_cast<Eigen::Index>(joint);
        if (arm_is_armed_) {
          task_torque(index) = ku_[joint] * desired_joint_velocity(index) -
            joint_damping_[joint] * current_velocity_(index);
          friction_torque(index) = soft_static_friction(desired_joint_velocity(index), joint);
        }
        commanded_torque(index) = std::clamp(
          gravity_torque(index) + task_torque(index) + friction_torque(index),
          -max_torque_[joint], max_torque_[joint]);
      }
      commanded_torque = rate_limit_torque(commanded_torque, dt);

      publish_outputs(
        current, desired_joint_position, desired_joint_velocity, task_torque,
        gravity_torque, friction_torque, commanded_torque);
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000, "Cartesian control failed: %s", error.what());
    }
  }

  void publish_outputs(
    const KinematicsResult & current,
    const Eigen::VectorXd & desired_position,
    const Eigen::VectorXd & desired_velocity,
    const Eigen::VectorXd & task_torque,
    const Eigen::VectorXd & gravity_torque,
    const Eigen::VectorXd & friction_torque,
    const Eigen::VectorXd & commanded_torque)
  {
    const auto stamp = now();

    a_l1_msgs::msg::Al1JointCommand command;
    command.header.stamp = stamp;
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const auto index = static_cast<Eigen::Index>(joint);
      command.q_des[joint] = desired_position(index);
      command.dq_des[joint] = desired_velocity(index);
      command.kp[joint] = 0.0;
      command.kd[joint] = 0.0;
      command.tau_ff[joint] = commanded_torque(index);
    }
    command_publisher_->publish(command);

    geometry_msgs::msg::PoseStamped pose;
    pose.header.stamp = stamp;
    pose.header.frame_id = base_frame_;
    pose.pose.position.x = current.pose.translation().x();
    pose.pose.position.y = current.pose.translation().y();
    pose.pose.position.z = current.pose.translation().z();
    const Eigen::Quaterniond orientation(current.pose.rotation());
    pose.pose.orientation.x = orientation.x();
    pose.pose.orientation.y = orientation.y();
    pose.pose.orientation.z = orientation.z();
    pose.pose.orientation.w = orientation.w();
    current_pose_publisher_->publish(pose);

    sensor_msgs::msg::JointState torque;
    torque.header = pose.header;
    torque.name.assign(joint_names_.begin(), joint_names_.end());
    torque.effort.resize(kJointCount);
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      torque.effort[joint] = task_torque(static_cast<Eigen::Index>(joint));
    }
    task_torque_publisher_->publish(torque);

    torque.effort.assign(gravity_torque.data(), gravity_torque.data() + kJointCount);
    gravity_torque_publisher_->publish(torque);

    torque.effort.assign(commanded_torque.data(), commanded_torque.data() + kJointCount);
    commanded_torque_publisher_->publish(torque);

    torque.effort.assign(friction_torque.data(), friction_torque.data() + kJointCount);
    friction_torque_publisher_->publish(torque);

    sensor_msgs::msg::JointState desired_joint_state;
    desired_joint_state.header = pose.header;
    desired_joint_state.name.assign(joint_names_.begin(), joint_names_.end());
    desired_joint_state.position.assign(
      desired_position.data(), desired_position.data() + kJointCount);
    desired_joint_state.velocity.assign(
      desired_velocity.data(), desired_velocity.data() + kJointCount);
    desired_joint_state_publisher_->publish(desired_joint_state);
  }

  std::unique_ptr<ArmKinematics> kinematics_;
  rclcpp::TimerBase::SharedPtr control_timer_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr desired_pose_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr desired_twist_subscription_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr arm_state_subscription_;
  rclcpp::Publisher<a_l1_msgs::msg::Al1JointCommand>::SharedPtr command_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr current_pose_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr task_torque_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr gravity_torque_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr commanded_torque_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr friction_torque_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr desired_joint_state_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr filtered_state_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr predicted_state_publisher_;
  std_msgs::msg::Header last_feedback_header_;
  std::chrono::steady_clock::time_point last_feedback_receive_time_{};
  bool sensor_delay_compensation_enabled_{false};
  double sensor_delay_{0.020};
  double sensor_prediction_max_time_{0.050};
  std::array<double, kJointCount> sensor_prediction_max_delta_{};

  geometry_msgs::msg::PoseStamped desired_pose_;
  geometry_msgs::msg::TwistStamped desired_twist_;
  Eigen::VectorXd current_position_ = Eigen::VectorXd::Zero(kJointCount);
  Eigen::VectorXd current_velocity_ = Eigen::VectorXd::Zero(kJointCount);
  Eigen::VectorXd previous_torque_command_ = Eigen::VectorXd::Zero(kJointCount);
  std::array<double, kJointCount> ku_{};
  std::array<double, kJointCount> joint_damping_{};
  std::array<double, kJointCount> max_torque_{};
  std::array<double, kJointCount> max_torque_rate_{};
  std::array<double, kJointCount> static_friction_torque_{};
  std::array<std::deque<double>, kJointCount> friction_velocity_history_;
  std::array<bool, kJointCount> friction_intent_active_{};
  std::array<double, kJointCount> friction_intent_sign_{};
  std::string base_frame_;
  std::string tip_frame_;
  double control_rate_{200.0};
  double integration_dt_{0.005};
  double joint_state_timeout_{0.1};
  double desired_twist_timeout_{0.1};
  double kp_position_{3.0};
  double kp_orientation_{0.2};
  double kd_linear_{1.0};
  double kd_angular_{0.02};
  double damping_{0.1};
  double max_joint_velocity_{1.0};
  double max_position_error_{0.05};
  double max_orientation_error_{0.20};
  double model_gravity_scale_{1.0};
  double velocity_filter_cutoff_hz_{5.0};
  bool velocity_conversion_enabled_{false};
  std::array<double, kJointCount> velocity_conversion_coefficients_{};
  double friction_velocity_epsilon_{0.02};
  double friction_velocity_deadband_{0.01};
  int friction_window_size_{8};
  double friction_intent_on_threshold_{0.02};
  double friction_intent_off_threshold_{0.008};
  double friction_intent_consistency_ratio_{0.75};
  Eigen::Vector3d integral_position_gain_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d integral_orientation_gain_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d integral_position_error_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d integral_orientation_error_{Eigen::Vector3d::Zero()};
  double integral_position_activation_error_{0.05};
  double integral_orientation_activation_error_{0.5235987756};
  double integral_position_deadzone_{0.005};
  double integral_orientation_deadzone_{0.0349065850};
  double integral_position_limit_{0.02};
  double integral_orientation_limit_{0.10};
  bool integral_jump_guard_enabled_{true};
  std::array<double, kJointCount> integral_jump_velocity_threshold_{};
  std::array<double, kJointCount> integral_jump_recovery_velocity_{};
  double integral_jump_holdoff_{0.20};
  double integral_jump_recovery_time_{0.10};
  double integral_jump_holdoff_remaining_{0.0};
  double integral_jump_recovery_elapsed_{0.0};
  bool integral_jump_active_{false};
  double integral_output_scale_{1.0};
  rclcpp::Time last_joint_state_time_;
  rclcpp::Time last_desired_twist_time_;
  std::chrono::steady_clock::time_point last_velocity_sample_time_{};
  std::chrono::steady_clock::time_point last_control_time_{};
  bool velocity_filter_initialized_{false};
  bool control_time_initialized_{false};
  bool torque_command_initialized_{false};
  bool have_current_state_{false};
  bool have_desired_pose_{false};
  bool have_desired_twist_{false};
  bool arm_is_armed_{false};
};

constexpr std::array<const char *, CartesianImpedanceNode::kJointCount>
CartesianImpedanceNode::joint_names_;

}  // namespace a_l1_controllers

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<a_l1_controllers::CartesianImpedanceNode>());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("cartesian_impedance_node"), "%s", error.what());
  }
  rclcpp::shutdown();
  return 0;
}
