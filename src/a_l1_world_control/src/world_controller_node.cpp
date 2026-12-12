#include "a_l1_world_control/world_kinematics.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <a_l1_msgs/msg/al1_joint_command.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace a_l1_world_control
{

class WorldControllerNode : public rclcpp::Node
{
public:
  WorldControllerNode()
  : Node("a_l1_world_controller")
  {
    const std::string default_urdf =
      ament_index_cpp::get_package_share_directory("a_l1_description") +
      "/urdf/a_l1_sim.urdf";

    const std::string urdf_path = declare_parameter("urdf_path", default_urdf);
    world_frame_ = declare_parameter("world_frame", "world");
    base_frame_ = declare_parameter("base_frame", "base_link");
    tool_frame_ = declare_parameter("tool_frame", "tool");

    const std::string body_pose_topic =
      declare_parameter("body_pose_topic", "/vrpn_mocap/arm_body/pose");
    const std::string tool_pose_topic =
      declare_parameter("tool_pose_topic", "/vrpn_mocap/arm_endeffector/pose");
    const std::string joint_state_topic =
      declare_parameter("joint_state_topic", "/joint_states");
    const std::string desired_pose_topic =
      declare_parameter("desired_pose_topic", "/a_l1_world_control/desired_tool_pose");
    const std::string command_topic =
      declare_parameter("command_topic", "/a_l1/joint_command");
    const std::string measured_pose_topic =
      declare_parameter("measured_pose_topic", "/a_l1_world_control/tool_pose_measured");
    const std::string active_target_topic =
      declare_parameter("active_target_topic", "/a_l1_world_control/tool_pose_desired");
    const std::string error_topic =
      declare_parameter("error_topic", "/a_l1_world_control/tool_error");
    const std::string state_topic =
      declare_parameter("state_topic", "/a_l1_world_control/state");

    control_period_ = declare_parameter("control_period", 0.01);
    integration_dt_ = declare_parameter("integration_dt", 0.01);
    kp_position_ = declare_parameter("kp_position", 2.0);
    kp_orientation_ = declare_parameter("kp_orientation", 1.0);
    max_linear_correction_ = declare_parameter("max_linear_correction", 0.15);
    max_angular_correction_ = declare_parameter("max_angular_correction", 0.5);
    jacobian_damping_ = declare_parameter("jacobian_damping", 0.1);
    singularity_soft_threshold_ = declare_parameter("singularity_soft_threshold", 0.08);
    singularity_extra_damping_ = declare_parameter("singularity_extra_damping", 0.2);
    minimum_singular_value_ = declare_parameter("minimum_singular_value", 0.0);
    joint_velocity_filter_cutoff_hz_ =
      declare_parameter("joint_velocity_filter_cutoff_hz", 10.0);
    gravity_scale_ = declare_parameter("gravity_scale", 1.0);
    joint_limit_margin_ = declare_parameter("joint_limit_margin", 0.02);
    mocap_timeout_ = declare_parameter("mocap_timeout", 0.1);
    joint_state_timeout_ = declare_parameter("joint_state_timeout", 0.1);
    maximum_pose_time_skew_ = declare_parameter("maximum_pose_time_skew", 0.03);
    maximum_position_jump_ = declare_parameter("maximum_position_jump", 0.1);
    maximum_orientation_jump_ = declare_parameter("maximum_orientation_jump", 0.52);
    capture_current_pose_on_enable_ =
      declare_parameter("capture_current_pose_on_enable", true);

    ku_ = read_six_values("ku", {3.0, 3.0, 3.0, 0.3, 0.3, 0.3}, true);
    joint_damping_ = read_six_values(
      "joint_damping", {0.15, 0.15, 0.15, 0.1, 0.1, 0.1}, true);
    max_joint_velocity_ = read_six_values(
      "max_joint_velocity", {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}, true);
    max_torque_ = read_six_values(
      "max_torque", {9.0, 9.0, 9.0, 1.6, 1.6, 1.6}, true);
    const auto gravity_values = read_three_values(
      "world_gravity", {0.0, 0.0, -9.81});
    world_gravity_ = Eigen::Vector3d(
      gravity_values[0], gravity_values[1], gravity_values[2]);

    validate_scalar_parameters();
    kinematics_ = std::make_unique<WorldKinematics>(urdf_path, tool_frame_);
    validate_joint_limits();

    command_publisher_ = create_publisher<a_l1_msgs::msg::Al1JointCommand>(
      command_topic, rclcpp::QoS(1).reliable());
    measured_pose_publisher_ = create_publisher<geometry_msgs::msg::PoseStamped>(
      measured_pose_topic, rclcpp::QoS(10).reliable());
    active_target_publisher_ = create_publisher<geometry_msgs::msg::PoseStamped>(
      active_target_topic, rclcpp::QoS(10).reliable());
    error_publisher_ = create_publisher<geometry_msgs::msg::TwistStamped>(
      error_topic, rclcpp::QoS(10).reliable());
    state_publisher_ = create_publisher<std_msgs::msg::String>(
      state_topic, rclcpp::QoS(1).reliable().transient_local());

    body_pose_subscription_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      body_pose_topic, rclcpp::SensorDataQoS(),
      std::bind(&WorldControllerNode::body_pose_callback, this, std::placeholders::_1));
    tool_pose_subscription_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      tool_pose_topic, rclcpp::SensorDataQoS(),
      std::bind(&WorldControllerNode::tool_pose_callback, this, std::placeholders::_1));
    joint_state_subscription_ = create_subscription<sensor_msgs::msg::JointState>(
      joint_state_topic, rclcpp::SensorDataQoS(),
      std::bind(&WorldControllerNode::joint_state_callback, this, std::placeholders::_1));
    desired_pose_subscription_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      desired_pose_topic, rclcpp::QoS(10).reliable(),
      std::bind(&WorldControllerNode::desired_pose_callback, this, std::placeholders::_1));
    enable_service_ = create_service<std_srvs::srv::SetBool>(
      "/a_l1_world_control/set_enabled",
      std::bind(
        &WorldControllerNode::set_enabled_callback, this,
        std::placeholders::_1, std::placeholders::_2));

    const auto timer_period = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::duration<double>(control_period_));
    control_timer_ = create_wall_timer(
      std::max(timer_period, std::chrono::milliseconds(1)),
      std::bind(&WorldControllerNode::control_callback, this));

    set_state("DISABLED");
    RCLCPP_INFO(
      get_logger(),
      "World controller is DISABLED; body=%s, tool=%s, output=%s",
      body_pose_topic.c_str(), tool_pose_topic.c_str(), command_topic.c_str());
    RCLCPP_WARN(
      get_logger(),
      "Raw mocap velocity and acceleration are not used; enable only after checking pose frames");
  }

private:
  static constexpr std::size_t kJointCount = 6;
  static constexpr std::array<const char *, kJointCount> kJointNames = {
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"};

  struct PoseSample
  {
    geometry_msgs::msg::PoseStamped message;
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
    rclcpp::Time sample_time{0, 0, RCL_ROS_TIME};
    rclcpp::Time reception_time{0, 0, RCL_ROS_TIME};
    bool valid{false};
  };

  template<std::size_t N>
  std::array<double, N> read_values(
    const std::string & name,
    const std::array<double, N> & defaults,
    bool require_nonnegative)
  {
    const std::vector<double> default_values(defaults.begin(), defaults.end());
    const auto values = declare_parameter<std::vector<double>>(name, default_values);
    if (values.size() != N) {
      throw std::runtime_error(name + " must contain exactly " + std::to_string(N) + " values");
    }

    std::array<double, N> result{};
    for (std::size_t index = 0; index < N; ++index) {
      if (!std::isfinite(values[index]) || (require_nonnegative && values[index] < 0.0)) {
        throw std::runtime_error(name + " contains an invalid value");
      }
      result[index] = values[index];
    }
    return result;
  }

  std::array<double, kJointCount> read_six_values(
    const std::string & name,
    const std::array<double, kJointCount> & defaults,
    bool require_nonnegative)
  {
    return read_values<kJointCount>(name, defaults, require_nonnegative);
  }

  std::array<double, 3> read_three_values(
    const std::string & name,
    const std::array<double, 3> & defaults)
  {
    return read_values<3>(name, defaults, false);
  }

  void validate_scalar_parameters() const
  {
    const std::array<double, 16> nonnegative = {
      kp_position_, kp_orientation_, max_linear_correction_, max_angular_correction_,
      jacobian_damping_, singularity_soft_threshold_, singularity_extra_damping_,
      minimum_singular_value_, joint_velocity_filter_cutoff_hz_, gravity_scale_,
      joint_limit_margin_, maximum_position_jump_, maximum_orientation_jump_,
      mocap_timeout_, joint_state_timeout_, maximum_pose_time_skew_};
    for (const double value : nonnegative) {
      if (!std::isfinite(value) || value < 0.0) {
        throw std::runtime_error(
                "Controller gains, limits, and timeouts must be finite and nonnegative");
      }
    }
    if (!std::isfinite(control_period_) || control_period_ <= 0.0 ||
      !std::isfinite(integration_dt_) || integration_dt_ <= 0.0)
    {
      throw std::runtime_error("control_period and integration_dt must be finite and positive");
    }
    if (singularity_soft_threshold_ < minimum_singular_value_) {
      throw std::runtime_error(
              "singularity_soft_threshold must not be smaller than minimum_singular_value");
    }
    if (world_gravity_.norm() < 1e-6) {
      throw std::runtime_error("world_gravity must be nonzero");
    }
  }

  void validate_joint_limits() const
  {
    for (Eigen::Index joint = 0; joint < static_cast<Eigen::Index>(kJointCount); ++joint) {
      if (kinematics_->lower_limits()(joint) + joint_limit_margin_ >=
        kinematics_->upper_limits()(joint) - joint_limit_margin_)
      {
        throw std::runtime_error("joint_limit_margin leaves an empty allowed range");
      }
    }
  }

  bool frame_is_valid(const std::string & frame, const char * source)
  {
    if (frame == world_frame_) {
      return true;
    }
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 2000,
      "%s frame is '%s'; expected '%s' and no transform is applied",
      source, frame.c_str(), world_frame_.c_str());
    return false;
  }

  static bool pose_is_finite(const geometry_msgs::msg::Pose & pose)
  {
    return std::isfinite(pose.position.x) && std::isfinite(pose.position.y) &&
           std::isfinite(pose.position.z) && std::isfinite(pose.orientation.x) &&
           std::isfinite(pose.orientation.y) && std::isfinite(pose.orientation.z) &&
           std::isfinite(pose.orientation.w);
  }

  bool update_pose_sample(
    PoseSample & sample,
    const geometry_msgs::msg::PoseStamped & message,
    const char * source)
  {
    if (!frame_is_valid(message.header.frame_id, source) || !pose_is_finite(message.pose)) {
      return false;
    }

    Eigen::Quaterniond orientation(
      message.pose.orientation.w, message.pose.orientation.x,
      message.pose.orientation.y, message.pose.orientation.z);
    if (orientation.norm() < 1e-9) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Rejected %s pose with a zero quaternion", source);
      return false;
    }
    orientation.normalize();
    if (sample.valid && orientation.dot(sample.orientation) < 0.0) {
      orientation.coeffs() *= -1.0;
    }

    const Eigen::Vector3d position(
      message.pose.position.x, message.pose.position.y, message.pose.position.z);
    const auto reception_time = now();
    const double previous_age = sample.valid ?
      (reception_time - sample.reception_time).seconds() : mocap_timeout_ + 1.0;
    if (sample.valid && previous_age >= 0.0 && previous_age <= mocap_timeout_) {
      const double position_jump = (position - sample.position).norm();
      const double orientation_jump =
        Eigen::AngleAxisd(sample.orientation.conjugate() * orientation).angle();
      if (position_jump > maximum_position_jump_ ||
        orientation_jump > maximum_orientation_jump_)
      {
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "Rejected %s mocap jump: %.3f m, %.3f rad", source,
          position_jump, orientation_jump);
        return false;
      }
    }

    sample.message = message;
    sample.message.pose.orientation.x = orientation.x();
    sample.message.pose.orientation.y = orientation.y();
    sample.message.pose.orientation.z = orientation.z();
    sample.message.pose.orientation.w = orientation.w();
    sample.position = position;
    sample.orientation = orientation;
    sample.reception_time = reception_time;
    sample.sample_time = rclcpp::Time(message.header.stamp, get_clock()->get_clock_type());
    if (sample.sample_time.nanoseconds() == 0) {
      sample.sample_time = reception_time;
      sample.message.header.stamp = reception_time;
    }
    sample.valid = true;
    return true;
  }

  void body_pose_callback(const geometry_msgs::msg::PoseStamped::SharedPtr message)
  {
    update_pose_sample(body_pose_, *message, "body mocap");
  }

  void tool_pose_callback(const geometry_msgs::msg::PoseStamped::SharedPtr message)
  {
    update_pose_sample(tool_pose_, *message, "tool mocap");
  }

  void desired_pose_callback(const geometry_msgs::msg::PoseStamped::SharedPtr message)
  {
    if (!frame_is_valid(message->header.frame_id, "desired tool") ||
      !pose_is_finite(message->pose))
    {
      return;
    }

    Eigen::Quaterniond orientation(
      message->pose.orientation.w, message->pose.orientation.x,
      message->pose.orientation.y, message->pose.orientation.z);
    if (orientation.norm() < 1e-9) {
      RCLCPP_WARN(get_logger(), "Rejected desired pose with a zero quaternion");
      return;
    }
    orientation.normalize();

    target_pose_ = *message;
    target_pose_.pose.orientation.x = orientation.x();
    target_pose_.pose.orientation.y = orientation.y();
    target_pose_.pose.orientation.z = orientation.z();
    target_pose_.pose.orientation.w = orientation.w();
    have_target_ = true;
  }

  bool read_joint_state(
    const sensor_msgs::msg::JointState & message,
    Eigen::VectorXd & position,
    Eigen::VectorXd & velocity) const
  {
    position.resize(kJointCount);
    velocity.resize(kJointCount);
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      std::size_t index = joint;
      if (!message.name.empty()) {
        index = message.name.size();
        for (std::size_t candidate = 0; candidate < message.name.size(); ++candidate) {
          if (message.name[candidate] == kJointNames[joint]) {
            index = candidate;
            break;
          }
        }
      }
      if (index >= message.position.size() || index >= message.velocity.size() ||
        !std::isfinite(message.position[index]) || !std::isfinite(message.velocity[index]))
      {
        return false;
      }
      position(static_cast<Eigen::Index>(joint)) = message.position[index];
      velocity(static_cast<Eigen::Index>(joint)) = message.velocity[index];
    }
    return true;
  }

  void joint_state_callback(const sensor_msgs::msg::JointState::SharedPtr message)
  {
    Eigen::VectorXd position;
    Eigen::VectorXd velocity;
    if (!read_joint_state(*message, position, velocity)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Rejected JointState: finite joint1..joint6 positions and velocities are required");
      return;
    }

    current_position_ = position;
    update_filtered_joint_velocity(velocity);
    joint_state_reception_time_ = now();
    have_joint_state_ = true;
  }

  void update_filtered_joint_velocity(const Eigen::VectorXd & raw_velocity)
  {
    const auto sample_time = std::chrono::steady_clock::now();
    if (!velocity_filter_initialized_ || joint_velocity_filter_cutoff_hz_ <= 0.0) {
      filtered_joint_velocity_ = raw_velocity;
      last_velocity_sample_time_ = sample_time;
      velocity_filter_initialized_ = true;
      return;
    }

    const double dt =
      std::chrono::duration<double>(sample_time - last_velocity_sample_time_).count();
    last_velocity_sample_time_ = sample_time;
    if (!std::isfinite(dt) || dt <= 0.0 || dt > 0.5) {
      filtered_joint_velocity_ = raw_velocity;
      return;
    }

    constexpr double kTwoPi = 6.28318530717958647692;
    const double alpha = std::clamp(
      -std::expm1(-kTwoPi * joint_velocity_filter_cutoff_hz_ * dt), 0.0, 1.0);
    filtered_joint_velocity_ += alpha * (raw_velocity - filtered_joint_velocity_);
  }

  bool sample_is_fresh(const PoseSample & sample, const rclcpp::Time & time) const
  {
    if (!sample.valid) {
      return false;
    }
    const double age = (time - sample.reception_time).seconds();
    return age >= 0.0 && age <= mocap_timeout_;
  }

  bool inputs_are_ready(std::string & reason)
  {
    const auto time = now();
    if (!sample_is_fresh(body_pose_, time)) {
      reason = "body mocap pose is missing or stale";
      return false;
    }
    if (!sample_is_fresh(tool_pose_, time)) {
      reason = "tool mocap pose is missing or stale";
      return false;
    }
    if (!have_joint_state_) {
      reason = "joint state is missing";
      return false;
    }
    const double joint_age = (time - joint_state_reception_time_).seconds();
    if (joint_age < 0.0 || joint_age > joint_state_timeout_) {
      reason = "joint state is stale";
      return false;
    }
    const double pose_skew = std::abs(
      (body_pose_.sample_time - tool_pose_.sample_time).seconds());
    if (pose_skew > maximum_pose_time_skew_) {
      reason = "body and tool mocap timestamps differ too much";
      return false;
    }
    return true;
  }

  void set_enabled_callback(
    const std_srvs::srv::SetBool::Request::SharedPtr request,
    std_srvs::srv::SetBool::Response::SharedPtr response)
  {
    if (!request->data) {
      active_ = false;
      faulted_ = false;
      set_state("DISABLED");
      response->success = true;
      response->message = "World controller is disabled and publishes no commands";
      return;
    }

    if (faulted_) {
      response->success = false;
      response->message = "Disable the controller once to clear FAULT before enabling again";
      return;
    }

    std::string reason;
    if (!inputs_are_ready(reason)) {
      response->success = false;
      response->message = reason;
      return;
    }

    if (capture_current_pose_on_enable_ || !have_target_) {
      target_pose_ = tool_pose_.message;
      target_pose_.header.frame_id = world_frame_;
      target_pose_.header.stamp = now();
      have_target_ = true;
    }

    active_ = true;
    set_state("ACTIVE");
    response->success = true;
    response->message = capture_current_pose_on_enable_ ?
      "World controller enabled; current tool pose captured as target" :
      "World controller enabled";
  }

  static Eigen::Vector3d orientation_error_world(
    const Eigen::Quaterniond & current,
    const Eigen::Quaterniond & desired)
  {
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

  static Eigen::Vector3d limit_norm(const Eigen::Vector3d & input, double maximum)
  {
    const double norm = input.norm();
    if (maximum <= 0.0 || norm <= maximum || norm < 1e-12) {
      return input;
    }
    return input * (maximum / norm);
  }

  void control_callback()
  {
    publish_pose_diagnostics();
    if (!active_) {
      return;
    }

    std::string reason;
    if (!inputs_are_ready(reason)) {
      enter_fault(reason);
      return;
    }
    if (!have_target_) {
      enter_fault("desired tool pose is missing");
      return;
    }

    try {
      const Eigen::Vector3d desired_position(
        target_pose_.pose.position.x,
        target_pose_.pose.position.y,
        target_pose_.pose.position.z);
      Eigen::Quaterniond desired_orientation(
        target_pose_.pose.orientation.w, target_pose_.pose.orientation.x,
        target_pose_.pose.orientation.y, target_pose_.pose.orientation.z);
      desired_orientation.normalize();

      const Eigen::Vector3d position_error_world =
        desired_position - tool_pose_.position;
      const Eigen::Vector3d orientation_error = orientation_error_world(
        tool_pose_.orientation, desired_orientation);

      const Eigen::Vector3d linear_correction_world = limit_norm(
        kp_position_ * position_error_world, max_linear_correction_);
      const Eigen::Vector3d angular_correction_world = limit_norm(
        kp_orientation_ * orientation_error, max_angular_correction_);

      const Eigen::Matrix3d rotation_world_from_base =
        body_pose_.orientation.toRotationMatrix();
      Eigen::Matrix<double, 6, 1> requested_tool_velocity_base;
      requested_tool_velocity_base.head<3>() =
        rotation_world_from_base.transpose() * linear_correction_world;
      requested_tool_velocity_base.tail<3>() =
        rotation_world_from_base.transpose() * angular_correction_world;

      const Eigen::Matrix<double, 6, 6> jacobian =
        kinematics_->tool_jacobian(current_position_);
      const Eigen::JacobiSVD<Eigen::Matrix<double, 6, 6>> svd(jacobian);
      const double minimum_singular_value = svd.singularValues().minCoeff();
      if (!std::isfinite(minimum_singular_value) ||
        minimum_singular_value < minimum_singular_value_)
      {
        enter_fault("tool Jacobian is too close to singular");
        return;
      }

      double damping = jacobian_damping_;
      if (minimum_singular_value < singularity_soft_threshold_ &&
        singularity_soft_threshold_ > minimum_singular_value_)
      {
        const double ratio =
          (singularity_soft_threshold_ - minimum_singular_value) /
          (singularity_soft_threshold_ - minimum_singular_value_);
        damping += singularity_extra_damping_ * ratio * ratio;
      }

      const Eigen::Matrix<double, 6, 6> regularized =
        jacobian * jacobian.transpose() +
        damping * damping * Eigen::Matrix<double, 6, 6>::Identity();
      Eigen::VectorXd desired_joint_velocity = jacobian.transpose() *
        regularized.ldlt().solve(requested_tool_velocity_base);

      for (std::size_t joint = 0; joint < kJointCount; ++joint) {
        const auto index = static_cast<Eigen::Index>(joint);
        desired_joint_velocity(index) = std::clamp(
          desired_joint_velocity(index),
          -max_joint_velocity_[joint], max_joint_velocity_[joint]);
      }

      Eigen::VectorXd desired_joint_position =
        current_position_ + integration_dt_ * desired_joint_velocity;
      for (std::size_t joint = 0; joint < kJointCount; ++joint) {
        const auto index = static_cast<Eigen::Index>(joint);
        desired_joint_position(index) = std::clamp(
          desired_joint_position(index),
          kinematics_->lower_limits()(index) + joint_limit_margin_,
          kinematics_->upper_limits()(index) - joint_limit_margin_);
      }

      const Eigen::Vector3d gravity_in_base =
        rotation_world_from_base.transpose() * world_gravity_;
      const Eigen::VectorXd gravity_torque =
        kinematics_->gravity(current_position_, gravity_in_base);
      Eigen::VectorXd commanded_torque(kJointCount);
      for (std::size_t joint = 0; joint < kJointCount; ++joint) {
        const auto index = static_cast<Eigen::Index>(joint);
        commanded_torque(index) = std::clamp(
          gravity_scale_ * gravity_torque(index) +
          ku_[joint] * desired_joint_velocity(index) -
          joint_damping_[joint] * filtered_joint_velocity_(index),
          -max_torque_[joint], max_torque_[joint]);
      }

      publish_commands(
        desired_joint_position, desired_joint_velocity, commanded_torque);
      publish_error(position_error_world, orientation_error);
    } catch (const std::exception & error) {
      enter_fault(std::string("world control failed: ") + error.what());
    }
  }

  void publish_commands(
    const Eigen::VectorXd & position,
    const Eigen::VectorXd & velocity,
    const Eigen::VectorXd & torque)
  {
    a_l1_msgs::msg::Al1JointCommand command;
    command.header.stamp = now();
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const auto index = static_cast<Eigen::Index>(joint);
      command.q_des[joint] = position(index);
      command.dq_des[joint] = velocity(index);
      command.kp[joint] = 0.0;
      command.kd[joint] = 0.0;
      command.tau_ff[joint] = torque(index);
    }
    command_publisher_->publish(command);
  }

  void publish_pose_diagnostics()
  {
    if (tool_pose_.valid) {
      measured_pose_publisher_->publish(tool_pose_.message);
    }
    if (have_target_) {
      auto target = target_pose_;
      target.header.stamp = now();
      active_target_publisher_->publish(target);
    }
  }

  void publish_error(
    const Eigen::Vector3d & position_error,
    const Eigen::Vector3d & orientation_error)
  {
    geometry_msgs::msg::TwistStamped output;
    output.header.stamp = now();
    output.header.frame_id = world_frame_;
    output.twist.linear.x = position_error.x();
    output.twist.linear.y = position_error.y();
    output.twist.linear.z = position_error.z();
    output.twist.angular.x = orientation_error.x();
    output.twist.angular.y = orientation_error.y();
    output.twist.angular.z = orientation_error.z();
    error_publisher_->publish(output);
  }

  void enter_fault(const std::string & reason)
  {
    active_ = false;
    faulted_ = true;
    RCLCPP_ERROR(get_logger(), "World controller FAULT: %s", reason.c_str());
    set_state("FAULT: " + reason);
  }

  void set_state(const std::string & state)
  {
    if (state == state_) {
      return;
    }
    state_ = state;
    std_msgs::msg::String output;
    output.data = state;
    state_publisher_->publish(output);
  }

  std::unique_ptr<WorldKinematics> kinematics_;

  rclcpp::TimerBase::SharedPtr control_timer_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr body_pose_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr tool_pose_subscription_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr desired_pose_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_subscription_;
  rclcpp::Publisher<a_l1_msgs::msg::Al1JointCommand>::SharedPtr command_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr measured_pose_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr active_target_publisher_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr error_publisher_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_publisher_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr enable_service_;

  PoseSample body_pose_;
  PoseSample tool_pose_;
  geometry_msgs::msg::PoseStamped target_pose_;
  Eigen::VectorXd current_position_ = Eigen::VectorXd::Zero(kJointCount);
  Eigen::VectorXd filtered_joint_velocity_ = Eigen::VectorXd::Zero(kJointCount);
  rclcpp::Time joint_state_reception_time_{0, 0, RCL_ROS_TIME};
  std::chrono::steady_clock::time_point last_velocity_sample_time_{};

  std::array<double, kJointCount> ku_{};
  std::array<double, kJointCount> joint_damping_{};
  std::array<double, kJointCount> max_joint_velocity_{};
  std::array<double, kJointCount> max_torque_{};
  Eigen::Vector3d world_gravity_{0.0, 0.0, -9.81};

  std::string world_frame_;
  std::string base_frame_;
  std::string tool_frame_;
  std::string state_;

  double control_period_{0.01};
  double integration_dt_{0.01};
  double kp_position_{2.0};
  double kp_orientation_{1.0};
  double max_linear_correction_{0.15};
  double max_angular_correction_{0.5};
  double jacobian_damping_{0.1};
  double singularity_soft_threshold_{0.08};
  double singularity_extra_damping_{0.2};
  double minimum_singular_value_{0.0};
  double joint_velocity_filter_cutoff_hz_{10.0};
  double gravity_scale_{1.0};
  double joint_limit_margin_{0.02};
  double mocap_timeout_{0.1};
  double joint_state_timeout_{0.1};
  double maximum_pose_time_skew_{0.03};
  double maximum_position_jump_{0.1};
  double maximum_orientation_jump_{0.52};

  bool capture_current_pose_on_enable_{true};
  bool velocity_filter_initialized_{false};
  bool have_joint_state_{false};
  bool have_target_{false};
  bool active_{false};
  bool faulted_{false};
};

constexpr std::array<const char *, WorldControllerNode::kJointCount>
WorldControllerNode::kJointNames;

}  // namespace a_l1_world_control

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<a_l1_world_control::WorldControllerNode>());
  rclcpp::shutdown();
  return 0;
}
