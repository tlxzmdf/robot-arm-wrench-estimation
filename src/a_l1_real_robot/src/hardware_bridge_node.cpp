#include "a_l1_real_robot/protocol_v1.hpp"
#include "a_l1_real_robot/serial_transport.hpp"

#include <a_l1_msgs/msg/al1_joint_command.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace a_l1_real_robot
{

class HardwareBridgeNode : public rclcpp::Node
{
public:
  HardwareBridgeNode()
  : Node("a_l1_hardware_bridge")
  {
    port_name_ = declare_parameter<std::string>("port_name", "/dev/ttyUSB0");
    baud_rate_ = static_cast<uint32_t>(declare_parameter<int64_t>("baud_rate", 921600));
    serial_timeout_ms_ = static_cast<uint32_t>(
      declare_parameter<int64_t>("serial_timeout_ms", 10));
    const double control_period = declare_parameter<double>("control_period", 0.01);

    command_timeout_ = declare_parameter<double>("command_timeout", 0.1);
    feedback_timeout_ = declare_parameter<double>("feedback_timeout", 0.1);
    arming_ramp_duration_ = declare_parameter<double>("arming_ramp_duration", 1.0);
    disarming_ramp_duration_ = declare_parameter<double>("disarming_ramp_duration", 1.0);
    arming_max_position_error_ =
      declare_parameter<double>("arming_max_position_error", 1.2);
    arming_max_velocity_ = declare_parameter<double>("arming_max_velocity", 0.1);
    motor_output_allowed_ = declare_parameter<bool>("enable_motor_output", false);

    validate_scalar_parameters(
      static_cast<int64_t>(baud_rate_), static_cast<int64_t>(serial_timeout_ms_), control_period);

    max_velocity_ = read_six_values(
      "max_velocity", {25.0, 25.0, 25.0, 15.0, 15.0, 15.0}, true);
    max_torque_ = read_six_values(
      "max_torque", {9.0, 9.0, 9.0, 1.6, 1.6, 1.6}, true);
    max_kp_ = read_six_values(
      "max_kp", {5.0, 5.0, 5.0, 1.0, 1.0, 1.0}, true);
    max_kd_ = read_six_values(
      "max_kd", {2.0, 2.0, 2.0, 0.5, 0.5, 0.5}, true);
    lower_limit_ = read_six_values(
      "lower_limit", {-4.0, -3.14, -1.57, -4.0, -2.0, -4.0});
    upper_limit_ = read_six_values(
      "upper_limit", {4.0, 1.57, 1.57, 4.0, 2.0, 4.0});
    joint_direction_ = read_six_values(
      "joint_direction", {1.0, 1.0, 1.0, -1.0, -1.0, -1.0});
    joint_offset_ = read_six_values(
      "joint_offset", {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    validate_joint_parameters();

    const std::string command_topic =
      declare_parameter<std::string>("command_topic", "/a_l1/joint_command");
    const std::string joint_state_topic =
      declare_parameter<std::string>("joint_state_topic", "/joint_states");

    transport_ = std::make_unique<SerialTransport>(
      port_name_, baud_rate_, serial_timeout_ms_);

    joint_state_publisher_ = create_publisher<sensor_msgs::msg::JointState>(
      joint_state_topic, rclcpp::SensorDataQoS());
    command_sent_publisher_ =
      create_publisher<a_l1_msgs::msg::Al1JointCommand>(
      "/a_l1_real_robot/command_sent", rclcpp::QoS(10).reliable());
    state_publisher_ = create_publisher<std_msgs::msg::String>(
      "/a_l1_real_robot/state", rclcpp::QoS(1).reliable().transient_local());

    // Serial writes run on the control timer. Keep the command callback on
    // another thread so a USB stall cannot freeze the freshness timestamp.
    command_callback_group_ = create_callback_group(
      rclcpp::CallbackGroupType::MutuallyExclusive);
    rclcpp::SubscriptionOptions command_options;
    command_options.callback_group = command_callback_group_;
    command_subscription_ =
      create_subscription<a_l1_msgs::msg::Al1JointCommand>(
      command_topic, rclcpp::SensorDataQoS().keep_last(10),
      std::bind(&HardwareBridgeNode::command_callback, this, std::placeholders::_1),
      command_options);

    arm_service_ = create_service<std_srvs::srv::SetBool>(
      "/a_l1_real_robot/set_armed",
      std::bind(
        &HardwareBridgeNode::set_armed_callback, this,
        std::placeholders::_1, std::placeholders::_2));

    const auto timer_period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(std::max(control_period, 0.001)));
    control_timer_ = create_wall_timer(
      timer_period, std::bind(&HardwareBridgeNode::control_cycle, this));

    publish_state();
    RCLCPP_INFO(
      get_logger(), "Opened %s at %lld baud; initial state is DISARMED",
      port_name_.c_str(), static_cast<long long>(baud_rate_));
    if (motor_output_allowed_) {
      RCLCPP_WARN(
        get_logger(),
        "Motor output is permitted, but remains DISARMED until the arm service succeeds");
    } else {
      RCLCPP_WARN(
        get_logger(),
        "Read-only lock is active; no motor command frames will be transmitted");
    }
  }

  ~HardwareBridgeNode() override
  {
    if (motor_frames_active_ && transport_ && transport_->is_open()) {
      try {
        send_zero_output();
      } catch (const std::exception &) {
      }
    }
  }

private:
  static constexpr std::size_t kJointCount = 6;
  static constexpr std::size_t kWireJointCount = 7;
  static constexpr std::array<const char *, kJointCount> kJointNames = {
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"};

  struct JointCommand
  {
    std::array<double, kJointCount> position{};
    std::array<double, kJointCount> velocity{};
    std::array<double, kJointCount> kp{};
    std::array<double, kJointCount> kd{};
    std::array<double, kJointCount> torque{};
  };

  enum class ArmState
  {
    disarmed,
    arming,
    armed,
    disarming,
    fault
  };

  static const char * state_name(ArmState state)
  {
    switch (state) {
      case ArmState::disarmed:
        return "DISARMED";
      case ArmState::arming:
        return "ARMING";
      case ArmState::armed:
        return "ARMED";
      case ArmState::disarming:
        return "DISARMING";
      case ArmState::fault:
        return "FAULT";
    }
    return "UNKNOWN";
  }

  void validate_scalar_parameters(
    int64_t baud_rate, int64_t serial_timeout_ms, double control_period) const
  {
    if (baud_rate <= 0 ||
      baud_rate > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
    {
      throw std::runtime_error("baud_rate is outside the uint32 range");
    }
    if (serial_timeout_ms < 0 ||
      serial_timeout_ms > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
    {
      throw std::runtime_error("serial_timeout_ms is outside the uint32 range");
    }

    const std::array<double, 6> positive_values = {
      control_period, command_timeout_, feedback_timeout_,
      arming_ramp_duration_, disarming_ramp_duration_, arming_max_position_error_};
    for (const double value : positive_values) {
      if (!std::isfinite(value) || value <= 0.0) {
        throw std::runtime_error("Control, timeout, ramp, and arming parameters must be positive");
      }
    }
    if (!std::isfinite(arming_max_velocity_) || arming_max_velocity_ < 0.0) {
      throw std::runtime_error("arming_max_velocity must be finite and nonnegative");
    }
  }

  std::array<double, kJointCount> read_six_values(
    const std::string & parameter_name,
    const std::vector<double> & defaults,
    bool require_nonnegative = false)
  {
    const auto values = declare_parameter<std::vector<double>>(parameter_name, defaults);
    if (values.size() != kJointCount) {
      throw std::runtime_error(parameter_name + " must contain exactly six values");
    }

    std::array<double, kJointCount> result{};
    for (std::size_t index = 0; index < kJointCount; ++index) {
      if (!std::isfinite(values[index]) || (require_nonnegative && values[index] < 0.0)) {
        throw std::runtime_error(parameter_name + " contains an invalid value");
      }
      result[index] = values[index];
    }
    return result;
  }

  void validate_joint_parameters() const
  {
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      if (lower_limit_[joint] >= upper_limit_[joint]) {
        throw std::runtime_error("Each lower_limit must be smaller than upper_limit");
      }
      if (joint_direction_[joint] != 1.0 && joint_direction_[joint] != -1.0) {
        throw std::runtime_error("Each joint_direction must be either 1 or -1");
      }
    }
  }

  void command_callback(
    const a_l1_msgs::msg::Al1JointCommand::SharedPtr message)
  {
    JointCommand incoming;
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const std::array<double, 5> values = {
        message->q_des[joint], message->dq_des[joint], message->kp[joint],
        message->kd[joint], message->tau_ff[joint]};
      if (!std::all_of(values.begin(), values.end(), [](double value) {
          return std::isfinite(value);
        }))
      {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "Rejected MIT command: all six command sets must be finite");
        return;
      }
      if (message->kp[joint] < 0.0 || message->kd[joint] < 0.0) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "Rejected MIT command: kp and kd must be nonnegative");
        return;
      }

      incoming.position[joint] = message->q_des[joint];
      incoming.velocity[joint] = message->dq_des[joint];
      incoming.kp[joint] = message->kp[joint];
      incoming.kd[joint] = message->kd[joint];
      incoming.torque[joint] = message->tau_ff[joint];
    }

    const std::lock_guard<std::mutex> lock(command_mutex_);
    desired_command_ = incoming;
    last_command_time_ = now();
    have_command_ = true;
  }

  void set_armed_callback(
    const std_srvs::srv::SetBool::Request::SharedPtr request,
    std_srvs::srv::SetBool::Response::SharedPtr response)
  {
    if (request->data) {
      handle_arm_request(*response);
    } else {
      handle_disarm_request(*response);
    }
  }

  void handle_arm_request(std_srvs::srv::SetBool::Response & response)
  {
    if (!motor_output_allowed_) {
      response.success = false;
      response.message = "Read-only lock is active; relaunch with enable_motor_output:=true";
      return;
    }
    if (state_ == ArmState::armed || state_ == ArmState::arming) {
      response.success = true;
      response.message = std::string("Arm is already ") + state_name(state_);
      return;
    }
    if (state_ == ArmState::disarming) {
      response.success = false;
      response.message = "Wait for disarming to finish";
      return;
    }
    if (state_ == ArmState::fault) {
      response.success = false;
      response.message = "Clear FAULT by requesting disarm before arming again";
      return;
    }

    std::string rejection_reason;
    if (!arming_checks_pass(rejection_reason)) {
      response.success = false;
      response.message = rejection_reason;
      return;
    }

    hold_position_ = measured_position_;
    active_scale_ = 0.0;
    transition_start_time_ = now();
    motor_frames_active_ = true;
    set_state(ArmState::arming, "Arming checks passed; ramping at measured position");
    response.success = true;
    response.message = "Arming accepted; gains and feed-forward torque are ramping up";
  }

  void handle_disarm_request(std_srvs::srv::SetBool::Response & response)
  {
    if (state_ == ArmState::disarmed) {
      response.success = true;
      response.message = "Arm is already DISARMED";
      return;
    }
    if (state_ == ArmState::fault) {
      if (motor_frames_active_) {
        try {
          send_zero_output();
        } catch (const std::exception & error) {
          response.success = false;
          response.message = std::string("Failed to send zero output: ") + error.what();
          return;
        }
      }
      active_scale_ = 0.0;
      motor_frames_active_ = false;
      set_state(ArmState::disarmed, "FAULT cleared by explicit disarm request");
      response.success = true;
      response.message = "FAULT cleared; arm is DISARMED";
      return;
    }
    if (state_ == ArmState::disarming) {
      response.success = true;
      response.message = "Arm is already DISARMING";
      return;
    }

    begin_disarming("Explicit disarm request");
    response.success = true;
    response.message = "Disarming accepted; gains and feed-forward torque are ramping down";
  }

  bool arming_checks_pass(std::string & reason) const
  {
    if (!feedback_ready_and_fresh()) {
      reason = "Fresh position, velocity, and torque feedback are required";
      return false;
    }
    JointCommand command;
    if (!copy_fresh_command(command)) {
      reason = "A fresh six-joint MIT command is required";
      return false;
    }

    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      if (measured_position_[joint] < lower_limit_[joint] ||
        measured_position_[joint] > upper_limit_[joint])
      {
        reason = std::string(kJointNames[joint]) +
          " is outside its configured position limits";
        return false;
      }
      if (std::abs(measured_velocity_[joint]) > arming_max_velocity_) {
        reason = std::string(kJointNames[joint]) + " is moving too fast to arm";
        return false;
      }
      if (std::abs(command.position[joint] - measured_position_[joint]) >
        arming_max_position_error_)
      {
        reason = std::string(kJointNames[joint]) +
          " desired position is too far from its measured position";
        return false;
      }
    }
    return true;
  }

  void control_cycle()
  {
    try {
      read_feedback();
      update_and_publish_joint_state();
      update_arm_state();
    } catch (const std::exception & error) {
      if (state_ == ArmState::arming || state_ == ArmState::armed) {
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "Serial error while holding: %s", error.what());
        reopen_transport();
        return;
      }
      enter_fault(std::string("Hardware bridge cycle failed: ") + error.what());
    }
  }

  void read_feedback()
  {
    const auto bytes = transport_->read_available();
    for (const uint8_t byte : bytes) {
      const auto decoded = protocol_.feed(byte);
      if (!decoded) {
        continue;
      }
      const auto reception_time = now();
      switch (*decoded) {
        case FeedbackType::position:
          last_position_feedback_time_ = reception_time;
          have_position_feedback_ = true;
          break;
        case FeedbackType::velocity:
          last_velocity_feedback_time_ = reception_time;
          have_velocity_feedback_ = true;
          break;
        case FeedbackType::torque:
          last_torque_feedback_time_ = reception_time;
          have_torque_feedback_ = true;
          break;
        case FeedbackType::voltage:
        case FeedbackType::temperature:
          break;
      }
    }
  }

  bool feedback_is_fresh(const rclcpp::Time & timestamp) const
  {
    const double age = (now() - timestamp).seconds();
    return age >= 0.0 && age <= feedback_timeout_;
  }

  bool feedback_ready_and_fresh() const
  {
    return have_position_feedback_ && have_velocity_feedback_ && have_torque_feedback_ &&
           feedback_is_fresh(last_position_feedback_time_) &&
           feedback_is_fresh(last_velocity_feedback_time_) &&
           feedback_is_fresh(last_torque_feedback_time_);
  }

  void update_and_publish_joint_state()
  {
    if (!feedback_ready_and_fresh()) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Waiting for fresh position, velocity, and torque feedback frames");
      return;
    }

    const auto & feedback = protocol_.feedback();
    sensor_msgs::msg::JointState output;
    output.header.stamp = now();
    output.name.assign(kJointNames.begin(), kJointNames.end());
    output.position.resize(kJointCount);
    output.velocity.resize(kJointCount);
    output.effort.resize(kJointCount);

    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      if (!std::isfinite(feedback.position[joint]) ||
        !std::isfinite(feedback.velocity[joint]) ||
        !std::isfinite(feedback.torque[joint]))
      {
        throw std::runtime_error("Received non-finite motor feedback");
      }

      measured_position_[joint] =
        joint_direction_[joint] * feedback.position[joint] + joint_offset_[joint];
      measured_velocity_[joint] = joint_direction_[joint] * feedback.velocity[joint];
      measured_torque_[joint] = joint_direction_[joint] * feedback.torque[joint];
      output.position[joint] = measured_position_[joint];
      output.velocity[joint] = measured_velocity_[joint];
      output.effort[joint] = measured_torque_[joint];
    }
    joint_state_publisher_->publish(output);
  }

  bool command_is_fresh_unlocked() const
  {
    if (!have_command_) {
      return false;
    }
    const double age = (now() - last_command_time_).seconds();
    return age >= 0.0 && age <= command_timeout_;
  }

  bool copy_fresh_command(JointCommand & command) const
  {
    const std::lock_guard<std::mutex> lock(command_mutex_);
    if (!command_is_fresh_unlocked()) {
      return false;
    }
    command = desired_command_;
    return true;
  }

  bool copy_command(JointCommand & command, bool require_fresh) const
  {
    const std::lock_guard<std::mutex> lock(command_mutex_);
    if (!have_command_) {
      return false;
    }
    command = desired_command_;
    return !require_fresh || command_is_fresh_unlocked();
  }

  void update_arm_state()
  {
    if (state_ == ArmState::disarmed || state_ == ArmState::fault) {
      return;
    }
    if (!feedback_ready_and_fresh()) {
      if (state_ == ArmState::arming || state_ == ArmState::armed) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "Motor feedback paused. Holding the current position and staying enabled.");
        JointCommand command;
        const bool have_command = copy_command(command, false);
        hold_without_new_command(command, have_command);
        return;
      }
      enter_fault("Motor feedback became stale while output was active");
      return;
    }

    JointCommand command;
    const bool have_command = copy_command(command, false);
    const bool command_fresh = have_command && copy_fresh_command(command);
    if ((state_ == ArmState::arming || state_ == ArmState::armed) && !command_fresh) {
      hold_without_new_command(command, have_command);
      return;
    }
    command_hold_latched_ = false;

    switch (state_) {
      case ArmState::arming:
        update_arming(command);
        break;
      case ArmState::armed:
        active_scale_ = 1.0;
        send_control(command, active_scale_, false);
        break;
      case ArmState::disarming:
        update_disarming(command);
        break;
      case ArmState::disarmed:
      case ArmState::fault:
        break;
    }
  }

  void update_arming(const JointCommand & command)
  {
    const double elapsed = (now() - transition_start_time_).seconds();
    active_scale_ = std::clamp(elapsed / arming_ramp_duration_, 0.0, 1.0);
    send_control(command, active_scale_, true);
    if (active_scale_ >= 1.0) {
      set_state(ArmState::armed, "Arming ramp completed");
    }
  }

  void reopen_transport()
  {
    const rclcpp::Time current = now();
    if (last_reopen_time_.nanoseconds() != 0 &&
      (current - last_reopen_time_).seconds() < 0.5)
    {
      return;
    }
    last_reopen_time_ = current;
    try {
      transport_ = std::make_unique<SerialTransport>(
        port_name_, baud_rate_, serial_timeout_ms_);
      RCLCPP_WARN(get_logger(), "Reopened %s", port_name_.c_str());
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000, "Serial reopen failed: %s", error.what());
    }
  }

  void hold_without_new_command(const JointCommand & command, bool have_command)
  {
    if (!have_command) {
      return;
    }
    if (state_ == ArmState::arming) {
      update_arming(command);
      return;
    }
    if (!command_hold_latched_) {
      hold_position_ = measured_position_;
      command_hold_latched_ = true;
      RCLCPP_WARN(
        get_logger(),
        "Joint command paused. Holding the current position and staying %s.",
        state_name(state_));
    }
    active_scale_ = 1.0;
    send_control(command, active_scale_, true);
  }

  void begin_disarming(const std::string & reason)
  {
    hold_position_ = measured_position_;
    disarm_start_scale_ = active_scale_;
    transition_start_time_ = now();
    set_state(ArmState::disarming, reason);
  }

  void update_disarming(const JointCommand & command)
  {
    const double elapsed = (now() - transition_start_time_).seconds();
    const double fraction =
      std::clamp(elapsed / disarming_ramp_duration_, 0.0, 1.0);
    active_scale_ = disarm_start_scale_ * (1.0 - fraction);
    send_control(command, active_scale_, true);
    if (fraction >= 1.0) {
      send_zero_output();
      active_scale_ = 0.0;
      motor_frames_active_ = false;
      set_state(ArmState::disarmed, "Disarming ramp completed");
    }
  }

  void send_control(const JointCommand & command, double scale, bool hold_position)
  {
    std::array<double, kWireJointCount> wire_position{};
    std::array<double, kWireJointCount> wire_velocity{};
    std::array<double, kWireJointCount> wire_torque{};
    std::array<double, kWireJointCount> wire_kp{};
    std::array<double, kWireJointCount> wire_kd{};

    a_l1_msgs::msg::Al1JointCommand effective;
    effective.header.stamp = now();

    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const double requested_position =
        hold_position ? hold_position_[joint] : command.position[joint];
      const double requested_velocity = hold_position ? 0.0 : command.velocity[joint];
      const double q = std::clamp(
        requested_position, lower_limit_[joint], upper_limit_[joint]);
      const double dq = std::clamp(
        requested_velocity, -max_velocity_[joint], max_velocity_[joint]);
      const double tau = std::clamp(
        scale * command.torque[joint], -max_torque_[joint], max_torque_[joint]);
      const double kp = scale * std::clamp(command.kp[joint], 0.0, max_kp_[joint]);
      const double kd = scale * std::clamp(command.kd[joint], 0.0, max_kd_[joint]);

      wire_position[joint] = joint_direction_[joint] * (q - joint_offset_[joint]);
      wire_velocity[joint] = joint_direction_[joint] * dq;
      wire_torque[joint] = joint_direction_[joint] * tau;
      wire_kp[joint] = kp;
      wire_kd[joint] = kd;

      effective.q_des[joint] = q;
      effective.dq_des[joint] = dq;
      effective.tau_ff[joint] = tau;
      effective.kp[joint] = kp;
      effective.kd[joint] = kd;
    }

    transport_->write(
      protocol_.encode_command(
        wire_position, wire_velocity, wire_torque, wire_kp, wire_kd));
    command_sent_publisher_->publish(effective);
  }

  void send_zero_output()
  {
    const std::array<double, kWireJointCount> zeros{};
    transport_->write(protocol_.encode_command(zeros, zeros, zeros, zeros, zeros));

    a_l1_msgs::msg::Al1JointCommand effective;
    effective.header.stamp = now();
    command_sent_publisher_->publish(effective);
  }

  void enter_fault(const std::string & reason)
  {
    const bool output_was_active = motor_frames_active_;
    if (state_ != ArmState::fault) {
      RCLCPP_ERROR(get_logger(), "%s", reason.c_str());
    }
    active_scale_ = 0.0;
    state_ = ArmState::fault;
    publish_state();
    if (output_was_active && transport_ && transport_->is_open()) {
      try {
        send_zero_output();
      } catch (const std::exception & error) {
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "Failed to send zero output while entering FAULT: %s", error.what());
      }
    }
    motor_frames_active_ = false;
  }

  void set_state(ArmState new_state, const std::string & reason)
  {
    if (state_ != new_state) {
      RCLCPP_INFO(
        get_logger(), "State %s -> %s: %s",
        state_name(state_), state_name(new_state), reason.c_str());
      state_ = new_state;
      publish_state();
    }
  }

  void publish_state()
  {
    if (!state_publisher_) {
      return;
    }
    std_msgs::msg::String message;
    message.data = state_name(state_);
    state_publisher_->publish(message);
  }

  std::string port_name_;
  uint32_t baud_rate_{921600};
  uint32_t serial_timeout_ms_{10};
  rclcpp::Time last_reopen_time_{0, 0, RCL_ROS_TIME};
  ProtocolV1 protocol_;
  std::unique_ptr<SerialTransport> transport_;
  rclcpp::TimerBase::SharedPtr control_timer_;

  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_publisher_;
  rclcpp::Publisher<a_l1_msgs::msg::Al1JointCommand>::SharedPtr
    command_sent_publisher_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr state_publisher_;
  rclcpp::CallbackGroup::SharedPtr command_callback_group_;
  rclcpp::Subscription<a_l1_msgs::msg::Al1JointCommand>::SharedPtr
    command_subscription_;
  mutable std::mutex command_mutex_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr arm_service_;

  JointCommand desired_command_;
  std::array<double, kJointCount> measured_position_{};
  std::array<double, kJointCount> measured_velocity_{};
  std::array<double, kJointCount> measured_torque_{};
  std::array<double, kJointCount> hold_position_{};
  std::array<double, kJointCount> max_velocity_{};
  std::array<double, kJointCount> max_torque_{};
  std::array<double, kJointCount> max_kp_{};
  std::array<double, kJointCount> max_kd_{};
  std::array<double, kJointCount> lower_limit_{};
  std::array<double, kJointCount> upper_limit_{};
  std::array<double, kJointCount> joint_direction_{};
  std::array<double, kJointCount> joint_offset_{};

  rclcpp::Time last_command_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_position_feedback_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_velocity_feedback_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_torque_feedback_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time transition_start_time_{0, 0, RCL_ROS_TIME};

  double command_timeout_{0.1};
  double feedback_timeout_{0.1};
  double arming_ramp_duration_{1.0};
  double disarming_ramp_duration_{1.0};
  double arming_max_position_error_{0.1};
  double arming_max_velocity_{0.1};
  double active_scale_{0.0};
  double disarm_start_scale_{0.0};

  ArmState state_{ArmState::disarmed};
  bool motor_output_allowed_{false};
  bool motor_frames_active_{false};
  bool have_command_{false};
  bool command_hold_latched_{false};
  bool have_position_feedback_{false};
  bool have_velocity_feedback_{false};
  bool have_torque_feedback_{false};
};

constexpr std::array<const char *, HardwareBridgeNode::kJointCount>
HardwareBridgeNode::kJointNames;

}  // namespace a_l1_real_robot

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 2);
    auto node = std::make_shared<a_l1_real_robot::HardwareBridgeNode>();
    executor.add_node(node);
    executor.spin();
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("a_l1_hardware_bridge"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
