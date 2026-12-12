#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "a_l1_msgs/msg/al1_joint_command.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"

using namespace std::chrono_literals;

class CommandToEffortNode : public rclcpp::Node
{
public:
  CommandToEffortNode()
  : Node("command_to_effort_node")
  {
    const auto command_topic =
      declare_parameter<std::string>("command_topic", "/a_l1/joint_command");
    const auto joint_state_topic =
      declare_parameter<std::string>("joint_state_topic", "/joint_states");
    const auto effort_topic = declare_parameter<std::string>(
      "effort_topic", "/arm_effort_controller/commands");

    command_timeout_ =
      declare_parameter<double>("command_timeout", 0.2);

    use_parameter_gains_ =
      declare_parameter<bool>("use_parameter_gains", false);

    const auto limits =
      declare_parameter<std::vector<double>>(
        "effort_limits",
        {20.0, 12.0, 12.0, 3.0, 3.0, 3.0});

    const auto default_kp =
      declare_parameter<std::vector<double>>(
        "default_kp",
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});

    const auto default_kd =
      declare_parameter<std::vector<double>>(
        "default_kd",
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});

    if (limits.size() != 6 ||
        default_kp.size() != 6 ||
        default_kd.size() != 6) {
      throw std::runtime_error(
        "effort_limits, default_kp, and default_kd "
        "must each contain exactly six values");
    }

    std::copy(
      limits.begin(),
      limits.end(),
      effort_limits_.begin());

    std::copy(
      default_kp.begin(),
      default_kp.end(),
      default_kp_.begin());

    std::copy(
      default_kd.begin(),
      default_kd.end(),
      default_kd_.begin());

    command_sub_ =
      create_subscription<a_l1_msgs::msg::Al1JointCommand>(
        command_topic,
        10,
        std::bind(
          &CommandToEffortNode::command_callback,
          this,
          std::placeholders::_1));

    state_sub_ =
      create_subscription<sensor_msgs::msg::JointState>(
        joint_state_topic,
        10,
        std::bind(
          &CommandToEffortNode::state_callback,
          this,
          std::placeholders::_1));

    effort_pub_ =
      create_publisher<std_msgs::msg::Float64MultiArray>(
        effort_topic,
        10);

    timer_ = create_wall_timer(
      10ms,
      std::bind(
        &CommandToEffortNode::control_callback,
        this));

    RCLCPP_INFO(
      get_logger(),
      "A-L1 command-to-effort bridge started");
  }

private:
  void command_callback(
    const a_l1_msgs::msg::Al1JointCommand::SharedPtr msg)
  {
    command_ = *msg;
    last_command_time_ = now();
    have_command_ = true;
  }

  void state_callback(
    const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    std::array<double, 6> new_position{};
    std::array<double, 6> new_velocity{};

    for (size_t i = 0; i < joint_names_.size(); ++i) {
      const auto iterator =
        std::find(
          msg->name.begin(),
          msg->name.end(),
          joint_names_[i]);

      if (iterator == msg->name.end()) {
        return;
      }

      const size_t index =
        static_cast<size_t>(
          std::distance(msg->name.begin(), iterator));

      if (index >= msg->position.size() ||
          index >= msg->velocity.size()) {
        return;
      }

      new_position[i] = msg->position[index];
      new_velocity[i] = msg->velocity[index];

      if (!std::isfinite(new_position[i]) ||
          !std::isfinite(new_velocity[i])) {
        return;
      }
    }

    position_ = new_position;
    velocity_ = new_velocity;
    have_state_ = true;
  }

  void control_callback()
  {
    std_msgs::msg::Float64MultiArray effort_message;
    effort_message.data.assign(6, 0.0);

    if (!have_command_ || !have_state_) {
      effort_pub_->publish(effort_message);
      return;
    }

    const double command_age =
      (now() - last_command_time_).seconds();

    if (command_age > command_timeout_ ||
        command_age < 0.0) {
      effort_pub_->publish(effort_message);
      return;
    }

    for (size_t i = 0; i < 6; ++i) {
      const double kp =
        use_parameter_gains_
        ? default_kp_[i]
        : command_.kp[i];

      const double kd =
        use_parameter_gains_
        ? default_kd_[i]
        : command_.kd[i];

      double torque =
        kp * (command_.q_des[i] - position_[i])
        + kd * (command_.dq_des[i] - velocity_[i])
        + command_.tau_ff[i];

      if (!std::isfinite(torque)) {
        torque = 0.0;
      }

      effort_message.data[i] =
        std::clamp(
          torque,
          -effort_limits_[i],
          effort_limits_[i]);
    }

    effort_pub_->publish(effort_message);

    RCLCPP_INFO_THROTTLE(
      get_logger(),
      *get_clock(),
      2000,
      "Efforts: [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f]",
      effort_message.data[0],
      effort_message.data[1],
      effort_message.data[2],
      effort_message.data[3],
      effort_message.data[4],
      effort_message.data[5]);
  }

  const std::array<std::string, 6> joint_names_{
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6"
  };

  std::array<double, 6> effort_limits_{};
  std::array<double, 6> default_kp_{};
  std::array<double, 6> default_kd_{};

  std::array<double, 6> position_{};
  std::array<double, 6> velocity_{};

  a_l1_msgs::msg::Al1JointCommand command_;

  double command_timeout_{0.2};
  bool use_parameter_gains_{false};
  bool have_command_{false};
  bool have_state_{false};

  rclcpp::Time last_command_time_;

  rclcpp::Subscription<
    a_l1_msgs::msg::Al1JointCommand>::SharedPtr command_sub_;

  rclcpp::Subscription<
    sensor_msgs::msg::JointState>::SharedPtr state_sub_;

  rclcpp::Publisher<
    std_msgs::msg::Float64MultiArray>::SharedPtr effort_pub_;

  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);

  rclcpp::spin(
    std::make_shared<CommandToEffortNode>());

  rclcpp::shutdown();
  return 0;
}
