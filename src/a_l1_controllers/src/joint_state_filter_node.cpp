#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace a_l1_controllers
{

class JointStateFilterNode : public rclcpp::Node
{
public:
  JointStateFilterNode()
  : Node("joint_state_filter_node")
  {
    input_topic_ = declare_parameter("input_topic", "/joint_states");
    output_topic_ = declare_parameter(
      "output_topic", "/a_l1/filtered_joint_states");
    cutoff_frequency_hz_ = declare_parameter("cutoff_frequency_hz", 15.0);
    filter_position_ = declare_parameter("filter_position", false);
    filter_velocity_ = declare_parameter("filter_velocity", true);
    filter_effort_ = declare_parameter("filter_effort", true);
    max_dt_ = declare_parameter("max_dt", 0.1);

    if (!std::isfinite(cutoff_frequency_hz_) || cutoff_frequency_hz_ <= 0.0) {
      throw std::runtime_error("cutoff_frequency_hz must be positive and finite");
    }
    if (!std::isfinite(max_dt_) || max_dt_ <= 0.0) {
      throw std::runtime_error("max_dt must be positive and finite");
    }

    publisher_ = create_publisher<sensor_msgs::msg::JointState>(
      output_topic_, rclcpp::SensorDataQoS());
    subscription_ = create_subscription<sensor_msgs::msg::JointState>(
      input_topic_, rclcpp::SensorDataQoS(),
      std::bind(&JointStateFilterNode::joint_state_callback, this, std::placeholders::_1));

    RCLCPP_INFO(
      get_logger(),
      "Joint-state low-pass filter started: %.2f Hz cutoff, input '%s', output '%s'",
      cutoff_frequency_hz_, input_topic_.c_str(), output_topic_.c_str());
  }

private:
  static double filter_value(
    double input, double previous, double alpha)
  {
    return alpha * previous + (1.0 - alpha) * input;
  }

  void reset_filter(const sensor_msgs::msg::JointState & message)
  {
    filtered_position_ = message.position;
    filtered_velocity_ = message.velocity;
    filtered_effort_ = message.effort;
    joint_names_ = message.name;
    initialized_ = true;
    last_callback_time_ = now();
  }

  void filter_array(
    const std::vector<double> & input,
    std::vector<double> & output,
    double alpha)
  {
    if (input.empty()) {
      output.clear();
      return;
    }

    if (output.size() != input.size()) {
      output = input;
      return;
    }

    for (std::size_t index = 0; index < input.size(); ++index) {
      if (std::isfinite(input[index]) && std::isfinite(output[index])) {
        output[index] = filter_value(input[index], output[index], alpha);
      } else {
        output[index] = input[index];
      }
    }
  }

  void joint_state_callback(const sensor_msgs::msg::JointState::SharedPtr message)
  {
    if (message->name != joint_names_ || !initialized_) {
      reset_filter(*message);
      publisher_->publish(*message);
      return;
    }

    const rclcpp::Time callback_time = now();
    double dt = (callback_time - last_callback_time_).seconds();
    last_callback_time_ = callback_time;
    if (!std::isfinite(dt) || dt <= 0.0) {
      dt = 1.0 / 200.0;
    }
    dt = std::min(dt, max_dt_);

    // Exact-discrete first-order low-pass filter. The time constant is
    // determined by the configured -3 dB cutoff frequency.
    const double alpha = std::exp(-2.0 * M_PI * cutoff_frequency_hz_ * dt);

    if (filter_position_) {
      filter_array(message->position, filtered_position_, alpha);
    } else {
      filtered_position_ = message->position;
    }
    if (filter_velocity_) {
      filter_array(message->velocity, filtered_velocity_, alpha);
    } else {
      filtered_velocity_ = message->velocity;
    }
    if (filter_effort_) {
      filter_array(message->effort, filtered_effort_, alpha);
    } else {
      filtered_effort_ = message->effort;
    }

    sensor_msgs::msg::JointState filtered = *message;
    filtered.position = filtered_position_;
    filtered.velocity = filtered_velocity_;
    filtered.effort = filtered_effort_;
    publisher_->publish(filtered);
  }

  std::string input_topic_;
  std::string output_topic_;
  double cutoff_frequency_hz_{15.0};
  bool filter_position_{false};
  bool filter_velocity_{true};
  bool filter_effort_{true};
  double max_dt_{0.1};

  bool initialized_{false};
  rclcpp::Time last_callback_time_;
  std::vector<std::string> joint_names_;
  std::vector<double> filtered_position_;
  std::vector<double> filtered_velocity_;
  std::vector<double> filtered_effort_;

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr subscription_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr publisher_;
};

}  // namespace a_l1_controllers

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<a_l1_controllers::JointStateFilterNode>());
  rclcpp::shutdown();
  return 0;
}
