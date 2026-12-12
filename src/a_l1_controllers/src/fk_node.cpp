#include "a_l1_controllers/kinematics.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include <array>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace std::chrono_literals;

namespace a_l1_controllers
{

class ForwardKinematicsNode : public rclcpp::Node
{
public:
  ForwardKinematicsNode()
  : Node("a_l1_fk_node")
  {
    const std::string default_urdf =
      ament_index_cpp::get_package_share_directory(
        "a_l1_description") +
      "/urdf/a_l1_sim.urdf";

    const std::string urdf_path =
      declare_parameter<std::string>(
        "urdf_path", default_urdf);

    base_frame_ =
      declare_parameter<std::string>(
        "base_frame", "base_link");

    tip_frame_ =
      declare_parameter<std::string>(
        "tip_frame", "link6");

    const std::string joint_state_topic =
      declare_parameter<std::string>(
        "joint_state_topic", "/joint_states");

    const std::string pose_topic =
      declare_parameter<std::string>(
        "pose_topic", "/a_l1/fk/pose");

    const std::string twist_topic =
      declare_parameter<std::string>(
        "twist_topic", "/a_l1/fk/twist");

    const double update_rate =
      declare_parameter<double>(
        "update_rate", 100.0);

    kinematics_ =
      std::make_unique<ArmKinematics>(
        urdf_path,
        tip_frame_);

    joint_state_subscription_ =
      create_subscription<sensor_msgs::msg::JointState>(
        joint_state_topic,
        rclcpp::SensorDataQoS(),
        std::bind(
          &ForwardKinematicsNode::joint_state_callback,
          this,
          std::placeholders::_1));

    pose_publisher_ =
      create_publisher<geometry_msgs::msg::PoseStamped>(
        pose_topic,
        rclcpp::QoS(10));

    twist_publisher_ =
      create_publisher<geometry_msgs::msg::TwistStamped>(
        twist_topic,
        rclcpp::QoS(10));

    const auto period =
      std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(
          1.0 / update_rate));

    timer_ = create_wall_timer(
      period,
      std::bind(
        &ForwardKinematicsNode::publish_fk,
        this));

    RCLCPP_INFO(
      get_logger(),
      "Forward kinematics node started: %s -> %s",
      base_frame_.c_str(),
      tip_frame_.c_str());
  }

private:
  static constexpr std::size_t kJointCount = 6;

  const std::array<std::string, kJointCount> joint_names_{
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6"
  };

  bool read_joint_state(
    const sensor_msgs::msg::JointState & message,
    Eigen::VectorXd & position,
    Eigen::VectorXd & velocity)
  {
    position = Eigen::VectorXd::Zero(kJointCount);
    velocity = Eigen::VectorXd::Zero(kJointCount);

    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      std::size_t message_index = message.name.size();

      for (std::size_t i = 0; i < message.name.size(); ++i) {
        if (message.name[i] == joint_names_[joint]) {
          message_index = i;
          break;
        }
      }

      if (message_index >= message.position.size()) {
        return false;
      }

      position(
        static_cast<Eigen::Index>(joint)) =
        message.position[message_index];

      if (message_index < message.velocity.size()) {
        velocity(
          static_cast<Eigen::Index>(joint)) =
          message.velocity[message_index];
      }
    }

    return true;
  }

  void joint_state_callback(
    const sensor_msgs::msg::JointState::SharedPtr message)
  {
    Eigen::VectorXd position;
    Eigen::VectorXd velocity;

    if (!read_joint_state(*message, position, velocity)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(),
        *get_clock(),
        2000,
        "Invalid joint state received.");
      return;
    }

    current_position_ = position;
    current_velocity_ = velocity;
    have_joint_state_ = true;
  }

  void publish_fk()
  {
    if (!have_joint_state_) {
      return;
    }

    try {
      const KinematicsResult result =
        kinematics_->compute(
          current_position_,
          current_velocity_);

      const Eigen::Quaterniond orientation(
        result.pose.rotation());

      geometry_msgs::msg::PoseStamped pose_message;
      pose_message.header.stamp = now();
      pose_message.header.frame_id = base_frame_;

      pose_message.pose.position.x =
        result.pose.translation().x();
      pose_message.pose.position.y =
        result.pose.translation().y();
      pose_message.pose.position.z =
        result.pose.translation().z();

      pose_message.pose.orientation.x =
        orientation.x();
      pose_message.pose.orientation.y =
        orientation.y();
      pose_message.pose.orientation.z =
        orientation.z();
      pose_message.pose.orientation.w =
        orientation.w();

      geometry_msgs::msg::TwistStamped twist_message;
      twist_message.header = pose_message.header;

      twist_message.twist.linear.x =
        result.linear_velocity.x();
      twist_message.twist.linear.y =
        result.linear_velocity.y();
      twist_message.twist.linear.z =
        result.linear_velocity.z();

      twist_message.twist.angular.x =
        result.angular_velocity.x();
      twist_message.twist.angular.y =
        result.angular_velocity.y();
      twist_message.twist.angular.z =
        result.angular_velocity.z();

      pose_publisher_->publish(pose_message);
      twist_publisher_->publish(twist_message);
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(),
        *get_clock(),
        2000,
        "Forward kinematics failed: %s",
        error.what());
    }
  }

  std::unique_ptr<ArmKinematics> kinematics_;

  rclcpp::Subscription<
    sensor_msgs::msg::JointState>::SharedPtr
    joint_state_subscription_;

  rclcpp::Publisher<
    geometry_msgs::msg::PoseStamped>::SharedPtr
    pose_publisher_;

  rclcpp::Publisher<
    geometry_msgs::msg::TwistStamped>::SharedPtr
    twist_publisher_;

  rclcpp::TimerBase::SharedPtr timer_;

  Eigen::VectorXd current_position_ =
    Eigen::VectorXd::Zero(kJointCount);

  Eigen::VectorXd current_velocity_ =
    Eigen::VectorXd::Zero(kJointCount);

  std::string base_frame_;
  std::string tip_frame_;
  bool have_joint_state_{false};
};

}  // namespace a_l1_controllers

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);

  rclcpp::spin(
    std::make_shared<
      a_l1_controllers::ForwardKinematicsNode>());

  rclcpp::shutdown();
  return 0;
}