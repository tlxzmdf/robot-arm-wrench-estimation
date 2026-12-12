#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "a_l1_controllers/kinematics.hpp"
#include "geometry_msgs/msg/wrench_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_srvs/srv/trigger.hpp"

// Quasi-static tool wrench. Pinocchio's balance at rest is
// g(q) = tau_measured + J^T f_env. f_env is the wrench the environment applies
// at the tool origin, expressed in base axes. Gravity follows the current
// pose, so a new configuration does not need a new unloaded capture.

namespace
{
constexpr std::size_t kJointCount = 6;
constexpr int kGravityParameterCount = 24;
constexpr std::size_t kMaxSamples = 40;
const char * kJointNames[kJointCount] = {
  "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"};

struct GravitySample
{
  Eigen::Matrix<double, kJointCount, 1> position;
  Eigen::Matrix<double, kJointCount, 1> torque;
};
}  // namespace

class ToolWrenchNode : public rclcpp::Node
{
public:
  ToolWrenchNode()
  : Node("tool_wrench_node")
  {
    filter_alpha_ = declare_parameter<double>("filter_alpha", 0.2);
    lambda_min_ = declare_parameter<double>("lambda", 0.0);
    singular_threshold_ = declare_parameter<double>("singular_threshold", 0.05);
    lambda_singular_ = declare_parameter<double>("lambda_singular", 0.08);
    mass_prior_ = declare_parameter<double>("mass_prior", 40.0);
    moment_prior_ = declare_parameter<double>("moment_prior", 2500.0);
    mass_scale_min_ = declare_parameter<double>("mass_scale_min", 0.85);
    mass_scale_max_ = declare_parameter<double>("mass_scale_max", 1.15);
    com_shift_limit_ = declare_parameter<double>("com_shift_limit", 0.02);
    hold_speed_limit_ = declare_parameter<double>("hold_speed_limit", 0.05);
    hold_torque_ratio_ = declare_parameter<double>("hold_torque_ratio", 0.35);
    const std::string description_share =
      ament_index_cpp::get_package_share_directory("a_l1_description");
    const std::string urdf_path = declare_parameter<std::string>(
      "urdf_path", description_share + "/urdf/a_l1_sim.urdf");
    const std::string tip_frame = declare_parameter<std::string>("tip_frame", "tool");

    if (filter_alpha_ <= 0.0 || filter_alpha_ > 1.0 || mass_prior_ <= 0.0 ||
      moment_prior_ <= 0.0 || mass_scale_min_ <= 0.0 ||
      mass_scale_max_ < mass_scale_min_ || com_shift_limit_ < 0.0)
    {
      throw std::runtime_error("Tool wrench gravity parameters are out of range");
    }

    kinematics_ = std::make_unique<a_l1_controllers::ArmKinematics>(urdf_path, tip_frame);
    cad_parameters_ = kinematics_->cadGravityParameters();
    parameters_ = cad_parameters_;
    filtered_.setZero();
    last_position_.setZero();
    last_velocity_.setZero();
    last_torque_.setZero();

    wrench_pub_ = create_publisher<geometry_msgs::msg::WrenchStamped>(
      "/a_l1/tool_wrench", rclcpp::QoS(10));
    response_pub_ = create_publisher<sensor_msgs::msg::JointState>(
      "/a_l1/mechanical_response", rclcpp::QoS(10));
    capture_srv_ = create_service<std_srvs::srv::Trigger>(
      "~/capture_unloaded",
      std::bind(
        &ToolWrenchNode::capture_unloaded, this,
        std::placeholders::_1, std::placeholders::_2));
    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::SensorDataQoS(),
      std::bind(&ToolWrenchNode::on_joint_state, this, std::placeholders::_1));

    RCLCPP_INFO(
      get_logger(),
      "Tool wrench uses pose-dependent gravity from link mass and center of mass. "
      "CAD masses [kg]: %.3f %.3f %.3f %.3f %.3f %.3f",
      cad_parameters_(0), cad_parameters_(4), cad_parameters_(8),
      cad_parameters_(12), cad_parameters_(16), cad_parameters_(20));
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

    Eigen::VectorXd position(static_cast<Eigen::Index>(kJointCount));
    Eigen::Matrix<double, kJointCount, 1> velocity;
    Eigen::Matrix<double, kJointCount, 1> measured_torque;
    velocity.setZero();
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const auto sample = static_cast<std::size_t>(index[joint]);
      if (sample >= message->position.size() || sample >= message->effort.size() ||
        !std::isfinite(message->position[sample]) || !std::isfinite(message->effort[sample]))
      {
        return;
      }
      position(static_cast<Eigen::Index>(joint)) = message->position[sample];
      measured_torque(static_cast<Eigen::Index>(joint)) = message->effort[sample];
      if (sample < message->velocity.size() && std::isfinite(message->velocity[sample])) {
        velocity(static_cast<Eigen::Index>(joint)) = message->velocity[sample];
      }
    }

    Eigen::Matrix<double, 6, 6> jacobian;
    Eigen::Matrix<double, 6, kGravityParameterCount> regressor;
    try {
      jacobian = kinematics_->jacobian(position);
      regressor = kinematics_->gravityRegressor(position);
    } catch (const std::exception & error) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "Tool wrench model failed: %s", error.what());
      return;
    }
    if (!measured_torque.allFinite() || !jacobian.allFinite() || !regressor.allFinite()) {
      return;
    }

    last_position_ = position;
    last_velocity_ = velocity;
    last_torque_ = measured_torque;
    have_state_ = true;

    const Eigen::Matrix<double, 6, 1> gravity = regressor * parameters_;
    const Eigen::Matrix<double, 6, 1> wrench = low_pass(a_l1_controllers::environmentWrench(
      jacobian, measured_torque, gravity,
      lambda_min_, singular_threshold_, lambda_singular_));
    publish(wrench);
    publish_response(position, velocity, measured_torque);
  }

  void capture_unloaded(
    const std::shared_ptr<std_srvs::srv::Trigger::Request>,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response)
  {
    if (!have_state_) {
      response->success = false;
      response->message = "No joint state yet";
      return;
    }
    if (last_velocity_.cwiseAbs().maxCoeff() > hold_speed_limit_) {
      response->success = false;
      response->message = "Arm is still moving";
      return;
    }

    const Eigen::Matrix<double, 6, 1> cad_gravity =
      kinematics_->gravityRegressor(last_position_) * cad_parameters_;
    const double gravity_norm = cad_gravity.norm();
    if (gravity_norm < 0.3 || last_torque_.norm() < hold_torque_ratio_ * gravity_norm) {
      response->success = false;
      response->message =
        "Measured torque is not holding against gravity, so this pose was not used";
      RCLCPP_WARN(
        get_logger(),
        "Rejected unloaded sample. |tau|=%.3f N*m, CAD |g|=%.3f N*m",
        last_torque_.norm(), gravity_norm);
      return;
    }

    if (samples_.size() >= kMaxSamples) {
      samples_.erase(samples_.begin());
    }
    samples_.push_back(GravitySample{last_position_, last_torque_});
    parameters_ = fit_parameters();
    filter_ready_ = false;
    log_parameters();
    response->success = true;
    response->message = "Updated link mass and center of mass from this static pose";
  }

  Eigen::Matrix<double, kGravityParameterCount, 1> fit_parameters() const
  {
    Eigen::Matrix<double, kGravityParameterCount, kGravityParameterCount> normal =
      Eigen::Matrix<double, kGravityParameterCount, kGravityParameterCount>::Zero();
    Eigen::Matrix<double, kGravityParameterCount, 1> rhs =
      Eigen::Matrix<double, kGravityParameterCount, 1>::Zero();
    for (const GravitySample & sample : samples_) {
      const auto regressor = kinematics_->gravityRegressor(sample.position);
      normal.noalias() += regressor.transpose() * regressor;
      rhs.noalias() += regressor.transpose() * sample.torque;
    }

    Eigen::Matrix<double, kGravityParameterCount, 1> weight;
    for (int parameter = 0; parameter < kGravityParameterCount; ++parameter) {
      weight(parameter) = parameter % 4 == 0 ? mass_prior_ : moment_prior_;
    }
    normal.diagonal() += weight;
    rhs.noalias() += weight.cwiseProduct(cad_parameters_);
    return project_parameters(normal.ldlt().solve(rhs));
  }

  Eigen::Matrix<double, kGravityParameterCount, 1> project_parameters(
    const Eigen::Matrix<double, kGravityParameterCount, 1> & solved) const
  {
    Eigen::Matrix<double, kGravityParameterCount, 1> projected = solved;
    for (int link = 0; link < 6; ++link) {
      const double cad_mass = cad_parameters_(link * 4);
      const Eigen::Vector3d cad_com =
        cad_parameters_.segment<3>(link * 4 + 1) / cad_mass;
      const double mass = std::clamp(
        projected(link * 4), mass_scale_min_ * cad_mass, mass_scale_max_ * cad_mass);
      Eigen::Vector3d com = projected.segment<3>(link * 4 + 1) / std::max(mass, 1.0e-9);
      for (int axis = 0; axis < 3; ++axis) {
        const double shift = std::clamp(
          com(axis) - cad_com(axis), -com_shift_limit_, com_shift_limit_);
        com(axis) = cad_com(axis) + shift;
      }
      projected(link * 4) = mass;
      projected.segment<3>(link * 4 + 1) = mass * com;
    }
    return projected;
  }

  void log_parameters() const
  {
    RCLCPP_INFO(
      get_logger(),
      "Gravity parameters updated from %zu static pose(s).", samples_.size());
    for (int link = 0; link < 6; ++link) {
      const double cad_mass = cad_parameters_(link * 4);
      const Eigen::Vector3d cad_com =
        cad_parameters_.segment<3>(link * 4 + 1) / cad_mass;
      const double mass = parameters_(link * 4);
      const Eigen::Vector3d com = parameters_.segment<3>(link * 4 + 1) / mass;
      const Eigen::Vector3d shift = com - cad_com;
      RCLCPP_INFO(
        get_logger(),
        "%s mass %.3f -> %.3f kg, COM shift [m] %.4f %.4f %.4f",
        kJointNames[link], cad_mass, mass, shift.x(), shift.y(), shift.z());
    }
  }

  Eigen::Matrix<double, 6, 1> low_pass(const Eigen::Matrix<double, 6, 1> & sample)
  {
    if (!filter_ready_) {
      filtered_ = sample;
      filter_ready_ = true;
      return filtered_;
    }
    filtered_ += filter_alpha_ * (sample - filtered_);
    return filtered_;
  }

  void publish(const Eigen::Matrix<double, 6, 1> & wrench)
  {
    geometry_msgs::msg::WrenchStamped message;
    message.header.stamp = now();
    message.header.frame_id = "base_link";
    message.wrench.force.x = wrench(0);
    message.wrench.force.y = wrench(1);
    message.wrench.force.z = wrench(2);
    message.wrench.torque.x = wrench(3);
    message.wrench.torque.y = wrench(4);
    message.wrench.torque.z = wrench(5);
    wrench_pub_->publish(message);
  }

  void publish_response(
    const Eigen::VectorXd & position,
    const Eigen::Matrix<double, 6, 1> & velocity,
    const Eigen::Matrix<double, 6, 1> & measured_torque)
  {
    sensor_msgs::msg::JointState message;
    message.header.stamp = now();
    message.name.assign(kJointNames, kJointNames + kJointCount);
    message.position.resize(kJointCount);
    message.velocity.resize(kJointCount);
    message.effort.resize(kJointCount);
    for (std::size_t joint = 0; joint < kJointCount; ++joint) {
      const auto index = static_cast<Eigen::Index>(joint);
      message.position[joint] = position(index);
      message.velocity[joint] = velocity(index);
      message.effort[joint] = measured_torque(index);
    }
    response_pub_->publish(message);
  }

  double filter_alpha_{0.2};
  double lambda_min_{0.02};
  double singular_threshold_{0.05};
  double lambda_singular_{0.08};
  double mass_prior_{40.0};
  double moment_prior_{2500.0};
  double mass_scale_min_{0.85};
  double mass_scale_max_{1.15};
  double com_shift_limit_{0.02};
  double hold_speed_limit_{0.05};
  double hold_torque_ratio_{0.35};
  bool filter_ready_{false};
  bool have_state_{false};
  Eigen::Matrix<double, kGravityParameterCount, 1> cad_parameters_{
    Eigen::Matrix<double, kGravityParameterCount, 1>::Zero()};
  Eigen::Matrix<double, kGravityParameterCount, 1> parameters_{
    Eigen::Matrix<double, kGravityParameterCount, 1>::Zero()};
  Eigen::Matrix<double, 6, 1> filtered_{Eigen::Matrix<double, 6, 1>::Zero()};
  Eigen::Matrix<double, 6, 1> last_position_{Eigen::Matrix<double, 6, 1>::Zero()};
  Eigen::Matrix<double, 6, 1> last_velocity_{Eigen::Matrix<double, 6, 1>::Zero()};
  Eigen::Matrix<double, 6, 1> last_torque_{Eigen::Matrix<double, 6, 1>::Zero()};
  std::vector<GravitySample> samples_;
  std::unique_ptr<a_l1_controllers::ArmKinematics> kinematics_;
  rclcpp::Publisher<geometry_msgs::msg::WrenchStamped>::SharedPtr wrench_pub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr response_pub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr capture_srv_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ToolWrenchNode>());
  rclcpp::shutdown();
  return 0;
}
