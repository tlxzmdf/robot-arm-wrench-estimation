#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>

#include <string>

namespace a_l1_controllers
{

struct KinematicsResult
{
  Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
  Eigen::Vector3d linear_velocity{Eigen::Vector3d::Zero()};
  Eigen::Vector3d angular_velocity{Eigen::Vector3d::Zero()};
};

class ArmKinematics
{
public:
  ArmKinematics(const std::string & urdf_path, const std::string & tip_frame);

  KinematicsResult compute(
    const Eigen::VectorXd & joint_position,
    const Eigen::VectorXd & joint_velocity);

  Eigen::Matrix<double, 6, 6> jacobian(
    const Eigen::VectorXd & joint_position);

  Eigen::VectorXd gravity(
    const Eigen::VectorXd & joint_position);

  // Six links, four gravity parameters each: mass and mass times center of mass.
  // Column order matches Pinocchio dynamic parameters [m, m cx, m cy, m cz].
  Eigen::Matrix<double, 24, 1> cadGravityParameters() const;

  Eigen::Matrix<double, 6, 24> gravityRegressor(
    const Eigen::VectorXd & joint_position);

  const Eigen::VectorXd & lower_limits() const noexcept;
  const Eigen::VectorXd & upper_limits() const noexcept;

  int joint_count() const noexcept;

  // Joint torque M(q) a + c(q, v) + g(q), without friction or contact.
  Eigen::Matrix<double, 6, 1> inverseDynamics(
    const Eigen::VectorXd & joint_position,
    const Eigen::VectorXd & joint_velocity,
    const Eigen::VectorXd & joint_acceleration);

private:
  pinocchio::Model model_;
  pinocchio::Data data_;
  pinocchio::FrameIndex tip_frame_id_;
};

// Wrench of the environment on the tool. Pinocchio's static balance is
// g(q) = tau_joint + J^T f_env, with f_env = [force; torque] in the same
// LOCAL_WORLD_ALIGNED frame as jacobian(): base axes, origin at the tool.
Eigen::Matrix<double, 6, 1> environmentWrench(
  const Eigen::Matrix<double, 6, 6> & jacobian,
  const Eigen::Matrix<double, 6, 1> & measured_torque,
  const Eigen::Matrix<double, 6, 1> & gravity_torque,
  double lambda_min,
  double singular_threshold,
  double lambda_singular);

// Joint torque of a contact after removing inverse dynamics, motor torque,
// and kinetic friction. Valid only while the joint is sliding:
// M a + c + g = tau_motor - kinetic_friction * sign(velocity) + J^T f_env.
Eigen::Matrix<double, 6, 1> slidingContactTorque(
  const Eigen::Matrix<double, 6, 1> & inverse_dynamics_torque,
  const Eigen::Matrix<double, 6, 1> & motor_torque,
  const Eigen::Matrix<double, 6, 1> & velocity,
  const Eigen::Matrix<double, 6, 1> & kinetic_friction);

// Add one sample to the normal equations of J^T f = slidingContactTorque.
// Joints slower than velocity_threshold are omitted: static friction then
// lies anywhere in an interval and does not determine f.
int accumulateSlidingWrench(
  Eigen::Matrix<double, 6, 6> & information,
  Eigen::Matrix<double, 6, 1> & linear_term,
  const Eigen::Matrix<double, 6, 6> & jacobian,
  const Eigen::Matrix<double, 6, 1> & inverse_dynamics_torque,
  const Eigen::Matrix<double, 6, 1> & motor_torque,
  const Eigen::Matrix<double, 6, 1> & velocity,
  const Eigen::Matrix<double, 6, 1> & kinetic_friction,
  double velocity_threshold);

Eigen::Matrix<double, 6, 1> solveSlidingWrench(
  const Eigen::Matrix<double, 6, 6> & information,
  const Eigen::Matrix<double, 6, 1> & linear_term);

}  // namespace a_l1_controllers
