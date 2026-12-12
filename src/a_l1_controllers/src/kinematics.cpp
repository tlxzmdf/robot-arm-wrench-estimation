#include "a_l1_controllers/kinematics.hpp"

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/regressor.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

#include <cmath>
#include <stdexcept>
#include <string>

namespace a_l1_controllers
{

ArmKinematics::ArmKinematics(
  const std::string & urdf_path,
  const std::string & tip_frame)
{
  pinocchio::urdf::buildModel(urdf_path, model_);
  data_ = pinocchio::Data(model_);

  tip_frame_id_ = model_.getFrameId(tip_frame);
  if (tip_frame_id_ >= static_cast<pinocchio::FrameIndex>(model_.nframes)) {
    throw std::runtime_error(
      "The requested tip frame does not exist in the URDF: " + tip_frame);
  }

  if (model_.nq != 6 || model_.nv != 6) {
    throw std::runtime_error(
      "The kinematics URDF must contain exactly six 1-DOF joints");
  }
}

KinematicsResult ArmKinematics::compute(
  const Eigen::VectorXd & joint_position,
  const Eigen::VectorXd & joint_velocity)
{
  if (joint_position.size() != model_.nq ||
    joint_velocity.size() != model_.nv)
  {
    throw std::invalid_argument(
      "Expected six joint positions and six joint velocities");
  }

  pinocchio::forwardKinematics(
    model_, data_, joint_position, joint_velocity);
  pinocchio::updateFramePlacements(model_, data_);

  const pinocchio::SE3 & tip_pose = data_.oMf[tip_frame_id_];
  const pinocchio::Motion tip_velocity = pinocchio::getFrameVelocity(
    model_, data_, tip_frame_id_,
    pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED);

  KinematicsResult result;
  result.pose.linear() = tip_pose.rotation();
  result.pose.translation() = tip_pose.translation();
  result.linear_velocity = tip_velocity.linear();
  result.angular_velocity = tip_velocity.angular();
  return result;
}

Eigen::Matrix<double, 6, 6> ArmKinematics::jacobian(
  const Eigen::VectorXd & joint_position)
{
  if (joint_position.size() != model_.nq) {
    throw std::invalid_argument("Expected six joint positions");
  }

  pinocchio::computeJointJacobians(model_, data_, joint_position);
  pinocchio::updateFramePlacements(model_, data_);

  Eigen::Matrix<double, 6, 6> frame_jacobian;
  pinocchio::getFrameJacobian(
    model_, data_, tip_frame_id_,
    pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED,
    frame_jacobian);
  return frame_jacobian;
}

Eigen::VectorXd ArmKinematics::gravity(
  const Eigen::VectorXd & joint_position)
{
  if (joint_position.size() != model_.nq) {
    throw std::invalid_argument("Expected six joint positions");
  }

  return pinocchio::computeGeneralizedGravity(
    model_, data_, joint_position);
}

Eigen::Matrix<double, 24, 1> ArmKinematics::cadGravityParameters() const
{
  Eigen::Matrix<double, 24, 1> parameters;
  for (int link = 0; link < 6; ++link) {
    const auto dynamic = model_.inertias[static_cast<std::size_t>(link + 1)].toDynamicParameters();
    parameters.segment<4>(link * 4) = dynamic.head<4>();
  }
  return parameters;
}

Eigen::Matrix<double, 6, 24> ArmKinematics::gravityRegressor(
  const Eigen::VectorXd & joint_position)
{
  if (joint_position.size() != model_.nq) {
    throw std::invalid_argument("Expected six joint positions");
  }

  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(model_.nv);
  const auto & full = pinocchio::computeJointTorqueRegressor(
    model_, data_, joint_position, zero, zero);
  Eigen::Matrix<double, 6, 24> regressor;
  for (int link = 0; link < 6; ++link) {
    regressor.block<6, 4>(0, link * 4) = full.block(0, link * 10, 6, 4);
  }
  return regressor;
}

Eigen::Matrix<double, 6, 1> environmentWrench(
  const Eigen::Matrix<double, 6, 6> & jacobian,
  const Eigen::Matrix<double, 6, 1> & measured_torque,
  const Eigen::Matrix<double, 6, 1> & gravity_torque,
  double lambda_min,
  double singular_threshold,
  double lambda_singular)
{
  // g - tau = J^T f_env. Solving J^T f = tau - g publishes the opposite wrench.
  const Eigen::Matrix<double, 6, 1> rhs = gravity_torque - measured_torque;
  if (!jacobian.allFinite() || !rhs.allFinite() ||
    !std::isfinite(lambda_min) || !std::isfinite(singular_threshold) ||
    !std::isfinite(lambda_singular) || lambda_min < 0.0 || lambda_singular < 0.0)
  {
    throw std::invalid_argument("environmentWrench received a non-finite argument");
  }

  const Eigen::JacobiSVD<Eigen::Matrix<double, 6, 6>> svd(
    jacobian, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::Matrix<double, 6, 1> & singular = svd.singularValues();
  Eigen::Matrix<double, 6, 1> gain;
  for (int axis = 0; axis < 6; ++axis) {
    const double sigma = singular(axis);
    const double lambda = sigma < singular_threshold ? lambda_singular : lambda_min;
    const double denominator = sigma * sigma + lambda * lambda;
    const double modal = svd.matrixV().col(axis).dot(rhs);
    gain(axis) = denominator > 0.0 ? sigma / denominator * modal : 0.0;
  }
  return svd.matrixU() * gain;
}

const Eigen::VectorXd & ArmKinematics::lower_limits() const noexcept
{
  return model_.lowerPositionLimit;
}

const Eigen::VectorXd & ArmKinematics::upper_limits() const noexcept
{
  return model_.upperPositionLimit;
}

int ArmKinematics::joint_count() const noexcept
{
  return static_cast<int>(model_.nq);
}

Eigen::Matrix<double, 6, 1> ArmKinematics::inverseDynamics(
  const Eigen::VectorXd & joint_position,
  const Eigen::VectorXd & joint_velocity,
  const Eigen::VectorXd & joint_acceleration)
{
  if (joint_position.size() != model_.nq ||
    joint_velocity.size() != model_.nv ||
    joint_acceleration.size() != model_.nv)
  {
    throw std::invalid_argument(
      "Expected six joint positions, velocities, and accelerations");
  }

  return pinocchio::rnea(
    model_, data_, joint_position, joint_velocity, joint_acceleration);
}

namespace
{
void requireFiniteTorque(const Eigen::Matrix<double, 6, 1> & torque, const char * name)
{
  if (!torque.allFinite()) {
    throw std::invalid_argument(std::string(name) + " is not finite");
  }
}
}  // namespace

Eigen::Matrix<double, 6, 1> slidingContactTorque(
  const Eigen::Matrix<double, 6, 1> & inverse_dynamics_torque,
  const Eigen::Matrix<double, 6, 1> & motor_torque,
  const Eigen::Matrix<double, 6, 1> & velocity,
  const Eigen::Matrix<double, 6, 1> & kinetic_friction)
{
  requireFiniteTorque(inverse_dynamics_torque, "inverse dynamics torque");
  requireFiniteTorque(motor_torque, "motor torque");
  requireFiniteTorque(velocity, "velocity");
  requireFiniteTorque(kinetic_friction, "kinetic friction");
  if ((kinetic_friction.array() < 0.0).any()) {
    throw std::invalid_argument("kinetic friction must be non-negative");
  }

  Eigen::Matrix<double, 6, 1> friction_torque;
  for (int joint = 0; joint < 6; ++joint) {
    friction_torque(joint) =
      -kinetic_friction(joint) * std::copysign(1.0, velocity(joint));
  }
  return inverse_dynamics_torque - motor_torque - friction_torque;
}

int accumulateSlidingWrench(
  Eigen::Matrix<double, 6, 6> & information,
  Eigen::Matrix<double, 6, 1> & linear_term,
  const Eigen::Matrix<double, 6, 6> & jacobian,
  const Eigen::Matrix<double, 6, 1> & inverse_dynamics_torque,
  const Eigen::Matrix<double, 6, 1> & motor_torque,
  const Eigen::Matrix<double, 6, 1> & velocity,
  const Eigen::Matrix<double, 6, 1> & kinetic_friction,
  double velocity_threshold)
{
  if (!information.allFinite() || !linear_term.allFinite() || !jacobian.allFinite() ||
    !std::isfinite(velocity_threshold) || velocity_threshold < 0.0)
  {
    throw std::invalid_argument("accumulateSlidingWrench received a non-finite argument");
  }

  const Eigen::Matrix<double, 6, 1> residual = slidingContactTorque(
    inverse_dynamics_torque, motor_torque, velocity, kinetic_friction);
  int used = 0;
  for (int joint = 0; joint < 6; ++joint) {
    if (std::abs(velocity(joint)) < velocity_threshold) {
      continue;
    }
    const Eigen::Matrix<double, 6, 1> column = jacobian.col(joint);
    information += column * column.transpose();
    linear_term += column * residual(joint);
    ++used;
  }
  return used;
}

Eigen::Matrix<double, 6, 1> solveSlidingWrench(
  const Eigen::Matrix<double, 6, 6> & information,
  const Eigen::Matrix<double, 6, 1> & linear_term)
{
  if (!information.allFinite() || !linear_term.allFinite()) {
    throw std::invalid_argument("solveSlidingWrench received a non-finite argument");
  }

  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eigen(information);
  if (eigen.info() != Eigen::Success) {
    throw std::runtime_error("sliding wrench information matrix could not be diagonalized");
  }

  const Eigen::Matrix<double, 6, 1> & values = eigen.eigenvalues();
  const double scale = std::max(1.0, values.maxCoeff());
  Eigen::Matrix<double, 6, 1> coefficients = eigen.eigenvectors().transpose() * linear_term;
  for (int axis = 0; axis < 6; ++axis) {
    coefficients(axis) = values(axis) > 1.0e-10 * scale ? coefficients(axis) / values(axis) : 0.0;
  }
  return eigen.eigenvectors() * coefficients;
}

}  // namespace a_l1_controllers
