#include "a_l1_world_control/world_kinematics.hpp"

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <stdexcept>

namespace a_l1_world_control
{

WorldKinematics::WorldKinematics(
  const std::string & urdf_path,
  const std::string & tool_frame)
{
  pinocchio::urdf::buildModel(urdf_path, model_);
  data_ = pinocchio::Data(model_);

  tool_frame_id_ = model_.getFrameId(tool_frame);
  if (tool_frame_id_ >= static_cast<pinocchio::FrameIndex>(model_.nframes)) {
    throw std::runtime_error("Tool frame does not exist in the URDF: " + tool_frame);
  }
  if (model_.nq != 6 || model_.nv != 6) {
    throw std::runtime_error("The world-control URDF must contain exactly six 1-DOF joints");
  }
}

Eigen::Matrix<double, 6, 6> WorldKinematics::tool_jacobian(
  const Eigen::VectorXd & joint_position)
{
  if (joint_position.size() != model_.nq) {
    throw std::invalid_argument("Expected six joint positions");
  }

  pinocchio::computeJointJacobians(model_, data_, joint_position);
  pinocchio::updateFramePlacements(model_, data_);

  Eigen::Matrix<double, 6, 6> jacobian;
  pinocchio::getFrameJacobian(
    model_, data_, tool_frame_id_, pinocchio::ReferenceFrame::LOCAL_WORLD_ALIGNED,
    jacobian);
  return jacobian;
}

Eigen::VectorXd WorldKinematics::gravity(
  const Eigen::VectorXd & joint_position,
  const Eigen::Vector3d & gravity_in_base)
{
  if (joint_position.size() != model_.nq) {
    throw std::invalid_argument("Expected six joint positions");
  }
  if (!gravity_in_base.allFinite()) {
    throw std::invalid_argument("Gravity vector must be finite");
  }

  model_.gravity.linear() = gravity_in_base;
  return pinocchio::computeGeneralizedGravity(model_, data_, joint_position);
}

const Eigen::VectorXd & WorldKinematics::lower_limits() const noexcept
{
  return model_.lowerPositionLimit;
}

const Eigen::VectorXd & WorldKinematics::upper_limits() const noexcept
{
  return model_.upperPositionLimit;
}

}  // namespace a_l1_world_control
