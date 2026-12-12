#pragma once

#include <Eigen/Core>

#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>

#include <string>

namespace a_l1_world_control
{

class WorldKinematics
{
public:
  WorldKinematics(const std::string & urdf_path, const std::string & tool_frame);

  Eigen::Matrix<double, 6, 6> tool_jacobian(const Eigen::VectorXd & joint_position);

  Eigen::VectorXd gravity(
    const Eigen::VectorXd & joint_position,
    const Eigen::Vector3d & gravity_in_base);

  const Eigen::VectorXd & lower_limits() const noexcept;
  const Eigen::VectorXd & upper_limits() const noexcept;

private:
  pinocchio::Model model_;
  pinocchio::Data data_;
  pinocchio::FrameIndex tool_frame_id_;
};

}  // namespace a_l1_world_control
