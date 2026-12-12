#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "a_l1_controllers/kinematics.hpp"
#include "gtest/gtest.h"
#include "pinocchio/algorithm/aba.hpp"
#include "pinocchio/algorithm/crba.hpp"
#include "pinocchio/algorithm/frames.hpp"
#include "pinocchio/algorithm/joint-configuration.hpp"
#include "pinocchio/algorithm/rnea.hpp"
#include "pinocchio/parsers/urdf.hpp"

namespace
{
constexpr double kLambdaMin = 0.0;
constexpr double kSingularThreshold = 0.05;
constexpr double kLambdaSingular = 0.08;
// Measured on the real A-L1, 2026-10-29 (data/friction_ident/friction_ident.json).
// fs is the breakaway torque. fd is the kinetic plateau: the weighted mean of
// same-angle go/return bins at or above 0.07 rad/s. These torques act inside
// the transmission, so the motor-current measurement does not include them.
// On joints 4–6 the measured plateau sits slightly above breakaway.
constexpr double kStaticFriction[6] = {
  0.79080239679177577, 0.61228803255430819, 0.76964724850305199,
  0.04498240770776761, 0.036083055364062165, 0.025342962008860419};
constexpr double kKineticFriction[6] = {
  0.5744497450191477, 0.51616870698289463, 0.49773210291194026,
  0.047209119096053791, 0.043083959145608947, 0.043774341687831765};

Eigen::Matrix<double, 6, 1> measuredKineticFriction()
{
  Eigen::Matrix<double, 6, 1> kinetic;
  for (int joint = 0; joint < 6; ++joint) {
    kinetic(joint) = kKineticFriction[joint];
  }
  return kinetic;
}
constexpr double kStickVelocity = 1.0e-4;

Eigen::Matrix<double, 6, 1> recover(
  a_l1_controllers::ArmKinematics & kinematics,
  const Eigen::VectorXd & position,
  const Eigen::Matrix<double, 6, 1> & measured)
{
  const Eigen::Matrix<double, 6, 6> jacobian = kinematics.jacobian(position);
  const Eigen::Matrix<double, 6, 1> gravity =
    kinematics.gravityRegressor(position) * kinematics.cadGravityParameters();
  return a_l1_controllers::environmentWrench(
    jacobian, measured, gravity, kLambdaMin, kSingularThreshold, kLambdaSingular);
}

double minimumSingularValue(const Eigen::Matrix<double, 6, 6> & jacobian)
{
  return Eigen::JacobiSVD<Eigen::Matrix<double, 6, 6>>(jacobian).singularValues().minCoeff();
}

Eigen::Matrix<double, 6, 1> transmissionFriction(
  const pinocchio::Model & model,
  pinocchio::Data & data,
  const Eigen::VectorXd & position,
  Eigen::VectorXd & velocity,
  const Eigen::VectorXd & motor_torque,
  const pinocchio::container::aligned_vector<pinocchio::Force> & external)
{
  const Eigen::VectorXd bias = pinocchio::nonLinearEffects(model, data, position, velocity);
  const Eigen::VectorXd inverse_with_force = pinocchio::rnea(
    model, data, position, velocity, Eigen::VectorXd::Zero(model.nv), external);
  const Eigen::VectorXd external_torque = bias - inverse_with_force;
  pinocchio::crba(model, data, position);
  Eigen::MatrixXd mass = data.M;
  mass.triangularView<Eigen::StrictlyLower>() =
    mass.transpose().triangularView<Eigen::StrictlyLower>();

  std::array<bool, 6> stuck{};
  Eigen::Matrix<double, 6, 1> friction = Eigen::Matrix<double, 6, 1>::Zero();
  for (int joint = 0; joint < 6; ++joint) {
    stuck[static_cast<std::size_t>(joint)] = std::abs(velocity(joint)) < kStickVelocity;
    if (!stuck[static_cast<std::size_t>(joint)]) {
      friction(joint) = -kKineticFriction[joint] * std::copysign(1.0, velocity(joint));
    }
  }

  for (int pass = 0; pass < 6; ++pass) {
    std::vector<int> moving;
    std::vector<int> sticking;
    for (int joint = 0; joint < 6; ++joint) {
      (stuck[static_cast<std::size_t>(joint)] ? sticking : moving).push_back(joint);
    }
    Eigen::VectorXd acceleration = Eigen::VectorXd::Zero(6);
    if (!moving.empty()) {
      const int count = static_cast<int>(moving.size());
      Eigen::MatrixXd block(count, count);
      Eigen::VectorXd rhs(count);
      for (int row = 0; row < count; ++row) {
        const int joint = moving[static_cast<std::size_t>(row)];
        rhs(row) = motor_torque(joint) + friction(joint) + external_torque(joint) - bias(joint);
        for (int column = 0; column < count; ++column) {
          block(row, column) = mass(
            joint, moving[static_cast<std::size_t>(column)]);
        }
      }
      const Eigen::VectorXd moving_acceleration = block.ldlt().solve(rhs);
      for (int row = 0; row < count; ++row) {
        acceleration(moving[static_cast<std::size_t>(row)]) = moving_acceleration(row);
      }
    }

    bool broke_away = false;
    for (const int joint : sticking) {
      double coupling = 0.0;
      for (const int moving_joint : moving) {
        coupling += mass(joint, moving_joint) * acceleration(moving_joint);
      }
      const double needed =
        coupling + bias(joint) - motor_torque(joint) - external_torque(joint);
      if (std::abs(needed) > kStaticFriction[joint]) {
        stuck[static_cast<std::size_t>(joint)] = false;
        friction(joint) = kKineticFriction[joint] * std::copysign(1.0, needed);
        broke_away = true;
      } else {
        friction(joint) = needed;
      }
    }
    if (!broke_away) {
      break;
    }
  }

  for (int joint = 0; joint < 6; ++joint) {
    if (stuck[static_cast<std::size_t>(joint)]) {
      velocity(joint) = 0.0;
    }
  }
  return friction;
}
}  // namespace

TEST(ToolWrenchSimulation, EmptyAndKnownContactMatchPinocchio)
{
  const std::string urdf =
    ament_index_cpp::get_package_share_directory("a_l1_description") + "/urdf/a_l1_sim.urdf";
  a_l1_controllers::ArmKinematics kinematics(urdf, "tool");

  const Eigen::VectorXd preset = (Eigen::VectorXd(6) <<
    0.01201629638671875, 0.5693902969360352, -0.7696266174316406,
    1.5322430888798554, 0.8665317197634151, -0.0027619361877441405).finished();
  const Eigen::VectorXd folded = (Eigen::VectorXd(6) <<
    0.01201629638671875, 0.5693902969360352, -0.7696266174316406,
    -0.03855323791503906, 0.0811335563659668, -0.0027619361877441405).finished();

  std::mt19937 generator(29);
  std::uniform_real_distribution<double> position_noise(-1.2, 1.2);
  std::normal_distribution<double> force_noise(0.0, 3.0);
  std::normal_distribution<double> torque_noise(0.0, 0.2);

  double worst_gravity = 0.0;
  double worst_empty = 0.0;
  double worst_contact = 0.0;
  int conditioned_contacts = 0;

  auto check_pose = [&](const Eigen::VectorXd & position) {
    const Eigen::VectorXd gravity_model = kinematics.gravity(position);
    const Eigen::Matrix<double, 6, 1> gravity_regressor =
      kinematics.gravityRegressor(position) * kinematics.cadGravityParameters();
    worst_gravity = std::max(
      worst_gravity, (gravity_regressor - gravity_model).norm());

    const Eigen::Matrix<double, 6, 1> holding =
      gravity_model.topRows<6>();
    const Eigen::Matrix<double, 6, 1> empty = recover(kinematics, position, holding);
    worst_empty = std::max(worst_empty, empty.norm());

    const double sigma_min = minimumSingularValue(kinematics.jacobian(position));
    if (sigma_min <= kSingularThreshold) {
      return;
    }
    Eigen::Matrix<double, 6, 1> truth;
    truth << force_noise(generator), force_noise(generator), force_noise(generator),
      torque_noise(generator), torque_noise(generator), torque_noise(generator);
    const Eigen::Matrix<double, 6, 1> measured =
      holding - kinematics.jacobian(position).transpose() * truth;
    const Eigen::Matrix<double, 6, 1> estimated = recover(kinematics, position, measured);
    worst_contact = std::max(worst_contact, (estimated - truth).norm());
    ++conditioned_contacts;
  };

  check_pose(Eigen::VectorXd::Zero(6));
  check_pose(preset);
  check_pose(folded);
  for (int sample = 0; sample < 200; ++sample) {
    Eigen::VectorXd position(6);
    for (int joint = 0; joint < 6; ++joint) {
      position(joint) = position_noise(generator);
    }
    check_pose(position);
  }

  const Eigen::Matrix<double, 6, 1> preset_gravity =
    kinematics.gravity(preset).topRows<6>();
  Eigen::Matrix<double, 6, 1> downward;
  downward << 0.0, 0.0, -4.337, 0.0, 0.0, 0.0;
  const Eigen::Matrix<double, 6, 1> loaded =
    preset_gravity - kinematics.jacobian(preset).transpose() * downward;
  const Eigen::Matrix<double, 6, 1> estimated_weight = recover(kinematics, preset, loaded);

  Eigen::VectorXd shifted = preset;
  shifted(0) += 1e-6;
  const Eigen::VectorXd zero_velocity = Eigen::VectorXd::Zero(6);
  const Eigen::Vector3d shifted_translation =
    kinematics.compute(shifted, zero_velocity).pose.translation();
  const Eigen::Vector3d preset_translation =
    kinematics.compute(preset, zero_velocity).pose.translation();
  const Eigen::Vector3d linear_finite_difference =
    (shifted_translation - preset_translation) / 1e-6;
  const Eigen::Vector3d linear_column = kinematics.jacobian(preset).block<3, 1>(0, 0);

  const Eigen::Matrix<double, 6, 1> gravity_sign_error =
    recover(kinematics, preset, -preset_gravity);

  std::cout << "worst gravity regressor error " << worst_gravity
            << "\nworst empty wrench " << worst_empty
            << "\nconditioned contacts " << conditioned_contacts
            << "\nworst contact error " << worst_contact
            << "\ndownward estimate " << estimated_weight.transpose()
            << "\njacobian linear column error "
            << (linear_column - linear_finite_difference).norm()
            << "\nflipped gravity torque reads " << gravity_sign_error.head<3>().transpose()
            << std::endl;

  EXPECT_LT(worst_gravity, 1e-8);
  EXPECT_LT(worst_empty, 1e-8);
  EXPECT_GE(conditioned_contacts, 25);
  EXPECT_LT(worst_contact, 1e-6);
  EXPECT_LT((estimated_weight - downward).norm(), 1e-6);
  EXPECT_LT(estimated_weight(2), -4.3);
  EXPECT_LT((linear_column - linear_finite_difference).norm(), 1e-4);
  EXPECT_GT(gravity_sign_error.head<3>().norm(), 2.0);

  const Eigen::Matrix<double, 6, 1> folded_empty =
    recover(kinematics, folded, kinematics.gravity(folded).topRows<6>());
  EXPECT_LT(folded_empty.norm(), 1e-8);
}

TEST(ToolWrenchSimulation, ForceAppliedAtToolIsRecovered)
{
  const std::string urdf =
    ament_index_cpp::get_package_share_directory("a_l1_description") + "/urdf/a_l1_sim.urdf";
  a_l1_controllers::ArmKinematics kinematics(urdf, "tool");
  pinocchio::Model model;
  pinocchio::urdf::buildModel(urdf, model);
  pinocchio::Data data(model);
  const pinocchio::FrameIndex tool = model.getFrameId("tool");
  ASSERT_LT(tool, static_cast<pinocchio::FrameIndex>(model.nframes));

  const Eigen::VectorXd q_des = (Eigen::VectorXd(6) <<
    0.01201629638671875, 0.5693902969360352, -0.7696266174316406,
    1.5322430888798554, 0.8665317197634151, -0.0027619361877441405).finished();
  const Eigen::Matrix<double, 6, 1> kp =
    (Eigen::Matrix<double, 6, 1>() << 60.0, 60.0, 60.0, 2.5, 2.5, 2.5).finished();
  const Eigen::Matrix<double, 6, 1> kd =
    (Eigen::Matrix<double, 6, 1>() << 2.2, 2.2, 2.2, 0.45, 0.45, 0.45).finished();
  const Eigen::Matrix<double, 6, 1> torque_limit =
    (Eigen::Matrix<double, 6, 1>() << 9.0, 9.0, 9.0, 1.6, 1.6, 1.6).finished();
  constexpr double dt = 1.0e-5;
  constexpr double duration = 1.2;

  auto settle = [&](const Eigen::Matrix<double, 6, 1> & tip_wrench) {
    Eigen::VectorXd q = q_des;
    Eigen::VectorXd v = Eigen::VectorXd::Zero(model.nv);
    Eigen::VectorXd tau = Eigen::VectorXd::Zero(model.nv);
    const int steps = static_cast<int>(duration / dt);
    for (int step = 0; step < steps; ++step) {
      const Eigen::VectorXd gravity = pinocchio::computeGeneralizedGravity(model, data, q);
      tau = kp.cwiseProduct(q_des - q) - kd.cwiseProduct(v) + gravity;
      tau = tau.cwiseMax(-torque_limit).cwiseMin(torque_limit);

      pinocchio::forwardKinematics(model, data, q);
      pinocchio::updateFramePlacements(model, data);
      const Eigen::Matrix3d rotation = data.oMf[tool].rotation();
      const pinocchio::Force tool_local(
        rotation.transpose() * tip_wrench.head<3>(),
        rotation.transpose() * tip_wrench.tail<3>());
      pinocchio::container::aligned_vector<pinocchio::Force> external(
        static_cast<std::size_t>(model.njoints), pinocchio::Force::Zero());
      const pinocchio::JointIndex parent = model.frames[tool].parentJoint;
      external[parent] = model.frames[tool].placement.act(tool_local);
      const Eigen::Matrix<double, 6, 1> friction = transmissionFriction(
        model, data, q, v, tau, external);

      const Eigen::VectorXd acceleration = pinocchio::aba(
        model, data, q, v, tau + friction, external);
      v += acceleration * dt;
      Eigen::VectorXd next = Eigen::VectorXd::Zero(model.nq);
      pinocchio::integrate(model, q, v * dt, next);
      q = next;
    }
    return std::pair<Eigen::VectorXd, Eigen::VectorXd>(q, tau);
  };

  const auto empty = settle(Eigen::Matrix<double, 6, 1>::Zero());
  const Eigen::Matrix<double, 6, 1> empty_wrench = recover(kinematics, empty.first, empty.second);
  const double weight = 0.4222 * 9.80665;
  Eigen::Matrix<double, 6, 1> downward;
  downward << 0.0, 0.0, -weight, 0.0, 0.0, 0.0;
  const auto loaded = settle(downward);
  const Eigen::Matrix<double, 6, 1> loaded_wrench =
    recover(kinematics, loaded.first, loaded.second);
  const Eigen::Matrix<double, 6, 1> sag = loaded.first - q_des;

  std::cout << "tip weight " << weight << " N with joint friction\n"
            << "empty wrench " << empty_wrench.transpose() << "\n"
            << "estimated " << loaded_wrench.transpose() << "\n"
            << "error " << (loaded_wrench - downward).norm() << "\n"
            << "sag deg " << (sag * 180.0 / M_PI).transpose() << std::endl;

  EXPECT_LT(empty_wrench.norm(), 1e-3);
  EXPECT_LT(std::abs(loaded_wrench(2)), weight - 0.3);
  EXPECT_GT((loaded_wrench - downward).norm(), 0.3);
}

TEST(ToolWrenchSimulation, SlidingSampleMatchesWrenchExactly)
{
  const std::string urdf =
    ament_index_cpp::get_package_share_directory("a_l1_description") + "/urdf/a_l1_sim.urdf";
  a_l1_controllers::ArmKinematics kinematics(urdf, "tool");
  const Eigen::VectorXd position = (Eigen::VectorXd(6) <<
    0.01201629638671875, 0.5693902969360352, -0.7696266174316406,
    1.5322430888798554, 0.8665317197634151, -0.0027619361877441405).finished();
  const Eigen::Matrix<double, 6, 1> velocity =
    (Eigen::Matrix<double, 6, 1>() << 0.4, -0.25, 0.15, -0.8, 0.55, -1.2).finished();
  const Eigen::Matrix<double, 6, 1> acceleration =
    (Eigen::Matrix<double, 6, 1>() << -1.0, 0.4, 2.0, -3.0, 1.5, 8.0).finished();
  const Eigen::Matrix<double, 6, 1> kinetic = measuredKineticFriction();
  Eigen::Matrix<double, 6, 1> truth;
  truth << 1.25, -0.4, -4.14037, 0.07, -0.03, 0.02;

  const Eigen::Matrix<double, 6, 6> jacobian = kinematics.jacobian(position);
  const Eigen::Matrix<double, 6, 1> inverse =
    kinematics.inverseDynamics(position, velocity, acceleration);
  Eigen::Matrix<double, 6, 1> friction;
  for (int joint = 0; joint < 6; ++joint) {
    friction(joint) = -kinetic(joint) * std::copysign(1.0, velocity(joint));
  }
  const Eigen::Matrix<double, 6, 1> motor =
    inverse - friction - jacobian.transpose() * truth;

  Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> linear = Eigen::Matrix<double, 6, 1>::Zero();
  const int used = a_l1_controllers::accumulateSlidingWrench(
    information, linear, jacobian, inverse, motor, velocity, kinetic, 0.02);
  const Eigen::Matrix<double, 6, 1> estimated =
    a_l1_controllers::solveSlidingWrench(information, linear);

  EXPECT_EQ(used, 6);
  EXPECT_LT((estimated - truth).norm(), 1e-8);
}

TEST(ToolWrenchSimulation, ExcitedSlidingSimulationRecoversTipForce)
{
  const std::string urdf =
    ament_index_cpp::get_package_share_directory("a_l1_description") + "/urdf/a_l1_sim.urdf";
  a_l1_controllers::ArmKinematics kinematics(urdf, "tool");
  pinocchio::Model model;
  pinocchio::urdf::buildModel(urdf, model);
  pinocchio::Data data(model);
  const pinocchio::FrameIndex tool = model.getFrameId("tool");
  ASSERT_LT(tool, static_cast<pinocchio::FrameIndex>(model.nframes));

  const Eigen::VectorXd q_hold = (Eigen::VectorXd(6) <<
    0.01201629638671875, 0.5693902969360352, -0.7696266174316406,
    1.5322430888798554, 0.8665317197634151, -0.0027619361877441405).finished();
  const Eigen::Matrix<double, 6, 1> kp =
    (Eigen::Matrix<double, 6, 1>() << 60.0, 60.0, 60.0, 2.5, 2.5, 2.5).finished();
  const Eigen::Matrix<double, 6, 1> kd =
    (Eigen::Matrix<double, 6, 1>() << 2.2, 2.2, 2.2, 0.45, 0.45, 0.45).finished();
  const Eigen::Matrix<double, 6, 1> torque_limit =
    (Eigen::Matrix<double, 6, 1>() << 9.0, 9.0, 9.0, 1.6, 1.6, 1.6).finished();
  const Eigen::Matrix<double, 6, 1> kinetic = measuredKineticFriction();
  const double amplitude[6] = {0.07, 0.08, 0.08, 0.12, 0.12, 0.12};
  const double frequency[6] = {1.1, 1.6, 2.0, 2.5, 3.0, 3.6};
  constexpr double dt = 1.0e-5;
  constexpr double duration = 1.0;
  constexpr double kVelocityTrust = 0.02;
  constexpr int kSampleStride = 20;

  struct Report
  {
    Eigen::Matrix<double, 6, 1> wrench = Eigen::Matrix<double, 6, 1>::Zero();
    std::array<int, 6> trusted{};
    std::array<double, 6> peak_speed{};
    double equation_error = 0.0;
    double minimum_eigenvalue = 0.0;
    bool finite = true;
  };

  auto excite = [&](const Eigen::Matrix<double, 6, 1> & tip_wrench) {
    Report report;
    Eigen::VectorXd q = q_hold;
    Eigen::VectorXd v = Eigen::VectorXd::Zero(model.nv);
    Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> linear = Eigen::Matrix<double, 6, 1>::Zero();
    const int steps = static_cast<int>(duration / dt);
    for (int step = 0; step < steps; ++step) {
      const double time = step * dt;
      Eigen::VectorXd q_ref = q_hold;
      for (int joint = 0; joint < 6; ++joint) {
        q_ref(joint) += amplitude[joint] * std::sin(
          2.0 * M_PI * frequency[joint] * time + 0.4 * joint);
      }
      const Eigen::VectorXd gravity = pinocchio::computeGeneralizedGravity(model, data, q);
      Eigen::VectorXd tau = kp.cwiseProduct(q_ref - q) - kd.cwiseProduct(v) + gravity;
      tau = tau.cwiseMax(-torque_limit).cwiseMin(torque_limit);

      pinocchio::forwardKinematics(model, data, q);
      pinocchio::updateFramePlacements(model, data);
      const Eigen::Matrix3d rotation = data.oMf[tool].rotation();
      const pinocchio::Force tool_local(
        rotation.transpose() * tip_wrench.head<3>(),
        rotation.transpose() * tip_wrench.tail<3>());
      pinocchio::container::aligned_vector<pinocchio::Force> external(
        static_cast<std::size_t>(model.njoints), pinocchio::Force::Zero());
      external[model.frames[tool].parentJoint] =
        model.frames[tool].placement.act(tool_local);
      const Eigen::Matrix<double, 6, 1> friction = transmissionFriction(
        model, data, q, v, tau, external);
      const Eigen::VectorXd acceleration = pinocchio::aba(
        model, data, q, v, tau + friction, external);
      if (!q.allFinite() || !v.allFinite() || !acceleration.allFinite()) {
        report.finite = false;
        break;
      }

      if (step % kSampleStride == 0) {
        const Eigen::Matrix<double, 6, 1> velocity = v;
        const Eigen::Matrix<double, 6, 1> motor = tau;
        const Eigen::Matrix<double, 6, 6> jacobian = kinematics.jacobian(q);
        const Eigen::Matrix<double, 6, 1> inverse = kinematics.inverseDynamics(
          q, velocity, acceleration);
        const Eigen::Matrix<double, 6, 1> residual = a_l1_controllers::slidingContactTorque(
          inverse, motor, velocity, kinetic);
        const Eigen::Matrix<double, 6, 1> predicted = jacobian.transpose() * tip_wrench;
        for (int joint = 0; joint < 6; ++joint) {
          report.peak_speed[static_cast<std::size_t>(joint)] = std::max(
            report.peak_speed[static_cast<std::size_t>(joint)], std::abs(velocity(joint)));
          if (std::abs(velocity(joint)) < kVelocityTrust) {
            continue;
          }
          ++report.trusted[static_cast<std::size_t>(joint)];
          report.equation_error = std::max(
            report.equation_error, std::abs(residual(joint) - predicted(joint)));
        }
        a_l1_controllers::accumulateSlidingWrench(
          information, linear, jacobian, inverse, motor, velocity, kinetic, kVelocityTrust);
      }

      v += acceleration * dt;
      Eigen::VectorXd next = Eigen::VectorXd::Zero(model.nq);
      pinocchio::integrate(model, q, v * dt, next);
      q = next;
    }

    report.wrench = a_l1_controllers::solveSlidingWrench(information, linear);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eigen(information);
    report.minimum_eigenvalue = eigen.eigenvalues().minCoeff();
    return report;
  };

  const Report empty = excite(Eigen::Matrix<double, 6, 1>::Zero());
  const double weight = 0.4222 * 9.80665;
  Eigen::Matrix<double, 6, 1> downward;
  downward << 0.0, 0.0, -weight, 0.0, 0.0, 0.0;
  const Report loaded = excite(downward);

  std::cout << "sliding empty " << empty.wrench.transpose()
            << "\nsliding loaded " << loaded.wrench.transpose()
            << "\nsliding error " << (loaded.wrench - downward).norm()
            << "\nequation error empty " << empty.equation_error
            << " loaded " << loaded.equation_error
            << "\nminimum eigenvalue empty " << empty.minimum_eigenvalue
            << " loaded " << loaded.minimum_eigenvalue
            << "\ntrusted";
  for (int joint = 0; joint < 6; ++joint) {
    std::cout << " " << loaded.trusted[static_cast<std::size_t>(joint)];
  }
  std::cout << "\npeak speed";
  for (int joint = 0; joint < 6; ++joint) {
    std::cout << " " << loaded.peak_speed[static_cast<std::size_t>(joint)];
  }
  std::cout << std::endl;

  ASSERT_TRUE(empty.finite);
  ASSERT_TRUE(loaded.finite);
  EXPECT_LT(empty.equation_error, 1e-9);
  EXPECT_LT(loaded.equation_error, 1e-9);
  EXPECT_LT(empty.wrench.norm(), 1e-9);
  EXPECT_LT((loaded.wrench - downward).norm(), 1e-9);
  for (int joint = 0; joint < 6; ++joint) {
    EXPECT_GT(loaded.trusted[static_cast<std::size_t>(joint)], 50);
  }
}
