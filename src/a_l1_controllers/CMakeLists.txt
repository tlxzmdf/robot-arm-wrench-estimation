cmake_minimum_required(VERSION 3.8)
project(a_l1_controllers)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(eigen3_cmake_module REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)

find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(a_l1_msgs REQUIRED)

find_package(kdl_parser REQUIRED)
find_package(orocos_kdl_vendor REQUIRED)

find_package(pinocchio REQUIRED)
find_package(Eigen3 REQUIRED)

include_directories(include)

# Existing joint impedance node
add_executable(joint_impedance_node
  src/joint_impedance_node.cpp
)

# Tuned MIT stabilizer adapted from the student-arm controller.
add_executable(mit_stabilization_node
  src/mit_stabilization_node.cpp
)

ament_target_dependencies(joint_impedance_node
  ament_index_cpp
  rclcpp
  rclcpp_lifecycle
  sensor_msgs
  std_msgs
  a_l1_msgs
  kdl_parser
  orocos_kdl_vendor
)

# Reusable Pinocchio kinematics library
add_library(a_l1_kinematics_core
  src/kinematics.cpp
)

target_include_directories(a_l1_kinematics_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(a_l1_kinematics_core
  pinocchio::pinocchio
  Eigen3::Eigen
)

# Forward-kinematics node
add_executable(fk_node
  src/fk_node.cpp
)

target_include_directories(fk_node
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

ament_target_dependencies(fk_node
  rclcpp
  ament_index_cpp
  sensor_msgs
  geometry_msgs
)

target_link_libraries(fk_node
  a_l1_kinematics_core
)

# Cartesian impedance controller using task-space wrench mapped by J^T.
add_executable(cartesian_impedance_node
  src/cartesian_impedance_node.cpp
)

# Standalone low-pass filter for raw JointState feedback.
add_executable(joint_state_filter_node
  src/joint_state_filter_node.cpp
)

ament_target_dependencies(joint_state_filter_node
  rclcpp
  sensor_msgs
)

target_include_directories(cartesian_impedance_node
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

ament_target_dependencies(cartesian_impedance_node
  rclcpp
  ament_index_cpp
  sensor_msgs
  std_msgs
  geometry_msgs
  a_l1_msgs
)

target_link_libraries(cartesian_impedance_node
  a_l1_kinematics_core
)

target_include_directories(mit_stabilization_node
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

ament_target_dependencies(mit_stabilization_node
  rclcpp
  ament_index_cpp
  sensor_msgs
  std_msgs
  a_l1_msgs
)

target_link_libraries(mit_stabilization_node
  a_l1_kinematics_core
)

add_executable(tool_wrench_node
  src/tool_wrench_node.cpp
)

target_include_directories(tool_wrench_node
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

ament_target_dependencies(tool_wrench_node
  rclcpp
  ament_index_cpp
  sensor_msgs
  geometry_msgs
  std_srvs
)

target_link_libraries(tool_wrench_node
  a_l1_kinematics_core
)

install(
  TARGETS
    joint_impedance_node
    mit_stabilization_node
    tool_wrench_node
    a_l1_kinematics_core
    fk_node
    cartesian_impedance_node
    joint_state_filter_node
  DESTINATION lib/${PROJECT_NAME}
)

install(
  PROGRAMS scripts/joystick_cartesian_bridge.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME joystick_cartesian_bridge
)

install(
  PROGRAMS scripts/switch_two_poses.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME switch_two_poses
)

install(
  PROGRAMS scripts/friction_ident.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME friction_ident
)

install(
  PROGRAMS scripts/wrench_compare.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME wrench_compare
)

install(
  PROGRAMS scripts/wrench_compare.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME wrench_compare
)

install(
  DIRECTORY include/
  DESTINATION include
)

install(
  DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(tool_wrench_sim_test test/tool_wrench_sim_test.cpp TIMEOUT 300)
  target_link_libraries(tool_wrench_sim_test a_l1_kinematics_core pinocchio::pinocchio)
  ament_target_dependencies(tool_wrench_sim_test ament_index_cpp)
endif()

ament_export_include_directories(include)

ament_export_dependencies(
  ament_index_cpp
  rclcpp
  sensor_msgs
  std_msgs
  geometry_msgs
  a_l1_msgs
  pinocchio
  Eigen3
)

ament_package()
