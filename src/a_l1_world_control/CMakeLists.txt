cmake_minimum_required(VERSION 3.8)
project(a_l1_world_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(a_l1_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(pinocchio REQUIRED)
find_package(Eigen3 REQUIRED)

add_library(world_kinematics
  src/world_kinematics.cpp
)
target_include_directories(world_kinematics PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(world_kinematics
  pinocchio::pinocchio
  Eigen3::Eigen
)

add_executable(world_controller_node
  src/world_controller_node.cpp
)
target_include_directories(world_controller_node PRIVATE include)
ament_target_dependencies(world_controller_node
  ament_index_cpp
  a_l1_msgs
  geometry_msgs
  rclcpp
  sensor_msgs
  std_msgs
  std_srvs
)
target_link_libraries(world_controller_node
  world_kinematics
  Eigen3::Eigen
)

install(
  TARGETS world_kinematics world_controller_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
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
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
