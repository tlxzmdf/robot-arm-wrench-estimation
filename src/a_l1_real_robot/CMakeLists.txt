cmake_minimum_required(VERSION 3.8)
project(a_l1_real_robot)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(a_l1_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)

add_library(a_l1_real_robot_core
  src/protocol_v1.cpp
  src/serial_transport.cpp
)
target_include_directories(a_l1_real_robot_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

add_executable(hardware_bridge_node
  src/hardware_bridge_node.cpp
)
target_include_directories(hardware_bridge_node PRIVATE include)
ament_target_dependencies(
  hardware_bridge_node
  a_l1_msgs
  rclcpp
  sensor_msgs
  std_msgs
  std_srvs
)
target_link_libraries(hardware_bridge_node a_l1_real_robot_core)

install(
  TARGETS a_l1_real_robot_core hardware_bridge_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY include/
  DESTINATION include
)

install(
  DIRECTORY config launch rviz
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(protocol_v1_test test/protocol_v1_test.cpp)
  target_link_libraries(protocol_v1_test a_l1_real_robot_core)
endif()

ament_export_include_directories(include)
ament_package()
