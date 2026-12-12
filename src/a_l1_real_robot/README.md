# a_l1_real_robot

ROS 2 bridge between the six-joint A-L1 arm and the existing Protocol V1
serial controller. The package publishes real feedback for TF/RViz and maps
`a_l1_msgs/msg/Al1JointCommand` directly to the firmware's position,
velocity, feed-forward torque, Kp, and Kd command frames.

## Safety model

Motor output is locked by default. In read-only mode the node opens the serial
port, decodes feedback, publishes `/joint_states`, and never transmits motor
command frames.

Setting `enable_motor_output:=true` only permits arming. Startup always remains
`DISARMED`. The arming service requires fresh feedback, a fresh command, low
measured velocity, valid joint limits, and a desired position close to the
measured position. Arming and disarming hold the measured pose while gains and
feed-forward torque are ramped.

This software is not a replacement for a physical emergency stop or a firmware
watchdog. Support the arm mechanically during initial testing; zero motor output
can allow an arm without brakes to fall.

## Build

```bash
cd /path/to/first_genration_arm_controllers_plus
source /opt/ros/jazzy/setup.bash
colcon build --packages-up-to a_l1_real_robot --symlink-install
source install/setup.bash
```

## First run: feedback and RViz only

```bash
ros2 launch a_l1_real_robot real_robot.launch.py \
  port_name:=/dev/ttyUSB0 \
  enable_motor_output:=false \
  use_rviz:=true
```

Verify `/joint_states`, the physical joint directions, zero offsets, and the
RViz pose before allowing motor output. Configure `joint_direction` and
`joint_offset` in `config/hardware_bridge.yaml` as needed.

## Command and arm

Start a command source such as `joint_impedance_node`, with `q_des` close to the
measured joint positions. Then launch the bridge with the master output lock
open and explicitly arm it:

```bash
ros2 launch a_l1_real_robot real_robot.launch.py \
  port_name:=/dev/ttyUSB0 \
  enable_motor_output:=true \
  use_rviz:=true

ros2 service call /a_l1_real_robot/set_armed \
  std_srvs/srv/SetBool "{data: true}"
```

Controlled disarm:

```bash
ros2 service call /a_l1_real_robot/set_armed \
  std_srvs/srv/SetBool "{data: false}"
```

The current state is published on `/a_l1_real_robot/state`. States are
`DISARMED`, `ARMING`, `ARMED`, `DISARMING`, and `FAULT`.

## ROS interfaces

- Subscribes: `/a_l1/joint_command` (`a_l1_msgs/msg/Al1JointCommand`)
- Publishes: `/joint_states` (`sensor_msgs/msg/JointState`)
- Publishes: `/a_l1_real_robot/command_sent`
  (`a_l1_msgs/msg/Al1JointCommand`)
- Publishes: `/a_l1_real_robot/state` (`std_msgs/msg/String`)
- Service: `/a_l1_real_robot/set_armed` (`std_srvs/srv/SetBool`)

Protocol V1 carries seven float values per frame. This package uses six joints
and always transmits zero in the seventh slot.
