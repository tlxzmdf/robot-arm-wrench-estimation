# A-L1 arm controllers plus

Clean ROS 2 workspace for the first-generation WindShape A-L1 arm. The source
layout follows the second-generation controller workspace while retaining the
A-L1 model, Protocol V1 calibration, limits, and joint directions.

## Architecture

| Package | Responsibility |
| --- | --- |
| `a_l1_description` | Six-axis A-L1 model, meshes, Gazebo configuration, and launch |
| `a_l1_msgs` | Fixed-size command shared by controllers, simulation, and hardware |
| `a_l1_controllers` | Joint impedance, Cartesian impedance, FK, filtering, and joystick input |
| `a_l1_real_robot` | Protocol V1 serial transport, safety state machine, and RViz launch |
| `a_l1_sim_bridge` | Converts the shared command into bounded simulation effort commands |
| `a_l1_world_control` | Optional VRPN/mocap world-frame pose controller |

The controlled arm is `joint1` through `joint6`. Protocol V1 still sends seven
wire values; slot seven is deliberately reserved for an optional end effector
and is transmitted as zero by this workspace.

## Build

```bash
cd /home/sheny/job_workspace/windshape_workspace/the_implemented_code/motion_pnc_windshape/motion_control/arm_control/first_genration_arm_controllers_plus
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

Run the following setup in every new terminal:

```bash
cd /home/sheny/job_workspace/windshape_workspace/the_implemented_code/motion_pnc_windshape/motion_control/arm_control/first_genration_arm_controllers_plus
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

## Launch sequence: simulation

Terminal 1 — start Gazebo, `robot_state_publisher`, ros2_control, and the
simulation command bridge:

```bash
ros2 launch a_l1_description gazebo.launch.py
```

Terminal 2 — start exactly one command-producing controller. For conservative
joint impedance control:

```bash
ros2 launch a_l1_controllers joint_impedance.launch.py
```

For Cartesian impedance control, use this instead of the joint controller:

```bash
ros2 launch a_l1_controllers cartesian_impedance.launch.py
```

Terminal 3 — when using Cartesian control, send a target pose:

```bash
ros2 topic pub --once /a_l1/cartesian/desired_pose \
  geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: base_link}, pose: {position: {x: 0.30, y: 0.00, z: 0.25}, orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}}"
```

Optional joystick-to-Cartesian input, used only with the Cartesian controller:

```bash
ros2 launch a_l1_controllers joystick_cartesian_bridge.launch.py
```

The simulation and real robot consume the same topic:

```text
/a_l1/joint_command  a_l1_msgs/msg/Al1JointCommand
```

## Launch sequence: real robot

Keep a physical emergency stop ready and support the arm during initial tests.
Never run more than one command-producing controller at the same time.

### 1. Feedback-only verification

Start with motor output locked and verify feedback, joint signs, zero offsets,
and the RViz pose. No motor command frames are transmitted in this mode.

Terminal 1:

```bash
ros2 launch a_l1_real_robot real_robot.launch.py \
  port_name:=/dev/ttyUSB0 \
  enable_motor_output:=false \
  use_rviz:=true
```

Terminal 2:

```bash
ros2 topic echo /joint_states
ros2 topic echo /a_l1_real_robot/state
```

Confirm that physical positive motion agrees with the URDF. Correct
`joint_direction` and `joint_offset` in
`src/a_l1_real_robot/config/hardware_bridge.yaml` before proceeding. Stop the
feedback-only launch after verification.

### 2. Permit output, but remain disarmed

Terminal 1:

```bash
ros2 launch a_l1_real_robot real_robot.launch.py \
  port_name:=/dev/ttyUSB0 \
  enable_motor_output:=true \
  use_rviz:=true
```

This only opens the master output lock. The bridge still starts in `DISARMED`.

### 3. Start one controller

Before using joint impedance control, set `q_des` in
`src/a_l1_controllers/config/joint_impedance.yaml` close to the measured joint
positions. Then, in Terminal 2:

```bash
ros2 launch a_l1_controllers joint_impedance.launch.py
```

Alternatively, start Cartesian impedance control in Terminal 2:

```bash
ros2 launch a_l1_controllers cartesian_impedance.launch.py
```

Do not launch both controllers together.

### 4. Inspect the command and arm explicitly

Terminal 3:

```bash
ros2 topic echo /a_l1/joint_command
```

After confirming fresh feedback and a sensible command, arm the bridge:

```bash
ros2 service call /a_l1_real_robot/set_armed \
  std_srvs/srv/SetBool "{data: true}"
```

The arming request is rejected unless feedback and commands are fresh, measured
velocity is low, all joints are within limits, and the requested pose is close
to the measured pose.

### 5. Controlled shutdown

Disarm before stopping a controller or shutting down the bridge:

```bash
ros2 service call /a_l1_real_robot/set_armed \
  std_srvs/srv/SetBool "{data: false}"
```

Wait until `/a_l1_real_robot/state` reports `DISARMED`, then stop the controller
and hardware bridge.

## Launch sequence: optional world-frame control

World-frame control requires valid VRPN poses on
`/vrpn_mocap/arm_body/pose` and `/vrpn_mocap/arm_endeffector/pose`.

1. Start the real-robot bridge with `enable_motor_output:=true`; it remains
   disarmed.
2. Confirm `/joint_states` and both mocap pose topics are fresh and use the
   `world` frame.
3. Start the world controller instead of the joint or Cartesian controller:

```bash
ros2 launch a_l1_world_control world_controller.launch.py
```

4. Enable it. By default, it captures the current measured tool pose as its
   initial target:

```bash
ros2 service call /a_l1_world_control/set_enabled \
  std_srvs/srv/SetBool "{data: true}"
```

5. Inspect `/a_l1/joint_command`, then arm the real-robot bridge:

```bash
ros2 service call /a_l1_real_robot/set_armed \
  std_srvs/srv/SetBool "{data: true}"
```

To stop, disarm `/a_l1_real_robot/set_armed` first and then disable
`/a_l1_world_control/set_enabled`.

## Safety notes

This software does not replace a physical emergency stop or firmware watchdog.
Support the arm during initial testing and begin with conservative gains.
