# a_l1_world_control

World-frame pose controller for the six-joint arm. The controller uses direct VRPN poses for
`arm_body` and `arm_endeffector`, uses no mocap-derived velocity or acceleration, and controls a
massless tool frame fixed 8 cm along link6 x and rotated -45 degrees around x.

## Safety

The controller starts disabled and publishes no motor commands until its enable service succeeds.
Enabling captures the current measured tool pose by default. If mocap or joint feedback becomes
stale, the controller enters `FAULT` and stops publishing commands so the hardware bridge watchdog
can disarm. Test with the arm supported and hardware motor output disabled first.

Do not run another A-L1 command-producing controller at the same time.

## Build and launch

```bash
cd /path/to/first_genration_arm_controllers_plus
source /opt/ros/jazzy/setup.bash
colcon build --packages-up-to a_l1_world_control --symlink-install
source install/setup.bash
ros2 launch a_l1_world_control world_controller.launch.py
```

Enable or disable the controller:

```bash
ros2 service call /a_l1_world_control/set_enabled std_srvs/srv/SetBool "{data: true}"
ros2 service call /a_l1_world_control/set_enabled std_srvs/srv/SetBool "{data: false}"
```

The controller publishes the shared `a_l1_msgs/msg/Al1JointCommand` on
`/a_l1/joint_command`, so simulation and the real-hardware bridge use the same interface.
