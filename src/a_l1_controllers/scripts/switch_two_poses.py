#!/usr/bin/env python3
"""Alternate the arm between the remembered pose and the pose at startup."""
import argparse
import time

import numpy as np
import pinocchio as pin
import rclpy
from a_l1_msgs.msg import Al1JointCommand
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool

URDF = (
    "/root/first_genration_arm_controllers_plus/install/"
    "a_l1_description/share/a_l1_description/urdf/a_l1_sim.urdf"
)
REMEMBERED = np.array([
    0.01201629638671875,
    0.5693902969360352,
    -0.7696266174316406,
    -0.03855323791503906,
    0.0811335563659668,
    -0.0027619361877441405,
])
LOWER = np.array([-4.0, -3.14, -1.57, -4.0, -2.0, -4.0])
UPPER = np.array([4.0, 1.57, 1.57, 4.0, 2.0, 4.0])
KP = [60.0, 60.0, 60.0, 2.5, 2.5, 2.5]
KD = [2.2, 2.2, 2.2, 0.45, 0.45, 0.45]
TORQUE_LIMIT = np.array([9.0, 9.0, 9.0, 1.6, 1.6, 1.6])
NAMES = [f"joint{i}" for i in range(1, 7)]


def smoothstep(elapsed, duration):
    if duration <= 0.0:
        return 1.0, 0.0
    u = min(max(elapsed / duration, 0.0), 1.0)
    blend = u * u * (3.0 - 2.0 * u)
    rate = (6.0 * u - 6.0 * u * u) / duration
    return blend, rate


class SwitchTwoPoses(Node):
    def __init__(self, hold_sec, move_sec):
        super().__init__("switch_two_poses")
        self.hold_sec = hold_sec
        self.move_sec = move_sec
        self.model = pin.buildModelFromUrdf(URDF)
        self.data = self.model.createData()
        self.measured = None
        self.current_pose = None
        self.state = None
        self.armed = False
        self.was_armed = False
        self.origin = None
        self.goal = None
        self.goal_name = "current"
        self.phase_start = None
        self.holding = False
        self.arm_request_at = 0.0
        self.clearing_fault = False
        self.client = self.create_client(SetBool, "/a_l1_real_robot/set_armed")
        self.publisher = self.create_publisher(Al1JointCommand, "/a_l1/joint_command", 10)
        self.create_subscription(
            JointState, "/joint_states", self.on_joint_state, qos_profile_sensor_data)
        state_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(String, "/a_l1_real_robot/state", self.on_state, state_qos)
        self.create_timer(0.01, self.on_timer)

    def on_joint_state(self, message):
        index = {name: i for i, name in enumerate(message.name)}
        if any(name not in index for name in NAMES):
            return
        self.measured = np.array([message.position[index[name]] for name in NAMES])

    def on_state(self, message):
        self.state = message.data
        self.armed = message.data == "ARMED"

    def request_arm(self, enable):
        if not self.client.service_is_ready():
            return
        request = SetBool.Request()
        request.data = enable
        self.client.call_async(request)
        self.arm_request_at = time.monotonic()

    def ensure_output(self):
        now = time.monotonic()
        if now - self.arm_request_at < 1.0 or self.measured is None:
            return
        if self.state == "FAULT":
            self.clearing_fault = True
            self.get_logger().info("Clearing FAULT before arming")
            self.request_arm(False)
        elif self.state == "DISARMED":
            self.clearing_fault = False
            self.get_logger().info("Arming at the current pose")
            self.request_arm(True)

    def begin_cycle(self):
        self.current_pose = np.clip(self.measured.copy(), LOWER, UPPER)
        self.origin = self.current_pose.copy()
        self.goal = np.clip(REMEMBERED, LOWER, UPPER)
        self.goal_name = "remembered"
        self.phase_start = time.monotonic()
        self.holding = False
        self.get_logger().info(
            f"Current pose {np.round(self.current_pose, 4).tolist()}")
        self.get_logger().info("Moving to remembered pose")

    def advance(self):
        now = time.monotonic()
        elapsed = now - self.phase_start
        if not self.holding:
            blend, rate = smoothstep(elapsed, self.move_sec)
            q_des = self.origin + blend * (self.goal - self.origin)
            dq_des = (self.goal - self.origin) * rate
            if elapsed >= self.move_sec:
                self.holding = True
                self.phase_start = now
                self.get_logger().info(f"Holding {self.goal_name} for {self.hold_sec:.0f}s")
            return q_des, dq_des
        if elapsed >= self.hold_sec:
            self.origin = self.goal.copy()
            if self.goal_name == "remembered":
                self.goal = self.current_pose.copy()
                self.goal_name = "current"
            else:
                self.goal = np.clip(REMEMBERED, LOWER, UPPER)
                self.goal_name = "remembered"
            self.phase_start = now
            self.holding = False
            self.get_logger().info(f"Moving to {self.goal_name} pose")
        return self.goal, np.zeros(6)

    def on_timer(self):
        if self.measured is None:
            return
        self.ensure_output()
        if self.armed and not self.was_armed:
            self.begin_cycle()
        self.was_armed = self.armed

        if not self.armed or self.origin is None:
            q_des = np.clip(self.measured, LOWER, UPPER)
            dq_des = np.zeros(6)
        else:
            q_des, dq_des = self.advance()
            q_des = np.clip(q_des, LOWER, UPPER)

        gravity = pin.computeGeneralizedGravity(self.model, self.data, self.measured)
        tau = np.clip(gravity, -TORQUE_LIMIT, TORQUE_LIMIT)
        command = Al1JointCommand()
        command.header.stamp = self.get_clock().now().to_msg()
        for joint in range(6):
            command.q_des[joint] = float(q_des[joint])
            command.dq_des[joint] = float(dq_des[joint])
            command.kp[joint] = KP[joint]
            command.kd[joint] = KD[joint]
            command.tau_ff[joint] = float(tau[joint])
        self.publisher.publish(command)


def main():
    parser = argparse.ArgumentParser(
        description="Switch between the remembered pose and the pose at startup.")
    parser.add_argument("--hold", type=float, default=3.0, help="Seconds to dwell at each pose")
    parser.add_argument("--move", type=float, default=3.0, help="Seconds for each smooth transition")
    args = parser.parse_args()
    rclpy.init()
    rclpy.spin(SwitchTwoPoses(args.hold, args.move))


if __name__ == "__main__":
    main()
