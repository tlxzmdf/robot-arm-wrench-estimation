#!/usr/bin/env python3
"""Bridge the uplink arm command JSON to Cartesian controller targets."""

import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped, Vector3Stamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String


class JoystickCartesianBridge(Node):
    def __init__(self):
        super().__init__("joystick_cartesian_bridge")
        self.declare_parameter("input_topic", "/rc/desired/arm")
        self.declare_parameter("pose_topic", "/a_l1/cartesian/desired_pose")
        self.declare_parameter("twist_topic", "/a_l1/cartesian/desired_twist")
        self.declare_parameter("rpy_topic", "/a_l1/joystick/target_rpy")
        self.declare_parameter("frame_id", "base_link")
        self.declare_parameter("position_shift", [0.0, 0.0, 0.0])
        self.declare_parameter("publish_rate", 20.0)
        self.declare_parameter("input_timeout", 0.2)
        self.declare_parameter("max_linear_speed", 0.25)
        self.declare_parameter("max_angular_speed", 0.8)

        self.frame_id = self.get_parameter("frame_id").value
        self.shift = [float(x) for x in self.get_parameter("position_shift").value]
        if len(self.shift) != 3:
            raise ValueError("position_shift must contain exactly three values")
        self.input_timeout = float(self.get_parameter("input_timeout").value)
        self.max_linear_speed = float(self.get_parameter("max_linear_speed").value)
        self.max_angular_speed = float(self.get_parameter("max_angular_speed").value)

        self.pose_pub = self.create_publisher(
            PoseStamped, self.get_parameter("pose_topic").value, 10)
        self.twist_pub = self.create_publisher(
            TwistStamped, self.get_parameter("twist_topic").value, 10)
        self.rpy_pub = self.create_publisher(
            Vector3Stamped, self.get_parameter("rpy_topic").value, 10)
        self.command_sub = self.create_subscription(
            String, self.get_parameter("input_topic").value, self.command_callback, 10)
        self.last_command_time = 0.0
        self.last_pose = None
        self.last_twist = [0.0] * 6
        rate = max(float(self.get_parameter("publish_rate").value), 1.0)
        self.timer = self.create_timer(1.0 / rate, self.publish_targets)

        self.get_logger().info(
            f"Joystick Cartesian bridge started; shift={self.shift} m")

    @staticmethod
    def rpy_to_quaternion(roll, pitch, yaw):
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        return (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        )

    def command_callback(self, message):
        try:
            command = json.loads(message.data)
            if int(command["mode"]) != 1:
                return
            position = [float(x) for x in command["arm_position"]]
            velocity = [float(x) for x in command["arm_velocity"]]
            if len(position) != 6 or len(velocity) != 6:
                raise ValueError("arm_position and arm_velocity must contain six values")
            values = position + velocity
            if not all(math.isfinite(x) for x in values):
                raise ValueError("non-finite arm command")
            self.last_pose = position
            self.last_twist = velocity
            self.last_command_time = time.monotonic()
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self.get_logger().warning(f"Invalid arm command: {exc}")

    def publish_targets(self):
        now = self.get_clock().now().to_msg()
        fresh = self.last_pose is not None and (
            time.monotonic() - self.last_command_time <= self.input_timeout)
        if not fresh:
            return

        pose = PoseStamped()
        pose.header.stamp = now
        pose.header.frame_id = self.frame_id
        pose.pose.position.x = self.last_pose[0] + self.shift[0]
        pose.pose.position.y = self.last_pose[1] + self.shift[1]
        pose.pose.position.z = self.last_pose[2] + self.shift[2]
        qx, qy, qz, qw = self.rpy_to_quaternion(*self.last_pose[3:6])
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        self.pose_pub.publish(pose)

        twist = TwistStamped()
        twist.header.stamp = now
        twist.header.frame_id = self.frame_id
        twist.twist.linear.x = max(-self.max_linear_speed, min(self.max_linear_speed, self.last_twist[0]))
        twist.twist.linear.y = max(-self.max_linear_speed, min(self.max_linear_speed, self.last_twist[1]))
        twist.twist.linear.z = max(-self.max_linear_speed, min(self.max_linear_speed, self.last_twist[2]))
        twist.twist.angular.x = max(-self.max_angular_speed, min(self.max_angular_speed, self.last_twist[3]))
        twist.twist.angular.y = max(-self.max_angular_speed, min(self.max_angular_speed, self.last_twist[4]))
        twist.twist.angular.z = max(-self.max_angular_speed, min(self.max_angular_speed, self.last_twist[5]))
        self.twist_pub.publish(twist)

        rpy = Vector3Stamped()
        rpy.header = pose.header
        rpy.vector.x, rpy.vector.y, rpy.vector.z = self.last_pose[3:6]
        self.rpy_pub.publish(rpy)


def main():
    rclpy.init()
    node = JoystickCartesianBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
