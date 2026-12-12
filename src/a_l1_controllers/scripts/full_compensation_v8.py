#!/usr/bin/env python3
"""全补偿V8: active torque nudge up to known static friction.

dq_des stays 0. A joint moves only if the added feedforward overcomes friction.
This module does not arm the bridge. `python3 full_compensation_v8.py` only
runs the logic self-check and does not publish. `--run` is the real hold; it
still refuses to call the arm service.
"""

from __future__ import annotations

import argparse
import itertools
import json
import queue
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pinocchio as pin

import full_compensation_v2 as fc

N = fc.N
JOINT5 = 4
JOINT5_HI = 0.10
POSE = np.array([0.014, 0.582, -0.785, -1.0, -0.5, -0.002], float)
KP = np.array([60.0, 60.0, 60.0, 2.5, 2.5, 2.5])
KD = np.array([2.2, 2.2, 2.2, 0.45, 0.45, 0.45])
PROBE_SIGN = np.ones(N)
V_FAST = 0.10
V_CREEP = 0.05
DISP_JOINT = 0.01
DISP_ABORT = 1.0
STEADY_S = 0.3
TOGETHER_S = 1.0
RAMP_S = 8.0
CAP_HOLD_S = 0.4
PUBLISH_RATE = 100.0
FEEDBACK_TIMEOUT = 0.5
MOVE_FLOOR = 5.0
GOTO_SPEED = 0.30
ERR_ABORT = 0.20
SPEED_ABORT = 2.0
LOWER = np.array([-4.0, -3.14, -1.65, -4.0, -2.0, -4.0])
UPPER = np.array([4.0, 1.60, 1.57, 4.0, 2.0, 4.0])
HOST = "127.0.0.1"
PORT = 8771
NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
REASON_TEXT = {
    "": "等待",
    "mit": "MIT 已能推动",
    "creep_valid": "有效慢滑",
    "creep_invalid": "无效",
    "speed": "超速",
    "displacement": "位移",
    "saturated": "到上限未动",
    "abort": "已停止",
    "skip": "不考虑",
}
FRICTION_PATH = fc.ROOT / "data" / "friction_ident" / "friction_ident.json"
CREEP_PATH = fc.DATA_ROOT / "v8_creep.json"
COMMAND_TOPIC = "/a_l1/joint_command"


def load_friction(path=FRICTION_PATH):
    payload = json.loads(Path(path).read_text())
    fs = np.zeros(N)
    fd = np.zeros(N)
    for item in payload["static"]:
        fs[int(item["joint"]) - 1] = float(item["fs"])
    for item in payload["kinetic"]:
        fd[int(item["joint"]) - 1] = float(item["fd"])
    if np.any(fs <= 0.0) or np.any(fd <= 0.0):
        raise RuntimeError(f"摩擦表缺少静摩擦或动摩擦: {path}")
    return fs, fd


def hold_position(pose=POSE):
    q_des = np.asarray(pose, float).copy()
    q_des[JOINT5] = min(float(q_des[JOINT5]), JOINT5_HI)
    return q_des


def move_duration(start, goal):
    distance = float(np.max(np.abs(np.asarray(goal, float) - np.asarray(start, float))))
    return max(MOVE_FLOOR, 1.875 * distance / GOTO_SPEED)


def quintic(progress):
    progress = min(max(float(progress), 0.0), 1.0)
    shaped = 10 * progress ** 3 - 15 * progress ** 4 + 6 * progress ** 5
    derivative = 30 * progress * progress * (1.0 - progress) ** 2
    return shaped, derivative


def trajectory_at(origin, goal, elapsed, duration):
    progress = min(max(float(elapsed) / float(duration), 0.0), 1.0)
    shaped, derivative = quintic(progress)
    delta = np.asarray(goal, float) - np.asarray(origin, float)
    position = np.asarray(origin, float) + shaped * delta
    velocity = derivative * delta / float(duration)
    return position, velocity


def pd_torque(q, v, q_des):
    return KP * (np.asarray(q_des, float) - np.asarray(q, float)) + KD * (0.0 - np.asarray(v, float))


def ramp_add(current, gravity, rated, sign, rate, dt):
    """Increase τ_add along the scheduled sign until the feedforward reaches the rated torque."""
    proposed = float(current) + float(sign) * float(rate) * float(dt)
    lo = -float(rated) - float(gravity)
    hi = float(rated) - float(gravity)
    if lo > hi:
        return float(current)
    return float(min(max(proposed, lo), hi))


def steady(history, now, fs):
    """True when the command-tracking gap stays quiet for the last 0.3 s.

    The gap is τ_pd + g + τ_add − τ_fb. A slow yield changes τ_pd, and the
    probe itself changes τ_add; neither is an external jump. A real push that
    the motor torque does not follow still widens this gap.
    """
    window = [value for stamp, value in history if now - stamp <= STEADY_S + 1e-9]
    if len(window) < 2 or not history:
        return False
    span = float(now - history[0][0])
    if span < STEADY_S - 1e-3:
        return False
    width = max(window) - min(window)
    return width <= max(0.05, 0.5 * float(fs))


def tool_jacobian(arm, position):
    position = np.asarray(position, float)
    pin.computeJointJacobians(arm.model, arm.data, position)
    pin.updateFramePlacements(arm.model, arm.data)
    tool = arm.model.getFrameId("tool")
    jacobian = np.asarray(pin.getFrameJacobian(
        arm.model, arm.data, tool, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED), float)
    singular = np.linalg.svd(jacobian, compute_uv=False)
    return jacobian, singular


def force_set(arm, position, residual, fs, known=None, include_vertices=True):
    """Vertices of J^T w = residual - τ_s. Known joints are fixed; the rest use ±fs."""
    jacobian, singular = tool_jacobian(arm, position)
    known = {} if known is None else dict(known)
    free = [joint for joint in range(N) if joint not in known]
    vertices = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(free)):
        friction = np.asarray(fs, float).copy()
        for joint, value in known.items():
            friction[joint] = float(value)
        for joint, sign in zip(free, signs):
            friction[joint] = float(fs[joint]) * float(sign)
        wrench = np.asarray(fc.solve_wrench(jacobian, np.asarray(residual, float) - friction), float)
        vertices.append(fc.as_list(wrench[:3]))
    stacked = np.asarray(vertices, float) if vertices else np.zeros((0, 3))
    ranges = []
    for axis in range(3):
        column = stacked[:, axis] if len(stacked) else np.zeros(1)
        ranges.append([float(np.min(column)), float(np.max(column))])
    report = dict(
        count=len(vertices),
        known_joints=[int(joint) + 1 for joint in sorted(known)],
        sigma_min=float(np.min(singular)),
        fx=ranges[0],
        fy=ranges[1],
        fz=ranges[2],
    )
    if include_vertices:
        report["vertices"] = vertices
    return report


def command_message(q_des, tau_ff):
    q_des = hold_position(q_des)
    dq_des = np.zeros(N)
    if float(q_des[JOINT5]) > JOINT5_HI + 1e-12:
        raise RuntimeError("关节 5 的指令超过 +0.10 rad")
    if float(np.max(np.abs(dq_des))) != 0.0:
        raise RuntimeError("速度指令必须为 0")
    return dict(
        q_des=fc.as_list(q_des),
        dq_des=fc.as_list(dq_des),
        kp=fc.as_list(KP),
        kd=fc.as_list(KD),
        tau_ff=fc.as_list(tau_ff),
    )


def preflight(bridge, publisher_count, q, q_des):
    if bridge != "ARMED":
        raise RuntimeError(f"桥现在是{bridge or '没有状态'}。本程序不会自行使能。")
    if int(publisher_count) != 0:
        raise RuntimeError("已经有别的程序在发布关节命令，这次没有启动。")
    q = np.asarray(q, float)
    q_des = hold_position(q_des)
    if float(q[JOINT5]) > JOINT5_HI or float(q_des[JOINT5]) > JOINT5_HI:
        raise RuntimeError("关节 5 高于 +0.10 rad，不能开始。")
    if float(np.max(np.abs(q - q_des))) > DISP_ABORT:
        raise RuntimeError("当前姿态离保持点超过 1 rad，不主动移动。")


class ActiveFriction:
    """Joints 1–3 ramp until they actually slide. Joints 4–6 are left alone."""

    def __init__(self, fs, fd, q_des=None, probe_sign=None):
        self.fs = np.asarray(fs, float).copy()
        self.fd = np.asarray(fd, float).copy()
        self.q_des = hold_position(POSE if q_des is None else q_des)
        self.sign = np.asarray(PROBE_SIGN if probe_sign is None else probe_sign, float).copy()
        self.sign[self.sign == 0.0] = 1.0
        self.sign = np.sign(self.sign)
        self.tau_add = np.zeros(N)
        self.active = np.array([True, True, True, False, False, False])
        self.reason = ["", "", "", "skip", "skip", "skip"]
        self.records = []
        self.history = [[] for _joint in range(N)]
        self.cap_since = [None] * N
        self.stopped = False
        self.abort_reason = ""
        self.applied = np.zeros(N)
        self.origin = None
        self.peak = [None] * N

    def _finish(self, joint, reason, record=None):
        self.tau_add[joint] = 0.0
        self.active[joint] = False
        self.reason[joint] = reason
        self.cap_since[joint] = None
        if record is not None:
            self.records.append(record)

    def _abort(self, reason):
        self.tau_add[:] = 0.0
        self.applied[:] = 0.0
        self.active[:] = False
        self.stopped = True
        self.abort_reason = reason
        for joint in range(N):
            if not self.reason[joint]:
                self.reason[joint] = "abort"

    def _remember(self, now, unexplained):
        for joint in range(N):
            self.history[joint].append((float(now), float(unexplained[joint])))
            self.history[joint] = [
                item for item in self.history[joint]
                if now - item[0] <= STEADY_S + 1e-9
            ]

    def step(self, now, q, v, tau, gravity):
        q = np.asarray(q, float)
        v = np.asarray(v, float)
        tau = np.asarray(tau, float)
        gravity = np.asarray(gravity, float)
        q_des = self.q_des
        if self.stopped:
            return self._command(q, gravity, hold_here=True)

        if float(np.max(np.abs(q - q_des))) > DISP_ABORT:
            self._abort("离开保持点超过 1 rad")
            return self._command(q, gravity, hold_here=True)

        tau_pd = pd_torque(q, v, q_des)
        if self.origin is None:
            self.origin = q.copy()
        command_gap = tau_pd + gravity + self.applied - tau
        for joint in range(N):
            if not self.active[joint]:
                self.tau_add[joint] = 0.0
                continue
            speed = float(v[joint])
            if abs(speed) > V_FAST:
                self._finish(joint, "speed")
                continue
            if abs(float(self.applied[joint])) <= 1e-12 and abs(speed) > V_CREEP:
                self._finish(joint, "mit")
                continue
            if abs(float(q[joint] - self.origin[joint])) > DISP_JOINT:
                self._finish(joint, "displacement")
                continue
            if abs(speed) <= V_CREEP:
                effort = float(tau_pd[joint] + self.applied[joint]) * float(self.sign[joint])
                peak = self.peak[joint]
                if peak is None or effort >= peak["effort"]:
                    self.peak[joint] = dict(
                        effort=effort,
                        time=float(now),
                        q=q.copy(),
                        residual=(gravity - tau).copy(),
                        tau=float(tau[joint]),
                        tau_pd=float(tau_pd[joint]),
                        tau_add=float(self.applied[joint]),
                    )
            if V_CREEP < abs(speed) <= V_FAST:
                valid = steady(self.history[joint], now, self.fs[joint])
                sign_v = float(np.sign(speed))
                peak = self.peak[joint]
                if peak is None:
                    peak = dict(
                        time=float(now),
                        q=q.copy(),
                        residual=(gravity - tau).copy(),
                        tau=float(tau[joint]),
                        tau_pd=float(tau_pd[joint]),
                        tau_add=float(self.applied[joint]),
                    )
                self._finish(joint, "creep_valid" if valid else "creep_invalid", dict(
                    joint=joint + 1,
                    valid=bool(valid),
                    reason="creep_valid" if valid else "creep_invalid",
                    sign_v=sign_v,
                    time=float(now),
                    peak_time=float(peak["time"]),
                    fs=float(self.fs[joint]),
                    fd=float(self.fd[joint]),
                    tau_fb=float(peak["tau"]),
                    tau_pd=float(peak["tau_pd"]),
                    tau_add=float(peak["tau_add"]),
                    v=speed,
                    friction=float(self.fs[joint] * sign_v) if valid else None,
                    q=fc.as_list(peak["q"]),
                    residual=fc.as_list(peak["residual"]),
                ))
                continue
            rate = float(self.fs[joint]) / RAMP_S
            updated = ramp_add(
                self.tau_add[joint], gravity[joint], fc.RATED[joint],
                self.sign[joint], rate, 1.0 / PUBLISH_RATE)
            at_cap = abs(abs(float(gravity[joint]) + updated) - float(fc.RATED[joint])) <= 1e-3
            if at_cap:
                if self.cap_since[joint] is None:
                    self.cap_since[joint] = float(now)
                elif now - self.cap_since[joint] >= CAP_HOLD_S:
                    self._finish(joint, "saturated")
                    continue
            else:
                self.cap_since[joint] = None
            self.tau_add[joint] = updated

        self._remember(now, command_gap)
        self.applied = self.tau_add.copy()
        if not np.any(self.active):
            self.stopped = True
        return self._command(q, gravity, hold_here=False)

    def _command(self, q, gravity, hold_here):
        q_des = np.asarray(q, float).copy() if hold_here else self.q_des.copy()
        q_des = hold_position(q_des)
        tau_ff = np.clip(np.asarray(gravity, float) + self.tau_add, -fc.RATED, fc.RATED)
        message = command_message(q_des, tau_ff)
        message["tau_add"] = fc.as_list(self.tau_add)
        message["stopped"] = bool(self.stopped)
        message["abort_reason"] = self.abort_reason
        return message


def latest_breaks(records):
    """Latest valid static-friction crossing of each joint."""
    chosen = {}
    for record in records:
        if not record.get("valid") or record.get("friction") is None or record.get("time") is None:
            continue
        joint = int(record["joint"])
        if joint not in chosen or float(record["time"]) >= float(chosen[joint]["time"]):
            chosen[joint] = record
    return chosen


def crossing_group(records):
    """Joints 1–3 form one event when their crossings lie within 1 s."""
    chosen = latest_breaks(records)
    group = [chosen[joint] for joint in (1, 2, 3) if joint in chosen]
    if len(group) < 3:
        return None
    times = [float(record["time"]) for record in group]
    if max(times) - min(times) > TOGETHER_S + 1e-9:
        return None
    return group


def exact_from_group(arm, group):
    """One wrench: each of joints 1–3 contributes its peak residual minus fs.

    Joints 4–6 are not probed; their friction is taken as 0 so the wrench is a point.
    """
    latest = max(group, key=lambda record: float(record["time"]))
    residual = np.asarray(latest["residual"], float).copy()
    position = np.asarray(latest["q"], float)
    known = {3: 0.0, 4: 0.0, 5: 0.0}
    for record in group:
        joint = int(record["joint"]) - 1
        residual[joint] = float(np.asarray(record["residual"], float)[joint])
        known[joint] = float(record["friction"])
    force = force_set(arm, position, residual, load_friction()[0], known)
    times = [float(record["time"]) for record in group]
    force["exact"] = True
    force["span_s"] = float(max(times) - min(times))
    return force


def attach_forces(arm, records):
    for record in records:
        residual = np.asarray(record["residual"], float)
        position = np.asarray(record["q"], float)
        record["exact"] = False
        if record["valid"] and record.get("friction") is not None:
            known = {int(record["joint"]) - 1: float(record["friction"])}
            record["force"] = force_set(arm, position, residual, load_friction()[0], known)
        else:
            record["force"] = force_set(arm, position, residual, load_friction()[0])
            record["friction"] = None
    group = crossing_group(records)
    if group is not None:
        point = exact_from_group(arm, group)
        for record in group:
            record["force"] = point
            record["exact"] = True
    return records


def run_live():
    """Hold the fixed pose. Does not call the arm service."""
    import rclpy
    from a_l1_msgs.msg import Al1JointCommand
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    fs, fd = load_friction()
    arm = fc.ArmModel()
    q_des = hold_position(POSE)

    rclpy.init()
    node = Node("full_compensation_v8")
    state = {"q": None, "v": None, "tau": None, "bridge": ""}

    def on_state(message):
        if len(message.position) < N or len(message.velocity) < N or len(message.effort) < N:
            return
        state["q"] = np.asarray(message.position[:N], float)
        state["v"] = np.asarray(message.velocity[:N], float)
        state["tau"] = np.asarray(message.effort[:N], float)

    def on_bridge(message):
        state["bridge"] = message.data

    node.create_subscription(JointState, "/joint_states", on_state, qos_profile_sensor_data)
    node.create_subscription(String, "/a_l1_real_robot/state", on_bridge, 10)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and state["q"] is None:
        rclpy.spin_once(node, timeout_sec=0.05)
    publishers = node.get_publishers_info_by_topic(COMMAND_TOPIC)
    try:
        preflight(state["bridge"], len(publishers), state["q"], q_des)
    except Exception:
        node.destroy_node()
        rclpy.shutdown()
        raise
    publisher = node.create_publisher(Al1JointCommand, COMMAND_TOPIC, qos_profile_sensor_data)
    if len(node.get_publishers_info_by_topic(COMMAND_TOPIC)) != 1:
        node.destroy_publisher(publisher)
        node.destroy_node()
        rclpy.shutdown()
        raise RuntimeError("关节命令发布者不唯一，没有继续发令。")

    probe = ActiveFriction(fs, fd, q_des)
    period = 1.0 / PUBLISH_RATE
    next_tick = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.002)
            now = time.monotonic()
            if now < next_tick:
                continue
            next_tick += period
            if len(node.get_publishers_info_by_topic(COMMAND_TOPIC)) != 1:
                probe._abort("出现了第二个关节命令发布者")
            q = state["q"]
            v = state["v"]
            tau = state["tau"]
            if q is None or v is None or tau is None:
                continue
            if state["bridge"] != "ARMED":
                probe._abort(f"桥变成 {state['bridge'] or '没有状态'}")
            gravity = np.clip(arm.rnea(q, np.zeros(N), np.zeros(N)), -fc.RATED, fc.RATED)
            message = probe.step(now, q, v, tau, gravity)
            outgoing = Al1JointCommand()
            outgoing.header.stamp = node.get_clock().now().to_msg()
            outgoing.q_des = message["q_des"]
            outgoing.dq_des = message["dq_des"]
            outgoing.kp = message["kp"]
            outgoing.kd = message["kd"]
            outgoing.tau_ff = message["tau_ff"]
            publisher.publish(outgoing)
            if probe.stopped:
                break
    finally:
        node.destroy_publisher(publisher)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    attach_forces(arm, probe.records)
    payload = dict(
        name="全补偿V8",
        enabled=False,
        commands_sent=True,
        armed_by_script=False,
        probe_sign=fc.as_list(probe.sign),
        abort_reason=probe.abort_reason,
        joint_reason=probe.reason,
        records=probe.records,
        note="有效跨越用峰值力矩减去静摩擦。关节 1、2、3 在 1 秒内跨过时合成一个力，关节 4、5、6 摩擦按 0。",
    )
    CREEP_PATH.parent.mkdir(parents=True, exist_ok=True)
    CREEP_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(probe.abort_reason or "六个关节都已结束", flush=True)
    return payload


def _expect(condition, text):
    if not condition:
        raise SystemExit(f"自检失败: {text}")


def self_check():
    fs, fd = load_friction()
    q_des = hold_position(POSE)
    gravity = np.zeros(N)

    def plant(add, q=None, v=None, tau=None):
        q = q_des.copy() if q is None else np.asarray(q, float)
        v = np.zeros(N) if v is None else np.asarray(v, float)
        if tau is None:
            tau = gravity - add
        return q, v, tau

    probe = ActiveFriction(fs, fd)
    add = np.zeros(N)
    for step in range(1, 101):
        q, v, tau = plant(add)
        message = probe.step(step / PUBLISH_RATE, q, v, tau, gravity)
        add = np.asarray(message["tau_add"], float)
        _expect(message["dq_des"] == [0.0] * N, "速度指令不是 0")
        _expect(float(message["q_des"][JOINT5]) <= JOINT5_HI, "关节 5 指令超过 +0.10")
    _expect(np.all(add[:3] > 0.0), "关节 1 到 3 没有同时增加附加力矩")
    _expect(np.all(add[3:] == 0.0), "关节 4 到 6 仍在加附加力矩")
    _expect(np.all(np.abs(add[:3]) <= fs[:3] + 1e-9), "附加力矩一开始就超过了静摩擦")

    quiet = ActiveFriction(fs, fd)
    v = np.zeros(N)
    v[0] = 0.04
    message = quiet.step(0.01, q_des, v, gravity, gravity)
    _expect(not message["stopped"] and quiet.active[0], "0.05 rad/s 以内的速度仍被当成已经在动")
    _expect(float(message["tau_add"][0]) > 0.0, "0.05 rad/s 以内时没有继续加力")
    fast = ActiveFriction(fs, fd)
    v[0] = 0.11
    message = fast.step(0.02, q_des, v, gravity, gravity)
    _expect(not message["stopped"] and fast.reason[0] == "speed", "速度超过 0.10 rad/s 时没有只停该关节")
    _expect(message["tau_add"][0] == 0.0 and fast.active[1] and fast.active[2], "一个关节超速后关节 2 和 3 没有继续")
    later = fast.step(0.03, q_des, v, gravity, gravity)
    _expect(not later["stopped"] and not fast.active[0] and later["tau_add"][0] == 0.0, "附加力矩为 0 且速度仍超过 0.10 rad/s 时没有只停该关节")

    held = ActiveFriction(fs, fd)
    q = q_des.copy()
    q[0] = q_des[0] + 0.015
    q[1] = q_des[1] - 0.020
    message = held.step(0.01, q, np.zeros(N), gravity, gravity)
    _expect(held.active[0] and held.active[1] and held.active[2], "跟踪力矩大于静摩擦时停止了加力")
    _expect(message["tau_add"][0] > 0.0 and message["tau_add"][1] > 0.0 and message["tau_add"][2] > 0.0, "关节 1 到 3 没有继续加附加力矩")
    _expect(message["tau_add"][3] == 0.0 and held.reason[3] == "skip", "关节 4 仍在做静摩擦")

    valid = ActiveFriction(fs, fd)
    add = np.zeros(N)
    for step in range(1, 41):
        q, v, tau = plant(add)
        message = valid.step(step / PUBLISH_RATE, q, v, tau, gravity)
        add = np.asarray(message["tau_add"], float)
    v = np.zeros(N)
    v[2] = 0.06
    message = valid.step(0.41, q_des, v, np.full(N, 3.0), gravity)
    record = next(item for item in valid.records if item["joint"] == 3)
    _expect(record["valid"] and record["friction"] == fs[2] * 1.0, "峰值力矩没有减去静摩擦")
    _expect(float(record["residual"][2]) > 0.0, "慢滑后的力矩盖过了峰值")
    _expect(record.get("reason") == "creep_valid", "慢滑记录没有状态")
    _expect(public_record(record)["reason"] == "有效慢滑", "慢滑记录不能显示")
    _expect(message["tau_add"][2] == 0.0, "慢滑之后没有收回该关节")
    later = valid.step(0.42, q_des, v, gravity, gravity)
    _expect(later["tau_add"][2] == 0.0 and not valid.active[2], "收回后又重新加力")

    yielding = ActiveFriction(fs, fd)
    add = np.zeros(N)
    q = q_des.copy()
    for step in range(1, 51):
        q = q_des.copy()
        q[0] = q_des[0] - 0.0002 * step
        tau_now = pd_torque(q, np.zeros(N), q_des) + gravity + add
        message = yielding.step(step / PUBLISH_RATE, q, np.zeros(N), tau_now, gravity)
        add = np.asarray(message["tau_add"], float)
    speed = np.zeros(N)
    speed[0] = 0.06
    tau_now = pd_torque(q, speed, q_des) + gravity + add
    message = yielding.step(0.51, q, speed, tau_now, gravity)
    record = next(item for item in yielding.records if item["joint"] == 1)
    _expect(record["valid"] and record["friction"] == fs[0] * 1.0, "跟踪力矩变化把慢滑判成无效")

    invalid = ActiveFriction(fs, fd)
    add = np.zeros(N)
    for step in range(1, 21):
        q, v, tau = plant(add)
        message = invalid.step(step / PUBLISH_RATE, q, v, tau, gravity)
        add = np.asarray(message["tau_add"], float)
    for step in range(21, 41):
        tau = gravity - add
        tau[1] += 1.0
        message = invalid.step(step / PUBLISH_RATE, q_des, np.zeros(N), tau, gravity)
        add = np.asarray(message["tau_add"], float)
    v = np.zeros(N)
    v[1] = -0.06
    message = invalid.step(0.41, q_des, v, gravity - add + np.array([0, 1.0, 0, 0, 0, 0]), gravity)
    record = next(item for item in invalid.records if item["joint"] == 2)
    _expect(not record["valid"] and record["friction"] is None, "外力先跳的慢滑仍被当成有效")

    displaced = ActiveFriction(fs, fd)
    displaced.step(0.01, q_des, np.zeros(N), gravity, gravity)
    q = q_des.copy()
    q[1] = q_des[1] + 0.011
    displaced.step(0.02, q, np.zeros(N), gravity, gravity)
    _expect(displaced.reason[1] == "displacement" and displaced.tau_add[1] == 0.0, "单关节位移没有只收回自己")
    _expect(displaced.active[0] and displaced.active[2], "单关节位移把其他探测关节也停了")

    runaway = ActiveFriction(fs, fd)
    q = q_des.copy()
    q[5] = q_des[5] - 1.01
    message = runaway.step(0.01, q, np.zeros(N), gravity, gravity)
    _expect(message["stopped"] and np.all(np.asarray(message["tau_add"]) == 0.0), "离开保持点后没有全部清零")

    creeping = ActiveFriction(fs, fd)
    creeping.tau_add[2] = 0.02
    creeping.applied[2] = 0.02
    v = np.zeros(N)
    v[2] = 0.11
    message = creeping.step(0.5, q_des, v, gravity - creeping.applied, gravity)
    _expect(creeping.reason[2] == "speed" and not message["stopped"], "超速时没有只收回该关节")
    message = creeping.step(0.51, q_des, v, gravity, gravity)
    _expect(not message["stopped"] and not creeping.active[2] and creeping.active[0], "收回后速度仍超过 0.10 rad/s 时把其他关节也停了")

    high = np.array(POSE)
    high[JOINT5] = 0.2
    clamped = hold_position(high)
    _expect(float(clamped[JOINT5]) <= JOINT5_HI, "关节 5 上限没有截断")
    try:
        preflight("DISARMED", 0, q_des, q_des)
        raise SystemExit("自检失败: 未使能时仍允许开始")
    except RuntimeError:
        pass
    try:
        preflight("ARMED", 1, q_des, q_des)
        raise SystemExit("自检失败: 已有发布者时仍允许开始")
    except RuntimeError:
        pass
    preflight("ARMED", 0, q_des, q_des)

    arm = fc.ArmModel()
    spread = force_set(arm, q_des, np.zeros(N), fs)
    _expect(spread["count"] == 64, "静止摩擦没有给出区间顶点")
    _expect(spread["fx"][1] - spread["fx"][0] > 0.0, "静摩擦区间没有在力上展开")
    known = force_set(arm, q_des, np.zeros(N), fs, {2: fd[2]})
    _expect(known["count"] == 32 and known["known_joints"] == [3], "已知一个关节后区间没有缩小")

    def cross_joints(marks):
        probe = ActiveFriction(fs, fd)
        add = np.zeros(N)
        for step in range(1, max(marks) + 1):
            speed = np.zeros(N)
            for joint, at in enumerate(marks):
                if step == at:
                    speed[joint] = 0.06
            q, _, tau = plant(add)
            message = probe.step(step / PUBLISH_RATE, q, speed, tau, gravity)
            add = np.asarray(message["tau_add"], float)
        return probe

    close = cross_joints((80, 60, 50))
    attach_forces(arm, close.records)
    _expect(len(close.records) == 3 and all(item["exact"] for item in close.records), "1 秒内的三次跨越没有合成")
    _expect(close.records[-1]["force"]["count"] == 1, "合成后仍是区间")
    _expect(all(abs(item["friction"] - fs[item["joint"] - 1]) < 1e-9 for item in close.records), "合成时没有用静摩擦")
    shown = public_record(close.records[-1])
    _expect(not isinstance(shown["fx"], list), "精确力仍显示成区间")
    apart = cross_joints((400, 200, 50))
    attach_forces(arm, apart.records)
    _expect(len(apart.records) == 3 and not any(item["exact"] for item in apart.records), "超过 1 秒的跨越被合成了一个力")
    _expect(apart.records[-1]["force"]["count"] == 32, "单独跨越没有留下静摩擦区间")

    origin = np.array([0.20, 1.27, -1.43, 0.00, 0.05, 0.00])
    goal = hold_position(POSE)
    duration = move_duration(origin, goal)
    peak = 0.0
    for step in range(1001):
        position, velocity = trajectory_at(origin, goal, duration * step / 1000.0, duration)
        _expect(float(position[JOINT5]) <= JOINT5_HI + 1e-12, "前往构型时关节 5 超过 +0.10")
        peak = max(peak, float(np.max(np.abs(velocity))))
    _expect(peak <= GOTO_SPEED + 1e-6, "前往构型的速度超过 0.30 rad/s")
    arrived, stopped = trajectory_at(origin, goal, duration, duration)
    _expect(float(np.max(np.abs(arrived - goal))) < 1e-9, "轨迹终点不是预设构型")
    _expect(float(np.max(np.abs(stopped))) < 1e-9, "到达构型时速度指令不是 0")
    page = PageApp(fs, fd)
    ok, _ = page.request_goto()
    _expect(ok is False and page.requests.empty() and not page.publishing, "未就绪时到达构型仍会发令")

    print("全补偿V8 自检通过，没有发布关节命令，也没有使能。", flush=True)
    print(
        "保持点静摩擦力区间，Fx "
        f"{spread['fx'][0]:+.3f}..{spread['fx'][1]:+.3f}  Fy "
        f"{spread['fy'][0]:+.3f}..{spread['fy'][1]:+.3f}  Fz "
        f"{spread['fz'][0]:+.3f}..{spread['fz'][1]:+.3f} N",
        flush=True,
    )
    print("探测符号是 +1 +1 +1 +1 +1 +1，不随跟踪误差改变。速度指令保持为 0。", flush=True)
    return spread


PAGE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>全补偿 V8</title>
<style>
  body { margin: 0; background: #10140f; color: #e7ecdf; font: 15px/1.45 "Segoe UI", sans-serif; }
  main { max-width: 1180px; margin: 0 auto; padding: 22px; }
  h1 { font-size: 22px; margin: 0 0 6px; }
  p { margin: 6px 0; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin: 14px 0; }
  button { background: #243023; color: #e7ecdf; border: 1px solid #4d6248; border-radius: 6px; padding: 8px 14px; }
  button:disabled { opacity: 0.4; }
  select { background: #1b221b; color: #e7ecdf; border: 1px solid #4d6248; border-radius: 4px; padding: 4px; }
  table { width: 100%; border-collapse: collapse; margin-top: 8px; }
  th, td { border-bottom: 1px solid #2c3828; padding: 6px 8px; text-align: right; font-variant-numeric: tabular-nums; }
  th:first-child, td:first-child, td.state { text-align: left; }
  .warn { color: #e0b15a; }
  .ok { color: #9dce8a; }
  svg { display: block; background: #182016; border-radius: 4px; }
</style>
</head>
<body>
<main>
  <h1>全补偿 V8</h1>
  <p id="ready">正在读取机械臂状态…</p>
  <p id="message">页面已打开，还没有发令。</p>
  <div class="row">
    <button id="goto" disabled>到达构型</button>
    <button id="hold" disabled>开始保持</button>
    <button id="probe" disabled>开始探测</button>
    <button id="stop" disabled>停止</button>
  </div>
  <div class="row" id="signs"></div>
  <h2>关节</h2>
  <p>黄线是附加力矩，绿线是速度。页面每秒刷新一次。</p>
  <table>
    <thead><tr><th>关节</th><th>状态</th><th>v</th><th>τ_pd</th><th>τ_add</th><th>fs</th><th>fd</th><th>最近几秒</th></tr></thead>
    <tbody id="joints"></tbody>
  </table>
  <h2>末端力</h2>
  <p id="force">还没有数据。</p>
  <h2>有效记录</h2>
  <table>
    <thead><tr><th>关节</th><th>结果</th><th>符号</th><th>v</th><th>τ_add</th><th>摩擦</th><th>Fx</th><th>Fy</th><th>Fz</th></tr></thead>
    <tbody id="records"></tbody>
  </table>
</main>
<script>
const signs = document.getElementById('signs');
for (let joint = 1; joint <= 6; joint += 1) {
  const label = document.createElement('label');
  label.textContent = '关节 ' + joint + ' ';
  const select = document.createElement('select');
  select.id = 'sign' + joint;
  ['+1', '-1'].forEach((text) => {
    const option = document.createElement('option');
    option.value = text === '+1' ? '1' : '-1';
    option.textContent = text;
    select.appendChild(option);
  });
  label.appendChild(select);
  signs.appendChild(label);
}
function num(value) {
  return value === null || value === undefined ? '—' : Number(value).toFixed(4);
}
function span(pair) {
  if (!pair) return '—';
  return Number(pair[0]).toFixed(3) + ' .. ' + Number(pair[1]).toFixed(3);
}
function axis(value) {
  if (value === null || value === undefined) return '—';
  if (Array.isArray(value)) return span(value);
  return Number(value).toFixed(3);
}
function spark(trace) {
  const width = 180;
  const height = 42;
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('width', width);
  svg.setAttribute('height', height);
  [['add', '#d2c07a'], ['v', '#8fbf9a']].forEach(([key, color]) => {
    const values = (trace || []).map((item) => item[key]);
    if (values.length < 2) return;
    const low = Math.min(...values);
    const high = Math.max(...values);
    const scale = high - low || 1;
    const points = values.map((value, index) => {
      const x = index * (width - 4) / (values.length - 1) + 2;
      const y = height - 4 - (value - low) / scale * (height - 8);
      return x.toFixed(1) + ',' + y.toFixed(1);
    }).join(' ');
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
    line.setAttribute('points', points);
    line.setAttribute('fill', 'none');
    line.setAttribute('stroke', color);
    line.setAttribute('stroke-width', '1.4');
    svg.appendChild(line);
  });
  return svg;
}
function apply(data) {
  const ready = document.getElementById('ready');
  ready.textContent = data.ready_text || '';
  ready.className = data.ready ? 'ok' : 'warn';
  document.getElementById('message').textContent = data.message || '';
  document.getElementById('goto').disabled = !(data.can_goto && data.mode === 'idle');
  document.getElementById('hold').disabled = !(data.ready && data.mode === 'idle');
  document.getElementById('probe').disabled = data.mode !== 'hold';
  document.getElementById('stop').disabled = data.mode === 'idle';
  for (let joint = 1; joint <= 6; joint += 1) {
    document.getElementById('sign' + joint).disabled = !!data.signs_locked;
    if (data.signs_locked && data.signs) {
      document.getElementById('sign' + joint).value = String(data.signs[joint - 1]);
    }
  }
  const body = document.getElementById('joints');
  body.replaceChildren();
  (data.joints || []).forEach((item) => {
    const row = document.createElement('tr');
    [item.joint, item.state, num(item.v), num(item.tau_pd), num(item.tau_add), num(item.fs), num(item.fd)].forEach((text, index) => {
      const cell = document.createElement('td');
      cell.textContent = text;
      if (index === 1) cell.className = 'state';
      row.appendChild(cell);
    });
    const curve = document.createElement('td');
    curve.appendChild(spark(item.trace));
    row.appendChild(curve);
    body.appendChild(row);
  });
  const force = data.force;
  document.getElementById('force').textContent = force
    ? force.note + '  Fx ' + axis(force.fx) + '  Fy ' + axis(force.fy) + '  Fz ' + axis(force.fz) + ' N'
    : '还没有数据。';
  const records = document.getElementById('records');
  records.replaceChildren();
  (data.records || []).forEach((item) => {
    const row = document.createElement('tr');
    [item.joint, item.reason, item.sign_v, num(item.v), num(item.tau_add), num(item.friction), axis(item.fx), axis(item.fy), axis(item.fz)].forEach((text) => {
      const cell = document.createElement('td');
      cell.textContent = text;
      row.appendChild(cell);
    });
    records.appendChild(row);
  });
}
async function post(url, body) {
  const response = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {}),
  });
  const data = await response.json();
  document.getElementById('message').textContent = data.message || '';
}
document.getElementById('goto').onclick = () => post('/goto');
document.getElementById('hold').onclick = () => post('/hold/start');
document.getElementById('probe').onclick = () => post('/probe/start', {
  sign: [1, 2, 3, 4, 5, 6].map((joint) => Number(document.getElementById('sign' + joint).value)),
});
document.getElementById('stop').onclick = () => post('/stop');
async function poll() {
  const response = await fetch('/status');
  apply(await response.json());
}
setInterval(poll, 1000);
poll();
</script>
</body>
</html>
"""


def joint_index(message):
    if message.name and all(name in message.name for name in NAMES):
        return [message.name.index(name) for name in NAMES]
    if len(message.position) >= N:
        return list(range(N))
    return None


def public_record(record):
    force = record.get("force") or {}
    reason = record.get("reason") or ""
    exact = bool(record.get("exact"))

    def axis_value(name):
        value = force.get(name)
        if exact and isinstance(value, list):
            return value[0]
        return value

    return dict(
        joint=record["joint"],
        valid=bool(record["valid"]),
        reason=REASON_TEXT.get(reason, reason),
        sign_v=record["sign_v"],
        v=record["v"],
        tau_add=record["tau_add"],
        friction=record["friction"],
        exact=exact,
        fx=axis_value("fx"),
        fy=axis_value("fy"),
        fz=axis_value("fz"),
    )


class PageApp:
    """Local page. It subscribes immediately and publishes only after 开始保持."""

    def __init__(self, fs, fd):
        self.fs = np.asarray(fs, float)
        self.fd = np.asarray(fd, float)
        self.arm = fc.ArmModel()
        self.q_des = hold_position(POSE)
        self.lock = threading.Lock()
        self.requests = queue.Queue()
        self.stop_thread = threading.Event()
        self.mode = "idle"
        self.publishing = False
        self.signs = np.ones(N)
        self.signs_locked = False
        self.probe = None
        self.records = []
        self.message = "页面已打开，还没有发令。"
        self.ready = False
        self.ready_text = "正在读取机械臂状态…"
        self.bridge = ""
        self.fresh = False
        self.publisher = None
        self.node = None
        self._state = {"bridge": "", "q": None, "v": None, "tau": None, "last_rx": 0.0}
        self.traces = [deque(maxlen=50) for _ in range(N)]
        self.view = []
        self.force = None
        self.next_trace = 0.0
        self.next_force = 0.0
        self.next_publish = 0.0
        self.next_watch = 0.0
        self.next_guard = 0.0
        self.pending_signs = np.ones(N)
        self.can_goto = False
        self.move_origin = None
        self.move_t0 = 0.0
        self.move_duration = 0.0
        self.track_q = None
        self.saved_count = 0
        self.Al1JointCommand = None
        self.sensor_qos = None

    def snapshot(self):
        with self.lock:
            return dict(
                mode=self.mode if self.mode != "pending" else "idle",
                ready=bool(self.ready and self.mode == "idle"),
                can_goto=bool(self.can_goto and self.mode == "idle"),
                ready_text=self.ready_text,
                message=self.message,
                publishing=bool(self.publishing),
                signs=fc.as_list(self.signs),
                signs_locked=bool(self.signs_locked),
                joints=self.view,
                force=self.force,
                records=[public_record(item) for item in self.records],
                pose=fc.as_list(self.q_des),
            )

    def request_hold(self):
        with self.lock:
            if self.mode != "idle" or self.publishing:
                return False, "已经在保持或探测，没有重复发令。"
            if not self.ready:
                return False, self.ready_text
            self.mode = "pending"
        self.requests.put("hold")
        return True, "正在检查。通过之前不会发令。"

    def request_goto(self):
        with self.lock:
            if self.mode != "idle" or self.publishing:
                return False, "已经在发令，没有重复移动。"
            if not self.can_goto:
                return False, self.ready_text or "现在不能前往构型。"
            self.mode = "pending"
        self.requests.put("goto")
        return True, "正在检查。通过之前不会移动。"

    def request_probe(self, signs):
        parsed = np.ones(N)
        if signs is not None:
            if len(signs) != N:
                return False, "需要六个符号。"
            for joint, value in enumerate(signs):
                if float(value) not in (1.0, -1.0):
                    return False, "符号只能是 +1 或 -1。"
                parsed[joint] = float(value)
        with self.lock:
            if self.mode != "hold" or not self.publishing:
                return False, "先开始保持，探测才会加力矩。"
            self.pending_signs = parsed.copy()
        self.requests.put("probe")
        return True, "开始探测。六个符号已经锁定。"

    def request_stop(self):
        with self.lock:
            if self.mode == "idle" and not self.publishing:
                return False, "现在没有在发令。"
        self.requests.put("stop")
        return True, "正在停止。附加力矩会先清零。"

    def ros_loop(self):
        import rclpy
        from a_l1_msgs.msg import Al1JointCommand
        from rclpy.node import Node
        from rclpy.qos import (
            DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data)
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String

        self.Al1JointCommand = Al1JointCommand
        self.sensor_qos = qos_profile_sensor_data
        node = Node("full_compensation_v8_page")
        self.node = node

        def on_bridge(message):
            self._state["bridge"] = message.data

        def on_joint(message):
            index = joint_index(message)
            if index is None:
                return
            if any(slot >= len(message.position) or slot >= len(message.effort) for slot in index):
                return
            position = np.array([message.position[slot] for slot in index], float)
            effort = np.array([message.effort[slot] for slot in index], float)
            if not np.all(np.isfinite(position)) or not np.all(np.isfinite(effort)):
                return
            velocity = np.zeros(N)
            if len(message.velocity) > max(index):
                velocity = np.array([
                    message.velocity[slot] if slot < len(message.velocity) else 0.0
                    for slot in index], float)
            self._state["q"] = position
            self._state["v"] = velocity
            self._state["tau"] = effort
            self._state["last_rx"] = time.monotonic()

        state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(JointState, "/joint_states", on_joint, qos_profile_sensor_data)
        node.create_subscription(String, "/a_l1_real_robot/state", on_bridge, state_qos)
        try:
            while not self.stop_thread.is_set():
                spinning = self.mode in ("hold", "probe", "pending", "move")
                rclpy.spin_once(node, timeout_sec=0.002 if spinning else 0.05)
                self._drain()
                now = time.monotonic()
                if self.publishing and now >= self.next_publish:
                    self.next_publish = now + 1.0 / PUBLISH_RATE
                    try:
                        self._control(now)
                    except Exception as error:
                        self._stop(f"{error}")
                        traceback.print_exc()
                if now >= self.next_trace:
                    self.next_trace = now + 0.1
                    try:
                        self._sample_trace(now)
                    except Exception:
                        traceback.print_exc()
                if now >= self.next_watch:
                    self.next_watch = now + 0.2
                    self._refresh_ready()
        finally:
            if self.publishing:
                self._stop("页面关闭，已停止发令。桥保持原来的状态。")
            node.destroy_node()
            self.node = None

    def _drain(self):
        while True:
            try:
                item = self.requests.get_nowait()
            except queue.Empty:
                return
            try:
                if item == "hold":
                    self._begin_hold()
                elif item == "goto":
                    self._begin_goto()
                elif item == "probe":
                    self._begin_probe()
                elif item == "stop":
                    self._stop("已停止发令。附加力矩已清零，桥保持原来的状态。")
            except Exception as error:
                self._stop(str(error))
                traceback.print_exc()

    def _measured(self):
        state = self._state
        fresh = bool(state["last_rx"] and time.monotonic() - state["last_rx"] <= FEEDBACK_TIMEOUT)
        return state["q"], state["v"], state["tau"], state["bridge"], fresh

    def _publisher_count(self):
        if self.node is None:
            return None
        return len(self.node.get_publishers_info_by_topic(COMMAND_TOPIC))

    def _refresh_ready(self):
        q, _, _, bridge, fresh = self._measured()
        others = None
        if self.publisher is None:
            others = self._publisher_count()
        parts = []
        ready = True
        can_move = False
        if not fresh or q is None:
            ready = False
            parts.append("还没有关节状态")
        else:
            if bridge != "ARMED":
                ready = False
                parts.append(f"桥是{bridge or '没有状态'}，本页面不会自行使能")
            if others not in (None, 0):
                ready = False
                parts.append(f"已有 {others} 个关节命令发布者")
            if float(q[JOINT5]) > JOINT5_HI:
                ready = False
                parts.append("关节 5 高于 +0.10 rad")
            gap = float(np.max(np.abs(np.asarray(q, float) - self.q_des)))
            if gap > DISP_ABORT:
                ready = False
                parts.append(f"姿态离保持点 {gap:.3f} rad，超过 1")
            can_move = bridge == "ARMED" and others in (None, 0) and float(q[JOINT5]) <= JOINT5_HI
            if can_move and self.mode == "idle" and gap > DISP_ABORT:
                parts.append("可以到达构型")
        if ready and self.mode == "idle":
            parts.append("可以开始保持")
        elif self.mode == "pending":
            parts.append("正在检查，通过之前不会发令")
        elif self.mode == "move":
            parts.append("正在前往预设构型")
        elif self.mode == "hold":
            parts.append("正在保持，附加力矩为 0")
        elif self.mode == "probe":
            parts.append("正在探测")
        with self.lock:
            self.bridge = bridge
            self.fresh = fresh
            self.ready = bool(ready and self.mode == "idle")
            self.can_goto = bool(can_move and self.mode == "idle")
            self.ready_text = "；".join(parts) if parts else "正在读取机械臂状态…"

    def _begin_hold(self):
        with self.lock:
            if self.mode not in ("idle", "pending"):
                return
        q, _, _, bridge, fresh = self._measured()
        try:
            if not fresh or q is None:
                raise RuntimeError("还没有关节状态，没有发令。")
            preflight(bridge, self._publisher_count() or 0, q, self.q_des)
        except Exception as error:
            with self.lock:
                self.mode = "idle"
                self.publishing = False
                self.message = str(error)
            return
        publisher = self.node.create_publisher(
            self.Al1JointCommand, COMMAND_TOPIC, self.sensor_qos)
        import rclpy
        count = self._publisher_count()
        deadline = time.monotonic() + 0.4
        while count == 0 and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            count = self._publisher_count()
        if count != 1:
            self.node.destroy_publisher(publisher)
            with self.lock:
                self.mode = "idle"
                self.publishing = False
                self.message = "关节命令发布者不唯一，没有继续发令。"
            return
        with self.lock:
            self.publisher = publisher
            self.publishing = True
            self.mode = "hold"
            self.probe = None
            self.message = "正在保持。速度指令为 0，前馈只有重力。"
            self.next_publish = time.monotonic()

    def _begin_goto(self):
        with self.lock:
            if self.mode not in ("idle", "pending"):
                return
        q, _, _, bridge, fresh = self._measured()
        try:
            if not fresh or q is None:
                raise RuntimeError("还没有关节状态，没有移动。")
            if bridge != "ARMED":
                raise RuntimeError(f"桥现在是{bridge or '没有状态'}。本程序不会自行使能。")
            if int(self._publisher_count() or 0) != 0:
                raise RuntimeError("已经有别的程序在发布关节命令，这次没有移动。")
            if float(q[JOINT5]) > JOINT5_HI or float(self.q_des[JOINT5]) > JOINT5_HI:
                raise RuntimeError("关节 5 高于 +0.10 rad，不能前往构型。")
        except Exception as error:
            with self.lock:
                self.mode = "idle"
                self.publishing = False
                self.message = str(error)
            return
        if self._open_publisher() is None:
            return
        origin = np.asarray(q, float).copy()
        duration = move_duration(origin, self.q_des)
        with self.lock:
            self.move_origin = origin
            self.move_t0 = time.monotonic()
            self.move_duration = duration
            self.mode = "move"
            self.probe = None
            self.message = f"正在前往预设构型，约 {duration:.0f} 秒。"

    def _open_publisher(self):
        publisher = self.node.create_publisher(
            self.Al1JointCommand, COMMAND_TOPIC, self.sensor_qos)
        import rclpy
        count = self._publisher_count()
        deadline = time.monotonic() + 0.4
        while count == 0 and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            count = self._publisher_count()
        if count != 1:
            self.node.destroy_publisher(publisher)
            with self.lock:
                self.mode = "idle"
                self.publishing = False
                self.message = "关节命令发布者不唯一，没有继续发令。"
            return None
        with self.lock:
            self.publisher = publisher
            self.publishing = True
            self.next_publish = time.monotonic()
        return publisher

    def _begin_probe(self):
        with self.lock:
            if self.mode != "hold" or not self.publishing:
                self.message = "先开始保持，探测才会加力矩。"
                return
            signs = np.asarray(getattr(self, "pending_signs", np.ones(N)), float).copy()
            self.signs = signs
            self.signs_locked = True
            self.probe = ActiveFriction(self.fs, self.fd, self.q_des, signs)
            self.records = []
            self.saved_count = 0
            self.mode = "probe"
            self.message = "关节 1、2、3 同时加力，直到出现慢滑。关节 4、5、6 这次不加。"

    def _publish(self, q_des, tau_ff):
        message = command_message(q_des, tau_ff)
        outgoing = self.Al1JointCommand()
        outgoing.header.stamp = self.node.get_clock().now().to_msg()
        outgoing.q_des = message["q_des"]
        outgoing.dq_des = message["dq_des"]
        outgoing.kp = message["kp"]
        outgoing.kd = message["kd"]
        outgoing.tau_ff = message["tau_ff"]
        self.publisher.publish(outgoing)

    def _publish_motion(self, q_des, dq_des, tau_ff):
        q_cmd = np.minimum(np.maximum(np.asarray(q_des, float), LOWER + 0.02), UPPER - 0.02)
        dq_cmd = np.asarray(dq_des, float).copy()
        if float(q_cmd[JOINT5]) > JOINT5_HI + 1e-12:
            raise RuntimeError("关节 5 的指令超过 +0.10 rad")
        outgoing = self.Al1JointCommand()
        outgoing.header.stamp = self.node.get_clock().now().to_msg()
        outgoing.q_des = [float(value) for value in q_cmd]
        outgoing.dq_des = [float(value) for value in dq_cmd]
        outgoing.kp = [float(value) for value in KP]
        outgoing.kd = [float(value) for value in KD]
        torque = np.clip(np.asarray(tau_ff, float), -fc.RATED, fc.RATED)
        outgoing.tau_ff = [float(value) for value in torque]
        self.publisher.publish(outgoing)
        self.track_q = q_cmd.copy()

    def _drop_publisher(self):
        publisher = self.publisher
        self.publisher = None
        self.publishing = False
        if publisher is not None and self.node is not None:
            self.node.destroy_publisher(publisher)

    def _stop(self, text):
        q, _, _, _, fresh = self._measured()
        if self.probe is not None:
            self.probe.tau_add[:] = 0.0
            self.probe.applied[:] = 0.0
        if self.publisher is not None:
            target = self.q_des
            if fresh and q is not None and float(np.max(np.abs(q - self.q_des))) > DISP_ABORT:
                target = q
            gravity_q = q if fresh and q is not None else target
            gravity = np.clip(
                self.arm.rnea(gravity_q, np.zeros(N), np.zeros(N)), -fc.RATED, fc.RATED)
            self._publish(target, gravity)
        self._drop_publisher()
        with self.lock:
            self.mode = "idle"
            self.signs_locked = False
            self.track_q = None
            self.message = text
        self._save()

    def _control(self, now):
        q, v, tau, bridge, fresh = self._measured()
        if not fresh or q is None or v is None or tau is None:
            if self.mode == "move":
                self._stop("关节反馈中断，已停在当前姿态。")
            return
        if bridge != "ARMED":
            self._stop(f"桥变成{bridge or '没有状态'}，已停止发令。")
            return
        if now >= self.next_guard:
            self.next_guard = now + 0.2
            if self._publisher_count() != 1:
                self._stop("出现了别的关节命令发布者，已停止发令。")
                return
        gravity = np.clip(self.arm.rnea(q, np.zeros(N), np.zeros(N)), -fc.RATED, fc.RATED)
        if self.mode == "move":
            self._move_tick(now, q, v, gravity)
            return
        if self.mode == "probe" and self.probe is not None and not self.probe.stopped:
            message = self.probe.step(now, q, v, tau, gravity)
            self._publish(np.asarray(message["q_des"], float), np.asarray(message["tau_ff"], float))
            self._take_records()
            if self.probe.abort_reason:
                self._stop(self.probe.abort_reason)
            elif self.probe.stopped:
                with self.lock:
                    self.mode = "hold"
                    self.message = "关节 1、2、3 都已结束，仍在保持，附加力矩为 0。"
                self._save()
            return
        if float(np.max(np.abs(q - self.q_des))) > DISP_ABORT:
            self._stop("离开保持点超过 1 rad，已停止发令。")
            return
        self._publish(self.q_des, gravity)

    def _move_tick(self, now, q, v, gravity):
        elapsed = now - self.move_t0
        position, velocity = trajectory_at(self.move_origin, self.q_des, elapsed, self.move_duration)
        if float(position[JOINT5]) > JOINT5_HI + 1e-9:
            self._stop("关节 5 的指令超过 +0.10 rad，已停在当前姿态。")
            return
        error = np.abs(np.asarray(q, float) - position)
        if float(np.max(error)) > ERR_ABORT:
            joint = int(np.argmax(error)) + 1
            self._stop(f"关节 {joint} 跟踪误差 {float(np.max(error)):.3f} rad，已停在当前姿态。")
            return
        if float(np.max(np.abs(v))) > SPEED_ABORT:
            self._stop(f"关节速度 {float(np.max(np.abs(v))):.2f} rad/s，已停在当前姿态。")
            return
        self._publish_motion(position, velocity, gravity)
        if elapsed >= self.move_duration:
            with self.lock:
                self.mode = "hold"
                self.track_q = None
                self.message = "已到达预设构型，正在保持。速度指令为 0，附加力矩为 0。"
            return
        remaining = max(0.0, self.move_duration - elapsed)
        with self.lock:
            self.message = f"正在前往预设构型，约 {remaining:.0f} 秒。"

    def _take_records(self):
        if self.probe is None or len(self.probe.records) == len(self.records):
            return
        fresh = self.probe.records[len(self.records):]
        attach_forces(self.arm, list(self.records) + list(fresh))
        with self.lock:
            self.records.extend(fresh)

    def _sample_trace(self, now):
        q, v, tau, _, fresh = self._measured()
        gravity = None
        tau_pd = np.zeros(N)
        tau_add = np.zeros(N)
        if fresh and q is not None and tau is not None:
            gravity = np.clip(self.arm.rnea(q, np.zeros(N), np.zeros(N)), -fc.RATED, fc.RATED)
            tau_pd = pd_torque(
                q, v if v is not None else np.zeros(N),
                self.track_q if self.mode == "move" and self.track_q is not None else self.q_des)
        if self.probe is not None and self.mode == "probe":
            tau_add = np.asarray(self.probe.tau_add, float)
        if fresh and v is not None:
            speed = np.asarray(v, float)
            for joint in range(N):
                self.traces[joint].append(dict(add=float(tau_add[joint]), v=float(speed[joint])))
        if now >= self.next_force:
            self.next_force = now + 1.0
            self._update_force(q if fresh else None, tau if fresh else None, gravity)
        view = []
        for joint in range(N):
            view.append(dict(
                joint=joint + 1,
                state=self._joint_state(joint),
                v=None if not fresh or v is None else float(v[joint]),
                tau_pd=None if not fresh else float(tau_pd[joint]),
                tau_add=float(tau_add[joint]),
                fs=float(self.fs[joint]),
                fd=float(self.fd[joint]),
                trace=list(self.traces[joint]),
            ))
        with self.lock:
            self.view = view

    def _joint_state(self, joint):
        if self.mode == "move":
            return "前往"
        probe = self.probe
        if probe is not None and probe.reason[joint] == "skip":
            return "不考虑"
        if self.mode == "probe" and probe is not None and probe.active[joint]:
            return "加力"
        if probe is not None and probe.reason[joint]:
            return REASON_TEXT.get(probe.reason[joint], probe.reason[joint])
        for record in reversed(self.records):
            if int(record["joint"]) - 1 == joint:
                reason = record.get("reason") or ""
                return REASON_TEXT.get(reason, reason or "等待")
        if self.mode == "hold":
            return "保持"
        if self.mode == "probe":
            return "加力"
        return "未开始"

    def _update_force(self, q, tau, gravity):
        exact = next((record for record in reversed(self.records) if record.get("exact") and record.get("force")), None)
        latest = self.records[-1] if self.records else None
        if exact is not None:
            force = exact["force"]
            span_s = float(force.get("span_s", 0.0))
            view = dict(
                kind="exact",
                exact=True,
                note=f"关节 1、2、3 在 {span_s:.2f} s 内跨过静摩擦，按峰值力矩减去静摩擦，关节 4、5、6 按 0",
                fx=float(force["fx"][0]),
                fy=float(force["fy"][0]),
                fz=float(force["fz"][0]),
            )
        elif latest and latest.get("valid") and latest.get("force"):
            force = latest["force"]
            view = dict(
                kind="creep",
                exact=False,
                note=f"关节 {latest['joint']} 按峰值力矩减去静摩擦，其余仍是区间",
                fx=force["fx"],
                fy=force["fy"],
                fz=force["fz"],
            )
        elif q is not None and tau is not None and gravity is not None:
            force = force_set(
                self.arm, q, np.asarray(gravity, float) - np.asarray(tau, float), self.fs,
                include_vertices=False)
            view = dict(
                kind="interval",
                note="当前按 ±fs 给出的末端力区间",
                fx=force["fx"],
                fy=force["fy"],
                fz=force["fz"],
            )
        else:
            force = force_set(self.arm, self.q_des, np.zeros(N), self.fs, include_vertices=False)
            view = dict(
                kind="interval",
                note="还没有关节状态。这是保持点上残差为 0 的 ±fs 区间",
                fx=force["fx"],
                fy=force["fy"],
                fz=force["fz"],
            )
        with self.lock:
            self.force = view

    def _save(self):
        if not self.records or len(self.records) == self.saved_count:
            return
        payload = dict(
            name="全补偿V8",
            enabled=False,
            commands_sent=True,
            armed_by_script=False,
            probe_sign=fc.as_list(self.signs),
            abort_reason=None if self.probe is None else self.probe.abort_reason,
            joint_reason=[] if self.probe is None else self.probe.reason,
            records=self.records,
            note="有效跨越用峰值力矩减去静摩擦。关节 1、2、3 在 1 秒内跨过时合成一个力，关节 4、5、6 摩擦按 0。",
        )
        CREEP_PATH.parent.mkdir(parents=True, exist_ok=True)
        CREEP_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        self.saved_count = len(self.records)


class Handler(BaseHTTPRequestHandler):
    app = None

    def log_message(self, fmt, *args):
        return

    def _send(self, code, body, content_type):
        payload = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path.startswith("/status"):
            self._send(200, json.dumps(self.app.snapshot()), "application/json")
        else:
            self._send(200, PAGE, "text/html; charset=utf-8")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b""
        path = self.path.split("?", 1)[0]
        try:
            body = json.loads(raw.decode() or "{}")
        except json.JSONDecodeError:
            self._send(400, json.dumps(dict(ok=False, message="请求不是 JSON")), "application/json")
            return
        if path == "/goto":
            ok, message = self.app.request_goto()
        elif path == "/hold/start":
            ok, message = self.app.request_hold()
        elif path == "/probe/start":
            ok, message = self.app.request_probe(body.get("sign"))
        elif path == "/stop":
            ok, message = self.app.request_stop()
        else:
            self._send(404, json.dumps(dict(ok=False, message="未知地址")), "application/json")
            return
        self._send(200 if ok else 409, json.dumps(dict(ok=ok, message=message)), "application/json")


class ReuseServer(ThreadingHTTPServer):
    allow_reuse_address = True


def serve_page():
    import rclpy
    fs, fd = load_friction()
    print(f"open http://{HOST}:{PORT}", flush=True)
    print("页面打开后不发令。到达构型、开始保持和开始探测都要按下对应按钮才会发布关节命令。", flush=True)
    server = ReuseServer((HOST, PORT), Handler)
    rclpy.init()
    app = PageApp(fs, fd)
    Handler.app = app
    thread = threading.Thread(target=app.ros_loop, name="v8-page", daemon=True)
    thread.start()
    try:
        server.serve_forever()
    finally:
        app.stop_thread.set()
        thread.join(timeout=2.0)
        server.server_close()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="全补偿 V8。不带参数只做自检。")
    parser.add_argument("--page", action="store_true", help="打开 127.0.0.1:8771，按下按钮之前不发令")
    parser.add_argument("--run", action="store_true", help="无页面，直接保持并探测")
    args = parser.parse_args()
    if args.page:
        serve_page()
    elif args.run:
        run_live()
    else:
        self_check()


if __name__ == "__main__":
    main()
