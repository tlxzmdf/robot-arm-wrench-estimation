#!/usr/bin/env python3
"""Calibrate A-L1 static and kinetic joint friction.

Adapted from nx_plan-control Arm_ParamTest (torque_ladder.py --breakaway,
sweep.py, tap_motion.py). This arm is commanded with a_l1_msgs/Al1JointCommand
on /a_l1/joint_command. Joint states are already in the URDF frame, so gravity
is Pinocchio's computeGeneralizedGravity on a_l1_sim.urdf with no extra zero
offset. Wrist kp is 2.5 because that is this bridge's maximum.

Static friction fs is the breakaway torque. A position hold
    tau = kp*(q_hold - q) - kd*v + g(q) + c
ramps c until the joint moves 2 mrad. Both directions are averaged so a gravity
or load bias cancels:
    fs = [(tau - g)+ - (tau - g)-] / 2

Kinetic friction is the Coulomb term of a slow single-joint sweep. At the same
angle the outbound and return torques differ only by friction:
    tau_f(|v|) = [tau(+v) - tau(-v)] / 2
    tau_f = Fc + Fv*|v|
fd is Fc fitted on speed bins at or above 0.07 rad/s.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pinocchio as pin
import rclpy
from a_l1_msgs.msg import Al1JointCommand
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool

N = 6
NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
# Position and damping gains sent on the wire. Wrists cannot exceed the bridge clamp.
HOLD_P = np.array([30.0, 30.0, 30.0, 2.5, 2.5, 2.5])
HOLD_D = np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])
LOWER = np.array([-4.0, -3.14, -1.65, -4.0, -2.0, -4.0])
UPPER = np.array([4.0, 1.60, 1.57, 4.0, 2.0, 4.0])
RATED = np.array([9.0, 9.0, 9.0, 1.6, 1.6, 1.6])
LIMIT_MARGIN = 0.15
TORQUE_BUDGET = 0.65
BREAK_INCR = np.array([0.02, 0.02, 0.02, 0.005, 0.005, 0.005])
BREAK_MAX = np.array([2.5, 2.5, 2.5, 0.4, 0.4, 0.4])
BREAK_STEP_T = 0.4
BREAK_MOVED = 2.0e-3
DISPLACEMENT_ABORT = 0.15
SETTLE_SPAN = 1.5e-3
SETTLE_WIN = 0.6
PUBLISH_RATE = 100.0
SWEEP_RANGE = 0.4
SWEEP_DURATIONS = (7.5, 3.75, 1.875)
T_MOVE = 5.0
DWELL = 1.0
ERR_ABORT = 0.20
SPEED_ABORT = 2.0
GOTO_SPEED = 0.30
# Pose used for the measurement. Gravity there is a few percent of rated torque.
CALIBRATION_POSE = np.array([
    0.01201629638671875, 0.5693902969360352, -0.7696266174316406,
    1.5322430888798554, 0.8665317197634151, -0.0027619361877441405])
# Joint 5 is against its positive stop near 0. The test stroke stays at or
# below JOINT5_HI and runs about 90 degrees toward negative.
JOINT5 = 4
JOINT5_HI = -0.10
JOINT5_TRAVEL = np.deg2rad(90.0)
V_MOVE = 0.02
Q_BIN = 0.02
V_EDGES = np.array([0.02, 0.04, 0.07, 0.10, 0.15, 0.20, 0.30, 0.45])
N_MIN = 5
KINETIC_SPEED = 0.07


def quintic(u):
    u = min(max(float(u), 0.0), 1.0)
    s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
    ds = 30 * u * u * (1.0 - u) ** 2
    return s, ds


class Gravity:
    def __init__(self):
        urdf = Path(get_package_share_directory("a_l1_description")) / "urdf" / "a_l1_sim.urdf"
        self.model = pin.buildModelFromUrdf(str(urdf))
        self.data = self.model.createData()
        if self.model.nq != N:
            raise RuntimeError(f"URDF has {self.model.nq} joints, expected {N}")

    def __call__(self, q):
        torque = pin.computeGeneralizedGravity(self.model, self.data, np.asarray(q, float))
        return np.clip(np.asarray(torque, float).reshape(N), -RATED, RATED)


class FrictionIdent(Node):
    def __init__(self):
        super().__init__("friction_ident")
        self.gravity = Gravity()
        self.q = None
        self.v = None
        self.tau = None
        self.state = ""
        self.motion_enabled = False
        state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.pub = self.create_publisher(
            Al1JointCommand, "/a_l1/joint_command", qos_profile_sensor_data)
        self.create_subscription(JointState, "/joint_states", self._on_state, qos_profile_sensor_data)
        self.create_subscription(String, "/a_l1_real_robot/state", self._on_arm, state_qos)
        self.arm_cli = self.create_client(SetBool, "/a_l1_real_robot/set_armed")

    def _on_arm(self, message):
        self.state = message.data

    def _on_state(self, message):
        if len(message.position) < N or len(message.velocity) < N or len(message.effort) < N:
            return
        if message.name and all(name in message.name for name in NAMES):
            index = [message.name.index(name) for name in NAMES]
        else:
            index = list(range(N))
        self.q = np.array([message.position[i] for i in index], float)
        self.v = np.array([message.velocity[i] for i in index], float)
        self.tau = np.array([message.effort[i] for i in index], float)

    def wait_state(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self.q is None:
            rclpy.spin_once(self, timeout_sec=0.05)
        return self.q is not None and np.all(np.isfinite(self.q))

    def send(self, position, velocity, feedforward):
        if self.q is None:
            return
        message = Al1JointCommand()
        message.header.stamp = self.get_clock().now().to_msg()
        message.q_des = [float(v) for v in position]
        message.dq_des = [float(v) for v in velocity]
        message.kp = [float(v) for v in HOLD_P]
        message.kd = [float(v) for v in HOLD_D]
        message.tau_ff = [float(v) for v in feedforward]
        self.pub.publish(message)

    def guard_fault(self):
        if self.state == "FAULT":
            return "bridge state became FAULT"
        if self.motion_enabled and self.state in ("DISARMED", "DISARMING"):
            return f"bridge state became {self.state}"
        return None

    def arm(self):
        publishers = self.get_publishers_info_by_topic("/a_l1/joint_command")
        if len(publishers) > 1:
            raise RuntimeError("another /a_l1/joint_command publisher is already running")
        if not self.arm_cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("/a_l1_real_robot/set_armed is not available")
        self._spin_send(0.4, lambda: self.send(self.q, np.zeros(N), self.gravity(self.q)))
        if self.state != "ARMED":
            if self.state == "FAULT":
                raise RuntimeError("bridge is FAULT; disarm it before arming again")
            request = SetBool.Request()
            request.data = True
            future = self.arm_cli.call_async(request)
            deadline = time.monotonic() + 3.0
            while not future.done() and time.monotonic() < deadline:
                self.send(self.q, np.zeros(N), self.gravity(self.q))
                rclpy.spin_once(self, timeout_sec=0.01)
            if not future.done() or future.result() is None or not future.result().success:
                detail = future.result().message if future.done() and future.result() else "no response"
                raise RuntimeError(f"arming was refused: {detail}")
        deadline = time.monotonic() + 5.0
        while self.state != "ARMED" and time.monotonic() < deadline:
            self.send(self.q, np.zeros(N), self.gravity(self.q))
            rclpy.spin_once(self, timeout_sec=0.01)
        if self.state != "ARMED":
            raise RuntimeError(f"bridge stayed {self.state or 'silent'} after the arm request")
        self.motion_enabled = True
        self.get_logger().info("bridge is ARMED")

    def _spin_send(self, seconds, send):
        deadline = time.monotonic() + seconds
        next_publish = 0.0
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_publish:
                send()
                next_publish = now + 1.0 / PUBLISH_RATE
            rclpy.spin_once(self, timeout_sec=0.002)
            fault = self.guard_fault()
            if fault:
                raise RuntimeError(fault)

    def hold(self, position, seconds):
        self._spin_send(seconds, lambda: self.send(position, np.zeros(N), self.gravity(self.q)))

    def track(self, start, goal, duration, record=None):
        t0 = time.monotonic()
        next_publish = t0
        while True:
            now = time.monotonic()
            u = (now - t0) / duration
            s, ds = quintic(min(u, 1.0))
            position = start + s * (goal - start)
            velocity = ds * (goal - start) / duration
            if now >= next_publish:
                self.send(position, velocity, self.gravity(position))
                next_publish += 1.0 / PUBLISH_RATE
                if self.q is not None:
                    error = np.abs(self.q - position)
                    if error.max() > ERR_ABORT:
                        joint = int(error.argmax()) + 1
                        raise RuntimeError(
                            f"joint {joint} tracking error {error.max():.3f} rad")
                    if self.v is not None and np.abs(self.v).max() > SPEED_ABORT:
                        joint = int(np.abs(self.v).argmax()) + 1
                        raise RuntimeError(
                            f"joint {joint} speed {np.abs(self.v).max():.2f} rad/s")
                    if record is not None and 0.02 < u < 0.98 and self.tau is not None:
                        record.append((now, self.q.copy(), self.v.copy(), self.tau.copy(), np.sign(velocity)))
            if u >= 1.0:
                return
            rclpy.spin_once(self, timeout_sec=0.001)
            fault = self.guard_fault()
            if fault:
                raise RuntimeError(fault)

    def move_to(self, goal):
        start = self.q.copy()
        distance = float(np.max(np.abs(goal - start)))
        duration = max(T_MOVE, 1.875 * distance / GOTO_SPEED)
        self.get_logger().info(
            f"moving to the calibration pose in {duration:.1f} s, peak {distance:.3f} rad")
        self.track(start, goal, duration)
        self.hold(goal, DWELL)
        self.get_logger().info(
            "arrived, error rad " + np.array2string(self.q - goal, precision=4))

    def check_pose(self, q):
        margin = np.minimum(q - LOWER, UPPER - q)
        ratio = np.abs(self.gravity(q)) / RATED
        print("pose rad", np.round(q, 4).tolist())
        print("limit margin rad", np.round(margin, 3).tolist(), f"(need >= {LIMIT_MARGIN})")
        print("gravity / rated", np.round(ratio, 3).tolist(), f"(need <= {TORQUE_BUDGET})")
        bad = [i + 1 for i in range(N) if margin[i] < LIMIT_MARGIN or ratio[i] > TORQUE_BUDGET]
        return bad

    def settle_level(self, posture, extra, seconds):
        t0 = time.monotonic()
        window = []
        rows = []
        next_publish = t0
        settled_at = None
        while True:
            now = time.monotonic()
            if now >= next_publish:
                self.send(posture, np.zeros(N), self.gravity(self.q) + extra)
                next_publish += 1.0 / PUBLISH_RATE
            rclpy.spin_once(self, timeout_sec=0.002)
            fault = self.guard_fault()
            if fault:
                return None, fault
            if self.q is None:
                continue
            displacement = np.abs(self.q - posture)
            if displacement.max() > DISPLACEMENT_ABORT:
                joint = int(displacement.argmax()) + 1
                return None, f"joint {joint} moved {displacement.max():.3f} rad"
            window.append((now, self.q.copy()))
            window = [(t, value) for t, value in window if now - t <= SETTLE_WIN]
            if settled_at is None:
                if (len(window) >= 20 and now - t0 > SETTLE_WIN and
                        np.max(np.ptp(np.array([value for _, value in window]), axis=0)) <= SETTLE_SPAN):
                    settled_at = now
            else:
                rows.append((self.q.copy(), None if self.tau is None else self.tau.copy()))
                if now - settled_at >= seconds:
                    break
            if now - t0 > 25.0:
                return None, "did not settle within 25 s"
        position = np.array([row[0] for row in rows])
        torque = np.array([row[1] if row[1] is not None else np.zeros(N) for row in rows])
        return dict(q=position.mean(axis=0), tau=torque.mean(axis=0)), None

    def ramp_once(self, joint, sign, posture):
        extra = np.zeros(N)
        base, why = self.settle_level(posture, extra, 0.5)
        if why or base is None:
            return dict(sign=sign, ok=False, abort=True, reason=why or "no baseline")
        q0 = float(base["q"][joint])
        previous = None
        step = 0
        while True:
            step += 1
            torque = sign * step * BREAK_INCR[joint]
            if abs(torque) > BREAK_MAX[joint] + 1e-9:
                self.settle_level(posture, np.zeros(N), 0.5)
                return dict(sign=sign, ok=False, abort=False, reason=f"no motion up to {BREAK_MAX[joint]:.3f} Nm")
            extra = np.zeros(N)
            extra[joint] = torque
            t0 = time.monotonic()
            next_publish = t0
            positions, torques = [], []
            while time.monotonic() - t0 < BREAK_STEP_T:
                now = time.monotonic()
                if now >= next_publish:
                    self.send(posture, np.zeros(N), self.gravity(self.q) + extra)
                    next_publish += 1.0 / PUBLISH_RATE
                rclpy.spin_once(self, timeout_sec=0.002)
                fault = self.guard_fault()
                if fault:
                    self.settle_level(posture, np.zeros(N), 0.5)
                    return dict(sign=sign, ok=False, abort=True, reason=fault)
                if self.q is None:
                    continue
                if np.max(np.abs(self.q - posture)) > DISPLACEMENT_ABORT:
                    self.settle_level(posture, np.zeros(N), 0.5)
                    return dict(sign=sign, ok=False, abort=True,
                                reason=f"displacement abort {np.max(np.abs(self.q - posture)):.3f} rad")
                if abs(self.q[joint] - q0) > BREAK_MOVED:
                    moved = float(self.q[joint] - q0)
                    self.settle_level(posture, np.zeros(N), 0.5)
                    if previous is None:
                        return dict(sign=sign, ok=False, abort=False,
                                    reason=f"moved on the first step {torque:+.3f} Nm")
                    return dict(
                        sign=sign, ok=True, c_break=float(torque), c_prev=previous["c"],
                        dq=moved, f_fb=previous["tau"] - previous["g"],
                        f_cmd=previous["c"] + HOLD_P[joint] * (posture[joint] - previous["q"]))
                if now - t0 >= BREAK_STEP_T / 2 and self.tau is not None:
                    positions.append(self.q.copy())
                    torques.append(float(self.tau[joint]))
            if positions:
                mean_q = np.mean(positions, axis=0)
                previous = dict(
                    c=float(torque), q=float(mean_q[joint]), tau=float(np.mean(torques)),
                    g=float(self.gravity(mean_q)[joint]))

    def breakaway(self, joint, posture, repeats):
        ramps = []
        for repeat in range(repeats):
            for sign in (+1, -1):
                self.get_logger().info(
                    f"static joint {joint + 1} {'+' if sign > 0 else '-'} #{repeat + 1}")
                result = self.ramp_once(joint, sign, posture)
                result["repeat"] = repeat + 1
                ramps.append(result)
                if result["ok"]:
                    self.get_logger().info(
                        f"  broke at {result['c_break']:+.3f} Nm, "
                        f"last stuck tau-g {result['f_fb']:+.4f} Nm")
                else:
                    self.get_logger().warn(f"  {result['reason']}")
                    if result["abort"]:
                        return dict(joint=joint + 1, ok=False, reason=result["reason"], ramps=ramps)
        positive = np.array([item["f_fb"] for item in ramps if item["ok"] and item["sign"] > 0])
        negative = np.array([item["f_fb"] for item in ramps if item["ok"] and item["sign"] < 0])
        if len(positive) == 0 or len(negative) == 0:
            return dict(joint=joint + 1, ok=False, ramps=ramps,
                        reason=f"broke away {len(positive)} times + and {len(negative)} times -")
        fs = float((positive.mean() - negative.mean()) / 2.0)
        return dict(
            joint=joint + 1, ok=True, fs=fs,
            half_sum=float((positive.mean() + negative.mean()) / 2.0),
            pos_mean=float(positive.mean()), pos_std=float(positive.std()),
            neg_mean=float(negative.mean()), neg_std=float(negative.std()),
            deadband_rad=fs / HOLD_P[joint], resolution_nm=float(BREAK_INCR[joint]),
            ramps=ramps)

    def cruise(self, posture, joint, start_q, end_q, speed):
        direction = 1.0 if end_q >= start_q else -1.0
        distance = abs(end_q - start_q)
        duration = max(distance / speed, 0.2)
        t0 = time.monotonic()
        next_publish = t0
        rows = []
        while True:
            now = time.monotonic()
            elapsed = now - t0
            if elapsed >= duration:
                break
            traveled = min(speed * elapsed, distance)
            position = posture.copy()
            velocity = np.zeros(N)
            position[joint] = start_q + direction * traveled
            velocity[joint] = direction * speed
            if now >= next_publish:
                self.send(position, velocity, self.gravity(position))
                next_publish += 1.0 / PUBLISH_RATE
                if (self.q is not None and self.tau is not None and
                        0.12 < elapsed / duration < 0.92):
                    rows.append((now, float(self.q[joint]), float(self.tau[joint])))
                if self.q is not None:
                    error = abs(self.q[joint] - position[joint])
                    if error > ERR_ABORT:
                        raise RuntimeError(
                            f"joint {joint + 1} tracking error {error:.3f} rad")
                    if self.v is not None and abs(self.v[joint]) > SPEED_ABORT:
                        raise RuntimeError(
                            f"joint {joint + 1} speed {abs(self.v[joint]):.2f} rad/s")
            rclpy.spin_once(self, timeout_sec=0.001)
            fault = self.guard_fault()
            if fault:
                raise RuntimeError(fault)
        if len(rows) < 5:
            return []
        times = np.array([row[0] for row in rows])
        measured = np.array([row[1] for row in rows])
        actual = np.gradient(measured, times)
        sliding = np.abs(actual) > 0.5 * speed
        print(
            f"  joint {joint + 1} cruise {start_q:+.3f}->{end_q:+.3f} at {speed:.2f} "
            f"q {measured[0]:+.3f}->{measured[-1]:+.3f} "
            f"sliding {int(sliding.sum())}/{len(rows)} "
            f"|v| p50 {np.percentile(np.abs(actual), 50):.3f}",
            flush=True)
        return [
            (float(rows[i][1]), direction * speed, float(rows[i][2]), direction)
            for i in range(len(rows)) if sliding[i]]

    def sweep_wrist(self, joint, center):
        # Constant-speed strokes. A quintic lets these wrists stick and then jump,
        # so the two directions do not share angle bins at one speed.
        if joint == 3:
            lo, hi = 1.34, 1.66
        else:
            lo, hi = -0.20, 0.14
        if lo < LOWER[joint] + LIMIT_MARGIN or hi > UPPER[joint] - LIMIT_MARGIN:
            raise RuntimeError(
                f"joint {joint + 1} cruise [{lo:.3f}, {hi:.3f}] rad is outside the software limits")
        start = center.copy()
        goal = center.copy()
        goal[joint] = lo
        self.track(start, goal, max(T_MOVE, abs(center[joint] - lo) / 0.15))
        self.hold(goal, 0.4)
        samples = []
        speeds = (0.12, 0.25, 0.40)
        self.get_logger().info(
            f"kinetic joint {joint + 1} cruise [{lo:.3f}, {hi:.3f}] rad")
        for speed in speeds:
            for _ in range(2):
                samples.extend(self.cruise(goal, joint, lo, hi, speed))
                parked = goal.copy()
                parked[joint] = hi
                self.hold(parked, 0.3)
                samples.extend(self.cruise(parked, joint, hi, lo, speed))
                goal = parked.copy()
                goal[joint] = lo
                self.hold(goal, 0.3)
        back = center.copy()
        self.track(goal, back, T_MOVE)
        return samples

    def sweep_joint(self, joint, center):
        if joint in (3, 5):
            return self.sweep_wrist(joint, center)
        durations = SWEEP_DURATIONS
        if joint == JOINT5:
            hi = JOINT5_HI
            lo = JOINT5_HI - JOINT5_TRAVEL
            durations = tuple(1.875 * JOINT5_TRAVEL / speed for speed in (0.1, 0.2, 0.4))
        else:
            lo_limit = LOWER[joint] + LIMIT_MARGIN
            hi_limit = UPPER[joint] - LIMIT_MARGIN
            if hi_limit - lo_limit < SWEEP_RANGE:
                raise RuntimeError(f"joint {joint + 1} has no room for a {SWEEP_RANGE:.2f} rad sweep")
            lo = center[joint] - SWEEP_RANGE / 2.0
            hi = center[joint] + SWEEP_RANGE / 2.0
            if lo < lo_limit:
                lo, hi = lo_limit, lo_limit + SWEEP_RANGE
            if hi > hi_limit:
                hi, lo = hi_limit, hi_limit - SWEEP_RANGE
        if lo < LOWER[joint] + LIMIT_MARGIN or hi > UPPER[joint] - LIMIT_MARGIN:
            raise RuntimeError(
                f"joint {joint + 1} sweep [{lo:.3f}, {hi:.3f}] rad is outside the software limits")
        samples = []
        segments = [(center[joint], lo, T_MOVE, False), (lo, lo, DWELL, False)]
        for duration in durations:
            segments += [
                (lo, hi, duration, True), (hi, hi, DWELL, False),
                (hi, lo, duration, True), (lo, lo, DWELL, False)]
        segments += [(lo, center[joint], T_MOVE, False), (center[joint], center[joint], DWELL, False)]
        self.get_logger().info(
            f"kinetic joint {joint + 1} sweep [{lo:.3f}, {hi:.3f}] rad")
        for start_q, end_q, duration, record in segments:
            start = center.copy()
            goal = center.copy()
            start[joint] = start_q
            goal[joint] = end_q
            bucket = [] if record else None
            self.track(start, goal, duration, bucket)
            if bucket and len(bucket) >= 5:
                times = np.array([row[0] for row in bucket])
                position = np.array([row[1][joint] for row in bucket])
                speed = np.gradient(position, times)
                print(
                    f"  joint {joint + 1} {start_q:+.3f}->{end_q:+.3f} in {duration:.2f}s "
                    f"q {position[0]:+.3f}->{position[-1]:+.3f} "
                    f"|v| p50 {np.percentile(np.abs(speed), 50):.3f} "
                    f"p95 {np.percentile(np.abs(speed), 95):.3f} "
                    f"max {np.max(np.abs(speed)):.3f}",
                    flush=True)
                for row, value in zip(bucket, speed):
                    samples.append((float(row[1][joint]), float(value), float(row[3][joint]), float(row[4][joint])))
        return samples


def fit_kinetic(samples, q_bin=Q_BIN, n_min=N_MIN, min_cells=3):
    if len(samples) < 50:
        return dict(ok=False, reason=f"only {len(samples)} moving samples")
    q = np.array([row[0] for row in samples])
    v = np.array([row[1] for row in samples])
    tau = np.array([row[2] for row in samples])
    command_sign = np.array([row[3] for row in samples])
    moving = (np.abs(v) >= V_MOVE) & (command_sign != 0.0)
    q, v, tau, command_sign = q[moving], v[moving], tau[moving], command_sign[moving]
    centers = 0.5 * (V_EDGES[:-1] + V_EDGES[1:])
    qbin = np.floor(q / q_bin).astype(int)
    vbin = np.digitize(np.abs(v), V_EDGES) - 1
    rows = []
    for index, speed in enumerate(centers):
        values = []
        for bin_id in np.unique(qbin[vbin == index]):
            selected = (qbin == bin_id) & (vbin == index)
            positive = tau[selected & (command_sign > 0.0)]
            negative = tau[selected & (command_sign < 0.0)]
            if len(positive) >= n_min and len(negative) >= n_min:
                values.append((positive.mean() - negative.mean()) / 2.0)
        if len(values) >= min_cells:
            rows.append(dict(speed=float(speed), tau_f=float(np.mean(values)),
                             std=float(np.std(values)), bins=len(values)))
    if len(rows) < 1:
        return dict(ok=False, reason="not enough speed bins", bins=rows)
    plateau = [row for row in rows if row["speed"] >= KINETIC_SPEED]
    chosen = plateau if plateau else rows
    fd = float(np.average(
        [row["tau_f"] for row in chosen], weights=[row["bins"] for row in chosen]))
    fc = fv = residual_rms = None
    if len(rows) >= 2:
        speed = np.array([row["speed"] for row in rows])
        torque = np.array([row["tau_f"] for row in rows])
        weight = np.sqrt([row["bins"] for row in rows])
        design = np.column_stack([np.ones(len(rows)), speed])
        fc, fv = np.linalg.lstsq(design * weight[:, None], torque * weight, rcond=None)[0]
        residual = torque - design @ np.array([fc, fv])
        residual_rms = float(np.sqrt(np.mean(residual ** 2)))
        fc, fv = float(fc), float(fv)
    return dict(
        ok=True, fc=fc, fv=fv, fd=fd,
        residual_rms=residual_rms, bins=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joints", default="1,2,3,4,5,6")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-static", action="store_true")
    parser.add_argument("--skip-kinetic", action="store_true")
    args = parser.parse_args()
    joints = [int(item) - 1 for item in args.joints.split(",")]
    out = Path(args.out) if args.out else Path(
        "/root/first_genration_arm_controllers_plus/data/friction_ident/friction_ident.json")

    rclpy.init()
    node = FrictionIdent()
    results = dict(static=[], kinetic=[], pose=None)
    try:
        if not node.wait_state():
            print("no /joint_states", file=sys.stderr)
            return 3
        if args.dry_run:
            bad = node.check_pose(node.q)
            print("calibration pose check:")
            bad_goal = node.check_pose(CALIBRATION_POSE)
            if bad_goal:
                print("calibration pose itself is outside the safety checks", file=sys.stderr)
                return 4
            print("dry-run only, no command sent")
            return 0
        node.arm()
        # Joint 5 stays on the negative side of its stop. Other tested joints
        # use the calibration pose; untested joints, including joint 5 when it
        # is not in this run, stay where they are.
        goal = node.q.copy()
        for joint in joints:
            if joint == JOINT5:
                goal[joint] = JOINT5_HI - 0.5 * JOINT5_TRAVEL
            else:
                goal[joint] = CALIBRATION_POSE[joint]
        goal[JOINT5] = min(float(goal[JOINT5]), JOINT5_HI)
        if np.max(np.abs(node.q - goal)) > 0.05:
            node.move_to(goal)
        posture = node.q.copy()
        if JOINT5 in joints and posture[JOINT5] > JOINT5_HI + 0.02:
            raise RuntimeError(
                f"joint 5 is still at {posture[JOINT5]:+.3f} rad, above the positive stop")
        bad = node.check_pose(posture)
        if bad:
            print(f"refusing joints that fail the pose check: {bad}", file=sys.stderr)
            return 4
        results["pose"] = posture.tolist()
        results["kp"] = HOLD_P.tolist()
        try:
            if not args.skip_static:
                for joint in joints:
                    item = node.breakaway(joint, posture, args.repeats)
                    results["static"].append(item)
                    node.hold(posture, 0.5)
            if not args.skip_kinetic:
                for joint in joints:
                    samples = node.sweep_joint(joint, posture)
                    if joint in (3, 5):
                        fit = fit_kinetic(samples, q_bin=0.06, n_min=3, min_cells=2)
                    else:
                        fit = fit_kinetic(samples)
                    fit["joint"] = joint + 1
                    fit["samples"] = len(samples)
                    results["kinetic"].append(fit)
                    if fit["ok"]:
                        fv = fit["fv"]
                        fv_text = "n/a" if fv is None else f"{fv:.4f}"
                        node.get_logger().info(
                            f"joint {joint + 1} kinetic fd {fit['fd']:.4f} Nm, Fv {fv_text}")
                    else:
                        node.get_logger().info(
                            f"joint {joint + 1} kinetic {fit['reason']}")
            node.hold(posture, 1.0)
        finally:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(results, indent=2, default=float))
            print(f"results -> {out}")
            print_table(results)
        return 0
    except RuntimeError as error:
        print(f"stopped: {error}", file=sys.stderr)
        if node.q is not None:
            try:
                node.hold(node.q, 1.0)
            except RuntimeError:
                pass
        return 5
    finally:
        node.destroy_node()
        rclpy.shutdown()


def print_table(results):
    print("\njoint   fs [Nm]   deadband [deg]   half-sum [Nm]")
    for item in results["static"]:
        if not item.get("ok"):
            print(f"{item['joint']:5d}   failed: {item.get('reason')}")
            continue
        print(f"{item['joint']:5d}   {item['fs']:7.4f}   {np.degrees(item['deadband_rad']):8.3f}"
              f"         {item['half_sum']:+7.4f}")
    print("\njoint   fd [Nm]   Fv [Nm s/rad]   residual [Nm]")
    for item in results["kinetic"]:
        if not item.get("ok"):
            print(f"{item['joint']:5d}   failed: {item.get('reason')}")
            continue
        fv = item["fv"]
        residual = item["residual_rms"]
        fv_text = "     n/a" if fv is None else f"{fv:8.4f}"
        residual_text = "n/a" if residual is None else f"{residual:.4f}"
        print(f"{item['joint']:5d}   {item['fd']:7.4f}   {fv_text}       {residual_text}")


if __name__ == "__main__":
    sys.exit(main())
