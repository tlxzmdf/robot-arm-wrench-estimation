#!/usr/bin/env python3
"""Compare four tool-wrench estimates on ten non-singular poses.

Object 1 is the real arm with the Jacobian solve only. Object 2 is the same
real record with kinetic-friction compensation. Objects 3 and 4 repeat those
two solvers on a Pinocchio plant. One local page exposes two buttons: empty,
and a 442.2 g tip load. The load, when selected, stays on for the whole run.

The script never arms or disarms the bridge, never publishes while another
command publisher exists, and never commands joint 5 above 0.1 rad.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pinocchio as pin

N = 6
NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
JOINT5 = 4
JOINT5_HI = 0.10
MASS_KG = 0.4422
GRAVITY = 9.80665
DT = 1e-5
PUBLISH_RATE = 100.0
HOLD_SECONDS = 0.8
DITHER_SECONDS = 2.5
DITHER_AMPLITUDE = 0.04
DITHER_FREQUENCY = (1.1, 1.6, 2.0, 2.5, 3.0, 3.6)
MOVE_FLOOR = 5.0
GOTO_SPEED = 0.30
KP = np.array([60.0, 60.0, 60.0, 2.5, 2.5, 2.5])
KD = np.array([2.2, 2.2, 2.2, 0.45, 0.45, 0.45])
RATED = np.array([9.0, 9.0, 9.0, 1.6, 1.6, 1.6])
LOWER = np.array([-4.0, -3.14, -1.65, -4.0, -2.0, -4.0])
UPPER = np.array([4.0, 1.60, 1.57, 4.0, 2.0, 4.0])
ERR_ABORT = 0.20
SPEED_ABORT = 2.0
STICK_VELOCITY = 1.0e-4
VELOCITY_TRUST = 0.02
SINGULAR_THRESHOLD = 0.05
LAMBDA_MIN = 0.0
LAMBDA_SINGULAR = 0.08
POSE_SIGMA_MIN = 0.10
FEEDBACK_TIMEOUT = 0.5
PHASE_NAME = {"move": "移动", "hold": "静止", "dither": "摆动"}
HOST = "127.0.0.1"
PORT = 8765

POSES = np.array([
    [-0.113, 0.806, -0.734, 1.616, -1.542, -0.103],
    [-0.358, 0.562, -0.738, 1.624, -1.541, 0.022],
    [-0.359, 0.876, -0.716, 1.609, -1.490, 0.106],
    [-0.015, 0.306, -0.723, 1.660, -1.452, 0.139],
    [0.517, 0.284, -0.709, 1.637, -1.482, 0.051],
    [-0.518, 0.433, -0.740, 1.617, -1.416, -0.192],
    [0.104, 0.546, -0.709, 1.660, -1.456, -0.141],
    [0.005, 1.031, -0.714, 1.476, -1.461, -0.159],
    [0.418, 0.958, -0.740, 1.360, -1.526, 0.059],
    [0.233, 0.682, -0.734, 1.389, -1.476, 0.026],
], dtype=float)

ROOT = Path("/root/first_genration_arm_controllers_plus")
DATA_ROOT = ROOT / "data" / "wrench_compare"
FRICTION_PATH = ROOT / "data" / "friction_ident" / "friction_ident.json"
URDF_FALLBACK = (
    ROOT / "install" / "a_l1_description" / "share" / "a_l1_description" / "urdf" / "a_l1_sim.urdf")

PAGE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>末端力对比采集</title>
<style>
  body { font-family: sans-serif; margin: 2rem auto; max-width: 52rem; background: #111; color: #eee; }
  button { font-size: 1.3rem; padding: 0.9rem 1.4rem; margin-right: 1rem; cursor: pointer; }
  button:disabled { opacity: 0.45; cursor: wait; }
  .ready { color: #8d8; }
  .blocked { color: #f88; }
  pre { white-space: pre-wrap; font-size: 1rem; line-height: 1.45; }
  p { line-height: 1.5; }
</style>
</head>
<body>
<h1>末端力对比采集</h1>
<p>先让机械臂保持使能。空载按钮要求末端没有砝码；负载按钮要求 442.2 g 砝码一直挂着。按下后机械臂会走 10 个构型，随后页面继续做仿真，仿真期间不再发关节命令。</p>
<p id="ready" class="blocked">正在读取机械臂状态…</p>
<button id="empty" onclick="start('empty')">空载</button>
<button id="loaded" onclick="start('loaded')">有负载 442.2 g</button>
<pre id="status">正在连接…</pre>
<script>
function confirmRun(mode) {
  if (mode === 'loaded') {
    return confirm('确认 442.2 g 砝码已经挂在末端，并且这次测试期间不取下。机械臂会移动到 10 个构型。');
  }
  return confirm('确认末端没有砝码。机械臂会移动到 10 个构型。');
}
async function start(mode) {
  if (!confirmRun(mode)) return;
  document.getElementById('empty').disabled = true;
  document.getElementById('loaded').disabled = true;
  const response = await fetch('/run/' + mode, {method: 'POST'});
  const body = await response.json();
  if (!response.ok) {
    document.getElementById('status').textContent = body.message;
    document.getElementById('empty').disabled = false;
    document.getElementById('loaded').disabled = false;
  }
}
async function poll() {
  const response = await fetch('/status');
  const body = await response.json();
  const running = Boolean(body.running);
  document.getElementById('empty').disabled = running || !body.ready;
  document.getElementById('loaded').disabled = running || !body.ready;
  const ready = document.getElementById('ready');
  ready.textContent = body.ready_text || '';
  ready.className = body.ready ? 'ready' : 'blocked';
  const lines = [
    body.message || '',
    body.stage ? ('阶段: ' + body.stage) : '',
    body.pose ? ('构型: ' + body.pose + ' / 10  ' + (body.phase || '')) : '',
    body.directory ? ('数据: ' + body.directory) : '',
    body.report || '',
    body.error ? ('错误: ' + body.error) : ''
  ];
  document.getElementById('status').textContent = lines.filter(Boolean).join('\\n');
}
setInterval(poll, 500);
poll();
</script>
</body>
</html>
"""


class PreflightError(RuntimeError):
    pass


def truth_wrench(loaded):
    wrench = np.zeros(6)
    if loaded:
        wrench[2] = -MASS_KG * GRAVITY
    return wrench


def move_duration(start, goal):
    distance = float(np.max(np.abs(np.asarray(goal, float) - np.asarray(start, float))))
    return max(MOVE_FLOOR, 1.875 * distance / GOTO_SPEED)


def quintic(u):
    u = min(max(float(u), 0.0), 1.0)
    s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
    ds = 30 * u * u * (1.0 - u) ** 2
    return s, ds


def command_reference(phase, origin, goal, elapsed, duration):
    if phase == "move":
        s, ds = quintic(elapsed / duration)
        position = origin + s * (goal - origin)
        velocity = ds * (goal - origin) / duration
    elif phase == "dither":
        position = goal.copy()
        velocity = np.zeros(6)
        for joint, frequency in enumerate(DITHER_FREQUENCY):
            phase_angle = 2.0 * np.pi * frequency * elapsed + 0.4 * joint
            position[joint] += DITHER_AMPLITUDE * np.sin(phase_angle)
            velocity[joint] = DITHER_AMPLITUDE * 2.0 * np.pi * frequency * np.cos(phase_angle)
    else:
        position = goal.copy()
        velocity = np.zeros(6)
    position = np.minimum(np.maximum(position, LOWER + 0.02), UPPER - 0.02)
    position[JOINT5] = min(float(position[JOINT5]), JOINT5_HI)
    return position, velocity


def load_friction(path=FRICTION_PATH):
    data = json.loads(Path(path).read_text())
    static = np.zeros(N)
    kinetic = np.zeros(N)
    for item in data["static"]:
        if item.get("ok"):
            static[int(item["joint"]) - 1] = float(item["fs"])
    for item in data["kinetic"]:
        if item.get("ok") and item.get("fd") is not None:
            kinetic[int(item["joint"]) - 1] = float(item["fd"])
    if np.any(static <= 0.0) or np.any(kinetic <= 0.0):
        raise RuntimeError(f"friction table {path} is missing a joint")
    return static, kinetic


def urdf_path():
    try:
        from ament_index_python.packages import get_package_share_directory
        return str(Path(get_package_share_directory("a_l1_description")) / "urdf" / "a_l1_sim.urdf")
    except Exception:
        return str(URDF_FALLBACK)


def as_list(value):
    return np.asarray(value, float).reshape(-1).tolist()


class ArmModel:
    def __init__(self, path=None):
        self.model = pin.buildModelFromUrdf(path or urdf_path())
        self.data = self.model.createData()
        self.tool = self.model.getFrameId("tool")
        if self.tool >= len(self.model.frames) or self.model.nq != N:
            raise RuntimeError("URDF does not contain six joints and a tool frame")
        self.forces = pin.StdVec_Force()
        for _ in range(self.model.njoints):
            self.forces.append(pin.Force.Zero())

    def gravity(self, position):
        return np.asarray(
            pin.computeGeneralizedGravity(self.model, self.data, np.asarray(position, float)),
            float).reshape(N)

    def inverse_dynamics(self, position, velocity, acceleration):
        return np.asarray(pin.rnea(
            self.model, self.data,
            np.asarray(position, float),
            np.asarray(velocity, float),
            np.asarray(acceleration, float)), float).reshape(N)

    def observe(self, position):
        position = np.asarray(position, float)
        pin.computeJointJacobians(self.model, self.data, position)
        pin.updateFramePlacements(self.model, self.data)
        jacobian = np.array(pin.getFrameJacobian(
            self.model, self.data, self.tool, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED), float)
        singular = np.linalg.svd(jacobian, compute_uv=False)
        placement = self.data.oMf[self.tool]
        translation = np.asarray(placement.translation, float).reshape(3)
        quaternion = pin.Quaternion(placement.rotation)
        orientation = [float(quaternion.x), float(quaternion.y), float(quaternion.z), float(quaternion.w)]
        gravity = self.gravity(position)
        return jacobian, singular, translation, orientation, gravity

    def set_tip_wrench(self, position, wrench):
        for index in range(self.model.njoints):
            self.forces[index] = pin.Force.Zero()
        wrench = np.asarray(wrench, float)
        if np.linalg.norm(wrench) == 0.0:
            return self.forces
        position = np.asarray(position, float)
        pin.forwardKinematics(self.model, self.data, position)
        pin.updateFramePlacements(self.model, self.data)
        rotation = self.data.oMf[self.tool].rotation
        local = pin.Force(rotation.T @ wrench[:3], rotation.T @ wrench[3:])
        frame = self.model.frames[self.tool]
        self.forces[int(frame.parentJoint)] = frame.placement.act(local)
        return self.forces

    def validate_poses(self):
        report = []
        for index, pose in enumerate(POSES, start=1):
            if pose[JOINT5] > JOINT5_HI:
                raise RuntimeError(f"pose {index} commands joint 5 above {JOINT5_HI}")
            if np.any(pose < LOWER + 0.15) or np.any(pose > UPPER - 0.15):
                raise RuntimeError(f"pose {index} is inside the software limit margin")
            _, singular, _, _, gravity = self.observe(pose)
            ratio = np.max(np.abs(gravity) / RATED)
            if singular.min() < POSE_SIGMA_MIN:
                raise RuntimeError(
                    f"pose {index} singular value {singular.min():.3f} is below {POSE_SIGMA_MIN}")
            if ratio > 0.65:
                raise RuntimeError(f"pose {index} gravity ratio {ratio:.2f} is above 0.65")
            report.append(dict(
                pose=index, sigma_min=float(singular.min()), gravity_ratio=float(ratio)))
        return report


def environment_wrench(jacobian, torque, gravity):
    """Match environmentWrench: solve J^T f = g - tau."""
    rhs = np.asarray(gravity, float) - np.asarray(torque, float)
    left, singular, right = np.linalg.svd(np.asarray(jacobian, float), full_matrices=True)
    gain = np.zeros(N)
    for axis, sigma in enumerate(singular):
        lam = LAMBDA_SINGULAR if sigma < SINGULAR_THRESHOLD else LAMBDA_MIN
        denominator = sigma * sigma + lam * lam
        modal = float(right[axis] @ rhs)
        gain[axis] = sigma / denominator * modal if denominator > 0.0 else 0.0
    return left @ gain


def kinetic_term(velocity, kinetic):
    velocity = np.asarray(velocity, float)
    term = np.zeros(N)
    for joint in range(N):
        if velocity[joint] != 0.0:
            term[joint] = -float(kinetic[joint]) * float(np.copysign(1.0, velocity[joint]))
    return term


def sliding_residual(inverse_dynamics, torque, velocity, kinetic):
    return np.asarray(inverse_dynamics, float) - np.asarray(torque, float) - kinetic_term(velocity, kinetic)


def accumulate_sliding(information, linear, jacobian, residual, velocity):
    used = np.zeros(N, dtype=int)
    for joint in range(N):
        if abs(float(velocity[joint])) < VELOCITY_TRUST:
            continue
        column = np.asarray(jacobian, float)[:, joint]
        information += np.outer(column, column)
        linear += column * float(residual[joint])
        used[joint] = 1
    return used


def solve_sliding(information, linear):
    values, vectors = np.linalg.eigh(np.asarray(information, float))
    scale = max(1.0, float(values.max()))
    coefficients = vectors.T @ np.asarray(linear, float)
    for axis, value in enumerate(values):
        coefficients[axis] = coefficients[axis] / value if value > 1e-10 * scale else 0.0
    return vectors @ coefficients, values


def transmission_friction(arm, position, velocity, motor, static_friction, kinetic_friction):
    bias = np.asarray(pin.nonLinearEffects(arm.model, arm.data, position, velocity), float).reshape(N)
    inverse = np.asarray(pin.rnea(
        arm.model, arm.data, position, velocity, np.zeros(N), arm.forces), float).reshape(N)
    external_torque = bias - inverse
    pin.crba(arm.model, arm.data, position)
    mass = np.array(arm.data.M, dtype=float)
    upper = np.triu(mass, 1)
    mass = np.triu(mass) + upper.T
    stuck = [abs(float(velocity[joint])) < STICK_VELOCITY for joint in range(N)]
    friction = np.zeros(N)
    for joint in range(N):
        if not stuck[joint]:
            friction[joint] = -kinetic_friction[joint] * float(np.copysign(1.0, velocity[joint]))
    for _ in range(N):
        moving = [joint for joint in range(N) if not stuck[joint]]
        sticking = [joint for joint in range(N) if stuck[joint]]
        acceleration = np.zeros(N)
        if moving:
            block = mass[np.ix_(moving, moving)]
            rhs = (
                motor[moving] + friction[moving] + external_torque[moving] - bias[moving])
            acceleration[moving] = np.linalg.solve(block, rhs)
        broke = False
        for joint in sticking:
            coupling = float(mass[joint, moving] @ acceleration[moving]) if moving else 0.0
            needed = coupling + bias[joint] - motor[joint] - external_torque[joint]
            if abs(needed) > static_friction[joint]:
                stuck[joint] = False
                friction[joint] = kinetic_friction[joint] * float(np.copysign(1.0, needed))
                broke = True
            else:
                friction[joint] = needed
        if not broke:
            break
    for joint in range(N):
        if stuck[joint]:
            velocity[joint] = 0.0
    return friction


def algebraic_check(arm, kinetic):
    position = POSES[0].copy()
    velocity = np.array([0.4, -0.25, 0.15, -0.8, 0.55, -1.2])
    acceleration = np.array([-1.0, 0.4, 2.0, -3.0, 1.5, 8.0])
    truth = np.array([1.25, -0.4, -MASS_KG * GRAVITY, 0.07, -0.03, 0.02])
    jacobian, singular, _, _, gravity = arm.observe(position)
    if singular.min() < SINGULAR_THRESHOLD:
        raise RuntimeError("algebraic pose is singular")
    inverse = arm.inverse_dynamics(position, velocity, acceleration)
    friction = kinetic_term(velocity, kinetic)
    motor = inverse - friction - jacobian.T @ truth
    information = np.zeros((N, N))
    linear = np.zeros(N)
    residual = sliding_residual(inverse, motor, velocity, kinetic)
    accumulate_sliding(information, linear, jacobian, residual, velocity)
    estimated, _ = solve_sliding(information, linear)
    sliding_error = float(np.linalg.norm(estimated - truth))
    static_motor = gravity - jacobian.T @ truth
    static_estimated = environment_wrench(jacobian, static_motor, gravity)
    static_error = float(np.linalg.norm(static_estimated - truth))
    if sliding_error > 1e-8 or static_error > 1e-8:
        raise RuntimeError(
            f"algebraic check failed, sliding {sliding_error:.3e}, static {static_error:.3e}")
    return dict(sliding_error=sliding_error, static_error=static_error)


def summarize_pose(samples, kinetic, arm, truth, source):
    hold = [sample for sample in samples if sample["phase"] == "静止"]
    dither = [sample for sample in samples if sample["phase"] == "摆动"]
    jacobian_wrench = None
    jacobian_reason = None
    if len(hold) >= 5:
        position = np.mean([sample["q"] for sample in hold], axis=0)
        torque = np.mean([sample["tau"] for sample in hold], axis=0)
        jacobian, _, _, _, gravity = arm.observe(position)
        jacobian_wrench = environment_wrench(jacobian, torque, gravity)
    else:
        jacobian_reason = f"only {len(hold)} hold samples"

    information = np.zeros((N, N))
    linear = np.zeros(N)
    sliding_counts = np.zeros(N, dtype=int)
    for sample in dither:
        velocity = np.asarray(sample["v"], float)
        if np.linalg.norm(velocity) == 0.0 and sample.get("a") is None:
            continue
        residual = sliding_residual(sample["inverse"], sample["tau"], velocity, kinetic)
        jacobian = np.asarray(sample["jacobian"], float).reshape(N, N)
        sliding_counts += accumulate_sliding(information, linear, jacobian, residual, velocity)
    sliding_wrench = None
    min_eigenvalue = None
    sliding_reason = None
    if int(sliding_counts.sum()) >= 12:
        sliding_wrench, values = solve_sliding(information, linear)
        min_eigenvalue = float(values.min())
    else:
        sliding_reason = f"only {int(sliding_counts.sum())} sliding joint-samples"

    def pack(wrench, reason, kind):
        error = None if wrench is None else float(np.linalg.norm(wrench - truth))
        fz_error = None if wrench is None else float(wrench[2] - truth[2])
        return dict(
            source=source, kind=kind,
            wrench=None if wrench is None else as_list(wrench),
            error_norm=error, fz_error=fz_error, reason=reason,
            hold_samples=len(hold),
            sliding_counts=sliding_counts.tolist(),
            min_eigenvalue=min_eigenvalue if kind == "jacobian_friction" else None)

    return pack(jacobian_wrench, jacobian_reason, "jacobian"), pack(
        sliding_wrench, sliding_reason, "jacobian_friction")


def stamp_sample(arm, sample, kinetic):
    jacobian, singular, translation, orientation, gravity = arm.observe(sample["q"])
    velocity = np.asarray(sample["v"], float)
    acceleration = np.asarray(sample["a"], float)
    inverse = arm.inverse_dynamics(sample["q"], velocity, acceleration)
    residual = sliding_residual(inverse, sample["tau"], velocity, kinetic)
    sample.update(
        jacobian=as_list(jacobian),
        singular_values=as_list(singular),
        translation=as_list(translation),
        quaternion=orientation,
        gravity=as_list(gravity),
        friction_compensation=as_list(kinetic_term(velocity, kinetic)),
        sliding=[abs(float(velocity[joint])) >= VELOCITY_TRUST for joint in range(N)],
        sliding_residual=as_list(residual),
        jacobian_wrench=as_list(environment_wrench(jacobian, sample["tau"], gravity)),
        inverse=as_list(inverse))
    return sample


def derivatives(samples):
    if len(samples) < 2:
        for sample in samples:
            sample["v"] = [0.0] * N
            sample["a"] = [0.0] * N
        return
    times = np.array([sample["t"] for sample in samples], float)
    position = np.vstack([sample["q"] for sample in samples])
    order = np.argsort(times)
    times = times[order]
    position = position[order]
    for index in range(1, len(times)):
        if times[index] <= times[index - 1]:
            times[index] = times[index - 1] + 1e-4
    velocity = np.gradient(position, times, axis=0)
    acceleration = np.gradient(velocity, times, axis=0)
    ordered = [samples[int(index)] for index in order]
    for sample, speed, accel in zip(ordered, velocity, acceleration):
        sample["v"] = as_list(speed)
        sample["a"] = as_list(accel)


class Simulator:
    def __init__(self, arm, static_friction, kinetic_friction):
        self.arm = arm
        self.static_friction = np.asarray(static_friction, float)
        self.kinetic_friction = np.asarray(kinetic_friction, float)

    def run(self, start, loaded, status, writer):
        position = np.asarray(start, float).copy()
        velocity = np.zeros(N)
        truth = truth_wrench(loaded)
        cursor = position.copy()
        samples_by_pose = {index: [] for index in range(len(POSES))}
        clock = 0.0
        for index, pose in enumerate(POSES):
            pose = np.asarray(pose, float)
            duration = move_duration(cursor, pose)
            for phase, origin, goal, seconds in (
                ("move", cursor.copy(), pose, duration),
                ("hold", pose, pose, HOLD_SECONDS),
                ("dither", pose, pose, DITHER_SECONDS),
            ):
                set_status(stage="仿真", pose=index + 1, phase=PHASE_NAME[phase],
                           message=f"仿真构型 {index + 1}/10，{PHASE_NAME[phase]}。这段不再向机械臂发命令。")
                print(f"仿真 构型 {index + 1}/10 {PHASE_NAME[phase]}", flush=True)
                position, velocity, clock = self._segment(
                    position, velocity, index, phase, origin, goal, seconds, truth, writer,
                    samples_by_pose[index], clock)
            cursor = pose.copy()
        return samples_by_pose

    def _segment(self, position, velocity, index, phase, origin, goal, duration, truth, writer, bucket, clock):
        steps = max(int(round(duration / DT)), 1)
        stride = max(int(round((1.0 / PUBLISH_RATE) / DT)), 1)
        for step in range(steps):
            elapsed = step * DT
            q_des, dq_des = command_reference(phase, origin, goal, elapsed, duration)
            gravity = self.arm.gravity(position)
            torque = KP * (q_des - position) - KD * velocity + gravity
            torque = np.clip(torque, -RATED, RATED)
            self.arm.set_tip_wrench(position, truth)
            friction = transmission_friction(
                self.arm, position, velocity, torque, self.static_friction, self.kinetic_friction)
            acceleration = np.asarray(pin.aba(
                self.arm.model, self.arm.data, position, velocity, torque + friction, self.arm.forces),
                float).reshape(N)
            if not np.all(np.isfinite(acceleration)) or not np.all(np.isfinite(position)):
                raise RuntimeError(f"simulation became non-finite at pose {index + 1} {phase}")
            if step % stride == 0:
                sample = dict(
                    t=clock + elapsed, pose=index + 1, phase=PHASE_NAME[phase],
                    loaded=bool(truth[2] != 0.0),
                    truth=as_list(truth), q=as_list(position), v_motor=None,
                    v=as_list(velocity), a=as_list(acceleration), tau=as_list(torque),
                    q_des=as_list(q_des), dq_des=as_list(dq_des),
                    kp=as_list(KP), kd=as_list(KD), tau_ff=as_list(np.clip(gravity, -RATED, RATED)),
                    dt=DT, plant_friction=as_list(friction), external_wrench=as_list(truth),
                    bridge_state=None)
                stamp_sample(self.arm, sample, self.kinetic_friction)
                writer.write(json.dumps(sample) + "\n")
                bucket.append(sample)
            velocity = velocity + acceleration * DT
            position = np.asarray(pin.integrate(self.arm.model, position, velocity * DT), float).reshape(N)
        writer.flush()
        return position, velocity, clock + duration


class RealCollector:
    def __init__(self, kinetic):
        import rclpy
        from a_l1_msgs.msg import Al1JointCommand
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String

        self.rclpy = rclpy
        self.Al1JointCommand = Al1JointCommand
        self.kinetic = np.asarray(kinetic, float)
        self.arm = ArmModel()

        class NodeImpl(Node):
            def __init__(self):
                super().__init__("wrench_compare")
                self.q = None
                self.v = None
                self.tau = None
                self.state = ""
                self.last_rx = 0.0
                self.motion_enabled = False
                self.pub = None
                state_qos = QoSProfile(
                    history=HistoryPolicy.KEEP_LAST, depth=1,
                    reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL)
                self.create_subscription(
                    JointState, "/joint_states", self._on_state, qos_profile_sensor_data)
                self.create_subscription(String, "/a_l1_real_robot/state", self._on_arm, state_qos)

            def _on_arm(self, message):
                self.state = message.data

            def _on_state(self, message):
                if message.name and all(name in message.name for name in NAMES):
                    index = [message.name.index(name) for name in NAMES]
                elif len(message.position) >= N and len(message.effort) >= N:
                    index = list(range(N))
                else:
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
                self.q = position
                self.v = velocity
                self.tau = effort
                self.last_rx = time.monotonic()

        self.node = NodeImpl()

    def spin_for(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def preflight(self):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            fresh = (
                self.node.q is not None and
                time.monotonic() - self.node.last_rx <= FEEDBACK_TIMEOUT)
            if fresh and self.node.state == "ARMED":
                break
        else:
            if self.node.state != "ARMED":
                raise PreflightError(
                    f"桥现在是{self.node.state or '没有状态'}。请先让机械臂保持使能，本程序不会自行使能。")
            raise PreflightError("没有新的关节状态，请确认硬件桥正在发布 /joint_states。")
        publishers = self.node.get_publishers_info_by_topic("/a_l1/joint_command")
        if publishers:
            raise PreflightError("已经有别的程序在发布关节命令，这次没有启动。")
        if float(self.node.q[JOINT5]) > JOINT5_HI:
            raise PreflightError(
                f"关节 5 在 {float(self.node.q[JOINT5]):+.3f} rad，高于 {JOINT5_HI:.2f} rad，不能开始。")
        self.arm.validate_poses()
        from rclpy.qos import qos_profile_sensor_data
        self.node.pub = self.node.create_publisher(
            self.Al1JointCommand, "/a_l1/joint_command", qos_profile_sensor_data)
        self.node.motion_enabled = True

    def send(self, position, velocity):
        if self.node.q is None or self.node.pub is None:
            return
        position = np.asarray(position, float).copy()
        position[JOINT5] = min(float(position[JOINT5]), JOINT5_HI)
        gravity = np.clip(self.arm.gravity(self.node.q), -RATED, RATED)
        message = self.Al1JointCommand()
        message.header.stamp = self.node.get_clock().now().to_msg()
        message.q_des = [float(value) for value in position]
        message.dq_des = [float(value) for value in velocity]
        message.kp = [float(value) for value in KP]
        message.kd = [float(value) for value in KD]
        message.tau_ff = [float(value) for value in gravity]
        self.node.pub.publish(message)
        return position, velocity, gravity

    def guard(self):
        if self.node.state == "FAULT":
            raise RuntimeError("桥进入 FAULT，已停在当前姿态。")
        if self.node.motion_enabled and self.node.state in ("DISARMED", "DISARMING"):
            raise RuntimeError(f"桥变成 {self.node.state}，已停止发命令。")
        if self.node.last_rx and time.monotonic() - self.node.last_rx > FEEDBACK_TIMEOUT:
            raise RuntimeError("关节反馈中断，已停在当前姿态。")

    def hold_current(self, seconds):
        if self.node.q is None or self.node.pub is None:
            return
        deadline = time.monotonic() + seconds
        next_publish = 0.0
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_publish:
                self.send(self.node.q, np.zeros(N))
                next_publish = now + 1.0 / PUBLISH_RATE
            self.rclpy.spin_once(self.node, timeout_sec=0.002)
            self.guard()

    def run(self, loaded, status, writer):
        truth = truth_wrench(loaded)
        start = self.node.q.copy()
        cursor = start.copy()
        samples_by_pose = {index: [] for index in range(len(POSES))}
        try:
            for index, pose in enumerate(POSES):
                pose = np.asarray(pose, float)
                duration = move_duration(cursor, pose)
                for phase, origin, goal, seconds in (
                    ("move", cursor.copy(), pose, duration),
                    ("hold", pose, pose, HOLD_SECONDS),
                    ("dither", pose, pose, DITHER_SECONDS),
                ):
                    set_status(stage="实物", pose=index + 1, phase=PHASE_NAME[phase],
                               message=f"实物构型 {index + 1}/10，{PHASE_NAME[phase]}")
                    self._segment(
                        index, phase, origin, goal, seconds, truth, writer, samples_by_pose[index])
                cursor = pose.copy()
            self.hold_current(1.0)
        except Exception:
            try:
                self.hold_current(1.0)
            except Exception:
                pass
            raise
        return start, samples_by_pose

    def _segment(self, index, phase, origin, goal, duration, truth, writer, bucket):
        started = time.monotonic()
        next_publish = started
        raw = []
        while True:
            now = time.monotonic()
            elapsed = now - started
            q_des, dq_des = command_reference(phase, origin, goal, min(elapsed, duration), duration)
            if now >= next_publish:
                sent = self.send(q_des, dq_des)
                next_publish += 1.0 / PUBLISH_RATE
                if sent is not None and self.node.tau is not None:
                    q_cmd, dq_cmd, gravity = sent
                    error = np.abs(self.node.q - q_cmd)
                    if float(error.max()) > ERR_ABORT:
                        joint = int(error.argmax()) + 1
                        raise RuntimeError(
                            f"关节 {joint} 跟踪误差 {float(error.max()):.3f} rad，已停在当前姿态。")
                    if self.node.v is not None and float(np.max(np.abs(self.node.v))) > SPEED_ABORT:
                        raise RuntimeError(
                            f"关节速度 {float(np.max(np.abs(self.node.v))):.2f} rad/s，已停在当前姿态。")
                    raw.append(dict(
                        t=now, pose=index + 1, phase=PHASE_NAME[phase],
                        loaded=bool(truth[2] != 0.0),
                        truth=as_list(truth), q=as_list(self.node.q),
                        v_motor=as_list(self.node.v), tau=as_list(self.node.tau),
                        q_des=as_list(q_cmd), dq_des=as_list(dq_cmd),
                        kp=as_list(KP), kd=as_list(KD), tau_ff=as_list(gravity),
                        bridge_state=self.node.state, dt=None,
                        plant_friction=None, external_wrench=None))
            if elapsed >= duration:
                break
            self.rclpy.spin_once(self.node, timeout_sec=0.001)
            self.guard()
        derivatives(raw)
        for sample in raw:
            stamp_sample(self.arm, sample, self.kinetic)
            writer.write(json.dumps(sample) + "\n")
            bucket.append(sample)
        writer.flush()

    def close(self):
        if self.node is None:
            return
        node = self.node
        self.node = None
        node.destroy_node()


STATUS = dict(
    running=False, stage="", pose=0, phase="", message="正在连接机械臂…",
    directory="", error="", load="", report="",
    ready=False, ready_text="正在读取机械臂状态…",
    bridge="", joint5=None, fresh=False, publishers=0)
STATUS_LOCK = threading.Lock()
RUN_LOCK = threading.Lock()
MONITOR_PAUSE = threading.Event()
STOP_MONITOR = threading.Event()


def status_snapshot():
    with STATUS_LOCK:
        return dict(STATUS)


def set_status(**kwargs):
    with STATUS_LOCK:
        STATUS.update(kwargs)


def readiness_text(bridge, joint5, fresh, publishers):
    ready = True
    parts = []
    if bridge == "ARMED":
        parts.append("桥已使能")
    else:
        ready = False
        parts.append(f"桥未使能（{bridge or '无状态'}）")
    if fresh:
        parts.append("关节反馈正常")
    else:
        ready = False
        parts.append("没有新的关节反馈")
    if joint5 is None:
        ready = False
        parts.append("还没有读到关节 5")
    elif joint5 > JOINT5_HI:
        ready = False
        parts.append(f"关节 5 在 {joint5:+.3f} rad，高于 {JOINT5_HI:.2f}")
    else:
        parts.append(f"关节 5 在 {joint5:+.3f} rad")
    if publishers:
        ready = False
        parts.append("已有其他关节命令")
    else:
        parts.append("没有其他关节命令")
    if ready:
        parts.append("可以开始")
    return ready, "；".join(parts)


def format_report(summary):
    lines = []
    if summary.get("real_error"):
        lines.append("实物中途停下：" + summary["real_error"])
    lines.append("与真值的合力误差，单位 N。列依次是实物雅可比、实物加摩擦、仿真雅可比、仿真加摩擦。")
    for pose in summary["poses"]:
        cells = []
        for key in ("object1", "object2", "object3", "object4"):
            value = pose[key].get("error_norm")
            cells.append("   —  " if value is None else f"{value:7.3f}")
        lines.append(f"{pose['pose']:2d}  " + "  ".join(cells))
    return "\n".join(lines)


def monitor_loop():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    node = Node("wrench_compare_monitor")
    state = {"bridge": "", "position": None, "last_rx": 0.0}

    def on_arm(message):
        state["bridge"] = message.data

    def on_joint(message):
        if message.name and all(name in message.name for name in NAMES):
            index = [message.name.index(name) for name in NAMES]
        elif len(message.position) >= N:
            index = list(range(N))
        else:
            return
        position = np.array([message.position[slot] for slot in index], float)
        if not np.all(np.isfinite(position)):
            return
        state["position"] = position
        state["last_rx"] = time.monotonic()

    state_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST, depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(JointState, "/joint_states", on_joint, qos_profile_sensor_data)
    node.create_subscription(String, "/a_l1_real_robot/state", on_arm, state_qos)
    while not STOP_MONITOR.is_set():
        if MONITOR_PAUSE.is_set():
            time.sleep(0.1)
            continue
        rclpy.spin_once(node, timeout_sec=0.2)
        fresh = bool(state["last_rx"] and time.monotonic() - state["last_rx"] <= FEEDBACK_TIMEOUT)
        joint5 = None if state["position"] is None else float(state["position"][JOINT5])
        publishers = len(node.get_publishers_info_by_topic("/a_l1/joint_command"))
        ready, text = readiness_text(state["bridge"], joint5, fresh, publishers)
        with STATUS_LOCK:
            if not STATUS["running"]:
                STATUS.update(
                    ready=ready, ready_text=text, bridge=state["bridge"],
                    joint5=joint5, fresh=fresh, publishers=publishers)
    node.destroy_node()


def make_directory(label):
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = DATA_ROOT / f"{stamp}_{label}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def write_meta(directory, loaded, pose_report, static_friction, kinetic_friction, kind):
    payload = dict(
        kind=kind,
        loaded=loaded,
        mass_kg=MASS_KG,
        gravity=GRAVITY,
        truth_wrench=as_list(truth_wrench(loaded)),
        static_friction=as_list(static_friction),
        kinetic_friction=as_list(kinetic_friction),
        poses=[as_list(pose) for pose in POSES],
        pose_report=pose_report,
        kp=as_list(KP), kd=as_list(KD),
        dither_amplitude=DITHER_AMPLITUDE,
        dither_frequency=list(DITHER_FREQUENCY),
        dither_seconds=DITHER_SECONDS,
        hold_seconds=HOLD_SECONDS,
        velocity_trust=VELOCITY_TRUST,
        singular_threshold=SINGULAR_THRESHOLD,
        lambda_min=LAMBDA_MIN,
        lambda_singular=LAMBDA_SINGULAR,
        joint5_hi=JOINT5_HI,
        friction_file=str(FRICTION_PATH))
    (directory / "meta.json").write_text(json.dumps(payload, indent=2) + "\n")


def write_summary(directory, loaded, real_samples, sim_samples, kinetic, arm, real_error):
    truth = truth_wrench(loaded)
    poses = []
    for index in range(len(POSES)):
        real = real_samples.get(index, []) if real_samples else []
        simulated = sim_samples.get(index, [])
        object1, object2 = summarize_pose(real, kinetic, arm, truth, "real") if real else (
            dict(source="real", kind="jacobian", wrench=None, error_norm=None, fz_error=None,
                 reason=real_error or "no real samples", hold_samples=0,
                 sliding_counts=[0] * N, min_eigenvalue=None),
            dict(source="real", kind="jacobian_friction", wrench=None, error_norm=None,
                 fz_error=None, reason=real_error or "no real samples", hold_samples=0,
                 sliding_counts=[0] * N, min_eigenvalue=None))
        object3, object4 = summarize_pose(simulated, kinetic, arm, truth, "sim")
        poses.append(dict(
            pose=index + 1,
            q=as_list(POSES[index]),
            object1=object1, object2=object2, object3=object3, object4=object4))
    summary = dict(loaded=loaded, truth_wrench=as_list(truth), real_error=real_error, poses=poses)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_simulation(directory, start, loaded, static_friction, kinetic, status):
    arm = ArmModel()
    simulator = Simulator(arm, static_friction, kinetic)
    with (directory / "sim_samples.jsonl").open("w") as writer:
        samples = simulator.run(start, loaded, status, writer)
    return arm, samples


def execute(loaded, kind="button"):
    static_friction, kinetic = load_friction()
    arm = ArmModel()
    pose_report = arm.validate_poses()
    algebraic = algebraic_check(arm, kinetic)
    collector = None
    real_error = None
    real_samples = {}
    start = POSES[0].copy()
    if kind == "button":
        set_status(message="检查桥、关节状态和命令发布者")
        collector = RealCollector(kinetic)
        try:
            collector.preflight()
        except Exception:
            collector.close()
            raise
    label = ("loaded" if loaded else "empty") if kind == "button" else (
        "selfcheck_loaded" if loaded else "selfcheck_empty")
    directory = make_directory(label)
    set_status(directory=str(directory))
    write_meta(directory, loaded, pose_report, static_friction, kinetic, kind)
    (directory / "algebraic_check.json").write_text(json.dumps(algebraic, indent=2) + "\n")
    try:
        if collector is not None:
            with (directory / "real_samples.jsonl").open("w") as writer:
                start, real_samples = collector.run(loaded, STATUS, writer)
    except Exception as error:
        real_error = str(error)
        set_status(error=real_error, message=f"实物中断，已保存，继续仿真。{error}")
        if collector is not None:
            try:
                collector.hold_current(1.0)
            except Exception:
                pass
    finally:
        if collector is not None:
            collector.close()
    arm, sim_samples = run_simulation(directory, start, loaded, static_friction, kinetic, STATUS)
    summary = write_summary(directory, loaded, real_samples, sim_samples, kinetic, arm, real_error)
    return directory, summary, algebraic


def start_experiment(loaded):
    if not RUN_LOCK.acquire(blocking=False):
        return False, "已有实验在跑"
    def worker():
        MONITOR_PAUSE.set()
        time.sleep(0.3)
        try:
            set_status(
                running=True, error="", report="", ready=False,
                ready_text="实验进行中，按钮已锁住。",
                load="loaded" if loaded else "empty",
                stage="准备", pose=0, phase="", message="开始采集")
            directory, summary, _ = execute(loaded, kind="button")
            set_status(
                running=False, stage="完成", pose=10, phase="",
                directory=str(directory), report=format_report(summary),
                message=f"完成。数据在 {directory}")
        except PreflightError as error:
            set_status(running=False, error=str(error), message=str(error), stage="", pose=0, phase="")
        except Exception as error:
            set_status(running=False, error=str(error), message=traceback.format_exc(), stage="")
        finally:
            MONITOR_PAUSE.clear()
            RUN_LOCK.release()
    threading.Thread(target=worker, name="wrench-compare", daemon=False).start()
    return True, "已开始"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send(self, code, body, content_type):
        payload = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path.startswith("/status"):
            self._send(200, json.dumps(status_snapshot()), "application/json")
        else:
            self._send(200, PAGE, "text/html; charset=utf-8")

    def do_POST(self):
        if self.path.startswith("/run/loaded"):
            ok, message = start_experiment(True)
        elif self.path.startswith("/run/empty"):
            ok, message = start_experiment(False)
        else:
            self._send(404, json.dumps(dict(message="unknown")), "application/json")
            return
        self._send(200 if ok else 409, json.dumps(dict(ok=ok, message=message)), "application/json")


class ReuseServer(ThreadingHTTPServer):
    allow_reuse_address = True


def serve():
    import rclpy
    rclpy.init()
    static_friction, kinetic = load_friction()
    algebraic = algebraic_check(ArmModel(), kinetic)
    print(
        f"algebraic check sliding {algebraic['sliding_error']:.3e} "
        f"static {algebraic['static_error']:.3e}", flush=True)
    print(f"friction fs {np.round(static_friction, 4).tolist()}", flush=True)
    print(f"friction fd {np.round(kinetic, 4).tolist()}", flush=True)
    server = ReuseServer((HOST, PORT), Handler)
    print(f"open http://{HOST}:{PORT}", flush=True)
    monitor = threading.Thread(target=monitor_loop, name="wrench-monitor", daemon=True)
    monitor.start()
    try:
        server.serve_forever()
    finally:
        STOP_MONITOR.set()
        server.server_close()
        rclpy.shutdown()


def self_check():
    static_friction, kinetic = load_friction()
    arm = ArmModel()
    report = arm.validate_poses()
    algebraic = algebraic_check(arm, kinetic)
    print("poses", json.dumps(report), flush=True)
    print("algebraic", json.dumps(algebraic), flush=True)
    results = {}
    for loaded in (False, True):
        directory, summary, _ = execute(loaded, kind="self_check")
        errors = []
        for pose in summary["poses"]:
            errors.append(dict(
                pose=pose["pose"],
                object3=pose["object3"]["error_norm"],
                object4=pose["object4"]["error_norm"],
                sliding=pose["object4"]["sliding_counts"],
                eigenvalue=pose["object4"]["min_eigenvalue"]))
        results["loaded" if loaded else "empty"] = dict(directory=str(directory), poses=errors)
        print(json.dumps(results["loaded" if loaded else "empty"], indent=2), flush=True)
    empty_errors = [item["object4"] for item in results["empty"]["poses"]]
    loaded_errors = [item["object4"] for item in results["loaded"]["poses"]]
    loaded_static = [item["object3"] for item in results["loaded"]["poses"]]
    # A hold after a move stops inside the static-friction band, so the
    # Jacobian-only wrench is not zero even with no payload. The sliding
    # estimate is the one that must recover the known tip wrench.
    if any(error is None or error > 1e-6 for error in empty_errors + loaded_errors):
        raise SystemExit("simulation friction-compensated wrench is not exact")
    if any(error is None or error < 0.3 for error in loaded_static):
        raise SystemExit("loaded static Jacobian solve unexpectedly saw the whole weight")
    print("self-check passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="algebraic identity and both simulations")
    args = parser.parse_args()
    if args.check:
        self_check()
    else:
        serve()


if __name__ == "__main__":
    main()
