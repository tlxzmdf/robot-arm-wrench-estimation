#!/usr/bin/env python3
"""Static-hold tool wrench on the real arm only.

The arm moves once to a fixed pose and stays there. Six buttons mark the
session and repeated empty or loaded windows. Each sample solves the Jacobian
wrench and a second wrench that subtracts kinetic friction along sign(g - tau).
That sign rule exists only in this script. It does not change the live wrench
node, the compare experiment, or the friction table.

The script never arms or disarms the bridge, never publishes while another
command publisher exists, and never commands joint 5 above 0.1 rad.
"""

from __future__ import annotations

import argparse
import json
import queue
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
GRAVITY_ACCEL = 9.80665
PUBLISH_RATE = 100.0
MOVE_FLOOR = 5.0
GOTO_SPEED = 0.30
KP = np.array([60.0, 60.0, 60.0, 2.5, 2.5, 2.5])
KD = np.array([2.2, 2.2, 2.2, 0.45, 0.45, 0.45])
RATED = np.array([9.0, 9.0, 9.0, 1.6, 1.6, 1.6])
LOWER = np.array([-4.0, -3.14, -1.65, -4.0, -2.0, -4.0])
UPPER = np.array([4.0, 1.60, 1.57, 4.0, 2.0, 4.0])
POSE = np.array([0.014, 0.582, -0.785, -1.0, -0.5, -0.002])
ERR_ABORT = 0.20
SPEED_ABORT = 2.0
SINGULAR_THRESHOLD = 0.05
LAMBDA_MIN = 0.0
LAMBDA_SINGULAR = 0.08
FEEDBACK_TIMEOUT = 0.5
SIGN_RULE = "sign(g-tau)"
HOST = "127.0.0.1"
PORT = 8767

ROOT = Path("/root/first_genration_arm_controllers_plus")
DATA_ROOT = ROOT / "data" / "static_hold_wrench"
FRICTION_PATH = ROOT / "data" / "friction_ident" / "friction_ident.json"
URDF_FALLBACK = (
    ROOT / "install" / "a_l1_description" / "share" / "a_l1_description" / "urdf" / "a_l1_sim.urdf")

PAGE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>静止构型末端力</title>
<style>
  body { font-family: sans-serif; margin: 2rem auto; max-width: 60rem; background: #111; color: #eee; }
  button { font-size: 1.05rem; padding: 0.75rem 1rem; margin: 0.35rem 0.5rem 0.35rem 0; cursor: pointer; }
  button:disabled { opacity: 0.4; cursor: not-allowed; }
  .ready { color: #8d8; }
  .blocked { color: #f88; }
  .row { margin: 0.4rem 0 1rem; }
  table { border-collapse: collapse; width: 100%; font-size: 0.92rem; }
  th, td { border-bottom: 1px solid #333; padding: 0.35rem 0.4rem; text-align: left; vertical-align: top; }
  code { color: #ddd; }
  p { line-height: 1.5; }
</style>
</head>
<body>
<h1>静止构型末端力</h1>
<p>只收实机数据。开始后机械臂移动到 <code id="pose"></code> 并保持。稳住以后再标记无负载或有负载，可以反复加、取。有负载按 442.2 g。不要去按 8765 上的按钮。</p>
<p id="ready" class="blocked">正在读取机械臂状态…</p>
<div class="row">
  <button id="start">开始全部测试</button>
  <button id="stop">结束全部测试</button>
</div>
<div class="row">
  <button id="empty-start">无负载开始计算</button>
  <button id="empty-end">无负载结束计算</button>
</div>
<div class="row">
  <button id="loaded-start">有负载开始计算</button>
  <button id="loaded-end">有负载结束计算</button>
</div>
<pre id="status">正在连接…</pre>
<table>
  <thead>
    <tr><th>区间</th><th>标签</th><th>样本</th><th>纯雅可比平均</th><th>动摩擦平均</th><th>误差范数</th></tr>
  </thead>
  <tbody id="segments"></tbody>
</table>
<script>
document.getElementById('pose').textContent = '[0.014, 0.582, -0.785, -1, -0.5, -0.002]';
function fmt(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—';
  return Number(value).toFixed(3);
}
function vec(values) {
  if (!values) return '—';
  return values.map(fmt).join('  ');
}
async function post(url, confirmText) {
  if (confirmText && !confirm(confirmText)) return;
  const response = await fetch(url, {method: 'POST'});
  const body = await response.json();
  if (!response.ok) document.getElementById('status').textContent = body.message || '请求失败';
}
document.getElementById('start').onclick = () => post('/session/start', '机械臂会移动到指定构型并保持。桥需要已经使能。');
document.getElementById('stop').onclick = () => post('/session/stop', '结束记录并停止关节命令。桥保持使能。');
document.getElementById('empty-start').onclick = () => post('/segment/empty/start', '确认末端现在没有负载。');
document.getElementById('loaded-start').onclick = () => post('/segment/loaded/start', '确认 442.2 g 负载已经加在末端。');
document.getElementById('empty-end').onclick = () => post('/segment/empty/end');
document.getElementById('loaded-end').onclick = () => post('/segment/loaded/end');
function apply(body) {
  const idle = body.mode === 'idle';
  const hold = body.mode === 'hold';
  const seg = body.segment_label || '';
  document.getElementById('start').disabled = !idle || !body.ready;
  document.getElementById('stop').disabled = idle;
  document.getElementById('empty-start').disabled = !hold || Boolean(seg);
  document.getElementById('empty-end').disabled = !hold || seg !== 'empty';
  document.getElementById('loaded-start').disabled = !hold || Boolean(seg);
  document.getElementById('loaded-end').disabled = !hold || seg !== 'loaded';
  const ready = document.getElementById('ready');
  ready.textContent = body.ready_text || '';
  ready.className = body.ready && idle ? 'ready' : 'blocked';
  const lines = [
    body.position ? ('当前关节  ' + vec(body.position)) : '',
    body.message || '',
    body.segment_label ? ('当前区间: ' + (body.segment_label === 'loaded' ? '有负载' : '无负载') + '  ' + body.segment_samples + ' 拍') : '',
    body.latest_jacobian ? ('纯雅可比  ' + vec(body.latest_jacobian)) : '',
    body.latest_kinetic ? ('动摩擦    ' + vec(body.latest_kinetic)) : '',
    body.directory ? ('数据: ' + body.directory) : '',
    body.error ? ('错误: ' + body.error) : ''
  ];
  document.getElementById('status').textContent = lines.filter(Boolean).join('\\n');
  const tbody = document.getElementById('segments');
  tbody.innerHTML = '';
  (body.segments || []).forEach((item) => {
    const row = document.createElement('tr');
    const cells = [
      item.id,
      item.label === 'loaded' ? '有负载' : '无负载',
      item.count,
      vec(item.jacobian_mean),
      vec(item.kinetic_mean),
      '雅可比 ' + fmt(item.jacobian_error_norm) + ' / 动摩擦 ' + fmt(item.kinetic_error_norm)
    ];
    cells.forEach((text) => {
      const cell = document.createElement('td');
      cell.textContent = text;
      row.appendChild(cell);
    });
    tbody.appendChild(row);
  });
}
async function poll() {
  const response = await fetch('/status');
  apply(await response.json());
}
setInterval(poll, 500);
poll();
</script>
</body>
</html>
"""


class PreflightError(RuntimeError):
    pass


class RunningStat:
    def __init__(self):
        self.n = 0
        self.mean = np.zeros(N)
        self.m2 = np.zeros(N)

    def add(self, sample):
        value = np.asarray(sample, float)
        self.n += 1
        delta = value - self.mean
        self.mean = self.mean + delta / self.n
        self.m2 = self.m2 + delta * (value - self.mean)

    def std(self):
        if self.n <= 0:
            return np.zeros(N)
        return np.sqrt(self.m2 / self.n)


def as_list(value):
    return np.asarray(value, float).reshape(-1).tolist()


def truth_wrench(loaded):
    wrench = np.zeros(N)
    if loaded:
        wrench[2] = -MASS_KG * GRAVITY_ACCEL
    return wrench


def move_duration(start, goal):
    distance = float(np.max(np.abs(np.asarray(goal, float) - np.asarray(start, float))))
    return max(MOVE_FLOOR, 1.875 * distance / GOTO_SPEED)


def quintic(progress):
    progress = min(max(float(progress), 0.0), 1.0)
    shaped = 10 * progress ** 3 - 15 * progress ** 4 + 6 * progress ** 5
    derivative = 30 * progress * progress * (1.0 - progress) ** 2
    return shaped, derivative


def clamp_command(position):
    position = np.minimum(np.maximum(np.asarray(position, float), LOWER + 0.02), UPPER - 0.02)
    position[JOINT5] = min(float(position[JOINT5]), JOINT5_HI)
    return position


def load_kinetic(path=FRICTION_PATH):
    data = json.loads(Path(path).read_text())
    kinetic = np.zeros(N)
    for item in data["kinetic"]:
        if item.get("ok") and item.get("fd") is not None:
            kinetic[int(item["joint"]) - 1] = float(item["fd"])
    if np.any(kinetic <= 0.0):
        raise RuntimeError(f"friction table {path} is missing a kinetic value")
    return kinetic


def urdf_path():
    try:
        from ament_index_python.packages import get_package_share_directory
        return str(Path(get_package_share_directory("a_l1_description")) / "urdf" / "a_l1_sim.urdf")
    except Exception:
        return str(URDF_FALLBACK)


def solve_wrench(jacobian, rhs):
    """Solve J^T f = rhs with the same damping rule as environmentWrench."""
    left, singular, right = np.linalg.svd(np.asarray(jacobian, float), full_matrices=True)
    rhs = np.asarray(rhs, float)
    gain = np.zeros(N)
    for axis, sigma in enumerate(singular):
        lam = LAMBDA_SINGULAR if sigma < SINGULAR_THRESHOLD else LAMBDA_MIN
        denominator = sigma * sigma + lam * lam
        modal = float(right[axis] @ rhs)
        gain[axis] = sigma / denominator * modal if denominator > 0.0 else 0.0
    return left @ gain


def wrench_pair(jacobian, torque, gravity, kinetic):
    """Jacobian solve, and the same solve after subtracting fd along sign(g-tau)."""
    residual = np.asarray(gravity, float) - np.asarray(torque, float)
    sign = np.sign(residual)
    kinetic_residual = residual - np.asarray(kinetic, float) * sign
    return (
        solve_wrench(jacobian, residual),
        solve_wrench(jacobian, kinetic_residual),
        residual,
        kinetic_residual,
        sign,
    )


class ArmModel:
    def __init__(self, path=None):
        self.model = pin.buildModelFromUrdf(path or urdf_path())
        self.data = self.model.createData()
        self.tool = self.model.getFrameId("tool")
        if self.tool >= len(self.model.frames) or self.model.nq != N:
            raise RuntimeError("URDF does not contain six joints and a tool frame")

    def gravity(self, position):
        return np.asarray(
            pin.computeGeneralizedGravity(self.model, self.data, np.asarray(position, float)),
            float).reshape(N)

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
        orientation = [
            float(quaternion.x), float(quaternion.y), float(quaternion.z), float(quaternion.w)]
        gravity = self.gravity(position)
        return jacobian, singular, translation, orientation, gravity


def joint_index(message):
    if message.name and all(name in message.name for name in NAMES):
        return [message.name.index(name) for name in NAMES]
    if len(message.position) >= N:
        return list(range(N))
    return None


def summarize_segment(segment, closed_by):
    loaded = segment["label"] == "loaded"
    truth = truth_wrench(loaded)
    jacobian = segment["jacobian"]
    kinetic = segment["kinetic"]
    jacobian_error = None if jacobian.n == 0 else float(np.linalg.norm(jacobian.mean - truth))
    kinetic_error = None if kinetic.n == 0 else float(np.linalg.norm(kinetic.mean - truth))
    return dict(
        id=segment["id"],
        label=segment["label"],
        loaded=loaded,
        closed_by=closed_by,
        t_start=segment["t_start"],
        t_end=segment["t_end"],
        duration_s=segment["t_end"] - segment["t_start"],
        count=jacobian.n,
        truth=as_list(truth),
        jacobian_mean=None if jacobian.n == 0 else as_list(jacobian.mean),
        jacobian_std=None if jacobian.n == 0 else as_list(jacobian.std()),
        kinetic_mean=None if kinetic.n == 0 else as_list(kinetic.mean),
        kinetic_std=None if kinetic.n == 0 else as_list(kinetic.std()),
        jacobian_error_norm=jacobian_error,
        kinetic_error_norm=kinetic_error,
        jacobian_fz_error=None if jacobian.n == 0 else float(jacobian.mean[2] - truth[2]),
        kinetic_fz_error=None if kinetic.n == 0 else float(kinetic.mean[2] - truth[2]),
    )


class App:
    def __init__(self, kinetic, pose_info):
        self.kinetic = np.asarray(kinetic, float)
        self.pose_info = pose_info
        self.arm = ArmModel()
        self.lock = threading.Lock()
        self.requests = queue.Queue()
        self.stop_thread = threading.Event()
        self.mode = "idle"
        self.pending_start = False
        self.cancel = False
        self.message = "等待开始。"
        self.error = ""
        self.directory = None
        self.writer = None
        self.segments = []
        self.segment = None
        self.segment_seq = 0
        self.sample_count = 0
        self.latest_jacobian = None
        self.latest_kinetic = None
        self.ready = False
        self.ready_text = "正在读取机械臂状态…"
        self.bridge = ""
        self.position = None
        self.joint5 = None
        self.fresh = False
        self.other_publishers = 0
        self.node = None
        self.publisher = None
        self.move_origin = None
        self.move_t0 = 0.0
        self.move_duration = 0.0
        self.next_publish = 0.0
        self.next_publisher_check = 0.0
        self.thread = None

    def start_ros(self):
        self.thread = threading.Thread(target=self._ros_loop, name="static-hold-ros", daemon=True)
        self.thread.start()

    def stop_ros(self):
        self.stop_thread.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def snapshot(self):
        with self.lock:
            segment_label = None if self.segment is None else self.segment["label"]
            segment_samples = 0 if self.segment is None else self.segment["jacobian"].n
            mode = "starting" if self.mode == "idle" and self.pending_start else self.mode
            return dict(
                mode=mode,
                ready=self.ready,
                ready_text=self.ready_text,
                bridge=self.bridge,
                joint5=self.joint5,
                fresh=self.fresh,
                publishers=self.other_publishers,
                message=self.message,
                position=self.position,
                error=self.error,
                directory=None if self.directory is None else str(self.directory),
                segment_label=segment_label,
                segment_samples=segment_samples,
                sample_count=self.sample_count,
                latest_jacobian=self.latest_jacobian,
                latest_kinetic=self.latest_kinetic,
                segments=list(self.segments),
                sigma_min=self.pose_info["sigma_min"],
                pose=as_list(POSE),
            )

    def request_start(self):
        with self.lock:
            if self.mode != "idle" or self.pending_start:
                self.message = "实验已经在进行"
                return False, self.message
            self.pending_start = True
            self.cancel = False
            self.error = ""
        self.requests.put("start")
        return True, "正在移动到构型"

    def request_stop(self):
        with self.lock:
            if self.mode == "idle" and not self.pending_start:
                self.message = "没有正在进行的测试"
                return False, self.message
            self.cancel = True
        self.requests.put("stop")
        return True, "正在结束"

    def request_segment(self, label, action):
        with self.lock:
            if self.mode != "hold":
                self.message = "还没有在构型上稳住"
                return False, self.message
            if action == "start":
                if self.segment is not None:
                    current = "有负载" if self.segment["label"] == "loaded" else "无负载"
                    self.message = f"当前区间是{current}，请先结束它"
                    return False, self.message
            elif self.segment is None or self.segment["label"] != label:
                if self.segment is None:
                    self.message = "没有正在计算的区间"
                    return False, self.message
                current = "有负载" if self.segment["label"] == "loaded" else "无负载"
                self.message = f"当前区间是{current}，请按对应的结束计算"
                return False, self.message
        self.requests.put(("segment", label, action))
        return True, "已记录"

    def _ros_loop(self):
        import rclpy
        from a_l1_msgs.msg import Al1JointCommand
        from rclpy.node import Node
        from rclpy.qos import (
            DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data)
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String

        self.Al1JointCommand = Al1JointCommand
        self.sensor_qos = qos_profile_sensor_data
        node = Node("static_hold_wrench")
        self.node = node
        state = {"bridge": "", "q": None, "v": None, "tau": None, "last_rx": 0.0}

        def on_arm(message):
            state["bridge"] = message.data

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
            state["q"] = position
            state["v"] = velocity
            state["tau"] = effort
            state["last_rx"] = time.monotonic()

        state_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(JointState, "/joint_states", on_joint, qos_profile_sensor_data)
        # The bridge publishes its state only when it changes. A subscriber that
        # misses that one latched sample would otherwise stay blank, so retry the
        # subscription until the current state arrives.
        state_sub = {"handle": None, "next_retry": time.monotonic() + 0.4, "tries": 0}

        def subscribe_state():
            if state_sub["handle"] is not None:
                node.destroy_subscription(state_sub["handle"])
            state_sub["handle"] = node.create_subscription(
                String, "/a_l1_real_robot/state", on_arm, state_qos)

        subscribe_state()
        self._state = state
        while not self.stop_thread.is_set():
            spinning = self.mode != "idle"
            rclpy.spin_once(node, timeout_sec=0.002 if spinning else 0.05)
            if (
                not state["bridge"] and state["last_rx"] and
                time.monotonic() >= state_sub["next_retry"] and state_sub["tries"] < 8
            ):
                state_sub["tries"] += 1
                state_sub["next_retry"] = time.monotonic() + 0.4
                subscribe_state()
            self._drain()
            if self.mode != "idle":
                try:
                    self._control()
                except Exception as error:
                    self._abort(str(error))
            self._refresh_status()
        self._shutdown_motion("stop")
        node.destroy_node()
        self.node = None

    def _drain(self):
        while True:
            try:
                item = self.requests.get_nowait()
            except queue.Empty:
                return
            try:
                if item == "start":
                    self._begin()
                elif item == "stop":
                    self._shutdown_motion("stop")
                else:
                    _, label, action = item
                    self._apply_segment(label, action)
            except Exception as error:
                self._abort(f"{error}\n{traceback.format_exc()}")

    def _measured(self):
        state = self._state
        fresh = bool(state["last_rx"] and time.monotonic() - state["last_rx"] <= FEEDBACK_TIMEOUT)
        return state["q"], state["v"], state["tau"], state["bridge"], fresh

    def _begin(self):
        with self.lock:
            if self.cancel or self.mode != "idle":
                self.pending_start = False
                self.cancel = False
                return
        try:
            self._wait_until_ready()
        except PreflightError as error:
            with self.lock:
                self.pending_start = False
                self.cancel = False
                self.error = str(error)
                self.message = str(error)
            return
        with self.lock:
            if self.cancel:
                self.pending_start = False
                self.cancel = False
                self.message = "启动已取消"
                return
        position, _, _, _, _ = self._measured()
        self.publisher = self.node.create_publisher(
            self.Al1JointCommand, "/a_l1/joint_command", self.sensor_qos)
        try:
            self._open_directory()
        except Exception:
            self.node.destroy_publisher(self.publisher)
            self.publisher = None
            raise
        with self.lock:
            self.pending_start = False
            self.cancel = False
            self.error = ""
            self.mode = "move"
            self.move_origin = position.copy()
            self.move_t0 = time.monotonic()
            self.move_duration = move_duration(position, POSE)
            self.next_publish = 0.0
            self.next_publisher_check = time.monotonic() + 0.2
            self.sample_count = 0
            self.latest_jacobian = None
            self.latest_kinetic = None
            self.segments = []
            self.segment = None
            self.segment_seq = 0
            self.message = "正在移动到构型"

    def _wait_until_ready(self):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            position, _, _, bridge, fresh = self._measured()
            if fresh and bridge == "ARMED" and position is not None:
                break
            import rclpy
            rclpy.spin_once(self.node, timeout_sec=0.05)
        else:
            _, _, _, bridge, fresh = self._measured()
            if bridge != "ARMED":
                raise PreflightError(
                    f"桥现在是{bridge or '没有状态'}。请先让机械臂保持使能，本程序不会自行使能。")
            raise PreflightError("没有新的关节状态，请确认硬件桥正在发布 /joint_states。")
        publishers = self.node.get_publishers_info_by_topic("/a_l1/joint_command")
        if publishers:
            raise PreflightError("已经有别的程序在发布关节命令，这次没有启动。")
        position, _, _, _, _ = self._measured()
        if float(position[JOINT5]) > JOINT5_HI:
            raise PreflightError(
                f"关节 5 在 {float(position[JOINT5]):+.3f} rad，高于 {JOINT5_HI:.2f} rad，不能开始。")
        if float(POSE[JOINT5]) > JOINT5_HI:
            raise PreflightError("目标构型的关节 5 超过上限。")

    def _open_directory(self):
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        directory = DATA_ROOT / stamp
        directory.mkdir(parents=True, exist_ok=False)
        meta = dict(
            kind="static_hold_wrench",
            pose=as_list(POSE),
            mass_kg=MASS_KG,
            gravity_accel=GRAVITY_ACCEL,
            truth_empty=as_list(truth_wrench(False)),
            truth_loaded=as_list(truth_wrench(True)),
            kinetic_friction=as_list(self.kinetic),
            sign_rule=SIGN_RULE,
            friction_note=(
                "Every sample solves J^T f = (g - tau) - fd * sign(g - tau). "
                "sign(0) = 0. There is no dead zone and static friction is not used. "
                "This estimate is local to static_hold_wrench.py."),
            kp=as_list(KP),
            kd=as_list(KD),
            joint5_hi=JOINT5_HI,
            publish_rate=PUBLISH_RATE,
            singular_threshold=SINGULAR_THRESHOLD,
            lambda_min=LAMBDA_MIN,
            lambda_singular=LAMBDA_SINGULAR,
            friction_file=str(FRICTION_PATH),
            sigma_at_pose=self.pose_info["singular"],
            sigma_min_at_pose=self.pose_info["sigma_min"],
            tool_translation_at_pose=self.pose_info["translation"],
            started_at=datetime.now().isoformat(timespec="seconds"),
        )
        (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        (directory / "segments.json").write_text("[]\n")
        self.directory = directory
        self.writer = (directory / "samples.jsonl").open("w")

    def _command(self, position, velocity):
        position = clamp_command(position)
        velocity = np.asarray(velocity, float)
        measured, _, _, _, _ = self._measured()
        gravity = np.clip(self.arm.gravity(measured), -RATED, RATED)
        message = self.Al1JointCommand()
        message.header.stamp = self.node.get_clock().now().to_msg()
        message.q_des = [float(value) for value in position]
        message.dq_des = [float(value) for value in velocity]
        message.kp = [float(value) for value in KP]
        message.kd = [float(value) for value in KD]
        message.tau_ff = [float(value) for value in gravity]
        self.publisher.publish(message)
        return position, velocity, gravity

    def _reference(self, elapsed):
        if self.mode == "move":
            progress = min(elapsed / self.move_duration, 1.0)
            shaped, derivative = quintic(progress)
            delta = POSE - self.move_origin
            position = self.move_origin + shaped * delta
            velocity = derivative * delta / self.move_duration
            return position, velocity
        return POSE.copy(), np.zeros(N)

    def _control(self):
        if self.publisher is None:
            return
        now = time.monotonic()
        position, velocity, torque, bridge, fresh = self._measured()
        if bridge == "FAULT":
            raise RuntimeError("桥进入 FAULT，已停在当前姿态。")
        if bridge in ("DISARMED", "DISARMING"):
            raise RuntimeError(f"桥变成 {bridge}，已停止发命令。")
        if not fresh or position is None or torque is None:
            raise RuntimeError("关节反馈中断，已停在当前姿态。")
        if now >= self.next_publisher_check:
            others = len(self.node.get_publishers_info_by_topic("/a_l1/joint_command"))
            self.next_publisher_check = now + 0.2
            if others > 1:
                raise RuntimeError("出现了另一个关节命令发布者，已停止发命令。")
        if self.mode == "move" and now - self.move_t0 >= self.move_duration:
            with self.lock:
                self.mode = "hold"
                self.message = "已在构型上保持。可以标记无负载或有负载。"
        if now < self.next_publish:
            return
        elapsed = now - self.move_t0
        q_des, dq_des = self._reference(elapsed)
        q_cmd, dq_cmd, tau_ff = self._command(q_des, dq_des)
        self.next_publish = now + 1.0 / PUBLISH_RATE
        if self.next_publish < now - 0.02:
            self.next_publish = now + 1.0 / PUBLISH_RATE
        error = np.abs(position - q_cmd)
        if float(error.max()) > ERR_ABORT:
            joint = int(error.argmax()) + 1
            raise RuntimeError(f"关节 {joint} 跟踪误差 {float(error.max()):.3f} rad，已停在当前姿态。")
        if velocity is not None and float(np.max(np.abs(velocity))) > SPEED_ABORT:
            raise RuntimeError(f"关节速度 {float(np.max(np.abs(velocity))):.2f} rad/s，已停在当前姿态。")
        if self.mode == "move":
            remaining = max(0.0, self.move_duration - elapsed)
            with self.lock:
                self.message = f"正在移动到构型，约 {remaining:.0f} 秒"
            return
        self._log_hold(position, velocity, torque, q_cmd, dq_cmd, tau_ff, bridge)

    def _log_hold(self, position, velocity, torque, q_cmd, dq_cmd, tau_ff, bridge):
        jacobian, singular, translation, orientation, gravity = self.arm.observe(position)
        plain, compensated, residual, kinetic_residual, sign = wrench_pair(
            jacobian, torque, gravity, self.kinetic)
        with self.lock:
            segment_id = None
            segment_label = None
            if self.segment is not None:
                self.segment["jacobian"].add(plain)
                self.segment["kinetic"].add(compensated)
                segment_id = self.segment["id"]
                segment_label = self.segment["label"]
            self.sample_count += 1
            sample_count = self.sample_count
            self.latest_jacobian = as_list(plain)
            self.latest_kinetic = as_list(compensated)
            writer = self.writer
        if writer is None:
            return
        sample = dict(
            t=time.time(),
            sample=sample_count,
            phase="保持",
            segment_id=segment_id,
            segment_label=segment_label,
            q=as_list(position),
            dq=as_list(velocity),
            tau=as_list(torque),
            q_des=as_list(q_cmd),
            dq_des=as_list(dq_cmd),
            kp=as_list(KP),
            kd=as_list(KD),
            tau_ff=as_list(tau_ff),
            gravity=as_list(gravity),
            jacobian=np.asarray(jacobian, float).tolist(),
            singular=as_list(singular),
            tool_translation=as_list(translation),
            tool_orientation_xyzw=orientation,
            rhs_jacobian=as_list(residual),
            rhs_kinetic=as_list(kinetic_residual),
            friction_sign=as_list(sign),
            wrench_jacobian=as_list(plain),
            wrench_kinetic=as_list(compensated),
            bridge_state=bridge,
        )
        writer.write(json.dumps(sample) + "\n")
        writer.flush()

    def _apply_segment(self, label, action):
        with self.lock:
            if self.mode != "hold":
                self.message = "还没有在构型上稳住"
                return
            if action == "start":
                if self.segment is not None:
                    return
                self.segment_seq += 1
                self.segment = dict(
                    id=self.segment_seq,
                    label=label,
                    t_start=time.time(),
                    jacobian=RunningStat(),
                    kinetic=RunningStat(),
                )
                name = "有负载" if label == "loaded" else "无负载"
                self.message = f"正在计算：{name}"
                return
            if self.segment is None or self.segment["label"] != label:
                return
            self._close_segment_locked("button")
            self._write_segments_locked()
            self.message = "区间已结束。可以标记下一次无负载或有负载。"

    def _close_segment_locked(self, closed_by):
        if self.segment is None:
            return
        self.segment["t_end"] = time.time()
        self.segments.append(summarize_segment(self.segment, closed_by))
        self.segment = None

    def _write_segments_locked(self):
        if self.directory is None:
            return
        target = self.directory / "segments.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.segments, indent=2) + "\n")
        temporary.replace(target)

    def _shutdown_motion(self, closed_by):
        with self.lock:
            active = self.mode != "idle" or self.publisher is not None or self.writer is not None
            if not active and not self.pending_start:
                self.cancel = False
                return
            self._close_segment_locked(closed_by)
            self._write_segments_locked()
            writer = self.writer
            self.writer = None
            self.mode = "idle"
            self.pending_start = False
            self.cancel = False
            if self.error:
                self.message = self.error
            else:
                self.message = "已结束。桥保持使能，命令已停止。"
        if writer is not None:
            writer.close()
        if self.publisher is not None and self.node is not None:
            self.node.destroy_publisher(self.publisher)
            self.publisher = None

    def _abort(self, text):
        with self.lock:
            self.error = text.splitlines()[0][:500]
        self._shutdown_motion("abort")
        with self.lock:
            self.message = self.error

    def _refresh_status(self):
        position, _, _, bridge, fresh = self._measured()
        joint5 = None if position is None else float(position[JOINT5])
        publishers = 0
        if self.mode == "idle" and self.node is not None:
            publishers = len(self.node.get_publishers_info_by_topic("/a_l1/joint_command"))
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
        parts.append(f"构型最小奇异值 {self.pose_info['sigma_min']:.3f}")
        if self.mode == "idle" and ready:
            parts.append("可以开始")
        elif self.mode == "move":
            ready = False
        elif self.mode == "hold":
            ready = False
        text = "；".join(parts)
        with self.lock:
            self.bridge = bridge
            self.position = None if position is None else as_list(position)
            self.joint5 = joint5
            self.fresh = fresh
            self.other_publishers = publishers
            if self.pending_start and self.mode == "idle":
                self.ready = False
                self.ready_text = "正在启动；" + text
            elif self.mode == "idle":
                self.ready = ready
                self.ready_text = text
            else:
                self.ready = False
                phase = "正在移动" if self.mode == "move" else "正在保持"
                self.ready_text = phase + "；" + text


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
        path = self.path.split("?", 1)[0]
        if path == "/session/start":
            ok, message = self.app.request_start()
        elif path == "/session/stop":
            ok, message = self.app.request_stop()
        elif path == "/segment/empty/start":
            ok, message = self.app.request_segment("empty", "start")
        elif path == "/segment/empty/end":
            ok, message = self.app.request_segment("empty", "end")
        elif path == "/segment/loaded/start":
            ok, message = self.app.request_segment("loaded", "start")
        elif path == "/segment/loaded/end":
            ok, message = self.app.request_segment("loaded", "end")
        else:
            self._send(404, json.dumps(dict(ok=False, message="unknown")), "application/json")
            return
        self._send(200 if ok else 409, json.dumps(dict(ok=ok, message=message)), "application/json")


class ReuseServer(ThreadingHTTPServer):
    allow_reuse_address = True


def pose_report(arm):
    if float(POSE[JOINT5]) > JOINT5_HI:
        raise RuntimeError("target joint 5 is above the command limit")
    _, singular, translation, _, _ = arm.observe(POSE)
    return dict(
        sigma_min=float(singular.min()),
        singular=as_list(singular),
        translation=as_list(translation),
    )


def self_check():
    kinetic = load_kinetic()
    arm = ArmModel()
    info = pose_report(arm)
    jacobian, singular, _, _, gravity = arm.observe(POSE)
    plain, compensated, residual, kinetic_residual, sign = wrench_pair(
        jacobian, gravity, gravity, kinetic)
    if np.linalg.norm(plain) > 1e-9 or np.linalg.norm(compensated) > 1e-9:
        raise SystemExit("zero residual did not produce a zero wrench")
    if np.any(sign != 0.0) or np.any(kinetic_residual != 0.0):
        raise SystemExit("zero residual changed the kinetic sign")
    rhs = np.array([0.2, -0.3, 0.5, -0.1, 0.4, -0.2])
    torque = gravity - rhs
    solved = solve_wrench(jacobian, rhs)
    plain, compensated, residual, kinetic_residual, sign = wrench_pair(
        jacobian, torque, gravity, kinetic)
    if np.linalg.norm(plain - solved) > 1e-9:
        raise SystemExit("Jacobian solve does not match the direct residual")
    if np.linalg.norm(residual - rhs) > 1e-12:
        raise SystemExit("residual is not g - tau")
    expected_sign = np.sign(rhs)
    expected_kinetic = rhs - kinetic * expected_sign
    if np.linalg.norm(sign - expected_sign) > 0.0 or np.linalg.norm(kinetic_residual - expected_kinetic) > 1e-12:
        raise SystemExit("kinetic residual is not (g - tau) - fd * sign(g - tau)")
    direct = solve_wrench(jacobian, expected_kinetic)
    if np.linalg.norm(compensated - direct) > 1e-9:
        raise SystemExit("kinetic wrench does not match the subtracted residual")
    rhs[2] = 0.0
    torque = gravity - rhs
    _, _, _, kinetic_residual, sign = wrench_pair(jacobian, torque, gravity, kinetic)
    if sign[2] != 0.0 or abs(kinetic_residual[2]) > 1e-12:
        raise SystemExit("an exact zero component was still changed")
    started = time.perf_counter()
    for _ in range(100):
        observed = arm.observe(POSE)
        wrench_pair(observed[0], torque, observed[4], kinetic)
    elapsed_ms = (time.perf_counter() - started) * 10.0
    print(
        f"pose sigma_min {info['sigma_min']:.4f} tool {np.round(info['translation'], 4).tolist()}",
        flush=True)
    print(f"fd {kinetic.tolist()}", flush=True)
    print(f"observe+solve {elapsed_ms:.2f} ms per call", flush=True)
    if elapsed_ms > 8.0:
        raise SystemExit("wrench evaluation is too slow for 100 Hz")
    stat = RunningStat()
    stat.add(np.ones(N))
    stat.add(np.ones(N) * 3.0)
    if abs(stat.mean[0] - 2.0) > 1e-12 or abs(stat.std()[0] - 1.0) > 1e-12:
        raise SystemExit("segment mean or standard deviation is wrong")
    print("self-check passed", flush=True)


def serve():
    import rclpy
    kinetic = load_kinetic()
    info = pose_report(ArmModel())
    print(f"pose sigma_min {info['sigma_min']:.4f}", flush=True)
    print(f"fd {np.round(kinetic, 4).tolist()}", flush=True)
    print(f"open http://{HOST}:{PORT}", flush=True)
    server = ReuseServer((HOST, PORT), Handler)
    rclpy.init()
    app = App(kinetic, info)
    Handler.app = app
    app.start_ros()
    try:
        server.serve_forever()
    finally:
        app.stop_ros()
        server.server_close()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the static kinetic formula only")
    args = parser.parse_args()
    if args.check:
        self_check()
    else:
        serve()


if __name__ == "__main__":
    main()
