#!/usr/bin/env python3
"""Empty-load gravity, friction, and bias compensation.

Each button press runs the next unfinished single-joint sweep: both
directions, three speeds, two repeats. The fit uses each steady sample's
measured joint velocity, not the commanded speed. Gravity, bias, Coulomb
friction, and viscous friction are estimated together. The result is used only
by this script. It does not change the live wrench node or earlier experiments.

The script never arms or disarms the bridge, never publishes while another
command publisher exists, and never commands joint 5 above 0.1 rad.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import shutil
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import lsq_linear

N = 6
NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
JOINT5 = 4
JOINT5_HI = 0.10
PUBLISH_RATE = 100.0
MOVE_FLOOR = 2.5
GOTO_SPEED = 0.30
ACCEL = 0.30
SPEEDS = (0.06, 0.12, 0.24)
REPEATS = 2
KP = np.array([60.0, 60.0, 60.0, 2.5, 2.5, 2.5])
KD = np.array([2.2, 2.2, 2.2, 0.45, 0.45, 0.45])
RATED = np.array([9.0, 9.0, 9.0, 1.6, 1.6, 1.6])
LOWER = np.array([-4.0, -3.14, -1.65, -4.0, -2.0, -4.0])
UPPER = np.array([4.0, 1.60, 1.57, 4.0, 2.0, 4.0])
STROKE = np.array([1.0, 0.70, 0.70, 0.80, 0.70, 0.60])
POSTURES = np.array([
    [0.014, 0.582, -0.785, -1.0, -0.50, -0.002],
    [-0.30, 0.90, -0.55, 1.10, -1.20, -0.15],
    [0.45, 0.30, -1.15, 0.20, -0.85, 0.30],
], dtype=float)
ERR_ABORT = 0.20
SPEED_ABORT = 2.0
FEEDBACK_TIMEOUT = 0.5
VELOCITY_MIN = 0.03
BIN = 0.04
HOLD_POSTURE = 2
HOLD_SPEED = 0.24
SPEED_TRACK = 0.35
MEDIAN_TRACK = 0.25
RIDGE = 1e-4
HUBER_SCALE = 0.05
ACCEPT_RMSE = 0.50
N_H = 3 * N
N_PARAM = N_H + 3 * N
GRAVITY_RATIO_MAX = 0.75
HOST = "127.0.0.1"
PORT = 8769

ROOT = Path("/root/first_genration_arm_controllers_plus")
DATA_ROOT = ROOT / "data" / "empty_compensation"
LOG_DIR = DATA_ROOT / "logs"
URDF_FALLBACK = (
    ROOT / "install" / "a_l1_description" / "share" / "a_l1_description" / "urdf" / "a_l1_sim.urdf")
MOMENT_COLUMNS = tuple(
    index for body in range(N) for index in (10 * body + 1, 10 * body + 2, 10 * body + 3))

PAGE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>空载动力学补偿</title>
<style>
  body { font-family: sans-serif; margin: 2rem auto; max-width: 60rem; background: #111; color: #eee; }
  button { font-size: 1.05rem; padding: 0.75rem 1rem; margin: 0.35rem 0.5rem 0.35rem 0; cursor: pointer; }
  button:disabled { opacity: 0.4; cursor: not-allowed; }
  .ready { color: #8d8; }
  .blocked { color: #f88; }
  pre { white-space: pre-wrap; font-size: 0.95rem; line-height: 1.45; }
  p { line-height: 1.5; }
</style>
</head>
<body>
<h1>空载动力学补偿</h1>
<p>只在末端没有负载、也没有接触时采集。每次按下开始，只跑下一批还没采过的单关节正反向等速扫描。拟合使用每条样本的实测速度，同时估计重力修正、常值偏置、库仑摩擦和黏性摩擦。验收同时看留出的速度和留出的姿态。不要去按 8765 或 8767 上的按钮。</p>
<p id="ready" class="blocked">正在读取机械臂状态…</p>
<div>
  <button id="start">开始本次空载采集</button>
  <button id="stop">结束本次采集</button>
  <button id="fit">用已有空载数据拟合</button>
</div>
<pre id="status">正在连接…</pre>
<script>
function vec(values) {
  if (!values) return '—';
  return values.map((value) => Number(value).toFixed(3)).join('  ');
}
async function post(url, confirmText) {
  if (confirmText && !confirm(confirmText)) return;
  const response = await fetch(url, {method: 'POST'});
  const body = await response.json();
  if (!response.ok) document.getElementById('status').textContent = body.message || '请求失败';
}
document.getElementById('start').onclick = () => post(
  '/session/start',
  '确认末端没有负载，也没有碰到任何东西。机械臂会做下一批单关节正反向等速运动。');
document.getElementById('stop').onclick = () => post(
  '/session/stop',
  '结束本次采集并停止关节命令。桥保持使能。');
document.getElementById('fit').onclick = () => post(
  '/fit',
  '用已经采到的空载扫描拟合补偿。这一步不会让机械臂运动。');
function apply(body) {
  const idle = body.mode === 'idle';
  document.getElementById('start').disabled = !idle || !body.ready || !body.remaining;
  document.getElementById('stop').disabled = body.mode !== 'run' && body.mode !== 'starting';
  document.getElementById('fit').disabled = !idle || !body.done_batches;
  const ready = document.getElementById('ready');
  ready.textContent = body.ready_text || '';
  ready.className = body.ready && idle ? 'ready' : 'blocked';
  const lines = [
    body.message || '',
    body.progress || '',
    body.next_batch ? ('下一批: ' + body.next_batch) : '',
    '已完成 ' + body.done_batches + ' / ' + body.total_batches + ' 批',
    body.position ? ('当前关节  ' + vec(body.position)) : '',
    body.report || '',
    body.error ? ('错误: ' + body.error) : ''
  ];
  document.getElementById('status').textContent = lines.filter(Boolean).join('\\n');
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


def as_list(value):
    return np.asarray(value, float).reshape(-1).tolist()


def urdf_path():
    try:
        from ament_index_python.packages import get_package_share_directory
        return str(Path(get_package_share_directory("a_l1_description")) / "urdf" / "a_l1_sim.urdf")
    except Exception:
        return str(URDF_FALLBACK)


def clamp_command(position):
    position = np.minimum(np.maximum(np.asarray(position, float), LOWER + 0.02), UPPER - 0.02)
    position[JOINT5] = min(float(position[JOINT5]), JOINT5_HI)
    return position


def quintic(progress):
    progress = min(max(float(progress), 0.0), 1.0)
    shaped = 10 * progress ** 3 - 15 * progress ** 4 + 6 * progress ** 5
    derivative = 30 * progress * progress * (1.0 - progress) ** 2
    return shaped, derivative


def move_duration(start, goal):
    distance = float(np.max(np.abs(np.asarray(goal, float) - np.asarray(start, float))))
    return max(MOVE_FLOOR, 1.875 * distance / GOTO_SPEED)


def trapezoid_scalar(elapsed, distance, speed, accel):
    """Return traveled distance, speed, and phase along one ramp-cruise-ramp."""
    elapsed = max(0.0, float(elapsed))
    distance = max(0.0, float(distance))
    speed = max(float(speed), 1e-6)
    accel = max(float(accel), 1e-6)
    ramp_t = speed / accel
    ramp_s = 0.5 * accel * ramp_t * ramp_t
    if distance <= 2.0 * ramp_s + 1e-9:
        peak = math.sqrt(distance * accel)
        ramp_t = peak / accel if peak > 0.0 else 0.0
        if elapsed >= 2.0 * ramp_t:
            return distance, 0.0, "done"
        if elapsed <= ramp_t:
            return 0.5 * accel * elapsed ** 2, accel * elapsed, "accel"
        decel_t = elapsed - ramp_t
        traveled = 0.5 * accel * ramp_t ** 2 + peak * decel_t - 0.5 * accel * decel_t ** 2
        return min(traveled, distance), max(peak - accel * decel_t, 0.0), "decel"
    cruise_s = distance - 2.0 * ramp_s
    cruise_t = cruise_s / speed
    if elapsed >= 2.0 * ramp_t + cruise_t:
        return distance, 0.0, "done"
    if elapsed < ramp_t:
        return 0.5 * accel * elapsed ** 2, accel * elapsed, "accel"
    if elapsed < ramp_t + cruise_t:
        return ramp_s + speed * (elapsed - ramp_t), speed, "cruise"
    decel_t = elapsed - ramp_t - cruise_t
    traveled = ramp_s + cruise_s + speed * decel_t - 0.5 * accel * decel_t ** 2
    return min(traveled, distance), max(speed - accel * decel_t, 0.0), "decel"


def stroke_interval(posture, joint):
    half = 0.5 * float(STROKE[joint])
    lo_lim = float(LOWER[joint] + 0.08)
    hi_lim = float(UPPER[joint] - 0.08)
    if joint == JOINT5:
        hi_lim = min(hi_lim, JOINT5_HI)
    center = float(posture[joint])
    lo = max(center - half, lo_lim)
    hi = min(center + half, hi_lim)
    if hi - lo < 0.40 and hi_lim - lo_lim >= 0.40:
        span = min(float(STROKE[joint]), hi_lim - lo_lim)
        center = min(max(center, lo_lim + 0.5 * span), hi_lim - 0.5 * span)
        lo = center - 0.5 * span
        hi = center + 0.5 * span
    if hi - lo < 0.40 or (joint == JOINT5 and hi > JOINT5_HI + 1e-9):
        return None
    return float(lo), float(hi)


class ArmModel:
    def __init__(self, path=None):
        self.model = pin.buildModelFromUrdf(path or urdf_path())
        self.data = self.model.createData()
        self.link6 = self.model.getFrameId("link6")
        if self.link6 >= len(self.model.frames) or self.model.nq != N:
            raise RuntimeError("URDF does not contain six joints and link6")

    def gravity(self, position):
        return np.asarray(
            pin.computeGeneralizedGravity(self.model, self.data, np.asarray(position, float)),
            float).reshape(N)

    def rnea(self, position, velocity, acceleration):
        return np.asarray(pin.rnea(
            self.model, self.data,
            np.asarray(position, float),
            np.asarray(velocity, float),
            np.asarray(acceleration, float)), float).reshape(N)

    def moment_regressor(self, position, velocity=None):
        """Columns of d(tau)/d(h) at this velocity and zero acceleration. h = m * com."""
        if velocity is None:
            velocity = np.zeros(N)
        full = np.asarray(pin.computeJointTorqueRegressor(
            self.model, self.data,
            np.asarray(position, float),
            np.asarray(velocity, float),
            np.zeros(N)), float)
        return full[:, MOMENT_COLUMNS]

    def jacobian(self, position):
        position = np.asarray(position, float)
        pin.computeJointJacobians(self.model, self.data, position)
        pin.updateFramePlacements(self.model, self.data)
        return np.asarray(pin.getFrameJacobian(
            self.model, self.data, self.link6, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED), float)


def gravity_ratio(arm, position):
    return float(np.max(np.abs(arm.gravity(position)) / RATED))


def posture_is_safe(arm, posture):
    posture = np.asarray(posture, float)
    if float(posture[JOINT5]) > JOINT5_HI or gravity_ratio(arm, posture) > GRAVITY_RATIO_MAX:
        return False
    worst = gravity_ratio(arm, posture)
    for joint in range(N):
        interval = stroke_interval(posture, joint)
        if interval is None:
            return False
        for end in interval:
            sample = posture.copy()
            sample[joint] = end
            if float(sample[JOINT5]) > JOINT5_HI:
                return False
            worst = max(worst, gravity_ratio(arm, sample))
            if worst > GRAVITY_RATIO_MAX:
                return False
    return True


def joint_index(message):
    if message.name and all(name in message.name for name in NAMES):
        return [message.name.index(name) for name in NAMES]
    if len(message.position) >= N:
        return list(range(N))
    return None


def moving_velocity(sample):
    joint = int(sample["joint"])
    velocity = np.asarray(sample["dq"], float)
    if velocity.shape != (N,) or not np.all(np.isfinite(velocity)):
        return None
    return joint, float(velocity[joint])


def candidate_sample(sample):
    """A cruise sample whose moving joint is actually sliding near the command."""
    if sample.get("phase") != "cruise":
        return False
    found = moving_velocity(sample)
    if found is None:
        return False
    joint, speed = found
    direction = int(sample.get("direction", 0))
    commanded = float(sample.get("speed", 0.0))
    if direction not in (1, -1) or commanded <= 0.0 or speed * direction <= 0.0:
        return False
    if abs(speed) <= VELOCITY_MIN:
        return False
    if abs(abs(speed) - commanded) > SPEED_TRACK * commanded:
        return False
    torque = np.asarray(sample.get("tau", []), float)
    return torque.shape == (N,) and np.all(np.isfinite(torque))


def assign_role(sample):
    """Hold out one posture for gravity and the fastest sweep for friction."""
    if int(sample["posture"]) == HOLD_POSTURE:
        return "gravity"
    if abs(round(float(sample["speed"]), 3) - HOLD_SPEED) < 1e-9:
        return "friction"
    return "train"


def steady_samples(samples):
    """Keep samples near the median measured speed of their own sweep."""
    groups = {}
    for sample in samples:
        if not candidate_sample(sample):
            continue
        key = (
            int(sample["posture"]),
            int(sample["joint"]),
            round(float(sample["speed"]), 3),
            int(sample["direction"]),
            int(sample.get("repeat", 0)),
        )
        groups.setdefault(key, []).append(sample)
    kept = []
    for rows in groups.values():
        joint = int(rows[0]["joint"])
        magnitudes = np.array([abs(float(np.asarray(row["dq"], float)[joint])) for row in rows])
        median = float(np.median(magnitudes))
        if median <= VELOCITY_MIN:
            continue
        limit = MEDIAN_TRACK * median
        for row, magnitude in zip(rows, magnitudes):
            if abs(float(magnitude) - median) <= limit:
                kept.append(row)
    return kept


def build_rows(arm, samples):
    """One regression row per steady sample, using measured velocity."""
    rows = []
    skipped = 0
    for index, sample in enumerate(steady_samples(samples)):
        joint, speed = moving_velocity(sample)
        position = np.asarray(sample["q"], float)
        velocity = np.asarray(sample["dq"], float)
        if position.shape != (N,) or not np.all(np.isfinite(position)):
            skipped += 1
            continue
        tau0 = arm.rnea(position, velocity, np.zeros(N))
        measured = float(np.asarray(sample["tau"], float)[joint] - tau0[joint])
        if not math.isfinite(measured) or abs(measured) > float(RATED[joint]):
            skipped += 1
            continue
        rows.append(dict(
            joint=joint,
            posture=int(sample["posture"]),
            speed=round(float(sample["speed"]), 3),
            dq=speed,
            y=measured,
            regressor=arm.moment_regressor(position, velocity)[joint].copy(),
            role=assign_role(sample),
        ))
        if index and index % 10000 == 0:
            print(f"prepared {index} steady samples", flush=True)
    return rows, skipped


def friction_identified(rows):
    """Viscous friction needs more than one measured speed. Otherwise it stays zero."""
    fit_fv = np.zeros(N, dtype=bool)
    for joint in range(N):
        speeds = {row["speed"] for row in rows if row["joint"] == joint}
        magnitudes = np.array([abs(row["dq"]) for row in rows if row["joint"] == joint], float)
        if len(speeds) >= 2 and magnitudes.size >= 10 and float(np.std(magnitudes)) >= 0.01:
            fit_fv[joint] = True
    return fit_fv


def active_columns(rows, identify_friction):
    fit_fv = friction_identified(rows) if identify_friction else np.zeros(N, dtype=bool)
    present = np.zeros(N, dtype=bool)
    for row in rows:
        present[row["joint"]] = True
    fit_fc = present.copy() if identify_friction else np.zeros(N, dtype=bool)
    fit_fv = fit_fv & present
    columns = []
    stacked = np.vstack([row["regressor"] for row in rows])
    for index in range(N_H):
        column = stacked[:, index]
        if float(np.max(np.abs(column))) > 1e-8:
            columns.append(index)
    for joint in range(N):
        if present[joint]:
            columns.append(N_H + joint)
    for joint in range(N):
        if fit_fc[joint]:
            columns.append(N_H + N + joint)
    for joint in range(N):
        if fit_fv[joint]:
            columns.append(N_H + 2 * N + joint)
    return columns, fit_fc, fit_fv


def spectrum_of(design):
    scale = np.linalg.norm(design, axis=0)
    scale[scale < 1e-8] = 1.0
    _left, singular, _right = np.linalg.svd(design / scale, full_matrices=False)
    singular = np.asarray(singular, float)
    if singular.size == 0 or singular[0] <= 0.0:
        return [], 0, None
    rank = int(np.sum(singular > 1e-4 * float(singular[0])))
    kappa = None if rank == 0 else float(singular[0] / singular[rank - 1])
    return [float(value) for value in singular], rank, kappa


def solve_from_rows(rows, identify_friction=True):
    if not rows:
        raise RuntimeError("没有通过筛选的滑动样本")
    columns, fit_fc, fit_fv = active_columns(rows, identify_friction)
    design = np.zeros((len(rows), len(columns)))
    target = np.zeros(len(rows))
    weight = np.zeros(len(rows))
    for index, row in enumerate(rows):
        full = np.zeros(N_PARAM)
        full[:N_H] = row["regressor"]
        full[N_H + row["joint"]] = 1.0
        if fit_fc[row["joint"]]:
            full[N_H + N + row["joint"]] = float(np.sign(row["dq"]))
        if fit_fv[row["joint"]]:
            full[N_H + 2 * N + row["joint"]] = row["dq"]
        design[index] = full[columns]
        target[index] = row["y"]
        weight[index] = 1.0 / float(RATED[row["joint"]])
    singular, rank, kappa = spectrum_of(design * weight[:, None])
    lower = np.full(len(columns), -np.inf)
    upper = np.full(len(columns), np.inf)
    for local, column in enumerate(columns):
        if column >= N_H + N:
            lower[local] = 0.0
    penalty = np.zeros((N_H, len(columns)))
    for local, column in enumerate(columns):
        if column < N_H:
            penalty[column, local] = RIDGE
    robust = np.ones(len(rows))
    fitted_x = np.zeros(len(columns))
    for _round in range(8):
        scale = weight * np.sqrt(robust)
        fitted = lsq_linear(
            np.vstack([design * scale[:, None], penalty]),
            np.concatenate([target * scale, np.zeros(N_H)]),
            bounds=(lower, upper), lsmr_tol=1e-10, max_iter=200)
        fitted_x = fitted.x
        weighted_error = np.abs((design @ fitted_x - target) * weight)
        robust = np.ones(len(rows))
        large = weighted_error > HUBER_SCALE
        robust[large] = HUBER_SCALE / weighted_error[large]
    theta = np.zeros(N_PARAM)
    theta[columns] = fitted_x
    return dict(
        delta_h=as_list(theta[:N_H]),
        bias=as_list(theta[N_H:N_H + N]),
        fc=as_list(theta[N_H + N:N_H + 2 * N]),
        fv=as_list(theta[N_H + 2 * N:]),
        fv_identified=[bool(value) for value in fit_fv],
        rank=int(rank),
        parameter_count=int(N_PARAM),
        active_count=int(len(columns)),
        singular_values=singular,
        kappa_retained=kappa,
        sample_count=int(len(rows)),
        regressor="Y_h(q, dq, 0)",
        friction_speed="measured dq",
    )


def compensation_torque(arm, model, position, velocity):
    velocity = np.asarray(velocity, float)
    delta_g = arm.moment_regressor(position, velocity) @ np.asarray(model["delta_h"], float)
    friction = np.zeros(N)
    for joint in range(N):
        if abs(float(velocity[joint])) <= VELOCITY_MIN:
            continue
        friction[joint] = (
            float(model["fc"][joint]) * float(np.sign(velocity[joint]))
            + float(model["fv"][joint]) * float(velocity[joint]))
    return delta_g, friction, np.asarray(model["bias"], float)


def predict_row(model, row, level):
    joint = row["joint"]
    predicted = 0.0
    if level >= 1:
        predicted += float(row["regressor"] @ np.asarray(model["delta_h"], float))
        predicted += float(np.asarray(model["bias"], float)[joint])
    if level >= 2:
        predicted += (
            float(model["fc"][joint]) * float(np.sign(row["dq"]))
            + float(model["fv"][joint]) * float(row["dq"]))
    return predicted


def score_rows(rows, model):
    """Per-joint torque error for no compensation, gravity plus bias, and the full model."""
    levels = []
    for level in (0, 1, 2):
        grouped = [[] for _joint in range(N)]
        for row in rows:
            grouped[row["joint"]].append(row["y"] - predict_row(model, row, level))
        stats = []
        for values in grouped:
            if not values:
                stats.append(None)
                continue
            error = np.asarray(values, float)
            stats.append(dict(
                rmse=float(np.sqrt(np.mean(error ** 2))),
                bias=float(np.mean(error)),
                p95=float(np.percentile(np.abs(error), 95)),
                count=int(error.size),
            ))
        finite = [item["rmse"] for item in stats if item is not None]
        levels.append(dict(
            joints=stats,
            mean_rmse=None if not finite else float(np.mean(finite)),
        ))
    return levels


def mean_rmse(level):
    return None if level is None else level["mean_rmse"]


def covers_all_joints(rows):
    return {row["joint"] for row in rows} == set(range(N))


def speeds_by_joint(rows):
    found = {joint: set() for joint in range(N)}
    for row in rows:
        found[row["joint"]].add(row["speed"])
    return found


def no_joint_regressed(reference, candidate, tolerance=0.02):
    if reference is None or candidate is None:
        return False
    for before, after in zip(reference["joints"], candidate["joints"]):
        if before is None or after is None:
            return False
        if after["rmse"] > before["rmse"] + tolerance:
            return False
    return True


def decide_acceptance(train, friction, gravity, full_model, baseline_friction, baseline_gravity):
    """Require every joint, two training speeds, and a real improvement on both holdouts."""
    reasons = []
    if not covers_all_joints(train):
        reasons.append("训练集没有覆盖六个关节")
    for joint, speeds in speeds_by_joint(train).items():
        if len(speeds) < 2:
            reasons.append(f"关节 {joint + 1} 的训练速度少于两档，黏性摩擦不能单独辨识")
    if not covers_all_joints(friction):
        reasons.append("留出速度里没有覆盖六个关节")
    if not covers_all_joints(gravity):
        reasons.append("留出姿态里没有覆盖六个关节")
    friction_score = score_rows(friction, full_model)
    gravity_score = score_rows(gravity, full_model)
    for name, score in (("留出速度", friction_score), ("留出姿态", gravity_score)):
        if mean_rmse(score[2]) is None:
            reasons.append(f"{name}没有可评分的样本")
            continue
        if mean_rmse(score[2]) >= mean_rmse(score[0]):
            reasons.append(f"{name}上完整补偿没有小于不补偿")
        if not no_joint_regressed(score[0], score[2]):
            reasons.append(f"{name}上有关节误差比不补偿大了 0.02 N·m 以上")
        if mean_rmse(score[2]) > ACCEPT_RMSE:
            reasons.append(f"{name}的平均 RMSE 大于 {ACCEPT_RMSE:.2f} N·m")
    del baseline_friction, baseline_gravity
    return reasons, friction_score, gravity_score


def format_level(stats):
    if stats is None:
        return "—"
    return f"RMSE {stats['rmse']:.4f}  P95 {stats['p95']:.4f}  偏置 {stats['bias']:+.4f}  样本 {stats['count']}"


def format_report(result):
    lines = [result["message"]]
    if result.get("train_count") is not None:
        lines.append(
            f"训练样本 {result['train_count']}，"
            f"留出速度 {result['friction_count']}，留出姿态 {result['gravity_count']}")
    model = result.get("model") or {}
    if model.get("singular_values"):
        singular = model["singular_values"]
        shown = "  ".join(f"{value:.4g}" for value in singular[:8])
        kappa = model.get("kappa_retained")
        kappa_text = "—" if kappa is None else f"{kappa:.3g}"
        lines.append(
            f"训练矩阵奇异值前 8 项 {shown}，数值秩 {model.get('rank')}，"
            f"保留子空间条件数 {kappa_text}")
    if model.get("fv_identified") is not None:
        identified = "  ".join(
            "辨识" if value else "冻结" for value in model["fv_identified"])
        lines.append("黏性摩擦 " + identified)
    for title, key in (("留出速度", "friction_score"), ("留出姿态", "gravity_score")):
        score = result.get(key)
        if not score:
            continue
        lines.append(f"{title}，单位 N·m。H0 不补偿，H1 重力加偏置，H2 再加摩擦。")
        for joint in range(N):
            lines.append(
                f"关节 {joint + 1}  "
                f"H0 {format_level(score[0]['joints'][joint])}  "
                f"H1 {format_level(score[1]['joints'][joint])}  "
                f"H2 {format_level(score[2]['joints'][joint])}")
        averages = []
        for level in range(3):
            value = score[level]["mean_rmse"]
            averages.append("H" + str(level) + " " + ("—" if value is None else f"{value:.4f}"))
        lines.append("平均 RMSE  " + "  ".join(averages))
    if result.get("baseline_friction_rmse") is not None:
        lines.append(
            "上一版模型在同两批留出样本上的平均 RMSE  "
            f"留出速度 {result['baseline_friction_rmse']:.4f}  "
            f"留出姿态 {result['baseline_gravity_rmse']:.4f}")
    if result.get("reasons"):
        lines.append("未保存的原因：" + "；".join(result["reasons"]))
    return "\n".join(lines)


def empty_result(message):
    result = dict(
        ok=False, accepted=False, message=message, model=None,
        train_count=0, friction_count=0, gravity_count=0, reasons=[message])
    result["text"] = format_report(result)
    return result


def run_fit(arm, write=True):
    samples = load_samples()
    rows, skipped = build_rows(arm, samples)
    grouped = {"train": [], "friction": [], "gravity": []}
    for row in rows:
        grouped[row["role"]].append(row)
    train = grouped["train"]
    friction = grouped["friction"]
    gravity = grouped["gravity"]
    if len(train) < 30 or not friction or not gravity:
        return empty_result("通过筛选的空载滑动样本还不够，请继续采集。")
    gravity_model = solve_from_rows(train, identify_friction=False)
    full_model = solve_from_rows(train, identify_friction=True)
    train_score = score_rows(train, full_model)
    previous = load_model()
    baseline_friction = baseline_gravity = None
    if previous is not None and {"delta_h", "bias", "fc", "fv"} <= set(previous):
        baseline_friction = score_rows(friction, previous)[2]
        baseline_gravity = score_rows(gravity, previous)[2]
    reasons, friction_score, gravity_score = decide_acceptance(
        train, friction, gravity, full_model, baseline_friction, baseline_gravity)
    accepted = not reasons
    h2_friction = mean_rmse(friction_score[2])
    h2_gravity = mean_rmse(gravity_score[2])
    if accepted:
        message = (
            f"已保存补偿。留出速度的平均力矩 RMSE 是 {h2_friction:.4f} N·m，"
            f"留出姿态是 {h2_gravity:.4f} N·m。")
    else:
        message = "这次拟合没有替换已保存的补偿。"
    result = dict(
        ok=True,
        accepted=accepted,
        message=message,
        reasons=reasons,
        model=full_model,
        gravity_model=gravity_model,
        train_count=len(train),
        friction_count=len(friction),
        gravity_count=len(gravity),
        skipped=int(skipped),
        train_score=train_score,
        friction_score=friction_score,
        gravity_score=gravity_score,
        singular_values=full_model["singular_values"],
        rank=full_model["rank"],
        kappa_retained=full_model["kappa_retained"],
        fv_identified=full_model["fv_identified"],
        baseline_friction_rmse=mean_rmse(baseline_friction),
        baseline_gravity_rmse=mean_rmse(baseline_gravity),
    )
    result["text"] = format_report(result)
    if write:
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        current = DATA_ROOT / "model.json"
        baseline = DATA_ROOT / "model_v1.json"
        if current.exists() and not baseline.exists():
            shutil.copyfile(current, baseline)
        payload = dict(result)
        payload.pop("model", None)
        payload.pop("gravity_model", None)
        (DATA_ROOT / "fit_report.json").write_text(json.dumps(payload, indent=2) + "\n")
        if accepted:
            stored = dict(full_model)
            stored["accepted_friction_rmse"] = h2_friction
            stored["accepted_gravity_rmse"] = h2_gravity
            stored["holdout_posture"] = HOLD_POSTURE
            stored["holdout_speed"] = HOLD_SPEED
            stored["sign_note"] = (
                "r = tau - tau0(q, dq, 0) - Y_h(q, dq, 0) delta_h - fc sign(dq) - fv dq - b. "
                "fc and fv use the measured joint velocity. "
                "Point friction is used only while |dq| > 0.03. Static joints stay uncertain.")
            stored["urdf"] = urdf_path()
            current.write_text(json.dumps(stored, indent=2) + "\n")
    return result


def load_model():
    path = DATA_ROOT / "model.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_saved_report():
    path = DATA_ROOT / "fit_report.json"
    if not path.exists():
        return ""
    return json.loads(path.read_text()).get("text", "")


def iter_done_files():
    if not LOG_DIR.exists():
        return
    yield from sorted(LOG_DIR.glob("*_p*_j*.done"))


def is_done(posture_index, joint, posture):
    for path in LOG_DIR.glob(f"*_p{posture_index:02d}_j{joint}.done"):
        try:
            saved = np.asarray(json.loads(path.read_text()).get("posture", []), float)
        except (OSError, json.JSONDecodeError):
            continue
        if saved.shape == (N,) and float(np.max(np.abs(saved - posture))) < 1e-5:
            return True
    return False


def next_batch(postures):
    total = 0
    done = 0
    pending = None
    for index, posture in enumerate(postures):
        for joint in range(N):
            if stroke_interval(posture, joint) is None:
                continue
            total += 1
            if is_done(index, joint, posture):
                done += 1
                continue
            if pending is None:
                pending = (index, joint)
    return pending, done, total


def load_samples():
    samples = []
    for path in iter_done_files():
        try:
            info = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        log_path = Path(info.get("file", ""))
        if not log_path.exists():
            continue
        with log_path.open() as handle:
            for line in handle:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
    return samples


class App:
    def __init__(self, postures):
        self.postures = [np.asarray(posture, float).copy() for posture in postures]
        self.lock = threading.Lock()
        self.requests = queue.Queue()
        self.stop_thread = threading.Event()
        self.mode = "idle"
        self.pending_start = False
        self.cancel = False
        self.fitting = False
        self.message = "等待开始。"
        self.error = ""
        self.report = load_saved_report()
        self.progress = ""
        self.position = None
        self.ready = False
        self.ready_text = "正在读取机械臂状态…"
        self.bridge = ""
        self.joint5 = None
        self.node = None
        self.publisher = None
        self.writer = None
        self.batch_path = None
        self.done_info = None
        self.actions = []
        self.action_index = 0
        self.action_t0 = 0.0
        self.cruise_buffer = []
        self.sample_count = 0
        self.next_publish = 0.0
        self.next_publisher_check = 0.0
        self.thread = None
        self._state = {"bridge": "", "q": None, "v": None, "tau": None, "last_rx": 0.0}

    def start_ros(self):
        self.thread = threading.Thread(target=self._ros_loop, name="empty-compensation-ros", daemon=True)
        self.thread.start()

    def stop_ros(self):
        self.stop_thread.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def snapshot(self):
        pending, done, total = next_batch(self.postures)
        if pending is None:
            nxt = "没有下一批了" if total else "没有可扫的关节行程"
        else:
            nxt = f"姿态 {pending[0] + 1}，关节 {pending[1] + 1}"
        with self.lock:
            mode = self.mode
            if mode == "idle" and self.pending_start:
                mode = "starting"
            return dict(
                mode=mode,
                ready=self.ready,
                ready_text=self.ready_text,
                message=self.message,
                error=self.error,
                report=self.report,
                progress=self.progress,
                position=self.position,
                bridge=self.bridge,
                joint5=self.joint5,
                done_batches=done,
                total_batches=total,
                remaining=total - done,
                next_batch=nxt,
            )

    def request_start(self):
        with self.lock:
            if self.mode != "idle" or self.pending_start or self.fitting:
                self.message = "采集或拟合还在进行"
                return False, self.message
            self.pending_start = True
            self.cancel = False
            self.error = ""
        self.requests.put("start")
        return True, "正在开始这一批"

    def request_stop(self):
        with self.lock:
            if self.mode != "run" and not self.pending_start:
                self.message = "没有正在进行的采集"
                return False, self.message
            self.cancel = True
        self.requests.put("stop")
        return True, "正在结束"

    def request_fit(self):
        with self.lock:
            if self.mode != "idle" or self.fitting or self.pending_start:
                self.message = "采集还没结束"
                return False, self.message
            self.fitting = True
            self.mode = "fit"
            self.message = "正在拟合已有空载数据"
            self.error = ""
        threading.Thread(target=self._fit_worker, name="empty-compensation-fit", daemon=True).start()
        return True, "正在拟合"

    def _fit_worker(self):
        try:
            result = run_fit(ArmModel(), write=True)
            with self.lock:
                self.report = result["text"]
                self.message = result["message"]
                self.error = "" if result.get("ok") else result["message"]
        except Exception as error:
            with self.lock:
                self.error = str(error)
                self.message = str(error)
        finally:
            with self.lock:
                self.fitting = False
                if self.mode == "fit":
                    self.mode = "idle"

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
        self.arm = ArmModel()
        node = Node("empty_compensation")
        self.node = node
        state = self._state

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
        state_sub = {"handle": None, "next_retry": time.monotonic() + 0.4, "tries": 0}

        def subscribe_state():
            if state_sub["handle"] is not None:
                node.destroy_subscription(state_sub["handle"])
            state_sub["handle"] = node.create_subscription(
                String, "/a_l1_real_robot/state", on_arm, state_qos)

        subscribe_state()
        while not self.stop_thread.is_set():
            rclpy.spin_once(node, timeout_sec=0.002 if self.mode == "run" else 0.05)
            if (
                not state["bridge"] and state["last_rx"] and
                time.monotonic() >= state_sub["next_retry"] and state_sub["tries"] < 8
            ):
                state_sub["tries"] += 1
                state_sub["next_retry"] = time.monotonic() + 0.4
                subscribe_state()
            self._drain()
            if self.mode == "run":
                try:
                    self._control()
                except Exception as error:
                    self._fail(str(error))
            self._refresh_status()
        self._shutdown(False)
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
                    self._shutdown(False)
            except Exception as error:
                self._fail(f"{error}\n{traceback.format_exc()}")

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
        pending, _done, _total = next_batch(self.postures)
        if pending is None:
            with self.lock:
                self.pending_start = False
                self.message = "可采集的空载扫描都已经完成。"
            return
        posture_index, joint = pending
        posture = self.postures[posture_index]
        interval = stroke_interval(posture, joint)
        position, _, _, _, _ = self._measured()
        self.publisher = self.node.create_publisher(
            self.Al1JointCommand, "/a_l1/joint_command", self.sensor_qos)
        try:
            self._open_batch(posture_index, joint, posture, interval)
        except Exception:
            self.node.destroy_publisher(self.publisher)
            self.publisher = None
            raise
        target = posture.copy()
        target[joint] = interval[0]
        actions = [dict(kind="move", target=target.copy(), origin=None, duration=None)]
        for speed in SPEEDS:
            for repeat in range(REPEATS):
                actions.append(dict(
                    kind="cruise", joint=joint, start=interval[0], end=interval[1],
                    speed=float(speed), repeat=repeat, posture=posture_index,
                    posture_q=as_list(posture), stroke_lo=interval[0], stroke_hi=interval[1]))
                actions.append(dict(
                    kind="cruise", joint=joint, start=interval[1], end=interval[0],
                    speed=float(speed), repeat=repeat, posture=posture_index,
                    posture_q=as_list(posture), stroke_lo=interval[0], stroke_hi=interval[1]))
        with self.lock:
            self.pending_start = False
            self.cancel = False
            self.error = ""
            self.mode = "run"
            self.actions = actions
            self.action_index = 0
            self.action_t0 = time.monotonic()
            self.cruise_buffer = []
            self.sample_count = 0
            self.next_publish = 0.0
            self.next_publisher_check = time.monotonic() + 0.2
            self.progress = f"姿态 {posture_index + 1}，关节 {joint + 1}"
            self.message = "正在移动到这一批的起点"
        del position

    def _wait_until_ready(self):
        import rclpy
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            position, _, _, bridge, fresh = self._measured()
            if fresh and bridge == "ARMED" and position is not None:
                break
            rclpy.spin_once(self.node, timeout_sec=0.05)
        else:
            _, _, _, bridge, _fresh = self._measured()
            if bridge != "ARMED":
                raise PreflightError(
                    f"桥现在是{bridge or '没有状态'}。请先让机械臂保持使能，本程序不会自行使能。")
            raise PreflightError("没有新的关节状态，请确认硬件桥正在发布 /joint_states。")
        if self.node.get_publishers_info_by_topic("/a_l1/joint_command"):
            raise PreflightError("已经有别的程序在发布关节命令，这次没有启动。")
        position, _, _, _, _ = self._measured()
        if float(position[JOINT5]) > JOINT5_HI:
            raise PreflightError(
                f"关节 5 在 {float(position[JOINT5]):+.3f} rad，高于 {JOINT5_HI:.2f} rad，不能开始。")

    def _open_batch(self, posture_index, joint, posture, interval):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = LOG_DIR / f"{stamp}_p{posture_index:02d}_j{joint}.jsonl"
        self.batch_path = path
        self.writer = path.open("w")
        self.done_info = dict(
            file=str(path),
            posture_index=posture_index,
            joint=joint,
            posture=as_list(posture),
            stroke_lo=interval[0],
            stroke_hi=interval[1],
            speeds=list(SPEEDS),
            repeats=REPEATS,
            samples=0,
            started_at=datetime.now().isoformat(timespec="seconds"),
        )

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
        return position, velocity

    def _control(self):
        if self.publisher is None:
            return
        if self.cancel:
            self._shutdown(False)
            return
        now = time.monotonic()
        position, velocity, torque, bridge, fresh = self._measured()
        if bridge == "FAULT":
            raise RuntimeError("桥进入 FAULT，已停在当前姿态。")
        if bridge in ("DISARMED", "DISARMING"):
            raise RuntimeError(f"桥变成 {bridge}，已停止发命令。")
        if not fresh or position is None or torque is None:
            raise RuntimeError("关节反馈中断，已停在当前姿态。")
        if float(position[JOINT5]) > JOINT5_HI + 0.02:
            raise RuntimeError(
                f"关节 5 到了 {float(position[JOINT5]):+.3f} rad，已停在当前姿态。")
        if now >= self.next_publisher_check:
            self.next_publisher_check = now + 0.2
            if len(self.node.get_publishers_info_by_topic("/a_l1/joint_command")) > 1:
                raise RuntimeError("出现了另一个关节命令发布者，已停止发命令。")
        if self.action_index >= len(self.actions):
            self._shutdown(True)
            return
        action = self.actions[self.action_index]
        if now < self.next_publish and action["kind"] == "move":
            return
        if action["kind"] == "move":
            self._control_move(action, now, position, velocity, torque)
        else:
            self._control_cruise(action, now, position, velocity, torque)

    def _publish_due(self, now):
        if now < self.next_publish:
            return False
        self.next_publish = now + 1.0 / PUBLISH_RATE
        if self.next_publish < now - 0.02:
            self.next_publish = now + 1.0 / PUBLISH_RATE
        return True

    def _guard_tracking(self, position, velocity, q_cmd):
        error = np.abs(np.asarray(position, float) - np.asarray(q_cmd, float))
        if float(error.max()) > ERR_ABORT:
            joint = int(error.argmax()) + 1
            raise RuntimeError(f"关节 {joint} 跟踪误差 {float(error.max()):.3f} rad，已停在当前姿态。")
        if velocity is not None and float(np.max(np.abs(velocity))) > SPEED_ABORT:
            raise RuntimeError(f"关节速度 {float(np.max(np.abs(velocity))):.2f} rad/s，已停在当前姿态。")

    def _control_move(self, action, now, position, velocity, torque):
        if action["origin"] is None:
            action["origin"] = np.asarray(position, float).copy()
            action["duration"] = move_duration(action["origin"], action["target"])
            self.action_t0 = now
        elapsed = now - self.action_t0
        duration = action["duration"]
        if elapsed >= duration:
            self._advance(now)
            return
        if not self._publish_due(now):
            return
        shaped, derivative = quintic(elapsed / duration)
        delta = np.asarray(action["target"], float) - action["origin"]
        q_cmd, dq_cmd = self._command(
            action["origin"] + shaped * delta,
            derivative * delta / duration)
        self._guard_tracking(position, velocity, q_cmd)
        remaining = max(0.0, duration - elapsed)
        with self.lock:
            self.message = f"正在移动到扫描起点，约 {remaining:.0f} 秒"
        del torque

    def _control_cruise(self, action, now, position, velocity, torque):
        distance = abs(float(action["end"]) - float(action["start"]))
        traveled, speed, phase = trapezoid_scalar(now - self.action_t0, distance, action["speed"], ACCEL)
        if phase == "done":
            self._flush_cruise(action)
            self._advance(now)
            return
        if not self._publish_due(now):
            return
        direction = 1.0 if action["end"] >= action["start"] else -1.0
        commanded = np.asarray(action["posture_q"], float).copy()
        commanded_velocity = np.zeros(N)
        commanded[action["joint"]] = float(action["start"]) + direction * traveled
        commanded_velocity[action["joint"]] = direction * speed
        q_cmd, dq_cmd = self._command(commanded, commanded_velocity)
        self._guard_tracking(position, velocity, q_cmd)
        if phase == "cruise":
            self.cruise_buffer.append(dict(
                t=time.time(),
                q=as_list(position),
                tau=as_list(torque),
                q_des=as_list(q_cmd),
                dq_des=as_list(dq_cmd),
            ))
        direction_name = "正向" if direction > 0 else "反向"
        with self.lock:
            self.progress = (
                f"姿态 {action['posture'] + 1}，关节 {action['joint'] + 1}，"
                f"{action['speed']:.2f} rad/s，{direction_name}，第 {action['repeat'] + 1} 次")
            self.message = "正在等速扫描"

    def _flush_cruise(self, action):
        rows = self.cruise_buffer
        self.cruise_buffer = []
        if len(rows) < 3 or self.writer is None:
            return
        times = np.array([row["t"] for row in rows], float)
        position = np.array([row["q"] for row in rows], float)
        if np.any(np.diff(times) <= 0.0):
            times = float(times[0]) + np.arange(len(times)) / PUBLISH_RATE
        velocity = np.gradient(position, times, axis=0)
        direction = 1 if action["end"] >= action["start"] else -1
        for index, row in enumerate(rows):
            tau0 = self.arm.rnea(position[index], velocity[index], np.zeros(N))
            sample = dict(
                t=row["t"],
                phase="cruise",
                posture=int(action["posture"]),
                posture_q=action["posture_q"],
                joint=int(action["joint"]),
                direction=direction,
                speed=float(action["speed"]),
                repeat=int(action["repeat"]),
                stroke_lo=float(action["stroke_lo"]),
                stroke_hi=float(action["stroke_hi"]),
                q=as_list(position[index]),
                dq=as_list(velocity[index]),
                tau=row["tau"],
                tau0=as_list(tau0),
                q_des=row["q_des"],
                dq_des=row["dq_des"],
                no_contact=True,
            )
            self.writer.write(json.dumps(sample) + "\n")
            self.sample_count += 1
        self.writer.flush()
        self.done_info["samples"] = self.sample_count

    def _advance(self, now):
        self.action_index += 1
        self.action_t0 = now
        self.cruise_buffer = []
        self.next_publish = 0.0
        if self.action_index >= len(self.actions):
            self._shutdown(True)

    def _shutdown(self, completed):
        with self.lock:
            writer = self.writer
            self.writer = None
            info = dict(self.done_info) if self.done_info else None
            path = self.batch_path
            do_done = bool(completed and not self.cancel and info and info.get("samples", 0) > 0)
            self.mode = "idle"
            self.pending_start = False
            self.cancel = False
            self.actions = []
            self.progress = ""
            if self.error:
                self.message = self.error
            elif do_done:
                self.message = "这一批采完了。可以继续下一批，或拟合已有数据。"
            elif completed:
                self.message = "这一批没有采到等速数据，没有记为完成。"
            else:
                self.message = "已结束。桥保持使能，命令已停止。"
        if writer is not None:
            writer.close()
        if do_done and path is not None:
            done_path = path.with_suffix(".done")
            info["finished_at"] = datetime.now().isoformat(timespec="seconds")
            done_path.write_text(json.dumps(info, indent=2) + "\n")
        if self.publisher is not None and self.node is not None:
            self.node.destroy_publisher(self.publisher)
            self.publisher = None
        self.batch_path = None
        self.done_info = None

    def _fail(self, text):
        with self.lock:
            self.error = text.splitlines()[0][:500]
        self._shutdown(False)
        with self.lock:
            self.message = self.error

    def _refresh_status(self):
        position, _, _, bridge, fresh = self._measured()
        joint5 = None if position is None else float(position[JOINT5])
        publishers = 0
        if self.mode == "idle" and self.node is not None and not self.pending_start:
            publishers = len(self.node.get_publishers_info_by_topic("/a_l1/joint_command"))
        ready = bridge == "ARMED" and fresh and joint5 is not None and joint5 <= JOINT5_HI and not publishers
        parts = []
        parts.append("桥已使能" if bridge == "ARMED" else f"桥未使能（{bridge or '无状态'}）")
        parts.append("关节反馈正常" if fresh else "没有新的关节反馈")
        if joint5 is None:
            parts.append("还没有读到关节 5")
        elif joint5 > JOINT5_HI:
            parts.append(f"关节 5 在 {joint5:+.3f} rad，高于 {JOINT5_HI:.2f}")
        else:
            parts.append(f"关节 5 在 {joint5:+.3f} rad")
        parts.append("已有其他关节命令" if publishers else "没有其他关节命令")
        if ready and self.mode == "idle":
            parts.append("可以开始")
        text = "；".join(parts)
        with self.lock:
            self.bridge = bridge
            self.joint5 = joint5
            self.position = None if position is None else as_list(position)
            if self.pending_start and self.mode == "idle":
                self.ready = False
                self.ready_text = "正在启动；" + text
            elif self.mode == "idle":
                self.ready = ready
                self.ready_text = text
            else:
                self.ready = False
                phase = "正在拟合" if self.mode == "fit" else "正在采集"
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
        elif path == "/fit":
            ok, message = self.app.request_fit()
        else:
            self._send(404, json.dumps(dict(ok=False, message="unknown")), "application/json")
            return
        self._send(200 if ok else 409, json.dumps(dict(ok=ok, message=message)), "application/json")


class ReuseServer(ThreadingHTTPServer):
    allow_reuse_address = True


def self_check():
    arm = ArmModel()
    safe = []
    worst = 0.0
    for index, posture in enumerate(POSTURES):
        if not posture_is_safe(arm, posture):
            raise SystemExit(f"posture {index + 1} is outside the safe stroke or gravity limit")
        ratio = gravity_ratio(arm, posture)
        for joint in range(N):
            interval = stroke_interval(posture, joint)
            for end in interval:
                sample = posture.copy()
                sample[joint] = end
                ratio = max(ratio, gravity_ratio(arm, sample))
        worst = max(worst, ratio)
        safe.append(index + 1)
    print(f"postures {safe} max gravity ratio {worst:.3f}", flush=True)

    traveled, speed, phase = trapezoid_scalar(0.0, 1.0, 0.2, 0.3)
    if traveled != 0.0 or phase != "accel":
        raise SystemExit("trapezoid did not start from rest")
    total_guess = 0.0
    saw_cruise = False
    for step in range(1, 2000):
        traveled, speed, phase = trapezoid_scalar(0.01 * step, 1.0, 0.2, 0.3)
        if phase == "cruise":
            saw_cruise = True
            if abs(speed - 0.2) > 1e-9:
                raise SystemExit("cruise speed is not constant")
        if phase == "done":
            total_guess = 0.01 * step
            break
    if not saw_cruise or abs(traveled - 1.0) > 1e-6:
        raise SystemExit("trapezoid did not finish the stroke")
    del total_guess

    position = POSTURES[0]
    regressor = arm.moment_regressor(position)
    body = 2
    original = pin.Inertia(arm.model.inertias[body])
    mass = float(original.mass)
    lever = np.array(original.lever, float).copy()
    epsilon = 1e-6
    lever[0] += epsilon / mass
    arm.model.inertias[body] = pin.Inertia(mass, lever, original.inertia)
    perturbed = arm.gravity(position)
    arm.model.inertias[body] = original
    column = (perturbed - arm.gravity(position)) / epsilon
    # inertias[2] is joint2, the second moving body; its hx column is index 3.
    if np.linalg.norm(column - regressor[:, 3]) > 1e-6:
        raise SystemExit("first-moment regressor does not match a center-of-mass perturbation")

    delta_h = np.zeros(N_H)
    delta_h[0] = 0.02
    delta_h[4] = -0.015
    bias = np.array([0.08, -0.05, 0.04, 0.01, -0.008, 0.006])
    coulomb = np.array([0.40, 0.30, 0.0, 0.0, 0.0, 0.0])
    viscous = np.array([0.30, 0.20, 0.0, 0.0, 0.0, 0.0])
    rows = []
    for posture_index, posture in enumerate(POSTURES[:2]):
        for joint in (0, 1):
            for speed in SPEEDS:
                for direction in (1, -1):
                    for center in np.linspace(-0.20, 0.20, 5):
                        configuration = posture.copy()
                        configuration[joint] += center + direction * 0.01
                        actual = direction * 0.8 * speed
                        velocity = np.eye(N)[joint] * actual
                        regressor = arm.moment_regressor(configuration, velocity)[joint]
                        measured = float(
                            regressor @ delta_h + bias[joint]
                            + coulomb[joint] * direction
                            + viscous[joint] * actual)
                        rows.append(dict(
                            joint=joint,
                            posture=posture_index,
                            speed=float(speed),
                            dq=float(actual),
                            y=measured,
                            regressor=regressor.copy(),
                            role="train" if speed < HOLD_SPEED else "friction",
                        ))
    train = [row for row in rows if row["role"] == "train"]
    held = [row for row in rows if row["role"] == "friction"]
    model = solve_from_rows(train, identify_friction=True)
    if np.max(np.abs(np.asarray(model["fc"])[:2] - coulomb[:2])) > 1e-3:
        raise SystemExit(f"Coulomb friction was not recovered: {model['fc']}")
    if np.max(np.abs(np.asarray(model["fv"])[:2] - viscous[:2])) > 1e-3:
        raise SystemExit(f"viscous friction was not recovered from measured speed: {model['fv']}")
    if abs(float(model["fv"][0]) - 0.24) < 1e-3:
        raise SystemExit("viscous friction followed the commanded speed instead of the measured speed")
    held_score = score_rows(held, model)
    if held_score[2]["mean_rmse"] is None or held_score[2]["mean_rmse"] > 1e-3:
        raise SystemExit(f"held-out speed RMSE {held_score[2]['mean_rmse']}")
    one_speed = [row for row in train if row["joint"] == 0 and abs(row["speed"] - SPEEDS[0]) < 1e-9]
    frozen = solve_from_rows(one_speed, identify_friction=True)
    if frozen["fv_identified"][0] or abs(float(frozen["fv"][0])) > 1e-9:
        raise SystemExit(f"a single speed identified viscous friction: {frozen['fv']}")
    reasons, _friction_score, _gravity_score = decide_acceptance(
        train, held, [], model, None, None)
    if not reasons:
        raise SystemExit("an incomplete joint set was accepted")
    print(
        f"self-check passed  held-out RMSE {held_score[2]['mean_rmse']:.3e}  "
        f"fv {model['fv'][0]:.4f}",
        flush=True)


def serve():
    import rclpy
    arm = ArmModel()
    kept = [posture for posture in POSTURES if posture_is_safe(arm, posture)]
    if len(kept) != len(POSTURES):
        raise SystemExit("one or more background postures failed the safety check")
    print(f"open http://{HOST}:{PORT}", flush=True)
    print(f"batches {N * len(kept)}", flush=True)
    server = ReuseServer((HOST, PORT), Handler)
    rclpy.init()
    app = App(kept)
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
    parser.add_argument("--check", action="store_true", help="check the pairing math without moving the arm")
    parser.add_argument("--fit", action="store_true", help="fit the compensation from logs already on disk")
    args = parser.parse_args()
    if args.check:
        self_check()
    elif args.fit:
        result = run_fit(ArmModel(), write=True)
        print(result["text"], flush=True)
        if not result.get("ok"):
            raise SystemExit(1)
    else:
        serve()


if __name__ == "__main__":
    main()
