#!/usr/bin/env python3
"""Offline fit and validation for 全补偿V2.

This script does not import ROS and does not publish joint commands. It reads
existing logs, reproduces the frozen 全补偿V1 baseline, and fits the November 1
motion model only when a new collection has three centers, six joints, three
speeds, both directions, and three rounds. Loaded trials never enter the fit.
The current three static empty segments are a failure baseline, not a hold model.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import lsq_linear

N = 6
VELOCITY_MIN = 0.03
SPEEDS = (0.06, 0.12, 0.24)
HOLD_REPEAT = 2
HOLD_POSTURE = 2
HOLD_SPEED = 0.24
MOVING_MATCH = 0.0015
OTHER_MATCH = 0.003
SPEED_MATCH = 0.10
RANK_RATIO = 1e-4
H_SCALE = 0.05
B_SCALE = 0.20
RATED = np.array([9.0, 9.0, 9.0, 1.6, 1.6, 1.6])
DW = np.array([5.0, 5.0, 5.0, 0.5, 0.5, 0.5])
HOLD_SCALE = np.array([0.03, 0.04, 0.04, 0.08, 0.12, 0.05])
P0 = np.array([0.014, 0.582, -0.785, -1.0, -0.50, -0.002])
POSTURES = np.array([
    [0.014, 0.582, -0.785, -1.0, -0.50, -0.002],
    [-0.30, 0.90, -0.55, 1.10, -1.20, -0.15],
    [0.45, 0.30, -1.15, 0.20, -0.85, 0.30],
], dtype=float)
MASS_KG = 0.4422
GRAVITY_ACCEL = 9.80665
TRUTH_FZ = -MASS_KG * GRAVITY_ACCEL
SINGULAR_THRESHOLD = 0.05
LAMBDA_SINGULAR = 0.08
MOMENT_COLUMNS = tuple(
    index for body in range(N) for index in (10 * body + 1, 10 * body + 2, 10 * body + 3))

ROOT = Path("/root/first_genration_arm_controllers_plus")
DATA_ROOT = ROOT / "data" / "empty_compensation"
LOG_DIR = DATA_ROOT / "logs"
STATIC_DIR = ROOT / "data" / "static_hold_wrench" / "20261030_205419"
URDF_FALLBACK = (
    ROOT / "install" / "a_l1_description" / "share" / "a_l1_description" / "urdf" / "a_l1_sim.urdf")
MODEL_V2 = DATA_ROOT / "model_v2.json"
MODEL_V3 = DATA_ROOT / "model_v3.json"
REPORT_PATH = DATA_ROOT / "v2_report.json"
REPORT_V3 = DATA_ROOT / "v3_report.json"


def urdf_path():
    if URDF_FALLBACK.exists():
        return str(URDF_FALLBACK)
    raise RuntimeError(f"URDF not found at {URDF_FALLBACK}")


def as_list(values):
    return [float(value) for value in np.asarray(values, float).reshape(-1)]


class ArmModel:
    def __init__(self, path=None):
        self.model = pin.buildModelFromUrdf(path or urdf_path())
        self.data = self.model.createData()
        self.link6 = self.model.getFrameId("link6")
        if self.link6 >= len(self.model.frames) or self.model.nq != N:
            raise RuntimeError("URDF does not contain six joints and link6")

    def rnea(self, position, velocity, acceleration):
        return np.asarray(pin.rnea(
            self.model, self.data,
            np.asarray(position, float),
            np.asarray(velocity, float),
            np.asarray(acceleration, float)), float).reshape(N)

    def moment_regressor(self, position):
        """Gravity first-moment columns at zero velocity and acceleration."""
        zeros = np.zeros(N)
        full = np.asarray(pin.computeJointTorqueRegressor(
            self.model, self.data, np.asarray(position, float), zeros, zeros), float)
        return full[:, MOMENT_COLUMNS]

    def jacobian(self, position):
        position = np.asarray(position, float)
        pin.computeJointJacobians(self.model, self.data, position)
        pin.updateFramePlacements(self.model, self.data)
        return np.asarray(pin.getFrameJacobian(
            self.model, self.data, self.link6, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED), float)


def solve_wrench(jacobian, rhs):
    """Solve J^T f = rhs with the static-hold damping rule."""
    left, singular, right = np.linalg.svd(np.asarray(jacobian, float), full_matrices=True)
    rhs = np.asarray(rhs, float)
    gain = np.zeros(N)
    for axis, sigma in enumerate(singular):
        lam = LAMBDA_SINGULAR if sigma < SINGULAR_THRESHOLD else 0.0
        denominator = sigma * sigma + lam * lam
        modal = float(right[axis] @ rhs)
        gain[axis] = sigma / denominator * modal if denominator > 0.0 else 0.0
    return left @ gain


def minimum_norm_svd(design, target, lambda_h, lambda_b):
    """Identifiable minimum-norm solve, then a ridge inside that subspace."""
    design = np.asarray(design, float)
    target = np.asarray(target, float)
    scale = np.linalg.norm(design, axis=0)
    inactive = scale < 1e-8
    scale[inactive] = 1.0
    scaled = design / scale
    _left, singular, right = np.linalg.svd(scaled, full_matrices=False)
    singular = np.asarray(singular, float)
    if singular.size == 0 or float(singular[0]) <= 0.0:
        return np.zeros(design.shape[1]), 0, []
    rank = int(np.sum(singular > RANK_RATIO * float(singular[0])))
    if rank == 0:
        return np.zeros(design.shape[1]), 0, [float(value) for value in singular]
    basis = right[:rank].T / scale[:, None]
    response = scaled @ (right[:rank].T)
    gram = response.T @ response
    linear = response.T @ target
    weight = np.zeros(design.shape[1])
    weight[:3 * N] = math.sqrt(max(lambda_h, 0.0)) / H_SCALE
    weight[3 * N:] = math.sqrt(max(lambda_b, 0.0)) / B_SCALE
    penalty = basis * weight[:, None]
    gram = gram + penalty.T @ penalty
    try:
        coeff = np.linalg.solve(gram, linear)
    except np.linalg.LinAlgError:
        coeff = np.linalg.lstsq(gram, linear, rcond=None)[0]
    theta = basis @ coeff
    theta[inactive] = 0.0
    return theta, rank, [float(value) for value in singular]


def huber_weights(residual, scale):
    residual = np.abs(np.asarray(residual, float))
    weights = np.ones(residual.shape[0])
    large = residual > scale
    weights[large] = scale / np.maximum(residual[large], 1e-12)
    return weights


def fit_gravity(pairs, lambda_h, lambda_b, huber, target_key="zg"):
    design = np.zeros((len(pairs), 3 * N + N))
    target = np.zeros(len(pairs))
    for index, pair in enumerate(pairs):
        design[index, :3 * N] = pair["regressor"]
        design[index, 3 * N + int(pair["joint"])] = 1.0
        target[index] = float(pair[target_key])
    theta, rank, singular = minimum_norm_svd(design, target, lambda_h, lambda_b)
    for _round in range(8):
        weights = huber_weights(design @ theta - target, huber)
        theta, rank, singular = minimum_norm_svd(
            design * weights[:, None], target * weights, lambda_h, lambda_b)
    return theta, rank, singular


def gravity_rmse(pairs, theta, target_key="zg"):
    if not pairs:
        return None
    error = []
    for pair in pairs:
        predicted = float(pair["regressor"] @ theta[:3 * N] + theta[3 * N + int(pair["joint"])])
        error.append(float(pair[target_key]) - predicted)
    error = np.asarray(error, float)
    return float(np.sqrt(np.mean(error ** 2)))


def select_hyperparams(pairs, target_key="zg"):
    repeats = sorted({int(pair["repeat"]) for pair in pairs})
    if len(repeats) < 2:
        return 1e-4, 1e-4, 0.05
    hold = repeats[-1]
    train = [pair for pair in pairs if int(pair["repeat"]) != hold]
    validation = [pair for pair in pairs if int(pair["repeat"]) == hold]
    if not train or not validation:
        return 1e-4, 1e-4, 0.05
    best = None
    for lam in (0.0, 1e-6, 1e-4, 1e-2):
        for huber in (0.02, 0.05, 0.10):
            theta, _rank, _singular = fit_gravity(train, lam, lam, huber, target_key)
            score = gravity_rmse(validation, theta, target_key)
            if best is None or score < best[0]:
                best = (score, lam, huber)
    return best[1], best[1], best[2]


def fit_bounded_line(speeds, targets, with_viscous, huber):
    speeds = np.asarray(speeds, float)
    targets = np.asarray(targets, float)
    columns = 2 if with_viscous else 1
    design = np.ones((len(speeds), columns))
    if with_viscous:
        design[:, 1] = speeds
    values = np.zeros(columns)
    for _round in range(6):
        weights = np.sqrt(huber_weights(design @ values - targets, huber))
        fitted = lsq_linear(
            design * weights[:, None], targets * weights,
            bounds=(0.0, np.inf), lsmr_tol=1e-12, max_iter=200)
        values = np.asarray(fitted.x, float)
    return values


def fit_friction(pairs, with_viscous, huber):
    coulomb = np.zeros(N)
    viscous = np.zeros(N)
    for joint in range(N):
        rows = [pair for pair in pairs if int(pair["joint"]) == joint]
        if not rows:
            continue
        speeds = [float(pair["u"]) for pair in rows]
        targets = [float(pair["zf"]) for pair in rows]
        distinct = {round(speed, 3) for speed in speeds}
        use_viscous = with_viscous and len(distinct) >= 2
        values = fit_bounded_line(speeds, targets, use_viscous, huber)
        coulomb[joint] = float(values[0])
        if use_viscous:
            viscous[joint] = float(values[1])
    return coulomb, viscous


def friction_error(pairs, coulomb, viscous):
    if not pairs:
        return None
    error = []
    for pair in pairs:
        joint = int(pair["joint"])
        predicted = coulomb[joint] + viscous[joint] * float(pair["u"])
        error.append(abs(float(pair["zf"]) - predicted))
    return float(np.mean(error))


def keep_viscous(train, round_pairs, posture_pairs, huber):
    plain_c, plain_v = fit_friction(train, False, huber)
    full_c, full_v = fit_friction(train, True, huber)
    plain_round = friction_error(round_pairs, plain_c, plain_v)
    full_round = friction_error(round_pairs, full_c, full_v)
    plain_posture = friction_error(posture_pairs, plain_c, plain_v)
    full_posture = friction_error(posture_pairs, full_c, full_v)
    improved = (
        plain_round is not None and full_round is not None
        and plain_posture is not None and full_posture is not None
        and full_round < plain_round - 1e-6
        and full_posture < plain_posture - 1e-6)
    chosen = (full_c, full_v) if improved else (plain_c, plain_v)
    return chosen[0], chosen[1], bool(improved), dict(
        plain_round=plain_round,
        viscous_round=full_round,
        plain_posture=plain_posture,
        viscous_posture=full_posture,
    )


def predict_torque(model, position_row, joint, velocity):
    delta_h = np.asarray(model["delta_h"], float)
    bias = np.asarray(model["bias"], float)
    predicted = float(position_row @ delta_h + bias[joint])
    if abs(velocity) > VELOCITY_MIN:
        predicted += (
            float(model["fc"][joint]) * float(np.sign(velocity))
            + float(model["fv"][joint]) * float(velocity))
    return predicted


def score_joint_errors(rows):
    if not rows:
        return None
    values = np.asarray(rows, float)
    return dict(
        rmse=float(np.sqrt(np.mean(values ** 2))),
        bias=float(np.mean(values)),
        p95=float(np.percentile(np.abs(values), 95)),
        count=int(values.size),
    )


def score_motion_samples(arm, model, samples):
    grouped = [[] for _joint in range(N)]
    for sample in samples:
        if sample.get("phase") != "cruise":
            continue
        joint = int(sample["joint"])
        velocity = float(np.asarray(sample["dq"], float)[joint])
        if abs(velocity) <= VELOCITY_MIN:
            continue
        q = np.asarray(sample["q"], float)
        tau = float(np.asarray(sample["tau"], float)[joint])
        tau0 = float(np.asarray(sample["tau0"], float)[joint])
        residual = tau - tau0 - predict_torque(
            model, arm.moment_regressor(q)[joint], joint, velocity)
        grouped[joint].append(residual)
    return [score_joint_errors(grouped[joint]) for joint in range(N)]


def scaled_wrench(rows):
    """Constant wrench from valid joint equations. Force and moment stay separate."""
    if not rows:
        return None
    design = np.vstack([row["a"] for row in rows])
    target = np.array([row["y"] for row in rows], float)
    weight = np.array([row["w"] for row in rows], float)
    design = design * weight[:, None]
    target = target * weight
    scale = np.linalg.norm(design, axis=0)
    scale[scale < 1e-8] = 1.0
    scaled = design / scale
    _left, singular, right = np.linalg.svd(scaled, full_matrices=False)
    if singular.size == 0 or float(singular[0]) <= 0.0:
        return None
    rank = int(np.sum(singular > RANK_RATIO * float(singular[0])))
    if rank < N:
        return dict(wrench=None, rank=rank, singular=[float(value) for value in singular])
    response = scaled @ right[:rank].T
    coeff = np.linalg.lstsq(response, target, rcond=None)[0]
    z = (right[:rank].T @ coeff) / scale
    wrench = DW * z
    return dict(
        wrench=as_list(wrench),
        force_norm=float(np.linalg.norm(wrench[:3])),
        moment_norm=float(np.linalg.norm(wrench[3:])),
        rank=rank,
        singular=[float(value) for value in singular],
    )


def motion_wrench_rows(arm, model, samples):
    grouped = {}
    for sample in samples:
        if sample.get("phase") != "cruise":
            continue
        joint = int(sample["joint"])
        velocity = float(np.asarray(sample["dq"], float)[joint])
        if abs(velocity) <= VELOCITY_MIN:
            continue
        q = np.asarray(sample["q"], float)
        tau = np.asarray(sample["tau"], float)
        tau0 = np.asarray(sample["tau0"], float)
        predicted = tau0.copy()
        row = arm.moment_regressor(q)
        predicted += row @ np.asarray(model["delta_h"], float)
        predicted += np.asarray(model["bias"], float)
        predicted[joint] += (
            float(model["fc"][joint]) * float(np.sign(velocity))
            + float(model["fv"][joint]) * float(velocity))
        y = predicted - tau
        jacobian = arm.jacobian(q)
        grouped.setdefault(int(sample["posture"]), []).append(dict(
            a=jacobian[:, joint] * DW,
            y=float(y[joint]),
            w=1.0 / float(RATED[joint]),
        ))
    report = {}
    for posture, rows in sorted(grouped.items()):
        solved = scaled_wrench(rows)
        if solved and solved.get("wrench") is not None:
            wrench = solved["wrench"]
            solved["force_error"] = float(np.linalg.norm(wrench[:3]))
            solved["moment_error"] = float(np.linalg.norm(wrench[3:]))
        report[str(posture)] = solved
    return report


def rms_vectors(errors):
    if not errors:
        return None
    stacked = np.asarray(errors, float)
    return float(np.sqrt(np.mean(np.sum(stacked ** 2, axis=1))))


def axis_force(errors):
    """Per-axis mean and RMSE of force error. error = estimate minus truth."""
    if not errors:
        return None
    stacked = np.asarray(errors, float)
    return dict(
        mean=as_list(np.mean(stacked, axis=0)),
        rmse=as_list(np.sqrt(np.mean(stacked ** 2, axis=0))),
    )


def loaded_rejected(empty_before, empty_after, loaded_before, loaded_after):
    """Reject a candidate that improves empty force error and worsens loaded force error."""
    if None in (empty_before, empty_after, loaded_before, loaded_after):
        return False
    return empty_after < empty_before - 1e-6 and loaded_after > loaded_before + 1e-6


def load_logs():
    samples = []
    for path in sorted(LOG_DIR.glob("*_p*_j*.done")):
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


def collection_status(samples):
    keys = set()
    missing_repeat = 0
    for sample in samples:
        if sample.get("phase") != "cruise":
            continue
        if "repeat" not in sample:
            missing_repeat += 1
            continue
        keys.add((
            int(sample["posture"]),
            int(sample["joint"]),
            round(float(sample["speed"]), 3),
            int(sample["direction"]),
            int(sample["repeat"]),
        ))
    postures = {key[0] for key in keys}
    joints = {key[1] for key in keys}
    speeds = {key[2] for key in keys}
    directions = {key[3] for key in keys}
    repeats = {key[4] for key in keys}
    required = []
    for posture in range(3):
        for joint in range(N):
            for speed in SPEEDS:
                for direction in (1, -1):
                    for repeat in range(3):
                        required.append((posture, joint, speed, direction, repeat))
    present = sum(1 for key in required if key in keys)
    ready = present == len(required) and missing_repeat == 0
    if ready:
        reason = "采集合同已满足。"
    else:
        reason = (
            f"现有完成扫描只有 {len(repeats)} 个重复编号，需要 3 轮。"
            f"三中心六关节三速度正反三轮共 {len(required)} 条，现有 {present} 条。"
            "这批日志只复现全补偿V1，不写入 V2 运动参数。")
    return dict(
        ready=ready,
        reason=reason,
        sweeps=len(keys),
        required_sweeps=len(required),
        present_required=present,
        postures=sorted(postures),
        joints=sorted(joints),
        speeds=sorted(speeds),
        directions=sorted(directions),
        repeats=sorted(repeats),
        missing_repeat_samples=missing_repeat,
    )


def _monotonic(rows, joint):
    rows = sorted(rows, key=lambda row: float(row["q"][joint]))
    kept = []
    last = -1e9
    for row in rows:
        position = float(row["q"][joint])
        if position <= last + 1e-9:
            continue
        kept.append(row)
        last = position
    return kept


def _nearest_gap(grid, query):
    position = int(np.searchsorted(grid, query))
    gap = 1e9
    if position < len(grid):
        gap = min(gap, abs(float(grid[position]) - query))
    if position > 0:
        gap = min(gap, abs(float(grid[position - 1]) - query))
    return gap


def pair_sweeps(samples):
    """Pair opposite cruises at the same measured moving-joint angle."""
    groups = {}
    for sample in samples:
        if sample.get("phase") != "cruise" or "repeat" not in sample:
            continue
        key = (
            int(sample["posture"]),
            int(sample["joint"]),
            round(float(sample["speed"]), 3),
            int(sample["repeat"]),
            int(sample["direction"]),
        )
        groups.setdefault(key, []).append(sample)
    pairs = []
    rejected = dict(no_opposite=0, short_overlap=0, moving_gap=0, other_joint=0, speed=0)
    seen = {}
    for key, rows in groups.items():
        posture, joint, speed, repeat, direction = key
        if direction != 1:
            continue
        opposite = groups.get((posture, joint, speed, repeat, -1))
        if not opposite:
            rejected["no_opposite"] += 1
            continue
        plus = _monotonic([
            row for row in rows
            if float(row["dq"][joint]) > VELOCITY_MIN
        ], joint)
        minus = _monotonic([
            row for row in opposite
            if float(row["dq"][joint]) < -VELOCITY_MIN
        ], joint)
        if len(plus) < 2 or len(minus) < 2:
            rejected["short_overlap"] += 1
            continue
        q_plus = np.array([float(row["q"][joint]) for row in plus])
        q_minus = np.array([float(row["q"][joint]) for row in minus])
        lo = max(float(q_plus[0]), float(q_minus[0]))
        hi = min(float(q_plus[-1]), float(q_minus[-1]))
        if hi - lo < MOVING_MATCH:
            rejected["short_overlap"] += 1
            continue
        minus_q = np.array([float(row["q"][joint]) for row in minus])
        minus_other = np.array([row["q"] for row in minus], float)
        minus_speed = np.array([abs(float(row["dq"][joint])) for row in minus])
        minus_tau = np.array([float(row["tau"][joint]) for row in minus])
        minus_tau0 = np.array([float(row["tau0"][joint]) for row in minus])
        for row, position in zip(plus, q_plus):
            if position < lo or position > hi:
                continue
            if _nearest_gap(minus_q, float(position)) > MOVING_MATCH:
                rejected["moving_gap"] += 1
                continue
            other = np.array([
                float(np.interp(position, minus_q, minus_other[:, axis]))
                for axis in range(N)
            ])
            q_plus_now = np.asarray(row["q"], float)
            other[joint] = q_plus_now[joint]
            if float(np.max(np.abs(other - q_plus_now))) > OTHER_MATCH:
                rejected["other_joint"] += 1
                continue
            speed_plus = abs(float(row["dq"][joint]))
            speed_minus = float(np.interp(position, minus_q, minus_speed))
            if abs(speed_plus - speed_minus) > SPEED_MATCH * max(speed_plus, speed_minus, 1e-9):
                rejected["speed"] += 1
                continue
            y_plus = float(row["tau"][joint]) - float(row["tau0"][joint])
            y_minus = float(np.interp(position, minus_q, minus_tau - minus_tau0))
            q_pair = 0.5 * (q_plus_now + other)
            pairs.append(dict(
                posture=posture,
                joint=joint,
                speed=speed,
                repeat=repeat,
                q=q_pair,
                u=0.5 * (speed_plus + speed_minus),
                zg=0.5 * (y_plus + y_minus),
                zf=0.5 * (y_plus - y_minus),
            ))
            seen[(posture, joint, speed, repeat)] = True
    return pairs, rejected, len(seen)


def attach_regressors(arm, pairs):
    for pair in pairs:
        pair["regressor"] = arm.moment_regressor(pair["q"])[int(pair["joint"])].copy()
    return pairs


def configure_holdout(pairs):
    """Use the last recorded repeat when a third round was not collected."""
    global HOLD_REPEAT
    repeats = sorted({int(pair["repeat"]) for pair in pairs})
    if repeats and HOLD_REPEAT not in repeats:
        HOLD_REPEAT = int(repeats[-1])
    return HOLD_REPEAT


def split_pairs(pairs):
    def is_round(pair):
        return int(pair["repeat"]) == HOLD_REPEAT

    def is_posture(pair):
        return int(pair["posture"]) == HOLD_POSTURE

    def is_speed(pair):
        return abs(float(pair["speed"]) - HOLD_SPEED) < 1e-9

    train, round_pairs, posture_pairs, speed_pairs = [], [], [], []
    for pair in pairs:
        if is_round(pair):
            round_pairs.append(pair)
        if is_posture(pair):
            posture_pairs.append(pair)
        if is_speed(pair):
            speed_pairs.append(pair)
        if not is_round(pair) and not is_posture(pair) and not is_speed(pair):
            train.append(pair)
    return train, round_pairs, posture_pairs, speed_pairs


def fit_motion(arm, pairs):
    train, round_pairs, posture_pairs, speed_pairs = split_pairs(pairs)
    joints = {int(pair["joint"]) for pair in train}
    if len(train) < 12 or joints != set(range(N)):
        return None, "训练集没有覆盖六个关节，不写入运动参数。"
    if not round_pairs or not posture_pairs or not speed_pairs:
        return None, "缺少整轮、整构型或整速度档留出，不写入运动参数。"
    lambda_h, lambda_b, huber = select_hyperparams(train)
    theta, rank, singular = fit_gravity(train, lambda_h, lambda_b, huber)
    coulomb, viscous, viscous_kept, friction_compare = keep_viscous(
        train, round_pairs, posture_pairs, huber)
    model = dict(
        delta_h=as_list(theta[:3 * N]),
        bias=as_list(theta[3 * N:]),
        fc=as_list(coulomb),
        fv=as_list(viscous),
        viscous_kept=viscous_kept,
        rank=int(rank),
        parameter_count=24,
        singular_values=singular,
        nullspace="minimum_norm_identifiable_subspace",
        lambda_h=float(lambda_h),
        lambda_b=float(lambda_b),
        huber=float(huber),
        holdout=dict(repeat=HOLD_REPEAT, posture=HOLD_POSTURE, speed=HOLD_SPEED),
        friction_compare=friction_compare,
        train_pairs=len(train),
        validation_pairs=dict(
            round=len(round_pairs), posture=len(posture_pairs), speed=len(speed_pairs)),
    )
    validation = dict(
        train_zg_rmse=gravity_rmse(train, theta),
        round_zg_rmse=gravity_rmse(round_pairs, theta),
        posture_zg_rmse=gravity_rmse(posture_pairs, theta),
        speed_zg_rmse=gravity_rmse(speed_pairs, theta),
        round_zf_error=friction_error(round_pairs, coulomb, viscous),
        posture_zf_error=friction_error(posture_pairs, coulomb, viscous),
        speed_zf_error=friction_error(speed_pairs, coulomb, viscous),
    )
    asymmetry = []
    for pair in train:
        joint = int(pair["joint"])
        asymmetry.append(float(pair["zf"]) - coulomb[joint] - viscous[joint] * float(pair["u"]))
    validation["train_asymmetry_rms"] = float(np.sqrt(np.mean(np.square(asymmetry)))) if asymmetry else None
    model["validation"] = validation
    return model, "运动模型已在留出轨迹上拟合。"


def cruise_rows(arm, samples):
    """One regression row per sliding cruise sample. Both directions stay in the fit."""
    rows = []
    for sample in samples:
        if sample.get("phase") != "cruise" or "repeat" not in sample:
            continue
        joint = int(sample["joint"])
        velocity = float(np.asarray(sample["dq"], float)[joint])
        if abs(velocity) <= VELOCITY_MIN:
            continue
        position = np.asarray(sample["q"], float)
        torque = np.asarray(sample["tau"], float)
        tau0 = np.asarray(sample["tau0"], float)
        rows.append(dict(
            posture=int(sample["posture"]),
            joint=joint,
            speed=round(float(sample["speed"]), 3),
            repeat=int(sample["repeat"]),
            direction=int(sample["direction"]),
            regressor=arm.moment_regressor(position)[joint].copy(),
            y=float(torque[joint] - tau0[joint]),
        ))
    return rows


def fit_frictionless(samples_or_rows, arm=None):
    """Fit first moments and bias with no friction parameter."""
    rows = samples_or_rows if arm is None else cruise_rows(arm, samples_or_rows)
    if not rows:
        return None, "没有可拟合的空载等速样本。"
    configure_holdout(rows)
    train, round_rows, posture_rows, speed_rows = split_pairs(rows)
    joints = {int(row["joint"]) for row in train}
    if len(train) < 12 or joints != set(range(N)):
        return None, "无摩擦拟合的训练集没有覆盖六个关节。"
    if not round_rows or not posture_rows or not speed_rows:
        return None, "无摩擦拟合缺少整轮、整构型或整速度档留出。"
    lambda_h, lambda_b, huber = select_hyperparams(train, "y")
    theta, rank, singular = fit_gravity(train, lambda_h, lambda_b, huber, "y")
    model = dict(
        delta_h=as_list(theta[:3 * N]),
        bias=as_list(theta[3 * N:]),
        fc=as_list(np.zeros(N)),
        fv=as_list(np.zeros(N)),
        friction="none",
        viscous_kept=False,
        rank=int(rank),
        parameter_count=24,
        singular_values=singular,
        nullspace="minimum_norm_identifiable_subspace",
        lambda_h=float(lambda_h),
        lambda_b=float(lambda_b),
        huber=float(huber),
        holdout=dict(repeat=HOLD_REPEAT, posture=HOLD_POSTURE, speed=HOLD_SPEED),
        train_samples=len(train),
        validation_samples=dict(
            round=len(round_rows), posture=len(posture_rows), speed=len(speed_rows)),
        validation=dict(
            train_rmse=gravity_rmse(train, theta, "y"),
            round_rmse=gravity_rmse(round_rows, theta, "y"),
            posture_rmse=gravity_rmse(posture_rows, theta, "y"),
            speed_rmse=gravity_rmse(speed_rows, theta, "y"),
        ),
    )
    return model, "无摩擦模型已在留出轨迹上拟合。"


def fit_hold(intervals, motion_model):
    """Local hold torque. Refuses when the motion model is not frozen or coverage is thin."""
    if motion_model is None:
        return None, "运动模型尚未冻结，不拟合保持模型。"
    usable = []
    for interval in intervals:
        direction = interval.get("h")
        if direction is None or any(value not in (-1, 1) for value in direction):
            continue
        if "repeat" not in interval or "q" not in interval or "u" not in interval:
            continue
        usable.append(interval)
    repeats = {int(interval["repeat"]) for interval in usable}
    targets = {int(interval.get("target", 0)) for interval in usable}
    if len(repeats) < 3 or len(targets) < 2 or len(usable) < 12:
        return None, "停止区间不足以训练保持模型。现有静止空载只作为失败基线。"
    train = [interval for interval in usable if int(interval["repeat"]) != HOLD_REPEAT]
    held = [interval for interval in usable if int(interval["repeat"]) == HOLD_REPEAT]
    if not train or not held:
        return None, "保持模型没有完整第三轮可留出。"
    coefficients = []
    errors = []
    for joint in range(N):
        design = []
        target = []
        for interval in train:
            x = (np.asarray(interval["q"], float) - P0) / HOLD_SCALE
            design.append(np.concatenate([[1.0], x, [float(interval["h"][joint])]]))
            target.append(float(np.asarray(interval["u"], float)[joint]))
        design = np.asarray(design, float)
        target = np.asarray(target, float)
        theta, _rank, _singular = minimum_norm_svd(design, target, 0.0, 0.0)
        coefficients.append(as_list(theta))
        for interval in held:
            x = (np.asarray(interval["q"], float) - P0) / HOLD_SCALE
            row = np.concatenate([[1.0], x, [float(interval["h"][joint])]])
            errors.append(float(np.asarray(interval["u"], float)[joint]) - float(row @ theta))
    model = dict(
        coefficients=coefficients,
        reference=as_list(P0),
        scale=as_list(HOLD_SCALE),
        holdout_repeat=HOLD_REPEAT,
        holdout_rmse=float(np.sqrt(np.mean(np.square(errors)))),
        epsilon_p95=float(np.percentile(np.abs(errors), 95)),
        train_intervals=len(train),
        holdout_intervals=len(held),
    )
    return model, "保持模型已用留出轮次拟合。"


def v1_baseline(arm, samples):
    path = DATA_ROOT / "model_v1.json"
    model = json.loads(path.read_text())
    chosen = [
        sample for sample in samples
        if sample.get("phase") == "cruise" and abs(float(sample.get("speed", 0.0)) - HOLD_SPEED) < 1e-9
    ]
    per_joint = score_motion_samples(arm, model, chosen)
    scored = [item["rmse"] for item in per_joint if item]
    information = np.zeros((N, N))
    linear = np.zeros(N)
    used = 0
    for sample in chosen:
        joint = int(sample["joint"])
        velocity = float(np.asarray(sample["dq"], float)[joint])
        if abs(velocity) <= VELOCITY_MIN:
            continue
        q = np.asarray(sample["q"], float)
        tau = np.asarray(sample["tau"], float)
        tau0 = np.asarray(sample["tau0"], float)
        residual = tau - tau0
        residual[joint] -= predict_torque(
            model, arm.moment_regressor(q)[joint], joint, velocity)
        column = arm.jacobian(q)[:, joint]
        information += np.outer(column, column)
        linear += column * float(residual[joint])
        used += 1
    scale = max(float(np.trace(information)) / N, 1e-6)
    wrench = np.linalg.solve(information + 0.01 * scale * np.eye(N), linear)
    return dict(
        name="全补偿V1",
        holdout_speed=HOLD_SPEED,
        samples=used,
        mean_rmse=None if not scored else float(np.mean(scored)),
        joints=per_joint,
        wrench=as_list(wrench),
        wrench_norm=float(np.linalg.norm(wrench)),
        stored_accepted_mean_rmse=model.get("accepted_mean_rmse"),
    )


def static_segments():
    path = STATIC_DIR / "samples.jsonl"
    groups = {}
    compared = []
    with path.open() as handle:
        for line in handle:
            sample = json.loads(line)
            label = sample.get("segment_label")
            if label not in ("empty", "loaded"):
                continue
            gravity = np.asarray(sample["gravity"], float)
            tau = np.asarray(sample["tau"], float)
            jacobian = np.asarray(sample["jacobian"], float)
            residual = gravity - tau
            solved = solve_wrench(jacobian, residual)
            stored = np.asarray(sample["wrench_jacobian"], float)
            compared.append(float(np.max(np.abs(solved - stored))))
            key = (int(sample["segment_id"]), label)
            bucket = groups.setdefault(key, dict(residual=[], wrench=[], q=[]))
            bucket["residual"].append(residual)
            bucket["wrench"].append(solved)
            bucket["q"].append(np.asarray(sample["q"], float))
    segments = []
    for (segment_id, label), bucket in sorted(groups.items()):
        segments.append(dict(
            id=segment_id,
            label=label,
            count=len(bucket["wrench"]),
            residual=np.mean(bucket["residual"], axis=0),
            wrench=np.mean(bucket["wrench"], axis=0),
            q=np.mean(bucket["q"], axis=0),
            residuals=np.asarray(bucket["residual"], float),
            jacobians=None,
            wrenches=np.asarray(bucket["wrench"], float),
        ))
    return segments, float(np.max(compared)) if compared else None


def force_moment_errors(segment_wrenches, labels):
    empty_force, empty_moment, loaded_force, loaded_moment = [], [], [], []
    truth_loaded = np.array([0.0, 0.0, TRUTH_FZ])
    for wrench, label in zip(segment_wrenches, labels):
        wrench = np.asarray(wrench, float)
        if label == "empty":
            empty_force.append(wrench[:3])
            empty_moment.append(wrench[3:])
        else:
            loaded_force.append(wrench[:3] - truth_loaded)
            loaded_moment.append(wrench[3:])
    return dict(
        empty_force=rms_vectors(empty_force),
        empty_moment=rms_vectors(empty_moment),
        loaded_force=rms_vectors(loaded_force),
        loaded_moment=rms_vectors(loaded_moment),
        empty_axes=axis_force(empty_force),
        loaded_axes=axis_force(loaded_force),
    )


def zero_model():
    return dict(
        delta_h=as_list(np.zeros(3 * N)),
        bias=as_list(np.zeros(N)),
        fc=as_list(np.zeros(N)),
        fv=as_list(np.zeros(N)),
    )


def mean_rmse(stats):
    values = [item["rmse"] for item in stats if item]
    if not values:
        return None
    return float(np.mean(values))


def static_failure_baseline(arm, extra=None):
    segments, solve_gap = static_segments()
    labels = [segment["label"] for segment in segments]
    pure = force_moment_errors([segment["wrench"] for segment in segments], labels)
    empty = [segment for segment in segments if segment["label"] == "empty"]
    bias = np.mean([segment["residual"] for segment in empty], axis=0)
    path = STATIC_DIR / "samples.jsonl"
    grouped = {}
    v1 = json.loads((DATA_ROOT / "model_v1.json").read_text())
    named_models = {"v1": v1}
    if extra:
        named_models.update(extra)
    prepared = {
        name: (
            np.asarray(model["delta_h"], float),
            np.asarray(model["bias"], float),
        )
        for name, model in named_models.items()
    }
    model_groups = {name: {} for name in prepared}
    with path.open() as handle:
        for line in handle:
            sample = json.loads(line)
            label = sample.get("segment_label")
            if label not in ("empty", "loaded"):
                continue
            jacobian = np.asarray(sample["jacobian"], float)
            residual = np.asarray(sample["gravity"], float) - np.asarray(sample["tau"], float)
            key = (int(sample["segment_id"]), label)
            grouped.setdefault(key, []).append(solve_wrench(jacobian, residual - bias))
            q = np.asarray(sample["q"], float)
            regressor = arm.moment_regressor(q)
            for name, (delta_h, model_bias) in prepared.items():
                correction = regressor @ delta_h + model_bias
                model_groups[name].setdefault(key, []).append(
                    solve_wrench(jacobian, residual + correction))
    biased = [np.mean(grouped[key], axis=0) for key in sorted(grouped)]
    constant = force_moment_errors(biased, labels)
    named_errors = {}
    for name, buckets in model_groups.items():
        wrenches = [np.mean(buckets[key], axis=0) for key in sorted(buckets)]
        named_errors[name] = force_moment_errors(wrenches, labels)
    v1_static = named_errors["v1"]
    empty_ids = [segment["id"] for segment in empty]
    leave_force = []
    with path.open() as handle:
        caches = {segment["id"]: [] for segment in empty}
        for line in handle:
            sample = json.loads(line)
            if sample.get("segment_label") != "empty":
                continue
            caches[int(sample["segment_id"])].append((
                np.asarray(sample["jacobian"], float),
                np.asarray(sample["gravity"], float) - np.asarray(sample["tau"], float),
            ))
    for held in empty_ids:
        local_bias = np.mean([
            segment["residual"] for segment in empty if segment["id"] != held
        ], axis=0)
        wrenches = [
            solve_wrench(jacobian, residual - local_bias)
            for jacobian, residual in caches[held]
        ]
        mean = np.mean(wrenches, axis=0)
        leave_force.append(mean[:3])
    return dict(
        role="失败基线",
        solve_matches_stored_max_abs=solve_gap,
        pure_jacobian=pure,
        constant_empty_bias=constant,
        leave_one_empty_force=rms_vectors(leave_force),
        v1_on_static=v1_static,
        model_on_static=named_errors,
        constant_bias_rejected=loaded_rejected(
            pure["empty_force"], constant["empty_force"],
            pure["loaded_force"], constant["loaded_force"]),
        v1_static_rejected=loaded_rejected(
            pure["empty_force"], v1_static["empty_force"],
            pure["loaded_force"], v1_static["loaded_force"]),
        segments=[
            dict(id=segment["id"], label=segment["label"], count=segment["count"],
                 force=as_list(segment["wrench"][:3]), moment=as_list(segment["wrench"][3:]))
            for segment in segments
        ],
    )


def known_load_status():
    return dict(
        available=False,
        mass_kg=MASS_KG,
        truth_force=[0.0, 0.0, TRUTH_FZ],
        minimum_set="3 个构型 × 5 轮 × 空载前、有载、空载后",
        thresholds=dict(
            empty_fz_abs=0.30,
            loaded_fz_abs=0.40,
            force_rmse=0.50,
            cycle_fz_std=0.20,
        ),
        validated=False,
        reason="独立已知载荷验收数据还不存在，V2 不标成 validated。",
    )


def write_refused_model(reason, report_name):
    payload = dict(
        name="全补偿V2",
        enabled=False,
        status="candidate",
        validated=False,
        motion_model=None,
        hold_model=None,
        reason=reason,
        report=report_name,
        frame="link6",
        jacobian="LOCAL_WORLD_ALIGNED",
        order="force_then_moment",
        sign="y = tau_hat0 - tau_fb, J^T w = y",
    )
    MODEL_V2.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return payload


def format_metric(metric):
    if metric is None:
        return "—"
    return f"{metric:.3f}"


def compensation_vector(model, regressor, velocity, joints, apply_friction):
    correction = regressor @ np.asarray(model["delta_h"], float) + np.asarray(model["bias"], float)
    if not apply_friction:
        return correction
    coulomb = np.asarray(model["fc"], float)
    viscous = np.asarray(model["fv"], float)
    for joint in joints:
        correction[joint] += (
            coulomb[joint] * float(np.sign(velocity[joint]))
            + viscous[joint] * float(velocity[joint]))
    return correction


def evaluate_swing(arm, model, extra=None):
    """Ten-pose swing logs. They are not used to choose parameters."""
    files = (
        ("empty", ROOT / "data" / "wrench_compare" / "20261030_181246_empty" / "real_samples.jsonl"),
        ("loaded", ROOT / "data" / "wrench_compare" / "20261030_183044_loaded" / "real_samples.jsonl"),
    )
    named = {"after": model}
    if extra:
        named.update(extra)
    truth = {
        "empty": np.zeros(N),
        "loaded": np.array([0.0, 0.0, TRUTH_FZ, 0.0, 0.0, 0.0]),
    }
    report = {}
    for label, path in files:
        phases = {}
        with path.open() as handle:
            for line in handle:
                sample = json.loads(line)
                phase = sample.get("phase")
                if phase not in ("摆动", "静止"):
                    continue
                velocity = np.asarray(sample["v"], float)
                position = np.asarray(sample["q"], float)
                torque = np.asarray(sample["tau"], float)
                jacobian = np.asarray(sample["jacobian"], float).reshape(N, N)
                base = arm.rnea(position, velocity, np.zeros(N))
                regressor = arm.moment_regressor(position)
                sliding = [
                    joint for joint in range(N)
                    if abs(float(velocity[joint])) > VELOCITY_MIN
                ]
                joints = sliding if phase == "摆动" else list(range(N))
                if not joints:
                    continue
                pose = int(sample["pose"])
                bucket = phases.setdefault(phase, {}).setdefault(
                    pose, {key: [] for key in ("before", *named)})
                weight_column = {}
                for joint in joints:
                    weight = 1.0 / float(RATED[joint])
                    column = jacobian[:, joint] * DW
                    weight_column[joint] = (weight, column)
                    bucket["before"].append(dict(
                        a=column, y=float(base[joint] - torque[joint]), w=weight))
                for key, candidate in named.items():
                    correction = compensation_vector(
                        candidate, regressor, velocity, joints, phase == "摆动")
                    for joint in joints:
                        weight, column = weight_column[joint]
                        bucket[key].append(dict(
                            a=column,
                            y=float(base[joint] + correction[joint] - torque[joint]),
                            w=weight))
        phase_report = {}
        for phase, poses in phases.items():
            sinks = {key: dict(force=[], moment=[]) for key in ("before", *named)}
            for rows in poses.values():
                for key, sink in sinks.items():
                    solved = scaled_wrench(rows[key])
                    if solved is None or solved.get("wrench") is None:
                        continue
                    error = np.asarray(solved["wrench"], float) - truth[label]
                    sink["force"].append(error[:3])
                    sink["moment"].append(error[3:])
            phase_report[phase] = dict(poses=len(poses))
            for key, sink in sinks.items():
                phase_report[phase][key] = dict(
                    force=rms_vectors(sink["force"]),
                    moment=rms_vectors(sink["moment"]),
                    axes=axis_force(sink["force"]),
                )
        report[label] = phase_report
    return report


def holdout_torque(arm, model, samples):
    names = ("round", "posture", "speed")
    before = {name: [[] for _joint in range(N)] for name in names}
    after = {name: [[] for _joint in range(N)] for name in names}
    plain = zero_model()
    for sample in samples:
        if sample.get("phase") != "cruise":
            continue
        joint = int(sample["joint"])
        velocity = float(np.asarray(sample["dq"], float)[joint])
        if abs(velocity) <= VELOCITY_MIN:
            continue
        row = arm.moment_regressor(np.asarray(sample["q"], float))[joint]
        base = float(np.asarray(sample["tau"], float)[joint]) - float(np.asarray(sample["tau0"], float)[joint])
        before_error = base - predict_torque(plain, row, joint, velocity)
        after_error = base - predict_torque(model, row, joint, velocity)
        repeat = int(sample.get("repeat", -1))
        posture = int(sample["posture"])
        speed = round(float(sample["speed"]), 3)
        chosen = []
        if repeat == HOLD_REPEAT:
            chosen.append("round")
        if posture == HOLD_POSTURE:
            chosen.append("posture")
        if abs(speed - HOLD_SPEED) < 1e-9:
            chosen.append("speed")
        for name in chosen:
            before[name][joint].append(before_error)
            after[name][joint].append(after_error)
    scored = {}
    for name in names:
        before_stats = [score_joint_errors(before[name][joint]) for joint in range(N)]
        after_stats = [score_joint_errors(after[name][joint]) for joint in range(N)]
        scored[name] = dict(
            before_rmse=mean_rmse(before_stats),
            after_rmse=mean_rmse(after_stats),
            before_joints=before_stats,
            after_joints=after_stats,
        )
    return scored


def compare_holdout_torque(arm, models, samples):
    """Torque RMSE before compensation and for each named model. One regressor per sample."""
    names = ("round", "posture", "speed")
    labels = ("before", *models)
    buckets = {
        label: {name: [[] for _joint in range(N)] for name in names}
        for label in labels
    }
    packed = {"before": zero_model(), **models}
    for sample in samples:
        if sample.get("phase") != "cruise":
            continue
        joint = int(sample["joint"])
        velocity = float(np.asarray(sample["dq"], float)[joint])
        if abs(velocity) <= VELOCITY_MIN:
            continue
        row = arm.moment_regressor(np.asarray(sample["q"], float))[joint]
        base = float(np.asarray(sample["tau"], float)[joint]) - float(np.asarray(sample["tau0"], float)[joint])
        repeat = int(sample.get("repeat", -1))
        posture = int(sample["posture"])
        speed = round(float(sample["speed"]), 3)
        chosen = []
        if repeat == HOLD_REPEAT:
            chosen.append("round")
        if posture == HOLD_POSTURE:
            chosen.append("posture")
        if abs(speed - HOLD_SPEED) < 1e-9:
            chosen.append("speed")
        if not chosen:
            continue
        errors = {
            label: base - predict_torque(candidate, row, joint, velocity)
            for label, candidate in packed.items()
        }
        for name in chosen:
            for label, error in errors.items():
                buckets[label][name][joint].append(error)
    scored = {}
    for name in names:
        entry = {}
        for label in labels:
            stats = [score_joint_errors(buckets[label][name][joint]) for joint in range(N)]
            entry[label] = dict(rmse=mean_rmse(stats), joints=stats)
        scored[name] = entry
    return scored


def format_metric_pair(before, after):
    return f"{format_metric(before)} → {format_metric(after)}"


def format_report(report):
    motion = report.get("motion")
    lines = []
    if motion is None:
        lines.append("全补偿V2 没有写入运动参数。")
        lines.append(report["motion_reason"])
    else:
        lines.append(
            f"全补偿V2 已拟合运动参数，留出第 {motion['holdout']['repeat'] + 1} 轮、"
            f"姿态 {motion['holdout']['posture'] + 1}、速度 {motion['holdout']['speed']} rad/s。"
            f"粘性项{'保留' if motion['viscous_kept'] else '未保留'}。"
            "enabled 仍是 false。"
        )
    torque = report.get("holdout_torque") or {}
    for name, title in (("speed", "留出速度"), ("posture", "留出姿态"), ("round", "留出整轮")):
        item = torque.get(name)
        if not item:
            continue
        lines.append(
            f"{title}力矩 RMSE {format_metric_pair(item['before_rmse'], item['after_rmse'])} N·m。"
        )
    swing = report.get("swing") or {}
    for label, title in (("empty", "十构型摆动空载"), ("loaded", "十构型摆动有载")):
        phase = (swing.get(label) or {}).get("摆动")
        if not phase:
            continue
        lines.append(
            f"{title}三维力 {format_metric_pair(phase['before']['force'], phase['after']['force'])} N，"
            f"三维矩 {format_metric_pair(phase['before']['moment'], phase['after']['moment'])} N·m。"
        )
        still = (swing.get(label) or {}).get("静止")
        if still:
            lines.append(
                f"{title.replace('摆动', '静止')}三维力 "
                f"{format_metric_pair(still['before']['force'], still['after']['force'])} N，"
                f"三维矩 {format_metric_pair(still['before']['moment'], still['after']['moment'])} N·m。"
            )
    static = report["static_baseline"]
    v2_static = (static.get("model_on_static") or {}).get("v2")
    lines.append(
        "固定构型纯雅可比，空载 "
        f"{format_metric(static['pure_jacobian']['empty_force'])} N，有载 "
        f"{format_metric(static['pure_jacobian']['loaded_force'])} N。"
    )
    if v2_static:
        lines.append(
            "同一固定构型套上 V2 的重力修正和偏置后，空载 "
            f"{format_metric(v2_static['empty_force'])} N，有载 "
            f"{format_metric(v2_static['loaded_force'])} N。"
        )
        if report.get("v2_static_rejected"):
            lines.append("固定构型上空载变好、有载变差，这项静止结果不作为通过。")
    lines.append(report["hold"]["reason"])
    lines.append(report["known_load"]["reason"])
    return "\n".join(lines)


def run_real(arm):
    print("loading empty-compensation logs", flush=True)
    samples = load_logs()
    collection = collection_status(samples)
    print(collection["reason"], flush=True)
    print("reproducing V1 baseline", flush=True)
    baseline = v1_baseline(arm, samples)
    print("pairing measured angles", flush=True)
    pairs, rejected, sweeps = pair_sweeps(samples)
    print(f"pairs {len(pairs)} sweeps {sweeps}", flush=True)
    hold_repeat = configure_holdout(pairs)
    print(f"hold out repeat {hold_repeat}", flush=True)
    attach_regressors(arm, pairs)
    print("fitting motion model", flush=True)
    motion, motion_reason = fit_motion(arm, pairs)
    extra = {"v2": motion} if motion is not None else None
    print("static and swing evaluation", flush=True)
    static = static_failure_baseline(arm, extra)
    swing = evaluate_swing(arm, motion) if motion is not None else None
    torque = holdout_torque(arm, motion, samples) if motion is not None else None
    hold_model, hold_reason = fit_hold([], motion)
    v2_static = (static.get("model_on_static") or {}).get("v2")
    v2_static_rejected = False
    if v2_static:
        v2_static_rejected = loaded_rejected(
            static["pure_jacobian"]["empty_force"], v2_static["empty_force"],
            static["pure_jacobian"]["loaded_force"], v2_static["loaded_force"])
    known = known_load_status()
    if motion is not None:
        motion_reason = (
            f"已用现有 {len(collection['repeats'])} 轮空载扫描拟合。"
            "有载数据只参与验收，没有进入拟合。enabled 保持 false。"
        )
    report = dict(
        name="全补偿V2",
        enabled=False,
        validated=False,
        collection=collection,
        pairing=dict(pairs=len(pairs), paired_sweeps=sweeps, rejected=rejected),
        v1_baseline=baseline,
        motion=motion,
        motion_model_written=motion is not None,
        motion_reason=motion_reason,
        holdout_torque=torque,
        swing=swing,
        static_baseline=static,
        v2_static_rejected=v2_static_rejected,
        hold=dict(written=hold_model is not None, reason=hold_reason),
        known_load=known,
    )
    if motion is not None:
        payload = dict(
            name="全补偿V2",
            enabled=False,
            status="candidate",
            validated=False,
            motion_model=motion,
            hold_model=None,
            reason=motion_reason,
            report=REPORT_PATH.name,
            frame="link6",
            jacobian="LOCAL_WORLD_ALIGNED",
            order="force_then_moment",
            sign="y = tau_hat0 - tau_fb, J^T w = y",
        )
        MODEL_V2.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    else:
        write_refused_model(motion_reason, REPORT_PATH.name)
    report["text"] = format_report(report)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(report["text"], flush=True)
    return report


def load_saved_motion(path):
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    motion = payload.get("motion_model", payload)
    if not isinstance(motion, dict) or "delta_h" not in motion:
        return None
    return motion


def format_axes(axes):
    if not axes:
        return "—"
    names = ("Fx", "Fy", "Fz")
    return "  ".join(
        f"{name} {axes['mean'][index]:+.3f} / {axes['rmse'][index]:.3f}"
        for index, name in enumerate(names)
    )


def format_v3_report(report):
    lines = [
        "末端力误差，单位 N。每格是各段等权的平均误差 / RMSE，误差等于估计减去真值。",
        "空载真值是 0。有载真值是 Fx=0，Fy=0，Fz=-4.337。",
    ]
    swing = report["swing"]
    blocks = (
        ("十构型摆动空载", swing["empty"]["摆动"]),
        ("十构型摆动有载", swing["loaded"]["摆动"]),
        ("十构型静止空载", swing["empty"]["静止"]),
        ("十构型静止有载", swing["loaded"]["静止"]),
    )
    for title, phase in blocks:
        lines.append(title)
        lines.append(f"  补偿前  {format_axes(phase['before']['axes'])}")
        lines.append(f"  V2      {format_axes(phase['after']['axes'])}")
        lines.append(f"  V3      {format_axes(phase['v3']['axes'])}")
    static = report["static"]
    rows = (
        ("补偿前", static["pure_jacobian"]),
        ("V2", static["model_on_static"]["v2"]),
        ("V3", static["model_on_static"]["v3"]),
    )
    for label, key in (("空载", "empty_axes"), ("有载", "loaded_axes")):
        lines.append(f"固定构型{label}")
        for title, item in rows:
            lines.append(f"  {title:<4}  {format_axes(item[key])}")
    return "\n".join(lines)


def run_v3(arm):
    print("loading empty-compensation logs", flush=True)
    samples = load_logs()
    print("fitting frictionless model", flush=True)
    motion, reason = fit_frictionless(samples, arm)
    if motion is None:
        raise SystemExit(reason)
    v2 = load_saved_motion(MODEL_V2)
    if v2 is None:
        raise SystemExit("没有已保存的全补偿V2，无法对照。")
    print("comparing end-effector force", flush=True)
    swing = evaluate_swing(arm, v2, {"v3": motion})
    static = static_failure_baseline(arm, {"v2": v2, "v3": motion})
    report = dict(
        name="全补偿V3",
        enabled=False,
        assumption="no_friction",
        swing=swing,
        static=static,
    )
    report["text"] = format_v3_report(report)
    payload = dict(
        name="全补偿V3",
        enabled=False,
        status="candidate",
        validated=False,
        assumption="机械臂不存在摩擦力",
        motion_model=motion,
        hold_model=None,
        reason=reason,
        report=REPORT_V3.name,
        frame="link6",
        jacobian="LOCAL_WORLD_ALIGNED",
        order="force_then_moment",
        sign="y = tau0 + Yh(q) delta_h + b - tau_fb. fc and fv stay zero.",
    )
    MODEL_V3.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    REPORT_V3.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(report["text"], flush=True)
    return report


def synthesize_motion(arm, viscous_joint0):
    delta_h = np.zeros(3 * N)
    delta_h[2] = 0.02
    delta_h[5] = -0.015
    bias = np.array([0.05, -0.04, 0.03, 0.01, -0.008, 0.002])
    coulomb = np.array([0.40, 0.30, 0.25, 0.05, 0.04, 0.02])
    viscous = np.zeros(N)
    if viscous_joint0:
        viscous[0] = 0.15
        viscous[3] = 0.08
    samples = []
    for posture_index, posture in enumerate(POSTURES):
        for joint in range(N):
            for speed in SPEEDS:
                for repeat in range(3):
                    for direction in (1, -1):
                        grid = posture[joint] + np.linspace(-0.02, 0.02, 15)
                        if direction < 0:
                            grid = grid[::-1]
                        for position in grid:
                            q = np.asarray(posture, float).copy()
                            q[joint] = float(position)
                            dq = np.zeros(N)
                            dq[joint] = direction * speed
                            row = arm.moment_regressor(q)[joint]
                            y = float(row @ delta_h + bias[joint] + coulomb[joint] * direction
                                      + viscous[joint] * dq[joint])
                            tau = np.zeros(N)
                            tau0 = np.zeros(N)
                            tau[joint] = y
                            samples.append(dict(
                                phase="cruise", posture=posture_index, joint=joint,
                                direction=direction, speed=float(speed), repeat=repeat,
                                q=as_list(q), dq=as_list(dq), tau=as_list(tau), tau0=as_list(tau0),
                            ))
    truth = dict(delta_h=delta_h, bias=bias, fc=coulomb, fv=viscous)
    return samples, truth


def synthesize_hold():
    alpha = np.linspace(0.01, 0.06, N)
    beta = np.linspace(-0.02, 0.02, N)
    kappa = np.array([0.04, -0.03, 0.02, 0.01, -0.008, 0.004])
    intervals = []
    targets = (0.0, 0.5, -0.5)
    for target_index, shift in enumerate(targets):
        for repeat in range(3):
            for sign in (1, -1):
                q = P0 + shift * HOLD_SCALE
                x = (q - P0) / HOLD_SCALE
                u = alpha + beta * float(np.mean(x)) + kappa * sign
                intervals.append(dict(
                    q=as_list(q), u=as_list(u), h=[sign] * N,
                    repeat=repeat, target=target_index,
                ))
    return intervals


def run_check(arm):
    print("synthetic motion without viscous term", flush=True)
    samples, truth = synthesize_motion(arm, False)
    status = collection_status(samples)
    if not status["ready"]:
        raise SystemExit(f"synthetic collection was not recognized: {status['reason']}")
    pairs, rejected, _sweeps = pair_sweeps(samples)
    if rejected["other_joint"] or rejected["speed"] or len(pairs) < 100:
        raise SystemExit(f"synthetic pairing failed: {len(pairs)} {rejected}")
    attach_regressors(arm, pairs)
    model, reason = fit_motion(arm, pairs)
    if model is None:
        raise SystemExit(reason)
    if model["viscous_kept"]:
        raise SystemExit("viscous term was kept on data generated without it")
    if gravity_rmse(split_pairs(pairs)[1], np.concatenate([
            truth["delta_h"], truth["bias"]])) is None:
        raise SystemExit("round holdout missing")
    _train, round_pairs, _posture_pairs, speed_pairs = split_pairs(pairs)
    pure_round = [
        pair for pair in round_pairs
        if int(pair["posture"]) != HOLD_POSTURE and abs(float(pair["speed"]) - HOLD_SPEED) > 1e-9
    ]
    pure_speed = [
        pair for pair in speed_pairs
        if int(pair["posture"]) != HOLD_POSTURE and int(pair["repeat"]) != HOLD_REPEAT
    ]
    fitted = np.concatenate([model["delta_h"], model["bias"]])
    if gravity_rmse(pure_round, fitted) > 1e-3:
        raise SystemExit(f"round zg rmse {gravity_rmse(pure_round, fitted)}")
    if gravity_rmse(pure_speed, fitted) > 1e-3:
        raise SystemExit(f"speed zg rmse {gravity_rmse(pure_speed, fitted)}")
    wrenches = motion_wrench_rows(arm, model, samples)
    for solved in wrenches.values():
        if solved is None or solved.get("force_error") is None or solved["force_error"] > 1e-2:
            raise SystemExit(f"empty force and moment did not separate cleanly: {solved}")
        if solved["moment_error"] > 1e-2:
            raise SystemExit(f"moment error {solved['moment_error']}")
    if float(np.max(np.abs(np.asarray(model["fc"]) - truth["fc"]))) > 1e-3:
        raise SystemExit(f"fc recovery {model['fc']}")
    print("synthetic motion with viscous term", flush=True)
    viscous_samples, viscous_truth = synthesize_motion(arm, True)
    viscous_pairs, _rejected, _sweeps = pair_sweeps(viscous_samples)
    attach_regressors(arm, viscous_pairs)
    viscous_model, viscous_reason = fit_motion(arm, viscous_pairs)
    if viscous_model is None:
        raise SystemExit(viscous_reason)
    if not viscous_model["viscous_kept"]:
        raise SystemExit(f"viscous term was not kept {viscous_model['friction_compare']}")
    if float(np.max(np.abs(np.asarray(viscous_model["fv"]) - viscous_truth["fv"]))) > 1e-3:
        raise SystemExit(f"fv recovery {viscous_model['fv']}")
    if not loaded_rejected(3.6, 2.0, 2.8, 5.5):
        raise SystemExit("loaded rejection did not fire")
    if loaded_rejected(3.6, 3.5, 2.8, 2.7):
        raise SystemExit("loaded rejection fired when loaded also improved")
    print("hold model gate", flush=True)
    refused, refused_reason = fit_hold([], None)
    if refused is not None:
        raise SystemExit("hold model was fit before the motion model was frozen")
    if "尚未冻结" not in refused_reason:
        raise SystemExit(refused_reason)
    thin, thin_reason = fit_hold([dict(q=as_list(P0), u=as_list(np.zeros(N)), h=None)], model)
    if thin is not None:
        raise SystemExit("three static segments were accepted as a hold model")
    hold, hold_reason = fit_hold(synthesize_hold(), model)
    if hold is None:
        raise SystemExit(hold_reason)
    if hold["holdout_rmse"] > 1e-3:
        raise SystemExit(f"holdout hold rmse {hold['holdout_rmse']}")
    if MODEL_V2.exists() and json.loads(MODEL_V2.read_text()).get("name") == "synthetic":
        raise SystemExit("check wrote a synthetic model")
    print("frictionless V3", flush=True)
    plain_samples, plain_truth = synthesize_motion(arm, False)
    for sample in plain_samples:
        joint = int(sample["joint"])
        sample["tau"][joint] = float(sample["tau"][joint]) - plain_truth["fc"][joint] * int(sample["direction"])
    frictionless, frictionless_reason = fit_frictionless(plain_samples, arm)
    if frictionless is None:
        raise SystemExit(frictionless_reason)
    if max(abs(value) for value in frictionless["fc"] + frictionless["fv"]) > 1e-12:
        raise SystemExit("V3 stored a nonzero friction coefficient")
    plain_rows = cruise_rows(arm, plain_samples)
    pure_round = [
        row for row in plain_rows
        if int(row["repeat"]) == HOLD_REPEAT
        and int(row["posture"]) != HOLD_POSTURE
        and abs(float(row["speed"]) - HOLD_SPEED) > 1e-9
    ]
    fitted = np.concatenate([frictionless["delta_h"], frictionless["bias"]])
    frictionless_rmse = gravity_rmse(pure_round, fitted, "y")
    if frictionless_rmse is None or frictionless_rmse > 1e-3:
        raise SystemExit(f"frictionless holdout rmse {frictionless_rmse}")
    print(
        f"self-check passed  pairs {len(pairs)}  rank {model['rank']}  "
        f"round zg {model['validation']['round_zg_rmse']:.3e}  "
        f"viscous kept {viscous_model['viscous_kept']}  "
        f"hold rmse {hold['holdout_rmse']:.3e}  "
        f"v3 rmse {frictionless_rmse:.3e}",
        flush=True,
    )
    return dict(reason=reason, refused_reason=refused_reason, thin_reason=thin_reason)


def main():
    parser = argparse.ArgumentParser(description="全补偿V2 离线拟合与验证")
    parser.add_argument("--check", action="store_true", help="用合成数据检查拟合和拒绝规则")
    parser.add_argument("--v3", action="store_true", help="拟合无摩擦的全补偿V3，并对照V2")
    args = parser.parse_args()
    arm = ArmModel()
    if args.check:
        run_check(arm)
        return
    if args.v3:
        run_v3(arm)
        return
    run_real(arm)


if __name__ == "__main__":
    main()
