#!/usr/bin/env python3
"""全补偿V7: V2 structure plus link-mass corrections, all parameters refit.

This script does not import ROS and does not publish joint commands. It does
not rewrite V1 through V6. Loaded logs, the ten poses, and the fixed pose are
validation only.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pinocchio as pin

import full_compensation_v2 as fc

MODEL_V7 = fc.DATA_ROOT / "model_v7.json"
REPORT_V7 = fc.DATA_ROOT / "v7_report.json"
MASS_COUNT = fc.N
MOMENT_COUNT = 3 * fc.N
BIAS_COUNT = fc.N
GRAVITY_COUNT = MASS_COUNT + MOMENT_COUNT + BIAS_COUNT
M_SCALE = 0.05
MASS_FLOOR = 1e-4
LAMBDAS = (0.0, 1e-6, 1e-4, 1e-2)
HUBERS = (0.02, 0.05, 0.10)


def mass_columns():
    return tuple(10 * body for body in range(fc.N))


MASS_COLUMNS = mass_columns()


def gravity_row(arm, position, joint):
    zeros = np.zeros(fc.N)
    full = np.asarray(pin.computeJointTorqueRegressor(
        arm.model, arm.data, np.asarray(position, float), zeros, zeros), float)
    if full.shape[1] < MASS_COLUMNS[-1] + 4:
        raise RuntimeError("重力回归矩阵没有质量和一阶矩列")
    mass = full[joint, list(MASS_COLUMNS)]
    moment = full[joint, list(fc.MOMENT_COLUMNS)]
    return np.concatenate([mass, moment])


def gravity_matrix(arm, position):
    zeros = np.zeros(fc.N)
    full = np.asarray(pin.computeJointTorqueRegressor(
        arm.model, arm.data, np.asarray(position, float), zeros, zeros), float)
    mass = full[:, list(MASS_COLUMNS)]
    moment = full[:, list(fc.MOMENT_COLUMNS)]
    return np.hstack([mass, moment])


def attach_rows(arm, pairs):
    for pair in pairs:
        pair["row"] = gravity_row(arm, pair["q"], int(pair["joint"]))
    return pairs


def minimum_norm(design, target, lam):
    """Column-normalized identifiable solve with a three-group ridge."""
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
    rank = int(np.sum(singular > fc.RANK_RATIO * float(singular[0])))
    if rank == 0:
        return np.zeros(design.shape[1]), 0, [float(value) for value in singular]
    basis = right[:rank].T / scale[:, None]
    response = scaled @ right[:rank].T
    gram = response.T @ response
    linear = response.T @ target
    if lam > 0.0:
        weight = np.zeros(design.shape[1])
        weight[:MASS_COUNT] = math.sqrt(lam) / M_SCALE
        weight[MASS_COUNT:MASS_COUNT + MOMENT_COUNT] = math.sqrt(lam) / fc.H_SCALE
        weight[MASS_COUNT + MOMENT_COUNT:] = math.sqrt(lam) / fc.B_SCALE
        penalty = basis * weight[:, None]
        gram = gram + penalty.T @ penalty
    try:
        coeff = np.linalg.solve(gram, linear)
    except np.linalg.LinAlgError:
        coeff = np.linalg.lstsq(gram, linear, rcond=None)[0]
    theta = basis @ coeff
    theta[inactive] = 0.0
    return theta, rank, [float(value) for value in singular]


def design_target(pairs):
    design = np.zeros((len(pairs), GRAVITY_COUNT))
    target = np.zeros(len(pairs))
    for index, pair in enumerate(pairs):
        design[index, :MASS_COUNT + MOMENT_COUNT] = pair["row"]
        design[index, MASS_COUNT + MOMENT_COUNT + int(pair["joint"])] = 1.0
        target[index] = float(pair["zg"])
    return design, target


def fit_gravity(pairs, lam, huber):
    design, target = design_target(pairs)
    theta, rank, singular = minimum_norm(design, target, lam)
    for _round in range(8):
        weights = fc.huber_weights(design @ theta - target, huber)
        theta, rank, singular = minimum_norm(
            design * weights[:, None], target * weights, lam)
    return theta, rank, singular


def gravity_rmse(pairs, theta):
    if not pairs:
        return None
    error = []
    for pair in pairs:
        joint = int(pair["joint"])
        predicted = float(
            pair["row"] @ theta[:MASS_COUNT + MOMENT_COUNT]
            + theta[MASS_COUNT + MOMENT_COUNT + joint])
        error.append(float(pair["zg"]) - predicted)
    return float(np.sqrt(np.mean(np.square(error))))


def select_hyperparams(train, held_round):
    best = None
    for lam in LAMBDAS:
        for huber in HUBERS:
            theta, _rank, _singular = fit_gravity(train, lam, huber)
            score = gravity_rmse(held_round, theta)
            if score is None:
                continue
            if best is None or score < best[0]:
                best = (score, lam, huber)
    if best is None:
        raise RuntimeError("留出轮没有 zg，无法选择 λ 和 Huber 阈值")
    return best[1], best[2], best[0]


def split_parameters(theta):
    delta_m = np.asarray(theta[:MASS_COUNT], float)
    delta_h = np.asarray(theta[MASS_COUNT:MASS_COUNT + MOMENT_COUNT], float)
    bias = np.asarray(theta[MASS_COUNT + MOMENT_COUNT:], float)
    return delta_m, delta_h, bias


def correction_vector(arm, position, delta_m, delta_h, bias, velocity, joints, apply_friction, fc_coeff, fv_coeff):
    correction = gravity_matrix(arm, position) @ np.concatenate([delta_m, delta_h]) + bias
    if not apply_friction:
        return correction
    for joint in joints:
        correction[joint] += (
            float(fc_coeff[joint]) * float(np.sign(velocity[joint]))
            + float(fv_coeff[joint]) * float(velocity[joint]))
    return correction


def urdf_bodies(arm):
    bodies = []
    for joint in range(1, arm.model.njoints):
        inertia = arm.model.inertias[joint]
        mass = float(inertia.mass)
        com = np.asarray(inertia.lever, float).reshape(3)
        bodies.append(dict(
            name=str(arm.model.names[joint]),
            m_urdf=mass,
            com_urdf=fc.as_list(com),
            h_urdf=fc.as_list(mass * com),
        ))
    if len(bodies) != fc.N:
        raise RuntimeError("URDF 连杆数不是 6")
    return bodies


def body_report(arm, delta_m, delta_h):
    bodies = urdf_bodies(arm)
    for index, body in enumerate(bodies):
        mass_delta = float(delta_m[index])
        moment_delta = np.asarray(delta_h[3 * index:3 * index + 3], float)
        mass = float(body["m_urdf"] + mass_delta)
        first_moment = np.asarray(body["h_urdf"], float) + moment_delta
        com = None if abs(mass) < MASS_FLOOR else fc.as_list(first_moment / mass)
        body.update(
            delta_m=mass_delta,
            delta_h=fc.as_list(moment_delta),
            m=mass,
            h=fc.as_list(first_moment),
            com=com,
        )
    return bodies


def ten_pose(arm, delta_m, delta_h, bias, fc_coeff, fv_coeff):
    files = (
        ("empty", fc.ROOT / "data" / "wrench_compare" / "20261030_181246_empty" / "real_samples.jsonl"),
        ("loaded", fc.ROOT / "data" / "wrench_compare" / "20261030_183044_loaded" / "real_samples.jsonl"),
    )
    truth = {
        "empty": np.zeros(3),
        "loaded": np.array([0.0, 0.0, fc.TRUTH_FZ]),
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
                jacobian = np.asarray(sample["jacobian"], float).reshape(fc.N, fc.N)
                base = arm.rnea(position, velocity, np.zeros(fc.N))
                sliding = [
                    joint for joint in range(fc.N)
                    if abs(float(velocity[joint])) > fc.VELOCITY_MIN
                ]
                joints = sliding if phase == "摆动" else list(range(fc.N))
                if not joints:
                    continue
                correction = correction_vector(
                    arm, position, delta_m, delta_h, bias, velocity, joints,
                    phase == "摆动", fc_coeff, fv_coeff)
                pose = int(sample["pose"])
                bucket = phases.setdefault(phase, {}).setdefault(pose, [])
                for joint in joints:
                    bucket.append(dict(
                        a=jacobian[:, joint] * fc.DW,
                        y=float(base[joint] + correction[joint] - torque[joint]),
                        w=1.0 / float(fc.RATED[joint]),
                    ))
        phase_report = {}
        for phase, poses in phases.items():
            errors = []
            for rows in poses.values():
                solved = fc.scaled_wrench(rows)
                if solved is None or solved.get("wrench") is None:
                    continue
                errors.append(np.asarray(solved["wrench"], float)[:3] - truth[label])
            phase_report[phase] = dict(poses=len(poses), axes=fc.axis_force(errors))
        report[label] = phase_report
    return report


def fixed_pose(arm, delta_m, delta_h, bias):
    grouped = {}
    path = fc.STATIC_DIR / "samples.jsonl"
    with path.open() as handle:
        for line in handle:
            sample = json.loads(line)
            label = sample.get("segment_label")
            if label not in ("empty", "loaded"):
                continue
            position = np.asarray(sample["q"], float)
            residual = np.asarray(sample["gravity"], float) - np.asarray(sample["tau"], float)
            correction = gravity_matrix(arm, position) @ np.concatenate([delta_m, delta_h]) + bias
            key = (int(sample["segment_id"]), label)
            grouped.setdefault(key, []).append(
                fc.solve_wrench(np.asarray(sample["jacobian"], float), residual + correction))
    wrenches = []
    labels = []
    for key in sorted(grouped):
        wrenches.append(np.mean(grouped[key], axis=0))
        labels.append(key[1])
    scored = fc.force_moment_errors(wrenches, labels)
    return dict(empty_axes=scored["empty_axes"], loaded_axes=scored["loaded_axes"])


def estimate_increment(empty_axes, loaded_axes):
    empty = np.asarray(empty_axes["mean"], float)
    loaded = np.asarray(loaded_axes["mean"], float) + np.array([0.0, 0.0, fc.TRUTH_FZ])
    return fc.as_list(loaded - empty)


def format_increment(values):
    names = ("Fx", "Fy", "Fz")
    return "  ".join(f"{name} {values[index]:+.3f}" for index, name in enumerate(names))


def format_report(report):
    lines = [
        "全补偿V7在 V2 的结构上重拟合了质量、一阶矩、偏置和摩擦，未启用。",
        "十构型、有载和固定构型没有参与拟合。质心是最小范数解。",
        f"训练配对 {report['train_pairs']}  秩 {report['rank']}/{GRAVITY_COUNT}"
        f"  留出轮 zg RMSE {report['round_zg_rmse']:.4f} N·m"
        f"  粘性项{'保留' if report['viscous_kept'] else '未保留'}",
        "末端力误差单位 N。平均误差 / RMSE，误差等于估计减去真值。",
        "空载真值是 0。有载真值是 Fx=0，Fy=0，Fz=-4.337。",
        "载荷增量是有载估计均值减空载估计均值。标称 Fz 增量是 -4.337 N。",
    ]
    for body in report["bodies"]:
        com = "—" if body["com"] is None else " ".join(f"{value:+.4f}" for value in body["com"])
        lines.append(
            f"{body['name']}  m {body['m_urdf']:.4f}→{body['m']:.4f} kg  质心 {com} m"
        )
    blocks = (
        ("十构型摆动空载", "empty", "摆动"),
        ("十构型摆动有载", "loaded", "摆动"),
        ("十构型静止空载", "empty", "静止"),
        ("十构型静止有载", "loaded", "静止"),
    )
    for title, label, phase in blocks:
        lines.append(title)
        lines.append(f"  补偿前  {fc.format_axes(report['swing'][label][phase]['before'])}")
        lines.append(f"  V2      {fc.format_axes(report['swing'][label][phase]['v2'])}")
        lines.append(f"  V7      {fc.format_axes(report['swing'][label][phase]['v7'])}")
    for title, phase in (("十构型摆动载荷增量", "摆动"), ("十构型静止载荷增量", "静止")):
        lines.append(title)
        block = report["increment"][phase]
        for name in ("before", "v2", "v7"):
            lines.append(f"  {name:<6} {format_increment(block[name])}")
    for title, key in (("固定构型空载", "empty"), ("固定构型有载", "loaded")):
        lines.append(title)
        lines.append(f"  补偿前  {fc.format_axes(report['fixed'][key]['before'])}")
        lines.append(f"  V2      {fc.format_axes(report['fixed'][key]['v2'])}")
        lines.append(f"  V7      {fc.format_axes(report['fixed'][key]['v7'])}")
    lines.append("固定构型载荷增量")
    for name in ("before", "v2", "v7"):
        lines.append(f"  {name:<6} {format_increment(report['increment']['fixed'][name])}")
    return "\n".join(lines)


def main():
    arm = fc.ArmModel()
    motion = fc.load_saved_motion(fc.MODEL_V2)
    if motion is None:
        raise SystemExit("没有已保存的全补偿V2，无法对照。")
    samples = fc.load_logs()
    pairs, _rejected, _sweeps = fc.pair_sweeps(samples)
    fc.configure_holdout(pairs)
    attach_rows(arm, pairs)
    train, round_pairs, posture_pairs, speed_pairs = fc.split_pairs(pairs)
    joints = {int(pair["joint"]) for pair in train}
    if len(train) < 12 or joints != set(range(fc.N)):
        raise SystemExit("训练集没有覆盖六个关节。")
    if not round_pairs or not posture_pairs or not speed_pairs:
        raise SystemExit("缺少整轮、整构型或整速度档留出。")
    lam, huber, round_score = select_hyperparams(train, round_pairs)
    theta, rank, singular = fit_gravity(train, lam, huber)
    coulomb, viscous, viscous_kept, friction_compare = fc.keep_viscous(
        train, round_pairs, posture_pairs, huber)
    delta_m, delta_h, bias = split_parameters(theta)
    bodies = body_report(arm, delta_m, delta_h)
    swing = fc.evaluate_swing(arm, motion)
    v7_swing = ten_pose(arm, delta_m, delta_h, bias, coulomb, viscous)
    for label in ("empty", "loaded"):
        for phase in ("摆动", "静止"):
            swing[label][phase]["v2"] = swing[label][phase]["after"]
            swing[label][phase]["v7"] = v7_swing[label][phase]
    static = fc.static_failure_baseline(arm, {"v2": motion})
    fixed_v7 = fixed_pose(arm, delta_m, delta_h, bias)
    fixed = {
        "empty": dict(
            before=static["pure_jacobian"]["empty_axes"],
            v2=static["model_on_static"]["v2"]["empty_axes"],
            v7=fixed_v7["empty_axes"],
        ),
        "loaded": dict(
            before=static["pure_jacobian"]["loaded_axes"],
            v2=static["model_on_static"]["v2"]["loaded_axes"],
            v7=fixed_v7["loaded_axes"],
        ),
    }
    stored_swing = {
        label: {
            phase: {
                name: swing[label][phase][name]["axes"]
                for name in ("before", "v2", "v7")
            }
            for phase in ("摆动", "静止")
        }
        for label in ("empty", "loaded")
    }
    increment = {}
    for phase in ("摆动", "静止"):
        increment[phase] = {
            name: estimate_increment(
                stored_swing["empty"][phase][name], stored_swing["loaded"][phase][name])
            for name in ("before", "v2", "v7")
        }
    increment["fixed"] = {
        name: estimate_increment(fixed["empty"][name], fixed["loaded"][name])
        for name in ("before", "v2", "v7")
    }
    report = dict(
        name="全补偿V7",
        enabled=False,
        validated=False,
        train_pairs=len(train),
        round_pairs=len(round_pairs),
        rank=int(rank),
        round_zg_rmse=gravity_rmse(round_pairs, theta),
        selection_round_zg_rmse=float(round_score),
        viscous_kept=bool(viscous_kept),
        lambda_value=float(lam),
        huber=float(huber),
        bodies=bodies,
        swing=stored_swing,
        fixed=fixed,
        increment=increment,
    )
    report["text"] = format_report(report)
    payload = dict(
        name="全补偿V7",
        enabled=False,
        status="candidate",
        validated=False,
        delta_m=fc.as_list(delta_m),
        delta_h=fc.as_list(delta_h),
        bias=fc.as_list(bias),
        fc=fc.as_list(coulomb),
        fv=fc.as_list(viscous),
        viscous_kept=bool(viscous_kept),
        bodies=bodies,
        rank=int(rank),
        parameter_count=GRAVITY_COUNT,
        singular_values=singular,
        nullspace="minimum_norm_identifiable_subspace",
        com_note="minimum_norm_solution",
        lambda_value=float(lam),
        huber=float(huber),
        scales=dict(mass_kg=M_SCALE, first_moment=fc.H_SCALE, bias=fc.B_SCALE),
        holdout=dict(repeat=fc.HOLD_REPEAT, posture=fc.HOLD_POSTURE, speed=fc.HOLD_SPEED),
        friction_compare=friction_compare,
        train_pairs=len(train),
        validation_pairs=dict(
            round=len(round_pairs), posture=len(posture_pairs), speed=len(speed_pairs)),
        train_zg_rmse=gravity_rmse(train, theta),
        round_zg_rmse=gravity_rmse(round_pairs, theta),
        train_source="empty cruise pairs excluding holdout round, posture, and speed",
        validation="ten-pose and fixed pose, not used for fitting or selection",
        frame="tool",
        jacobian="LOCAL_WORLD_ALIGNED",
        order="force_then_moment",
        sign="y = tau_hat0 - tau_fb, J^T w = y",
        formula="tau_hat = tau0(q,dq,0) + Ym delta_m + Yh delta_h + b + fc sign(dq) + fv dq",
    )
    MODEL_V7.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    REPORT_V7.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(report["text"], flush=True)


if __name__ == "__main__":
    main()
