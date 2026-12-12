#!/usr/bin/env python3
"""全补偿V5: link mass and center of mass only.

This script does not import ROS and does not publish joint commands. It reads
the saved V2 model for comparison and does not rewrite V1, V2, V3, or V4.
Ten-pose and loaded logs are validation only.
"""

from __future__ import annotations

import json

import numpy as np
import pinocchio as pin

import full_compensation_v2 as fc

MODEL_V5 = fc.DATA_ROOT / "model_v5.json"
REPORT_V5 = fc.DATA_ROOT / "v5_report.json"
PARAMETER_COUNT = 4 * fc.N
MASS_FLOOR = 1e-4


def gravity_columns():
    columns = []
    for body in range(fc.N):
        base = 10 * body
        columns.extend((base, base + 1, base + 2, base + 3))
    return tuple(columns)


COLUMNS = gravity_columns()


def gravity(arm, position):
    zeros = np.zeros(fc.N)
    return arm.rnea(position, zeros, zeros)


def gravity_regressor(arm, position):
    zeros = np.zeros(fc.N)
    full = np.asarray(pin.computeJointTorqueRegressor(
        arm.model, arm.data, np.asarray(position, float), zeros, zeros), float)
    if full.shape[1] < COLUMNS[-1] + 1:
        raise RuntimeError("重力回归矩阵没有质量和一阶矩列")
    return full[:, COLUMNS]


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


def pair_gravity(arm, samples):
    """Opposite cruises. The even part is relative to pure gravity, not RNEA."""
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
    for key, rows in groups.items():
        posture, joint, speed, repeat, direction = key
        if direction != 1:
            continue
        opposite = groups.get((posture, joint, speed, repeat, -1))
        if not opposite:
            continue
        plus = fc._monotonic([
            row for row in rows
            if float(row["dq"][joint]) > fc.VELOCITY_MIN
        ], joint)
        minus = fc._monotonic([
            row for row in opposite
            if float(row["dq"][joint]) < -fc.VELOCITY_MIN
        ], joint)
        if len(plus) < 2 or len(minus) < 2:
            continue
        q_plus = np.array([float(row["q"][joint]) for row in plus])
        q_minus = np.array([float(row["q"][joint]) for row in minus])
        lo = max(float(q_plus[0]), float(q_minus[0]))
        hi = min(float(q_plus[-1]), float(q_minus[-1]))
        if hi - lo < fc.MOVING_MATCH:
            continue
        minus_q = np.array([float(row["q"][joint]) for row in minus])
        minus_other = np.array([row["q"] for row in minus], float)
        minus_speed = np.array([abs(float(row["dq"][joint])) for row in minus])
        minus_tau = np.array([float(row["tau"][joint]) for row in minus])
        for row, position in zip(plus, q_plus):
            if position < lo or position > hi:
                continue
            if fc._nearest_gap(minus_q, float(position)) > fc.MOVING_MATCH:
                continue
            other = np.array([
                float(np.interp(position, minus_q, minus_other[:, axis]))
                for axis in range(fc.N)
            ])
            q_now = np.asarray(row["q"], float)
            other[joint] = q_now[joint]
            if float(np.max(np.abs(other - q_now))) > fc.OTHER_MATCH:
                continue
            speed_plus = abs(float(row["dq"][joint]))
            speed_minus = float(np.interp(position, minus_q, minus_speed))
            if abs(speed_plus - speed_minus) > fc.SPEED_MATCH * max(speed_plus, speed_minus, 1e-9):
                continue
            tau_minus = float(np.interp(position, minus_q, minus_tau))
            y_plus = float(row["tau"][joint]) - float(gravity(arm, q_now)[joint])
            y_minus = tau_minus - float(gravity(arm, other)[joint])
            q_pair = 0.5 * (q_now + other)
            pairs.append(dict(
                posture=posture,
                joint=joint,
                speed=speed,
                repeat=repeat,
                regressor=gravity_regressor(arm, q_pair)[joint].copy(),
                zg=0.5 * (y_plus + y_minus),
            ))
    return pairs


def fit_mass_com(pairs):
    design = np.vstack([pair["regressor"] for pair in pairs])
    target = np.array([pair["zg"] for pair in pairs], float)
    theta, rank, singular = fc.minimum_norm_svd(design, target, 0.0, 0.0)
    residual = design @ theta - target
    return theta, int(rank), singular, float(np.sqrt(np.mean(np.square(residual))))


def body_report(arm, theta):
    bodies = urdf_bodies(arm)
    for index, body in enumerate(bodies):
        delta_m = float(theta[4 * index])
        delta_h = np.asarray(theta[4 * index + 1:4 * index + 4], float)
        mass = float(body["m_urdf"] + delta_m)
        first_moment = np.asarray(body["h_urdf"], float) + delta_h
        com = None if abs(mass) < MASS_FLOOR else fc.as_list(first_moment / mass)
        body.update(
            delta_m=delta_m,
            delta_h=fc.as_list(delta_h),
            m=mass,
            h=fc.as_list(first_moment),
            com=com,
        )
    return bodies


def estimate_increment(empty_axes, loaded_axes):
    empty = np.asarray(empty_axes["mean"], float)
    loaded = np.asarray(loaded_axes["mean"], float) + np.array([0.0, 0.0, fc.TRUTH_FZ])
    return fc.as_list(loaded - empty)


def ten_pose_v5(arm, theta):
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
                base = gravity(arm, position)
                correction = gravity_regressor(arm, position) @ theta
                sliding = [
                    joint for joint in range(fc.N)
                    if abs(float(velocity[joint])) > fc.VELOCITY_MIN
                ]
                joints = sliding if phase == "摆动" else list(range(fc.N))
                if not joints:
                    continue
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


def fixed_pose_v5(arm, theta):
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
            correction = gravity_regressor(arm, position) @ theta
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


def format_increment(values):
    names = ("Fx", "Fy", "Fz")
    return "  ".join(f"{name} {values[index]:+.3f}" for index, name in enumerate(names))


def format_report(report):
    lines = [
        "全补偿V5只含连杆质量和质心，未启用。十构型没有参与拟合。",
        f"配对 {report['train_pairs']}  秩 {report['rank']}/{PARAMETER_COUNT}"
        f"  拟合 zg RMSE {report['train_zg_rmse']:.4f} N·m",
        "末端力误差单位 N。平均误差 / RMSE，误差等于估计减去真值。",
        "空载真值是 0。有载真值是 Fx=0，Fy=0，Fz=-4.337。",
        "载荷增量是有载估计均值减空载估计均值。标称 Fz 增量是 -4.337 N。",
    ]
    for body in report["bodies"]:
        com = "—" if body["com"] is None else " ".join(f"{value:+.4f}" for value in body["com"])
        lines.append(
            f"{body['name']}  m {body['m_urdf']:.4f}→{body['m']:.4f} kg  质心 {com} m"
        )
    swing = report["swing"]
    blocks = (
        ("十构型摆动空载", "empty", "摆动"),
        ("十构型摆动有载", "loaded", "摆动"),
        ("十构型静止空载", "empty", "静止"),
        ("十构型静止有载", "loaded", "静止"),
    )
    for title, label, phase in blocks:
        lines.append(title)
        lines.append(f"  补偿前  {fc.format_axes(swing[label][phase]['before'])}")
        lines.append(f"  V2      {fc.format_axes(swing[label][phase]['v2'])}")
        lines.append(f"  V5      {fc.format_axes(swing[label][phase]['v5'])}")
    for title, label, phase in (
        ("十构型摆动载荷增量", "摆动", None),
        ("十构型静止载荷增量", "静止", None),
    ):
        lines.append(title)
        block = report["increment"][label]
        for name in ("before", "v2", "v5"):
            lines.append(f"  {name:<6} {format_increment(block[name])}")
    for title, key in (("固定构型空载", "empty"), ("固定构型有载", "loaded")):
        lines.append(title)
        lines.append(f"  补偿前  {fc.format_axes(report['fixed'][key]['before'])}")
        lines.append(f"  V2      {fc.format_axes(report['fixed'][key]['v2'])}")
        lines.append(f"  V5      {fc.format_axes(report['fixed'][key]['v5'])}")
    lines.append("固定构型载荷增量")
    for name in ("before", "v2", "v5"):
        lines.append(f"  {name:<6} {format_increment(report['increment']['fixed'][name])}")
    return "\n".join(lines)


def main():
    arm = fc.ArmModel()
    motion = fc.load_saved_motion(fc.MODEL_V2)
    if motion is None:
        raise SystemExit("没有已保存的全补偿V2，无法对照。")
    samples = fc.load_logs()
    pairs = pair_gravity(arm, samples)
    joints = {int(pair["joint"]) for pair in pairs}
    if len(pairs) < 12 or joints != set(range(fc.N)):
        raise SystemExit("空载正反向配对没有覆盖六个关节。")
    theta, rank, singular, train_rmse = fit_mass_com(pairs)
    bodies = body_report(arm, theta)
    swing = fc.evaluate_swing(arm, motion)
    v5_swing = ten_pose_v5(arm, theta)
    for label in ("empty", "loaded"):
        for phase in ("摆动", "静止"):
            swing[label][phase]["v2"] = swing[label][phase]["after"]
            swing[label][phase]["v5"] = v5_swing[label][phase]
    static = fc.static_failure_baseline(arm, {"v2": motion})
    fixed_v5 = fixed_pose_v5(arm, theta)
    fixed = {
        "empty": dict(
            before=static["pure_jacobian"]["empty_axes"],
            v2=static["model_on_static"]["v2"]["empty_axes"],
            v5=fixed_v5["empty_axes"],
        ),
        "loaded": dict(
            before=static["pure_jacobian"]["loaded_axes"],
            v2=static["model_on_static"]["v2"]["loaded_axes"],
            v5=fixed_v5["loaded_axes"],
        ),
    }
    increment = {}
    for phase in ("摆动", "静止"):
        increment[phase] = {
            "before": estimate_increment(
                swing["empty"][phase]["before"]["axes"], swing["loaded"][phase]["before"]["axes"]),
            "v2": estimate_increment(
                swing["empty"][phase]["v2"]["axes"], swing["loaded"][phase]["v2"]["axes"]),
            "v5": estimate_increment(
                swing["empty"][phase]["v5"]["axes"], swing["loaded"][phase]["v5"]["axes"]),
        }
    increment["fixed"] = {
        name: estimate_increment(fixed["empty"][name], fixed["loaded"][name])
        for name in ("before", "v2", "v5")
    }
    stored_swing = {
        label: {
            phase: {
                name: swing[label][phase][name]["axes"]
                for name in ("before", "v2", "v5")
            }
            for phase in ("摆动", "静止")
        }
        for label in ("empty", "loaded")
    }
    report = dict(
        name="全补偿V5",
        enabled=False,
        validated=False,
        train_pairs=len(pairs),
        rank=rank,
        train_zg_rmse=train_rmse,
        bodies=bodies,
        swing=stored_swing,
        fixed=fixed,
        increment=increment,
    )
    report["text"] = format_report(report)
    payload = dict(
        name="全补偿V5",
        enabled=False,
        status="candidate",
        validated=False,
        friction="none",
        inertia="none",
        bias="none",
        delta_m=[body["delta_m"] for body in bodies],
        delta_h=[body["delta_h"] for body in bodies],
        bodies=bodies,
        rank=rank,
        parameter_count=PARAMETER_COUNT,
        singular_values=singular,
        nullspace="minimum_norm_identifiable_subspace",
        train_pairs=len(pairs),
        train_zg_rmse=train_rmse,
        train_source="empty_compensation cruise pairs, gravity even part",
        validation="ten-pose wrench_compare, not used for fitting",
        frame="tool",
        jacobian="LOCAL_WORLD_ALIGNED",
        order="force_then_moment",
        sign="y = tau_hat0 - tau_fb, J^T w = y",
        formula="tau_hat0 = g(q) + Ym(q) delta_m + Yh(q) delta_h",
    )
    MODEL_V5.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    REPORT_V5.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(report["text"], flush=True)


if __name__ == "__main__":
    main()
