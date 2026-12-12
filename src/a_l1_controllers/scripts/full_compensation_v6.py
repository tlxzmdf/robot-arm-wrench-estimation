#!/usr/bin/env python3
"""全补偿V6: frozen V2 first moments, then b, c, d and a local RBF on empty swings.

This script does not import ROS and does not publish joint commands. It does not
rewrite V1–V5. Loaded samples and the fixed-pose hold are blind tests.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

import full_compensation_v2 as fc

MODEL_V6 = fc.DATA_ROOT / "model_v6.json"
REPORT_V6 = fc.DATA_ROOT / "v6_report.json"
EMPTY_PATH = fc.ROOT / "data" / "wrench_compare" / "20261030_181246_empty" / "real_samples.jsonl"
LOADED_PATH = fc.ROOT / "data" / "wrench_compare" / "20261030_183044_loaded" / "real_samples.jsonl"
FRICTION_PATH = fc.ROOT / "data" / "friction_ident" / "friction_ident.json"
VELOCITY_MIN = 0.02
HUBER_DELTA = 0.05
NOISE = 0.02
W_GRID = (0.35, 0.56, 0.75)
N_GRID = (128, 256, 800)
TRUTH_LOADED = np.array([0.0, 0.0, fc.TRUTH_FZ])


def load_fd():
    payload = json.loads(FRICTION_PATH.read_text())
    kinetic = np.zeros(fc.N)
    for item in payload["kinetic"]:
        kinetic[int(item["joint"]) - 1] = float(item["fd"])
    return kinetic


def kinetic_term(velocity, kinetic):
    term = np.zeros(fc.N)
    for joint in range(fc.N):
        speed = float(velocity[joint])
        if speed != 0.0:
            term[joint] = -float(kinetic[joint]) * float(np.copysign(1.0, speed))
    return term


def read_swing(path):
    rows = []
    with path.open() as handle:
        for line in handle:
            sample = json.loads(line)
            if sample.get("phase") != "摆动":
                continue
            velocity = np.asarray(sample["v"], float)
            friction = sample.get("friction_compensation")
            rows.append(dict(
                pose=int(sample["pose"]),
                q=np.asarray(sample["q"], float),
                v=velocity,
                tau=np.asarray(sample["tau"], float),
                inverse=np.asarray(sample["inverse"], float),
                jacobian=np.asarray(sample["jacobian"], float).reshape(fc.N, fc.N),
                friction=np.asarray(friction, float) if friction is not None else kinetic_term(velocity, FD),
            ))
    return rows


def prepare(arm, rows, delta_h):
    for row in rows:
        row["z"] = row["inverse"] - row["tau"]
        row["yh"] = arm.moment_regressor(row["q"]) @ delta_h
    return rows


def sliding_mask(row):
    return np.abs(row["v"]) >= VELOCITY_MIN


def fit_bcd(rows, poses):
    """Huber fit of b, c, d. Target is z + Y_h Δh on each joint's own sliding rows."""
    bias = np.zeros(fc.N)
    coulomb = np.zeros(fc.N)
    viscous = np.zeros(fc.N)
    counts = np.zeros(fc.N, dtype=int)
    chosen = [row for row in rows if row["pose"] in poses]
    for joint in range(fc.N):
        design = []
        target = []
        for row in chosen:
            speed = float(row["v"][joint])
            if abs(speed) < VELOCITY_MIN:
                continue
            design.append([1.0, float(np.sign(speed)), speed])
            target.append(float(row["z"][joint] + row["yh"][joint]))
        if len(target) < 3:
            continue
        design = np.asarray(design, float)
        target = np.asarray(target, float)
        theta = np.linalg.lstsq(design, target, rcond=None)[0]
        for _round in range(8):
            residual = target - design @ theta
            weight = np.ones(len(target))
            large = np.abs(residual) > HUBER_DELTA
            weight[large] = HUBER_DELTA / np.maximum(np.abs(residual[large]), 1e-12)
            scale = np.sqrt(weight)
            theta = np.linalg.lstsq(design * scale[:, None], target * scale, rcond=None)[0]
        bias[joint], coulomb[joint], viscous[joint] = (float(value) for value in theta)
        counts[joint] = len(target)
    return dict(b=bias, c=coulomb, d=viscous, counts=counts)


def r_phys_joint(row, joint, bcd):
    speed = float(row["v"][joint])
    return (
        -float(row["yh"][joint])
        + float(bcd["b"][joint])
        + float(bcd["c"][joint]) * float(np.sign(speed))
        + float(bcd["d"][joint]) * speed
    )


def features(row, joint):
    speed = float(row["v"][joint])
    values = [float(row["q"][joint]), speed, abs(speed)]
    if joint > 0:
        values.append(float(row["q"][joint - 1]))
    return np.asarray(values, float)


def training_rows(rows, poses, joint, sign):
    picked = []
    for row in rows:
        if row["pose"] not in poses:
            continue
        speed = float(row["v"][joint])
        if abs(speed) < VELOCITY_MIN or int(np.sign(speed)) != sign:
            continue
        picked.append(row)
    return picked


def build_clusters(points, labels, w_low, n_max):
    clusters = []
    centers = []
    for index, point in enumerate(points):
        if not centers:
            clusters.append([index])
            centers.append(point.copy())
            continue
        distance = np.sum((np.vstack(centers) - point) ** 2, axis=1)
        similarity = np.exp(-0.5 * distance)
        chosen = int(np.argmax(similarity))
        if similarity[chosen] > w_low and len(clusters[chosen]) < n_max:
            clusters[chosen].append(index)
            centers[chosen] = points[clusters[chosen]].mean(axis=0)
        else:
            clusters.append([index])
            centers.append(point.copy())
    models = []
    for members, center in zip(clusters, centers):
        local_x = points[members]
        local_y = labels[members]
        count = len(members)
        gram = np.exp(-0.5 * np.sum((local_x[:, None, :] - local_x[None, :, :]) ** 2, axis=2))
        gram.flat[:: count + 1] += NOISE ** 2
        try:
            alpha = np.linalg.solve(gram, local_y)
        except np.linalg.LinAlgError:
            alpha = np.linalg.lstsq(gram, local_y, rcond=None)[0]
        models.append(dict(center=center, x=local_x, alpha=alpha))
    return models


def fit_gp(rows, poses, bcd, w_low, n_max):
    groups = {}
    for joint in range(fc.N):
        for sign in (-1, 1):
            picked = training_rows(rows, poses, joint, sign)
            if len(picked) < 2:
                continue
            raw = np.vstack([features(row, joint) for row in picked])
            mean = raw.mean(axis=0)
            scale = raw.std(axis=0)
            scale[scale < 1e-6] = 1.0
            labels = np.array([
                float(row["z"][joint] - r_phys_joint(row, joint, bcd)) for row in picked
            ])
            groups[(joint, sign)] = dict(
                mean=mean,
                scale=scale,
                w_low=float(w_low),
                models=build_clusters((raw - mean) / scale, labels, w_low, n_max),
            )
    return groups


def gp_value(groups, row, joint):
    speed = float(row["v"][joint])
    if abs(speed) < VELOCITY_MIN:
        return 0.0, False
    group = groups.get((joint, int(np.sign(speed))))
    if group is None or not group["models"]:
        return 0.0, True
    point = (features(row, joint) - group["mean"]) / group["scale"]
    numerator = 0.0
    denominator = 0.0
    best = 0.0
    for model in group["models"]:
        weight = float(np.exp(-0.5 * np.sum((point - model["center"]) ** 2)))
        best = max(best, weight)
        kernel = np.exp(-0.5 * np.sum((model["x"] - point) ** 2, axis=1))
        numerator += weight * float(kernel @ model["alpha"])
        denominator += weight
    if best < group["w_low"] or denominator <= 0.0:
        return 0.0, True
    return numerator / denominator, False


def residual_vector(row, bcd, groups, kind, hold=False):
    residual = row["z"].copy()
    if kind == "b0":
        if hold:
            return residual
        return residual - row["friction"]
    for joint in range(fc.N):
        speed = float(row["v"][joint])
        if hold and abs(speed) < VELOCITY_MIN:
            residual[joint] -= -float(row["yh"][joint]) + float(bcd["b"][joint])
            continue
        residual[joint] -= r_phys_joint(row, joint, bcd)
        if kind == "b2":
            correction, _extra = gp_value(groups, row, joint)
            residual[joint] -= correction
    return residual


def window_wrench(rows, bcd, groups, kind, hold=False):
    equations = []
    extrapolated = 0
    used = 0
    for row in rows:
        for joint in range(fc.N):
            if not hold and abs(float(row["v"][joint])) < VELOCITY_MIN:
                continue
            used += 1
            if kind == "b2":
                _value, extra = gp_value(groups, row, joint)
                extrapolated += int(extra)
            equations.append(dict(
                a=row["jacobian"][:, joint] * fc.DW,
                y=float(residual_vector(row, bcd, groups, kind, hold)[joint]),
                w=1.0,
            ))
    solved = fc.scaled_wrench(equations) if equations else None
    wrench = None if solved is None or solved.get("wrench") is None else np.asarray(solved["wrench"], float)
    return wrench, used, extrapolated


def joint_rmse(rows, bcd, groups, kind):
    per_joint = []
    for joint in range(fc.N):
        error = []
        for row in rows:
            if abs(float(row["v"][joint])) < VELOCITY_MIN:
                continue
            error.append(float(residual_vector(row, bcd, groups, kind)[joint]))
        if error:
            per_joint.append(float(np.sqrt(np.mean(np.square(error)))))
        else:
            per_joint.append(None)
    present = [value for value in per_joint if value is not None]
    mean = None if not present else float(np.mean(present))
    return per_joint, mean


def select_gp(rows, fit_poses, inner_pose, bcd_inner):
    best = None
    for w_low in W_GRID:
        for n_max in N_GRID:
            groups = fit_gp(rows, fit_poses, bcd_inner, w_low, n_max)
            _joints, score = joint_rmse(
                [row for row in rows if row["pose"] == inner_pose], bcd_inner, groups, "b2")
            if score is None:
                continue
            if best is None or score < best[0]:
                best = (score, w_low, n_max)
    if best is None:
        return W_GRID[1], N_GRID[0], None
    return best[1], best[2], best[0]


def pose_force(empty_rows, loaded_rows, pose, bcd, groups):
    result = {}
    for label, rows in (("empty", empty_rows), ("loaded", loaded_rows)):
        chosen = [row for row in rows if row["pose"] == pose]
        result[label] = {}
        for kind in ("b0", "b1", "b2"):
            wrench, used, extra = window_wrench(chosen, bcd, groups, kind)
            result[label][kind] = dict(
                wrench=None if wrench is None else fc.as_list(wrench),
                used=used,
                extrapolated=extra,
            )
    return result


def axes_from(wrenches, truth):
    errors = [np.asarray(wrench[:3], float) - truth for wrench in wrenches if wrench is not None]
    return fc.axis_force(errors)


def increment_from(pairs):
    values = []
    for empty, loaded in pairs:
        if empty is None or loaded is None:
            continue
        values.append(np.asarray(loaded[:3], float) - np.asarray(empty[:3], float))
    if not values:
        return None
    return fc.as_list(np.mean(values, axis=0))


def pack_gp(groups):
    packed = {}
    for (joint, sign), group in groups.items():
        packed[f"{joint}:{sign}"] = dict(
            mean=fc.as_list(group["mean"]),
            scale=fc.as_list(group["scale"]),
            w_low=group["w_low"],
            models=[
                dict(
                    center=fc.as_list(model["center"]),
                    x=[fc.as_list(point) for point in model["x"]],
                    alpha=fc.as_list(model["alpha"]),
                )
                for model in group["models"]
            ],
        )
    return packed


def format_axes(axes):
    return fc.format_axes(axes)


def format_increment(values):
    if values is None:
        return "—"
    names = ("Fx", "Fy", "Fz")
    return "  ".join(f"{name} {values[index]:+.3f}" for index, name in enumerate(names))


def format_joints(values):
    return " ".join("—" if value is None else f"{value:.4f}" for value in values)


def format_report(report):
    lines = [
        "全补偿V6是空载摆动上的留一构型适配模型，未启用。有载和固定构型没有参与拟合。",
        "B0 用日志里的动摩擦补偿。B1 冻结 V2 的 Δh 并新拟合 b、c、d。B2 在 B1 上加局部高斯过程。",
        "末端力误差单位 N。构型等权的平均误差 / RMSE，误差等于估计减去真值。",
        "空载真值是 0。有载真值是 Fx=0，Fy=0，Fz=-4.337。",
        "载荷增量是有载估计减空载估计。标称 Fz 增量是 -4.337 N。",
        "留出空载关节残差 RMSE，单位 N·m，六个关节依次排列。",
    ]
    for kind in ("b0", "b1", "b2"):
        lines.append(f"  {kind:<2}  {format_joints(report['lopo_joint_rmse'][kind])}")
    lines.append("十构型留出摆动空载")
    for kind in ("b0", "b1", "b2"):
        lines.append(f"  {kind:<2}  {format_axes(report['lopo_force']['empty'][kind])}")
    lines.append("十构型留出摆动有载")
    for kind in ("b0", "b1", "b2"):
        lines.append(f"  {kind:<2}  {format_axes(report['lopo_force']['loaded'][kind])}")
    lines.append("十构型留出载荷增量")
    for kind in ("b0", "b1", "b2"):
        lines.append(f"  {kind:<2}  {format_increment(report['lopo_increment'][kind])}")
    lines.append(
        "固定构型是全部空载摆动训完后的盲测，不是留出成绩。"
        " 只有关节 4、5、6 的速度偶尔超过 0.02 rad/s，摆动掩码定不出六维扳手，所以这里使用全部关节。"
        " 低于 0.02 rad/s 时只保留 -YhΔh+b，不把滑动摩擦符号外推成静摩擦；因此 B2 与 B1 相同，B0 是 inverse-τ。"
        f" 超参数 w_low={report['deployment']['w_low']} n_max={report['deployment']['n_max']}。"
    )
    lines.append("固定构型空载")
    for kind in ("b0", "b1", "b2"):
        lines.append(f"  {kind:<2}  {format_axes(report['fixed']['empty'][kind])}")
    lines.append("固定构型有载")
    for kind in ("b0", "b1", "b2"):
        lines.append(f"  {kind:<2}  {format_axes(report['fixed']['loaded'][kind])}")
    lines.append("固定构型载荷增量")
    for kind in ("b0", "b1", "b2"):
        lines.append(f"  {kind:<2}  {format_increment(report['fixed_increment'][kind])}")
    lines.append("挂点偏心没有实测，附加力矩按 0。")
    return "\n".join(lines)


def evaluate_fixed(arm, kinetic, delta_h, bcd, groups):
    grouped = {}
    path = fc.STATIC_DIR / "samples.jsonl"
    with path.open() as handle:
        for line in handle:
            sample = json.loads(line)
            label = sample.get("segment_label")
            if label not in ("empty", "loaded") or sample.get("segment_id") is None:
                continue
            position = np.asarray(sample["q"], float)
            velocity = np.asarray(sample["dq"], float)
            torque = np.asarray(sample["tau"], float)
            inverse = arm.rnea(position, velocity, np.zeros(fc.N))
            row = dict(
                pose=int(sample["segment_id"]),
                q=position,
                v=velocity,
                tau=torque,
                inverse=inverse,
                jacobian=np.asarray(sample["jacobian"], float).reshape(fc.N, fc.N),
                friction=kinetic_term(velocity, kinetic),
                z=inverse - torque,
                yh=arm.moment_regressor(position) @ delta_h,
            )
            grouped.setdefault((row["pose"], label), []).append(row)
    out = {"empty": {kind: [] for kind in ("b0", "b1", "b2")},
           "loaded": {kind: [] for kind in ("b0", "b1", "b2")}}
    for (_segment, label), rows in sorted(grouped.items()):
        for kind in ("b0", "b1", "b2"):
            wrench, _used, _extra = window_wrench(rows, bcd, groups, kind, hold=True)
            out[label][kind].append(None if wrench is None else wrench[:3])
    return out


def main():
    global FD
    FD = load_fd()
    arm = fc.ArmModel()
    motion = fc.load_saved_motion(fc.MODEL_V2)
    if motion is None:
        raise SystemExit("没有已保存的全补偿V2。")
    delta_h = np.asarray(motion["delta_h"], float)
    print("loading swings", flush=True)
    empty = prepare(arm, read_swing(EMPTY_PATH), delta_h)
    loaded = prepare(arm, read_swing(LOADED_PATH), delta_h)
    poses = sorted({row["pose"] for row in empty} & {row["pose"] for row in loaded})
    if len(poses) < 2:
        raise SystemExit("十构型摆动不足以留出。")
    folds = []
    force = {
        "empty": {kind: [] for kind in ("b0", "b1", "b2")},
        "loaded": {kind: [] for kind in ("b0", "b1", "b2")},
    }
    increments = {kind: [] for kind in ("b0", "b1", "b2")}
    joint_errors = {kind: [] for kind in ("b0", "b1", "b2")}
    for hold in poses:
        train = [pose for pose in poses if pose != hold]
        inner = max(train)
        fit_poses = [pose for pose in train if pose != inner]
        print(f"fold hold {hold} inner {inner}", flush=True)
        bcd_inner = fit_bcd(empty, set(fit_poses))
        w_low, n_max, inner_score = select_gp(empty, set(fit_poses), inner, bcd_inner)
        bcd = fit_bcd(empty, set(train))
        groups = fit_gp(empty, set(train), bcd, w_low, n_max)
        held_empty = [row for row in empty if row["pose"] == hold]
        for kind in ("b0", "b1", "b2"):
            per_joint, _mean = joint_rmse(held_empty, bcd, groups, kind)
            joint_errors[kind].append(per_joint)
        scored = pose_force(empty, loaded, hold, bcd, groups)
        for label in ("empty", "loaded"):
            for kind in ("b0", "b1", "b2"):
                wrench = scored[label][kind]["wrench"]
                force[label][kind].append(None if wrench is None else wrench[:3])
        for kind in ("b0", "b1", "b2"):
            empty_force = scored["empty"][kind]["wrench"]
            loaded_force = scored["loaded"][kind]["wrench"]
            if empty_force is not None and loaded_force is not None:
                increments[kind].append(
                    np.asarray(loaded_force[:3], float) - np.asarray(empty_force[:3], float))
        folds.append(dict(hold=hold, inner=inner, w_low=w_low, n_max=n_max, inner_rmse=inner_score))
    lopo_joint = {}
    for kind in ("b0", "b1", "b2"):
        stacked = np.array([
            [np.nan if value is None else value for value in row]
            for row in joint_errors[kind]
        ], float)
        lopo_joint[kind] = fc.as_list(np.nanmean(stacked, axis=0))
    lopo_force = {}
    for label, truth in (("empty", np.zeros(3)), ("loaded", TRUTH_LOADED)):
        lopo_force[label] = {}
        for kind in ("b0", "b1", "b2"):
            lopo_force[label][kind] = axes_from(force[label][kind], truth)
    lopo_increment = {
        kind: fc.as_list(np.mean(increments[kind], axis=0)) if increments[kind] else None
        for kind in ("b0", "b1", "b2")
    }
    print("fitting deployment model", flush=True)
    choice = Counter((item["w_low"], item["n_max"]) for item in folds).most_common(1)[0][0]
    bcd = fit_bcd(empty, set(poses))
    groups = fit_gp(empty, set(poses), bcd, choice[0], choice[1])
    fixed_raw = evaluate_fixed(arm, FD, delta_h, bcd, groups)
    fixed = {}
    for label, truth in (("empty", np.zeros(3)), ("loaded", TRUTH_LOADED)):
        fixed[label] = {
            kind: axes_from(fixed_raw[label][kind], truth) for kind in ("b0", "b1", "b2")
        }
    fixed_increment = {}
    for kind in ("b0", "b1", "b2"):
        pairs = list(zip(fixed_raw["empty"][kind], fixed_raw["loaded"][kind]))
        # Segment order is not a paired cycle. Compare the mean loaded wrench with the mean empty wrench.
        empty_values = [np.asarray(item, float) for item in fixed_raw["empty"][kind] if item is not None]
        loaded_values = [np.asarray(item, float) for item in fixed_raw["loaded"][kind] if item is not None]
        if empty_values and loaded_values:
            fixed_increment[kind] = fc.as_list(np.mean(loaded_values, axis=0) - np.mean(empty_values, axis=0))
        else:
            fixed_increment[kind] = None
        del pairs
    report = dict(
        name="全补偿V6",
        enabled=False,
        validated=False,
        folds=folds,
        lopo_joint_rmse=lopo_joint,
        lopo_force=lopo_force,
        lopo_increment=lopo_increment,
        deployment=dict(w_low=choice[0], n_max=choice[1], poses=poses),
        fixed=fixed,
        fixed_increment=fixed_increment,
        b=fc.as_list(bcd["b"]),
        c=fc.as_list(bcd["c"]),
        d=fc.as_list(bcd["d"]),
    )
    report["text"] = format_report(report)
    payload = dict(
        name="全补偿V6",
        enabled=False,
        status="candidate",
        validated=False,
        base="全补偿V2 Δh frozen",
        delta_h=fc.as_list(delta_h),
        b=fc.as_list(bcd["b"]),
        c=fc.as_list(bcd["c"]),
        d=fc.as_list(bcd["d"]),
        w_low=choice[0],
        n_max=choice[1],
        gp=pack_gp(groups),
        formula="r_phys = -Y_h Δh + b + c sign(v) + d v; r0 = r_phys + local RBF",
        inputs="q_i, v_i, abs(v_i), q_parent; no tau_fb",
        train="ten-pose empty swing, |v|>=0.02, leave-one-pose-out",
        note="部署参数用全部空载摆动重训。固定构型结果不是留出成绩。不是 Xing 式(1)-(19) 的严格复现。",
        sign="J^T w = inverse - tau_fb - r0",
    )
    MODEL_V6.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    REPORT_V6.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(report["text"], flush=True)


if __name__ == "__main__":
    main()
