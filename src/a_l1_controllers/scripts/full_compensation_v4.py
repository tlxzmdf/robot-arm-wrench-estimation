#!/usr/bin/env python3
"""全补偿V4 after the real-time PD hold term was removed.

The script does not import ROS and does not publish joint commands. It reads the
saved V2 motion model and does not rewrite V1, V2, or V3. No hold model is fit.
A frozen empty-window median is reported only as a comparison, and the fixed-pose
joint residual is reported for diagnosis.
"""

from __future__ import annotations

import json

import numpy as np

import full_compensation_v2 as fc

MODEL_V4 = fc.DATA_ROOT / "model_v4.json"
REPORT_V4 = fc.DATA_ROOT / "v4_report.json"
TEN_POSE = (
    ("empty", fc.ROOT / "data" / "wrench_compare" / "20261030_181246_empty" / "real_samples.jsonl"),
    ("loaded", fc.ROOT / "data" / "wrench_compare" / "20261030_183044_loaded" / "real_samples.jsonl"),
)
TRUTH_WRENCH = np.array([0.0, 0.0, fc.TRUTH_FZ, 0.0, 0.0, 0.0])
CHANGE_NM = 0.1


def motion_terms(motion):
    return np.asarray(motion["delta_h"], float), np.asarray(motion["bias"], float)


def baseline_torque(arm, delta_h, bias, position, gravity):
    return np.asarray(gravity, float) + arm.moment_regressor(position) @ delta_h + bias


def estimate_increment(empty_axes, loaded_axes):
    """Loaded estimate mean minus empty estimate mean. error = estimate - truth."""
    empty = np.asarray(empty_axes["mean"], float)
    loaded = np.asarray(loaded_axes["mean"], float) + np.array([0.0, 0.0, fc.TRUTH_FZ])
    return fc.as_list(loaded - empty)


def format_increment(values):
    names = ("Fx", "Fy", "Fz")
    return "  ".join(
        f"{name} {values[index]:+.3f}" for index, name in enumerate(names))


def format_joint(values):
    return " ".join(f"{float(value):+.3f}" for value in values)


def load_fixed_samples():
    groups = {}
    path = fc.STATIC_DIR / "samples.jsonl"
    with path.open() as handle:
        for line in handle:
            sample = json.loads(line)
            label = sample.get("segment_label")
            if label not in ("empty", "loaded") or sample.get("segment_id") is None:
                continue
            groups.setdefault(int(sample["segment_id"]), []).append(sample)
    return groups


def segment_gaps():
    path = fc.STATIC_DIR / "segments.json"
    segments = json.loads(path.read_text())
    gaps = []
    for previous, current in zip(segments, segments[1:]):
        gaps.append(dict(
            from_id=int(previous["id"]),
            to_id=int(current["id"]),
            gap_s=float(current["t_start"] - previous["t_end"]),
            recorded_motion=False,
        ))
    return gaps


def fixed_records(arm, motion):
    """Per-sample V2 baseline, stored tool Jacobian, and known-load residual."""
    delta_h, bias = motion_terms(motion)
    records = {}
    for segment_id, samples in load_fixed_samples().items():
        label = samples[0]["segment_label"]
        truth = TRUTH_WRENCH if label == "loaded" else np.zeros(fc.N)
        rows = []
        for sample in samples:
            position = np.asarray(sample["q"], float)
            torque = np.asarray(sample["tau"], float)
            jacobian = np.asarray(sample["jacobian"], float).reshape(fc.N, fc.N)
            baseline = baseline_torque(
                arm, delta_h, bias, position, np.asarray(sample["gravity"], float))
            unexplained = torque - baseline
            rows.append(dict(
                position=position,
                unexplained=unexplained,
                residual=unexplained + jacobian.T @ truth,
                jacobian=jacobian,
                torque=torque,
            ))
        records[segment_id] = dict(label=label, rows=rows, truth=truth)
    return records


def median_field(rows, key):
    return np.median(np.vstack([row[key] for row in rows]), axis=0)


def frozen_pairs(records):
    """Empty window followed by the next loaded window. Later empties stay unpaired."""
    order = sorted(records)
    pairs = []
    for previous, current in zip(order, order[1:]):
        if records[previous]["label"] == "empty" and records[current]["label"] == "loaded":
            pairs.append((previous, current))
    return pairs


def wrench_from_rows(rows, offset):
    solved = [
        fc.solve_wrench(row["jacobian"], -(row["unexplained"] - offset))
        for row in rows
    ]
    return np.mean(solved, axis=0)


def fixed_frozen_axes(records):
    pairs = frozen_pairs(records)
    offset_for = {}
    for empty_id, loaded_id in pairs:
        offset_for[loaded_id] = median_field(records[empty_id]["rows"], "unexplained")
    for segment_id, record in records.items():
        if record["label"] == "empty":
            offset_for[segment_id] = median_field(record["rows"], "unexplained")
    wrenches = []
    labels = []
    for segment_id in sorted(records):
        wrenches.append(wrench_from_rows(records[segment_id]["rows"], offset_for[segment_id]))
        labels.append(records[segment_id]["label"])
    scored = fc.force_moment_errors(wrenches, labels)
    return dict(empty_axes=scored["empty_axes"], loaded_axes=scored["loaded_axes"], pairs=pairs)


def ten_pose_frozen(arm, motion):
    """Freeze each empty static pose onto the loaded static pose with the same index."""
    delta_h, bias = motion_terms(motion)
    buckets = {"empty": {}, "loaded": {}}
    for label, path in TEN_POSE:
        with path.open() as handle:
            for line in handle:
                sample = json.loads(line)
                if sample.get("phase") != "静止":
                    continue
                position = np.asarray(sample["q"], float)
                velocity = np.asarray(sample["v"], float)
                torque = np.asarray(sample["tau"], float)
                jacobian = np.asarray(sample["jacobian"], float).reshape(fc.N, fc.N)
                baseline = arm.rnea(position, velocity, np.zeros(fc.N))
                baseline = baseline + arm.moment_regressor(position) @ delta_h + bias
                pose = int(sample["pose"])
                buckets[label].setdefault(pose, []).append(dict(
                    jacobian=jacobian,
                    unexplained=torque - baseline,
                ))
    offsets = {
        pose: np.median(np.vstack([row["unexplained"] for row in rows]), axis=0)
        for pose, rows in buckets["empty"].items()
    }
    truth = {"empty": np.zeros(3), "loaded": np.array([0.0, 0.0, fc.TRUTH_FZ])}
    shared = sorted(set(buckets["empty"]) & set(buckets["loaded"]) & set(offsets))
    report = {}
    for label in ("empty", "loaded"):
        errors = []
        for pose in shared:
            equations = []
            for item in buckets[label][pose]:
                rhs = -(item["unexplained"] - offsets[pose])
                for joint in range(fc.N):
                    equations.append(dict(
                        a=item["jacobian"][:, joint] * fc.DW,
                        y=float(rhs[joint]),
                        w=1.0 / float(fc.RATED[joint]),
                    ))
            solved = fc.scaled_wrench(equations)
            if solved is None or solved.get("wrench") is None:
                continue
            errors.append(np.asarray(solved["wrench"], float)[:3] - truth[label])
        report[label] = dict(poses=len(shared), axes=fc.axis_force(errors))
    missing = sorted(set(buckets["empty"]) ^ set(buckets["loaded"]))
    report["missing_poses"] = missing
    report["same_arrival"] = False
    return report


def joint_diagnosis(records, gaps):
    order = sorted(records)
    segments = []
    for segment_id in order:
        record = records[segment_id]
        rows = record["rows"]
        segments.append(dict(
            id=segment_id,
            label=record["label"],
            count=len(rows),
            q_median=fc.as_list(median_field(rows, "position")),
            e_median=fc.as_list(median_field(rows, "residual")),
            tau_minus_c_median=fc.as_list(median_field(rows, "unexplained")),
        ))
    transitions = []
    for previous, current in zip(segments, segments[1:]):
        kind = "加载" if current["label"] == "loaded" else "卸载"
        delta_e = np.asarray(current["e_median"]) - np.asarray(previous["e_median"])
        delta_tau = (
            np.asarray(current["tau_minus_c_median"])
            - np.asarray(previous["tau_minus_c_median"]))
        changed = [joint + 1 for joint, value in enumerate(delta_e) if abs(float(value)) > CHANGE_NM]
        transitions.append(dict(
            kind=kind,
            from_id=previous["id"],
            to_id=current["id"],
            delta_e=fc.as_list(delta_e),
            delta_tau_minus_c=fc.as_list(delta_tau),
            joints_e_changed=changed,
        ))
    q5 = [item["q_median"][4] for item in segments]
    return dict(
        segments=segments,
        transitions=transitions,
        gaps=gaps,
        joint5_median=q5,
        hang_moment="未测量，按 0",
        tool_origin="link6 到 tool：xyz 0.01 0 0，rpy -pi/4 0 0",
        threshold_nm=CHANGE_NM,
    )


def format_report(report):
    lines = [
        "V4 已删除实时 PD 保持项，模型未启用。冻结 u0 只作为对照，不作为补偿方案。",
        "载荷增量是有载估计均值减空载估计均值。标称 Fz 增量是 -4.337 N。",
        "十构型的空载和有载来自两次实验，不是同一次到达。",
        "固定构型的段间间隔没有运动记录，不补到达方向。",
        "挂点偏心没有实测，附加力矩按 0。工具原点相对 link6 是 xyz 0.01 0 0，rpy -pi/4 0 0。",
        "平均误差的单位是 N，误差等于估计减去真值。空载真值是 0，有载 Fz 真值是 -4.337。",
    ]
    for title, block in (
        ("十构型静止", report["ten_pose"]),
        ("固定构型", report["fixed_pose"]),
    ):
        lines.append(f"{title}载荷增量")
        for name in ("before", "v2", "frozen_u0"):
            lines.append(f"  {name:<10} {format_increment(block['increment'][name])}")
    for title, block in (
        ("十构型静止空载", report["ten_pose"]["empty_axes"]),
        ("十构型静止有载", report["ten_pose"]["loaded_axes"]),
        ("固定构型空载", report["fixed_pose"]["empty_axes"]),
        ("固定构型有载", report["fixed_pose"]["loaded_axes"]),
    ):
        lines.append(title)
        lines.append(f"  补偿前    {fc.format_axes(block['before'])}")
        lines.append(f"  V2        {fc.format_axes(block['v2'])}")
        lines.append(f"  冻结u0    {fc.format_axes(block['frozen_u0'])}")
    lines.append(
        "固定构型关节残差 e，单位 N·m。e = tau - c_V2(q) + J^T w_true。"
        f" |de| 大于 {CHANGE_NM:.1f} 的关节记为变化。"
    )
    diagnosis = report["diagnosis"]
    for item in diagnosis["segments"]:
        lines.append(
            f"段{item['id']} {item['label']} n={item['count']}"
            f"  q {format_joint(item['q_median'])}"
        )
        lines.append(f"  e {format_joint(item['e_median'])}")
    for item in diagnosis["transitions"]:
        joints = " ".join(str(joint) for joint in item["joints_e_changed"]) or "无"
        lines.append(
            f"{item['kind']} {item['from_id']}→{item['to_id']}"
            f"  de {format_joint(item['delta_e'])}"
            f"  d(tau-c) {format_joint(item['delta_tau_minus_c'])}"
            f"  变化关节 {joints}"
        )
    q5 = " ".join(f"{value:+.3f}" for value in diagnosis["joint5_median"])
    gaps = " ".join(f"{item['from_id']}→{item['to_id']} {item['gap_s']:.1f}s" for item in diagnosis["gaps"])
    lines.append(f"关节5中位数 {q5}")
    lines.append(f"段间间隔 {gaps}")
    return "\n".join(lines)


def main():
    arm = fc.ArmModel()
    motion = fc.load_saved_motion(fc.MODEL_V2)
    if motion is None:
        raise SystemExit("没有已保存的全补偿V2。")
    swing = fc.evaluate_swing(arm, motion)
    static = fc.static_failure_baseline(arm, {"v2": motion})
    records = fixed_records(arm, motion)
    frozen_fixed = fixed_frozen_axes(records)
    frozen_ten = ten_pose_frozen(arm, motion)
    ten_empty = dict(
        before=swing["empty"]["静止"]["before"]["axes"],
        v2=swing["empty"]["静止"]["after"]["axes"],
        frozen_u0=frozen_ten["empty"]["axes"],
    )
    ten_loaded = dict(
        before=swing["loaded"]["静止"]["before"]["axes"],
        v2=swing["loaded"]["静止"]["after"]["axes"],
        frozen_u0=frozen_ten["loaded"]["axes"],
    )
    fixed_empty = dict(
        before=static["pure_jacobian"]["empty_axes"],
        v2=static["model_on_static"]["v2"]["empty_axes"],
        frozen_u0=frozen_fixed["empty_axes"],
    )
    fixed_loaded = dict(
        before=static["pure_jacobian"]["loaded_axes"],
        v2=static["model_on_static"]["v2"]["loaded_axes"],
        frozen_u0=frozen_fixed["loaded_axes"],
    )
    diagnosis = joint_diagnosis(records, segment_gaps())
    report = dict(
        name="全补偿V4",
        enabled=False,
        validated=False,
        hold_model=None,
        ten_pose=dict(
            same_arrival=False,
            missing_poses=frozen_ten["missing_poses"],
            empty_axes=ten_empty,
            loaded_axes=ten_loaded,
            increment={
                name: estimate_increment(ten_empty[name], ten_loaded[name])
                for name in ("before", "v2", "frozen_u0")
            },
        ),
        fixed_pose=dict(
            pairs=[{"empty": empty_id, "loaded": loaded_id} for empty_id, loaded_id in frozen_fixed["pairs"]],
            empty_axes=fixed_empty,
            loaded_axes=fixed_loaded,
            increment={
                name: estimate_increment(fixed_empty[name], fixed_loaded[name])
                for name in ("before", "v2", "frozen_u0")
            },
        ),
        diagnosis=diagnosis,
    )
    report["text"] = format_report(report)
    payload = dict(
        name="全补偿V4",
        enabled=False,
        status="disabled",
        validated=False,
        base="全补偿V2",
        motion_model=motion,
        hold_model=None,
        frame="tool",
        jacobian="LOCAL_WORLD_ALIGNED",
        order="force_then_moment",
        sign="y = tau_hat0 - tau_fb, J^T w = y",
        withdrawn="已删除实时保持项 s*kp*(q_des-q)+b_h。不使用实时跟踪误差、当前反馈力矩或由当前力估计生成的置零量。",
        frozen_u0="对照，未启用。空载窗口的中位数在随后的有载窗口冻结。",
    )
    MODEL_V4.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    REPORT_V4.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(report["text"], flush=True)


if __name__ == "__main__":
    main()
