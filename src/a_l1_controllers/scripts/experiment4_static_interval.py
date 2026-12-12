#!/usr/bin/env python3
"""Experiment 4: end-effector force spread from a ±0.1 N·m static-friction interval.

This script does not import ROS and does not publish joint commands. It reads
the saved V2 model and does not rewrite it. Kinetic friction stays on the
original V2 path. Static mode turns that term off and uses the interval instead.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pinocchio as pin

import full_compensation_v2 as fc
import wrench_compare as wc

STATIC_HALF_NM = 0.1
RESULT_PATH = fc.ROOT / "data" / "experiment4_static_interval" / "result.json"


def tool_jacobian(arm, position):
    position = np.asarray(position, float)
    pin.computeJointJacobians(arm.model, arm.data, position)
    pin.updateFramePlacements(arm.model, arm.data)
    tool = arm.model.getFrameId("tool")
    jacobian = np.asarray(pin.getFrameJacobian(
        arm.model, arm.data, tool, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED), float)
    singular = np.linalg.svd(jacobian, compute_uv=False)
    return jacobian, singular


def choose_pose(arm):
    best = None
    for index, pose in enumerate(wc.POSES, start=1):
        jacobian, singular = tool_jacobian(arm, pose)
        sigma_min = float(singular.min())
        if sigma_min < wc.POSE_SIGMA_MIN:
            continue
        if best is None or sigma_min > best["sigma_min"]:
            best = dict(
                index=index,
                q=fc.as_list(pose),
                sigma=fc.as_list(singular),
                sigma_min=sigma_min,
                jacobian=jacobian,
            )
    if best is None:
        raise RuntimeError("没有奇异值达到 0.10 的构型")
    return best


def kinetic_torque(model, velocity):
    """Original V2 kinetic term, isolated from the gravity baseline."""
    velocity = np.asarray(velocity, float)
    regressor = np.zeros((fc.N, 3 * fc.N))
    joints = list(range(fc.N))
    with_friction = fc.compensation_vector(model, regressor, velocity, joints, True)
    without_friction = fc.compensation_vector(model, regressor, velocity, joints, False)
    return with_friction - without_friction


def static_interval(jacobian):
    center = np.zeros(fc.N)
    forces = []
    for signs in itertools.product((-1.0, 1.0), repeat=fc.N):
        torque = STATIC_HALF_NM * np.asarray(signs, float)
        wrench = fc.solve_wrench(jacobian, torque)
        force = np.asarray(wrench[:3], float)
        forces.append(dict(
            signs=fc.as_list(signs),
            tau_s=fc.as_list(torque),
            force=fc.as_list(force),
            norm=float(np.linalg.norm(force)),
        ))
    farthest = max(forces, key=lambda item: item["norm"])
    opposite = fc.as_list(-np.asarray(farthest["force"], float))
    span = fc.as_list(np.asarray(farthest["force"], float) - np.asarray(opposite, float))
    return dict(
        half_nm=STATIC_HALF_NM,
        combinations=len(forces),
        max_group=farthest,
        opposite_force=opposite,
        max_difference_xyz=span,
        max_difference_norm=float(np.linalg.norm(span)),
        center=fc.as_list(center),
    )


def main():
    arm = fc.ArmModel()
    motion = fc.load_saved_motion(fc.MODEL_V2)
    if motion is None:
        raise SystemExit("没有已保存的全补偿V2。")
    pose = choose_pose(arm)
    zero_velocity = np.zeros(fc.N)
    kinetic_at_rest = kinetic_torque(motion, zero_velocity)
    report = dict(
        name="实验4",
        enabled=False,
        friction_switch="static",
        switches=dict(
            kinetic="使用 V2 原有 fc·sign(v)+fv·v，不在这里重算系数",
            static="关闭动摩擦，每个关节静摩擦取 [-0.1, +0.1] N·m",
        ),
        pose_index=pose["index"],
        q=pose["q"],
        sigma=pose["sigma"],
        sigma_min=pose["sigma_min"],
        frame="tool",
        jacobian="LOCAL_WORLD_ALIGNED",
        kinetic_torque_at_rest=fc.as_list(kinetic_at_rest),
        static=static_interval(pose["jacobian"]),
    )
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    chosen = report["static"]["max_group"]
    print(
        f"构型 {pose['index']}  sigma_min {pose['sigma_min']:.4f}\n"
        f"q {pose['q']}\n"
        f"最大一组符号 {chosen['signs']}\n"
        f"该组力 Fx {chosen['force'][0]:+.4f}  Fy {chosen['force'][1]:+.4f}  "
        f"Fz {chosen['force'][2]:+.4f} N\n"
        f"力的大小 {chosen['norm']:.4f} N\n"
        f"与相反符号相差 Fx {report['static']['max_difference_xyz'][0]:+.4f}  "
        f"Fy {report['static']['max_difference_xyz'][1]:+.4f}  "
        f"Fz {report['static']['max_difference_xyz'][2]:+.4f} N\n"
        f"相差的大小 {report['static']['max_difference_norm']:.4f} N",
        flush=True,
    )


if __name__ == "__main__":
    main()
