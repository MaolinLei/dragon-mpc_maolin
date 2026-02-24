#!/usr/bin/env python3

"""
Step 2: Pinocchio URDF read + print.

Goal:
- Print tf = nsim * dt
- Load the Dragon URDF using Pinocchio
- Print basic model info (nq/nv/mass/CoM, selected frame ids)
- Print all joints and frames

Notes on CoM/CoG conventions in Pinocchio:
- pin.centerOfMass(model, data, q) returns the *global* CoM in the world frame.
- data.com[j] is the CoM of the subtree rooted at joint j, expressed in the *joint-j frame* (LOCAL).
  To convert to world: com_world = oMi[j].translation + oMi[j].rotation @ data.com[j].

中文说明（重点：关节值写到哪里、ID 怎么对应）：
- Pinocchio 里 joint 的“ID”就是 `jid`（0..model.njoints-1），对应 `model.names[jid]`。
  常见约定：`jid=0` 是 `universe`（虚拟根），`jid=1` 是 free-flyer 的 `root_joint`。
- 每个 joint 在配置向量 `q` 里占用的维度由 `model.joints[jid].nq` 决定，
  并且该 joint 在 `q` 中的起始下标是 `model.joints[jid].idx_q`。
  对于 1 自由度转动关节（nq==1），该关节角度就是 `q[idx_q]`（单位 rad）。
- 速度向量 `v` 的起始下标类似：`model.joints[jid].idx_v`，维度是 `nv`。
- 本脚本里“给关节赋值”的位置在 `build_demo_motion_trajectory()`：我们会对所有 `nq==1` 的关节写入 `q[idx_q]`。
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pinocchio as pin


def default_urdf_and_mesh() -> tuple[str, str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    urdf_path = os.path.join(repo_root, "dragon_mpc", "model", "robot.urdf")
    mesh_dir = os.path.join(repo_root, "dragon_mpc", "model")
    return urdf_path, mesh_dir


def safe_frame_id(model: pin.Model, frame_name: str) -> int | None:
    try:
        frame_id = model.getFrameId(frame_name)
    except Exception:
        return None
    if frame_id >= len(model.frames):
        return None
    return int(frame_id)


def compute_joint_world_positions(model: pin.Model, data: pin.Data, q: np.ndarray) -> np.ndarray:
    pin.forwardKinematics(model, data, q)
    positions = np.zeros((model.njoints, 3))
    for jid in range(model.njoints):
        positions[jid, :] = data.oMi[jid].translation
    return positions


def set_axes_equal_3d(ax, xyz: np.ndarray) -> None:
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] == 0:
        return
    xyz_min = xyz.min(axis=0)
    xyz_max = xyz.max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    half = 0.5 * float(np.max(xyz_max - xyz_min))
    half = max(half * 1.05, 1e-3)
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    try:
        ax.set_box_aspect((1.0, 1.0, 1.0))
    except Exception:
        pass


def build_demo_motion_trajectory(
    model: pin.Model,
    q0: np.ndarray,
    times: np.ndarray,
    q_amp: float,
    q_freq_hz: float,
    frozen_joint_ids: set[int] | None = None,
) -> np.ndarray:
    q_traj = np.tile(q0[None, :], (len(times), 1)).copy()
    frozen_joint_ids = set() if frozen_joint_ids is None else set(frozen_joint_ids)

    # 选择要“动起来”的关节集合：
    # - `jid=0` universe / `jid=1` root_joint（free-flyer）不动
    # - 只对 `nq==1` 的 1DoF 关节赋值：q[idx_q] = angle
    # - 如果在 frozen_joint_ids 里，则保持你手动输入的固定值
    moved_joint_ids = [
        jid
        for jid in range(model.njoints)
        if jid not in (0, 1) and int(model.joints[jid].nq) == 1 and jid not in frozen_joint_ids
    ]

    for k, t in enumerate(times):
        qk = q_traj[k]
        for local_i, jid in enumerate(moved_joint_ids):
            jmodel = model.joints[jid]
            # 该 joint 在配置向量 q 里的起始下标（对 nq==1，关节角度就是 q[idx_q]）
            idx_q = int(jmodel.idx_q)
            phase = 0.35 * float(local_i)
            # Ensure q_traj[0] == q0 (start exactly from neutral), while still allowing per-joint phase offsets.
            # 这里就是“给关节赋值”的地方：把关节角度写进 q[idx_q]（rad）
            qk[idx_q] = q0[idx_q] + q_amp * (
                np.sin(2.0 * np.pi * q_freq_hz * float(t) + phase) - np.sin(phase)
            )

            # 如果 URDF 里给了关节上下限，这里顺便做裁剪
            lo = float(model.lowerPositionLimit[idx_q])
            hi = float(model.upperPositionLimit[idx_q])
            if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
                qk[idx_q] = float(np.clip(qk[idx_q], lo, hi))

    return q_traj


def _parse_joint_assignments(model: pin.Model, items: list[str], degree: bool = False) -> dict[int, float]:
    """
    Parse strings like:
      - "gimbal1_roll=0.2"  (rad)
      - "3=0.2"             (joint id)
    If degree=True, values are interpreted as degrees.
    """
    out: dict[int, float] = {}
    for raw in items:
        token = raw.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Invalid joint assignment '{raw}', expected format name=value")
        key, val_str = token.split("=", 1)
        key = key.strip()
        val = float(val_str.strip())
        if degree:
            val = float(np.deg2rad(val))
        if key.isdigit():
            jid = int(key)
            if jid < 0 or jid >= model.njoints:
                raise ValueError(f"Invalid joint id '{jid}' in assignment '{raw}'")
        else:
            jid = int(model.getJointId(key))
            if jid == 0 and key != "universe":
                raise ValueError(f"Unknown joint name '{key}' in assignment '{raw}'")
        if int(model.joints[jid].nq) != 1:
            raise ValueError(
                f"Joint '{model.names[jid]}' (id={jid}) is nq={model.joints[jid].nq}; "
                "only 1DoF joints can be set with --set-joint/--set-joint-deg."
            )
        out[jid] = val
    return out


def main() -> None:
    urdf_default, mesh_default = default_urdf_and_mesh()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dt", type=float, default=0.01, help="simulation timestep [s]")
    parser.add_argument("--nsim", type=int, default=100, help="number of simulation steps")
    parser.add_argument("--urdf", type=str, default=urdf_default)
    parser.add_argument("--mesh-dir", type=str, default=mesh_default)
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="show matplotlib visualization",
    )
    parser.add_argument(
        "--demo-motion",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="generate a simple joint motion to show CoG changes",
    )
    parser.add_argument("--q-amp", type=float, default=0.30, help="demo joint angle amplitude [rad]")
    parser.add_argument("--q-freq", type=float, default=0.25, help="demo joint motion frequency [Hz]")
    parser.add_argument(
        "--observe-frame",
        type=str,
        default="gimbal4_pitch_module",
        help="frame name to observe together with CoM (world position)",
    )
    parser.add_argument(
        "--print-observe-per-step",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="print observed frame position and CoM position at each time step",
    )
    parser.add_argument(
        "--set-joint",
        action="append",
        default=[],
        help="set 1DoF joint value in rad, format: name=value or id=value; can be repeated",
    )
    parser.add_argument(
        "--set-joint-deg",
        action="append",
        default=[],
        help="set 1DoF joint value in degree, format: name=value or id=value; can be repeated",
    )
    parser.add_argument(
        "--keep-set-joints-static",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="when demo-motion is on, keep manually set joints fixed (not oscillated)",
    )
    parser.add_argument(
        "--print-per-step",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="print per-timestep joint results (can be very verbose)",
    )
    parser.add_argument(
        "--per-step-mode",
        type=str,
        choices=("world", "joint", "both"),
        default="joint",
        help="per-step CoG output frame: world / joint / both",
    )
    parser.add_argument(
        "--per-step-joints",
        type=str,
        default="all",
        help="comma-separated joint ids or joint names to print, or 'all'",
    )
    parser.add_argument("--per-step-precision", type=int, default=6, help="float printing precision")
    parser.add_argument(
        "--per-step-orient-repr",
        type=str,
        choices=("rpy_deg", "rpy_rad", "quat_xyzw"),
        default="rpy_deg",
        help="joint orientation representation in per-step printouts",
    )
    args = parser.parse_args()

    print("=== Step 1: Time Grid ===")
    tf = float(args.nsim) * float(args.dt)
    times = np.linspace(0.0, tf, int(args.nsim) + 1)
    print(f"dt={args.dt:.6f} s, nsim={args.nsim}, tf={tf:.6f} s, times_len={len(times)}")
    print(f"t0={times[0]:.6f} s, tf={times[-1]:.6f} s")

    if not os.path.exists(args.urdf):
        raise FileNotFoundError(f"URDF not found: {args.urdf}")
    if not os.path.isdir(args.mesh_dir):
        raise FileNotFoundError(f"mesh-dir not found: {args.mesh_dir}")

    print("\n=== Step 2: Load URDF (Pinocchio) ===")
    model = pin.buildModelFromUrdf(args.urdf, pin.JointModelFreeFlyer())
    data = model.createData()

    # Pinocchio 的 joint ID 分配规则：
    # - `jid` 由 Pinocchio 按 URDF 构建树结构时生成（对应 `model.names[jid]`）
    # - 可用 `model.getJointId("joint_name")` 从名字查到 ID
    # - `model.parents[jid]` 给出父 joint 的 ID
    q0 = pin.neutral(model)
    joint_set_rad = _parse_joint_assignments(model, list(args.set_joint), degree=False)
    joint_set_deg = _parse_joint_assignments(model, list(args.set_joint_deg), degree=True)
    # Degree assignments override rad assignments for the same joint if both are provided.
    joint_set = {**joint_set_rad, **joint_set_deg}
    if len(joint_set) > 0:
        print("\nManual joint assignments on q0:")
        for jid in sorted(joint_set.keys()):
            idx_q = int(model.joints[jid].idx_q)
            lo = float(model.lowerPositionLimit[idx_q])
            hi = float(model.upperPositionLimit[idx_q])
            q_set = float(joint_set[jid])
            if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
                q_set = float(np.clip(q_set, lo, hi))
            q0[idx_q] = q_set
            print(
                f"  jid={jid:2d}, name={model.names[jid]:20s}, "
                f"q={q_set:+.6f} rad ({np.degrees(q_set):+.2f} deg)"
            )
    mass = float(pin.computeTotalMass(model))
    com0 = pin.centerOfMass(model, data, q0).copy()

    print(f"URDF: {args.urdf}")
    print(f"Model: nq={model.nq}, nv={model.nv}, njoints={model.njoints}, nframes={len(model.frames)}")
    print(f"Mass: {mass:.6f} kg")
    print(f"CoM(q0): {np.array2string(com0, precision=6)}")
    if model.njoints > 1:
        base_joint = model.joints[1]
        print(
            "Floating base joint: "
            f"name={model.names[1]}, type={base_joint.shortname()}, nq={base_joint.nq}, nv={base_joint.nv}"
        )

    for fname in ("thrust1", "thrust2", "thrust3", "thrust4"):
        fid = safe_frame_id(model, fname)
        print(f"FrameId({fname}): {fid}")
    observe_frame_id = safe_frame_id(model, args.observe_frame)
    if observe_frame_id is None:
        print(
            f"[Warning] observe-frame '{args.observe_frame}' not found in model frames; "
            "frame observation disabled."
        )
    else:
        print(f"FrameId({args.observe_frame}): {observe_frame_id}")

    print("\n=== Step 3: Joints (All) ===")
    print("  id | name                           | parent (id:name)        | type                    | nq nv | idx_q idx_v")
    print("  ---+--------------------------------+-------------------------+-------------------------+-------+------------")
    # 这里 enumerate(model.names) 的下标就是 joint 的 ID（jid）
    for jid, name in enumerate(model.names):
        jmodel = model.joints[jid]
        parent = int(model.parents[jid]) if jid < len(model.parents) else -1
        parent_name = model.names[parent] if 0 <= parent < len(model.names) else "None"
        print(
            f"  {jid:3d} | "
            f"{name:30s} | "
            f"{parent:3d}:{parent_name:19s} | "
            f"{jmodel.shortname():23s} | "
            f"{jmodel.nq:2d} {jmodel.nv:2d} | "
            f"{jmodel.idx_q:5d} {jmodel.idx_v:5d}"
        )

    print("\n=== Step 4: Frames (All) ===")
    print("  id | name                           | type         | parentJoint (id:name)")
    print("  ---+--------------------------------+--------------+----------------------")
    for fid, frame in enumerate(model.frames):
        parent_joint_id = int(frame.parentJoint)
        parent_joint_name = model.names[parent_joint_id] if parent_joint_id < len(model.names) else "?"
        ftype = str(frame.type)
        print(
            f"  {fid:3d} | "
            f"{frame.name:30s} | "
            f"{ftype:12s} | "
            f"{parent_joint_id:3d}:{parent_joint_name}"
        )

    print("\n=== Step 5: Subtree CoG (CoM) Under Each Joint ===")
    if args.demo_motion:
        frozen_joint_ids = set(joint_set.keys()) if args.keep_set_joints_static else set()
        q_traj = build_demo_motion_trajectory(
            model=model,
            q0=q0,
            times=times,
            q_amp=float(args.q_amp),
            q_freq_hz=float(args.q_freq),
            frozen_joint_ids=frozen_joint_ids,
        )
        print(
            f"Demo motion enabled: amp={float(args.q_amp):.3f} rad, "
            f"freq={float(args.q_freq):.3f} Hz, steps={len(times)}"
        )
        if len(frozen_joint_ids) > 0 and args.keep_set_joints_static:
            frozen_names = [model.names[jid] for jid in sorted(frozen_joint_ids)]
            print(f"  Frozen joints (keep fixed): {frozen_names}")
    else:
        q_traj = np.tile(q0[None, :], (len(times), 1)).copy()
        print("Demo motion disabled: using constant q0")

    com_traj = np.zeros((len(times), 3))
    com_traj_ref = np.zeros((len(times), 3))
    com_ref_joint_id = 1  # By convention with free-flyer models: jid=1 is root_joint.
    observe_frame_pos_traj = np.zeros((len(times), 3))
    subtree_com_local_traj = np.zeros((len(times), model.njoints, 3))
    subtree_com_world_traj = np.zeros((len(times), model.njoints, 3))
    joint_pos_traj = np.zeros((len(times), model.njoints, 3))
    joint_rpy_traj = np.zeros((len(times), model.njoints, 3))
    joint_quat_traj = np.zeros((len(times), model.njoints, 4))  # [x,y,z,w]
    subtree_mass = None
    for k in range(len(times)):
        # Compute global CoM (world) and per-joint subtree CoM in LOCAL joint frames.
        com_k = pin.centerOfMass(model, data, q_traj[k])
        # Ensure we have joint placements for world conversion.
        pin.forwardKinematics(model, data, q_traj[k])
        pin.updateFramePlacements(model, data)
        com_traj[k, :] = com_k
        if observe_frame_id is not None:
            observe_frame_pos_traj[k, :] = data.oMf[observe_frame_id].translation
        subtree_com_local_k = np.array(data.com)  # LOCAL joint frames (Pinocchio convention)
        subtree_com_local_traj[k, :, :] = subtree_com_local_k
        for jid in range(model.njoints):
            oMi = data.oMi[jid]
            joint_pos_traj[k, jid, :] = oMi.translation
            joint_rpy_traj[k, jid, :] = pin.rpy.matrixToRpy(oMi.rotation)
            joint_quat_traj[k, jid, :] = pin.Quaternion(oMi.rotation).coeffs()
            subtree_com_world_traj[k, jid, :] = oMi.translation + oMi.rotation @ subtree_com_local_k[jid]
        # Global CoM expressed in the reference joint frame (default: root_joint).
        if 0 <= com_ref_joint_id < model.njoints:
            oMi_ref = data.oMi[com_ref_joint_id]
            com_traj_ref[k, :] = oMi_ref.rotation.T @ (com_k - oMi_ref.translation)
        else:
            com_traj_ref[k, :] = com_k
        if subtree_mass is None:
            subtree_mass = np.array(data.mass, dtype=float)
    assert subtree_mass is not None

    subtree_com_world0 = subtree_com_world_traj[0]
    subtree_com_worldT = subtree_com_world_traj[-1]
    delta_world_final = np.linalg.norm(subtree_com_worldT - subtree_com_world0, axis=1)
    delta_world_max = np.max(
        np.linalg.norm(subtree_com_world_traj - subtree_com_world0[None, :, :], axis=2), axis=0
    )

    print(
        "  id | name                           | subtree_mass [kg] | |d_final| [m] | max|d| [m] | CoM0_world [x y z]              | CoMT_world [x y z]"
    )
    print(
        "  ---+--------------------------------+------------------+--------------+-----------+----------------------------------+----------------------------------"
    )
    for jid in range(model.njoints):
        print(
            f"  {jid:3d} | "
            f"{model.names[jid]:30s} | "
            f"{subtree_mass[jid]:16.6f} | "
            f"{delta_world_final[jid]:12.6f} | "
            f"{delta_world_max[jid]:9.6f} | "
            f"{np.array2string(subtree_com_world0[jid], precision=6):<32s} | "
            f"{np.array2string(subtree_com_worldT[jid], precision=6)}"
        )

    print(
        "\nGlobal CoM change: "
        f"|d_final|={float(np.linalg.norm(com_traj[-1] - com_traj[0])):.6f} m, "
        f"max|d|={float(np.max(np.linalg.norm(com_traj - com_traj[0][None, :], axis=1))):.6f} m"
    )
    print(f"Global CoM start: {np.array2string(com_traj[0], precision=6)}")
    print(f"Global CoM end  : {np.array2string(com_traj[-1], precision=6)}")
    print(
        "Global CoM in root_joint frame: "
        f"|d_final|={float(np.linalg.norm(com_traj_ref[-1] - com_traj_ref[0])):.6f} m, "
        f"max|d|={float(np.max(np.linalg.norm(com_traj_ref - com_traj_ref[0][None, :], axis=1))):.6f} m"
    )
    print(f"  CoM_root start: {np.array2string(com_traj_ref[0], precision=6)}")
    print(f"  CoM_root end  : {np.array2string(com_traj_ref[-1], precision=6)}")
    if observe_frame_id is not None:
        observe_delta = np.linalg.norm(observe_frame_pos_traj[-1] - observe_frame_pos_traj[0])
        observe_rel = observe_frame_pos_traj - com_traj
        observe_rel_dist = np.linalg.norm(observe_rel, axis=1)
        print(
            f"\nObserved frame '{args.observe_frame}' position change: "
            f"|d_final|={observe_delta:.6f} m"
        )
        print(f"  Frame start: {np.array2string(observe_frame_pos_traj[0], precision=6)}")
        print(f"  Frame end  : {np.array2string(observe_frame_pos_traj[-1], precision=6)}")
        print(
            f"  Distance(frame, CoM): min={observe_rel_dist.min():.6f} m, "
            f"max={observe_rel_dist.max():.6f} m, final={observe_rel_dist[-1]:.6f} m"
        )

    print("\n=== Step 6: Subtree CoG in Each Joint Frame (LOCAL, Pinocchio data.com) ===")
    subtree_com_local0 = subtree_com_local_traj[0]
    subtree_com_localT = subtree_com_local_traj[-1]
    delta_local_final = np.linalg.norm(subtree_com_localT - subtree_com_local0, axis=1)
    delta_local_max = np.max(
        np.linalg.norm(subtree_com_local_traj - subtree_com_local0[None, :, :], axis=2), axis=0
    )
    print(
        "  id | name                           | subtree_mass [kg] | |d_final| [m] | max|d| [m] | CoM0_joint [x y z]             | CoMT_joint [x y z]"
    )
    print(
        "  ---+--------------------------------+------------------+--------------+-----------+----------------------------------+----------------------------------"
    )
    for jid in range(model.njoints):
        print(
            f"  {jid:3d} | "
            f"{model.names[jid]:30s} | "
            f"{subtree_mass[jid]:16.6f} | "
            f"{delta_local_final[jid]:12.6f} | "
            f"{delta_local_max[jid]:9.6f} | "
            f"{np.array2string(subtree_com_local0[jid], precision=6):<32s} | "
            f"{np.array2string(subtree_com_localT[jid], precision=6)}"
        )

    # Note: a center of gravity (CoG/CoM) is a point and does not have an intrinsic orientation.
    # When users ask for "CoG orientation", what we can meaningfully print is the orientation of the
    # reference frame in which the CoG vector is expressed (here: each joint frame in world).
    print("\n=== Step 6.5: Joint Orientation (World) + Change Magnitudes ===")
    joint_quat0 = joint_quat_traj[0]  # (njoints, 4) [x,y,z,w]
    # Angle between orientations using quaternion dot-product: angle = 2*acos(|q0·qk|).
    dot_series = np.abs(np.sum(joint_quat_traj * joint_quat0[None, :, :], axis=2))
    dot_series = np.clip(dot_series, -1.0, 1.0)
    angle_series = 2.0 * np.arccos(dot_series)  # (T, njoints), radians
    angle_final_deg = np.degrees(angle_series[-1])
    angle_max_deg = np.degrees(np.max(angle_series, axis=0))

    rpy0_deg = np.degrees(joint_rpy_traj[0])
    rpyT_deg = np.degrees(joint_rpy_traj[-1])
    print(
        "  id | name                           | |dR_final| [deg] | max|dR| [deg] | RPY0_world [deg]                 | RPYT_world [deg]"
    )
    print(
        "  ---+--------------------------------+----------------+--------------+----------------------------------+----------------------------------"
    )
    for jid in range(model.njoints):
        print(
            f"  {jid:3d} | "
            f"{model.names[jid]:30s} | "
            f"{float(angle_final_deg[jid]):14.6f} | "
            f"{float(angle_max_deg[jid]):12.6f} | "
            f"{np.array2string(rpy0_deg[jid], precision=3):<32s} | "
            f"{np.array2string(rpyT_deg[jid], precision=3)}"
        )

    if args.print_per_step:
        print("\n=== Step 7: Per-Timestep Joint Results ===")
        if args.per_step_joints.strip().lower() == "all":
            joint_ids_to_print = list(range(model.njoints))
        else:
            joint_ids_to_print = []
            # --per-step-joints 支持两种写法：
            # 1) 直接给 joint ID（数字，比如 "3,5,7"）
            # 2) 给 joint name（字符串，比如 "gimbal1_pitch,joint2_yaw"），再用 getJointId 查到 ID
            for token in args.per_step_joints.split(","):
                token = token.strip()
                if not token:
                    continue
                if token.isdigit():
                    joint_ids_to_print.append(int(token))
                else:
                    try:
                        joint_ids_to_print.append(int(model.getJointId(token)))
                    except Exception:
                        raise ValueError(f"Unknown joint id/name in --per-step-joints: {token}")
            joint_ids_to_print = sorted(set(joint_ids_to_print))

        prec = int(max(args.per_step_precision, 0))
        for k, t in enumerate(times):
            print(f"\n--- t={float(t):.6f} s (k={k}) ---")
            print(f"Global CoM(world): {np.array2string(com_traj[k], precision=prec)}")
            print(f"Global CoM(root_joint frame): {np.array2string(com_traj_ref[k], precision=prec)}")
            if observe_frame_id is not None and args.print_observe_per_step:
                rel_vec = observe_frame_pos_traj[k] - com_traj[k]
                rel_dist = float(np.linalg.norm(rel_vec))
                print(
                    f"Observed frame {args.observe_frame}(world): "
                    f"{np.array2string(observe_frame_pos_traj[k], precision=prec)}"
                )
                print(
                    f"Frame-CoM delta(world): {np.array2string(rel_vec, precision=prec)}, "
                    f"|delta|={rel_dist:.{prec}f} m"
                )

            def fmt_orient(jid: int) -> str:
                if args.per_step_orient_repr == "quat_xyzw":
                    return np.array2string(joint_quat_traj[k, jid], precision=prec)
                if args.per_step_orient_repr == "rpy_rad":
                    return np.array2string(joint_rpy_traj[k, jid], precision=prec)
                return np.array2string(np.degrees(joint_rpy_traj[k, jid]), precision=prec)

            if args.per_step_mode in ("world", "both"):
                print(
                    "  id | name                           | q [rad]    | joint_pos(world)                | joint_orient(world)              | subtree_CoG(world)"
                )
                print(
                    "  ---+--------------------------------+-----------+----------------------------------+----------------------------------+----------------------------------"
                )
                for jid in joint_ids_to_print:
                    if jid < 0 or jid >= model.njoints:
                        continue
                    jmodel = model.joints[jid]
                    q_val = np.nan
                    if int(jmodel.nq) == 1 and int(jmodel.idx_q) >= 0:
                        q_val = float(q_traj[k, int(jmodel.idx_q)])
                    print(
                        f"  {jid:3d} | "
                        f"{model.names[jid]:30s} | "
                        f"{q_val:9.5f} | "
                        f"{np.array2string(joint_pos_traj[k, jid], precision=prec):<32s} | "
                        f"{fmt_orient(jid):<32s} | "
                        f"{np.array2string(subtree_com_world_traj[k, jid], precision=prec)}"
                    )
            if args.per_step_mode in ("joint", "both"):
                print(
                    "  id | name                           | q [rad]    | joint_orient(world)              | subtree_CoG(joint frame)"
                )
                print(
                    "  ---+--------------------------------+-----------+----------------------------------+----------------------------------"
                )
                for jid in joint_ids_to_print:
                    if jid < 0 or jid >= model.njoints:
                        continue
                    jmodel = model.joints[jid]
                    q_val = np.nan
                    if int(jmodel.nq) == 1 and int(jmodel.idx_q) >= 0:
                        q_val = float(q_traj[k, int(jmodel.idx_q)])
                    print(
                        f"  {jid:3d} | "
                        f"{model.names[jid]:30s} | "
                        f"{q_val:9.5f} | "
                        f"{fmt_orient(jid):<32s} | "
                        f"{np.array2string(subtree_com_local_traj[k, jid], precision=prec)}"
                    )

    if args.plot:
        try:
            import matplotlib.pyplot as plt

            q_start = q_traj[0]
            q_end = q_traj[-1]
            joints_start = compute_joint_world_positions(model, data, q_start)
            joints_end = compute_joint_world_positions(model, data, q_end)

            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection="3d")

            # Skeleton edges (joint-parent links)
            for jid in range(1, model.njoints):
                parent = int(model.parents[jid])
                if parent < 0 or parent >= model.njoints:
                    continue
                ax.plot(
                    [joints_start[parent, 0], joints_start[jid, 0]],
                    [joints_start[parent, 1], joints_start[jid, 1]],
                    [joints_start[parent, 2], joints_start[jid, 2]],
                    color="tab:blue",
                    linewidth=2,
                    alpha=0.8,
                )
                ax.plot(
                    [joints_end[parent, 0], joints_end[jid, 0]],
                    [joints_end[parent, 1], joints_end[jid, 1]],
                    [joints_end[parent, 2], joints_end[jid, 2]],
                    color="tab:red",
                    linewidth=2,
                    alpha=0.8,
                )

            ax.plot(
                com_traj[:, 0],
                com_traj[:, 1],
                com_traj[:, 2],
                "k--",
                linewidth=1.5,
                alpha=0.9,
                label="Global CoM (traj)",
            )
            ax.scatter(com_traj[0, 0], com_traj[0, 1], com_traj[0, 2], c="k", s=60, marker="o", label="CoM start")
            ax.scatter(com_traj[-1, 0], com_traj[-1, 1], com_traj[-1, 2], c="k", s=60, marker="s", label="CoM end")
            if observe_frame_id is not None:
                ax.plot(
                    observe_frame_pos_traj[:, 0],
                    observe_frame_pos_traj[:, 1],
                    observe_frame_pos_traj[:, 2],
                    color="tab:purple",
                    linewidth=1.8,
                    alpha=0.9,
                    label=f"{args.observe_frame} (traj)",
                )
                ax.scatter(
                    observe_frame_pos_traj[0, 0],
                    observe_frame_pos_traj[0, 1],
                    observe_frame_pos_traj[0, 2],
                    c="tab:purple",
                    s=50,
                    marker="^",
                    label=f"{args.observe_frame} start",
                )
                ax.scatter(
                    observe_frame_pos_traj[-1, 0],
                    observe_frame_pos_traj[-1, 1],
                    observe_frame_pos_traj[-1, 2],
                    c="tab:purple",
                    s=50,
                    marker="v",
                    label=f"{args.observe_frame} end",
                )

            ax.set_title("Dragon: Skeleton (start=blue, end=red) + Global CoM")
            ax.set_xlabel("X [m]")
            ax.set_ylabel("Y [m]")
            ax.set_zlabel("Z [m]")
            ax.grid(True, alpha=0.3)
            ax.legend()

            if observe_frame_id is not None:
                set_axes_equal_3d(ax, np.vstack([joints_start, joints_end, com_traj, observe_frame_pos_traj]))
            else:
                set_axes_equal_3d(ax, np.vstack([joints_start, joints_end, com_traj]))
            plt.tight_layout()
            plt.show()
        except Exception as e:
            print(f"[Warning] Plot failed: {e}")


if __name__ == "__main__":
    main()
