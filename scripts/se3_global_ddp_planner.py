#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全局轨迹规划（Step 1）
- 仅考虑两个 pose（起点 + 终点）
- 使用 DDP 生成 SE(3) 参考轨迹 X_ref / U_ref
- 默认不保存文件（可通过 --save-path 显式保存）
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pinocchio as pin

from se3_mpc_ddp import SE3MPC


@dataclass
class GlobalDDPConfig:
    dt: float = 0.01
    total_time: float = 2.0
    mass: float = 4.0
    inertia_diag: tuple[float, float, float] = (0.0025, 0.0025, 0.0045)
    max_iters: int = 200
    terminal_vel_weight_mult: float = 10.0
    terminal_omega_weight_mult: float = 50.0

    # 两个 pose：start + goal
    start_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    start_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    goal_pos: tuple[float, float, float] = (0.5, 0.0, 1.0)
    goal_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)


def rpy_deg_to_rotation(rpy_deg: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    rpy = np.deg2rad(np.asarray(rpy_deg, dtype=float).reshape(3))
    return pin.rpy.rpyToMatrix(float(rpy[0]), float(rpy[1]), float(rpy[2]))


def rotation_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    q = pin.Quaternion(rot)
    out = np.array([q.x, q.y, q.z, q.w], dtype=float)
    return out / max(np.linalg.norm(out), 1e-12)


def quat_xyzw_to_rotation(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=float).reshape(4)
    q = q / max(np.linalg.norm(q), 1e-12)
    return pin.Quaternion(float(q[3]), float(q[0]), float(q[1]), float(q[2])).toRotationMatrix()


def build_state_from_pose(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    x = np.zeros(13)
    x[0:3] = np.asarray(pos, dtype=float).reshape(3)
    x[3:7] = rotation_to_quat_xyzw(rot)
    return x


def build_timing(total_time: float, dt: float) -> tuple[list[float], list[int], int]:
    horizon = max(2, int(np.round(float(total_time) / float(dt))))
    n1 = max(1, horizon // 2)
    n2 = max(1, horizon - n1)
    # 两段到达时间：中点、终点（对应相同 goal pose）
    arrival_times = [n1 * float(dt), float(total_time)]
    steps_per_segment = [n1, n2]
    return arrival_times, steps_per_segment, horizon


def plan_global_trajectory_ddp(config: GlobalDDPConfig) -> dict[str, np.ndarray | list[int] | list[float] | float]:
    start_pos = np.asarray(config.start_pos, dtype=float).reshape(3)
    goal_pos = np.asarray(config.goal_pos, dtype=float).reshape(3)
    start_rot = rpy_deg_to_rotation(config.start_rpy_deg)
    goal_rot = rpy_deg_to_rotation(config.goal_rpy_deg)

    x0 = build_state_from_pose(start_pos, start_rot)
    x_goal = build_state_from_pose(goal_pos, goal_rot)

    arrival_times, steps_per_segment, horizon = build_timing(config.total_time, config.dt)

    mpc = SE3MPC(
        mass=config.mass,
        dt=config.dt,
        horizon=horizon,
        allocation_matrix=None,
        minimize_z_force=False,
        track_orientation=True,
        body_z_only=False,
        inertia_matrix=np.diag(config.inertia_diag),
    )

    solver, _ = mpc.solve(
        x0,
        [x_goal, x_goal],
        max_iters=config.max_iters,
        Rdes_list=[goal_rot, goal_rot],
        use_multiple_shooting=True,
        arrival_times=arrival_times,
        steps_per_segment=steps_per_segment,
        terminal_velocity_zero=True,
        terminal_vel_weight_mult=config.terminal_vel_weight_mult,
        terminal_omega_weight_mult=config.terminal_omega_weight_mult,
    )

    x_ref = np.array(solver.results.xs.tolist(), dtype=float)
    u_ref = np.array(solver.results.us.tolist(), dtype=float)

    return {
        "x0": x0,
        "x_goal": x_goal,
        "X_ref": x_ref,
        "U_ref": u_ref,
        "start_position": start_pos,
        "goal_position": goal_pos,
        "start_quaternion": x0[3:7].copy(),
        "goal_quaternion": x_goal[3:7].copy(),
        "arrival_times": arrival_times,
        "steps_per_segment": steps_per_segment,
        "dt": float(config.dt),
        "total_time": float(config.total_time),
    }


def save_plan_npz(plan: dict[str, np.ndarray | list[int] | list[float] | float], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        x0=plan["x0"],
        x_goal=plan["x_goal"],
        X_ref=plan["X_ref"],
        U_ref=plan["U_ref"],
        start_position=plan["start_position"],
        goal_position=plan["goal_position"],
        start_quaternion=plan["start_quaternion"],
        goal_quaternion=plan["goal_quaternion"],
        arrival_times=np.asarray(plan["arrival_times"], dtype=float),
        steps_per_segment=np.asarray(plan["steps_per_segment"], dtype=int),
        dt=float(plan["dt"]),
        total_time=float(plan["total_time"]),
    )


def _plot_plan(plan: dict[str, np.ndarray | list[int] | list[float] | float]) -> None:
    import matplotlib.pyplot as plt

    x_ref = np.asarray(plan["X_ref"], dtype=float)

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(x_ref[:, 0], x_ref[:, 1], x_ref[:, 2], "b-", lw=2.0, label="Global DDP")
    ax.scatter(x_ref[0, 0], x_ref[0, 1], x_ref[0, 2], c="g", s=55, label="Start")
    ax.scatter(x_ref[-1, 0], x_ref[-1, 1], x_ref[-1, 2], c="r", s=55, label="Goal")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("Two-Pose Global DDP Trajectory")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Two-pose SE3 Global DDP Planner")
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--total-time", type=float, default=2.0)
    parser.add_argument("--max-iters", type=int, default=200)
    parser.add_argument("--start-pos", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--start-rpy-deg", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--goal-pos", type=float, nargs=3, default=[0.5, 0.0, 1.0])
    parser.add_argument("--goal-rpy-deg", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="可选：保存结果到 npz；默认不保存",
    )
    parser.add_argument("--plot", action="store_true", help="显示 3D 轨迹图")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()

    config = GlobalDDPConfig(
        dt=float(args.dt),
        total_time=float(args.total_time),
        max_iters=int(args.max_iters),
        start_pos=tuple(float(v) for v in args.start_pos),
        start_rpy_deg=tuple(float(v) for v in args.start_rpy_deg),
        goal_pos=tuple(float(v) for v in args.goal_pos),
        goal_rpy_deg=tuple(float(v) for v in args.goal_rpy_deg),
    )

    print("=== Global DDP Planner (Two Pose) ===")
    print(
        f"Config: dt={config.dt:.4f}s, total_time={config.total_time:.2f}s, "
        f"max_iters={config.max_iters}"
    )
    print(
        "Start pose: "
        f"pos={np.array2string(np.asarray(config.start_pos), precision=4)}, "
        f"rpy_deg={np.array2string(np.asarray(config.start_rpy_deg), precision=2)}"
    )
    print(
        "Goal  pose: "
        f"pos={np.array2string(np.asarray(config.goal_pos), precision=4)}, "
        f"rpy_deg={np.array2string(np.asarray(config.goal_rpy_deg), precision=2)}"
    )

    plan = plan_global_trajectory_ddp(config)

    x_ref = np.asarray(plan["X_ref"], dtype=float)
    u_ref = np.asarray(plan["U_ref"], dtype=float)

    pos_err_final = np.linalg.norm(x_ref[-1, 0:3] - np.asarray(config.goal_pos, dtype=float))
    q_goal = np.asarray(plan["goal_quaternion"], dtype=float)
    q_final = x_ref[-1, 3:7] / max(np.linalg.norm(x_ref[-1, 3:7]), 1e-12)
    q_goal = q_goal / max(np.linalg.norm(q_goal), 1e-12)
    quat_dist = min(np.linalg.norm(q_final - q_goal), np.linalg.norm(q_final + q_goal))

    print(f"Planned states: X_ref shape = {x_ref.shape}")
    print(f"Planned controls: U_ref shape = {u_ref.shape}")
    print(f"Final position error: {pos_err_final:.4f} m")
    print(f"Final quaternion distance: {quat_dist:.4f}")

    if args.save_path is not None and str(args.save_path).strip() != "":
        save_path = Path(args.save_path)
        save_plan_npz(plan, save_path)
        print(f"Saved: {save_path}")

    if args.plot:
        _plot_plan(plan)


if __name__ == "__main__":
    main()
