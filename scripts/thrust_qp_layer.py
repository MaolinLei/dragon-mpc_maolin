#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单版 thrust-QP 子问题：
给定一条高层参考 wrench 轨迹  w_ref[k] = [Fx,Fy,Fz,Mx,My,Mz],
以及分配矩阵 A（6 x n_rotors），求一条连续的 thrust 轨迹 T[k]，
满足：

  1) A @ T[k]  尽量逼近  w_ref[k]
  2) T[k] 在 [thrust_min, thrust_max] 内
  3) T[k] 与 T[k-1] 尽量平滑（ΔT 正则）

实现上使用 SciPy 的 SLSQP 求解一组小 QP，每个时间步一个，
并用前一时刻解作为当前时刻的初始值/平滑中心。
"""

import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt


def solve_thrust_qp_trajectory(
    allocation_matrix: np.ndarray,
    wrench_ref_traj: np.ndarray,
    thrust_min: float = 0.5,
    thrust_max: float = 40.0,
    lambda_track: float = 1.0,
    lambda_smooth: float = 1e-1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    逐时刻求解简单 thrust QP：

        min_T  λ_track * ||A T - w_ref||^2 + λ_smooth * ||T - T_prev||^2
        s.t.   thrust_min <= T_i <= thrust_max

    参数
    ----
    allocation_matrix : (6, n_rotors)
        分配矩阵 A, 满足 [Fx,Fy,Fz,Mx,My,Mz]^T = A @ T
    wrench_ref_traj : (N, 6)
        高层参考 wrench 轨迹，每一行为一个时间步的 [Fx,Fy,Fz,Mx,My,Mz]
    thrust_min, thrust_max : float
        每个旋翼的最小/最大推力（标量，统一限制）
    lambda_track : float
        追踪高层参考 wrench 的权重
    lambda_smooth : float
        平滑项权重，越大则 T[k] 越接近 T[k-1]、变化越连续

    返回
    ----
    T_traj : (N, n_rotors)
        求得的 thrust 轨迹
    wrench_exec_traj : (N, 6)
        实际由 thrust 产生的 wrench 轨迹 = A @ T_traj[k]
    """
    A = np.asarray(allocation_matrix, dtype=float)
    N, dim_w = wrench_ref_traj.shape
    assert A.shape[0] == dim_w == 6, f"A 必须是 (6, n_rotors)，当前 A 形状 = {A.shape}"

    n_rotors = A.shape[1]
    w_ref = np.asarray(wrench_ref_traj, dtype=float)

    # 推力上下界
    bounds = [(thrust_min, thrust_max)] * n_rotors

    # 结果数组
    T_traj = np.zeros((N, n_rotors))
    wrench_exec_traj = np.zeros((N, 6))

    # 初始化：用伪逆得到一个“悬停附近”的初值，再 clip 到物理范围内
    A_pinv = np.linalg.pinv(A)
    T0 = A_pinv @ w_ref[0]
    T0 = np.clip(T0, thrust_min, thrust_max)
    T_prev = T0.copy()

    for k in range(N):
        w_k = w_ref[k]

        def objective(T):
            T = np.asarray(T)
            # 追踪误差：||A T - w_ref||^2
            track = np.linalg.norm(A @ T - w_k) ** 2
            # 平滑项：||T - T_prev||^2
            smooth = np.linalg.norm(T - T_prev) ** 2
            return lambda_track * track + lambda_smooth * smooth

        # 使用上一次的解作为初值
        x0 = T_prev.copy()

        res = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": 80, "ftol": 1e-6, "disp": False},
        )

        if not res.success:
            print(
                f"[Warn] QP at step {k} did not fully converge, "
                f"status={res.status}, message={res.message}"
            )
            T_k = np.clip(x0, thrust_min, thrust_max)
        else:
            T_k = np.clip(res.x, thrust_min, thrust_max)

        T_traj[k] = T_k
        wrench_exec_traj[k] = A @ T_k
        T_prev = T_k

    return T_traj, wrench_exec_traj


def generate_example_wrench_reference(
    N: int,
    dt: float,
    mass: float = 4.0,
) -> np.ndarray:
    """
    生成一条简单的示例 wrench 参考轨迹：
      - 开始时悬停
      - 中段在 x 方向给一个轻微加速
      - 末段再减回悬停
    这里只生成 [Fx,Fy,Fz,Mx,My,Mz]，不考虑完整动力学。
    """
    w_ref = np.zeros((N, 6))

    # 悬停 Fz
    Fz_hover = mass * 9.81

    for k in range(N):
        t = k * dt

        # 分三段：0~T1 悬停，T1~T2 给 Fx，T2~T3 再回到悬停
        if t < 1.0:
            Fx = 0.0
        elif t < 3.0:
            Fx = 10.0  # 向前一个恒定水平力
        else:
            Fx = 0.0

        Fy = 0.0
        Fz = Fz_hover
        Mx = 0.0
        My = 0.0
        Mz = 0.0

        w_ref[k, :] = np.array([Fx, Fy, Fz, Mx, My, Mz])

    return w_ref


def build_example_allocation_matrix(
    d: float = 0.2,
    k_torque: float = 0.1,
) -> np.ndarray:
    """
    构造一个与 se3_mpc_ddp.py 中一致的四旋翼分配矩阵示例。

    A @ [T1,T2,T3,T4]^T = [Fx,Fy,Fz,Mx,My,Mz]^T
    """
    # 可以选择是否开启横向力通道；这里给一个非零示例
    k_xy = 0.18
    A = np.array(
        [
            [k_xy, -k_xy, -k_xy, k_xy],  # Fx
            [k_xy, k_xy, -k_xy, -k_xy],  # Fy
            [1.0, 1.0, 1.0, 1.0],  # Fz
            [0.0, d, 0.0, -d],  # Mx
            [d, 0.0, -d, 0.0],  # My
            [k_torque, -k_torque, k_torque, -k_torque],  # Mz
        ]
    )
    return A


def visualize_thrust_and_wrench(
    times: np.ndarray,
    wrench_ref: np.ndarray,
    T_traj: np.ndarray,
    wrench_exec: np.ndarray,
) -> None:
    """简单可视化：参考 wrench / 实际 wrench / thrust 轨迹。"""
    N, _ = wrench_ref.shape
    assert T_traj.shape[0] == N
    assert wrench_exec.shape[0] == N

    # === 绘制 thrust 轨迹 ===
    fig1, ax1 = plt.subplots(1, 1, figsize=(10, 5))
    n_rotors = T_traj.shape[1]
    colors = ["r", "b", "g", "m", "c", "y", "k"]

    for i in range(n_rotors):
        ax1.plot(
            times,
            T_traj[:, i],
            color=colors[i % len(colors)],
            linewidth=2,
            label=f"T{i+1}",
        )

    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Thrust [N]")
    ax1.set_title("Rotor Thrust Trajectory (QP layer)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    plt.tight_layout()

    # === 绘制 wrench 参考 vs 实际 ===
    fig2, axes = plt.subplots(2, 3, figsize=(12, 6))
    comp_labels = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]

    for i in range(6):
        r = i // 3
        c = i % 3
        ax = axes[r, c]
        ax.plot(times, wrench_ref[:, i], "k--", linewidth=1.5, label="ref")
        ax.plot(times, wrench_exec[:, i], "C0", linewidth=2, label="exec")
        ax.set_title(comp_labels[i])
        ax.grid(True, alpha=0.3)
        if r == 1:
            ax.set_xlabel("Time [s]")
        if c == 0:
            ylabel = "Force [N]" if i < 3 else "Torque [N·m]"
            ax.set_ylabel(ylabel)

    axes[0, 0].legend(loc="upper right")
    fig2.suptitle("Wrench Reference vs Executed (A @ T)", fontsize=12)
    plt.tight_layout()

    plt.show()


def main():
    """
    示例运行：
      1) 生成一条高层 wrench 参考；
      2) 构造示例分配矩阵；
      3) 用 QP 求解平滑 thrust；
      4) 可视化结果。

    之后你可以把第 (1) 步替换成从 se3_mpc_ddp.py 保存/传入的 wrench 参考。
    """
    dt = 0.01
    N = 900  # 9 秒
    times = np.arange(N) * dt

    mass = 4.0
    A = build_example_allocation_matrix(d=0.2, k_torque=0.1)
    wrench_ref = generate_example_wrench_reference(N, dt, mass=mass)

    thrust_min = 0.5
    thrust_max = 60.0

    T_traj, wrench_exec = solve_thrust_qp_trajectory(
        A,
        wrench_ref,
        thrust_min=thrust_min,
        thrust_max=thrust_max,
        lambda_track=1.0,
        lambda_smooth=5e-2,  # 可以按需要调节平滑权重
    )

    # 打印一些统计信息
    print("Thrust-QP layer result:")
    for i in range(A.shape[1]):
        print(
            f"  Rotor {i+1}: T in [{T_traj[:, i].min():.3f}, "
            f"{T_traj[:, i].max():.3f}] N, mean={T_traj[:, i].mean():.3f} N"
        )

    wrench_err = wrench_exec - wrench_ref
    err_norm = np.linalg.norm(wrench_err, axis=1)
    print(
        f"  Wrench tracking error: mean ||A T - w_ref|| = "
        f"{err_norm.mean():.4f}, max = {err_norm.max():.4f}"
    )

    visualize_thrust_and_wrench(times, wrench_ref, T_traj, wrench_exec)


if __name__ == "__main__":
    main()

