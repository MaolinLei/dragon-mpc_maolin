#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一个极简的 ADMM 分解示例（离线版本），演示如何在
  - 高层 wrench 变量 u_k
  - 低层 thrust 变量 T_k  (通过 A T_k = z_k 形成可实现的 wrench)
之间做交替优化。

这里只用一个简单的二次近似代价 J_f(u) 来代替真正的 DDP，
真正要把 DDP 放进 ADMM 里时，可以把 f 子问题换成调用 SE3MPC.solve()
并在 stage cost 里加入 (ρ/2)||u - z + λ||^2 这样的正则项。
"""

import numpy as np
from thrust_qp_layer import solve_thrust_qp_trajectory, build_example_allocation_matrix, generate_example_wrench_reference


def admm_thrust_offline_demo(
    w_ref_traj: np.ndarray,
    A: np.ndarray,
    rho: float = 1.0,
    thrust_min: float = 0.5,
    thrust_max: float = 40.0,
    n_iters: int = 10,
):
    """
    离线 ADMM：
      min_u,T  J_f(u) + I_thrust(T)  s.t.  u = A T
    其中：
      - J_f(u) 用简单二次近似：0.5 * ||u - w_ref||^2  代替真正的 DDP 代价
      - I_thrust(T) 由 solve_thrust_qp_trajectory() 实现

    ADMM 迭代：
      1) u^+ = argmin_u 0.5||u - w_ref||^2 + (ρ/2)||u - z + λ||^2
      2) T^+  = argmin_T (ρ/2)||A T - u^+ - λ||^2 + I_thrust(T)
      3) λ^+ = λ + (u^+ - A T^+)
    """
    N, dim_w = w_ref_traj.shape
    assert dim_w == 6
    A = np.asarray(A, dtype=float)

    # 初始化
    u = w_ref_traj.copy()
    z = A @ np.zeros((A.shape[1],))  # 只是形状占位
    z_traj = w_ref_traj.copy()
    lam = np.zeros_like(w_ref_traj)

    for it in range(n_iters):
        # --- 1) u 子问题（这里是解析解，因为是二次函数） ---
        # 对每个时间步独立：
        #  min_u 0.5||u - w_ref||^2 + (ρ/2)||u - z + λ||^2
        # 解：u = (w_ref + ρ (z - λ)) / (1 + ρ)
        u = (w_ref_traj + rho * (z_traj - lam)) / (1.0 + rho)

        # --- 2) T / z 子问题：用 thrust QP 做近似 ---
        # 等价于：min_T (ρ/2)||A T - (u + λ)||^2 + I_thrust(T)
        target = u + lam  # (N,6)
        T_traj, z_traj = solve_thrust_qp_trajectory(
            A,
            target,
            thrust_min=thrust_min,
            thrust_max=thrust_max,
            lambda_track=rho,
            lambda_smooth=5e-2,
        )

        # --- 3) 对偶变量更新 ---
        lam = lam + (u - z_traj)

        # 打印一次迭代的误差
        primal_res = np.linalg.norm(u - z_traj) / N
        print(f"[ADMM iter {it+1}/{n_iters}] primal_res={primal_res:.4f}")

    return u, T_traj, z_traj


def main():
    dt = 0.01
    N = 900
    mass = 4.0
    # 高层参考 wrench（可以换成从 se3_mpc_ddp 导出的 forces+torques）
    w_ref = generate_example_wrench_reference(N, dt, mass=mass)
    A = build_example_allocation_matrix(d=0.2, k_torque=0.1)

    print("Running offline ADMM demo (quadratic f + thrust QP g)...")
    u_admm, T_admm, z_admm = admm_thrust_offline_demo(
        w_ref, A, rho=1.0, thrust_min=0.5, thrust_max=60.0, n_iters=8
    )

    err_high = np.linalg.norm(u_admm - w_ref, axis=1)
    err_consistency = np.linalg.norm(u_admm - z_admm, axis=1)
    print(f"  High-level tracking error (after ADMM): mean={err_high.mean():.4f}, max={err_high.max():.4f}")
    print(f"  Consistency error ||u - A T||: mean={err_consistency.mean():.4f}, max={err_consistency.max():.4f}")


if __name__ == "__main__":
    main()

