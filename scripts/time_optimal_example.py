#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
时间优化 + 置信域约束示例
=========================

演示如何使用时间优化、平滑性和置信域约束来：
1. 让轨迹更快（时间最优）
2. 让轨迹更平坦（平滑性约束）
3. 让轨迹更可信（置信域约束）
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pinocchio as pin

from se3_mpc_ddp import SE3MPC


def main():
    """主函数：演示时间优化和置信域约束"""
    print("=" * 60)
    print("时间优化 + 置信域约束示例")
    print("=" * 60)
    
    # ========== 参数设置 ==========
    dt = 0.01  # 基础时间步长
    mass = 1.0
    inertia = np.diag([0.01, 0.01, 0.02])
    horizon = 200
    
    # 初始状态
    x0 = np.zeros(13)
    x0[0:3] = np.array([0.0, 0.0, 0.0])
    x0[3:7] = np.array([0.0, 0.0, 0.0, 1.0])
    
    # 期望航点
    desired_points = [
        {
            'position': np.array([1.0, 0.5, 0.8]),
            'rotation': np.eye(3),
        },
        {
            'position': np.array([2.0, 1.0, 0.5]),
            'rotation': np.eye(3),
        },
    ]
    
    arrival_times = [3.0, 6.0]
    
    # ========== 构建期望状态列表 ==========
    xdes_list = []
    Rdes_list = []
    for pt in desired_points:
        xd = np.zeros(13)
        xd[0:3] = pt['position']
        q = pin.Quaternion(pt['rotation'])
        xd[3:7] = [q.x, q.y, q.z, q.w]
        xdes_list.append(xd)
        Rdes_list.append(pt['rotation'])
    
    # ========== 场景1：标准轨迹（无时间优化） ==========
    print("\n场景1：标准轨迹（无时间优化、无平滑性、无置信域）")
    print("-" * 60)
    
    mpc1 = SE3MPC(
        mass=mass,
        dt=dt,
        horizon=horizon,
        allocation_matrix=None,
        inertia_matrix=inertia
    )
    
    solver1, _ = mpc1.solve(
        x0, xdes_list,
        max_iters=80,
        Rdes_list=Rdes_list,
        use_multiple_shooting=True,
        arrival_times=arrival_times,
        terminal_velocity_zero=True,
        enable_time_optimal=False,  # 不启用时间优化
        enable_smoothness=False,    # 不启用平滑性
        enable_trust_region=False,  # 不启用置信域
    )
    
    X1 = np.array(solver1.results.xs.tolist())
    U1 = np.array(solver1.results.us.tolist())
    total_time1 = len(X1) * dt
    
    print(f"  总时间: {total_time1:.2f}s")
    print(f"  最终位置误差: {np.linalg.norm(X1[-1, 0:3] - xdes_list[-1][0:3]):.4f}m")
    
    # ========== 场景2：时间优化轨迹（更快） ==========
    print("\n场景2：时间优化轨迹（启用时间优化）")
    print("-" * 60)
    
    mpc2 = SE3MPC(
        mass=mass,
        dt=dt,
        horizon=horizon,
        allocation_matrix=None,
        inertia_matrix=inertia
    )
    
    solver2, _ = mpc2.solve(
        x0, xdes_list,
        max_iters=80,
        Rdes_list=Rdes_list,
        use_multiple_shooting=True,
        arrival_times=arrival_times,
        terminal_velocity_zero=True,
        enable_time_optimal=True,   # 启用时间优化
        time_weight=0.5,             # 时间代价权重
        enable_smoothness=False,
        enable_trust_region=False,
    )
    
    X2 = np.array(solver2.results.xs.tolist())
    U2 = np.array(solver2.results.us.tolist())
    total_time2 = len(X2) * dt
    
    print(f"  总时间: {total_time2:.2f}s")
    print(f"  最终位置误差: {np.linalg.norm(X2[-1, 0:3] - xdes_list[-1][0:3]):.4f}m")
    
    # ========== 场景3：平滑性优化轨迹（更平坦） ==========
    print("\n场景3：平滑性优化轨迹（启用平滑性约束）")
    print("-" * 60)
    
    mpc3 = SE3MPC(
        mass=mass,
        dt=dt,
        horizon=horizon,
        allocation_matrix=None,
        inertia_matrix=inertia
    )
    
    solver3, _ = mpc3.solve(
        x0, xdes_list,
        max_iters=80,
        Rdes_list=Rdes_list,
        use_multiple_shooting=True,
        arrival_times=arrival_times,
        terminal_velocity_zero=True,
        enable_time_optimal=False,
        enable_smoothness=True,     # 启用平滑性
        smooth_weight=0.2,          # 平滑性权重
        enable_trust_region=False,
    )
    
    X3 = np.array(solver3.results.xs.tolist())
    U3 = np.array(solver3.results.us.tolist())
    total_time3 = len(X3) * dt
    
    print(f"  总时间: {total_time3:.2f}s")
    print(f"  最终位置误差: {np.linalg.norm(X3[-1, 0:3] - xdes_list[-1][0:3]):.4f}m")
    
    # 计算平滑性指标（控制变化率）
    du3 = np.diff(U3, axis=0)
    smoothness3 = np.mean(np.linalg.norm(du3, axis=1))
    print(f"  平滑性指标（平均控制变化率）: {smoothness3:.4f}")
    
    # ========== 场景4：置信域约束轨迹（更可信） ==========
    print("\n场景4：置信域约束轨迹（启用置信域约束）")
    print("-" * 60)
    
    # 使用场景1的结果作为参考轨迹（置信域中心）
    xs_ref = X1
    us_ref = U1
    
    mpc4 = SE3MPC(
        mass=mass,
        dt=dt,
        horizon=horizon,
        allocation_matrix=None,
        inertia_matrix=inertia
    )
    
    solver4, _ = mpc4.solve(
        x0, xdes_list,
        max_iters=80,
        Rdes_list=Rdes_list,
        use_multiple_shooting=True,
        arrival_times=arrival_times,
        terminal_velocity_zero=True,
        xs_init=xs_ref,  # 使用参考轨迹作为初始猜测
        us_init=us_ref,
        enable_time_optimal=False,
        enable_smoothness=False,
        enable_trust_region=True,   # 启用置信域约束
        delta_x_max=1.0,            # 状态置信域半径
        delta_u_max=5.0,             # 控制置信域半径
        trust_weight=50.0,           # 置信域约束权重
    )
    
    X4 = np.array(solver4.results.xs.tolist())
    U4 = np.array(solver4.results.us.tolist())
    total_time4 = len(X4) * dt
    
    print(f"  总时间: {total_time4:.2f}s")
    print(f"  最终位置误差: {np.linalg.norm(X4[-1, 0:3] - xdes_list[-1][0:3]):.4f}m")
    
    # 计算与参考轨迹的偏差
    dx4 = X4 - xs_ref
    du4 = U4 - us_ref
    max_state_dev = np.max(np.linalg.norm(dx4, axis=1))
    max_control_dev = np.max(np.linalg.norm(du4, axis=1))
    print(f"  最大状态偏差: {max_state_dev:.4f}m")
    print(f"  最大控制偏差: {max_control_dev:.4f}N")
    
    # ========== 场景5：组合优化（时间 + 平滑性 + 置信域） ==========
    print("\n场景5：组合优化（时间 + 平滑性 + 置信域）")
    print("-" * 60)
    
    mpc5 = SE3MPC(
        mass=mass,
        dt=dt,
        horizon=horizon,
        allocation_matrix=None,
        inertia_matrix=inertia
    )
    
    solver5, _ = mpc5.solve(
        x0, xdes_list,
        max_iters=100,
        Rdes_list=Rdes_list,
        use_multiple_shooting=True,
        arrival_times=arrival_times,
        terminal_velocity_zero=True,
        xs_init=xs_ref,
        us_init=us_ref,
        enable_time_optimal=True,   # 时间优化
        time_weight=0.3,
        enable_smoothness=True,     # 平滑性
        smooth_weight=0.15,
        enable_trust_region=True,   # 置信域
        delta_x_max=1.5,
        delta_u_max=8.0,
        trust_weight=30.0,
    )
    
    X5 = np.array(solver5.results.xs.tolist())
    U5 = np.array(solver5.results.us.tolist())
    total_time5 = len(X5) * dt
    
    print(f"  总时间: {total_time5:.2f}s")
    print(f"  最终位置误差: {np.linalg.norm(X5[-1, 0:3] - xdes_list[-1][0:3]):.4f}m")
    
    du5 = np.diff(U5, axis=0)
    smoothness5 = np.mean(np.linalg.norm(du5, axis=1))
    print(f"  平滑性指标: {smoothness5:.4f}")
    
    dx5 = X5 - xs_ref
    max_state_dev5 = np.max(np.linalg.norm(dx5, axis=1))
    print(f"  最大状态偏差: {max_state_dev5:.4f}m")
    
    # ========== 可视化对比 ==========
    print("\n生成可视化对比图...")
    
    fig = plt.figure(figsize=(16, 10))
    
    # 1. 3D 轨迹对比
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.plot(X1[:, 0], X1[:, 1], X1[:, 2], 'b-', label='标准', linewidth=2, alpha=0.7)
    ax1.plot(X2[:, 0], X2[:, 1], X2[:, 2], 'r-', label='时间优化', linewidth=2, alpha=0.7)
    ax1.plot(X3[:, 0], X3[:, 1], X3[:, 2], 'g-', label='平滑性', linewidth=2, alpha=0.7)
    ax1.plot(X4[:, 0], X4[:, 1], X4[:, 2], 'm-', label='置信域', linewidth=2, alpha=0.7)
    ax1.plot(X5[:, 0], X5[:, 1], X5[:, 2], 'c-', label='组合优化', linewidth=2, alpha=0.7)
    for i, pt in enumerate(desired_points):
        ax1.scatter(pt['position'][0], pt['position'][1], pt['position'][2],
                   c='black', s=100, marker='*', label=f'WP{i+1}' if i == 0 else '')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title('3D 轨迹对比')
    ax1.legend()
    ax1.grid(True)
    
    # 2. 控制输入对比（Fz）
    ax2 = fig.add_subplot(2, 3, 2)
    t1 = np.arange(len(U1)) * dt
    t2 = np.arange(len(U2)) * dt
    t3 = np.arange(len(U3)) * dt
    t4 = np.arange(len(U4)) * dt
    t5 = np.arange(len(U5)) * dt
    ax2.plot(t1, U1[:, 2], 'b-', label='标准', linewidth=2)
    ax2.plot(t2, U2[:, 2], 'r-', label='时间优化', linewidth=2)
    ax2.plot(t3, U3[:, 2], 'g-', label='平滑性', linewidth=2)
    ax2.plot(t4, U4[:, 2], 'm-', label='置信域', linewidth=2)
    ax2.plot(t5, U5[:, 2], 'c-', label='组合优化', linewidth=2)
    ax2.set_xlabel('时间 (s)')
    ax2.set_ylabel('Fz (N)')
    ax2.set_title('控制输入对比 (Fz)')
    ax2.legend()
    ax2.grid(True)
    
    # 3. 控制变化率对比（平滑性）
    ax3 = fig.add_subplot(2, 3, 3)
    du1 = np.diff(U1, axis=0)
    du2 = np.diff(U2, axis=0)
    du3 = np.diff(U3, axis=0)
    du4 = np.diff(U4, axis=0)
    du5 = np.diff(U5, axis=0)
    ax3.plot(t1[:-1], np.linalg.norm(du1, axis=1), 'b-', label='标准', linewidth=2)
    ax3.plot(t2[:-1], np.linalg.norm(du2, axis=1), 'r-', label='时间优化', linewidth=2)
    ax3.plot(t3[:-1], np.linalg.norm(du3, axis=1), 'g-', label='平滑性', linewidth=2)
    ax3.plot(t4[:-1], np.linalg.norm(du4, axis=1), 'm-', label='置信域', linewidth=2)
    ax3.plot(t5[:-1], np.linalg.norm(du5, axis=1), 'c-', label='组合优化', linewidth=2)
    ax3.set_xlabel('时间 (s)')
    ax3.set_ylabel('控制变化率 ||du||')
    ax3.set_title('平滑性对比（控制变化率）')
    ax3.legend()
    ax3.grid(True)
    
    # 4. 速度对比
    ax4 = fig.add_subplot(2, 3, 4)
    v1 = np.linalg.norm(X1[:, 7:10], axis=1)
    v2 = np.linalg.norm(X2[:, 7:10], axis=1)
    v3 = np.linalg.norm(X3[:, 7:10], axis=1)
    v4 = np.linalg.norm(X4[:, 7:10], axis=1)
    v5 = np.linalg.norm(X5[:, 7:10], axis=1)
    # 速度对应的是状态长度（len(X*)），时间轴也要用状态长度
    t1_v = np.arange(len(X1)) * dt
    t2_v = np.arange(len(X2)) * dt
    t3_v = np.arange(len(X3)) * dt
    t4_v = np.arange(len(X4)) * dt
    t5_v = np.arange(len(X5)) * dt
    ax4.plot(t1_v, v1, 'b-', label='标准', linewidth=2)
    ax4.plot(t2_v, v2, 'r-', label='时间优化', linewidth=2)
    ax4.plot(t3_v, v3, 'g-', label='平滑性', linewidth=2)
    ax4.plot(t4_v, v4, 'm-', label='置信域', linewidth=2)
    ax4.plot(t5_v, v5, 'c-', label='组合优化', linewidth=2)
    ax4.set_xlabel('时间 (s)')
    ax4.set_ylabel('速度 (m/s)')
    ax4.set_title('速度对比')
    ax4.legend()
    ax4.grid(True)
    
    # 5. 位置误差对比
    ax5 = fig.add_subplot(2, 3, 5)
    pos_err1 = np.linalg.norm(X1[:, 0:3] - xdes_list[-1][0:3], axis=1)
    pos_err2 = np.linalg.norm(X2[:, 0:3] - xdes_list[-1][0:3], axis=1)
    pos_err3 = np.linalg.norm(X3[:, 0:3] - xdes_list[-1][0:3], axis=1)
    pos_err4 = np.linalg.norm(X4[:, 0:3] - xdes_list[-1][0:3], axis=1)
    pos_err5 = np.linalg.norm(X5[:, 0:3] - xdes_list[-1][0:3], axis=1)
    # 位置误差同样基于状态长度
    t1_p = np.arange(len(X1)) * dt
    t2_p = np.arange(len(X2)) * dt
    t3_p = np.arange(len(X3)) * dt
    t4_p = np.arange(len(X4)) * dt
    t5_p = np.arange(len(X5)) * dt
    ax5.plot(t1_p, pos_err1, 'b-', label='标准', linewidth=2)
    ax5.plot(t2_p, pos_err2, 'r-', label='时间优化', linewidth=2)
    ax5.plot(t3_p, pos_err3, 'g-', label='平滑性', linewidth=2)
    ax5.plot(t4_p, pos_err4, 'm-', label='置信域', linewidth=2)
    ax5.plot(t5_p, pos_err5, 'c-', label='组合优化', linewidth=2)
    ax5.set_xlabel('时间 (s)')
    ax5.set_ylabel('位置误差 (m)')
    ax5.set_title('位置误差对比')
    ax5.legend()
    ax5.grid(True)
    
    # 6. 性能指标对比表
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    metrics = [
        ['指标', '标准', '时间优化', '平滑性', '置信域', '组合优化'],
        ['总时间 (s)', f'{total_time1:.2f}', f'{total_time2:.2f}', f'{total_time3:.2f}', 
         f'{total_time4:.2f}', f'{total_time5:.2f}'],
        ['最终位置误差 (m)', f'{pos_err1[-1]:.4f}', f'{pos_err2[-1]:.4f}', 
         f'{pos_err3[-1]:.4f}', f'{pos_err4[-1]:.4f}', f'{pos_err5[-1]:.4f}'],
        ['平滑性指标', f'{np.mean(np.linalg.norm(du1, axis=1)):.4f}',
         f'{np.mean(np.linalg.norm(du2, axis=1)):.4f}',
         f'{smoothness3:.4f}', f'{np.mean(np.linalg.norm(du4, axis=1)):.4f}',
         f'{smoothness5:.4f}'],
        ['最大速度 (m/s)', f'{np.max(v1):.2f}', f'{np.max(v2):.2f}',
         f'{np.max(v3):.2f}', f'{np.max(v4):.2f}', f'{np.max(v5):.2f}'],
    ]
    
    table = ax6.table(cellText=metrics[1:], colLabels=metrics[0],
                     cellLoc='center', loc='center',
                     colWidths=[0.25, 0.15, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    ax6.set_title('性能指标对比', fontsize=12, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig('time_optimal_comparison.png', dpi=150, bbox_inches='tight')
    print("  图表已保存: time_optimal_comparison.png")
    plt.show()
    
    print("\n" + "=" * 60)
    print("对比完成！")
    print("=" * 60)
    print("\n总结：")
    print("1. 时间优化：让轨迹更快（最小化总时间）")
    print("2. 平滑性约束：让轨迹更平坦（惩罚控制变化率）")
    print("3. 置信域约束：让轨迹更可信（限制在参考轨迹附近）")
    print("4. 组合优化：同时考虑时间、平滑性和置信域")


if __name__ == "__main__":
    main()
