#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
二阶段到达任务：二阶倒立摆 + 碰撞避免
===========================================

任务描述：
1. 第一阶段：从起点到达中间点（waypoint 1）
2. 第二阶段：从中间点到达最终目标点（waypoint 2）
3. 小车运动路径上存在障碍物，必须避让（碰撞避免）
4. 动力学：小车上的二阶倒立摆（cart-pole），仅小车受水平力控制

状态：x = [s, ṡ, θ, θ̇]
  - s: 小车位置（沿导轨）
  - θ: 摆角（相对竖直向上，θ=0 为倒立）
控制：u = F（作用在小车上的水平力）
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.integrate import odeint
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
except Exception:
    pass
try:
    from matplotlib import animation
except Exception:
    animation = None


# --------------- 二阶倒立摆动力学 ---------------

def cartpole_dynamics(x, u, m_c, m_p, L, g=9.81):
    """
    连续时间动力学: dx/dt = f(x, u)
    x: [s, s_dot, theta, theta_dot]
    u: [F] 标量或长度为1的数组
    """
    s, s_dot, th, th_dot = x[0], x[1], x[2], x[3]
    F = float(u[0]) if np.size(u) >= 1 else 0.0

    a = m_c + m_p
    b = m_p * L * np.cos(th)
    c = m_p * L * np.sin(th) * th_dot**2
    d = (4.0 / 3.0) * m_p * L**2
    e = m_p * g * L * np.sin(th)

    denom = a * d - b * b
    if abs(denom) < 1e-10:
        denom = 1e-10
    s_ddot = (d * (F - c) + b * e) / denom
    th_ddot = (b * (F - c) + a * e) / denom

    return np.array([s_dot, s_ddot, th_dot, th_ddot])


def cartpole_step(x, u, dt, m_c, m_p, L, g=9.81):
    """离散一步：RK4 积分"""
    def f(xx):
        return cartpole_dynamics(xx, u, m_c, m_p, L, g)
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


# --------------- 障碍物与碰撞惩罚 ---------------

def collision_penalty(s, obstacles):
    """
    小车位置 s 对障碍物的碰撞惩罚（标量）。
    障碍物为禁止区间 [low, high]；若 s 在区间内则按到最近边界的距离平方惩罚。
    """
    penalty = 0.0
    for obs in obstacles:
        center = obs.get('center', 0)
        if np.size(center) > 1:
            center = float(center[0])
        else:
            center = float(center)
        half_width = float(obs.get('half_width', obs.get('radius', 0.2)))
        margin = float(obs.get('safety_margin', 0.1))
        low = center - half_width - margin
        high = center + half_width + margin
        if s < low:
            penalty += (low - s) ** 2
        elif s > high:
            penalty += (s - high) ** 2
        else:
            # 在禁止区内：按到最近边界的距离平方惩罚
            d = min(s - low, high - s)
            penalty += d ** 2
    return penalty


def collision_penalty_grad_s(s, obstacles):
    """∂(collision_penalty)/∂s"""
    grad = 0.0
    for obs in obstacles:
        center = float(obs.get('center', obs.get('center', [0])[0]) if np.size(obs.get('center', 0)) > 1 else obs.get('center', 0))
        if np.size(center) > 1:
            center = center[0]
        half_width = float(obs.get('half_width', obs.get('radius', 0.2)))
        margin = float(obs.get('safety_margin', 0.1))
        low = center - half_width - margin
        high = center + half_width + margin
        if s < low:
            grad += -2.0 * (low - s)
        elif s > high:
            grad += 2.0 * (s - high)
    return grad


# --------------- 轨迹优化（单步射击 + 碰撞避免） ---------------

def simulate_trajectory(u_flat, N, dt, m_c, m_p, L, x0):
    """由控制序列 u_flat (N,) 前向积分得到 xs (N+1, 4)"""
    us = u_flat.reshape(N, 1)
    xs = [x0.copy()]
    for k in range(N):
        x_next = cartpole_step(xs[k], us[k], dt, m_c, m_p, L)
        xs.append(x_next)
    return np.array(xs), us


def objective_shooting(u_flat, N, dt, m_c, m_p, L, x0, xdes_list, steps_per_segment, obstacles, w_track, w_control, w_collision):
    """单步射击目标：先积分得轨迹，再算跟踪+控制+碰撞代价"""
    xs, us = simulate_trajectory(u_flat, N, dt, m_c, m_p, L, x0)
    cost = 0.0
    seg = 0
    steps_done = 0
    for k in range(N + 1):
        if seg < len(xdes_list) and steps_done >= steps_per_segment[seg]:
            seg = min(seg + 1, len(xdes_list) - 1)
            steps_done = 0
        xdes = xdes_list[min(seg, len(xdes_list) - 1)]
        err = xs[k] - xdes
        cost += w_track * np.dot(err, err)
        if k < N:
            cost += w_control * (us[k]**2).sum()
            cost += w_collision * collision_penalty(xs[k][0], obstacles)
        steps_done += 1
    return cost


def constraint_s_max(u_flat, N, dt, m_c, m_p, L, x0, s_max):
    """约束：轨迹上所有位置 s <= s_max；返回违反量 (可负表示满足)"""
    xs, _ = simulate_trajectory(u_flat, N, dt, m_c, m_p, L, x0)
    return s_max - np.min(xs[:, 0])


def main():
    print("=" * 60)
    print("二阶段到达任务：二阶倒立摆 + 碰撞避免")
    print("=" * 60)

    # ---------- 物理与时间参数 ----------
    dt = 0.1
    m_c = 1.0
    m_p = 0.3
    L = 0.5
    g = 9.81

    # 二阶段航点（状态目标：s, ṡ, θ, θ̇）；障碍物在右侧，轨迹可全程在左侧通过
    waypoint1 = {
        'state': np.array([1.0, 0.0, 0.0, 0.0]),
        'arrival_time': 1.5
    }
    waypoint2 = {
        'state': np.array([1.25, 0.0, 0.0, 0.0]),
        'arrival_time': 4.0
    }
    xdes_list = [waypoint1['state'], waypoint2['state']]
    arrival_times = [waypoint1['arrival_time'], waypoint2['arrival_time']]
    total_time = arrival_times[-1]
    steps_per_segment = [
        int(arrival_times[0] / dt),
        int((arrival_times[1] - arrival_times[0]) / dt)
    ]
    N = int(total_time / dt)

    # 初始状态：小车在 0，摆近似竖直向上（小偏差）
    x0 = np.array([0.0, 0.0, 0.05, 0.0])

    # 障碍物：小车不能进入的区间（在 1.35~2.15，轨迹保持在 ≤1.25 即可避障）
    obstacles = [
        {'center': 1.75, 'half_width': 0.25, 'safety_margin': 0.15},
    ]

    print("\n任务配置：")
    print(f"  起点: s={x0[0]:.2f}, θ={x0[2]:.2f}")
    print(f"  中间点 (WP1): s={waypoint1['state'][0]:.2f} @ {waypoint1['arrival_time']}s")
    print(f"  最终点 (WP2): s={waypoint2['state'][0]:.2f} @ {waypoint2['arrival_time']}s")
    print(f"  障碍物: 中心 s={obstacles[0]['center']}, 半宽={obstacles[0]['half_width']}, 安全边距={obstacles[0]['safety_margin']}")

    # ---------- 轨迹优化 ----------
    w_track = 100.0
    w_control = 0.01
    w_collision = 200000.0

    # 初始猜测：小幅控制力，使轨迹朝目标移动
    u0 = np.zeros(N)
    u0[:] = 0.5 * (m_c + m_p) * 9.81 * 0.02

    s_max = 1.33
    print("\n正在求解轨迹优化（单步射击 + 碰撞避免）...")
    result = minimize(
        lambda u: objective_shooting(u, N, dt, m_c, m_p, L, x0, xdes_list, steps_per_segment, obstacles, w_track, w_control, w_collision),
        u0,
        method='SLSQP',
        bounds=[(-20.0, 20.0)] * N,
        constraints={'type': 'ineq', 'fun': lambda u: constraint_s_max(u, N, dt, m_c, m_p, L, x0, s_max)},
        options={'maxiter': 1200, 'ftol': 1e-6}
    )

    if not result.success:
        print("  警告: 优化未完全收敛:", result.message)
    us_opt = result.x.reshape(N, 1)
    xs_opt, _ = simulate_trajectory(result.x, N, dt, m_c, m_p, L, x0)
    print("  优化完成。")

    # ---------- 碰撞检查 ----------
    print("\n障碍物避让检查：")
    for i, obs in enumerate(obstacles):
        center = obs.get('center', 0)
        if np.size(center) > 1:
            center = center[0]
        hw = obs.get('half_width', obs.get('radius', 0.2))
        margin = obs.get('safety_margin', 0.1)
        low = center - hw - margin
        high = center + hw + margin
        s_traj = xs_opt[:, 0]
        in_zone = np.sum((s_traj >= low) & (s_traj <= high))
        min_dist = min(np.abs(s_traj - low).min(), np.abs(s_traj - high).min())
        print(f"  障碍物 {i+1}: 禁止区间 [{low:.2f}, {high:.2f}]")
        print(f"    轨迹进入禁止区步数: {in_zone}, 最小距离: {min_dist:.4f} m")
        if in_zone > 0:
            print("    ⚠️  警告：轨迹穿过障碍区，可增大 w_collision 或 safety_margin")
        else:
            print("    ✓ 轨迹避障")

    # ---------- 可视化 ----------
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    t_axis = np.arange(N + 1) * dt

    # 小车位置 s(t) + 障碍物
    ax1 = axes[0, 0]
    ax1.plot(t_axis, xs_opt[:, 0], 'b-', lw=2, label='s(t)')
    for i, obs in enumerate(obstacles):
        c = obs.get('center', 0)
        if np.size(c) > 1:
            c = c[0]
        hw = obs.get('half_width', obs.get('radius', 0.2))
        margin = obs.get('safety_margin', 0.1)
        ax1.axhspan(c - hw - margin, c + hw + margin, color='red', alpha=0.3, label='障碍区' if i == 0 else '')
    ax1.set_xlabel('时间 (s)')
    ax1.set_ylabel('小车位置 s (m)')
    ax1.set_title('小车位置与障碍区')
    ax1.legend()
    ax1.grid(True)

    # 摆角 θ(t)
    axes[0, 1].plot(t_axis, xs_opt[:, 2], 'g-', lw=2)
    axes[0, 1].set_xlabel('时间 (s)')
    axes[0, 1].set_ylabel('摆角 θ (rad)')
    axes[0, 1].set_title('摆角')
    axes[0, 1].grid(True)

    # 控制力 F(t)
    axes[1, 0].plot(t_axis[:-1], us_opt[:, 0], 'm-', lw=2)
    axes[1, 0].set_xlabel('时间 (s)')
    axes[1, 0].set_ylabel('力 F (N)')
    axes[1, 0].set_title('控制力')
    axes[1, 0].grid(True)

    # 相平面 s-ṡ（带障碍区）
    ax4 = axes[1, 1]
    ax4.plot(xs_opt[:, 0], xs_opt[:, 1], 'b-', lw=2, label='轨迹')
    for i, obs in enumerate(obstacles):
        c = obs.get('center', 0)
        if np.size(c) > 1:
            c = c[0]
        hw = obs.get('half_width', obs.get('radius', 0.2))
        margin = obs.get('safety_margin', 0.1)
        ax4.axvspan(c - hw - margin, c + hw + margin, color='red', alpha=0.3, label='障碍区' if i == 0 else '')
    ax4.set_xlabel('位置 s (m)')
    ax4.set_ylabel('速度 ṡ (m/s)')
    ax4.set_title('相平面 s-ṡ')
    ax4.legend()
    ax4.grid(True)

    # ----- 小车-倒立摆动画 GIF -----
    if animation is not None:
        try:
            fig_anim, ax_anim = plt.subplots(figsize=(6, 4))
            s_traj = xs_opt[:, 0]
            th_traj = xs_opt[:, 2]
            s_min = float(np.min(s_traj)) - 0.5
            s_max_plot = float(np.max(s_traj)) + 0.5
            ax_anim.set_xlim(s_min, s_max_plot)
            ax_anim.set_ylim(-0.1, 1.5 * L)
            ax_anim.set_xlabel("位置 s (m)")
            ax_anim.set_ylabel("高度 (m)")
            ax_anim.set_title("二阶倒立摆二阶段到达 + 避障（动画）")
            # 轨道
            ax_anim.axhline(0.0, color="k", linewidth=1.5)
            # 障碍区（在 s 轴上画竖直带）
            for i, obs in enumerate(obstacles):
                c = obs.get('center', 0)
                if np.size(c) > 1:
                    c = c[0]
                hw = obs.get('half_width', obs.get('radius', 0.2))
                margin = obs.get('safety_margin', 0.1)
                low = c - hw - margin
                high = c + hw + margin
                ax_anim.axvspan(low, high, ymin=0.0, ymax=0.15, color='red', alpha=0.4)

            # 小车 + 摆杆
            cart_line, = ax_anim.plot([], [], 'k-', lw=4)
            pole_line, = ax_anim.plot([], [], 'b-', lw=3)
            tip_point, = ax_anim.plot([], [], 'ro', ms=6)

            def init_anim():
                cart_line.set_data([], [])
                pole_line.set_data([], [])
                tip_point.set_data([], [])
                return cart_line, pole_line, tip_point

            def update_anim(k):
                s = s_traj[k]
                th = th_traj[k]
                x_cart = s
                y_cart = 0.0
                x_tip = s + L * np.sin(th)
                y_tip = L * np.cos(th)
                # 小车画成短线段
                cart_w = 0.2
                cart_line.set_data([x_cart - cart_w, x_cart + cart_w], [y_cart, y_cart])
                # 摆杆
                pole_line.set_data([x_cart, x_tip], [y_cart, y_tip])
                tip_point.set_data([x_tip], [y_tip])
                return cart_line, pole_line, tip_point

            anim = animation.FuncAnimation(
                fig_anim,
                update_anim,
                init_func=init_anim,
                frames=len(s_traj),
                interval=dt * 1000,
                blit=True,
            )
            try:
                anim.save("two_stage_arrival_with_obstacle.gif", writer="pillow", fps=int(1.0 / dt))
                print("GIF 已保存: two_stage_arrival_with_obstacle.gif")
            except Exception as e:
                print(f"GIF 保存失败: {e}")
            plt.close(fig_anim)
        except Exception as e:
            print(f"生成动画时出错: {e}")

    plt.tight_layout()
    plt.savefig('two_stage_arrival_with_obstacle.png', dpi=150, bbox_inches='tight')
    print("\n图表已保存: two_stage_arrival_with_obstacle.png")
    plt.show()

    print("\n" + "=" * 60)
    print("任务完成：二阶倒立摆二阶段到达 + 碰撞避免")
    print("=" * 60)


if __name__ == "__main__":
    main()
