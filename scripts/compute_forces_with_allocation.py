#!/usr/bin/env python3
"""
独立计算每一时刻的force（在给定分配矩阵下）
不与DDP优化混在一起，用于验证force计算是否正确
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
try:
    import pinocchio as pin
    PINOCCHIO_AVAILABLE = True
except ImportError:
    PINOCCHIO_AVAILABLE = False
    print("警告: pinocchio未安装，无法进行world frame转换")

def compute_forces_with_allocation_matrix(allocation_matrix, thrusts_trajectory, states_trajectory=None, convert_to_world_frame=True):
    """
    在给定分配矩阵下，计算每一时刻的force和torque
    
    Parameters:
        allocation_matrix: (6, n_rotors) 分配矩阵
                          [Fx, Fy, Fz, Mx, My, Mz]^T = A @ [T1, T2, ..., Tn]^T
        thrusts_trajectory: (n_steps, n_rotors) 每一时刻各旋翼的推力
        states_trajectory: (n_steps, 13) 状态轨迹 [pos(3), quat(4), vel(3), omega(3)]
                          如果提供，用于将body frame的force转换到world frame
        convert_to_world_frame: bool, 是否转换到world frame（需要states_trajectory和pinocchio）
    
    Returns:
        forces_body: (n_steps, 3) body frame中的force [Fx, Fy, Fz]
        forces_world: (n_steps, 3) world frame中的force [Fx, Fy, Fz]（如果convert_to_world_frame=True）
        torques: (n_steps, 3) 每一时刻的torque [Mx, My, Mz]（在body frame中）
        wrenches: (n_steps, 6) 每一时刻的完整wrench [Fx, Fy, Fz, Mx, My, Mz]（body frame）
    """
    n_steps, n_rotors = thrusts_trajectory.shape
    assert allocation_matrix.shape == (6, n_rotors), f"分配矩阵形状错误: 期望(6, {n_rotors}), 得到{allocation_matrix.shape}"
    
    # 计算每一时刻的wrench（在body frame中）
    wrenches = np.zeros((n_steps, 6))
    for i in range(n_steps):
        wrenches[i] = allocation_matrix @ thrusts_trajectory[i]
    
    # 分离force和torque（body frame）
    forces_body = wrenches[:, 0:3]  # [Fx, Fy, Fz] in body frame
    torques = wrenches[:, 3:6]  # [Mx, My, Mz] in body frame
    
    # 转换到world frame（重要：考虑机器人姿态的旋转）
    if convert_to_world_frame and states_trajectory is not None and PINOCCHIO_AVAILABLE:
        forces_world = np.zeros_like(forces_body)
        for i in range(n_steps):
            # 从状态中提取四元数
            quat = states_trajectory[i, 3:7]  # [x, y, z, w]
            # 转换为旋转矩阵
            R = pin.Quaternion(quat[3], quat[0], quat[1], quat[2]).toRotationMatrix()
            # 转换force到world frame: F_world = R @ F_body
            forces_world[i] = R @ forces_body[i]
    else:
        forces_world = forces_body.copy()  # 如果没有状态轨迹或pinocchio，返回body frame的force
    
    return forces_body, forces_world, torques, wrenches


def visualize_forces_over_time(forces_body, forces_world, torques, times, allocation_matrix, thrusts_trajectory):
    """
    可视化每一时刻的force和torque
    
    Parameters:
        forces_body: (n_steps, 3) body frame中的force
        forces_world: (n_steps, 3) world frame中的force
        torques: (n_steps, 3) 每一时刻的torque
        times: (n_steps,) 时间序列
        allocation_matrix: 分配矩阵（用于显示信息）
        thrusts_trajectory: (n_steps, n_rotors) 推力轨迹
    """
    n_steps, n_rotors = thrusts_trajectory.shape
    
    # 创建图形
    fig = plt.figure(figsize=(18, 14))
    
    # 1. Force随时间变化（Body Frame）
    ax1 = plt.subplot(4, 2, 1)
    ax1.plot(times, forces_body[:, 0], 'r-', label='Fx_body', linewidth=2)
    ax1.plot(times, forces_body[:, 1], 'g-', label='Fy_body', linewidth=2)
    ax1.plot(times, forces_body[:, 2], 'b-', label='Fz_body', linewidth=2)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Force (N)')
    ax1.set_title('Force Components Over Time (Body Frame)')
    ax1.legend()
    ax1.grid(True)
    
    # 2. Force随时间变化（World Frame）
    ax2 = plt.subplot(4, 2, 2)
    ax2.plot(times, forces_world[:, 0], 'r--', label='Fx_world', linewidth=2)
    ax2.plot(times, forces_world[:, 1], 'g--', label='Fy_world', linewidth=2)
    ax2.plot(times, forces_world[:, 2], 'b--', label='Fz_world', linewidth=2)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Force (N)')
    ax2.set_title('Force Components Over Time (World Frame - 考虑姿态旋转)')
    ax2.legend()
    ax2.grid(True)
    
    # 3. Torque随时间变化
    ax3 = plt.subplot(4, 2, 3)
    ax3.plot(times, torques[:, 0], 'r--', label='Mx', linewidth=2)
    ax3.plot(times, torques[:, 1], 'g--', label='My', linewidth=2)
    ax3.plot(times, torques[:, 2], 'b--', label='Mz', linewidth=2)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Torque (N⋅m)')
    ax3.set_title('Torque Components Over Time (Body Frame)')
    ax3.legend()
    ax3.grid(True)
    
    # 4. Force magnitude对比
    ax4 = plt.subplot(4, 2, 4)
    force_body_magnitudes = np.linalg.norm(forces_body, axis=1)
    force_world_magnitudes = np.linalg.norm(forces_world, axis=1)
    ax4.plot(times, force_body_magnitudes, 'k-', label='|F_body|', linewidth=2)
    ax4.plot(times, force_world_magnitudes, 'k--', label='|F_world|', linewidth=2)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('|F| (N)')
    ax4.set_title('Force Magnitude Comparison')
    ax4.legend()
    ax4.grid(True)
    
    # 5. Torque magnitude
    ax5 = plt.subplot(4, 2, 5)
    torque_magnitudes = np.linalg.norm(torques, axis=1)
    ax5.plot(times, torque_magnitudes, 'k--', linewidth=2)
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('|M| (N⋅m)')
    ax5.set_title('Torque Magnitude Over Time')
    ax5.grid(True)
    
    # 6. 各旋翼推力随时间变化
    ax6 = plt.subplot(4, 2, 6)
    colors = ['r', 'g', 'b', 'm', 'c', 'y']
    for i in range(n_rotors):
        ax6.plot(times, thrusts_trajectory[:, i], 
                color=colors[i % len(colors)], 
                label=f'Rotor {i+1}', 
                linewidth=2)
    ax6.set_xlabel('Time (s)')
    ax6.set_ylabel('Thrust (N)')
    ax6.set_title('Individual Rotor Thrusts Over Time')
    ax6.legend()
    ax6.grid(True)
    
    # 7. 3D Force向量可视化（Body Frame）
    ax7 = plt.subplot(4, 2, 7, projection='3d')
    sample_step = max(1, n_steps // 50)
    for i in range(0, n_steps, sample_step):
        F = forces_body[i]
        ax7.quiver(0, 0, 0, F[0], F[1], F[2], 
                  color=plt.cm.viridis(i / n_steps), 
                  arrow_length_ratio=0.3, 
                  alpha=0.6,
                  linewidth=1)
    ax7.set_xlabel('Fx_body (N)')
    ax7.set_ylabel('Fy_body (N)')
    ax7.set_zlabel('Fz_body (N)')
    ax7.set_title('3D Force Vectors (Body Frame)')
    
    # 8. 3D Force向量可视化（World Frame）
    ax8 = plt.subplot(4, 2, 8, projection='3d')
    for i in range(0, n_steps, sample_step):
        F = forces_world[i]
        ax8.quiver(0, 0, 0, F[0], F[1], F[2], 
                  color=plt.cm.plasma(i / n_steps), 
                  arrow_length_ratio=0.3, 
                  alpha=0.6,
                  linewidth=1)
    ax8.set_xlabel('Fx_world (N)')
    ax8.set_ylabel('Fy_world (N)')
    ax8.set_zlabel('Fz_world (N)')
    ax8.set_title('3D Force Vectors (World Frame - 考虑姿态旋转)')
    
    plt.tight_layout()
    return fig


def print_force_statistics(forces_body, forces_world, torques, times, allocation_matrix, thrusts_trajectory):
    """
    打印force和torque的统计信息
    
    Parameters:
        forces_body: (n_steps, 3) body frame中的force
        forces_world: (n_steps, 3) world frame中的force
        torques: (n_steps, 3) 每一时刻的torque
        times: (n_steps,) 时间序列
        allocation_matrix: (6, n_rotors) 分配矩阵
        thrusts_trajectory: (n_steps, n_rotors) 推力轨迹
    """
    n_steps, n_rotors = thrusts_trajectory.shape
    
    print("=" * 70)
    print("Force和Torque统计信息（基于分配矩阵计算）")
    print("=" * 70)
    print()
    print(f"分配矩阵形状: {allocation_matrix.shape}")
    print(f"旋翼数量: {n_rotors}")
    print(f"时间步数: {n_steps}")
    print(f"总时长: {times[-1]:.4f} s")
    print()
    
    print("Force统计（Body Frame）:")
    print(f"  Fx_body: [{forces_body[:, 0].min():.4f}, {forces_body[:, 0].max():.4f}] N, mean: {forces_body[:, 0].mean():.4f} N")
    print(f"  Fy_body: [{forces_body[:, 1].min():.4f}, {forces_body[:, 1].max():.4f}] N, mean: {forces_body[:, 1].mean():.4f} N")
    print(f"  Fz_body: [{forces_body[:, 2].min():.4f}, {forces_body[:, 2].max():.4f}] N, mean: {forces_body[:, 2].mean():.4f} N")
    print(f"  |F_body|: [{np.linalg.norm(forces_body, axis=1).min():.4f}, {np.linalg.norm(forces_body, axis=1).max():.4f}] N, mean: {np.linalg.norm(forces_body, axis=1).mean():.4f} N")
    print()
    print("Force统计（World Frame - 考虑姿态旋转）:")
    print(f"  Fx_world: [{forces_world[:, 0].min():.4f}, {forces_world[:, 0].max():.4f}] N, mean: {forces_world[:, 0].mean():.4f} N")
    print(f"  Fy_world: [{forces_world[:, 1].min():.4f}, {forces_world[:, 1].max():.4f}] N, mean: {forces_world[:, 1].mean():.4f} N")
    print(f"  Fz_world: [{forces_world[:, 2].min():.4f}, {forces_world[:, 2].max():.4f}] N, mean: {forces_world[:, 2].mean():.4f} N")
    print(f"  |F_world|: [{np.linalg.norm(forces_world, axis=1).min():.4f}, {np.linalg.norm(forces_world, axis=1).max():.4f}] N, mean: {np.linalg.norm(forces_world, axis=1).mean():.4f} N")
    print()
    
    print("Torque统计:")
    print(f"  Mx: [{torques[:, 0].min():.4f}, {torques[:, 0].max():.4f}] N⋅m, mean: {torques[:, 0].mean():.4f} N⋅m")
    print(f"  My: [{torques[:, 1].min():.4f}, {torques[:, 1].max():.4f}] N⋅m, mean: {torques[:, 1].mean():.4f} N⋅m")
    print(f"  Mz: [{torques[:, 2].min():.4f}, {torques[:, 2].max():.4f}] N⋅m, mean: {torques[:, 2].mean():.4f} N⋅m")
    print(f"  |M|: [{np.linalg.norm(torques, axis=1).min():.4f}, {np.linalg.norm(torques, axis=1).max():.4f}] N⋅m, mean: {np.linalg.norm(torques, axis=1).mean():.4f} N⋅m")
    print()
    
    print("各旋翼推力统计:")
    for i in range(n_rotors):
        print(f"  Rotor {i+1}: [{thrusts_trajectory[:, i].min():.4f}, {thrusts_trajectory[:, i].max():.4f}] N, mean: {thrusts_trajectory[:, i].mean():.4f} N")
    print()
    
    print("每一时刻的Force和Torque（采样显示）:")
    print(f"{'Time(s)':<10} {'Fx_body':<12} {'Fy_body':<12} {'Fz_body':<12} {'Fx_world':<12} {'Fy_world':<12} {'Fz_world':<12} {'Mx':<12} {'My':<12} {'Mz':<12}")
    print("-" * 120)
    sample_step = max(1, n_steps // 20)  # 显示20个时刻
    for i in range(0, n_steps, sample_step):
        t = times[i]
        Fb = forces_body[i]
        Fw = forces_world[i]
        M = torques[i]
        print(f"{t:<10.4f} {Fb[0]:<12.4f} {Fb[1]:<12.4f} {Fb[2]:<12.4f} {Fw[0]:<12.4f} {Fw[1]:<12.4f} {Fw[2]:<12.4f} {M[0]:<12.4f} {M[1]:<12.4f} {M[2]:<12.4f}")
    print("=" * 70)


def main():
    """
    主函数：示例如何使用
    """
    print("独立计算每一时刻的Force（基于分配矩阵）")
    print("=" * 70)
    print()
    
    # 定义分配矩阵（四旋翼示例）
    d = 0.2  # 旋翼到质心距离
    k_torque = 0.1  # 反扭矩系数
    allocation_matrix = np.array([
        [0, 0, 0, 0],           # Fx
        [0, 0, 0, 0],           # Fy
        [-1, -1, -1, -1],       # Fz
        [0, d, 0, -d],          # Mx
        [d, 0, -d, 0],          # My
        [k_torque, -k_torque, k_torque, -k_torque]  # Mz
    ])
    
    print("分配矩阵:")
    print(allocation_matrix)
    print()
    
    # 生成示例推力轨迹（可以是从DDP优化得到的，或者手动定义的）
    n_steps = 360
    dt = 0.005
    times = np.arange(n_steps) * dt
    n_rotors = allocation_matrix.shape[1]
    
    # 示例：生成一个简单的推力轨迹
    # 实际使用时，可以从DDP优化结果中读取
    thrusts_trajectory = np.zeros((n_steps, n_rotors))
    for i in range(n_steps):
        # 示例：正弦波推力
        t = times[i]
        base_thrust = 10.0  # 基础推力
        amplitude = 5.0     # 振幅
        for j in range(n_rotors):
            thrusts_trajectory[i, j] = base_thrust + amplitude * np.sin(2 * np.pi * t / 2.0 + j * np.pi / 2)
    
    # 计算force和torque
    # 注意：示例中没有状态轨迹，所以forces_world = forces_body
    # 在实际DDP优化中，姿态和force是耦合的：
    #   - Body frame的force通过分配矩阵计算
    #   - 通过旋转矩阵R转换到world frame: F_world = R @ F_body
    #   - World frame的force影响动力学（加速度）
    #   - 姿态变化又会影响旋转矩阵R
    # 在DDP的ODE中（SE3DynamicsODEWithThrustAllocation.evaluate），
    # 这个转换已经自动完成：dv_dt = R @ f / mass + gravity
    # 
    # 这里为了演示，可以生成一个简单的状态轨迹（示例姿态）
    # 或者从DDP优化结果中读取真实的状态轨迹
    generate_example_states = True  # 这里默认开启，便于直接看到world frame里的Fx/Fy
    
    if generate_example_states:
        # 生成示例状态轨迹（用于演示旋转矩阵转换）
        # 实际使用时，应该从DDP优化结果中读取
        if not PINOCCHIO_AVAILABLE:
            print("警告: pinocchio未安装，无法生成示例状态轨迹")
            generate_example_states = False
        else:
            states_trajectory = np.zeros((n_steps, 13))
            for i in range(n_steps):
                # 示例：roll/pitch变化（关键）
                # 仅绕z轴旋转不会改变[0,0,Fz]方向，因此看不到Fx/Fy
                roll = 0.35 * np.sin(2 * np.pi * times[i] / 2.0)
                pitch = 0.30 * np.cos(2 * np.pi * times[i] / 2.4)
                rot_vec = np.array([roll, pitch, 0.0])
                quat = pin.Quaternion(pin.exp3(rot_vec))
                states_trajectory[i, 0:3] = [0, 0, 0]  # 位置
                states_trajectory[i, 3:7] = [quat.x, quat.y, quat.z, quat.w]  # 四元数
                states_trajectory[i, 7:10] = [0, 0, 0]  # 速度
                states_trajectory[i, 10:13] = [0, 0, 0]  # 角速度
        forces_body, forces_world, torques, wrenches = compute_forces_with_allocation_matrix(
            allocation_matrix, thrusts_trajectory,
            states_trajectory=states_trajectory,
            convert_to_world_frame=True  # 使用状态轨迹进行转换
        )
        print("\n注意：使用了示例状态轨迹进行旋转矩阵转换演示")
        print("     在实际DDP优化中，姿态和force是耦合计算的")
    else:
        forces_body, forces_world, torques, wrenches = compute_forces_with_allocation_matrix(
            allocation_matrix, thrusts_trajectory,
            states_trajectory=None,  # 示例中没有状态轨迹
            convert_to_world_frame=False  # 没有状态轨迹时，不转换
        )
        print("\n注意：没有提供状态轨迹，所以forces_world = forces_body")
        print("     在实际DDP优化中，姿态和force是耦合的，转换在ODE中自动完成")
    
    # 打印统计信息
    print_force_statistics(forces_body, forces_world, torques, times, allocation_matrix, thrusts_trajectory)
    
    # 可视化
    fig = visualize_forces_over_time(forces_body, forces_world, torques, times, allocation_matrix, thrusts_trajectory)
    plt.savefig('forces_with_allocation.png', dpi=150, bbox_inches='tight')
    print("\n图形已保存到: forces_with_allocation.png")
    plt.show()


if __name__ == "__main__":
    main()
