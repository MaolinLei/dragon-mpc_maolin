#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SE3 分层规划与跟踪示例：
1. 全局层：使用 SE3 DDP 生成一条理想参考轨迹（使用全向力动力学）
2. 局部层：使用欠驱动无人机动力学（body-z only）+ QP 推力分配进行跟踪仿真

这个脚本演示了如何将 DDP 规划出的全局轨迹，应用到受限的物理模型上。
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pinocchio as pin
from scipy.optimize import minimize
try:
    import osqp
    import scipy.sparse as sp
    HAS_OSQP = True
except Exception:
    osqp = None
    sp = None
    HAS_OSQP = False

# 可选：自定义 ADMM SOCP 求解器（替代 cvxpy，用于 tracking + 避障）
import sys as _sys
if '/home/mlei/scop_solver' not in _sys.path:
    _sys.path.insert(0, '/home/mlei/scop_solver')
try:
    from socp import admm_socp as _admm_socp
    HAS_CUSTOM_SOCP = True
except ImportError:
    _admm_socp = None
    HAS_CUSTOM_SOCP = False
cp = None  # cvxpy 不再用于 tracking，已被自定义 SOCP 替代

# 导入现有的 SE3MPC 类和工具
try:
    from se3_mpc_ddp import SE3MPC, SE3DynamicsODE
    from thrust_qp_layer import build_example_allocation_matrix
except ImportError:
    print("Error: Could not import SE3MPC or thrust_qp_layer.")
    print("Please ensure se3_mpc_ddp.py and thrust_qp_layer.py are in the python path.")
    exit(1)


class QPConstraintManager:
    """
    QP约束管理器：可扩展的约束接口
    支持添加各种约束（推力上下界、碰撞约束等）
    """
    def __init__(self, n_vars=4):
        """
        n_vars: 优化变量数量（通常是推力数量，如4个旋翼）
        """
        self.n_vars = n_vars
        # 基础约束：推力上下界
        self.lb = None  # 下界
        self.ub = None  # 上界
        
        # 线性等式约束：C_eq @ x = d_eq
        self.C_eq_list = []  # 等式约束矩阵列表
        self.d_eq_list = []  # 等式约束向量列表
        
        # 线性不等式约束：C_ineq @ x <= d_ineq
        self.C_ineq_list = []  # 不等式约束矩阵列表
        self.d_ineq_list = []  # 不等式约束向量列表
        
        # 碰撞约束（未来扩展）
        self.collision_constraints = []
    
    def set_bounds(self, lb, ub):
        """设置基础边界约束：lb <= x <= ub"""
        self.lb = np.asarray(lb).flatten()
        self.ub = np.asarray(ub).flatten()
        assert len(self.lb) == self.n_vars and len(self.ub) == self.n_vars
    
    def add_equality_constraint(self, C_eq, d_eq):
        """
        添加线性等式约束：C_eq @ x = d_eq
        
        Args:
            C_eq: (m, n_vars) 约束矩阵
            d_eq: (m,) 约束向量
        """
        C_eq = np.asarray(C_eq)
        d_eq = np.asarray(d_eq).flatten()
        assert C_eq.shape[1] == self.n_vars, f"C_eq shape mismatch: {C_eq.shape[1]} != {self.n_vars}"
        assert C_eq.shape[0] == len(d_eq), f"Dimension mismatch: {C_eq.shape[0]} != {len(d_eq)}"
        self.C_eq_list.append(C_eq)
        self.d_eq_list.append(d_eq)
    
    def add_inequality_constraint(self, C_ineq, d_ineq):
        """
        添加线性不等式约束：C_ineq @ x <= d_ineq
        
        Args:
            C_ineq: (m, n_vars) 约束矩阵
            d_ineq: (m,) 约束向量
        """
        C_ineq = np.asarray(C_ineq)
        d_ineq = np.asarray(d_ineq).flatten()
        assert C_ineq.shape[1] == self.n_vars, f"C_ineq shape mismatch: {C_ineq.shape[1]} != {self.n_vars}"
        assert C_ineq.shape[0] == len(d_ineq), f"Dimension mismatch: {C_ineq.shape[0]} != {len(d_ineq)}"
        self.C_ineq_list.append(C_ineq)
        self.d_ineq_list.append(d_ineq)
    
    def add_collision_constraint(self, position, obstacle_center, obstacle_radius, safety_margin=0.1):
        """
        添加碰撞约束（未来扩展）
        
        Args:
            position: (3,) 当前位置
            obstacle_center: (3,) 障碍物中心
            obstacle_radius: 障碍物半径
            safety_margin: 安全边距
        
        注意：这是一个占位函数，实际实现需要将位置约束转换为推力约束
        """
        # TODO: 实现碰撞约束到推力约束的转换
        # 这需要知道当前位置、速度，以及推力如何影响位置变化
        self.collision_constraints.append({
            'position': position,
            'obstacle_center': obstacle_center,
            'obstacle_radius': obstacle_radius,
            'safety_margin': safety_margin,
        })
        # 暂时不实现，返回警告
        print(f"  [Warning] Collision constraint not yet implemented, skipping")
    
    def build_constraint_matrices(self):
        """
        构建完整的约束矩阵（用于OSQP等求解器）
        
        Returns:
            A_con: (n_con, n_vars) 完整约束矩阵
            l_con: (n_con,) 下界
            u_con: (n_con,) 上界
        """
        constraints = []
        
        # 1. 基础边界约束：lb <= x <= ub
        if self.lb is not None and self.ub is not None:
            A_bounds = sp.eye(self.n_vars, format="csc")
            constraints.append((A_bounds, self.lb, self.ub))
        
        # 2. 等式约束：C_eq @ x = d_eq
        for C_eq, d_eq in zip(self.C_eq_list, self.d_eq_list):
            constraints.append((sp.csc_matrix(C_eq), d_eq, d_eq))
        
        # 3. 不等式约束：C_ineq @ x <= d_ineq
        # 转换为：-inf <= C_ineq @ x <= d_ineq
        for C_ineq, d_ineq in zip(self.C_ineq_list, self.d_ineq_list):
            constraints.append((sp.csc_matrix(C_ineq), -np.inf * np.ones(len(d_ineq)), d_ineq))
        
        # 合并所有约束
        if len(constraints) == 0:
            return None, None, None
        
        A_list = [A for A, _, _ in constraints]
        l_list = [l for _, l, _ in constraints]
        u_list = [u for _, _, u in constraints]
        
        # 合并约束矩阵
        if len(A_list) == 1:
            A_con = A_list[0]
        else:
            A_con = sp.vstack(A_list, format="csc")
        l_con = np.concatenate(l_list)
        u_con = np.concatenate(u_list)
        
        return A_con, l_con, u_con
    
    def clear(self):
        """清空所有约束（保留边界约束）"""
        self.C_eq_list = []
        self.d_eq_list = []
        self.C_ineq_list = []
        self.d_ineq_list = []
        self.collision_constraints = []


class QuadrotorTracker:
    """
    四旋翼跟踪控制器 + 仿真器
    使用欠驱动动力学（只能在 body-z 方向产生推力）
    """
    def __init__(self, mass, inertia, allocation_matrix, dt=0.01, obstacles=None):
        self.mass = mass
        self.inertia = inertia
        self.inertia_inv = np.linalg.inv(inertia)
        self.A = allocation_matrix
        self.dt = dt
        self.g = np.array([0, 0, -9.81])
        self.obstacles = obstacles if obstacles is not None else []
        # 碰撞避免增益稍微降低，减小末端“乱晃”和过猛侧向修正
        self.collision_avoidance_gain = 2.0  # 碰撞避免增益（越大越远离障碍物）
        self.collision_lookahead_steps = 3  # 前瞻步数（预测未来几步的位置）
        
        # 控制参数 (PD gains)
        # 加大位置增益，让它追得更紧，特别是终端精度
        self.Kp_pos = 12.0 * np.eye(3)  # 从7.0提高到12.0，增强终端位置跟踪
        self.Kv_pos = 8.0 * np.eye(3)    # 从5.0提高到8.0，增强速度阻尼
        # 姿态控制增益（力矩单位）
        # 采用 tilt+yaw 分离，优先滚俯以生成水平世界力
        self.kp_tilt = 20.0  # 增加倾斜控制增益以提高稳定性
        self.kv_tilt = 5.0   # 增加倾斜阻尼
        self.kp_yaw = 2.0    # 增加偏航控制增益
        self.kv_yaw = 1.0
        self.kv_yaw_rate = 2.0
        self.ff_force_gain = 0.0
        
        # 推力约束
        self.thrust_min = 0.5
        self.thrust_max = 60.0
        self.T_prev = np.ones(4) * (mass * 9.81 / 4)
        self.max_total_thrust = 80.0
        self.min_total_thrust = 4.0 * self.thrust_min
        self.max_tilt_rad = np.deg2rad(35.0)
        self.max_acc_mag = 15.0
        self.tau_limit = np.array([4.0, 4.0, 0.6])

        # ADMM 参数（每一拍内做若干次交替修正）
        self.admm_rho = 10.0
        self.admm_iters = 5
        self.w_force_world = 3.0
        self.w_torque_vec = np.array([120.0, 120.0, 15.0])
        self.w_thrust_smooth = 1.0
        # 低层求解器：True=直接QP，False=ADMM，还可以使用短距离DDP
        self.use_direct_qp = True
        self.use_short_horizon_ddp = False  # 是否使用短距离DDP（MPC）
        self.short_ddp_horizon = 8  # 短距离DDP的horizon（步数）
        # 自定义 ADMM SOCP 求解器设置（替代 cvxpy）
        self.use_socp_tracking = HAS_CUSTOM_SOCP
        self.qp_backend = "socp_admm" if self.use_socp_tracking else "slsqp"
        # 略微减小 rho 和 max_iter，放松 tol & slack 权重，让求解更平滑、更不敏感
        self.socp_rho = 3.0             # ADMM 惩罚参数（原来 10.0，过大会使问题刚性、末端易抖）
        self.socp_max_iter = 300        # ADMM 最大迭代次数（原来 500）
        self.socp_tol = 3e-4            # 收敛容差（原来 1e-4，略放松以提高稳定性）
        self.socp_slack_weight = 3e3    # 碰撞 slack 惩罚权重（原来 1e4，减小避免数值极端）
        self.socp_collision_buffer = 0.00   # 碰撞额外安全缓冲（进一步减少以允许更接近障碍物）
        self.socp_activation_scale = 1.5    # 碰撞约束激活比例（减少以更早激活但更温和）
        self._socp_success_logged = False
        self._socp_collision_seen = False
        self._socp_fail_log_count = 0
        self._slsqp_fail_log_count = 0
        self.qp_max_iters = 80
        self.qp_ftol = 1e-9
        self.qp_reg = 1e-8
        
        # 短距离DDP MPC（延迟初始化，避免在__init__时创建）
        self.short_ddp_mpc = None
        # 短距离DDP内部ADMM参数
        self.short_ddp_admm_iters = 2  # 短距离DDP内部ADMM迭代次数（减少以提高速度）
        self.short_ddp_admm_rho = 20.0  # 短距离DDP内部ADMM惩罚参数
        # 短距离DDP最小能量正则权重（L2控制能量代理）
        self.short_ddp_energy_reg_weight = 5e-4

    def step(self, x_curr, x_ref, x_ref_next, u_ref_ff, X_ref_global=None, k_global=None, T_external=None):
        """
        执行一步跟踪控制 + 动力学仿真
        
        Args:
            x_curr: 当前状态
            x_ref: 当前参考状态
            x_ref_next: 下一步参考状态
            u_ref_ff: 参考wrench
            X_ref_global: 全局参考轨迹（可选，用于短距离DDP）
            k_global: 当前全局时间步（可选，用于短距离DDP）
            T_external: 外部推力（可选，如果提供则直接使用它进行积分，而不是内部计算）
        """
        if not np.all(np.isfinite(x_curr)):
            x_curr = np.nan_to_num(x_curr, nan=0.0, posinf=1e3, neginf=-1e3)

        p = x_curr[0:3]
        q = x_curr[3:7]
        v = x_curr[7:10]
        w = x_curr[10:13]
        
        p_ref = x_ref[0:3]
        v_ref = x_ref[7:10]
        q_ref = x_ref[3:7]
        w_ref = x_ref[10:13]
        
        # 1) 位置环：先给 world 期望力，再投影到欠驱动可实现集合
        # 预瞄位置参考：当前点与下一点加权，减少"只看当前步"的短视性
        p_ref_next = x_ref_next[0:3]
        v_ref_next = x_ref_next[7:10]
        p_ref_blend = 0.3 * p_ref + 0.7 * p_ref_next
        v_ref_blend = 0.3 * v_ref + 0.7 * v_ref_next
        
        # ========== 碰撞避免：如果参考轨迹附近有障碍物，临时调整目标位置 ==========
        if len(self.obstacles) > 0:
            p_ref_blend_original = p_ref_blend.copy()
            
            # 不仅检查当前目标位置，还检查未来几步的预测位置
            for lookahead in range(self.collision_lookahead_steps + 1):
                # 预测未来位置（基于当前速度和参考速度）
                if lookahead == 0:
                    p_check = p_ref_blend
                else:
                    # 预测未来位置：p + v * dt * lookahead
                    p_check = p_ref_blend + v_ref_blend * self.dt * lookahead
                
                for obs in self.obstacles:
                    center = np.array(obs['center'])
                    radius = obs['radius']
                    safety_margin = obs.get('safety_margin', 0.0)
                    total_radius = radius + safety_margin
                    
                    # 计算到障碍物中心的距离
                    dist_to_center = np.linalg.norm(p_check - center)
                    
                    # 如果距离小于安全半径，需要推开
                    if dist_to_center < total_radius:
                        # 计算推开方向（从障碍物中心指向当前位置）
                        if dist_to_center < 1e-6:
                            # 如果几乎在中心，选择一个安全方向（向上或远离）
                            if p[2] < center[2]:
                                push_dir = np.array([0.0, 0.0, 1.0])  # 向上
                            else:
                                push_dir = np.array([1.0, 0.0, 0.0])  # 水平方向
                        else:
                            push_dir = (p_check - center) / dist_to_center
                        
                        # 计算需要推开的距离（考虑前瞻权重：越远的预测，权重越小）
                        penetration = total_radius - dist_to_center
                        lookahead_weight = 1.0 / (1.0 + 0.5 * lookahead)  # 前瞻权重衰减
                        push_distance = self.collision_avoidance_gain * penetration * lookahead_weight
                        
                        # 调整目标位置，让它远离障碍物
                        if lookahead == 0:
                            p_ref_blend = p_ref_blend + push_dir * push_distance
                        else:
                            # 对于前瞻位置，也调整当前目标（但权重更小）
                            p_ref_blend = p_ref_blend + push_dir * push_distance * 0.5
                        
                        # 限制调整幅度，避免过度偏离参考轨迹
                        max_deviation = 0.5  # 最多偏离 50cm（增加以应对更严重的碰撞）
                        deviation = np.linalg.norm(p_ref_blend - p_ref_blend_original)
                        if deviation > max_deviation:
                            p_ref_blend = p_ref_blend_original + (p_ref_blend - p_ref_blend_original) * (max_deviation / deviation)
                        
                        # 如果已经调整，可以提前退出（避免过度调整）
                        if lookahead == 0 and deviation > 0.1:
                            break
        acc_des = self.Kp_pos @ (p_ref_blend - p) + self.Kv_pos @ (v_ref_blend - v) - self.g
        acc_norm = np.linalg.norm(acc_des)
        if np.isfinite(acc_norm) and acc_norm > self.max_acc_mag:
            acc_des *= self.max_acc_mag / max(acc_norm, 1e-9)
        F_des_world = self.mass * acc_des + self.ff_force_gain * u_ref_ff[0:3]
        # 欠驱动可行化：限制总推力与最大倾角，避免给出不可实现的 world 力
        F_des_world[2] = np.clip(F_des_world[2], self.min_total_thrust, self.max_total_thrust)
        fxy_norm = np.linalg.norm(F_des_world[:2])
        fxy_limit = np.tan(self.max_tilt_rad) * max(F_des_world[2], 1e-6)
        if fxy_norm > fxy_limit and fxy_norm > 1e-9:
            F_des_world[:2] *= fxy_limit / fxy_norm
        f_norm = np.linalg.norm(F_des_world)
        if f_norm > self.max_total_thrust and f_norm > 1e-9:
            F_des_world *= self.max_total_thrust / f_norm
        
        # 2. 姿态环：计算期望姿态 R_des
        # 期望的 body-z 轴应该对齐 F_des_world 的方向
        f_norm = np.linalg.norm(F_des_world)
        if (not np.isfinite(f_norm)) or f_norm < 1e-9:
            z_b_des = np.array([0.0, 0.0, 1.0])
        else:
            z_b_des = F_des_world / f_norm
        
        # 还要确定 x_b_des (偏航角)，这里简单取参考轨迹的 x 轴投影，或者直接用参考姿态
        # 为简化，我们直接用参考姿态作为 R_des 的基础，但要把 Z 轴修正到 z_b_des
        # 更好的方法是几何控制：R_des 由 z_b_des 和 y_ref 构造
        # 这里使用简化几何控制：
        
        # 当前 R
        quat = pin.Quaternion(q[3], q[0], q[1], q[2])
        R = quat.toRotationMatrix()
        # 参考姿态 R_ref（用于设置期望机体朝向基准）
        q_ref_norm = np.linalg.norm(q_ref)
        if (not np.isfinite(q_ref_norm)) or q_ref_norm < 1e-9:
            q_ref_use = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            q_ref_use = q_ref / q_ref_norm
        R_ref = pin.Quaternion(q_ref_use[3], q_ref_use[0], q_ref_use[1], q_ref_use[2]).toRotationMatrix()
        
        # 期望 R：我们直接用 x_ref 的 R_ref，因为 DDP 规划出的 R_ref 应该是物理可行的
        # 如果 DDP 用的是全向力模型，R_ref 可能是水平的，这时候就需要修正
        # 既然我们 Layer 1 用的是全向力，R_ref 可能是 Identity
        # 所以必须重新计算适应推力方向的 R_des
        
        # 构造 R_des: z轴对齐推力，x轴尽量对齐参考的前向
        # 假设参考姿态只有 yaw 是重要的
        # 用下一拍参考姿态做预瞄，让当前分配更有“面向下一拍”意识
        # 参考姿态与当前姿态混合作为偏航基准，避免过猛追踪导致姿态发散
        yaw_ref_axis = 0.2 * R_ref[:, 0] + 0.8 * R[:, 0]
        if np.linalg.norm(yaw_ref_axis) < 1e-9:
            yaw_ref_axis = R[:, 0]
        else:
            yaw_ref_axis = yaw_ref_axis / np.linalg.norm(yaw_ref_axis)
        
        # z_b_des 已经有了
        y_b_des = np.cross(z_b_des, yaw_ref_axis)
        if np.linalg.norm(y_b_des) < 1e-3: # 奇异
            y_b_des = np.cross(z_b_des, np.array([1,0,0]))
        y_b_des /= np.linalg.norm(y_b_des)
        x_b_des = np.cross(y_b_des, z_b_des)
        
        R_des = np.column_stack([x_b_des, y_b_des, z_b_des])
        
        # 计算姿态误差
        R_err = R_des.T @ R
        try:
            rot_err = pin.log3(R_err)
        except Exception:
            rot_err = np.zeros(3)
            
        # 计算期望力矩（使用下一拍角速度预瞄）
        w_ref_next = x_ref_next[10:13]
        w_err = w - w_ref_next
        # tilt 误差：当前 body-z 与期望推力方向 z_b_des 的叉乘（world）
        e_tilt_world = np.cross(R[:, 2], z_b_des)
        # 转到 body 坐标下，便于与 [Mx,My,Mz] 对齐
        e_tilt_body = R.T @ e_tilt_world
        tau_xy = self.kp_tilt * e_tilt_body[0:2] - self.kv_tilt * w_err[0:2]
        tau_z = -self.kp_yaw * rot_err[2] - self.kv_yaw * w_err[2] - self.kv_yaw_rate * w[2]
        tau_des = np.array([tau_xy[0], tau_xy[1], tau_z]) + np.cross(w, self.inertia @ w)
        # 轻微叠加高层前馈力矩
        tau_des += 0.2 * u_ref_ff[3:6]
        tau_des = np.clip(tau_des, -self.tau_limit, self.tau_limit)
        
        # 3) 低层推力分配求解（默认直接QP，可切换到ADMM或短距离DDP）
        # 如果提供了外部推力，直接使用它（用于ADMM仿真，确保积分和记录一致）
        if T_external is not None:
            T_opt = T_external.copy()
            admm_primal_res = 0.0
            admm_dual_res = 0.0
        else:
            if hasattr(self, 'use_short_horizon_ddp') and self.use_short_horizon_ddp:
                T_opt, admm_primal_res, admm_dual_res = self.solve_short_horizon_ddp(
                    x_curr, x_ref, x_ref_next, u_ref_ff, F_des_world, tau_des,
                    X_ref_global=X_ref_global, k_global=k_global
                )
            elif self.use_direct_qp:
                T_opt, admm_primal_res, admm_dual_res = self.solve_one_step_qp(
                    F_des_world, tau_des, R, q, w, x_curr=x_curr
                )
            else:
                T_opt, admm_primal_res, admm_dual_res = self.solve_one_step_admm(
                    F_des_world, tau_des, R, q, w
                )
        wrench_opt = self.A @ T_opt
        F_body_applied = np.array([0.0, 0.0, wrench_opt[2]])
        F_world_applied = R @ F_body_applied
        
        # 4. 动力学仿真（使用 T_opt，如果提供了 T_external 则使用它）
        x_next = self.dynamics_step(x_curr, T_opt)
        self.T_prev = T_opt
        
        return x_next, T_opt, F_body_applied, F_world_applied, F_des_world, admm_primal_res, admm_dual_res

    def solve_one_step_qp(self, F_des_world, tau_des, R_curr, q_curr, w_curr, x_curr=None):
        """
        每拍直接QP（单次求解）：
          y_ref = [F_world_des, tau_des]
          min_T 0.5||C(R_curr)T - y_ref||_W^2 + 0.5*w_s||T-T_prev||^2
          s.t. T in [Tmin, Tmax]
               (可选) 碰撞约束：预测位置远离障碍物
        """
        # x_curr 用于碰撞约束（如果提供）

        if not (np.all(np.isfinite(F_des_world)) and np.all(np.isfinite(tau_des)) and np.all(np.isfinite(R_curr))):
            T_fallback = np.clip(self.T_prev.copy(), self.thrust_min, self.thrust_max)
            return T_fallback, np.inf, np.inf

        y_ref = np.concatenate([F_des_world, tau_des])  # (6,)
        W = np.diag([self.w_force_world] * 3 + list(self.w_torque_vec))

        a_fz = self.A[2, :]
        C_force = np.outer(R_curr[:, 2], a_fz)
        C_tau = self.A[3:6, :]
        C = np.vstack([C_force, C_tau])  # (6, 4)

        n_u = C.shape[1]
        H = C.T @ W @ C + (self.w_thrust_smooth + self.qp_reg) * np.eye(n_u)
        g = -(C.T @ W @ y_ref + self.w_thrust_smooth * self.T_prev)

        bounds = [(self.thrust_min, self.thrust_max)] * n_u
        T0 = np.clip(self.T_prev.copy(), self.thrust_min, self.thrust_max)

        # ========== 构建碰撞约束（如果启用）==========
        # 注意：QP层的碰撞约束可能导致系统不稳定，暂时禁用，改用软约束（在step中调整目标位置）
        use_collision_constraints_in_qp = True  # 设置为False以禁用QP层的硬约束
        collision_constraints = []
        if use_collision_constraints_in_qp and x_curr is not None and len(self.obstacles) > 0:
            p_curr = x_curr[0:3]
            v_curr = x_curr[7:10]
            
            # 预测未来几步的位置（线性化近似）
            for lookahead in range(1, self.collision_lookahead_steps + 1):
                t_pred = lookahead * self.dt
                
                for obs in self.obstacles:
                    center = np.array(obs['center'])
                    radius = obs['radius']
                    safety_margin = obs.get('safety_margin', 0.0)
                    total_radius = radius + safety_margin
                    
                    # 预测位置：p_pred = p_curr + v_curr * t + 0.5 * a * t^2
                    # 其中 a = F_world / mass
                    # F_world = R_curr @ [0, 0, Fz_body] = R_curr @ [0, 0, a_fz @ T]
                    a_fz = self.A[2, :]  # (4,)
                    Fz_body_from_T = a_fz @ np.ones(n_u) * self.thrust_max  # 上界估计
                    F_world_max = R_curr @ np.array([0, 0, Fz_body_from_T])
                    a_max = F_world_max / self.mass
                    
                    # 预测位置（保守估计，使用最大推力）
                    p_pred = p_curr + v_curr * t_pred + 0.5 * a_max * (t_pred ** 2)
                    
                    # 计算到障碍物中心的距离
                    dist_to_center = np.linalg.norm(p_pred - center)
                    
                    # 如果预测位置太靠近障碍物，添加约束
                    if dist_to_center < total_radius * 1.1:  # 提前预警（1.1倍安全半径，降低阈值避免过度约束）
                        # 计算推开方向（从障碍物中心指向预测位置）
                        if dist_to_center < 1e-6:
                            push_dir = np.array([1.0, 0.0, 0.0])
                        else:
                            push_dir = (p_pred - center) / dist_to_center
                        
                        # 简化约束：确保推力产生的世界力在推开方向上有足够分量
                        # F_world = R_curr @ [0, 0, a_fz @ T]
                        # 我们需要：push_dir^T @ F_world >= min_force（最小推开力）
                        # 即：push_dir^T @ R_curr[:,2] * (a_fz @ T) >= min_force
                        
                        # 计算推开方向上的最小力需求
                        penetration = total_radius - dist_to_center
                        if penetration > 0:  # 只有真正穿透时才添加约束
                            # 需要的推开加速度（与穿透深度成正比）
                            min_accel = max(1.0, penetration * 10.0)  # 至少1 m/s^2，最多根据穿透深度调整
                            min_force = self.mass * min_accel
                            
                            # 计算推力约束系数
                            force_coeff = np.dot(push_dir, R_curr[:, 2])
                            if abs(force_coeff) > 1e-6:  # 只有当推力方向有效时才添加约束
                                constraint_vec = force_coeff * a_fz
                                min_thrust_sum = min_force / max(abs(force_coeff), 1e-6)
                                
                                # 检查约束是否可行（不能超过最大推力）
                                max_achievable = abs(force_coeff) * np.sum(np.abs(a_fz)) * self.thrust_max
                                if min_thrust_sum <= max_achievable * 0.9:  # 留10%余量
                                    # 确保 constraint_vec 是 1D 数组，然后 reshape 为 (1, n_u)
                                    constraint_vec_1d = np.asarray(constraint_vec).flatten()
                                    if len(constraint_vec_1d) == n_u:
                                        collision_constraints.append({
                                            'C': constraint_vec_1d.reshape(1, n_u),
                                            'd': np.array([min_thrust_sum])
                                        })

        # ========= 自定义 ADMM SOCP 求解器（替代 cvxpy）：tracking + 线性化避障 =========
        # SOCP 公式：
        #   变量 x̃ = [T(4), t(1), s_1..s_K(K)]
        #   minimize  c^T x̃ = t + w_slack * Σ(scale_k * s_k)
        #   s.t.  ||M·T - offset|| ≤ t        (tracking+平滑 → SOC)
        #         T_min ≤ T_j ≤ T_max          (box → 线性 → trivial SOC)
        #         grad_h_k·T + s_k ≥ rhs_k     (碰撞 → 线性 → trivial SOC)
        #         t ≥ 0, s_k ≥ 0
        if self.use_socp_tracking and HAS_CUSTOM_SOCP and x_curr is not None:
            try:
                n_u = 4
                u_des = y_ref.copy()  # 期望 wrench（6 维）

                # 当前真实状态
                p_curr = x_curr[0:3]
                v_curr = x_curr[7:10]
                q_state = x_curr[3:7]

                # 姿态 → 旋转矩阵
                q_norm = np.linalg.norm(q_state)
                if (not np.isfinite(q_norm)) or q_norm < 1e-9:
                    q_use = np.array([0.0, 0.0, 0.0, 1.0])
                else:
                    q_use = q_state / q_norm
                quat_socp = pin.Quaternion(q_use[3], q_use[0], q_use[1], q_use[2])
                R_state = quat_socp.toRotationMatrix()

                # 构造权重矩阵
                W_mat = np.diag([self.w_force_world] * 3 + list(self.w_torque_vec))
                sqrtW = np.linalg.cholesky(W_mat + 1e-9 * np.eye(6))

                # ---- 构建 SOCP 目标的 SOC 约束参数 ----
                # 残差 r = [sqrtW·(A_alloc·T - u_des); √w_s·(T - T_prev)]
                # minimize t  s.t.  ||M·T - offset|| ≤ t
                M_top = sqrtW @ self.A                                   # (6, 4)
                M_bot = np.sqrt(self.w_thrust_smooth) * np.eye(n_u)      # (4, 4)
                M_obj = np.vstack([M_top, M_bot])                        # (10, 4)
                m_dim = M_obj.shape[0]                                   # 10

                offset = np.concatenate([
                    sqrtW @ u_des,
                    np.sqrt(self.w_thrust_smooth) * self.T_prev,
                ])  # (10,)

                # ---- 收集线性化碰撞约束 ----
                coll_data = []
                a_fz_loc = self.A[2, :]
                T_lin = T0.copy()

                for lookahead in range(1, self.collision_lookahead_steps + 1):
                    t_pred = lookahead * self.dt
                    Fz0 = float(a_fz_loc @ T_lin)
                    F_world0 = R_state @ np.array([0.0, 0.0, Fz0])
                    a0 = F_world0 / self.mass
                    p0 = p_curr + v_curr * t_pred + 0.5 * a0 * (t_pred ** 2)

                    dF_dT = np.outer(R_state[:, 2], a_fz_loc)           # (3, 4)
                    dp_dT = 0.5 * dF_dT / self.mass * (t_pred ** 2)     # (3, 4)

                    for obs in self.obstacles:
                        center = np.array(obs["center"])
                        radius = obs["radius"]
                        safety_margin = obs.get("safety_margin", 0.0)
                        r_safe = radius + safety_margin + self.socp_collision_buffer

                        dist0 = float(np.linalg.norm(p0 - center))
                        if dist0 > self.socp_activation_scale * r_safe:
                            continue

                        diff0 = p0 - center
                        h0_val = float(diff0 @ diff0 - r_safe ** 2)
                        grad_h = 2.0 * diff0 @ dp_dT  # (4,)
                        if float(np.linalg.norm(grad_h)) < 1e-10:
                            continue

                        rhs_val = -h0_val + float(grad_h @ T_lin)
                        slack_scale = 10.0 if h0_val < 0.0 else 1.0
                        coll_data.append({
                            "grad_h": grad_h.copy(),
                            "rhs": rhs_val,
                            "scale": slack_scale,
                        })

                n_coll = len(coll_data)
                n_total = n_u + 1 + n_coll   # [T(4), t(1), slack(n_coll)]

                # ---- 目标向量 c ----
                # minimize  t + w_slack * Σ(scale_k * s_k)
                c_socp = np.zeros(n_total)
                c_socp[n_u] = 1.0  # t 系数
                for ki in range(n_coll):
                    c_socp[n_u + 1 + ki] = self.socp_slack_weight * coll_data[ki]["scale"]

                # 无等式约束
                A_eq = np.empty((0, n_total))
                b_eq = np.empty(0)

                # ---- SOC 约束列表（所有 F_i 统一 pad 到 m_dim 行）----
                Fs_socp, gs_socp, hs_socp, ds_socp = [], [], [], []

                # (1) 目标 SOC：||M_obj·T - offset|| ≤ t
                F_obj = np.zeros((m_dim, n_total))
                F_obj[:, :n_u] = M_obj
                g_obj = -offset.copy()
                h_obj = np.zeros(n_total); h_obj[n_u] = 1.0
                d_obj = 0.0
                Fs_socp.append(F_obj); gs_socp.append(g_obj)
                hs_socp.append(h_obj); ds_socp.append(d_obj)

                # (2) box 约束：T_j ≥ T_min,  T_j ≤ T_max
                # 用 trivial SOC（F=0, g=0）表达线性不等式：||0|| ≤ h^T x + d  ⟺  h^T x + d ≥ 0
                _F0 = np.zeros((m_dim, n_total))
                _g0 = np.zeros(m_dim)
                for j in range(n_u):
                    # T_j ≥ T_min  →  e_j^T x̃ - T_min ≥ 0
                    h_lb = np.zeros(n_total); h_lb[j] = 1.0
                    Fs_socp.append(_F0.copy()); gs_socp.append(_g0.copy())
                    hs_socp.append(h_lb); ds_socp.append(-self.thrust_min)
                    # T_j ≤ T_max  →  -e_j^T x̃ + T_max ≥ 0
                    h_ub = np.zeros(n_total); h_ub[j] = -1.0
                    Fs_socp.append(_F0.copy()); gs_socp.append(_g0.copy())
                    hs_socp.append(h_ub); ds_socp.append(self.thrust_max)

                # (3) t ≥ 0（epigraph 非负）
                h_tn = np.zeros(n_total); h_tn[n_u] = 1.0
                Fs_socp.append(_F0.copy()); gs_socp.append(_g0.copy())
                hs_socp.append(h_tn); ds_socp.append(0.0)

                # (4) 碰撞约束 + slack 非负
                for ki in range(n_coll):
                    cd = coll_data[ki]
                    # grad_h·T + s_k - rhs ≥ 0
                    h_c = np.zeros(n_total)
                    h_c[:n_u] = cd["grad_h"]
                    h_c[n_u + 1 + ki] = 1.0
                    Fs_socp.append(_F0.copy()); gs_socp.append(_g0.copy())
                    hs_socp.append(h_c); ds_socp.append(-cd["rhs"])
                    # s_k ≥ 0
                    h_sk = np.zeros(n_total); h_sk[n_u + 1 + ki] = 1.0
                    Fs_socp.append(_F0.copy()); gs_socp.append(_g0.copy())
                    hs_socp.append(h_sk); ds_socp.append(0.0)

                # ---- 初始猜测（warm start）----
                x0_socp = np.zeros(n_total)
                x0_socp[:n_u] = T0
                x0_socp[n_u] = max(float(np.linalg.norm(M_obj @ T0 - offset)), 0.1)
                for ki in range(n_coll):
                    x0_socp[n_u + 1 + ki] = max(
                        0.0, coll_data[ki]["rhs"] - float(coll_data[ki]["grad_h"] @ T0)
                    )

                # ---- 调用自定义 ADMM SOCP 求解器 ----
                x_sol, socp_info = _admm_socp(
                    A_eq, b_eq, c_socp,
                    Fs_socp, gs_socp, hs_socp, ds_socp,
                    rho=self.socp_rho,
                    max_iter=self.socp_max_iter,
                    tol=self.socp_tol,
                    verbose_every=0,  # 0 表示完全静默（在 socp.admm_socp 里特殊处理）
                    x0=x0_socp,
                )

                socp_ok = (
                    socp_info["status"] in ("solved", "max_iter")
                    and np.all(np.isfinite(x_sol[:n_u]))
                )
                if socp_ok:
                    T_socp = np.clip(x_sol[:n_u], self.thrust_min, self.thrust_max)
                    if not self._socp_success_logged:
                        print(
                            f"  [Tracking] SOCP(ADMM) active: status={socp_info['status']}, "
                            f"iter={socp_info['iter']}, r={socp_info['r']:.2e}, "
                            f"collision_constraints={n_coll}"
                        )
                        self._socp_success_logged = True
                    if n_coll > 0 and not self._socp_collision_seen:
                        print(
                            f"  [Tracking] SOCP collision constraints engaged: "
                            f"count={n_coll}, buffer={self.socp_collision_buffer:.3f}m"
                        )
                        self._socp_collision_seen = True
                    T_opt = T_socp
                    primal_res = float(np.linalg.norm(C @ T_opt - y_ref))
                    dual_res = float(np.linalg.norm(H @ T_opt + g))
                    return T_opt, primal_res, dual_res

                # SOCP 未收敛或结果无效，跌落到 SLSQP
                if self._socp_fail_log_count < 5:
                    print(
                        f"  [Warning] SOCP(ADMM) status={socp_info['status']}, "
                        f"r={socp_info.get('r', 'N/A')}, fallback to SLSQP"
                    )
                    self._socp_fail_log_count += 1
                elif self._socp_fail_log_count == 5:
                    print("  [Warning] SOCP fallback logs suppressed...")
                    self._socp_fail_log_count += 1
                # 如果 SOCP 未成功，继续走下面的 SLSQP QCQP 分支
            except Exception as e:
                if self._socp_fail_log_count < 5:
                    print(f"  [Warning] SOCP tracking solve exception: {e}, fallback to SLSQP")
                    self._socp_fail_log_count += 1
                elif self._socp_fail_log_count == 5:
                    print("  [Warning] SOCP fallback logs suppressed...")
                    self._socp_fail_log_count += 1

        # ========= 默认：QCQP（SLSQP）版本 =========
        T_opt = T0
        primal_res = np.inf
        dual_res = np.inf

        # ========= 选项1：使用 SQP（SLSQP）+ 二次碰撞约束 =========
        # 碰撞约束形式：g_i(T) = ||p_pred_i(T) - center_i||^2 - (total_radius_i)^2 >= 0
        # 这是关于 T 的二次不等式约束，整体问题就是带二次约束的 SQP 问题
        use_sqp_quadratic_collision = True
        if use_sqp_quadratic_collision and x_curr is not None and len(self.obstacles) > 0:
            # 目标函数：0.5 T^T H T + g^T T  （常数项省略）
            def obj(T):
                T = np.asarray(T)
                return 0.5 * float(T.T @ H @ T) + float(g.T @ T)

            def obj_grad(T):
                T = np.asarray(T)
                return H @ T + g

            cons = []
            p_curr = x_curr[0:3]
            v_curr = x_curr[7:10]
            a_fz = self.A[2, :]  # (4,)

            for lookahead in range(1, self.collision_lookahead_steps + 1):
                t_pred = lookahead * self.dt
                for obs in self.obstacles:
                    center = np.array(obs['center'])
                    radius = obs['radius']
                    safety_margin = obs.get('safety_margin', 0.0)
                    total_radius = radius + safety_margin

                    # 只在当前预测点接近障碍物时才添加该约束（减少无用约束）
                    # 用当前 T0 估计一次
                    Fz0 = float(a_fz @ T0)
                    F_world0 = R_curr @ np.array([0.0, 0.0, Fz0])
                    a0 = F_world0 / self.mass
                    p_pred0 = p_curr + v_curr * t_pred + 0.5 * a0 * (t_pred ** 2)
                    if np.linalg.norm(p_pred0 - center) > 1.5 * total_radius:
                        continue

                    def g_i(T, p_curr=p_curr, v_curr=v_curr, center=center,
                           t_pred=t_pred, R_curr=R_curr, a_fz=a_fz, total_radius=total_radius):
                        T = np.asarray(T)
                        # Fz_body(T)
                        Fz = float(a_fz @ T)
                        F_world = R_curr @ np.array([0.0, 0.0, Fz])
                        a = F_world / self.mass
                        p_pred = p_curr + v_curr * t_pred + 0.5 * a * (t_pred ** 2)
                        diff = p_pred - center
                        # 二次约束：距离平方 - 安全半径平方 >= 0
                        return float(diff.T @ diff - (total_radius ** 2))

                    cons.append({'type': 'ineq', 'fun': g_i})

            res = minimize(
                obj, T0, jac=obj_grad, bounds=bounds, constraints=cons if len(cons) > 0 else None,
                method="SLSQP",
                options={"maxiter": 60, "ftol": 1e-4, "disp": False}
            )

            if res.success and np.all(np.isfinite(res.x)):
                T_opt = np.clip(res.x, self.thrust_min, self.thrust_max)
                primal_res = float(np.linalg.norm(C @ T_opt - y_ref))
                dual_res = float(np.linalg.norm(H @ T_opt + g))
            else:
                # SLSQP 失败，使用上一次的值（QCQP-only 模式，不再回退到 OSQP）
                if self._slsqp_fail_log_count < 10:
                    print(
                        f"  [Warning] SLSQP (QCQP) solve failed or not converged, status={getattr(res, 'message', 'unknown')}, using previous value"
                    )
                    self._slsqp_fail_log_count += 1
                elif self._slsqp_fail_log_count == 10:
                    print("  [Warning] SLSQP failure logs suppressed...")
                    self._slsqp_fail_log_count += 1
                T_opt = np.clip(T0, self.thrust_min, self.thrust_max)
                primal_res = float(np.linalg.norm(C @ T_opt - y_ref))
                dual_res = float(np.linalg.norm(H @ T_opt + g))
        else:
            # 如果没有障碍物或未启用 QCQP，使用简单的 SLSQP（无碰撞约束）
            def obj_simple(T):
                T = np.asarray(T)
                return 0.5 * float(T.T @ H @ T) + float(g.T @ T)
            
            def obj_simple_grad(T):
                T = np.asarray(T)
                return H @ T + g
            
            res = minimize(
                obj_simple,
                T0,
                jac=obj_simple_grad,
                method="SLSQP",
                bounds=bounds,
                options={"maxiter": 60, "ftol": 1e-6, "disp": False},
            )
            
            if res.success and np.all(np.isfinite(res.x)):
                T_opt = np.clip(res.x, self.thrust_min, self.thrust_max)
                primal_res = float(np.linalg.norm(C @ T_opt - y_ref))
                dual_res = float(np.linalg.norm(H @ T_opt + g))
            else:
                # SLSQP 失败，使用上一次的值
                if self._slsqp_fail_log_count < 10:
                    print("  [Warning] SLSQP solve failed, using previous value")
                    self._slsqp_fail_log_count += 1
                elif self._slsqp_fail_log_count == 10:
                    print("  [Warning] SLSQP failure logs suppressed...")
                    self._slsqp_fail_log_count += 1
                T_opt = np.clip(T0, self.thrust_min, self.thrust_max)
                primal_res = float(np.linalg.norm(C @ T_opt - y_ref))
                dual_res = float(np.linalg.norm(H @ T_opt + g))

        # ========= OSQP fallback 已完全删除，只使用 SLSQP + QCQP 硬约束 =========

        if (not np.isfinite(primal_res)) or (not np.isfinite(dual_res)):
            T_opt = np.clip(self.T_prev.copy(), self.thrust_min, self.thrust_max)
            return T_opt, np.inf, np.inf

        return T_opt, primal_res, dual_res

    def solve_one_step_admm(self, F_des_world, tau_des, R_curr, q_curr, w_curr):
        """
        每拍 ADMM：
          y = [F_world, tau]
          min_{T,y} 0.5||y-y_ref||_W^2 + 0.5*w_s||T-T_prev||^2
          s.t. y = C(R_curr) T,  T in [Tmin,Tmax]
        """
        if not (np.all(np.isfinite(F_des_world)) and np.all(np.isfinite(tau_des)) and np.all(np.isfinite(R_curr))):
            T_fallback = np.clip(self.T_prev.copy(), self.thrust_min, self.thrust_max)
            return T_fallback, np.inf, np.inf

        y_ref = np.concatenate([F_des_world, tau_des])  # (6,)
        W = np.diag([self.w_force_world] * 3 + list(self.w_torque_vec))
        I6 = np.eye(6)

        bounds = [(self.thrust_min, self.thrust_max)] * 4
        T = np.clip(self.T_prev.copy(), self.thrust_min, self.thrust_max)
        R_use = R_curr.copy()
        # 初始化 C
        a_fz = self.A[2, :]
        C_force = np.outer(R_use[:, 2], a_fz)
        C_tau = self.A[3:6, :]
        C = np.vstack([C_force, C_tau])
        y = C @ T
        y_prev = y.copy()
        u_dual = np.zeros(6)

        primal_res = 0.0
        dual_res = 0.0

        for _ in range(self.admm_iters):
            # 每次迭代根据最新预测姿态更新线性映射 C
            C_force = np.outer(R_use[:, 2], a_fz)
            C = np.vstack([C_force, C_tau])
            M_y_inv = np.linalg.inv(W + self.admm_rho * I6)

            # T-update: 带边界约束的小QP（SLSQP）
            def t_objective(t_vec):
                t_vec = np.asarray(t_vec)
                r = C @ t_vec - y + u_dual
                return 0.5 * self.w_thrust_smooth * np.sum((t_vec - self.T_prev) ** 2) + 0.5 * self.admm_rho * np.sum(r ** 2)

            res = minimize(
                t_objective,
                T,
                method="SLSQP",
                bounds=bounds,
                options={"disp": False, "maxiter": 30, "ftol": 1e-8},
            )
            if res.success:
                T = np.clip(res.x, self.thrust_min, self.thrust_max)
            else:
                T = np.clip(T, self.thrust_min, self.thrust_max)

            # y-update（闭式）
            CT = C @ T
            y = M_y_inv @ (W @ y_ref + self.admm_rho * (CT + u_dual))

            # dual update
            u_dual = u_dual + (CT - y)

            primal_res = float(np.linalg.norm(CT - y))
            dual_res = float(np.linalg.norm(self.admm_rho * (y - y_prev)))
            if (not np.isfinite(primal_res)) or (not np.isfinite(dual_res)):
                T = np.clip(self.T_prev.copy(), self.thrust_min, self.thrust_max)
                return T, np.inf, np.inf
            y_prev = y.copy()

            # 预瞄姿态更新：用当前候选 torque 预测下一拍姿态，再反馈到下一轮 C
            wrench_pred = self.A @ T
            tau_pred = np.clip(wrench_pred[3:6], -self.tau_limit, self.tau_limit)
            wdot = self.inertia_inv @ (tau_pred - np.cross(w_curr, self.inertia @ w_curr))
            w_pred = np.clip(w_curr + self.dt * wdot, -6.0, 6.0)
            qn = np.linalg.norm(q_curr)
            if (not np.isfinite(qn)) or qn < 1e-9:
                q_use = np.array([0.0, 0.0, 0.0, 1.0])
            else:
                q_use = q_curr / qn
            quat_use = pin.Quaternion(q_use[3], q_use[0], q_use[1], q_use[2])
            wq = pin.Quaternion(0.0, w_pred[0], w_pred[1], w_pred[2])
            dq_q = quat_use * wq
            q_next = q_use + 0.5 * self.dt * np.array([dq_q.x, dq_q.y, dq_q.z, dq_q.w])
            q_next_norm = np.linalg.norm(q_next)
            if q_next_norm < 1e-9 or (not np.isfinite(q_next_norm)):
                q_next = np.array([0.0, 0.0, 0.0, 1.0])
            else:
                q_next /= q_next_norm
            R_use = pin.Quaternion(q_next[3], q_next[0], q_next[1], q_next[2]).toRotationMatrix()

        return T, primal_res, dual_res

    def dynamics_step(self, x, T):
        # RK4
        def f(state, u_thrust):
            p, q, v, w = state[0:3], state[3:7], state[7:10], state[10:13]
            w = np.clip(np.nan_to_num(w, nan=0.0, posinf=6.0, neginf=-6.0), -6.0, 6.0)
            q_norm = np.linalg.norm(q)
            if (not np.isfinite(q_norm)) or q_norm < 1e-9:
                q = np.array([0.0, 0.0, 0.0, 1.0])
            else:
                q = q / q_norm
            R = pin.Quaternion(q[3], q[0], q[1], q[2]).toRotationMatrix()
            
            wrench = self.A @ u_thrust
            F_body = np.array([0.0, 0.0, wrench[2]]) # 只取 Fz
            Torque = np.clip(wrench[3:6], -self.tau_limit, self.tau_limit)
            
            dp = v
            dv = R @ F_body / self.mass + self.g
            dv = np.clip(dv, -30.0, 30.0)
            
            w_quat = pin.Quaternion(0, w[0], w[1], w[2])
            qquat = pin.Quaternion(q[3], q[0], q[1], q[2])
            dq_q = qquat * w_quat
            dq = 0.5 * np.array([dq_q.x, dq_q.y, dq_q.z, dq_q.w])
            dw = self.inertia_inv @ (Torque - np.cross(w, self.inertia @ w))
            dw = np.clip(dw, -50.0, 50.0)
            return np.concatenate([dp, dq, dv, dw])

        k1 = f(x, T)
        k2 = f(x + 0.5*self.dt*k1, T)
        k3 = f(x + 0.5*self.dt*k2, T)
        k4 = f(x + self.dt*k3, T)
        x_next = x + (self.dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        x_next = np.nan_to_num(x_next, nan=0.0, posinf=1e3, neginf=-1e3)
        qn = np.linalg.norm(x_next[3:7])
        if qn < 1e-9:
            x_next[3:7] = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            x_next[3:7] /= qn
        x_next[7:10] = np.clip(x_next[7:10], -20.0, 20.0)
        x_next[10:13] = np.clip(x_next[10:13], -6.0, 6.0)
        return x_next
    
    def solve_short_horizon_ddp(self, x_curr, x_ref, x_ref_next, u_ref_ff, F_des_world, tau_des,
                                 X_ref_global=None, k_global=None):
        """
        使用短距离DDP（MPC）+ 内部ADMM求解推力分配
        
        这个方法使用短距离的DDP来优化未来几步的轨迹，内部使用ADMM分解：
        - X-update: DDP优化状态轨迹（欠驱动模型，不使用推力分配）
        - T-update: QP优化推力分配
        
        Args:
            x_curr: 当前状态 [p(3), q(4), v(3), omega(3)]
            x_ref: 当前参考状态
            x_ref_next: 下一步参考状态
            u_ref_ff: 参考wrench [F(3), tau(3)]
            F_des_world: 期望世界力
            tau_des: 期望力矩
            X_ref_global: 全局参考轨迹（可选，如果有则使用它来构建短距离参考）
            k_global: 当前全局时间步（可选）
        
        Returns:
            T_opt: 第一步的最优推力 (4,)
            primal_res: 原始残差
            dual_res: 对偶残差
        """
        # 延迟初始化短距离DDP MPC（用于X-update，不使用推力分配）
        if self.short_ddp_mpc is None:
            self.short_ddp_mpc = SE3MPC(
                mass=self.mass,
                dt=self.dt,
                horizon=self.short_ddp_horizon,
                allocation_matrix=None,  # X-update不使用推力分配，直接优化wrench
                minimize_z_force=False,
                track_orientation=True,
                body_z_only=True,  # 使用欠驱动动力学
                energy_reg_weight=self.short_ddp_energy_reg_weight,
            )
            print(f"  [Short DDP+ADMM] Initialized MPC with horizon={self.short_ddp_horizon}, dt={self.dt:.4f}s")
            print(f"    Internal ADMM: {self.short_ddp_admm_iters} iterations, rho={self.short_ddp_admm_rho}")
        
        # 构建短距离参考轨迹（从当前参考状态开始，向前预测几步）
        x_ref_list = []
        R_ref_list = []
        
        # 如果有全局参考轨迹，使用它来构建短距离参考（更准确）
        if X_ref_global is not None and k_global is not None:
            # 从全局参考轨迹中提取未来几步
            for k in range(self.short_ddp_horizon):
                k_idx = min(k_global + k, len(X_ref_global) - 1)
                x_ref_k = X_ref_global[k_idx].copy()
                x_ref_k[3:7] = x_ref_k[3:7] / max(np.linalg.norm(x_ref_k[3:7]), 1e-9)
                x_ref_list.append(x_ref_k)
                
                # 提取旋转矩阵
                q_ref_k = x_ref_k[3:7]
                R_ref_k = pin.Quaternion(q_ref_k[3], q_ref_k[0], q_ref_k[1], q_ref_k[2]).toRotationMatrix()
                R_ref_list.append(R_ref_k)
            
            # 终端状态
            k_term = min(k_global + self.short_ddp_horizon, len(X_ref_global) - 1)
            x_ref_term = X_ref_global[k_term].copy()
            x_ref_term[3:7] = x_ref_term[3:7] / max(np.linalg.norm(x_ref_term[3:7]), 1e-9)
            x_ref_list.append(x_ref_term)
            q_ref_term = x_ref_term[3:7]
            R_ref_term = pin.Quaternion(q_ref_term[3], q_ref_term[0], q_ref_term[1], q_ref_term[2]).toRotationMatrix()
            R_ref_list.append(R_ref_term)
        else:
            # 如果没有全局参考轨迹，使用线性插值
            # 当前参考状态
            q_ref_curr = x_ref[3:7] / max(np.linalg.norm(x_ref[3:7]), 1e-9)
            R_ref_curr = pin.Quaternion(q_ref_curr[3], q_ref_curr[0], q_ref_curr[1], q_ref_curr[2]).toRotationMatrix()
            
            # 下一步参考状态
            q_ref_next = x_ref_next[3:7] / max(np.linalg.norm(x_ref_next[3:7]), 1e-9)
            R_ref_next = pin.Quaternion(q_ref_next[3], q_ref_next[0], q_ref_next[1], q_ref_next[2]).toRotationMatrix()
            
            # 生成短距离参考轨迹（状态和姿态）
            for k in range(self.short_ddp_horizon):
                alpha = k / max(self.short_ddp_horizon - 1, 1)
                # 位置和速度线性插值
                x_ref_k = (1.0 - alpha) * x_ref + alpha * x_ref_next
                x_ref_k[3:7] = x_ref_k[3:7] / max(np.linalg.norm(x_ref_k[3:7]), 1e-9)
                x_ref_list.append(x_ref_k)
                
                # 旋转矩阵插值（使用SO3插值）
                R_ref_k = (1.0 - alpha) * R_ref_curr + alpha * R_ref_next
                # 重新正交化
                U, _, Vt = np.linalg.svd(R_ref_k)
                R_ref_k = U @ Vt
                R_ref_list.append(R_ref_k)
            
            # 添加终端状态（使用x_ref_next）
            x_ref_list.append(x_ref_next.copy())
            q_ref_term = x_ref_next[3:7] / max(np.linalg.norm(x_ref_next[3:7]), 1e-9)
            R_ref_term = pin.Quaternion(q_ref_term[3], q_ref_term[0], q_ref_term[1], q_ref_term[2]).toRotationMatrix()
            R_ref_list.append(R_ref_term)
        
        # ========== 短距离DDP内部ADMM ==========
        # 初始化ADMM变量
        N_short = self.short_ddp_horizon
        T_admm_short = np.ones((N_short, 4)) * (self.mass * 9.81 / 4)  # 初始化为悬停推力
        lambda_admm_short = np.zeros((N_short, 6))  # 拉格朗日乘数
        
        # 初始猜测：使用当前参考wrench
        U_ref_short_init = []
        for k in range(N_short):
            # 构建期望wrench（从参考状态和期望力/力矩）
            if k < len(x_ref_list):
                x_ref_k = x_ref_list[k]
                R_ref_k = R_ref_list[k]
                # 将期望world力转换到body frame
                F_body_des = R_ref_k.T @ F_des_world
                u_ref_k = np.concatenate([F_body_des, tau_des])  # (6,)
            else:
                u_ref_k = np.concatenate([np.array([0, 0, self.mass * 9.81]), tau_des])
            U_ref_short_init.append(u_ref_k)
        U_ref_short = np.array(U_ref_short_init)
        
        # ADMM迭代
        for admm_it_short in range(self.short_ddp_admm_iters):
            # ========== X-update: DDP优化状态轨迹 ==========
            try:
                solver, _ = self.short_ddp_mpc.solve(
                    x_curr, x_ref_list,
                    max_iters=15,  # 短距离DDP，从10增加到15以提高收敛性
                    Rdes_list=R_ref_list,
                    use_multiple_shooting=False,
                    terminal_velocity_zero=False,
                    obstacles=self.obstacles if len(self.obstacles) > 0 else None,
                    collision_weight=50000.0,
                    # 传递ADMM参数，让DDP考虑QP的约束
                    T_admm=T_admm_short if admm_it_short > 0 else None,
                    lambda_admm=lambda_admm_short if admm_it_short > 0 else None,
                    admm_rho=self.short_ddp_admm_rho if admm_it_short > 0 else None,
                    A_alloc=self.A if admm_it_short > 0 else None,
                )
                
                X_ref_short = np.array(solver.results.xs.tolist())  # (N_short+1, 13)
                U_ref_short = np.array(solver.results.us.tolist())  # (N_short, 6)
                
            except Exception as e:
                print(f"  [Short DDP+ADMM] X-update failed: {e}")
                # 回退到初始猜测
                U_ref_short = np.array(U_ref_short_init)
                break
            
            # ========== T-update: QP优化推力分配 ==========
            T_new_short = np.zeros((N_short, 4))
            for k in range(N_short):
                # 目标：U_ref_short[k] + lambda_admm_short[k]/rho 应该等于 A@T[k]
                target_wrench_k = U_ref_short[k] + lambda_admm_short[k] / self.short_ddp_admm_rho
                
                # 构建QP：min ||A@T - target_wrench||^2 + w_smooth * ||T - T_prev||^2
                # 直接使用分配矩阵A（A已经包含了从推力到body frame wrench的映射）
                W = np.diag([self.w_force_world] * 3 + list(self.w_torque_vec))
                H = self.A.T @ W @ self.A + (self.w_thrust_smooth + self.qp_reg) * np.eye(4)
                g = -(self.A.T @ W @ target_wrench_k + self.w_thrust_smooth * (T_admm_short[k-1] if k > 0 else self.T_prev))
                
                # 求解QP
                bounds = [(self.thrust_min, self.thrust_max)] * 4
                T0 = np.clip(T_admm_short[k] if k < len(T_admm_short) else self.T_prev, 
                            self.thrust_min, self.thrust_max)
                
                # 使用 SLSQP（QCQP-only 模式，不再使用 OSQP）
                def obj_T_short(T):
                    T = np.asarray(T)
                    return 0.5 * float(T.T @ H @ T) + float(g.T @ T)
                
                def obj_T_short_grad(T):
                    T = np.asarray(T)
                    return H @ T + g
                
                try:
                    res = minimize(
                        obj_T_short,
                        T0,
                        jac=obj_T_short_grad,
                        method="SLSQP",
                        bounds=bounds,
                        options={"maxiter": 60, "ftol": 1e-6, "disp": False},
                    )
                    if res.success and np.all(np.isfinite(res.x)):
                        T_new_short[k] = np.clip(res.x, self.thrust_min, self.thrust_max)
                    else:
                        # SLSQP 失败，使用上一次的值
                        if k == 0:
                            print(f"  [Short DDP+ADMM] SLSQP not converged at step {k}, using previous value")
                        T_new_short[k] = T0
                except Exception as e:
                    # 异常处理：使用上一次的值
                    if k == 0:
                        print(f"  [Short DDP+ADMM] SLSQP exception at step {k}: {e}, using previous value")
                    T_new_short[k] = T0
            
            # ========== 拉格朗日乘数更新 ==========
            wrench_from_T = (self.A @ T_new_short.T).T  # (N_short, 6)
            lambda_admm_short = lambda_admm_short + self.short_ddp_admm_rho * (U_ref_short - wrench_from_T)
            
            # 更新T
            T_admm_short = T_new_short.copy()
            
            # 计算残差（用于监控收敛）
            primal_res_short = np.linalg.norm(U_ref_short - wrench_from_T, axis=1).mean()
            dual_res_short = np.linalg.norm(self.short_ddp_admm_rho * (wrench_from_T - 
                (self.A @ T_admm_short.T).T), axis=1).mean() if admm_it_short > 0 else 0.0
        
        # 返回第一步的推力
        T_opt = T_admm_short[0] if len(T_admm_short) > 0 else np.ones(4) * (self.mass * 9.81 / 4)
        T_opt = np.clip(T_opt, self.thrust_min, self.thrust_max)
        
        # 计算最终残差
        if len(U_ref_short) > 0 and len(T_admm_short) > 0:
            wrench_final = (self.A @ T_admm_short[0:1].T).T[0]
            primal_res = np.linalg.norm(U_ref_short[0] - wrench_final)
            dual_res = 0.0  # 简化，不计算对偶残差
        else:
            primal_res = 0.0
            dual_res = 0.0
        
        return T_opt, primal_res, dual_res


def compute_trust_region_with_collision(x_ref, u_ref, obstacles, 
                                         base_delta_x=0.5, base_delta_u=5.0,
                                         collision_safety_factor=1.5):
    """
    计算包含碰撞安全区域的置信域
    
    Args:
        x_ref: 参考状态轨迹 (N, 13)
        u_ref: 参考控制轨迹 (N, 6)
        obstacles: 障碍物列表
        base_delta_x: 基础状态置信域半径（米）
        base_delta_u: 基础控制置信域半径（N或N⋅m）
        collision_safety_factor: 碰撞安全系数（越大，置信域越紧）
    
    Returns:
        delta_x_max_list: 每个时间步的状态置信域半径列表
        delta_u_max_list: 每个时间步的控制置信域半径列表
        has_collision_risk: 是否有碰撞风险的布尔列表
    """
    N = len(x_ref)
    delta_x_max_list = []
    delta_u_max_list = []
    has_collision_risk = []
    
    for k in range(N):
        pos_k = x_ref[k, 0:3]
        
        # 计算到最近障碍物的距离
        min_dist_to_obstacle = np.inf
        for obs in obstacles:
            center = np.array(obs['center'])
            radius = obs['radius']
            safety_margin = obs.get('safety_margin', 0.2)
            total_radius = radius + safety_margin
            
            dist = np.linalg.norm(pos_k - center) - total_radius
            min_dist_to_obstacle = min(min_dist_to_obstacle, dist)
        
        # 如果接近障碍物，缩小置信域（更保守）
        if min_dist_to_obstacle < 0.5:  # 距离障碍物小于0.5米
            # 置信域半径与距离成正比
            collision_scale = max(0.3, min_dist_to_obstacle / 0.5)
            delta_x_max_k = base_delta_x * collision_scale * collision_safety_factor
            has_risk = True
        else:
            delta_x_max_k = base_delta_x
            has_risk = False
        
        delta_x_max_list.append(delta_x_max_k)
        delta_u_max_list.append(base_delta_u)  # 控制置信域暂时不变
        has_collision_risk.append(has_risk)
    
    return delta_x_max_list, delta_u_max_list, has_collision_risk


def compute_trajectory_smoothness(x_traj, dt):
    x_arr = np.asarray(x_traj)
    if x_arr.ndim != 2 or x_arr.shape[0] < 4:
        return {
            "isj": np.nan,
            "jerk_rms": np.nan,
            "acc_rms": np.nan,
        }
    p = x_arr[:, 0:3]
    v = np.diff(p, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    j = np.diff(a, axis=0) / dt
    acc_norm = np.linalg.norm(a, axis=1)
    jerk_norm = np.linalg.norm(j, axis=1)
    isj = float(np.sum(jerk_norm ** 2) * dt)
    jerk_rms = float(np.sqrt(np.mean(jerk_norm ** 2)))
    acc_rms = float(np.sqrt(np.mean(acc_norm ** 2)))
    return {
        "isj": isj,
        "jerk_rms": jerk_rms,
        "acc_rms": acc_rms,
    }


def main():
    print("=== SE3 分层规划与跟踪演示 ===")
    
    # 1. 全局规划
    dt = 0.01
    mass = 4.0
    inertia = np.diag([0.0025, 0.0025, 0.0045])
    # 重要：这里改为 10 个航点 + 更长总时长
    num_waypoints = 1
    total_time = 20.0
    
    # ========== Time-Free 优化：基于曲率的自适应 dt_list（N 不变，dt 变化）==========
    USE_TIME_FREE_OPTIMIZATION = False  # 禁用时间分配优化，保持固定总时间
    dt_min = 0.005  # 最小时间步长
    dt_max = 0.05   # 最大时间步长
    dt_base = dt    # 基础时间步长（使用原来的 dt）
    
    # 先固定总步数 N（horizon）
    arrival_times = np.linspace(total_time / num_waypoints, total_time, num_waypoints).tolist()
    steps_per_segment = []
    prev_t = 0.0
    for t_arrive in arrival_times:
        steps_per_segment.append(max(1, int(np.round((t_arrive - prev_t) / dt_base))))
        prev_t = t_arrive
    horizon_plan = int(np.sum(steps_per_segment))  # 固定 N
    print(f"\nPlanning horizon: {horizon_plan} steps (fixed N)")
    
    # 是否允许自动调整 dt（False 时严格使用你手动设置的 dt）
    auto_adjust_dt = False
    # 仅在 auto_adjust_dt=True 时生效的目标上限
    max_horizon_plan = 12000
    if auto_adjust_dt and horizon_plan > max_horizon_plan:
        dt_old = dt
        dt = total_time / max_horizon_plan
        steps_per_segment = []
        prev_t = 0.0
        for t_arrive in arrival_times:
            steps_per_segment.append(max(1, int(np.round((t_arrive - prev_t) / dt))))
            prev_t = t_arrive
        horizon_plan = int(np.sum(steps_per_segment))
        print(
            f"[Auto adjust] horizon {int(np.sum(np.round(np.diff([0.0] + arrival_times) / dt_old)))} -> {horizon_plan}, "
            f"dt: {dt_old:.4f}s -> {dt:.4f}s"
        )
    elif (not auto_adjust_dt) and horizon_plan > max_horizon_plan:
        print(
            f"[Info] auto_adjust_dt=False, keep manual dt={dt:.4f}s; "
            f"horizon={horizon_plan} (>{max_horizon_plan})"
        )
    
    # 强制不使用 thrust allocation 和 约束，只做纯 SE3 规划
    ddp_energy_reg_weight = 5e-4  # DDP最小能量正则权重（L2控制输入代理）
    mpc = SE3MPC(
        mass=mass,
        dt=dt,
        horizon=horizon_plan,
        allocation_matrix=None,
        minimize_z_force=False,
        track_orientation=True,
        body_z_only=False,  # 全局层使用理想全向力模型
        energy_reg_weight=ddp_energy_reg_weight,
    )
    print(f"[DDP] Energy regularization enabled: weight={ddp_energy_reg_weight:.2e}")
    
    x0 = np.zeros(13); x0[3] = 0; x0[6] = 1 # Identity q=[0,0,0,1]
    
    # 航点（10个）：平滑S形轨迹，姿态可自定义
    # 姿态设置方法：
    # 1. np.eye(3) - 竖直无偏航（单位矩阵）
    # 2. pin.AngleAxis(angle, axis).toRotationMatrix() - 绕轴旋转
    # 3. pin.rpy.rpyToMatrix(roll, pitch, yaw) - 欧拉角转旋转矩阵
    desired_points = []
    for i in range(num_waypoints):
        s = (i + 1) / num_waypoints
        # 位置
        pos = np.array([
            0.5 * s,
            0.6 * np.sin(2.0 * np.pi * s),
            0.4 + 0.5 * s + 0.1 * np.sin(np.pi * s),
        ])
        
        # 姿态设置：可以根据航点索引或位置设置不同姿态
        # 示例1：所有航点竖直（当前设置）
        # rotation = np.eye(3)
        
        # 示例2：根据进度逐渐增加滚转角度（roll）
        # roll_angle = np.deg2rad(15.0 * s)  # 0° 到 15°
        # rotation = pin.AngleAxis(roll_angle, np.array([1, 0, 0])).toRotationMatrix()
        
        # 示例3：根据进度逐渐增加俯仰角度（pitch）
        # pitch_angle = np.deg2rad(10.0 * s)  # 0° 到 10°
        # rotation = pin.AngleAxis(pitch_angle, np.array([0, 1, 0])).toRotationMatrix()
        
        # 示例4：根据进度逐渐增加偏航角度（yaw）
        # yaw_angle = np.deg2rad(30.0 * s)  # 0° 到 30°
        # rotation = pin.AngleAxis(yaw_angle, np.array([0, 0, 1])).toRotationMatrix()
        
        # 示例5：组合旋转（先yaw再pitch）
        # yaw_angle = np.deg2rad(20.0 * s)
        # pitch_angle = np.deg2rad(5.0 * s)
        # R_yaw = pin.AngleAxis(yaw_angle, np.array([0, 0, 1])).toRotationMatrix()
        # R_pitch = pin.AngleAxis(pitch_angle, np.array([0, 1, 0])).toRotationMatrix()
        # rotation = R_yaw @ R_pitch
        
        # 示例6：前半段竖直，后半段有可实现俯仰；最后一个航点强制竖直
        # 过大的姿态目标（如60°以上）会与欠驱动位置跟踪强烈冲突，显著放大误差
        max_desired_pitch_deg = 18.0
        pitch_schedule_gain_deg = 80.0
        if i == num_waypoints - 1:
            rotation = np.eye(3)  # 最后一个航点竖直
        elif i < num_waypoints // 2:
            rotation = np.eye(3)  # 前一半竖直
        else:
            raw_pitch_angle = np.deg2rad(pitch_schedule_gain_deg * (s - 0.5))
            pitch_angle = np.clip(
                raw_pitch_angle,
                -np.deg2rad(max_desired_pitch_deg),
                np.deg2rad(max_desired_pitch_deg),
            )
            rotation = pin.AngleAxis(pitch_angle, np.array([0, 1, 0])).toRotationMatrix()
        
        desired_points.append({
            'position': pos,
            'rotation': rotation,
        })
    xdes_list = []; Rdes_list = []
    for pt in desired_points:
        xd = np.zeros(13); xd[0:3] = pt['position']
        q = pin.Quaternion(pt['rotation'])
        xd[3:7] = [q.x, q.y, q.z, q.w]
        xdes_list.append(xd)
        Rdes_list.append(pt['rotation'])

    print("\nDesired waypoint orientations (RPY, deg):")
    for i, pt in enumerate(desired_points):
        try:
            rpy_wp = pin.rpy.matrixToRpy(pt["rotation"])
        except Exception:
            rpy_wp = np.zeros(3)
        print(
            f"  WP{i+1:02d}: roll={np.degrees(rpy_wp[0]):7.2f}, "
            f"pitch={np.degrees(rpy_wp[1]):7.2f}, yaw={np.degrees(rpy_wp[2]):7.2f}"
        )
        
    # ========== 计算基于曲率的自适应 dt_list（N 不变，dt 变化）==========
    if USE_TIME_FREE_OPTIMIZATION:
        def compute_adaptive_dt_list(desired_points, x0, steps_per_segment, 
                                     dt_base=0.01, dt_min=0.005, dt_max=0.05):
            """
            根据航点间的距离和曲率，自适应计算每段的 dt
            注意：steps_per_segment 保持不变（N 固定），只调整 dt
            """
            dt_list = []
            positions = [x0[0:3]] + [np.array(p['position']) for p in desired_points]
            
            for i in range(len(positions) - 1):
                # 计算距离
                dist = np.linalg.norm(positions[i+1] - positions[i])
                
                # 计算曲率（三点法）
                if i > 0:
                    v1 = positions[i] - positions[i-1]
                    v2 = positions[i+1] - positions[i]
                    if np.linalg.norm(v1) > 1e-6 and np.linalg.norm(v2) > 1e-6:
                        cos_angle = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0)
                        angle = np.arccos(cos_angle)
                        curvature = angle / (dist + 1e-6)
                    else:
                        curvature = 0.0
                else:
                    curvature = 0.0
                
                # 根据距离和曲率调整 dt
                # 距离大或曲率大 → 需要更大的 dt（给这段更多时间）
                dist_factor = min(2.0, 1.0 + dist / 2.0)  # 距离越大，dt 越大（最多2倍）
                curvature_factor = min(2.0, 1.0 + curvature * 10.0)  # 曲率越大，dt 越大
                
                dt_seg = dt_base * dist_factor * curvature_factor
                dt_seg = np.clip(dt_seg, dt_min, dt_max)
                dt_list.append(dt_seg)
            
            # 计算实际总时间和到达时间（N 不变，但 T = sum(N_i * dt_i)）
            actual_arrival_times = []
            cumulative_time = 0.0
            for i in range(len(dt_list)):
                cumulative_time += steps_per_segment[i] * dt_list[i]
                actual_arrival_times.append(cumulative_time)
            actual_total_time = cumulative_time
            
            return dt_list, actual_arrival_times, actual_total_time
        
        # 计算自适应 dt_list
        dt_list, actual_arrival_times, actual_total_time = compute_adaptive_dt_list(
            desired_points, x0, steps_per_segment, 
            dt_base=dt_base, dt_min=dt_min, dt_max=dt_max
        )
        
        print(f"\n[Time-Free] Adaptive dt_list based on curvature:")
        for i, dt_seg in enumerate(dt_list):
            print(f"  Segment {i+1}: dt={dt_seg:.4f}s, steps={steps_per_segment[i]}, "
                  f"time={steps_per_segment[i]*dt_seg:.2f}s")
        print(f"  Steps per segment (fixed N): {steps_per_segment}")
        print(f"  Actual total time: {actual_total_time:.2f}s (N={horizon_plan} fixed)")
        print(f"  Actual arrival times: {[f'{t:.2f}' for t in actual_arrival_times]}")
        
        # 使用实际到达时间
        arrival_times = actual_arrival_times
        total_time = actual_total_time
    else:
        # 固定 dt 模式
        dt_list = None
        print(f"\n[Fixed dt] Using uniform dt={dt_base:.4f}s")
    
    print(
        f"Planning trajectory for {arrival_times[-1]:.2f} seconds "
        f"(horizon={horizon_plan}, waypoints={len(desired_points)})..."
    )

    # 2. 局部跟踪
    # 真实欠驱动机体：仅 body-z 推力 + 三轴力矩
    d = 0.4
    k_torque = 0.02
    A_alloc = np.array([
        [0.0, 0.0, 0.0, 0.0],                # Fx (body)
        [0.0, 0.0, 0.0, 0.0],                # Fy (body)
        [1.0, 1.0, 1.0, 1.0],                # Fz (body)
        [0.0, d, 0.0, -d],                   # Mx
        [d, 0.0, -d, 0.0],                   # My
        [k_torque, -k_torque, k_torque, -k_torque],  # Mz
    ])
    # 注意：tracker 在 ADMM 循环之前初始化，但障碍物在 ADMM 循环之前也会定义
    # 所以这里先传空列表，后面会在 ADMM 循环之前更新
    tracker = QuadrotorTracker(mass, inertia, A_alloc, dt=dt, obstacles=[])
    
    # 选择低层求解器模式
    if tracker.use_direct_qp:
        if tracker.qp_backend == "socp_admm":
            print("Low-level solver mode: Custom ADMM SOCP (tracking + 避障)")
        else:
            print(f"Low-level solver mode: Direct QCQP ({tracker.qp_backend.upper()})")
    else:
        print("Low-level solver mode: ADMM")

    # ========== ADMM+DDP 框架 ==========
    # ========== 对照实验模式：关闭避障 ==========
    # 设置为 True 时，关闭避障约束，用于诊断误差来源
    EXPERIMENT_MODE_DISABLE_OBSTACLES = False  # 设置为 True 进行对照实验
    
    if EXPERIMENT_MODE_DISABLE_OBSTACLES:
        print("\n" + "="*70)

        print("  [实验模式] 已关闭避障约束")
        print("  用于诊断误差是否由避障导致")
        print("="*70 + "\n")
    
    # 问题分解：
    #   - 子问题1 (DDP): 优化理想轨迹 X_ref, U_ref (全向力模型)
    #   - 子问题2 (QP): 优化推力分配 T (物理约束)
    #   - 耦合约束: U_ref = A @ T (理想wrench = 分配矩阵 @ 推力)
    # ADMM 迭代: X-update (DDP) -> T-update (QP) -> 拉格朗日乘数更新
    admm_iters = 50  # ADMM 外层迭代次数
    admm_rho = 55.0  # ADMM 惩罚参数
    admm_abs_tol = 5e-3  # 原始残差容差
    admm_rel_tol = 1e-3  # 相对残差容差
    
    # 初始化：推力轨迹 T (N, 4)
    horizon_plan = int(np.sum(steps_per_segment))
    T_admm = np.ones((horizon_plan, 4)) * (mass * 9.81 / 4)  # 初始化为悬停推力
    T_admm_prev = None  # 上一次迭代的 T，用于计算对偶残差
    lambda_admm = np.zeros((horizon_plan, 6))  # 拉格朗日乘数 (对应 U_ref 的6维wrench)
    
    # 保存上一次DDP的结果，用于warm-start
    X_ref_prev = None
    U_ref_prev = None
    
    # 为最终绘图保留最后一轮结果
    X_ref = None
    U_ref = None
    X_sim = None
    U_thrust_sim = None
    F_body_sim = None
    F_world_sim = None
    F_world_ref_sim = None
    admm_primal_hist = None
    admm_dual_hist = None
    rot_err_hist = None
    waypoint_stage_indices = None
    N_sim = None
    
    admm_outer_hist = []  # ADMM 外层迭代历史
    admm_trajectory_history = []  # 记录每次 ADMM 迭代的轨迹
    # 记录最优 ADMM 迭代（按终端任务质量），避免“最后一次迭代反而变差”
    use_best_admm_iter_for_tracking = True
    best_admm_score = np.inf
    best_admm_snapshot = None
    
    # 全局变量：保存障碍物信息供可视化使用
    global_obstacles = []
    
    # ========== 定义障碍物（在 ADMM 循环之前，确保 tracker 和 DDP 都能使用）==========
    use_collision_constraints = True if not EXPERIMENT_MODE_DISABLE_OBSTACLES else False
    if use_collision_constraints:
        global_obstacles = [
            # 示例障碍物：可以根据实际需求添加
            # 增加 safety_margin 以确保更安全的避障
            # {'center': [0.15, 0.0, 1.0], 'radius': 0.1, 'safety_margin': 0.03},  # 减小 safety_margin 以允许更接近
            # {'center': [0.0, 0.15, 1.5], 'radius': 0.1, 'safety_margin': 0.03},  # 减小 safety_margin 以允许更接近
            # {'center': [0.0, 0.15, 0.5], 'radius': 0.1, 'safety_margin': 0.03},  # 减小 safety_margin 以允许更接近
            {'center': [0., 0.0, 0.5], 'radius': 0.4, 'safety_margin': 0.03},  # 减小 safety_margin 以允许更接近
            {'center': [0.15, 0.0, 1.0], 'radius': 0.1, 'safety_margin': 0.03},  # 减小 safety_margin 以允许更接近
        ]
    else:
        global_obstacles = []
    
    # 规划层使用略微膨胀后的障碍物，避免 DDP 软约束导致的毫米级参考轨迹穿透
    planning_collision_margin_extra = 0.08  # 减少以允许轨迹更接近障碍物
    planning_obstacles = []
    for obs in global_obstacles:
        obs_plan = dict(obs)
        obs_plan["safety_margin"] = float(obs.get("safety_margin", 0.0)) + planning_collision_margin_extra
        planning_obstacles.append(obs_plan)

    # 更新 tracker 的障碍物（如果 tracker 已经初始化，需要更新它）
    if 'tracker' in locals():
        tracker.obstacles = global_obstacles.copy()
    
    preview_steps = 25
    # 中间航点减速窗口：在航点前后窗口内将参考速度逐步压到0，减少中段冲击误差
    waypoint_slow_window_s = 1.0
    waypoint_slow_window_steps = max(1, int(np.round(waypoint_slow_window_s / dt)))
    # 第一个航点的减速窗口更大，以便更精确地到达
    waypoint_slow_window_s_first = 1.0  # 与普通航点相同
    waypoint_slow_window_steps_first = max(1, int(np.round(waypoint_slow_window_s_first / dt)))
    # 中间航点的减速窗口也增大
    waypoint_slow_window_s_middle = 1.0  # 与普通航点相同
    waypoint_slow_window_steps_middle = max(1, int(np.round(waypoint_slow_window_s_middle / dt)))
    # 提高航点拉取增益，特别是最后一个航点，确保终端精度
    waypoint_pull_gain_k = 0.75  # 从0.55提高到0.75，增强终端拉取
    waypoint_pull_gain_next = 0.60  # 从0.40提高到0.60
    # 第一个航点的拉取增益更大
    waypoint_pull_gain_k_first = 0.75  # 从0.55提高到0.75
    # 中间航点的拉取增益也增大
    waypoint_pull_gain_k_middle = 0.75  # 从0.55提高到0.75
    print(
        f"Waypoint slowdown window: {waypoint_slow_window_s:.1f}s "
        f"({waypoint_slow_window_steps} steps around each waypoint)"
    )
    
    print(f"\n=== ADMM+DDP Framework ===")
    print(f"  ADMM iterations: {admm_iters}")
    print(f"  ADMM penalty parameter (rho): {admm_rho}")
    print(f"  Allocation matrix shape: {A_alloc.shape}")
    
    for admm_it in range(admm_iters):
        print(f"\n=== ADMM Iteration {admm_it + 1}/{admm_iters} ===")
        
        # ========== X-update (DDP子问题) ==========
        # 优化理想轨迹 X_ref, U_ref
        # 
        # ADMM关键：使用上一次T-update（QP）的结果作为DDP的初始猜测
        # - 第一次迭代：使用默认初始猜测
        # - 后续迭代：使用上一次QP得到的T，计算出A@T - λ/ρ，作为控制初始猜测
        #
        print("  [X-update] Running DDP to optimize trajectory...")
        
        # 准备初始猜测：使用上一次DDP的结果（而不是QP的结果）
        # 原因：DDP使用全向力模型，QP使用欠驱动模型，两者动力学不一致
        # 使用QP的T前向传播会导致初始猜测很差，DDP难以收敛
        xs_init_admm = None
        us_init_admm = None
        # 使用 mpc.horizon 而不是 horizon_plan，因为 mpc.solve() 期望的长度是 mpc.horizon
        current_mpc_horizon = mpc.horizon
        if admm_it > 0 and X_ref_prev is not None:  # 第一次迭代没有，使用默认初始猜测
            # 如果 mpc.horizon 改变了，需要扩展或截取 X_ref_prev 和 U_ref_prev
            prev_horizon = len(X_ref_prev) - 1
            if prev_horizon != current_mpc_horizon:
                # 扩展或截取 X_ref_prev
                if current_mpc_horizon > prev_horizon:
                    # 扩展：使用最后一个状态填充
                    X_ref_prev_extended = np.zeros((current_mpc_horizon + 1, 13))
                    X_ref_prev_extended[:len(X_ref_prev)] = X_ref_prev
                    if len(X_ref_prev) > 0:
                        X_ref_prev_extended[len(X_ref_prev):] = X_ref_prev[-1]
                    X_ref_prev = X_ref_prev_extended
                else:
                    # 截取
                    X_ref_prev = X_ref_prev[:current_mpc_horizon + 1]
                
                # 扩展或截取 U_ref_prev
                if U_ref_prev is not None:
                    if current_mpc_horizon > len(U_ref_prev):
                        # 扩展：使用最后一个控制填充
                        U_ref_prev_extended = np.zeros((current_mpc_horizon, 6))
                        U_ref_prev_extended[:len(U_ref_prev)] = U_ref_prev
                        if len(U_ref_prev) > 0:
                            U_ref_prev_extended[len(U_ref_prev):] = U_ref_prev[-1]
                        U_ref_prev = U_ref_prev_extended
                    else:
                        # 截取
                        U_ref_prev = U_ref_prev[:current_mpc_horizon]
            
            # 使用上一次DDP的状态轨迹作为状态初始猜测
            if len(X_ref_prev) == current_mpc_horizon + 1:
                xs_init_admm = [X_ref_prev[k].copy() for k in range(current_mpc_horizon + 1)]
            
            # 控制初始猜测：从上一次QP得到的T，计算对应的wrench
            # 但混合一些上一次DDP的U_ref，以保持连续性
            # 确保 T_admm 和 lambda_admm 的长度匹配
            if len(T_admm) != current_mpc_horizon:
                if len(T_admm) > current_mpc_horizon:
                    T_admm = T_admm[:current_mpc_horizon]
                else:
                    T_admm_new = np.zeros((current_mpc_horizon, 4))
                    T_admm_new[:len(T_admm)] = T_admm
                    if len(T_admm) > 0:
                        T_admm_new[len(T_admm):] = T_admm[-1]
                    T_admm = T_admm_new
            
            if len(lambda_admm) != current_mpc_horizon:
                if len(lambda_admm) > current_mpc_horizon:
                    lambda_admm = lambda_admm[:current_mpc_horizon]
                else:
                    lambda_admm_new = np.zeros((current_mpc_horizon, 6))
                    lambda_admm_new[:len(lambda_admm)] = lambda_admm
                    if len(lambda_admm) > 0:
                        lambda_admm_new[len(lambda_admm):] = lambda_admm[-1]
                    lambda_admm = lambda_admm_new
            
            if len(T_admm) == current_mpc_horizon and U_ref_prev is not None:
                wrench_from_T_prev = (A_alloc @ T_admm.T).T  # (N, 6) body frame
                # ADMM目标：U_ref_body 应该接近 A@T - λ/ρ（都在 body frame）
                target_wrench_init = wrench_from_T_prev - lambda_admm / admm_rho  # (N, 6) body frame
                # 混合：70%上一次DDP的U_ref_body + 30%从QP得到的wrench
                # 需要将 U_ref_prev (world frame) 转换到 body frame
                U_ref_prev_body = np.zeros_like(U_ref_prev)
                if len(X_ref_prev) == current_mpc_horizon + 1:  # X_ref_prev 比 U_ref_prev 多一个点
                    for k in range(current_mpc_horizon):
                        q_ref_k = X_ref_prev[k, 3:7]
                        q_ref_norm = np.linalg.norm(q_ref_k)
                        if (not np.isfinite(q_ref_norm)) or q_ref_norm < 1e-9:
                            q_ref_use = np.array([0.0, 0.0, 0.0, 1.0])
                        else:
                            q_ref_use = q_ref_k / q_ref_norm
                        R_ref_k = pin.Quaternion(q_ref_use[3], q_ref_use[0], q_ref_use[1], q_ref_use[2]).toRotationMatrix()
                        U_ref_prev_body[k, 0:3] = R_ref_k.T @ U_ref_prev[k, 0:3]
                        U_ref_prev_body[k, 3:6] = U_ref_prev[k, 3:6]
                else:
                    U_ref_prev_body = U_ref_prev.copy()  # 兜底
                
                alpha_warm = 0.3
                if len(U_ref_prev_body) == current_mpc_horizon and len(target_wrench_init) == current_mpc_horizon:
                    us_init_admm = [
                        (1.0 - alpha_warm) * U_ref_prev_body[k] + alpha_warm * target_wrench_init[k]
                        for k in range(current_mpc_horizon)
                    ]
                elif len(target_wrench_init) == current_mpc_horizon:
                    us_init_admm = [target_wrench_init[k].copy() for k in range(current_mpc_horizon)]
                print(f"  [X-update] Using warm-start: X from prev DDP, U from prev DDP+QP mix (body frame)")
            else:
                # 如果没有T，使用上一次DDP的U_ref（需要转换到 body frame）
                if U_ref_prev is not None and len(U_ref_prev) == current_mpc_horizon:
                    # 将 U_ref_prev (world frame) 转换到 body frame
                    U_ref_prev_body = np.zeros_like(U_ref_prev)
                    if X_ref_prev is not None and len(X_ref_prev) == current_mpc_horizon + 1:
                        for k in range(current_mpc_horizon):
                            q_ref_k = X_ref_prev[k, 3:7]
                            q_ref_norm = np.linalg.norm(q_ref_k)
                            if (not np.isfinite(q_ref_norm)) or q_ref_norm < 1e-9:
                                q_ref_use = np.array([0.0, 0.0, 0.0, 1.0])
                            else:
                                q_ref_use = q_ref_k / q_ref_norm
                            R_ref_k = pin.Quaternion(q_ref_use[3], q_ref_use[0], q_ref_use[1], q_ref_use[2]).toRotationMatrix()
                            U_ref_prev_body[k, 0:3] = R_ref_k.T @ U_ref_prev[k, 0:3]
                            U_ref_prev_body[k, 3:6] = U_ref_prev[k, 3:6]
                    else:
                        U_ref_prev_body = U_ref_prev.copy()  # 兜底
                    us_init_admm = [U_ref_prev_body[k].copy() for k in range(current_mpc_horizon)]
                    print(f"  [X-update] Using warm-start: X and U from prev DDP (body frame)")
        
        # 规划层使用膨胀后的障碍物；跟踪层仍使用原障碍物
        obstacles = planning_obstacles.copy()
        
        # 传递ADMM参数给DDP，让DDP在优化时考虑QP的约束
        try:
            solver, _ = mpc.solve(
                x0, xdes_list,
                max_iters=200,  # 从120增加到200，确保DDP充分收敛
                Rdes_list=Rdes_list,
                use_multiple_shooting=True,
                dt_list=dt_list if USE_TIME_FREE_OPTIMIZATION else None,  # 传入每段的 dt
                arrival_times=arrival_times,
                steps_per_segment=steps_per_segment,  # N 保持不变
                terminal_velocity_zero=True,
                # 大幅提高终端速度约束权重，确保参考轨迹终端速度接近0
                terminal_vel_weight_mult=10.0,  # 从300提高到1000，强制终端速度为零
                terminal_omega_weight_mult=50.0,  # 从400提高到500，强制终端角速度为零
                xs_init=xs_init_admm,  # 使用上一次DDP的状态轨迹
                us_init=us_init_admm,   # 使用上一次DDP+QP混合的控制初始猜测
                T_admm=T_admm if admm_it > 0 else None,  # 传递QP的T
                lambda_admm=lambda_admm if admm_it > 0 else None,  # 传递拉格朗日乘数
                admm_rho=admm_rho if admm_it > 0 else None,  # 传递ADMM惩罚参数
                A_alloc=A_alloc if admm_it > 0 else None,  # 传递分配矩阵
                obstacles=obstacles if len(obstacles) > 0 else None,  # 传递障碍物
                collision_weight=5000.0,  # 减少以允许轨迹更接近障碍物（从2000000减少到500000）
            )
        except Exception as e:
            print(f"  [ERROR] DDP solve failed: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        X_ref = np.array(solver.results.xs.tolist())
        U_ref = np.array(solver.results.us.tolist())  # (N, 6): [Fx, Fy, Fz, Mx, My, Mz]
        # 计算实际总时间（如果使用 dt_list）
        if USE_TIME_FREE_OPTIMIZATION and dt_list is not None:
            actual_traj_time = sum(steps_per_segment[i] * dt_list[i] for i in range(len(dt_list)))
            print(f"  [X-update] Generated trajectory: {len(X_ref)} steps ({actual_traj_time:.2f}s, dt_list used)")
        else:
            print(f"  [X-update] Generated trajectory: {len(X_ref)} steps ({len(X_ref)*dt:.2f}s)")
        
        # 保存当前DDP的结果，用于下一次迭代的warm-start
        X_ref_prev = X_ref.copy()
        U_ref_prev = U_ref.copy()
        
        # 注意：现在ADMM惩罚项已经直接包含在DDP的代价函数中了
        # 所以不需要后处理混合，DDP在优化时已经考虑了QP的约束
        # 这实现了真正的ADMM：DDP和QP通过拉格朗日乘数λ耦合
        
        # 记录当前迭代的轨迹（在 T-update 之前，先保存 X_ref, U_ref）
        X_ref_iter = X_ref.copy()
        U_ref_iter = U_ref.copy()
        
        # ========== T-update (QP子问题) ==========
        # 固定 U_ref，优化推力分配 T
        # min_T ||A@T - (U_ref + λ/ρ)||^2 + w_smooth * ||T - T_prev||^2
        # s.t. T_min <= T <= T_max
        #      [未来可扩展：碰撞约束、安全区域约束等]
        print("  [T-update] Solving QP for thrust allocation...")
        N = len(U_ref)
        
        # 确保 lambda_admm 和 T_admm 的长度与 U_ref 匹配
        if len(lambda_admm) != N:
            print(f"  [T-update] Warning: lambda_admm length ({len(lambda_admm)}) != U_ref length ({N})")
            if len(lambda_admm) > N:
                lambda_admm = lambda_admm[:N]
            else:
                # 扩展 lambda_admm
                lambda_admm_new = np.zeros((N, 6))
                lambda_admm_new[:len(lambda_admm)] = lambda_admm
                if len(lambda_admm) > 0:
                    lambda_admm_new[len(lambda_admm):] = lambda_admm[-1]
                lambda_admm = lambda_admm_new
        
        if len(T_admm) != N:
            print(f"  [T-update] Warning: T_admm length ({len(T_admm)}) != U_ref length ({N})")
            if len(T_admm) > N:
                T_admm = T_admm[:N]
            else:
                # 扩展 T_admm
                T_admm_new = np.zeros((N, 4))
                T_admm_new[:len(T_admm)] = T_admm
                if len(T_admm) > 0:
                    T_admm_new[len(T_admm):] = T_admm[-1]
                T_admm = T_admm_new
        
        T_new = np.zeros((N, 4))
        w_smooth = 0.5  # 推力平滑权重
        
        # ========== 修复：将 U_ref (world frame) 转换到 body frame 与 A_alloc 对齐 ==========
        # U_ref 是 DDP 输出的 world frame 力（全向力模型）
        # A_alloc 是 body frame 的分配矩阵
        # 需要将 U_ref 的力部分转换到 body frame：U_ref_body[0:3] = R_ref^T @ U_ref[0:3]
        # 力矩部分已经是 body frame，不需要转换
        U_ref_body = np.zeros_like(U_ref)  # (N, 6)
        for k in range(N):
            if k < len(X_ref):
                q_ref_k = X_ref[k, 3:7]
                q_ref_norm = np.linalg.norm(q_ref_k)
                if (not np.isfinite(q_ref_norm)) or q_ref_norm < 1e-9:
                    q_ref_use = np.array([0.0, 0.0, 0.0, 1.0])
                else:
                    q_ref_use = q_ref_k / q_ref_norm
                R_ref_k = pin.Quaternion(q_ref_use[3], q_ref_use[0], q_ref_use[1], q_ref_use[2]).toRotationMatrix()
                # 力部分：world frame -> body frame
                U_ref_body[k, 0:3] = R_ref_k.T @ U_ref[k, 0:3]
                # 力矩部分：已经是 body frame，直接复制
                U_ref_body[k, 3:6] = U_ref[k, 3:6]
            else:
                # 安全兜底：使用最后一个参考姿态
                if len(X_ref) > 0:
                    q_ref_k = X_ref[-1, 3:7]
                    q_ref_norm = np.linalg.norm(q_ref_k)
                    if (not np.isfinite(q_ref_norm)) or q_ref_norm < 1e-9:
                        q_ref_use = np.array([0.0, 0.0, 0.0, 1.0])
                    else:
                        q_ref_use = q_ref_k / q_ref_norm
                    R_ref_k = pin.Quaternion(q_ref_use[3], q_ref_use[0], q_ref_use[1], q_ref_use[2]).toRotationMatrix()
                    U_ref_body[k, 0:3] = R_ref_k.T @ U_ref[k, 0:3]
                    U_ref_body[k, 3:6] = U_ref[k, 3:6]
                else:
                    U_ref_body[k] = U_ref[k]
        
        # 目标：U_ref_body + λ/ρ 应该等于 A@T（现在都在 body frame）
        target_wrench = U_ref_body + lambda_admm / admm_rho  # (N, 6)
        
        # 这里把原来的凸 QP + OSQP，改成「优先用 SLSQP 解 QCQP」，失败时再回退到 OSQP 线性 QP
        print("  [T-update] Using SLSQP (QCQP-only, no OSQP fallback)")
        
        for k in range(N):
            # 每步的 QP / QCQP
            u_ref_k = target_wrench[k]  # (6,) body frame wrench
            T_prev_k = T_admm[k] if k == 0 else T_new[k-1]
            
            # 标准形式：min_T 0.5 * T^T H T + g^T T
            H = A_alloc.T @ A_alloc + w_smooth * np.eye(4)
            g = -(A_alloc.T @ u_ref_k + w_smooth * T_prev_k)
            T0 = np.clip(T_prev_k.copy(), tracker.thrust_min, tracker.thrust_max)
            
            bounds = [(tracker.thrust_min, tracker.thrust_max)] * 4
            
            def obj_T(T):
                T = np.asarray(T)
                return 0.5 * float(T.T @ H @ T) + float(g.T @ T)
            
            def obj_T_grad(T):
                T = np.asarray(T)
                return H @ T + g
            
            # ========= 移除外层 T-update 的 QCQP 碰撞约束，避免与内层 QP 和参考推开重复 =========
            # 碰撞约束已经在以下地方处理：
            # 1. DDP 规划层（软约束）
            # 2. 跟踪层 QP/SOCP（硬约束）
            # 3. 参考轨迹推开（软约束）
            # 外层 T-update 不再添加碰撞约束，先让 ADMM 数值稳定
            cons = []
            
            use_slsqp = True
            T_k = T0.copy()
            try:
                res = minimize(
                    obj_T,
                    T0,
                    jac=obj_T_grad,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=cons if len(cons) > 0 else None,
                    options={"maxiter": 60, "ftol": 1e-6, "disp": False},
                )
                if res.success and np.all(np.isfinite(res.x)):
                    T_k = np.clip(res.x, tracker.thrust_min, tracker.thrust_max)
                else:
                    if k == 0:
                        print(
                            f"  [T-update] SLSQP not converged at step {k}, message={getattr(res, 'message', 'unknown')}"
                        )
                    use_slsqp = False
            except Exception as e:
                if k == 0:
                    print(f"  [T-update] SLSQP exception at step {k}: {e}")
                use_slsqp = False
            
            # SLSQP 失败时，使用上一次的值（不再回退到 OSQP，强制使用 QCQP 硬约束）
            if not use_slsqp:
                if k == 0:
                    print(f"  [T-update] SLSQP failed at step {k}, using previous value (QCQP-only mode, no OSQP fallback)")
                T_k = np.clip(T0, tracker.thrust_min, tracker.thrust_max)
            
            T_new[k] = T_k
        
        T_admm = T_new.copy()
        wrench_from_T = (A_alloc @ T_admm.T).T  # (N, 6) body frame wrench
        
        # 记录当前迭代的完整轨迹（包括 T）
        admm_trajectory_history.append({
            "iter": admm_it + 1,
            "X_ref": X_ref_iter.copy(),
            "U_ref": U_ref_iter.copy(),
            "T": T_admm.copy(),
            "wrench_from_T": wrench_from_T.copy(),
        })
        
        # ========== 拉格朗日乘数更新 ==========
        # λ = λ + ρ * (U_ref_body - A@T)  （现在都在 body frame）
        residual = U_ref_body - wrench_from_T  # (N, 6)
        lambda_admm = lambda_admm + admm_rho * residual
        
        # ========== 计算 ADMM 残差 ==========
        primal_res = np.linalg.norm(residual, axis=1)  # (N,)
        # 对偶残差：ρ * ||A @ (T_new - T_old)||，衡量 T 的变化
        if admm_it > 0 and len(T_admm_prev) == len(T_admm):
            T_change = T_admm - T_admm_prev
            wrench_change = (A_alloc @ T_change.T).T  # (N, 6)
            dual_res = admm_rho * np.linalg.norm(wrench_change, axis=1)  # (N,)
        else:
            dual_res = np.zeros(N)  # 第一次迭代，没有 T_old
        
        primal_norm = np.mean(primal_res)
        dual_norm = np.mean(dual_res) if np.all(np.isfinite(dual_res)) else 0.0
        
        print(f"  [ADMM] Primal residual (mean): {primal_norm:.6f}")
        print(f"  [ADMM] Dual residual (mean): {dual_norm:.6f}")
        
        admm_outer_hist.append({
            "iter": admm_it + 1,
            "primal": float(primal_norm),
            "dual": float(dual_norm),
        })

        # ========== 终端质量评估（用于挑选最佳迭代） ==========
        # 这里不盲信“最后一轮”，而是按任务指标挑最优：
        # 航点位置误差 + 终端速度 + ADMM一致性残差
        wp_state_indices_curr = np.cumsum(steps_per_segment).astype(int)
        wp_state_indices_curr = np.clip(wp_state_indices_curr, 0, len(X_ref) - 1)
        wp_pos_errs_curr = []
        for wp_i, wp_idx in enumerate(wp_state_indices_curr):
            p_curr_wp = X_ref[int(wp_idx), 0:3]
            p_des_wp = desired_points[wp_i]["position"]
            wp_pos_errs_curr.append(float(np.linalg.norm(p_curr_wp - p_des_wp)))
        wp_err_mean_curr = float(np.mean(wp_pos_errs_curr)) if len(wp_pos_errs_curr) > 0 else 0.0
        term_idx_curr = int(wp_state_indices_curr[-1]) if len(wp_state_indices_curr) > 0 else (len(X_ref) - 1)
        term_v_curr = float(np.linalg.norm(X_ref[term_idx_curr, 7:10]))
        term_w_curr = float(np.linalg.norm(X_ref[term_idx_curr, 10:13]))
        quality_score = wp_err_mean_curr + 0.2 * term_v_curr + 0.1 * term_w_curr + 0.05 * primal_norm
        print(
            f"  [ADMM] Quality score={quality_score:.6f} "
            f"(wp={wp_err_mean_curr:.4f}, |vT|={term_v_curr:.4f}, |wT|={term_w_curr:.4f})"
        )
        if quality_score < best_admm_score:
            best_admm_score = quality_score
            best_admm_snapshot = {
                "iter": admm_it + 1,
                "X_ref": X_ref.copy(),
                "U_ref": U_ref.copy(),
                "T_admm": T_admm.copy(),
            }
        
        # 保存当前 T_admm 作为下一次迭代的 T_admm_prev（用于计算对偶残差）
        T_admm_prev = T_admm.copy()
        
        # 收敛检查
        if primal_norm < admm_abs_tol and dual_norm < admm_abs_tol:
            print(f"  [ADMM] Converged at iteration {admm_it + 1}")
            break
    
    
    # ========== 用 ADMM 结果进行跟踪仿真（仅最后一轮） ==========
    if admm_iters > 0:
        if use_best_admm_iter_for_tracking and best_admm_snapshot is not None:
            X_ref = best_admm_snapshot["X_ref"].copy()
            U_ref = best_admm_snapshot["U_ref"].copy()
            T_admm = best_admm_snapshot["T_admm"].copy()
            print(
                f"\n[Tracking] Select best ADMM iterate for rollout: "
                f"iter={best_admm_snapshot['iter']}, score={best_admm_score:.6f}"
            )
        print(f"\n[Tracking] Running simulation with final ADMM solution...")
        # 如果为 True，则使用 ADMM 推力直接积分（会绕过低层跟踪器）
        # 该模式通常会导致 XY 方向跟踪失效，因为推力分配并不包含“倾斜生成水平力”的闭环
        use_admm_thrust_for_sim = False
        # 确保 X_ref 和 U_ref 的长度匹配
        # X_ref 应该有 horizon_plan + 1 个状态（包含初始状态）
        # U_ref 应该有 horizon_plan 个控制输入
        if len(X_ref) != len(U_ref) + 1:
            print(f"  [Warning] X_ref length ({len(X_ref)}) != U_ref length + 1 ({len(U_ref) + 1})")
            # 调整：如果 X_ref 太短，用最后一个状态填充；如果太长，截断
            if len(X_ref) < len(U_ref) + 1:
                # 扩展 X_ref
                X_ref_extended = np.zeros((len(U_ref) + 1, 13))
                X_ref_extended[:len(X_ref)] = X_ref
                if len(X_ref) > 0:
                    X_ref_extended[len(X_ref):] = X_ref[-1]
                X_ref = X_ref_extended
            else:
                # 截断 X_ref
                X_ref = X_ref[:len(U_ref) + 1]
        
        N_sim = len(U_ref)
        X_sim = np.zeros((N_sim + 1, 13))
        X_sim[0] = x0
        U_thrust_sim = np.zeros((N_sim, 4))
        F_body_sim = np.zeros((N_sim, 3))
        F_world_sim = np.zeros((N_sim, 3))
        F_world_ref_sim = np.zeros((N_sim, 3))
        admm_primal_hist = np.zeros(N_sim)
        admm_dual_hist = np.zeros(N_sim)
        # 姿态误差历史（SE(3) log map）
        rot_err_hist = np.zeros(N_sim)
        # 航点索引使用“状态时刻”索引：范围 [0, N_sim]，对应 X_sim 的索引
        waypoint_stage_indices = np.cumsum(steps_per_segment).astype(int)
        waypoint_stage_indices = np.clip(waypoint_stage_indices, 0, N_sim)

        # 末段制动窗口：缩短到6秒，更早开始收敛到终端位置，提高精度
        terminal_brake_steps = max(1, int(np.round(10.0 / dt)))  # 从6秒增加到10秒，加强终端约束
        x_terminal_ref = X_ref[-1].copy()

        # 添加进度输出
        progress_interval = max(1, N_sim // 20)  # 每5%输出一次进度
        print(f"  [Tracking] Starting simulation for {N_sim} steps...")
        
        for k in range(N_sim):
            # 进度输出
            if k % progress_interval == 0 or k == N_sim - 1:
                progress_pct = (k + 1) / N_sim * 100
                print(f"  [Tracking] Progress: {k+1}/{N_sim} ({progress_pct:.1f}%)", end='\r')
            
            # 确保索引在有效范围内
            k_safe = min(k, len(X_ref) - 1)
            x_ref_k = X_ref[k_safe].copy()
            k_next_idx = min(k + preview_steps, len(X_ref) - 1)
            x_ref_next = X_ref[k_next_idx].copy()

            # 航点窗口内减速：中间航点也执行"接近零速"的软约束
            slow_scale_k = 1.0
            slow_scale_next = 1.0
            for wp_i, wp_idx in enumerate(waypoint_stage_indices):
                # 根据航点类型选择不同的减速窗口和拉取增益
                is_first_waypoint = (wp_i == 0)
                is_middle_waypoint = (len(waypoint_stage_indices) > 2 and wp_i not in (0, len(waypoint_stage_indices) - 1))
                
                if is_first_waypoint:
                    window_steps = waypoint_slow_window_steps_first
                    pull_gain = waypoint_pull_gain_k_first
                elif is_middle_waypoint:
                    window_steps = waypoint_slow_window_steps_middle
                    pull_gain = waypoint_pull_gain_k_middle
                else:
                    window_steps = waypoint_slow_window_steps
                    pull_gain = waypoint_pull_gain_k
                
                dist_k = abs(k - int(wp_idx))
                if dist_k <= window_steps:
                    local_scale_k = (dist_k / window_steps) ** 1.5
                    slow_scale_k = min(slow_scale_k, local_scale_k)
                    beta_k = 1.0 - local_scale_k
                    # 轻微拉向航点位置，避免高速掠过航点
                    x_ref_k[0:3] = (
                        (1.0 - pull_gain * beta_k) * x_ref_k[0:3]
                        + (pull_gain * beta_k) * desired_points[wp_i]["position"]
                    )

                dist_next = abs(int(k_next_idx) - int(wp_idx))
                if dist_next <= window_steps:
                    local_scale_next = (dist_next / window_steps) ** 1.5
                    slow_scale_next = min(slow_scale_next, local_scale_next)
                    beta_next = 1.0 - local_scale_next
                    x_ref_next[0:3] = (
                        (1.0 - waypoint_pull_gain_next * beta_next) * x_ref_next[0:3]
                        + (waypoint_pull_gain_next * beta_next) * desired_points[wp_i]["position"]
                    )

            x_ref_k[7:10] *= slow_scale_k
            x_ref_k[10:13] *= slow_scale_k
            x_ref_next[7:10] *= slow_scale_next
            x_ref_next[10:13] *= slow_scale_next

            if k >= N_sim - terminal_brake_steps:
                alpha = (k - (N_sim - terminal_brake_steps) + 1) / terminal_brake_steps
                alpha = float(np.clip(alpha, 0.0, 1.0))
                # 末段位置向终端点收敛，速度/角速度逐步衰减到0
                # 使用更强的衰减函数（平方），确保终端速度更快收敛到0
                alpha_squared = alpha * alpha  # 平方衰减，末端更快收敛
                x_ref_k[0:3] = (1.0 - alpha_squared) * x_ref_k[0:3] + alpha_squared * x_terminal_ref[0:3]
                x_ref_next[0:3] = (1.0 - alpha_squared) * x_ref_next[0:3] + alpha_squared * x_terminal_ref[0:3]
                # 速度衰减：使用更强的衰减（双重平方），确保终端速度更快收敛到0
                vel_decay = (1.0 - alpha_squared) * (1.0 - alpha_squared)  # 双重平方衰减
                x_ref_k[7:10] *= vel_decay
                x_ref_next[7:10] *= vel_decay
                x_ref_k[10:13] *= vel_decay
                x_ref_next[10:13] *= vel_decay

            # 确保所有数组访问都在有效范围内
            k_u_safe = min(k, len(U_ref) - 1)
            k_t_safe = min(k, len(T_admm) - 1)
            k_p_safe = min(k, len(primal_res) - 1)
            k_d_safe = min(k, len(dual_res) - 1)
            
            # 选择是否使用外部推力（ADMM）进行积分
            T_external = T_admm[k_t_safe] if use_admm_thrust_for_sim else None
            (
                X_sim[k+1],
                U_thrust_sim[k],
                F_body_sim[k],
                F_world_sim[k],
                F_world_ref_sim[k],
                admm_primal_hist[k],
                admm_dual_hist[k],
            ) = tracker.step(X_sim[k], x_ref_k, x_ref_next, U_ref[k_u_safe], 
                             X_ref_global=X_ref, k_global=k,
                             T_external=T_external)
            
            # 记录推力（与积分使用的推力一致）
            T_used = T_admm[k_t_safe] if use_admm_thrust_for_sim else U_thrust_sim[k]
            wrench_k = A_alloc @ T_used
            F_body_sim[k] = np.array([0.0, 0.0, wrench_k[2]])
            k_sim_safe = min(k + 1, len(X_sim) - 1)
            R_curr = pin.Quaternion(X_sim[k_sim_safe, 6], X_sim[k_sim_safe, 3], 
                                    X_sim[k_sim_safe, 4], X_sim[k_sim_safe, 5]).toRotationMatrix()
            F_world_sim[k] = R_curr @ F_body_sim[k]
            F_world_ref_sim[k] = U_ref[k_u_safe, 0:3]  # 理想 world force
            if use_admm_thrust_for_sim:
                admm_primal_hist[k] = primal_res[k_p_safe] if k_p_safe < len(primal_res) else 0.0
                admm_dual_hist[k] = dual_res[k_d_safe] if k_d_safe < len(dual_res) else 0.0

            # 计算当前时刻姿态误差（相对于参考轨迹）
            # 确保索引在有效范围内
            k_ref_safe = min(k, len(X_ref) - 1)
            k_sim_safe = min(k + 1, len(X_sim) - 1)
            q_sim = X_sim[k_sim_safe, 3:7] / max(np.linalg.norm(X_sim[k_sim_safe, 3:7]), 1e-9)
            q_ref = X_ref[k_ref_safe, 3:7] / max(np.linalg.norm(X_ref[k_ref_safe, 3:7]), 1e-9)
            R_sim = pin.Quaternion(q_sim[3], q_sim[0], q_sim[1], q_sim[2]).toRotationMatrix()
            R_ref = pin.Quaternion(q_ref[3], q_ref[0], q_ref[1], q_ref[2]).toRotationMatrix()
            R_err = R_ref.T @ R_sim
            try:
                rot_err_vec = pin.log3(R_err)
                rot_err_hist[k] = np.linalg.norm(rot_err_vec)
            except Exception:
                rot_err_hist[k] = 0.0
        
        # 完成进度输出
        print(f"  [Tracking] Progress: {N_sim}/{N_sim} (100.0%) - Simulation completed!")

    # ADMM 迭代总结
    print("\n=== ADMM Iteration Summary ===")
    for item in admm_outer_hist:
        print(
            f"  Iter {item['iter']}: primal_res={item['primal']:.6f}, dual_res={item['dual']:.6f}"
        )
    
    # ========== 打印每次 ADMM 迭代的轨迹 ==========
    print("\n" + "="*80)
    print("=== ADMM Trajectory History (每次迭代的轨迹对比) ===")
    print("="*80)
    
    if len(admm_trajectory_history) > 0:
        # 选择几个关键时间点进行对比
        traj_len = len(admm_trajectory_history[0]["X_ref"])
        sample_steps = [0, traj_len // 4, traj_len // 2, 3 * traj_len // 4, traj_len - 1]
        sample_steps = [int(s) for s in sample_steps]
        sample_steps = [s for s in sample_steps if 0 <= s < traj_len]
        
        print(f"\n关键时间点对比 (共 {len(sample_steps)} 个采样点):")
        print("-" * 80)
        
        for step_idx in sample_steps:
            t_step = step_idx * dt
            print(f"\n时间点 t={t_step:.2f}s (step {step_idx}):")
            print("  Iter | 位置 (x,y,z) [m]        | 速度 |v| [m/s] | 推力总和 [N] | Wrench误差 [N]")
            print("  " + "-" * 75)
            
            for traj_data in admm_trajectory_history:
                iter_num = traj_data["iter"]
                X = traj_data["X_ref"]
                U = traj_data["U_ref"]
                T = traj_data["T"]
                wrench_T = traj_data["wrench_from_T"]
                
                if step_idx < len(X) and step_idx < len(T) and step_idx < len(U):
                    pos = X[step_idx, 0:3]
                    vel = X[step_idx, 7:10]
                    vel_mag = np.linalg.norm(vel)
                    thrust_sum = np.sum(T[step_idx])
                    wrench_err = np.linalg.norm(U[step_idx] - wrench_T[step_idx])
                    
                    print(
                        f"  {iter_num:4d} | "
                        f"[{pos[0]:6.3f},{pos[1]:6.3f},{pos[2]:6.3f}] | "
                        f"{vel_mag:6.3f} | "
                        f"{thrust_sum:10.3f} | "
                        f"{wrench_err:12.6f}"
                    )
        
        # 统计信息：每次迭代的轨迹特征
        print("\n" + "-" * 80)
        print("每次迭代的轨迹统计:")
        print("  Iter | 轨迹长度 [m] | 最大速度 [m/s] | 平均推力 [N] | 最大推力 [N] | 平均wrench误差 [N] | ISJ [m^2/s^5]")
        print("  " + "-" * 75)
        
        for traj_data in admm_trajectory_history:
            iter_num = traj_data["iter"]
            X = traj_data["X_ref"]
            U = traj_data["U_ref"]
            T = traj_data["T"]
            wrench_T = traj_data["wrench_from_T"]
            
            # 计算轨迹长度（累计路径长度）
            positions = X[:, 0:3]
            path_length = 0.0
            for i in range(1, len(positions)):
                path_length += np.linalg.norm(positions[i] - positions[i-1])
            
            # 最大速度
            velocities = X[:, 7:10]
            vel_mags = np.linalg.norm(velocities, axis=1)
            max_vel = np.max(vel_mags)
            
            # 推力统计
            thrust_sums = np.sum(T, axis=1)
            avg_thrust = np.mean(thrust_sums)
            max_thrust = np.max(thrust_sums)
            
            # Wrench 误差
            wrench_errs = np.linalg.norm(U - wrench_T, axis=1)
            avg_wrench_err = np.mean(wrench_errs)
            smoothness = compute_trajectory_smoothness(X, dt)
            
            print(
                f"  {iter_num:4d} | "
                f"{path_length:12.3f} | "
                f"{max_vel:13.3f} | "
                f"{avg_thrust:12.3f} | "
                f"{max_thrust:12.3f} | "
                f"{avg_wrench_err:17.6f} | "
                f"{smoothness['isj']:12.4e}"
            )
        
        # 航点误差对比
        traj_len = len(admm_trajectory_history[0]["X_ref"])
        waypoint_stage_indices = np.cumsum(steps_per_segment).astype(int)
        waypoint_stage_indices = np.clip(waypoint_stage_indices, 0, traj_len - 1)
        
        print("\n" + "-" * 80)
        print("每次迭代在航点的位置误差:")
        print("  Iter | " + " | ".join([f"WP{i+1} [m]" for i in range(num_waypoints)]))
        print("  " + "-" * 75)
        
        for traj_data in admm_trajectory_history:
            iter_num = traj_data["iter"]
            X = traj_data["X_ref"]
            
            wp_errors = []
            for i, wp_idx in enumerate(waypoint_stage_indices):
                if wp_idx < len(X):
                    p_traj = X[wp_idx, 0:3]
                    p_des = desired_points[i]["position"]
                    err = np.linalg.norm(p_traj - p_des)
                    wp_errors.append(err)
                else:
                    wp_errors.append(0.0)
            
            wp_str = " | ".join([f"{err:8.4f}" for err in wp_errors])
            print(f"  {iter_num:4d} | {wp_str}")
    
    print("="*80 + "\n")

    # 简短打印：验证姿态变化会改变 world frame 力方向
    print("\nForce frame check (sample):")
    sample_ids = [0, N_sim // 3, 2 * N_sim // 3, N_sim - 1]
    for i in sample_ids:
        print(
            f"  k={i:4d}  F_body={np.array2string(F_body_sim[i], precision=3)}  "
            f"F_world={np.array2string(F_world_sim[i], precision=3)}  "
            f"F_ref_world={np.array2string(F_world_ref_sim[i], precision=3)}"
        )
        # 采样点的姿态误差
    print("\nOrientation error check (sample, desired from X_ref):")
    for i in sample_ids:
        t_i = i * dt
        # 找到最近的航点作为期望姿态（简化处理，实际应该插值）
        # 这里用参考轨迹的姿态作为期望（因为参考轨迹是DDP根据desired_points优化的）
        q_sim_i = X_sim[i+1, 3:7] / max(np.linalg.norm(X_sim[i+1, 3:7]), 1e-9)
        q_ref_i = X_ref[i, 3:7] / max(np.linalg.norm(X_ref[i, 3:7]), 1e-9)
        R_sim_i = pin.Quaternion(q_sim_i[3], q_sim_i[0], q_sim_i[1], q_sim_i[2]).toRotationMatrix()
        R_ref_i = pin.Quaternion(q_ref_i[3], q_ref_i[0], q_ref_i[1], q_ref_i[2]).toRotationMatrix()
        # 对于采样点，用参考轨迹姿态作为期望（因为不是航点时刻）
        R_des_i = R_ref_i
        R_err_i = R_des_i.T @ R_sim_i
        try:
            rot_err_vec_i = pin.log3(R_err_i)
            rot_err_i = np.linalg.norm(rot_err_vec_i)
        except Exception:
            rot_err_vec_i = np.zeros(3)
            rot_err_i = 0.0
        
        # 转换为欧拉角
        try:
            rpy_des_i = pin.rpy.matrixToRpy(R_des_i)
        except Exception:
            rpy_des_i = np.zeros(3)
        try:
            rpy_sim_i = pin.rpy.matrixToRpy(R_sim_i)
        except Exception:
            rpy_sim_i = np.zeros(3)
        
        print(
            f"  k={i:4d}  t={t_i:6.2f}s  err={rot_err_i:.4f} rad ({np.degrees(rot_err_i):.2f} deg)"
        )
        print(
            f"      Desired (RPY): roll={np.degrees(rpy_des_i[0]):7.2f} deg, "
            f"pitch={np.degrees(rpy_des_i[1]):7.2f} deg, yaw={np.degrees(rpy_des_i[2]):7.2f} deg"
        )
        print(
            f"      Actual (RPY):  roll={np.degrees(rpy_sim_i[0]):7.2f} deg, "
            f"pitch={np.degrees(rpy_sim_i[1]):7.2f} deg, yaw={np.degrees(rpy_sim_i[2]):7.2f} deg"
        )
        print(
            f"      Error:         roll={np.degrees(rot_err_vec_i[0]):7.2f} deg, "
            f"pitch={np.degrees(rot_err_vec_i[1]):7.2f} deg, yaw={np.degrees(rot_err_vec_i[2]):7.2f} deg"
        )
    print(
        f"\nADMM residuals: primal mean={admm_primal_hist.mean():.4e}, "
        f"final={admm_primal_hist[-1]:.4e}; dual mean={admm_dual_hist.mean():.4e}, "
        f"final={admm_dual_hist[-1]:.4e}"
    )
    # 量化跟踪误差
    pos_err = np.linalg.norm(X_sim[:-1, 0:3] - X_ref[:-1, 0:3], axis=1)
    print(
        f"Position tracking error: mean={pos_err.mean():.4f} m, "
        f"max={pos_err.max():.4f} m, final={pos_err[-1]:.4f} m"
    )
    smooth_ref = compute_trajectory_smoothness(X_ref, dt)
    smooth_sim = compute_trajectory_smoothness(X_sim, dt)
    print(
        "Trajectory smoothness (overall, lower is smoother): "
        f"ISJ_ref={smooth_ref['isj']:.4e}, ISJ_sim={smooth_sim['isj']:.4e}, "
        f"jerk_rms_ref={smooth_ref['jerk_rms']:.4f} m/s^3, "
        f"jerk_rms_sim={smooth_sim['jerk_rms']:.4f} m/s^3"
    )
    
    # ========== 碰撞检测 ==========
    if len(global_obstacles) > 0:
        print("\n" + "="*70)
        print("Collision Detection (仿真轨迹 vs 障碍物):")
        print("="*70)
        collision_detected = False
        max_penetration = 0.0
        collision_steps = []
        
        for k in range(len(X_sim)):
            p_k = X_sim[k, 0:3]
            for obs_idx, obs in enumerate(global_obstacles):
                center = np.array(obs['center'])
                radius = obs['radius']
                safety_margin = obs.get('safety_margin', 0.0)
                total_radius = radius + safety_margin
                
                dist_to_center = np.linalg.norm(p_k - center)
                penetration = total_radius - dist_to_center
                
                if penetration > 0:
                    collision_detected = True
                    max_penetration = max(max_penetration, penetration)
                    collision_steps.append((k, obs_idx, penetration, p_k, center))
        
        if collision_detected:
            print(f"  ❌ COLLISION DETECTED!")
            print(f"  Maximum penetration: {max_penetration:.4f} m")
            print(f"  Number of collision points: {len(collision_steps)}")
            print(f"  Collision details (first 5):")
            for idx, (k, obs_idx, pen, p_k, center) in enumerate(collision_steps[:5]):
                t_k = k * dt
                print(f"    Step {k:4d} (t={t_k:5.2f}s): "
                      f"penetration={pen:.4f} m, "
                      f"pos={np.array2string(p_k, precision=3)}, "
                      f"obs{obs_idx+1}_center={np.array2string(center, precision=3)}")
        else:
            print(f"  ✓ No collision detected")
        
        # 检查参考轨迹 X_ref 是否碰撞
        print("\nCollision Detection (参考轨迹 X_ref vs 障碍物):")
        ref_collision_detected = False
        ref_max_penetration = 0.0
        for k in range(len(X_ref)):
            p_k = X_ref[k, 0:3]
            for obs_idx, obs in enumerate(global_obstacles):
                center = np.array(obs['center'])
                radius = obs['radius']
                safety_margin = obs.get('safety_margin', 0.0)
                total_radius = radius + safety_margin
                
                dist_to_center = np.linalg.norm(p_k - center)
                penetration = total_radius - dist_to_center
                
                if penetration > 0:
                    ref_collision_detected = True
                    ref_max_penetration = max(ref_max_penetration, penetration)
        
        if ref_collision_detected:
            print(f"  ❌ REFERENCE TRAJECTORY COLLISION DETECTED!")
            print(f"  Maximum penetration: {ref_max_penetration:.4f} m")
            print(f"  → DDP 规划层没有避开障碍物，需要提高 collision_weight")
        else:
            print(f"  ✓ Reference trajectory is collision-free")
        
        print("="*70 + "\n")
    # 姿态跟踪误差统计（SE(3) log map）
    print(
        f"Orientation tracking error: mean={rot_err_hist.mean():.4f} rad ({np.degrees(rot_err_hist.mean()):.2f} deg), "
        f"max={rot_err_hist.max():.4f} rad ({np.degrees(rot_err_hist.max()):.2f} deg), "
        f"final={rot_err_hist[-1]:.4f} rad ({np.degrees(rot_err_hist[-1]):.2f} deg)"
    )
    # 每个航点时刻误差（按 arrival_times 对应时刻）
    wp_stage_indices = waypoint_stage_indices.copy()
    wp_errs = []
    wp_rot_errs = []
    print("\nWaypoint position errors at arrival times:")
    for i, idx in enumerate(wp_stage_indices):
        idx = int(np.clip(idx, 0, len(X_sim) - 1))
        p_sim = X_sim[idx, 0:3]
        p_des = desired_points[i]['position']
        err_i = float(np.linalg.norm(p_sim - p_des))
        wp_errs.append(err_i)
        # 期望姿态（从 desired_points，用户设定的）
        R_des_wp = desired_points[i]['rotation']
        # 真实姿态（从仿真）
        q_sim_wp = X_sim[idx, 3:7] / max(np.linalg.norm(X_sim[idx, 3:7]), 1e-9)
        R_actual_wp = pin.Quaternion(q_sim_wp[3], q_sim_wp[0], q_sim_wp[1], q_sim_wp[2]).toRotationMatrix()
        
        # 计算姿态误差：期望 vs 真实（不是参考轨迹 vs 真实）
        R_err_wp = R_des_wp.T @ R_actual_wp
        try:
            rot_err_vec_wp = pin.log3(R_err_wp)
            rot_err_wp = np.linalg.norm(rot_err_vec_wp)
        except Exception:
            rot_err_vec_wp = np.zeros(3)
            rot_err_wp = 0.0
        wp_rot_errs.append(rot_err_wp)
        
        # 转换为欧拉角（roll, pitch, yaw）以便打印
        try:
            rpy_des = pin.rpy.matrixToRpy(R_des_wp)  # [roll, pitch, yaw]
        except Exception:
            rpy_des = np.zeros(3)
        try:
            rpy_actual = pin.rpy.matrixToRpy(R_actual_wp)
        except Exception:
            rpy_actual = np.zeros(3)
        
        # 计算欧拉角差值（注意处理角度周期性）
        rpy_err = rpy_actual - rpy_des
        # 将角度差值归一化到 [-pi, pi]
        rpy_err = np.arctan2(np.sin(rpy_err), np.cos(rpy_err))
        
        print(
            f"  WP{i+1:02d}  t={arrival_times[i]:5.2f}s  pos_err={err_i:.4f} m  "
            f"rot_err={rot_err_wp:.4f} rad ({np.degrees(rot_err_wp):.2f} deg)"
        )
        print(
            f"      Desired orientation (RPY):  roll={np.degrees(rpy_des[0]):7.2f} deg, "
            f"pitch={np.degrees(rpy_des[1]):7.2f} deg, yaw={np.degrees(rpy_des[2]):7.2f} deg"
        )
        print(
            f"      Actual orientation (RPY):   roll={np.degrees(rpy_actual[0]):7.2f} deg, "
            f"pitch={np.degrees(rpy_actual[1]):7.2f} deg, yaw={np.degrees(rpy_actual[2]):7.2f} deg"
        )
        print(
            f"      Error components (RPY diff): roll={np.degrees(rpy_err[0]):7.2f} deg, "
            f"pitch={np.degrees(rpy_err[1]):7.2f} deg, yaw={np.degrees(rpy_err[2]):7.2f} deg"
        )
        # 世界坐标系表达的误差向量（同一相对旋转，不同表达坐标）
        try:
            rot_err_vec_wp_world = pin.log3(R_actual_wp @ R_des_wp.T)
        except Exception:
            rot_err_vec_wp_world = np.zeros(3)
        print(
            f"      Error (SO3 log, des frame):  roll={np.degrees(rot_err_vec_wp[0]):7.2f} deg, "
            f"pitch={np.degrees(rot_err_vec_wp[1]):7.2f} deg, yaw={np.degrees(rot_err_vec_wp[2]):7.2f} deg"
        )
        print(
            f"      Error (SO3 log, world):      roll={np.degrees(rot_err_vec_wp_world[0]):7.2f} deg, "
            f"pitch={np.degrees(rot_err_vec_wp_world[1]):7.2f} deg, yaw={np.degrees(rot_err_vec_wp_world[2]):7.2f} deg"
        )
    print(
        f"Waypoint error summary: mean={np.mean(wp_errs):.4f} m, "
        f"max={np.max(wp_errs):.4f} m, final={wp_errs[-1]:.4f} m"
    )
    print(
        f"Waypoint orientation error summary: mean={np.mean(wp_rot_errs):.4f} rad ({np.degrees(np.mean(wp_rot_errs)):.2f} deg), "
        f"max={np.max(wp_rot_errs):.4f} rad ({np.degrees(np.max(wp_rot_errs)):.2f} deg), "
        f"final={wp_rot_errs[-1]:.4f} rad ({np.degrees(wp_rot_errs[-1]):.2f} deg)"
    )

    # 末端速度检查（你要求最后一点速度为0）
    v_final_sim = X_sim[-1, 7:10]
    w_final_sim = X_sim[-1, 10:13]
    v_final_ref = X_ref[-1, 7:10]
    w_final_ref = X_ref[-1, 10:13]
    print("\nTerminal velocity check:")
    print(
        f"  Sim final linear vel:  [{v_final_sim[0]: .4f}, {v_final_sim[1]: .4f}, {v_final_sim[2]: .4f}] m/s, "
        f"|v|={np.linalg.norm(v_final_sim):.4f}"
    )
    print(
        f"  Sim final angular vel: [{w_final_sim[0]: .4f}, {w_final_sim[1]: .4f}, {w_final_sim[2]: .4f}] rad/s, "
        f"|w|={np.linalg.norm(w_final_sim):.4f}"
    )
    print(
        f"  Ref final linear vel:  [{v_final_ref[0]: .4f}, {v_final_ref[1]: .4f}, {v_final_ref[2]: .4f}] m/s, "
        f"|v_ref|={np.linalg.norm(v_final_ref):.4f}"
    )
    print(
        f"  Ref final angular vel: [{w_final_ref[0]: .4f}, {w_final_ref[1]: .4f}, {w_final_ref[2]: .4f}] rad/s, "
        f"|w_ref|={np.linalg.norm(w_final_ref):.4f}"
    )
    # 末端姿态误差（SO(3) log）
    qf_sim = X_sim[-1, 3:7] / max(np.linalg.norm(X_sim[-1, 3:7]), 1e-9)
    qf_ref = X_ref[-1, 3:7] / max(np.linalg.norm(X_ref[-1, 3:7]), 1e-9)
    Rf_sim = pin.Quaternion(qf_sim[3], qf_sim[0], qf_sim[1], qf_sim[2]).toRotationMatrix()
    Rf_ref = pin.Quaternion(qf_ref[3], qf_ref[0], qf_ref[1], qf_ref[2]).toRotationMatrix()
    R_err_f = Rf_ref.T @ Rf_sim
    try:
        rot_err_f = pin.log3(R_err_f)
        rot_err_f_norm = np.linalg.norm(rot_err_f)
    except Exception:
        rot_err_f_norm = 0.0
    print(f"Final orientation error: {rot_err_f_norm:.4f} rad ({np.degrees(rot_err_f_norm):.2f} deg)")
        
    # 3. 绘图
    # 3.1 ADMM迭代轨迹对比（3D图）
    if len(admm_trajectory_history) > 0:
        fig_admm = plt.figure(figsize=(14, 10))
        ax_admm = fig_admm.add_subplot(111, projection='3d')
        
        # 绘制障碍物（如果有）
        if len(global_obstacles) > 0:
            # 为每个障碍物绘制球体
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            for obs_idx, obs in enumerate(global_obstacles):
                center = np.array(obs['center'])
                radius = obs['radius']
                safety_margin = obs.get('safety_margin', 0.2)
                total_radius = radius + safety_margin
                
                # 先绘制安全边距（外层，浅色）
                x_sphere_safety = center[0] + total_radius * np.outer(np.cos(u), np.sin(v))
                y_sphere_safety = center[1] + total_radius * np.outer(np.sin(u), np.sin(v))
                z_sphere_safety = center[2] + total_radius * np.outer(np.ones(np.size(u)), np.cos(v))
                
                # 绘制安全边距球体（半透明黄色/橙色）
                ax_admm.plot_surface(
                    x_sphere_safety, y_sphere_safety, z_sphere_safety,
                    alpha=0.2, color='yellow', edgecolor='orange', linewidth=0.3,
                    label='Safety Margin' if obs_idx == 0 else None
                )
                
                # 再绘制障碍物本身（内层，深色）
                x_sphere = center[0] + radius * np.outer(np.cos(u), np.sin(v))
                y_sphere = center[1] + radius * np.outer(np.sin(u), np.sin(v))
                z_sphere = center[2] + radius * np.outer(np.ones(np.size(u)), np.cos(v))
                
                # 绘制障碍物球体（半透明红色）
                ax_admm.plot_surface(
                    x_sphere, y_sphere, z_sphere,
                    alpha=0.5, color='red', edgecolor='darkred', linewidth=0.5,
                    label='Obstacle' if obs_idx == 0 else None
                )
                
                # 绘制障碍物中心点
                ax_admm.scatter(
                    center[0], center[1], center[2],
                    c='darkred', s=50, marker='x', linewidths=2,
                    zorder=10
                )
                
                # 标注障碍物信息
                ax_admm.text(
                    center[0], center[1], center[2] + total_radius + 0.1,
                    f'  Obs{obs_idx+1}\n  r={radius:.2f}m',
                    fontsize=9, color='darkred', fontweight='bold'
                )
        
        # 颜色映射：每次迭代用不同颜色
        colors = ['#FF0000', '#00FF00', '#0000FF', '#FF00FF', '#00FFFF', '#FFFF00']
        linestyles = ['-', '--', '-.', ':', '-', '--']
        alphas = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3]
        
        # 绘制每次ADMM迭代的轨迹
        for idx, traj_data in enumerate(admm_trajectory_history):
            iter_num = traj_data["iter"]
            X_iter = traj_data["X_ref"]
            color = colors[idx % len(colors)]
            linestyle = linestyles[idx % len(linestyles)]
            alpha = alphas[idx % len(alphas)]
            # 防止线宽为负（当 idx 很大时 2.0 - 0.2*idx 可能变成负数，会触发 matplotlib 的 dash 错误）
            linewidth = max(0.5, 2.0 - 0.2 * idx)
            
            ax_admm.plot(
                X_iter[:, 0], X_iter[:, 1], X_iter[:, 2],
                color=color, linestyle=linestyle, linewidth=linewidth,
                alpha=alpha, label=f'ADMM Iter {iter_num}'
            )
        
        # 绘制航点
        for i, pt in enumerate(desired_points):
            ax_admm.scatter(
                pt['position'][0], pt['position'][1], pt['position'][2],
                c='orange', s=150, marker='*', edgecolors='black', linewidths=1.5,
                zorder=10, label='Waypoint' if i == 0 else None
            )
            # 标注航点编号
            ax_admm.text(
                pt['position'][0], pt['position'][1], pt['position'][2],
                f'  WP{i+1}', fontsize=10, fontweight='bold'
            )
        
        # 绘制最终跟踪轨迹（如果存在）
        if X_sim is not None:
            ax_admm.plot(
                X_sim[:, 0], X_sim[:, 1], X_sim[:, 2],
                'k-', linewidth=3, alpha=0.7, label='Final Tracking (Real)'
            )
        
        ax_admm.set_xlabel('X [m]', fontsize=12)
        ax_admm.set_ylabel('Y [m]', fontsize=12)
        ax_admm.set_zlabel('Z [m]', fontsize=12)
        ax_admm.set_title(
            f'ADMM Iteration Trajectory Comparison\n({len(admm_trajectory_history)} iterations)',
            fontsize=14, fontweight='bold'
        )
        ax_admm.legend(loc='upper left', fontsize=10, ncol=2)
        ax_admm.grid(True, alpha=0.3)
        
        # 设置相等的坐标轴比例
        all_positions = []
        for traj_data in admm_trajectory_history:
            all_positions.append(traj_data["X_ref"][:, 0:3])
        if X_sim is not None:
            all_positions.append(X_sim[:, 0:3])
        all_positions = np.vstack(all_positions)
        
        max_range = np.array([
            all_positions[:, 0].max() - all_positions[:, 0].min(),
            all_positions[:, 1].max() - all_positions[:, 1].min(),
            all_positions[:, 2].max() - all_positions[:, 2].min()
        ]).max() / 2.0
        
        mid_x = (all_positions[:, 0].max() + all_positions[:, 0].min()) * 0.5
        mid_y = (all_positions[:, 1].max() + all_positions[:, 1].min()) * 0.5
        mid_z = (all_positions[:, 2].max() + all_positions[:, 2].min()) * 0.5
        
        ax_admm.set_xlim(mid_x - max_range, mid_x + max_range)
        ax_admm.set_ylim(mid_y - max_range, mid_y + max_range)
        ax_admm.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # 添加2D投影图（三个视角）
        fig_admm_2d, axes_2d = plt.subplots(1, 3, figsize=(18, 5))
        fig_admm_2d.suptitle('ADMM Iteration Trajectory Comparison (2D Projections)', fontsize=14, fontweight='bold')
        
        # XY投影
        for idx, traj_data in enumerate(admm_trajectory_history):
            iter_num = traj_data["iter"]
            X_iter = traj_data["X_ref"]
            color = colors[idx % len(colors)]
            linestyle = linestyles[idx % len(linestyles)]
            alpha = alphas[idx % len(alphas)]
            linewidth = max(0.5, 2.0 - 0.2 * idx)
            axes_2d[0].plot(
                X_iter[:, 0], X_iter[:, 1],
                color=color, linestyle=linestyle, linewidth=linewidth,
                alpha=alpha, label=f'Iter {iter_num}'
            )
        for i, pt in enumerate(desired_points):
            axes_2d[0].scatter(
                pt['position'][0], pt['position'][1],
                c='orange', s=100, marker='*', edgecolors='black', linewidths=1, zorder=10
            )
        if X_sim is not None:
            axes_2d[0].plot(X_sim[:, 0], X_sim[:, 1], 'k-', linewidth=2.5, alpha=0.7, label='Final Tracking')
        axes_2d[0].set_xlabel('X [m]', fontsize=11)
        axes_2d[0].set_ylabel('Y [m]', fontsize=11)
        axes_2d[0].set_title('XY Projection', fontsize=12)
        axes_2d[0].grid(True, alpha=0.3)
        axes_2d[0].legend(fontsize=9, ncol=2)
        axes_2d[0].set_aspect('equal', adjustable='box')
        
        # XZ投影
        for idx, traj_data in enumerate(admm_trajectory_history):
            iter_num = traj_data["iter"]
            X_iter = traj_data["X_ref"]
            color = colors[idx % len(colors)]
            linestyle = linestyles[idx % len(linestyles)]
            alpha = alphas[idx % len(alphas)]
            linewidth = max(0.5, 2.0 - 0.2 * idx)
            axes_2d[1].plot(
                X_iter[:, 0], X_iter[:, 2],
                color=color, linestyle=linestyle, linewidth=linewidth,
                alpha=alpha, label=f'Iter {iter_num}'
            )
        for i, pt in enumerate(desired_points):
            axes_2d[1].scatter(
                pt['position'][0], pt['position'][2],
                c='orange', s=100, marker='*', edgecolors='black', linewidths=1, zorder=10
            )
        if X_sim is not None:
            axes_2d[1].plot(X_sim[:, 0], X_sim[:, 2], 'k-', linewidth=2.5, alpha=0.7, label='Final Tracking')
        axes_2d[1].set_xlabel('X [m]', fontsize=11)
        axes_2d[1].set_ylabel('Z [m]', fontsize=11)
        axes_2d[1].set_title('XZ Projection', fontsize=12)
        axes_2d[1].grid(True, alpha=0.3)
        axes_2d[1].legend(fontsize=9, ncol=2)
        axes_2d[1].set_aspect('equal', adjustable='box')
        
        # YZ投影
        for idx, traj_data in enumerate(admm_trajectory_history):
            iter_num = traj_data["iter"]
            X_iter = traj_data["X_ref"]
            color = colors[idx % len(colors)]
            linestyle = linestyles[idx % len(linestyles)]
            alpha = alphas[idx % len(alphas)]
            linewidth = max(0.5, 2.0 - 0.2 * idx)
            axes_2d[2].plot(
                X_iter[:, 1], X_iter[:, 2],
                color=color, linestyle=linestyle, linewidth=linewidth,
                alpha=alpha, label=f'Iter {iter_num}'
            )
        for i, pt in enumerate(desired_points):
            axes_2d[2].scatter(
                pt['position'][1], pt['position'][2],
                c='orange', s=100, marker='*', edgecolors='black', linewidths=1, zorder=10
            )
        if X_sim is not None:
            axes_2d[2].plot(X_sim[:, 1], X_sim[:, 2], 'k-', linewidth=2.5, alpha=0.7, label='Final Tracking')
        axes_2d[2].set_xlabel('Y [m]', fontsize=11)
        axes_2d[2].set_ylabel('Z [m]', fontsize=11)
        axes_2d[2].set_title('YZ Projection', fontsize=12)
        axes_2d[2].grid(True, alpha=0.3)
        axes_2d[2].legend(fontsize=9, ncol=2)
        axes_2d[2].set_aspect('equal', adjustable='box')
        
        plt.tight_layout()
    
    # 3.2 跟踪轨迹图（原有）
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制障碍物（如果有）
    if len(global_obstacles) > 0:
        # 为每个障碍物绘制球体
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        for obs_idx, obs in enumerate(global_obstacles):
            center = np.array(obs['center'])
            radius = obs['radius']
            safety_margin = obs.get('safety_margin', 0.2)
            total_radius = radius + safety_margin
            
            # 先绘制安全边距（外层，浅色）
            x_sphere_safety = center[0] + total_radius * np.outer(np.cos(u), np.sin(v))
            y_sphere_safety = center[1] + total_radius * np.outer(np.sin(u), np.sin(v))
            z_sphere_safety = center[2] + total_radius * np.outer(np.ones(np.size(u)), np.cos(v))
            
            # 绘制安全边距球体（半透明黄色/橙色）
            ax.plot_surface(
                x_sphere_safety, y_sphere_safety, z_sphere_safety,
                alpha=0.2, color='yellow', edgecolor='orange', linewidth=0.3,
                label='Safety Margin' if obs_idx == 0 else None
            )
            
            # 再绘制障碍物本身（内层，深色）
            x_sphere = center[0] + radius * np.outer(np.cos(u), np.sin(v))
            y_sphere = center[1] + radius * np.outer(np.sin(u), np.sin(v))
            z_sphere = center[2] + radius * np.outer(np.ones(np.size(u)), np.cos(v))
            
            # 绘制障碍物球体（半透明红色）
            ax.plot_surface(
                x_sphere, y_sphere, z_sphere,
                alpha=0.5, color='red', edgecolor='darkred', linewidth=0.5,
                label='Obstacle' if obs_idx == 0 else None
            )
            
            # 绘制障碍物中心点
            ax.scatter(
                center[0], center[1], center[2],
                c='darkred', s=50, marker='x', linewidths=2,
                zorder=10
            )
    
    ax.plot(X_ref[:,0], X_ref[:,1], X_ref[:,2], 'r--', label='DDP Ref (Ideal)')
    ax.plot(X_sim[:,0], X_sim[:,1], X_sim[:,2], 'b-', linewidth=2, label='Tracking (Real)')
    for pt in desired_points:
        ax.scatter(pt['position'][0], pt['position'][1], pt['position'][2], c='g', s=100, marker='*')
    # 设置 3D 坐标等比例，避免 x/y/z 视觉拉伸导致轨迹看起来“太丑”
    plot_points = [X_ref[:, 0:3], X_sim[:, 0:3]]
    if len(desired_points) > 0:
        plot_points.append(np.array([pt['position'] for pt in desired_points], dtype=float))
    if len(global_obstacles) > 0:
        for obs in global_obstacles:
            center = np.asarray(obs['center'], dtype=float)
            total_radius = float(obs['radius']) + float(obs.get('safety_margin', 0.2))
            r_vec = np.array([total_radius, total_radius, total_radius])
            plot_points.append(np.vstack([center - r_vec, center + r_vec]))
    all_pos = np.vstack([p for p in plot_points if p is not None and len(p) > 0])
    min_xyz = all_pos.min(axis=0)
    max_xyz = all_pos.max(axis=0)
    mid_xyz = 0.5 * (min_xyz + max_xyz)
    half_range = 0.5 * np.max(max_xyz - min_xyz)
    half_range = max(half_range * 1.05, 1e-3)  # 留 5% 边距
    ax.set_xlim(mid_xyz[0] - half_range, mid_xyz[0] + half_range)
    ax.set_ylim(mid_xyz[1] - half_range, mid_xyz[1] + half_range)
    ax.set_zlim(mid_xyz[2] - half_range, mid_xyz[2] + half_range)
    try:
        ax.set_box_aspect((1.0, 1.0, 1.0))
    except Exception:
        pass
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("Trajectory Tracking")
    ax.legend()

    # 力分析：body / world
    t = np.arange(N_sim) * dt
    fig2, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig2.suptitle("Force Analysis in Body and World Frames", fontsize=13)

    axes[0].plot(t, F_body_sim[:, 0], 'r-', label='Fx_body')
    axes[0].plot(t, F_body_sim[:, 1], 'g-', label='Fy_body')
    axes[0].plot(t, F_body_sim[:, 2], 'b-', label='Fz_body')
    axes[0].set_ylabel("Body Force [N]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(t, F_world_sim[:, 0], 'r-', label='Fx_world (applied)')
    axes[1].plot(t, F_world_sim[:, 1], 'g-', label='Fy_world (applied)')
    axes[1].plot(t, F_world_sim[:, 2], 'b-', label='Fz_world (applied)')
    axes[1].plot(t, F_world_ref_sim[:, 0], 'r--', alpha=0.6, label='Fx_world_ref')
    axes[1].plot(t, F_world_ref_sim[:, 1], 'g--', alpha=0.6, label='Fy_world_ref')
    axes[1].plot(t, F_world_ref_sim[:, 2], 'b--', alpha=0.6, label='Fz_world_ref')
    axes[1].set_ylabel("World Force [N]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(ncol=2)

    for i in range(4):
        axes[2].plot(t, U_thrust_sim[:, i], label=f'Rotor {i+1}')
    axes[2].set_xlabel("Time [s]")
    axes[2].set_ylabel("Thrust [N]")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig3, axes3 = plt.subplots(2, 1, figsize=(10, 8))
    axes3[0].semilogy(t, admm_primal_hist + 1e-12, label='Primal residual')
    axes3[0].semilogy(t, admm_dual_hist + 1e-12, label='Dual/stationarity residual')
    axes3[0].set_xlabel("Time [s]")
    axes3[0].set_ylabel("Residual")
    axes3[0].set_title("Per-step Low-level Solver Residuals")
    axes3[0].grid(True, alpha=0.3)
    axes3[0].legend()
    
    # 姿态误差可视化
    axes3[1].plot(t, np.degrees(rot_err_hist), 'b-', linewidth=1.5, label='Orientation error (deg)')
    axes3[1].set_xlabel("Time [s]")
    axes3[1].set_ylabel("Orientation Error [deg]")
    axes3[1].set_title("Orientation Tracking Error (SE(3) log map)")
    axes3[1].grid(True, alpha=0.3)
    axes3[1].legend()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
