#!/usr/bin/env python3
"""
SE3 Trajectory MPC using Aligator for DDP optimization
This script creates an MPC controller to solve DDP for SE3 trajectory tracking
with a given desired SE3 point.
"""

import sys
import os
import numpy as np
import time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Add the parent directory to the path
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
sys.path.insert(0, parent_dir)

import aligator
import pinocchio as pin
import copyreg
from scipy.optimize import minimize

# 简单 thrust-QP 层，用于在后处理中将高层 wrench 轨迹转成平滑推力轨迹
try:
    from thrust_qp_layer import (
        solve_thrust_qp_trajectory,
        build_example_allocation_matrix,
    )
except ImportError:
    solve_thrust_qp_trajectory = None
    build_example_allocation_matrix = None

# Global space object to avoid serialization issues
_global_space_cache = {}


def _skew(v):
    """Return 3x3 skew-symmetric matrix of a 3D vector."""
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


class ThrustBoundsResidual(aligator.StageFunction):
    """
    推力范围约束残差函数
    当推力超出范围时，返回大的惩罚值
    """
    def __init__(self, ndx: int, nu: int, rotor_idx: int, thrust_min: float, thrust_max: float):
        """
        ndx: 状态维度
        nu: 控制输入维度（旋翼数量）
        rotor_idx: 旋翼索引（0到n_rotors-1）
        thrust_min: 最小推力（N）
        thrust_max: 最大推力（N）
        """
        super().__init__(ndx, nu, 1)  # 输出1个约束值
        self.rotor_idx = rotor_idx
        self.thrust_min = thrust_min
        self.thrust_max = thrust_max
        self._ndx = ndx
        self._nu = nu
    
    def __getinitargs__(self):
        return (self._ndx, self._nu, self.rotor_idx, self.thrust_min, self.thrust_max)
    
    def evaluate(self, x, u, data):
        """
        计算推力范围约束残差
        如果推力在范围内，返回0；否则返回超出范围的值
        """
        try:
            thrust = float(u[self.rotor_idx])
            
            # 如果推力在范围内，残差为0
            if self.thrust_min <= thrust <= self.thrust_max:
                data.value[0] = 0.0
            elif thrust < self.thrust_min:
                # 推力小于最小值，返回负的超出值（用于约束）
                data.value[0] = float(thrust - self.thrust_min)  # 负值，表示违反下界
            else:
                # 推力大于最大值，返回正的超出值（用于约束）
                data.value[0] = float(thrust - self.thrust_max)  # 正值，表示违反上界
        except Exception as e:
            # 如果出错，返回一个大的惩罚值
            data.value[0] = 1e6
    
    def computeJacobians(self, x, u, data):
        """计算雅可比矩阵"""
        try:
            if hasattr(data, 'Jx'):
                data.Jx[:] = np.zeros((1, self._ndx), dtype=np.float64)
            
            if hasattr(data, 'Ju'):
                data.Ju[:] = np.zeros((1, self._nu), dtype=np.float64)
                # 只对第rotor_idx个控制输入有导数
                thrust = float(u[self.rotor_idx])
                # 始终计算导数（即使推力在范围内），确保雅可比矩阵正确
                if thrust < self.thrust_min:
                    data.Ju[0, self.rotor_idx] = 1.0  # d/dT_i (T_i - thrust_min) = 1
                elif thrust > self.thrust_max:
                    data.Ju[0, self.rotor_idx] = 1.0  # d/dT_i (T_i - thrust_max) = 1
                else:
                    data.Ju[0, self.rotor_idx] = 0.0  # 在范围内，导数为0
        except Exception as e:
            # 如果出错，设置零雅可比
            if hasattr(data, 'Jx'):
                data.Jx[:] = np.zeros((1, self._ndx), dtype=np.float64)
            if hasattr(data, 'Ju'):
                data.Ju[:] = np.zeros((1, self._nu), dtype=np.float64)


class ThrustConeConstraint(aligator.StageFunction):
    """
    推力锥形约束残差函数
    检查每个旋翼的推力方向是否在锥形区域内
    
    锥形约束：|Fx| <= μ * |Fz|, |Fy| <= μ * |Fz|
    其中μ是锥的半角正切值（tan(cone_angle)）
    
    对于向下推力（Fz < 0），约束为：
    -μ * |Fz| <= Fx <= μ * |Fz|
    -μ * |Fz| <= Fy <= μ * |Fz|
    Fz <= -thrust_min (最小推力)
    """
    def __init__(self, ndx: int, nu: int, rotor_idx: int, 
                 cone_angle: float, thrust_min: float, 
                 allocation_matrix: np.ndarray):
        """
        ndx: 状态维度
        nu: 控制输入维度（旋翼数量）
        rotor_idx: 旋翼索引（0到n_rotors-1）
        cone_angle: 锥的半角（弧度），例如 np.pi/6 表示30度
        thrust_min: 最小推力（N）
        allocation_matrix: 分配矩阵 (6, n_rotors)
        """
        super().__init__(ndx, nu, 3)  # 输出3个约束：Fx, Fy, Fz
        self.rotor_idx = rotor_idx
        self.cone_angle = cone_angle
        self.mu = np.tan(cone_angle)  # 锥的半角正切
        self.thrust_min = thrust_min
        self.A = allocation_matrix
        self._ndx = ndx
        self._nu = nu
    
    def __getinitargs__(self):
        return (self._ndx, self._nu, self.rotor_idx, self.cone_angle, 
                self.thrust_min, self.A)
    
    def evaluate(self, x, u, data):
        """
        计算锥形约束残差
        对于旋翼i，计算其产生的力，然后检查是否满足锥形约束
        
        注意：这里我们假设控制输入u是各旋翼的标量推力
        通过分配矩阵计算该旋翼对质心力的贡献
        """
        # 获取该旋翼的推力
        thrust = u[self.rotor_idx]
        
        # 通过分配矩阵计算该旋翼产生的力（前3行是力）
        # 注意：这里我们只考虑该旋翼单独产生的力
        force_contribution = self.A[0:3, self.rotor_idx] * thrust
        
        Fx, Fy, Fz = force_contribution
        
        # 锥形约束：|Fx| <= μ * |Fz|, |Fy| <= μ * |Fz|
        # 对于向下推力（Fz < 0），|Fz| = -Fz
        if Fz < 0:
            Fz_abs = -Fz
            # 约束：Fx - μ * Fz_abs <= 0 和 -Fx - μ * Fz_abs <= 0
            # 即：|Fx| <= μ * Fz_abs
            # 类似地：|Fy| <= μ * Fz_abs
            # 最小推力约束：Fz <= -thrust_min，即 -Fz >= thrust_min
            data.value[0] = np.abs(Fx) - self.mu * Fz_abs  # Fx约束
            data.value[1] = np.abs(Fy) - self.mu * Fz_abs  # Fy约束
            data.value[2] = self.thrust_min - Fz_abs  # 最小推力约束（Fz_abs >= thrust_min）
        else:
            # 如果Fz >= 0，违反约束（推力应该向下）
            data.value[0] = np.abs(Fx) + 1e6  # 大惩罚
            data.value[1] = np.abs(Fy) + 1e6
            data.value[2] = self.thrust_min + 1e6
    
    def computeJacobians(self, x, u, data):
        """计算雅可比矩阵"""
        try:
            thrust = u[self.rotor_idx]
            force_contribution = self.A[0:3, self.rotor_idx] * thrust
            Fx, Fy, Fz = force_contribution
            
            # 初始化雅可比
            Jx = np.zeros((3, self._ndx))
            Ju = np.zeros((3, self._nu))
            
            if Fz < 0:
                Fz_abs = -Fz
                A_col = self.A[0:3, self.rotor_idx]
                
                # d(|Fx| - μ * Fz_abs)/dT
                # 处理Fx=0的情况：使用符号函数或近似
                if abs(Fx) < 1e-10:
                    # Fx接近0时，使用符号函数近似：d|Fx|/dT ≈ sign(Fx) * A_col[0]
                    # 但Fx=0时符号未定义，使用A_col[0]的符号
                    Ju[0, self.rotor_idx] = abs(A_col[0]) - self.mu * (-A_col[2])
                elif Fx >= 0:
                    Ju[0, self.rotor_idx] = A_col[0] - self.mu * (-A_col[2])
                else:
                    Ju[0, self.rotor_idx] = -A_col[0] - self.mu * (-A_col[2])
                
                # d(|Fy| - μ * Fz_abs)/dT
                if abs(Fy) < 1e-10:
                    Ju[1, self.rotor_idx] = abs(A_col[1]) - self.mu * (-A_col[2])
                elif Fy >= 0:
                    Ju[1, self.rotor_idx] = A_col[1] - self.mu * (-A_col[2])
                else:
                    Ju[1, self.rotor_idx] = -A_col[1] - self.mu * (-A_col[2])
                
                # d(thrust_min - Fz_abs)/dT
                Ju[2, self.rotor_idx] = -(-A_col[2])  # = A_col[2]
            else:
                # Fz >= 0的情况，雅可比设为0（因为约束已经违反）
                pass
            
            # 确保数据形状正确
            if hasattr(data, 'Jx') and data.Jx.shape == Jx.shape:
                data.Jx[:] = Jx
            if hasattr(data, 'Ju') and data.Ju.shape == Ju.shape:
                data.Ju[:] = Ju
        except Exception as e:
            print(f"Error in ThrustConeConstraint.computeJacobians: {e}")
            import traceback
            traceback.print_exc()
            # 返回零雅可比作为后备
            if hasattr(data, 'Jx'):
                data.Jx[:] = np.zeros((3, self._ndx))
            if hasattr(data, 'Ju'):
                data.Ju[:] = np.zeros((3, self._nu))


class ThrustAllocation:
    """
    多旋翼无人机的推力分配类
    将质心的力和力矩（wrench）分配到各个旋翼的推力
    
    Parameters:
        allocation_matrix: 分配矩阵 (6 x n_rotors)
                          [Fx, Fy, Fz, Mx, My, Mz]^T = A @ [T1, T2, ..., Tn]^T
        thrust_min: 每个旋翼的最小推力 (标量或数组)
        thrust_max: 每个旋翼的最大推力 (标量或数组)
        cone_angle: 锥形约束的半角（弧度），如果为None则不使用锥形约束
    """
    def __init__(self, allocation_matrix, thrust_min=0.0, thrust_max=40.0, cone_angle=None):
        """
        allocation_matrix: (6, n_rotors) 分配矩阵
        thrust_min: 最小推力，可以是标量（所有旋翼相同）或数组（每个旋翼不同）
        thrust_max: 最大推力，可以是标量（所有旋翼相同）或数组（每个旋翼不同）
        """
        self.A = np.array(allocation_matrix)
        assert self.A.shape[0] == 6, "分配矩阵必须是6行（force 3 + torque 3）"
        self.n_rotors = self.A.shape[1]
        
        # 处理推力限制
        if np.isscalar(thrust_min):
            self.thrust_min = np.full(self.n_rotors, thrust_min)
        else:
            self.thrust_min = np.array(thrust_min)
            assert len(self.thrust_min) == self.n_rotors, "thrust_min长度必须等于旋翼数量"
        
        if np.isscalar(thrust_max):
            self.thrust_max = np.full(self.n_rotors, thrust_max)
        else:
            self.thrust_max = np.array(thrust_max)
            assert len(self.thrust_max) == self.n_rotors, "thrust_max长度必须等于旋翼数量"
        
        # 锥形约束配置
        self.cone_angle = cone_angle
        if cone_angle is not None:
            self.mu = np.tan(cone_angle)  # 锥的半角正切
        else:
            self.mu = None
    
    def allocate(self, wrench, method='pseudo_inverse', regularization=1e-3):
        """
        将质心wrench分配到各旋翼推力
        
        Parameters:
            wrench: (6,) 质心的力和力矩 [Fx, Fy, Fz, Mx, My, Mz]
            method: 分配方法
                - 'pseudo_inverse': 伪逆法（最小二乘）
                - 'optimization': 优化法（考虑约束）
            regularization: 正则化系数（用于伪逆法）
        
        Returns:
            thrusts: (n_rotors,) 各旋翼的推力
        """
        if method == 'pseudo_inverse':
            # 伪逆法：thrusts = A^+ @ wrench
            # 使用正则化避免奇异
            A_pinv = np.linalg.pinv(self.A)
            thrusts = A_pinv @ wrench
            
            # 裁剪到约束范围内
            thrusts = np.clip(thrusts, self.thrust_min, self.thrust_max)
            
        elif method == 'optimization':
            # 优化法：最小化 ||A @ thrusts - wrench||^2，满足约束
            def objective(thrusts):
                error = self.A @ thrusts - wrench
                return np.sum(error**2)
            
            # 初始猜测（使用伪逆）
            A_pinv = np.linalg.pinv(self.A)
            thrusts_init = A_pinv @ wrench
            thrusts_init = np.clip(thrusts_init, self.thrust_min, self.thrust_max)
            
            # 优化
            result = minimize(
                objective,
                thrusts_init,
                method='SLSQP',
                bounds=list(zip(self.thrust_min, self.thrust_max)),
                options={'maxiter': 100}
            )
            
            if result.success:
                thrusts = result.x
            else:
                # 如果优化失败，使用伪逆结果
                thrusts = np.clip(A_pinv @ wrench, self.thrust_min, self.thrust_max)
        else:
            raise ValueError(f"Unknown allocation method: {method}")
        
        return thrusts
    
    def compute_wrench(self, thrusts):
        """
        从各旋翼推力计算质心wrench（逆映射）
        
        Parameters:
            thrusts: (n_rotors,) 各旋翼的推力
        
        Returns:
            wrench: (6,) 质心的力和力矩 [Fx, Fy, Fz, Mx, My, Mz]
        """
        return self.A @ thrusts
    
    def get_allocation_matrix(self):
        """返回分配矩阵"""
        return self.A.copy()


class SE3DynamicsODEWithThrustAllocation(aligator.dynamics.ODEAbstract):
    """
    SE3动力学ODE，支持多旋翼推力分配
    控制输入：各旋翼的推力 [T1, T2, ..., Tn]
    通过分配矩阵转换为质心的力和力矩
    """
    def __init__(self, space, nu: int, mass: float, allocation_matrix=None, inertia_matrix=None):
        """
        space: 状态流形
        nu: 控制输入维度（旋翼数量）
        mass: 质量
        allocation_matrix: (6, n_rotors) 分配矩阵，如果为None则使用默认的6D控制（force+torque）
        """
        super().__init__(space, nu)
        self.mass = mass
        self._ndx = space.ndx
        self._nu = nu
        
        # 惯性矩阵（支持外部配置）
        if inertia_matrix is None:
            self.inertia = np.eye(3)
        else:
            self.inertia = np.array(inertia_matrix, dtype=np.float64).reshape(3, 3)
        self.inertia_inv = np.linalg.inv(self.inertia)
        
        # 推力分配器
        if allocation_matrix is not None:
            # 确保分配矩阵是numpy数组并保存
            self.A = np.array(allocation_matrix, dtype=np.float64)
            if self.A.shape[0] != 6:
                raise ValueError(f"分配矩阵必须是6行，得到{self.A.shape[0]}行")
            if self.A.shape[1] != nu:
                raise ValueError(f"分配矩阵列数({self.A.shape[1]})必须等于控制输入维度({nu})")
            self.thrust_allocator = ThrustAllocation(self.A)
            self.use_thrust_allocation = True
        else:
            self.A = None
            self.thrust_allocator = None
            self.use_thrust_allocation = False
            if nu != 6:
                raise ValueError("如果不使用推力分配，控制输入维度必须是6（force+torque）")
    
    def __reduce_ex__(self, protocol):
        """Custom serialization to handle EuclideanSpace"""
        # 使用全局空间缓存
        key = (self._ndx,)
        if key not in _global_space_cache:
            _global_space_cache[key] = self.space
        cached_space = _global_space_cache[key]
        
        if self.use_thrust_allocation:
            # 保存分配矩阵以便重建
            A_matrix = self.thrust_allocator.A if self.thrust_allocator is not None else self.A
            return (SE3DynamicsODEWithThrustAllocation,
                   (cached_space, self._nu, self.mass, A_matrix, self.inertia))
        else:
            return (SE3DynamicsODEWithThrustAllocation,
                   (cached_space, self._nu, self.mass, None, self.inertia))
    
    def __reduce__(self):
        return self.__reduce_ex__(None)
    
    def evaluate(self, t, x, u, data):
        """
        计算状态导数
        x: [p(3), q(4), v(3), omega(3)] = 13D
        u: 如果use_thrust_allocation=True: [T1, T2, ..., Tn] (旋翼推力)
           如果use_thrust_allocation=False: [f(3), tau(3)] (质心力和力矩)
        """
        p = x[0:3]
        q = x[3:7]
        v = x[7:10]
        omega = x[10:13]
        
        # 从控制输入获取质心的力和力矩
        if self.use_thrust_allocation:
            # u是各旋翼的推力，通过分配矩阵转换为wrench
            if self.thrust_allocator is None:
                # 如果thrust_allocator为None，尝试从A矩阵重新创建
                if hasattr(self, 'A') and self.A is not None:
                    self.thrust_allocator = ThrustAllocation(self.A)
                else:
                    raise ValueError("thrust_allocator is None and cannot be recreated in evaluate")
            # 物理裁剪：避免求解过程中出现不可实现的负推力/超上限推力
            thrusts = np.clip(u, self.thrust_allocator.thrust_min, self.thrust_allocator.thrust_max)
            wrench = self.thrust_allocator.compute_wrench(thrusts)
            f = wrench[0:3]  # 力
            tau = wrench[3:6]  # 力矩
        else:
            # u直接是质心的力和力矩
            f = u[0:3]
            tau = u[3:6]
        
        # Normalize quaternion
        q = q / np.linalg.norm(q)
        
        # Convert quaternion to rotation matrix
        quat = pin.Quaternion(q[3], q[0], q[1], q[2])
        R = quat.toRotationMatrix()
        
        # State derivatives
        dp_dt = v
        gravity = np.array([0, 0, -9.81])
        dv_dt = R @ f / self.mass + gravity
        
        # Quaternion derivative: dq/dt = 0.5 * q * omega_quat
        omega_quat = pin.Quaternion(0, omega[0], omega[1], omega[2])
        dq_quat = quat * omega_quat
        dq_dt = 0.5 * np.array([dq_quat.x, dq_quat.y, dq_quat.z, dq_quat.w])
        
        # Angular velocity derivative (rigid body):
        # domega/dt = I^-1 @ (tau - omega x (I @ omega))
        h = self.inertia @ omega
        domega_dt = self.inertia_inv @ (tau - np.cross(omega, h))
        
        # Pack derivatives
        data.xdot[:] = np.concatenate([dp_dt, dq_dt, dv_dt, domega_dt])
    
    def forward(self, x, u, data):
        """Forward dynamics: compute state derivative"""
        try:
            return self.evaluate(0.0, x, u, data)
        except Exception as e:
            print(f"Error in SE3DynamicsODEWithThrustAllocation.forward: {e}")
            print(f"  use_thrust_allocation: {self.use_thrust_allocation}")
            print(f"  thrust_allocator is None: {self.thrust_allocator is None}")
            if hasattr(self, 'A'):
                print(f"  A shape: {self.A.shape if self.A is not None else 'None'}")
            import traceback
            traceback.print_exc()
            raise
    
    def computeJacobians(self, t, x, u, data):
        """
        计算ODE的雅可比矩阵
        """
        p = x[0:3]
        q = x[3:7]
        v = x[7:10]
        omega = x[10:13]
        
        # 从控制输入获取质心的力和力矩
        if self.use_thrust_allocation:
            if self.thrust_allocator is None:
                # 如果thrust_allocator为None，尝试从A矩阵重新创建
                if hasattr(self, 'A') and self.A is not None:
                    self.thrust_allocator = ThrustAllocation(self.A)
                else:
                    raise ValueError("thrust_allocator is None and cannot be recreated")
            thrusts = u
            wrench = self.thrust_allocator.compute_wrench(thrusts)
            f = wrench[0:3]
            tau = wrench[3:6]
        else:
            f = u[0:3]
            tau = u[3:6]
        
        # Normalize quaternion
        q = q / np.linalg.norm(q)
        quat = pin.Quaternion(q[3], q[0], q[1], q[2])
        R = quat.toRotationMatrix()
        
        # Initialize Jacobians
        Jx = np.zeros((self._ndx, self._ndx))
        Ju = np.zeros((self._ndx, self._nu))
        
        # dp_dt/dv = I
        Jx[0:3, 7:10] = np.eye(3)
        
        # dv_dt/df = R / m
        # 如果使用推力分配，需要通过分配矩阵
        if self.use_thrust_allocation:
            # 与evaluate中的clip一致：饱和边界处近似取0导数
            active = ((u > self.thrust_allocator.thrust_min) &
                      (u < self.thrust_allocator.thrust_max)).astype(float)
            A_force = self.thrust_allocator.A[0:3, :] * active[np.newaxis, :]  # Shape: (3, n_rotors)
            R_over_m = R / self.mass  # Shape: (3, 3)
            Ju[7:10, :] = R_over_m @ A_force  # (3, 3) @ (3, n_rotors) = (3, n_rotors)
        else:
            Ju[7:10, 0:3] = R / self.mass
        
        # domega_dt/dtau = I^-1
        # 如果使用推力分配，需要通过分配矩阵
        if self.use_thrust_allocation:
            active = ((u > self.thrust_allocator.thrust_min) &
                      (u < self.thrust_allocator.thrust_max)).astype(float)
            A_torque = self.thrust_allocator.A[3:6, :] * active[np.newaxis, :]  # Shape: (3, n_rotors)
            Ju[10:13, :] = self.inertia_inv @ A_torque  # (3, 3) @ (3, n_rotors) = (3, n_rotors)
        else:
            Ju[10:13, 3:6] = self.inertia_inv

        # domega_dt/domega = I^-1 * ([I*omega]_x - [omega]_x*I)
        h = self.inertia @ omega
        Jx[10:13, 10:13] = self.inertia_inv @ (_skew(h) - _skew(omega) @ self.inertia)
        
        # Simplified quaternion Jacobian
        Jx[3:7, 3:7] = np.eye(4) * 0.5
        Jx[3:7, 10:13] = 0.5 * np.eye(4)[:, :3]
        
        # Store Jacobians
        if hasattr(data, 'Jx') and data.Jx.shape == Jx.shape:
            data.Jx[:] = Jx
        if hasattr(data, 'Ju') and data.Ju.shape == Ju.shape:
            data.Ju[:] = Ju
    
    def dForward(self, x, u, data):
        """Compute derivatives of forward dynamics"""
        try:
            return self.computeJacobians(0.0, x, u, data)
        except Exception as e:
            print(f"Error in SE3DynamicsODEWithThrustAllocation.dForward: {e}")
            print(f"  use_thrust_allocation: {self.use_thrust_allocation}")
            print(f"  thrust_allocator is None: {self.thrust_allocator is None}")
            if hasattr(self, 'A'):
                print(f"  A shape: {self.A.shape if self.A is not None else 'None'}")
            import traceback
            traceback.print_exc()
            raise


# Register custom reducer for EuclideanSpace to avoid pickling
# This must be done before creating any ODE objects
def _reduce_euclidean_space(space):
    """Custom reducer for EuclideanSpace"""
    return (aligator.manifolds.EuclideanSpace, (space.ndx,))

# Register the reducer for EuclideanSpace type
_space_type = type(aligator.manifolds.EuclideanSpace(1))
copyreg.pickle(_space_type, _reduce_euclidean_space)


class SE3DynamicsODE(aligator.dynamics.ODEAbstract):
    """
    ODE for SE3 dynamics (returns state derivative)
    Uses global space cache to avoid serialization issues
    """
    def __init__(self, space, nu: int, mass: float, inertia_matrix=None, body_z_only: bool = False):
        self.mass = mass
        # True: 仅允许 body-z 推力；False: 允许三轴力（全向理想模型）
        self.body_z_only = bool(body_z_only)
        # Inertia matrix (configurable)
        if inertia_matrix is None:
            self.inertia = np.eye(3)
        else:
            self.inertia = np.array(inertia_matrix, dtype=np.float64).reshape(3, 3)
        self.inertia_inv = np.linalg.inv(self.inertia)
        # Store space in global cache instead of instance
        self._ndx = space.ndx
        self._nu = nu
        key = (self._ndx,)
        if key not in _global_space_cache:
            _global_space_cache[key] = space
        # Use cached space
        cached_space = _global_space_cache[key]
        super().__init__(cached_space, nu)
    
    def __reduce_ex__(self, protocol):
        # Use global space cache to avoid pickling
        key = (self._ndx,)
        if key not in _global_space_cache:
            _global_space_cache[key] = aligator.manifolds.EuclideanSpace(self._ndx)
        return (self.__class__, (_global_space_cache[key], self._nu, self.mass, self.inertia, self.body_z_only))
    
    def __reduce__(self):
        return self.__reduce_ex__(None)
    
    def evaluate(self, t, x, u, data):
        """
        Compute state derivative: dx/dt = f(x, u)
        x: [p(3), q(4), v(3), omega(3)] = 13D
        u: [f(3), tau(3)] = 6D
        Returns: dx/dt
        """
        p = x[0:3]
        q = x[3:7]
        v = x[7:10]
        omega = x[10:13]
        
        if self.body_z_only:
            # 物理约束：机器人只能在 body frame 的 z 方向施加推力。
            # 控制向量前3个分量中，仅 Fz 用于动力学；Fx,Fy 在动力学中忽略。
            fz_body = u[2]
            f_world_input = np.array([0.0, 0.0, fz_body])
        else:
            # 理想全向力模型（高层规划常用）
            f_world_input = u[0:3]
        tau = u[3:6]
        
        # Normalize quaternion
        q = q / np.linalg.norm(q)
        
        # Convert quaternion to rotation matrix
        quat = pin.Quaternion(q[3], q[0], q[1], q[2])  # w, x, y, z
        R = quat.toRotationMatrix()
        
        # State derivatives
        dp_dt = v  # Position derivative
        
        # Velocity derivative
        gravity = np.array([0, 0, -9.81])
        dv_dt = R @ f_world_input / self.mass + gravity
        
        # Quaternion derivative: dq/dt = 0.5 * q * [0, omega]
        # Simplified: dq/dt = 0.5 * quaternion_multiply(q, [0, omega_x, omega_y, omega_z])
        omega_quat = pin.Quaternion(0, omega[0], omega[1], omega[2])
        dq_quat = quat * omega_quat
        dq_dt = 0.5 * np.array([dq_quat.x, dq_quat.y, dq_quat.z, dq_quat.w])
        
        # Angular velocity derivative (rigid body):
        # domega/dt = I^-1 @ (tau - omega x (I @ omega))
        h = self.inertia @ omega
        domega_dt = self.inertia_inv @ (tau - np.cross(omega, h))
        
        # Pack derivatives
        data.xdot[:] = np.concatenate([dp_dt, dq_dt, dv_dt, domega_dt])
    
    def forward(self, x, u, data):
        """
        Forward dynamics: compute state derivative
        This is called by the integrator
        Signature: forward(x, u, data) - no time parameter
        """
        try:
            # Directly compute and store in data.xdot (same as evaluate but without time)
            p = x[0:3]
            q = x[3:7]
            v = x[7:10]
            omega = x[10:13]
            
            if self.body_z_only:
                fz_body = u[2]
                f_world_input = np.array([0.0, 0.0, fz_body])
            else:
                f_world_input = u[0:3]
            tau = u[3:6]
            
            # Normalize quaternion
            q = q / np.linalg.norm(q)
            
            # Convert quaternion to rotation matrix
            quat = pin.Quaternion(q[3], q[0], q[1], q[2])
            R = quat.toRotationMatrix()
            
            # State derivatives
            dp_dt = v
            gravity = np.array([0, 0, -9.81])
            dv_dt = R @ f_world_input / self.mass + gravity
            
            omega_quat = pin.Quaternion(0, omega[0], omega[1], omega[2])
            dq_quat = quat * omega_quat
            dq_dt = 0.5 * np.array([dq_quat.x, dq_quat.y, dq_quat.z, dq_quat.w])
            h = self.inertia @ omega
            domega_dt = self.inertia_inv @ (tau - np.cross(omega, h))
            
            # Store in data.xdot
            xdot = np.concatenate([dp_dt, dq_dt, dv_dt, domega_dt])
            data.xdot[:] = xdot
        except Exception as e:
            print(f"Error in forward: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def computeJacobians(self, t, x, u, data):
        """
        Compute Jacobians of the ODE
        This is required by ODEAbstract
        """
        try:
            # For now, use finite differences or simplified Jacobians
            # This is a simplified implementation - full Jacobians would be more complex
            p = x[0:3]
            q = x[3:7]
            v = x[7:10]
            omega = x[10:13]
            
            if self.body_z_only:
                fz_body = u[2]
                f_world_input = np.array([0.0, 0.0, fz_body])
            else:
                f_world_input = u[0:3]
            tau = u[3:6]
            
            # Normalize quaternion
            q = q / np.linalg.norm(q)
            quat = pin.Quaternion(q[3], q[0], q[1], q[2])
            R = quat.toRotationMatrix()
            
            # Initialize Jacobians
            Jx = np.zeros((self._ndx, self._ndx))
            Ju = np.zeros((self._ndx, self._nu))
            
            # dp_dt/dv = I
            Jx[0:3, 7:10] = np.eye(3)
            
            if self.body_z_only:
                # dv_dt = (R @ [0,0,Fz]) / m + g
                # => dv_dt/dFz = R[:,2] / m，其余力分量不产生加速度
                Ju[7:10, 0:3] = 0.0
                Ju[7:10, 2] = R[:, 2] / self.mass
            else:
                # 全向力：dv_dt/df = R / m
                Ju[7:10, 0:3] = R / self.mass
            
            # domega_dt/dtau = I^-1
            Ju[10:13, 3:6] = self.inertia_inv
            h = self.inertia @ omega
            Jx[10:13, 10:13] = self.inertia_inv @ (_skew(h) - _skew(omega) @ self.inertia)
            
            # Simplified quaternion Jacobian (full implementation would be more complex)
            Jx[3:7, 3:7] = np.eye(4) * 0.5  # Simplified
            Jx[3:7, 10:13] = 0.5 * np.eye(4)[:, :3]  # Simplified
            
            # Store Jacobians in data
            # Check if data has Jx and Ju attributes
            if hasattr(data, 'Jx'):
                if data.Jx.shape == Jx.shape:
                    data.Jx[:] = Jx
                else:
                    print(f"Warning: Jx shape mismatch: data.Jx.shape={data.Jx.shape}, Jx.shape={Jx.shape}")
            if hasattr(data, 'Ju'):
                if data.Ju.shape == Ju.shape:
                    data.Ju[:] = Ju
                else:
                    print(f"Warning: Ju shape mismatch: data.Ju.shape={data.Ju.shape}, Ju.shape={Ju.shape}")
        except Exception as e:
            print(f"Error in computeJacobians: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def dForward(self, x, u, data):
        """
        Compute derivatives of forward dynamics (Jacobians)
        This is called by the integrator for sensitivity computation
        Signature: dForward(x, u, data) - no time parameter
        Note: This should compute the same Jacobians as computeJacobians
        """
        try:
            # Directly compute Jacobians (same as computeJacobians but without time)
            p = x[0:3]
            q = x[3:7]
            v = x[7:10]
            omega = x[10:13]
            
            if self.body_z_only:
                fz_body = u[2]
                f_world_input = np.array([0.0, 0.0, fz_body])
            else:
                f_world_input = u[0:3]
            tau = u[3:6]
            
            # Normalize quaternion
            q = q / np.linalg.norm(q)
            quat = pin.Quaternion(q[3], q[0], q[1], q[2])
            R = quat.toRotationMatrix()
            
            # Initialize Jacobians
            Jx = np.zeros((self._ndx, self._ndx))
            Ju = np.zeros((self._ndx, self._nu))
            
            # dp_dt/dv = I
            Jx[0:3, 7:10] = np.eye(3)
            
            if self.body_z_only:
                # 同 computeJacobians：仅对 Fz 有非零导数
                Ju[7:10, 0:3] = 0.0
                Ju[7:10, 2] = R[:, 2] / self.mass
            else:
                Ju[7:10, 0:3] = R / self.mass
            
            # domega_dt/dtau = I^-1
            Ju[10:13, 3:6] = self.inertia_inv
            h = self.inertia @ omega
            Jx[10:13, 10:13] = self.inertia_inv @ (_skew(h) - _skew(omega) @ self.inertia)
            
            # Simplified quaternion Jacobian
            Jx[3:7, 3:7] = np.eye(4) * 0.5
            Jx[3:7, 10:13] = 0.5 * np.eye(4)[:, :3]
            
            # Store Jacobians in data
            if hasattr(data, 'Jx'):
                data.Jx[:] = Jx
            if hasattr(data, 'Ju'):
                data.Ju[:] = Ju
        except Exception as e:
            print(f"Error in dForward: {e}")
            import traceback
            traceback.print_exc()
            raise


class SE3Dynamics(aligator.StageFunction):
    """
    Simplified SE3 dynamics for a rigid body (implements one-step integration)
    State: [position(3), quaternion(4), linear_vel(3), angular_vel(3)] = 13D
    Control: [force(3), torque(3)] = 6D
    This implements x_{k+1} = f(x_k, u_k) directly (one-step integration)
    """
    def __init__(self, ndx: int, nu: int, mass: float, dt: float):
        self.mass = mass
        self.dt = dt
        # Inertia matrix (simplified as identity, can be customized)
        self.inertia = np.eye(3)
        self.inertia_inv = np.linalg.inv(self.inertia)
        super().__init__(ndx, nu, ndx)
        # Store for __getinitargs__
        self._ndx = ndx
        self._nu = nu
    
    def __getinitargs__(self):
        return (self._ndx, self._nu, self.mass, self.dt)
    
    def evaluate(self, x, u, data):
        """
        x: [p(3), q(4), v(3), omega(3)] = 13D
        u: [f(3), tau(3)] = 6D
        Returns: x_next (integrated state)
        """
        p = x[0:3]
        q = x[3:7]
        v = x[7:10]
        omega = x[10:13]
        
        f = u[0:3]
        tau = u[3:6]
        
        # Normalize quaternion
        q = q / np.linalg.norm(q)
        
        # Convert quaternion to rotation matrix
        quat = pin.Quaternion(q[3], q[0], q[1], q[2])  # w, x, y, z
        R = quat.toRotationMatrix()
        
        # Dynamics: double integrator with rotation
        # Position update: p_next = p + v * dt
        p_next = p + v * self.dt
        
        # Velocity update: v_next = v + (R @ f / m + g) * dt
        gravity = np.array([0, 0, -9.81])
        v_next = v + (R @ f / self.mass + gravity) * self.dt
        
        # Quaternion update: q_next = q * exp(omega * dt / 2)
        omega_norm = np.linalg.norm(omega)
        if omega_norm > 1e-6:
            axis = omega / omega_norm
            angle = omega_norm * self.dt
            dq = pin.Quaternion(pin.AngleAxis(angle, axis))
            quat_next = quat * dq
        else:
            quat_next = quat
        
        # Angular velocity update: omega_next = omega + I^-1 @ tau * dt
        omega_next = omega + self.inertia_inv @ tau * self.dt
        
        # Pack next state
        q_next = np.array([quat_next.x, quat_next.y, quat_next.z, quat_next.w])
        data.value[:] = np.concatenate([p_next, q_next, v_next, omega_next])
    
    def computeJacobians(self, x, u, data):
        """
        Compute Jacobians of the dynamics
        """
        p = x[0:3]
        q = x[3:7]
        v = x[7:10]
        omega = x[10:13]
        
        f = u[0:3]
        tau = u[3:6]
        
        # Normalize quaternion
        q = q / np.linalg.norm(q)
        quat = pin.Quaternion(q[3], q[0], q[1], q[2])
        R = quat.toRotationMatrix()
        
        # Initialize Jacobians
        Jx = np.zeros((self.ndx, self.ndx))
        Ju = np.zeros((self.ndx, self.nu))
        
        # dp_next/dp = I
        Jx[0:3, 0:3] = np.eye(3)
        
        # dp_next/dv = I * dt
        Jx[0:3, 7:10] = np.eye(3) * self.dt
        
        # dp_next/dq: depends on rotation (simplified, zero for small changes)
        # dp_next/domega: zero
        
        # dv_next/dp: zero
        # dv_next/dv = I
        Jx[7:10, 7:10] = np.eye(3)
        
        # dv_next/dq: derivative of R @ f with respect to q
        # This is complex, simplified as zero for now
        # In practice, use quaternion derivative formulas
        
        # dv_next/df = R / m * dt
        Ju[7:10, 0:3] = R / self.mass * self.dt
        
        # dq_next/dq: quaternion propagation Jacobian (simplified)
        Jx[3:7, 3:7] = np.eye(4)  # Simplified
        
        # dq_next/domega: quaternion derivative w.r.t. angular velocity
        # Simplified linearization
        omega_norm = np.linalg.norm(omega)
        if omega_norm > 1e-6:
            Jx[3:7, 10:13] = self.dt * 0.5 * np.array([
                [q[3], -q[2], q[1]],
                [q[2], q[3], -q[0]],
                [-q[1], q[0], q[3]],
                [-q[0], -q[1], -q[2]]
            ])
        
        # domega_next/domega = I
        Jx[10:13, 10:13] = np.eye(3)
        
        # domega_next/dtau = I^-1 * dt
        Ju[10:13, 3:6] = self.inertia_inv * self.dt
        
        data.Jx[:] = Jx
        data.Ju[:] = Ju


class SE3MPC:
    """
    SE3 MPC controller using Aligator for trajectory optimization.
    
    Parameters:
        mass: Mass of the rigid body (kg)
        dt: Time step for discretization (seconds). Recommended: 0.01-0.05 (20-100 Hz)
        horizon: Prediction horizon (number of steps). Recommended: 30-100 steps.
                Total prediction time = horizon * dt
                - Short horizon (20-30): Fast computation, good for reactive control
                - Medium horizon (40-60): Balanced performance (recommended)
                - Long horizon (70-100): Better long-term planning, slower computation
    """
    
    def __init__(self, mass=1.0, dt=0.02, horizon=50, minimize_z_force=True,
                 allocation_matrix=None, thrust_min=0.0, thrust_max=40.0, cone_angle=None,
                 track_orientation=True, inertia_matrix=None, body_z_only=False,
                 energy_reg_weight=1.0):
        """
        Parameters:
            mass: 质量 (kg)
            dt: 时间步长 (秒)
            horizon: 预测时域 (步数)
            minimize_z_force: 是否最小化z方向力
            allocation_matrix: (6, n_rotors) 分配矩阵，如果为None则使用直接控制（force+torque）
            thrust_min: 每个旋翼的最小推力（标量或数组）
            thrust_max: 每个旋翼的最大推力（标量或数组）
            inertia_matrix: 刚体惯量矩阵(3x3)，如果为None则使用单位阵
            energy_reg_weight: 最小能量正则权重（L2控制能量代理，0表示关闭）
        """
        self.mass = mass
        self.dt = dt
        self.horizon = horizon
        self.track_orientation = track_orientation
        self.body_z_only = bool(body_z_only)
        self.energy_reg_weight = float(max(energy_reg_weight, 0.0))
        self.inertia_matrix = np.array(inertia_matrix, dtype=np.float64).reshape(3, 3) if inertia_matrix is not None else np.eye(3)
        
        # State dimension: [p(3), q(4), v(3), omega(3)] = 13
        # Tangent space dimension for SE3: 6 (position 3 + rotation 3)
        # But we use full state representation
        self.nx = 13  # Full state dimension
        self.ndx = 13  # Tangent space dimension (simplified)
        
        # 推力分配配置
        if allocation_matrix is not None:
            self.allocation_matrix = np.array(allocation_matrix)
            self.n_rotors = self.allocation_matrix.shape[1]
            self.nu = self.n_rotors  # 控制输入：各旋翼的推力
            self.use_thrust_allocation = True
            self.thrust_allocator = ThrustAllocation(
                self.allocation_matrix, 
                thrust_min=thrust_min, 
                thrust_max=thrust_max,
                cone_angle=cone_angle
            )
            # Hover参考推力：用于控制代价中心和初始化，避免坍缩到零/负推力局部最优
            hover_per_rotor = self.mass * 9.81 / self.n_rotors
            self.u_hover = np.full(self.nu, hover_per_rotor)
        else:
            self.allocation_matrix = None
            self.n_rotors = None
            self.nu = 6   # Control: [force(3), torque(3)]
            self.use_thrust_allocation = False
            self.thrust_allocator = None
            self.u_hover = None
        
        # Create a simple Euclidean space (we'll handle SE3 constraints in cost)
        # For proper SE3 manifold, would need aligator.manifolds.SE3Manifold if available
        self.space = aligator.manifolds.EuclideanSpace(self.ndx)
        
        # Create ODE and integrator using global space cache
        # Store space in global cache
        key = (self.ndx,)
        if key not in _global_space_cache:
            _global_space_cache[key] = self.space
        
        # 创建ODE（支持推力分配）
        if self.use_thrust_allocation:
            self.ode = SE3DynamicsODEWithThrustAllocation(
                _global_space_cache[key], 
                self.nu, 
                self.mass, 
                self.allocation_matrix,
                self.inertia_matrix,
            )
        else:
            self.ode = SE3DynamicsODE(
                _global_space_cache[key], self.nu, self.mass, self.inertia_matrix, self.body_z_only
            )
        
        self.integrator = aligator.dynamics.IntegratorRK2(self.ode, self.dt)
        
        # Cost weights
        self.w_pos = 10.0 * np.eye(3)  # Position tracking
        # 仅位置跟踪时，提高位置权重，强化对航点的吸引
        if not self.track_orientation:
            self.w_pos = 30.0 * np.eye(3)
        self.w_rot = 5.0 * np.eye(3)   # Rotation tracking (log map)
        self.w_vel = 0.1 * np.eye(3)   # Linear velocity
        self.w_omega = 0.1 * np.eye(3) # Angular velocity

        # Force penalty: can set different weights for x, y, z directions
        # Higher weight = stronger penalty = minimize that direction more
        if minimize_z_force:
            # Minimize z-direction force more (positive z is upward)
            # z-direction (index 2) has 10x higher weight to minimize upward force
            self.w_force = np.diag([0.01, 0.01, 0.1])  # [Fx, Fy, Fz] weights: [0.01, 0.01, 0.1]
        else:
            # Equal weights for all directions
            self.w_force = 0.01 * np.eye(3)
        
        # Torque penalty：适当加大，抑制大扭矩/跳变
        # 原来是 0.01 * I，容易出现为追踪姿态而给出很大的瞬时扭矩
        self.w_torque = 0.1 * np.eye(3)
    
    def create_stage(
        self,
        xdes,
        Rdes=None,
        is_waypoint=False,
        waypoint_weight=1000.0,
        dt=None,
        rot_weight_scale=1.0,
        waypoint_pos_extra_scale=1.0,
        admm_target_wrench=None,
        admm_penalty_weight=None,
        obstacles=None,
        collision_weight=1000.0,
        # 新增：时间优化和平滑性选项
        enable_time_optimal=False,
        time_weight=0.1,
        enable_smoothness=False,
        x_prev=None,
        u_prev=None,
        smooth_weight=0.1,
        # 新增：置信域约束选项
        enable_trust_region=False,
        x_ref_trust=None,
        u_ref_trust=None,
        delta_x_max=2.0,
        delta_u_max=10.0,
        trust_weight=100.0,
    ):
        """
        Create a stage for the MPC
        xdes: desired state [p(3), q(4), v(3), omega(3)]
        Rdes: desired rotation matrix (3x3), if None, computed from quaternion in xdes
        is_waypoint: If True, use higher weights to enforce waypoint constraint
        waypoint_weight: Multiplier for waypoint weights (default: 1000.0)
        dt: Time step for this stage (if None, uses self.dt)
        rot_weight_scale: Rotation cost scale factor (for segmented attitude softening)
        waypoint_pos_extra_scale: Extra multiplier for position cost at waypoint stage only
        """
        rcost = aligator.CostStack(self.space, self.nu)
        
        # Weight multiplier for waypoints
        w_mult = waypoint_weight if is_waypoint else 1.0
        
        # Position error cost - use StateErrorResidual with selection matrix
        state_res = aligator.StateErrorResidual(self.space, self.nu, xdes)
        # Selection matrix: extract first 3 elements (position) from state error
        pos_selection = np.hstack([np.eye(3), np.zeros((3, self.ndx - 3))])
        pos_res = aligator.LinearFunctionComposition(
            state_res, pos_selection, np.zeros(3)
        )
        pos_weight = w_mult * self.w_pos
        if is_waypoint:
            pos_weight = waypoint_pos_extra_scale * pos_weight
        rcost.addCost(aligator.QuadraticResidualCost(self.space, pos_res, pos_weight))
        
        # Rotation error cost (using rotation matrix on SE3 manifold)
        if self.track_orientation:
            if Rdes is None:
                # Convert quaternion to rotation matrix
                q_des = xdes[3:7]
                q_des = q_des / np.linalg.norm(q_des)
                quat_des = pin.Quaternion(q_des[3], q_des[0], q_des[1], q_des[2])
                Rdes = quat_des.toRotationMatrix()

            rot_res = SE3RotationResidual(self.space.ndx, self.nu, Rdes)
            rcost.addCost(
                aligator.QuadraticResidualCost(
                    self.space, rot_res, (w_mult * rot_weight_scale) * self.w_rot
                )
            )
        
        # Velocity cost - extract linear velocity (indices 7-9)
        vel_selection = np.zeros((3, self.ndx))
        vel_selection[0, 7] = 1.0
        vel_selection[1, 8] = 1.0
        vel_selection[2, 9] = 1.0
        vel_res = aligator.LinearFunctionComposition(
            state_res, vel_selection, np.zeros(3)
        )
        rcost.addCost(aligator.QuadraticResidualCost(self.space, vel_res, self.w_vel))
        
        # Angular velocity cost - extract angular velocity (indices 10-12)
        omega_selection = np.zeros((3, self.ndx))
        omega_selection[0, 10] = 1.0
        omega_selection[1, 11] = 1.0
        omega_selection[2, 12] = 1.0
        omega_res = aligator.LinearFunctionComposition(
            state_res, omega_selection, np.zeros(3)
        )
        rcost.addCost(aligator.QuadraticResidualCost(self.space, omega_res, self.w_omega))
        
        # Control cost
        if self.use_thrust_allocation:
            # 推力分配模式：控制代价围绕hover推力，而不是0
            # 这样避免求解器坍缩到“零/负推力 + 自由落体”的坏局部最优
            # 围绕hover的控制正则，数值上需要足够大以避免发散到极端推力
            w_u = 0.2 * np.eye(self.nu)
            u_ref = self.u_hover.copy()
        else:
            # 直接控制force和torque
            w_u = np.block([[self.w_force, np.zeros((3, 3))],
                           [np.zeros((3, 3)), self.w_torque]])
            u_ref = np.zeros(self.nu)
        rcost.addCost(aligator.QuadraticControlCost(self.space, u_ref, w_u))

        # 最小能量正则（L2控制输入），作为与主跟踪目标并行的温和正则项
        if self.energy_reg_weight > 0.0:
            w_energy = self.energy_reg_weight * np.eye(self.nu)
            rcost.addCost(
                aligator.QuadraticControlCost(
                    self.space, np.zeros(self.nu), w_energy
                )
            )
        
        # ADMM惩罚项：||u_k - (A@T_k - lambda_k/ρ)||^2
        # 这是ADMM的核心：让DDP在优化时考虑QP的约束
        # 如果提供了admm_target_wrench，说明这是ADMM迭代，需要添加惩罚项
        if admm_target_wrench is not None and admm_penalty_weight is not None:
            # admm_target_wrench = A@T_k - lambda_k/ρ (6,)
            # 惩罚项：||u - admm_target_wrench||^2 * admm_penalty_weight
            # 使用QuadraticControlCost，设置u_ref为admm_target_wrench
            # 权重矩阵使用admm_penalty_weight（通常是ρ）
            w_admm = admm_penalty_weight * np.eye(self.nu)
            rcost.addCost(aligator.QuadraticControlCost(
                self.space, admm_target_wrench, w_admm
            ))
        
        # 碰撞避免约束
        if obstacles is not None and len(obstacles) > 0:
            try:
                # 确保障碍物数据格式正确（转换为numpy数组）
                obstacles_clean = []
                for obs in obstacles:
                    obs_clean = {
                        'center': np.array(obs['center'], dtype=np.float64).flatten().tolist(),
                        'radius': float(obs['radius']),
                        'safety_margin': float(obs.get('safety_margin', 0.2))
                    }
                    obstacles_clean.append(obs_clean)
                
                collision_res = CollisionAvoidanceResidual(self.ndx, self.nu, obstacles_clean)
                # 使用高权重确保避开障碍物
                rcost.addCost(aligator.QuadraticResidualCost(
                    self.space, collision_res, collision_weight * np.eye(1)
                ))
            except Exception as e:
                print(f"  [Warning] Failed to add collision constraint: {e}")
                import traceback
                traceback.print_exc()
        
        # 时间优化：最小化时间步长（让轨迹更快）
        if enable_time_optimal:
            try:
                from time_optimal_trust_region import TimeOptimalCost
                time_cost_res = TimeOptimalCost(self.ndx, self.nu, dt_ref=self.dt, weight=time_weight)
                rcost.addCost(aligator.QuadraticResidualCost(
                    self.space, time_cost_res, np.eye(1)
                ))
            except ImportError:
                print(f"  [Warning] time_optimal_trust_region module not found, skipping time optimal cost")
            except Exception as e:
                print(f"  [Warning] Failed to add time optimal cost: {e}")
        
        # 平滑性约束：惩罚状态和控制的变化率（让轨迹更平坦）
        if enable_smoothness and x_prev is not None and u_prev is not None:
            try:
                from time_optimal_trust_region import SmoothnessCost
                smooth_cost_res = SmoothnessCost(self.ndx, self.nu, x_prev, u_prev, smooth_weight)
                rcost.addCost(aligator.QuadraticResidualCost(
                    self.space, smooth_cost_res, np.eye(1)
                ))
            except ImportError:
                print(f"  [Warning] time_optimal_trust_region module not found, skipping smoothness cost")
            except Exception as e:
                print(f"  [Warning] Failed to add smoothness cost: {e}")
        
        # 置信域约束：限制在参考轨迹附近（让轨迹更可信）
        if enable_trust_region and x_ref_trust is not None and u_ref_trust is not None:
            try:
                from time_optimal_trust_region import TrustRegionResidual
                trust_res = TrustRegionResidual(
                    self.ndx, self.nu, x_ref_trust, u_ref_trust,
                    delta_x_max, delta_u_max
                )
                rcost.addCost(aligator.QuadraticResidualCost(
                    self.space, trust_res, trust_weight * np.eye(1)
                ))
            except ImportError:
                print(f"  [Warning] time_optimal_trust_region module not found, skipping trust region constraint")
            except Exception as e:
                print(f"  [Warning] Failed to add trust region constraint: {e}")
        
        # 如果使用推力分配，预先添加推力范围约束（软约束）
        # 注意：暂时只使用软约束，避免Boost.Python错误
        # 如果ThrustBoundsResidual导致问题，可以暂时禁用它，只使用控制成本
        # 设置 use_thrust_bounds_residual = False 来禁用
        use_thrust_bounds_residual = True
        
        if self.use_thrust_allocation and use_thrust_bounds_residual:
            # 为每个旋翼添加高权重的推力范围约束（软约束）
            try:
                for i in range(self.nu):
                    thrust_bounds_res = ThrustBoundsResidual(
                        self.ndx, self.nu, i,
                        self.thrust_allocator.thrust_min[i],
                        self.thrust_allocator.thrust_max[i]
                    )
                    # 添加高权重的成本函数（权重1000.0）
                    rcost.addCost(aligator.QuadraticResidualCost(
                        self.space, thrust_bounds_res, 1000.0 * np.eye(1)
                    ))
            except Exception as e:
                print(f"Warning: Could not add thrust bounds residual: {e}")
                print(f"  Continuing without thrust bounds constraint...")
                print(f"  Note: Thrust constraints will be enforced only through control cost")
                import traceback
                traceback.print_exc()
        elif self.use_thrust_allocation and not use_thrust_bounds_residual:
            # 只使用控制成本，但增加权重以更好地约束推力
            # 注意：这不能完全保证推力在范围内，但可以减少超出范围的情况
            pass  # 控制成本已经在上面添加了
        
        # Use specified dt or default
        stage_dt = dt if dt is not None else self.dt
        
        # Create integrator with specified time step
        # If dt is different, create a new integrator with that dt
        if stage_dt != self.dt:
            # Create a new ODE instance for this stage (needs different dt)
            # Note: We need to create a new dynamics object with the new dt
            if self.use_thrust_allocation:
                # 如果使用推力分配，需要传递分配矩阵
                # 确保使用正确的空间缓存
                key = (self.ndx,)
                if key not in _global_space_cache:
                    _global_space_cache[key] = self.space
                stage_ode = SE3DynamicsODEWithThrustAllocation(
                    _global_space_cache[key], 
                    self.nu, 
                    self.mass, 
                    self.allocation_matrix,
                    self.inertia_matrix,
                )
            else:
                stage_ode = SE3DynamicsODE(
                    _global_space_cache[(self.ndx,)], self.nu, self.mass, self.inertia_matrix, self.body_z_only
                )
            stage_integrator = aligator.dynamics.IntegratorRK2(stage_ode, stage_dt)
        else:
            # Use default integrator
            stage_integrator = self.integrator
        
        # Create stage model with integrator
        stm = aligator.StageModel(rcost, stage_integrator)
        
        # 如果使用推力分配，添加推力约束
        # 注意：暂时只使用软约束（高权重成本函数），避免Boost.Python错误
        # 硬约束（BoxConstraint）在Python API中可能有问题，暂时禁用
        if self.use_thrust_allocation:
            # 软约束已经在创建rcost时添加了（第1055-1067行）
            # 这里不再添加硬约束，避免Boost.Python错误
            pass
        
        return stm
    
    def solve(self, x0, xdes_list, max_iters=50, Rdes_list=None, use_multiple_shooting=False,
              dt_list=None, arrival_times=None, steps_per_segment=None, terminal_velocity_zero=True,
              terminal_vel_weight_mult=100.0, terminal_omega_weight_mult=20.0,
              xs_init=None, us_init=None,
              T_admm=None, lambda_admm=None, admm_rho=None, A_alloc=None,
              obstacles=None, collision_weight=1000.0,
              # 新增：时间优化和平滑性选项
              enable_time_optimal=False,
              time_weight=0.1,
              enable_smoothness=False,
              smooth_weight=0.1,
              # 新增：置信域约束选项
              enable_trust_region=False,
              delta_x_max=2.0,
              delta_u_max=10.0,
              trust_weight=100.0):
        """
        Solve the MPC problem with multiple desired points
        
        Args:
            x0: initial state [p(3), q(4), v(3), omega(3)]
            xdes_list: list of desired states, or single state (will be converted to list)
                       If list, each stage uses corresponding desired state
            Rdes_list: list of desired rotation matrices (3x3), or None
                       If None, computed from quaternions in xdes_list
            use_multiple_shooting: If True, use multiple shooting method to ensure
                                  trajectory passes through each waypoint exactly
            dt_list: list of time steps for each stage (if None, uses self.dt for all stages)
                     If list length < horizon, repeats last value or uses self.dt
            arrival_times: list of desired arrival times for each waypoint (in seconds)
                          If provided, will compute steps_per_segment based on arrival times
                          Example: [0.5, 1.0, 1.5] means waypoint 1 at 0.5s, waypoint 2 at 1.0s, etc.
            steps_per_segment: list of steps for each segment (if provided, overrides arrival_times)
                              Example: [100, 150, 110] means segment 1 has 100 steps, segment 2 has 150 steps, etc.
                              Must sum to horizon if provided
            terminal_velocity_zero: If True, enforce zero velocity (linear and angular) at terminal state
            terminal_vel_weight_mult: terminal linear velocity soft-constraint multiplier
            terminal_omega_weight_mult: terminal angular velocity soft-constraint multiplier
        """
        # Convert single state to list if needed
        if not isinstance(xdes_list, list):
            xdes_list = [xdes_list] * self.horizon
        
        # Convert single rotation matrix to list if needed
        if Rdes_list is None:
            Rdes_list = [None] * self.horizon
        elif not isinstance(Rdes_list, list):
            Rdes_list = [Rdes_list] * self.horizon
        
        num_waypoints = len(xdes_list)
        
        if use_multiple_shooting and num_waypoints > 1:
            # Multiple shooting: divide horizon into segments, one per waypoint
            # Each segment ends at a waypoint with high-weight constraint
            print(f"Using multiple shooting method with {num_waypoints} waypoints")
            
            # Compute steps per segment based on steps_per_segment, arrival_times, or equal distribution
            if steps_per_segment is not None and len(steps_per_segment) == num_waypoints:
                # Direct specification of steps per segment (highest priority)
                print(f"  Using specified steps per segment: {steps_per_segment}")
                # Verify sum matches horizon
                total_specified = sum(steps_per_segment)
                if total_specified != self.horizon:
                    print(f"  Warning: steps_per_segment sum ({total_specified}) != horizon ({self.horizon})")
                    print(f"  Scaling to match horizon...")
                    scale = self.horizon / total_specified
                    steps_per_segment = [max(1, int(np.round(s * scale))) for s in steps_per_segment]
                    # Adjust to exactly match horizon
                    diff = self.horizon - sum(steps_per_segment)
                    if diff != 0:
                        steps_per_segment[-1] += diff
                    print(f"  Adjusted steps per segment: {steps_per_segment}")
            elif arrival_times is not None and len(arrival_times) == num_waypoints:
                # Use specified arrival times to compute steps
                print(f"  Using specified arrival times: {arrival_times} seconds")
                steps_per_segment = []
                prev_time = 0.0
                for i, arr_time in enumerate(arrival_times):
                    if i == 0:
                        segment_time = arr_time
                    else:
                        segment_time = arr_time - prev_time
                    # Compute steps needed: segment_time / dt
                    # Use average dt if dt_list varies
                    if dt_list is None or isinstance(dt_list, (int, float)):
                        avg_dt = self.dt if dt_list is None else (dt_list if isinstance(dt_list, (int, float)) else self.dt)
                    else:
                        # Estimate average dt for this segment
                        avg_dt = self.dt  # Default, will be refined later
                    n_steps = max(1, int(np.round(segment_time / avg_dt)))
                    steps_per_segment.append(n_steps)
                    prev_time = arr_time
                
                # Adjust total to match horizon
                total_steps = sum(steps_per_segment)
                if total_steps != self.horizon:
                    # Scale proportionally
                    scale = self.horizon / total_steps
                    steps_per_segment = [max(1, int(np.round(s * scale))) for s in steps_per_segment]
                    # Adjust to exactly match horizon
                    diff = self.horizon - sum(steps_per_segment)
                    if diff != 0:
                        steps_per_segment[-1] += diff
            else:
                # Equal distribution (original method)
                steps_per_waypoint = self.horizon // num_waypoints
                remainder = self.horizon % num_waypoints
                steps_per_segment = [steps_per_waypoint + (1 if i < remainder else 0) for i in range(num_waypoints)]
            
            # Distribute horizon steps among waypoints
            remainder = self.horizon - sum(steps_per_segment)
            if remainder != 0:
                # Adjust last segment
                steps_per_segment[-1] += remainder
            
            # Create waypoint stage indices (where waypoints should be reached)
            waypoint_stage_indices = []
            current_stage = 0
            
            for i in range(num_waypoints):
                n_steps = steps_per_segment[i]
                current_stage += n_steps
                waypoint_stage_indices.append(current_stage - 1)  # Stage index (0-indexed)
            
            print(f"  Waypoint stage indices: {waypoint_stage_indices}")
            print(f"  Steps per segment: {steps_per_segment}")
            
            # Print actual arrival times
            if arrival_times is not None:
                print(f"  Desired arrival times: {arrival_times} seconds")
                # Compute actual arrival times based on dt_list
                actual_times = []
                current_time = 0.0
                seg_start = 0
                for seg_idx, n_steps in enumerate(steps_per_segment):
                    if dt_list is None or isinstance(dt_list, (int, float)):
                        dt_seg = self.dt if dt_list is None else (dt_list if isinstance(dt_list, (int, float)) else self.dt)
                    else:
                        dt_seg = dt_list[seg_start] if seg_start < len(dt_list) else (dt_list[-1] if dt_list else self.dt)
                    segment_time = n_steps * dt_seg
                    current_time += segment_time
                    actual_times.append(current_time)
                    seg_start += n_steps
                print(f"  Actual arrival times: {[f'{t:.3f}' for t in actual_times]} seconds")
            
            # Prepare dt_list for each segment
            if dt_list is None:
                # Use default dt for all stages
                dt_list = [self.dt] * self.horizon
            elif isinstance(dt_list, (int, float)):
                # Single value, use for all stages
                dt_list = [dt_list] * self.horizon
            elif len(dt_list) < self.horizon:
                # Extend dt_list to match horizon
                if len(dt_list) == num_waypoints:
                    # dt_list specifies dt for each segment
                    dt_list_expanded = []
                    for seg_idx, n_steps in enumerate(steps_per_segment):
                        dt_seg = dt_list[seg_idx] if seg_idx < len(dt_list) else dt_list[-1]
                        dt_list_expanded.extend([dt_seg] * n_steps)
                    dt_list = dt_list_expanded
                else:
                    # Repeat last value
                    dt_list = dt_list + [dt_list[-1]] * (self.horizon - len(dt_list))
            
            # Print time step information
            if len(set(dt_list)) > 1:
                print(f"  Time steps per segment:")
                seg_start = 0
                for seg_idx, n_steps in enumerate(steps_per_segment):
                    dt_seg = dt_list[seg_start]
                    total_time = n_steps * dt_seg
                    print(f"    Segment {seg_idx+1}: dt={dt_seg:.4f}s, {n_steps} steps, total={total_time:.3f}s")
                    seg_start += n_steps
            else:
                print(f"  Time step: {dt_list[0]:.4f}s (uniform)")
            
            # Create stages with waypoint constraints
            stages = []
            waypoint_idx = 0
            # Waypoint窗口加权：让航点前后若干步也增强位置代价，避免“单点发力”
            waypoint_window_half_width = 5
            
            for i in range(self.horizon):
                # Determine which waypoint this stage should target
                if waypoint_idx < len(waypoint_stage_indices) and i <= waypoint_stage_indices[waypoint_idx]:
                    # This stage is in the segment leading to waypoint_idx
                    target_waypoint = waypoint_idx
                else:
                    # Move to next waypoint
                    waypoint_idx = min(waypoint_idx + 1, num_waypoints - 1)
                    target_waypoint = waypoint_idx
                
                # Get time step for this stage
                stage_dt = dt_list[i] if i < len(dt_list) else dt_list[-1] if dt_list else self.dt
                
                # Check if this is a waypoint stage
                is_waypoint_stage = i in waypoint_stage_indices
                # 距离最近航点的步数（用于窗口加权）
                nearest_wp_dist = min(abs(i - wp_stage) for wp_stage in waypoint_stage_indices)
                in_waypoint_window = nearest_wp_dist <= waypoint_window_half_width
                # 线性衰减窗口权重：中心为1，边缘接近0
                if in_waypoint_window:
                    window_alpha = (waypoint_window_half_width + 1 - nearest_wp_dist) / (waypoint_window_half_width + 1)
                else:
                    window_alpha = 0.0
                
                # Create stage with target waypoint and specified time step
                # Pass is_waypoint=True if this is a waypoint stage to apply higher weights
                # Use even higher weight for thrust allocation mode to compensate for reduced control authority
                if self.use_thrust_allocation:
                    waypoint_weight_mult = 25000.0 if (not self.track_orientation) else 10000.0
                else:
                    # 直接控制模式下：整体提高 waypoint 权重，让 DDP 更严格通过每个航点
                    waypoint_weight_mult = 50000.0  # 大幅提高基础权重（从8000.0提高到50000.0）
                    # 对第一个航点增加特殊权重（因为第一个点误差通常较大）
                    if target_waypoint == 0:
                        waypoint_weight_mult *= 3.0  # 第一个点再 *3.0（从2.5提高到3.0）
                    # 如果有多个航点，则对"中间"航点使用最激进的权重（确保通过）
                    elif num_waypoints > 2 and target_waypoint not in (0, num_waypoints - 1):
                        waypoint_weight_mult *= 15.0  # 中间点再 *15（从10提高到15）
                    # 对于只有2个航点的情况，第二个航点也使用高权重
                    elif num_waypoints == 2 and target_waypoint == 1:
                        waypoint_weight_mult *= 8.0  # 第二个点再 *8（从5提高到8）
                # 推力分配模式下：按段逐步降低姿态代价（前段更重姿态，后段更重位置可达）
                if self.use_thrust_allocation:
                    rot_weight_scale = max(0.25, 1.0 - 0.35 * target_waypoint)
                    if is_waypoint_stage:
                        waypoint_pos_extra_scale = 50.0  # 增大权重
                    else:
                        # 窗口内给予中等额外位置权重，窗口外保持1.0
                        waypoint_pos_extra_scale = 1.0 + 15.0 * window_alpha  # 增大权重
                else:
                    rot_weight_scale = 1.0
                    # 对第一个航点增加额外的位置权重
                    if target_waypoint == 0:
                        waypoint_pos_extra_scale = 1.0 + 5.0 * window_alpha if in_waypoint_window else 1.0
                    # 对中间航点使用最激进的位置权重
                    elif num_waypoints > 2 and target_waypoint not in (0, num_waypoints - 1):
                        waypoint_pos_extra_scale = 1.0 + 15.0 * window_alpha if in_waypoint_window else 1.0
                    # 对于只有2个航点的情况，第二个航点也使用高权重
                    elif num_waypoints == 2 and target_waypoint == 1:
                        waypoint_pos_extra_scale = 1.0 + 8.0 * window_alpha if in_waypoint_window else 1.0
                    # 最后一个航点：使用最高权重，确保终端精度
                    elif target_waypoint == num_waypoints - 1:
                        waypoint_pos_extra_scale = 1.0 + 20.0 * window_alpha if in_waypoint_window else 1.0
                        # 如果是最后一个航点，还要额外提高基础权重
                        if is_waypoint_stage:
                            waypoint_weight_mult *= 2.0  # 最后一个航点再 *2.0
                    else:
                        waypoint_pos_extra_scale = 1.0 + 2.0 * window_alpha if in_waypoint_window else 1.0
                
                # ADMM惩罚项：如果提供了T_admm和lambda_admm，计算目标wrench
                admm_target_wrench_k = None
                admm_penalty_weight_k = None
                if T_admm is not None and lambda_admm is not None and admm_rho is not None and A_alloc is not None:
                    if i < len(T_admm):
                        # admm_target_wrench = A@T_k - lambda_k/ρ
                        wrench_from_T_k = A_alloc @ T_admm[i]  # (6,)
                        admm_target_wrench_k = wrench_from_T_k - lambda_admm[i] / admm_rho
                        admm_penalty_weight_k = admm_rho
                
                # 准备时间优化、平滑性和置信域约束的参数
                x_prev_k = xs_init[i-1] if (xs_init is not None and i > 0) else None
                u_prev_k = us_init[i-1] if (us_init is not None and i > 0) else None
                x_ref_trust_k = xs_init[i] if (xs_init is not None and i < len(xs_init)) else xdes_list[target_waypoint]
                u_ref_trust_k = us_init[i] if (us_init is not None and i < len(us_init)) else np.zeros(self.nu)
                
                stage = self.create_stage(
                    xdes_list[target_waypoint], 
                    Rdes_list[target_waypoint], 
                    is_waypoint=is_waypoint_stage,
                    waypoint_weight=waypoint_weight_mult,  # Higher weight for waypoint stages
                    dt=stage_dt,
                    rot_weight_scale=rot_weight_scale,
                    waypoint_pos_extra_scale=waypoint_pos_extra_scale,
                    admm_target_wrench=admm_target_wrench_k,
                    admm_penalty_weight=admm_penalty_weight_k,
                    obstacles=obstacles,
                    collision_weight=collision_weight,
                    # 时间优化和平滑性
                    enable_time_optimal=enable_time_optimal,
                    time_weight=time_weight,
                    enable_smoothness=enable_smoothness and (x_prev_k is not None and u_prev_k is not None),
                    x_prev=x_prev_k,
                    u_prev=u_prev_k,
                    smooth_weight=smooth_weight,
                    # 置信域约束
                    enable_trust_region=enable_trust_region,
                    x_ref_trust=x_ref_trust_k,
                    u_ref_trust=u_ref_trust_k,
                    delta_x_max=delta_x_max,
                    delta_u_max=delta_u_max,
                    trust_weight=trust_weight,
                )
                
                # Add additional high-weight constraint if this is a waypoint stage
                # (This is a backup to ensure waypoint constraints are enforced)
                # For thrust allocation mode, use even higher weights to compensate for control limitations
                if is_waypoint_stage or in_waypoint_window:
                    if is_waypoint_stage:
                        wp_idx = waypoint_stage_indices.index(i)
                    else:
                        # 窗口内非中心点，使用最近航点索引
                        wp_idx = int(np.argmin([abs(i - wp_stage) for wp_stage in waypoint_stage_indices]))
                    xdes_wp = xdes_list[wp_idx]
                    Rdes_wp = Rdes_list[wp_idx]
                    
                    # Add position constraint at waypoint (very high weight)
                    state_res_wp = aligator.StateErrorResidual(self.space, self.nu, xdes_wp)
                    pos_selection = np.hstack([np.eye(3), np.zeros((3, self.ndx - 3))])
                    pos_res_wp = aligator.LinearFunctionComposition(
                        state_res_wp, pos_selection, np.zeros(3)
                    )
                    
                    # Add as constraint with very high weight (soft constraint via cost)
                    # Or use actual constraint if available
                    waypoint_cost = aligator.CostStack(self.space, self.nu)
                    waypoint_cost.addCost(aligator.QuadraticResidualCost(
                        self.space, pos_res_wp, 1000.0 * self.w_pos))  # Very high weight
                    
                    # Add rotation constraint
                    if self.track_orientation and Rdes_wp is not None:
                        rot_res_wp = SE3RotationResidual(self.space.ndx, self.nu, Rdes_wp)
                        waypoint_cost.addCost(aligator.QuadraticResidualCost(
                            self.space, rot_res_wp, 1000.0 * self.w_rot))
                    
                    # Combine waypoint cost with stage cost
                    # Note: We need to merge costs, but Aligator may not support this directly
                    # Instead, we'll modify the stage creation to include waypoint cost
                    # For now, we'll add it to the stage's cost stack
                    # This is a workaround - ideally we'd use constraints
                    # Use same weight multiplier as in create_stage
                    if self.use_thrust_allocation:
                        if not self.track_orientation:
                            center_mult = 500000.0  # 大幅增大权重
                            window_mult = 50000.0
                        else:
                            center_mult = 200000.0  # 增大权重
                            window_mult = 20000.0
                    else:
                        # 直接控制模式下：基础权重整体大幅增大
                        center_mult = 300000.0   # 从50000.0提高到300000.0（6倍）
                        window_mult = 100000.0   # 从15000.0提高到100000.0（约6.7倍）
                        # 对第一个 waypoint 增加特殊权重（因为第一个点误差通常较大）
                        if wp_idx == 0:
                            center_mult *= 3.0   # 第一个点中心权重 *3.0（从2.5提高到3.0）
                            window_mult *= 2.5   # 第一个点窗口权重 *2.5（从2.0提高到2.5）
                        # 对中间 waypoint 使用最激进的权重（确保通过）
                        elif len(waypoint_stage_indices) > 2 and wp_idx not in (0, len(waypoint_stage_indices) - 1):
                            center_mult *= 15.0   # 中间点中心权重 *15（从10提高到15）
                            window_mult *= 12.0   # 中间点窗口权重 *12（从8提高到12）
                        # 对于只有2个航点的情况，第二个航点也使用高权重
                        elif len(waypoint_stage_indices) == 2 and wp_idx == 1:
                            center_mult *= 8.0   # 第二个点中心权重 *8（从5提高到8）
                            window_mult *= 6.0   # 第二个点窗口权重 *6（从4提高到6）
                    backup_pos_weight_mult = center_mult if is_waypoint_stage else window_mult * window_alpha
                    backup_rot_weight_mult = 2000.0 if self.use_thrust_allocation else 5000.0
                    stage_cost = stage.cost
                    if hasattr(stage_cost, 'addCost'):
                        stage_cost.addCost(aligator.QuadraticResidualCost(
                            self.space, pos_res_wp, backup_pos_weight_mult * self.w_pos))
                        if self.track_orientation and Rdes_wp is not None:
                            rot_res_wp = SE3RotationResidual(self.space.ndx, self.nu, Rdes_wp)
                            stage_cost.addCost(aligator.QuadraticResidualCost(
                                self.space, rot_res_wp, backup_rot_weight_mult * rot_weight_scale * self.w_rot))
                
                stages.append(stage)
        else:
            # Original method: distribute waypoints across horizon
            # Ensure lists have correct length
            if len(xdes_list) < self.horizon:
                # Repeat last element if needed
                xdes_list = xdes_list + [xdes_list[-1]] * (self.horizon - len(xdes_list))
            if len(Rdes_list) < self.horizon:
                Rdes_list = Rdes_list + [Rdes_list[-1]] * (self.horizon - len(Rdes_list))
            
            # Create stages with different desired points
            # ADMM惩罚项：如果提供了T_admm和lambda_admm，计算目标wrench
            stages = []
            for i in range(self.horizon):
                admm_target_wrench_k = None
                admm_penalty_weight_k = None
                if T_admm is not None and lambda_admm is not None and admm_rho is not None and A_alloc is not None:
                    if i < len(T_admm):
                        # admm_target_wrench = A@T_k - lambda_k/ρ
                        wrench_from_T_k = A_alloc @ T_admm[i]  # (6,)
                        admm_target_wrench_k = wrench_from_T_k - lambda_admm[i] / admm_rho
                        admm_penalty_weight_k = admm_rho
                stages.append(self.create_stage(
                    xdes_list[i], Rdes_list[i],
                    admm_target_wrench=admm_target_wrench_k,
                    admm_penalty_weight=admm_penalty_weight_k,
                    obstacles=obstacles,
                    collision_weight=collision_weight,
                ))
        
        # Terminal cost (heavier weights) - use last desired point
        xdes_term = xdes_list[-1]
        Rdes_term = Rdes_list[-1]
        if Rdes_term is None:
            q_des = xdes_term[3:7]
            q_des = q_des / np.linalg.norm(q_des)
            quat_des = pin.Quaternion(q_des[3], q_des[0], q_des[1], q_des[2])
            Rdes_term = quat_des.toRotationMatrix()
        
        term_cost = aligator.CostStack(self.space, self.nu)
        state_res_term = aligator.StateErrorResidual(self.space, self.nu, xdes_term)
        
        # Position terminal cost（终点位置权重，比中间阶段更大）
        pos_selection = np.hstack([np.eye(3), np.zeros((3, self.ndx - 3))])
        pos_res_term = aligator.LinearFunctionComposition(
            state_res_term, pos_selection, np.zeros(3)
        )
        # 说明：
        # - 当只关心位置（track_orientation=False）时，终点位置可以更“硬”一些
        # - 当同时跟踪姿态时，位置和姿态会互相博弈，稍微降低一点位置倍率避免数值太硬
        #   （如果你只设置了一个终点航点，想让它“牢牢吸住”，可以再继续放大这里的系数）
        term_pos_mult = 2000.0 if (not self.track_orientation) else 1000.0  # 进一步提高终点位置权重
        term_cost.addCost(aligator.QuadraticResidualCost(
            self.space, pos_res_term, term_pos_mult * self.w_pos))
        
        # Rotation terminal cost
        if self.track_orientation:
            rot_res_term = SE3RotationResidual(self.space.ndx, self.nu, Rdes_term)
            term_cost.addCost(aligator.QuadraticResidualCost(
                self.space, rot_res_term, 100.0 * self.w_rot))
        
        # Terminal velocity constraint: set final linear velocity to zero (if enabled)
        if terminal_velocity_zero:
            vel_selection_term = np.zeros((3, self.ndx))
            vel_selection_term[0, 7] = 1.0  # vx
            vel_selection_term[1, 8] = 1.0  # vy
            vel_selection_term[2, 9] = 1.0  # vz
            # Desired terminal velocity is zero
            vel_des_term = np.zeros(3)
            vel_res_term = aligator.LinearFunctionComposition(
                state_res_term, vel_selection_term, -vel_des_term
            )
            # 轻度/中度软约束（倍率可调），用于抑制终端过冲
            term_cost.addCost(aligator.QuadraticResidualCost(
                self.space, vel_res_term, terminal_vel_weight_mult * self.w_vel))
            
            # Terminal angular velocity constraint: set final angular velocity to zero
            omega_selection_term = np.zeros((3, self.ndx))
            omega_selection_term[0, 10] = 1.0  # omegax
            omega_selection_term[1, 11] = 1.0  # omegay
            omega_selection_term[2, 12] = 1.0  # omegaz
            # Desired terminal angular velocity is zero
            omega_des_term = np.zeros(3)
            omega_res_term = aligator.LinearFunctionComposition(
                state_res_term, omega_selection_term, -omega_des_term
            )
            # 角速度约束一般可比线速度更弱，避免过度抑制机动
            term_cost.addCost(aligator.QuadraticResidualCost(
                self.space, omega_res_term, terminal_omega_weight_mult * self.w_omega))
        
        # Create problem
        problem = aligator.TrajOptProblem(x0, stages, term_cost)
        
        # Create solver
        solver = aligator.SolverProxDDP(1e-3, 1e-6, verbose=aligator.VerboseLevel.QUIET)
        solver.rollout_type = aligator.ROLLOUT_NONLINEAR
        solver.max_iters = max_iters
        solver.sa_strategy = aligator.SA_LINESEARCH_NONMONOTONE
        solver.force_initial_condition = True
        solver.filter.beta = 1e-5
        solver.setup(problem)
        
        # Initial guess
        # 如果提供了外部初始猜测，使用它们；否则使用默认初始化
        if xs_init is not None and len(xs_init) == self.horizon + 1:
            xs = [x.copy() for x in xs_init]
        else:
            xs = [x0.copy() for _ in range(self.horizon + 1)]
        
        if us_init is not None and len(us_init) == self.horizon:
            us = [u.copy() for u in us_init]
        elif self.use_thrust_allocation and self.u_hover is not None:
            us = [self.u_hover.copy() for _ in range(self.horizon)]
            # 仅位置跟踪时，用状态轨迹初值打破“对称悬停”局部最优（比直接扰动推力更稳定）
            enable_state_warmstart = True
            if enable_state_warmstart and (not self.track_orientation) and len(xdes_list) >= self.horizon:
                prev_pos = x0[0:3].copy()
                for k in range(1, self.horizon + 1):
                    xk = x0.copy()
                    p_des_k = xdes_list[k - 1][0:3]
                    xk[0:3] = p_des_k

                    v_des_k = (p_des_k - prev_pos) / max(self.dt, 1e-6)
                    v_des_k = np.clip(v_des_k, -2.0, 2.0)
                    xk[7:10] = v_des_k
                    xk[10:13] = 0.0

                    # 小角度引导：通过轻微俯仰/横滚给出水平加速度方向
                    pitch = float(np.clip(0.06 * v_des_k[0], -0.12, 0.12))
                    roll = float(np.clip(-0.06 * v_des_k[1], -0.12, 0.12))
                    cp, sp = np.cos(pitch), np.sin(pitch)
                    cr, sr = np.cos(roll), np.sin(roll)
                    R_pitch = np.array([[cp, 0.0, sp],
                                        [0.0, 1.0, 0.0],
                                        [-sp, 0.0, cp]])
                    R_roll = np.array([[1.0, 0.0, 0.0],
                                       [0.0, cr, -sr],
                                       [0.0, sr, cr]])
                    R_hint = R_pitch @ R_roll
                    try:
                        q_hint = pin.Quaternion(R_hint).coeffs()  # [x, y, z, w]
                        xk[3:7] = np.array([q_hint[0], q_hint[1], q_hint[2], q_hint[3]])
                    except Exception:
                        xk[3:7] = np.array([0.0, 0.0, 0.0, 1.0])

                    xs[k] = xk
                    prev_pos = p_des_k

            # 可选：仅位置跟踪时，给推力初值增加轻微破对称偏置
            # 默认关闭，避免在软约束配置下把优化推入极端控制区
            enable_position_warmstart = False
            if enable_position_warmstart and (not self.track_orientation) and self.nu == 4 and len(xdes_list) > 0:
                p_err = xdes_list[-1][0:3] - x0[0:3]
                pitch_bias = 0.18 * p_err[0]   # +My: T1-T3
                roll_bias = -0.18 * p_err[1]   # +Mx: T2-T4
                collective_bias = 0.04 * p_err[2]
                base_bias = np.array([pitch_bias, roll_bias, -pitch_bias, -roll_bias], dtype=float)

                for k in range(self.horizon):
                    # 前段偏置大，后段逐渐衰减，减少终端抖动
                    decay = np.exp(-3.0 * k / max(1, self.horizon))
                    uk = self.u_hover + collective_bias + decay * base_bias
                    us[k] = np.clip(uk, self.thrust_allocator.thrust_min, self.thrust_allocator.thrust_max)
        else:
            us = [np.zeros(self.nu) for _ in range(self.horizon)]
        
        # Solve
        solver.run(problem, xs, us)
        
        return solver, problem


class CollisionAvoidanceResidual(aligator.StageFunction):
    """
    碰撞避免约束残差函数
    计算当前位置到障碍物的距离，如果太近则返回惩罚值
    """
    def __init__(self, ndx: int, nu: int, obstacles):
        """
        ndx: 状态维度
        nu: 控制输入维度
        obstacles: 障碍物列表，每个障碍物是字典：
            {'center': [x, y, z], 'radius': r, 'safety_margin': m}
        """
        super().__init__(ndx, nu, 1)  # 输出1个标量（最小距离或惩罚值）
        self.obstacles = obstacles if obstacles is not None else []
        self._ndx = ndx
        self._nu = nu
    
    def __getinitargs__(self):
        return (self._ndx, self._nu, self.obstacles)
    
    def evaluate(self, x, u, data):
        """
        计算碰撞惩罚
        x: [p(3), q(4), v(3), omega(3)]
        返回：如果距离障碍物太近，返回惩罚值；否则返回0
        """
        try:
            pos = x[0:3]  # 提取位置
            
            min_violation = 0.0
            for obs in self.obstacles:
                center = np.asarray(obs['center'], dtype=np.float64).flatten()
                radius = float(obs['radius'])
                safety_margin = float(obs.get('safety_margin', 0.2))
                safety_dist = radius + safety_margin
                
                # 计算到障碍物中心的距离
                dist = np.linalg.norm(pos - center)
                
                # 如果距离小于安全距离，计算违反程度
                if dist < safety_dist:
                    violation = safety_dist - dist
                    # 使用指数惩罚，距离越近惩罚急剧增大（比平方更强）
                    # 使用 exp(10*violation) 来产生非常强的惩罚
                    violation_exp = np.exp(20.0 * violation) - 1.0  # 当violation=0时为0，violation增大时指数增长
                    min_violation = max(min_violation, violation_exp)
            
            data.value[0] = float(min_violation)
        except Exception as e:
            print(f"Error in CollisionAvoidanceResidual.evaluate: {e}")
            data.value[0] = 0.0
    
    def computeJacobians(self, x, u, data):
        """
        计算雅可比：∂(collision_penalty)/∂x
        """
        try:
            pos = x[0:3]
            
            # 找到最近的障碍物（违反最严重的）
            min_dist = np.inf
            closest_obs = None
            closest_violation = 0.0
            
            for obs in self.obstacles:
                center = np.asarray(obs['center'], dtype=np.float64).flatten()
                radius = float(obs['radius'])
                safety_margin = float(obs.get('safety_margin', 0.2))
                safety_dist = radius + safety_margin
                
                dist = np.linalg.norm(pos - center)
                if dist < safety_dist:
                    violation = safety_dist - dist
                    violation_exp = np.exp(20.0 * violation) - 1.0
                    if violation_exp > closest_violation:
                        closest_violation = violation_exp
                        closest_obs = obs
                        min_dist = dist
                        closest_violation_linear = violation  # 保存线性violation用于雅可比计算
            
            # 计算雅可比
            # data.Jx 的形状应该是 (1, ndx)，因为输出维度是1
            if hasattr(data, 'Jx'):
                data.Jx[:] = 0.0
                if closest_obs is not None and min_dist > 1e-6:
                    center = np.asarray(closest_obs['center'], dtype=np.float64).flatten()
                    direction = (pos - center) / min_dist  # 从障碍物指向当前位置的单位向量
                    # ∂(exp(20*violation)-1)/∂pos = 20*exp(20*violation) * ∂(violation)/∂pos = 20*exp(20*violation) * (-direction)
                    violation_linear = safety_dist - min_dist
                    grad_violation_exp = -20.0 * np.exp(20.0 * violation_linear) * direction
                    # data.Jx 形状是 (1, ndx)，所以用 data.Jx[0, 0:3]
                    if len(data.Jx.shape) == 2 and data.Jx.shape[0] == 1:
                        data.Jx[0, 0:3] = grad_violation_exp
                    elif len(data.Jx.shape) == 1:
                        data.Jx[0:3] = grad_violation_exp
                    else:
                        # 尝试根据实际形状赋值
                        if data.Jx.shape[0] >= 3:
                            data.Jx[0:3] = -direction
        
            if hasattr(data, 'Ju'):
                # data.Ju 的形状应该是 (1, nu)
                data.Ju[:] = 0.0
        except Exception as e:
            print(f"Error in CollisionAvoidanceResidual.computeJacobians: {e}")
            import traceback
            traceback.print_exc()
            if hasattr(data, 'Jx'):
                data.Jx[:] = 0.0
            if hasattr(data, 'Ju'):
                data.Ju[:] = 0.0


class SE3RotationResidual(aligator.StageFunction):
    """Residual for SE3 rotation error using rotation matrix on SE3 manifold"""
    def __init__(self, ndx: int, nu: int, Rdes):
        """
        Rdes: desired rotation matrix (3x3)
        """
        self.Rdes = Rdes.copy()  # Store desired rotation matrix
        super().__init__(ndx, nu, 3)  # Output: 3D rotation error (log map)
        # Store for __getinitargs__
        self._ndx = ndx
        self._nu = nu
    
    def __getinitargs__(self):
        return (self._ndx, self._nu, self.Rdes)
    
    def evaluate(self, x, u, data):
        """
        Compute rotation error using rotation matrix on SE3 manifold
        x: [p(3), q(4), v(3), omega(3)]
        Returns: log map of rotation error (3D vector in so(3))
        """
        # Extract quaternion from state
        q = x[3:7]
        q = q / np.linalg.norm(q)  # Normalize
        
        # Convert quaternion to rotation matrix
        quat = pin.Quaternion(q[3], q[0], q[1], q[2])  # w, x, y, z
        R = quat.toRotationMatrix()
        
        # Compute rotation error on SE3 manifold: R_err = Rdes^T * R
        R_err = self.Rdes.T @ R
        
        # Convert rotation matrix error to log map (axis-angle representation)
        # R_err is a rotation matrix, convert to axis-angle using SO3 log map
        # For rotation matrix, we can use SO3 log map directly
        try:
            # Use SO3 log map (rotation part only)
            so3 = pin.SO3(R_err)
            log_map_rot = pin.log(so3)  # This returns a 3D vector in so(3)
            data.value[:] = log_map_rot
        except:
            # Fallback: convert to axis-angle manually
            # R_err is a rotation matrix, extract axis-angle
            trace = np.trace(R_err)
            angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
            if angle > 1e-6:
                # Extract axis from skew-symmetric part
                skew = (R_err - R_err.T) / (2 * np.sin(angle))
                axis = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
                data.value[:] = angle * axis
            else:
                data.value[:] = np.zeros(3)
    
    def computeJacobians(self, x, u, data):
        """Compute Jacobians of rotation error on SE3 manifold"""
        try:
            # Extract quaternion from state
            q = x[3:7]
            q = q / np.linalg.norm(q)
            
            # Convert quaternion to rotation matrix
            quat = pin.Quaternion(q[3], q[0], q[1], q[2])
            R = quat.toRotationMatrix()
            
            # Simplified Jacobian computation
            # Full implementation would require computing d(log(Rdes^T * R))/dq
            # For small errors, we can approximate
            Jx = np.zeros((3, self._ndx))
            Ju = np.zeros((3, self._nu))
            
            # Jacobian w.r.t. quaternion (simplified)
            # The derivative of log map w.r.t. rotation matrix is complex
            # For small errors, approximate as identity
            Jx[:, 3:7] = np.eye(4)[:3, :] * 0.5  # Simplified approximation
            
            if hasattr(data, 'Jx'):
                data.Jx[:] = Jx
            if hasattr(data, 'Ju'):
                data.Ju[:] = Ju
        except Exception as e:
            print(f"Error in SE3RotationResidual.computeJacobians: {e}")
            import traceback
            traceback.print_exc()
            raise


def compute_forces_with_allocation_matrix_post_processing(allocation_matrix, thrusts_trajectory, dt, 
                                                          states_trajectory=None, convert_to_world_frame=True):
    """
    后处理函数：在给定分配矩阵下，计算每一时刻的force和torque
    与DDP优化分离，用于验证和可视化
    
    Parameters:
        allocation_matrix: (6, n_rotors) 分配矩阵
                          [Fx, Fy, Fz, Mx, My, Mz]^T = A @ [T1, T2, ..., Tn]^T
        thrusts_trajectory: (n_steps, n_rotors) 每一时刻各旋翼的推力（从DDP优化得到）
        dt: 时间步长
        states_trajectory: (n_steps, 13) 状态轨迹 [pos(3), quat(4), vel(3), omega(3)]
                          如果提供，用于将body frame的force转换到world frame
        convert_to_world_frame: bool, 是否转换到world frame（需要states_trajectory）
    
    Returns:
        times: (n_steps,) 时间序列
        forces_body: (n_steps, 3) body frame中的force [Fx, Fy, Fz]
        forces_world: (n_steps, 3) world frame中的force [Fx, Fy, Fz]（如果convert_to_world_frame=True）
        torques: (n_steps, 3) 每一时刻的torque [Mx, My, Mz]（在body frame中）
        wrenches: (n_steps, 6) 每一时刻的完整wrench [Fx, Fy, Fz, Mx, My, Mz]（body frame）
    """
    n_steps, n_rotors = thrusts_trajectory.shape
    assert allocation_matrix.shape == (6, n_rotors), f"分配矩阵形状错误: 期望(6, {n_rotors}), 得到{allocation_matrix.shape}"
    
    times = np.arange(n_steps) * dt
    
    # 计算每一时刻的wrench（在body frame中）
    wrenches = np.zeros((n_steps, 6))
    for i in range(n_steps):
        wrenches[i] = allocation_matrix @ thrusts_trajectory[i]
    
    # 分离force和torque（body frame）
    forces_body = wrenches[:, 0:3]  # [Fx, Fy, Fz] in body frame
    torques = wrenches[:, 3:6]  # [Mx, My, Mz] in body frame
    
    # 转换到world frame（重要：考虑机器人姿态的旋转）
    if convert_to_world_frame and states_trajectory is not None:
        forces_world = np.zeros_like(forces_body)
        for i in range(n_steps):
            # 从状态中提取四元数
            quat = states_trajectory[i, 3:7]  # [x, y, z, w]
            # 转换为旋转矩阵
            R = pin.Quaternion(quat[3], quat[0], quat[1], quat[2]).toRotationMatrix()
            # 转换force到world frame: F_world = R @ F_body
            forces_world[i] = R @ forces_body[i]
    else:
        forces_world = forces_body.copy()  # 如果没有状态轨迹，返回body frame的force
    
    return times, forces_body, forces_world, torques, wrenches


def compute_optimal_horizon(desired_points, x0, dt, min_horizon=30, max_horizon=100, 
                           target_speed=1.0, safety_factor=1.5):
    """
    Automatically compute optimal MPC horizon based on trajectory characteristics.
    
    Args:
        desired_points: List of desired waypoints with 'position' key
        x0: Initial state (first 3 elements are position)
        dt: Time step
        min_horizon: Minimum horizon (default: 30)
        max_horizon: Maximum horizon (default: 100)
        target_speed: Expected average speed (m/s) for planning
        safety_factor: Safety factor to ensure horizon covers full trajectory
    
    Returns:
        Optimal horizon (number of steps)
    """
    if not desired_points:
        return min_horizon
    
    # Compute total trajectory distance
    total_distance = 0.0
    prev_pos = x0[0:3]
    
    for point in desired_points:
        pos = point['position']
        dist = np.linalg.norm(pos - prev_pos)
        total_distance += dist
        prev_pos = pos
    
    # Estimate time needed: distance / speed
    estimated_time = total_distance / target_speed if target_speed > 0 else 1.0
    estimated_time *= safety_factor  # Add safety margin
    
    # Convert to number of steps
    estimated_horizon = int(np.ceil(estimated_time / dt))
    
    # Clamp to reasonable bounds
    horizon = max(min_horizon, min(estimated_horizon, max_horizon))
    
    return horizon


def main():
    """Main function"""
    print("SE3 Trajectory MPC with DDP")
    print("=" * 50)
    
    # ========== MPC Parameters ==========
    # Time step: smaller dt = more accurate but slower computation
    # Recommended: 0.01-0.05 seconds (20-100 Hz)
    dt = 0.005  # 20ms = 50 Hz
    
    # Horizon: number of prediction steps
    # Total prediction time = horizon * dt
    # Larger horizon = better long-term planning but slower computation
    # Recommended: 30-100 steps (0.6-2.0 seconds at dt=0.02)
    # Option 1: Fixed horizon
    horizon_fixed = 1000  # 50 steps * 0.02s = 1.0 second prediction
    
    # Option 2: Auto-compute based on trajectory (recommended)
    use_auto_horizon = True
    auto_horizon_params = {
        'min_horizon': 400,      # Minimum steps
        'max_horizon': 1000,      # Maximum steps
        'target_speed': 1.0,    # Expected speed (m/s)
        'safety_factor': 1.8    # Safety margin
    }
    
    # Other parameters
    mass = 4
    # 刚体惯量矩阵（示例值，可按机体CAD/辨识结果替换）
    inertia_matrix = np.diag([0.0025, 0.0025, 0.0045])
    nsim = 100
    
    # Initial state: [p(3), q(4), v(3), omega(3)]
    x0 = np.zeros(13)
    x0[0:3] = np.array([0.0, 0.0, 0.0])  # Initial position
    x0[3:7] = np.array([0.0, 0.0, 0.0, 1.0])  # Identity quaternion (w, x, y, z)
    # x0[7:10] and x0[10:13] are zero (zero velocities)
    
    # Define desired waypoints
    # position_only_tracking=True 时只使用位置目标，旋转目标仅作占位
    # 这里设为False：同时跟踪位置与姿态
    position_only_tracking = False
    # Example: create a trajectory with 2 waypoints
    desired_points = [
        {
            'position': np.array([0.5, 0.5, 0.5]),
            'rotation': pin.AngleAxis(np.pi / 6, np.array([0, 0, 1])).toRotationMatrix()  # 30 deg around z
        },
        {
            'position': np.array([1.0, 1.0, 1.0]),
            'rotation': pin.AngleAxis(np.pi / 4, np.array([0, 1, 0])).toRotationMatrix()  # 45 deg around z
        }
    ]
    
    # Convert to state format and rotation matrices
    xdes_list = []
    Rdes_list = []
    for point in desired_points:
        xdes = np.zeros(13)
        xdes[0:3] = point['position']
        Rdes = point['rotation']
        Rdes_list.append(Rdes)
        
        # Also store quaternion for state (needed for state representation)
        quat_des = pin.Quaternion(Rdes)
        xdes[3:7] = np.array([quat_des.x, quat_des.y, quat_des.z, quat_des.w])
        xdes_list.append(xdes)
    
    print(f"Initial position: {x0[0:3]}")
    print(f"Number of desired waypoints: {len(desired_points)}")
    if position_only_tracking:
        print("Tracking mode: position-only")
        for i, point in enumerate(desired_points):
            print(f"  Waypoint {i+1}: pos={point['position']}")
    else:
        for i, point in enumerate(desired_points):
            # Convert rotation matrix to axis-angle for compact display
            R = point['rotation']
            trace = np.trace(R)
            angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
            if angle > 1e-6:
                skew = (R - R.T) / (2 * np.sin(angle))
                axis = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
                axis = axis / np.linalg.norm(axis)
            else:
                axis = np.array([0, 0, 1])
            print(f"  Waypoint {i+1}: pos={point['position']}, rot={np.degrees(angle):.1f}° around axis={axis}")
    
    # Compute optimal horizon
    if use_auto_horizon:
        horizon = compute_optimal_horizon(desired_points, x0, dt, **auto_horizon_params)
        print(f"\nAuto-computed horizon: {horizon} steps")
        print(f"  Total prediction time: {horizon * dt:.2f} seconds")
    else:
        horizon = horizon_fixed
        print(f"\nUsing fixed horizon: {horizon} steps")
        print(f"  Total prediction time: {horizon * dt:.2f} seconds")
    
    # ============================================================
    # 推力分配配置（多旋翼无人机）
    # ============================================================
    # 是否使用推力分配（如果False，则直接控制质心的force和torque）
    use_thrust_allocation = False  # 仅计算质心控制（不做旋翼分配）
    # 直接控制模式下是否强制“仅 body-z 推力”
    body_z_only_direct = True
    # 如果只关心位置，不关心姿态
    ignore_orientation_tracking = position_only_tracking
    
    if use_thrust_allocation:
        # 示例：四旋翼无人机的分配矩阵
        # 分配矩阵将各旋翼的推力映射到质心的wrench [Fx, Fy, Fz, Mx, My, Mz]
        # 假设四旋翼配置：
        #   - 旋翼1: 位置 (d, 0, 0)，推力方向 (0, 0, -1)（向下）
        #   - 旋翼2: 位置 (0, d, 0)，推力方向 (0, 0, -1)
        #   - 旋翼3: 位置 (-d, 0, 0)，推力方向 (0, 0, -1)
        #   - 旋翼4: 位置 (0, -d, 0)，推力方向 (0, 0, -1)
        # 其中d是旋翼到质心的距离
        
        d = 0.2  # 旋翼到质心的距离（米）
        
        # 分配矩阵 A: [Fx, Fy, Fz, Mx, My, Mz]^T = A @ [T1, T2, T3, T4]^T
        # 对于标准四旋翼（X型配置）：
        #   Fz = T1 + T2 + T3 + T4  (所有旋翼的推力之和，正值表示向上)
        #   Mx = d * (T2 - T4)  (y方向的力矩)
        #   My = d * (T1 - T3)  (x方向的力矩)
        #   Mz = k * (T1 - T2 + T3 - T4)  (z方向的力矩，k是反扭矩系数)
        
        k_torque = 0.1  # 反扭矩系数（假设值）
        # 反扭矩系数说明：
        # - 当旋翼旋转时，会产生反作用力矩（反扭矩）
        # - 这个系数k_torque将旋翼推力的差异转换为偏航力矩（Mz）
        # - 公式：Mz = k_torque * (T1 - T2 + T3 - T4)
        # - 对于标准四旋翼：旋翼1和3顺时针旋转，旋翼2和4逆时针旋转
        # - 如果所有旋翼推力相同，偏航力矩为0（平衡状态）
        # - 可以通过调整不同旋翼的推力差来产生偏航力矩
        # 当只跟踪位置时，启用“等效倾转”分配（允许直接产生少量Fx/Fy），避免卡在纯悬停局部最优
        enable_lateral_force_allocation = ignore_orientation_tracking
        k_xy = 0.18 if enable_lateral_force_allocation else 0.0
        allocation_matrix = np.array([
            [k_xy, -k_xy, -k_xy,  k_xy],  # Fx
            [k_xy,  k_xy, -k_xy, -k_xy],  # Fy
            [1, 1, 1, 1],                 # Fz
            [0, d, 0, -d],                # Mx
            [d, 0, -d, 0],                # My
            [k_torque, -k_torque, k_torque, -k_torque]  # Mz
        ])
        
        # 推力限制（每个旋翼的推力范围）
        thrust_min = 0.5   # 最小推力（避免长期贴零导致控制退化）
        thrust_max = 100.0  # 最大推力（N）
        
        # 锥形约束配置
        # cone_angle: 锥的半角（弧度），例如 np.pi/6 = 30度
        # 如果为None，则不使用锥形约束，只使用推力范围约束
        # 锥形约束限制推力方向：|Fx| <= tan(cone_angle) * |Fz|, |Fy| <= tan(cone_angle) * |Fz|
        # 注意：锥形约束目前有Boost.Python错误，暂时禁用
        use_cone_constraint = False  # 是否启用锥形约束（暂时禁用）
        cone_angle = np.pi / 6 if use_cone_constraint else None  # 30度锥角
        
        print(f"\n使用推力分配模式:")
        print(f"  旋翼数量: {allocation_matrix.shape[1]}")
        print(f"  分配矩阵形状: {allocation_matrix.shape}")
        if enable_lateral_force_allocation:
            print(f"  横向力通道: 启用 (k_xy={k_xy:.3f})，用于位置优先跟踪")
        else:
            print(f"  横向力通道: 关闭 (标准四旋翼，仅Fz+力矩)")
        print(f"  推力范围: [{thrust_min}, {thrust_max}] N")
        if cone_angle is not None:
            print(f"  锥形约束: 启用，半角 = {np.degrees(cone_angle):.1f}° (tan = {np.tan(cone_angle):.3f})")
            print(f"    约束条件: |Fx| <= {np.tan(cone_angle):.3f} * |Fz|, |Fy| <= {np.tan(cone_angle):.3f} * |Fz|")
        else:
            print(f"  锥形约束: 禁用")
        print(f"  旋翼到质心距离: {d} m")
        print(f"  反扭矩系数: {k_torque}")
        
        minimize_z_force = False  # 使用推力分配时，不需要单独最小化z方向力
        mpc = SE3MPC(
            mass=mass, 
            dt=dt, 
            horizon=horizon, 
            minimize_z_force=minimize_z_force,
            inertia_matrix=inertia_matrix,
            allocation_matrix=allocation_matrix,
            thrust_min=thrust_min,
            thrust_max=thrust_max,
            cone_angle=cone_angle,
            track_orientation=(not ignore_orientation_tracking),
        )
    else:
        # 直接控制模式（质心的force和torque）
        # 为避免“末端强行压 Fz + 姿态/终端约束”之间的冲突，这里不再单独强压最小化 Fz
        minimize_z_force = False
        mpc = SE3MPC(
            mass=mass,
            dt=dt,
            horizon=horizon,
            minimize_z_force=minimize_z_force,
            inertia_matrix=inertia_matrix,
            track_orientation=(not ignore_orientation_tracking),
            body_z_only=body_z_only_direct,
        )
    
    # 可选：在direct-force模式下，启用“thrust QP 后处理层”
    # 用于把 DDP 输出的 wrench 轨迹转成平滑 thrust 轨迹（不回馈到 DDP，仅用于分析/可视化）
    use_thrust_qp_post_layer = True

    # Solve initial problem with multiple desired points
    # Adaptive iteration count: longer horizons may need more iterations
    # Base: 150 iterations, add 1 per 2 horizon steps beyond 40
    max_iters = max(200, 200 + (horizon - 40) // 2)
    max_iters = min(max_iters, 400)  # Cap at 400 to allow more iterations for convergence
    
    print(f"\nSolving initial MPC problem with multiple waypoints...")
    print(f"  Horizon: {horizon} steps ({horizon * dt:.2f}s)")
    print(f"  Max iterations: {max_iters}")
    print(f"  Using multiple shooting: True (ensures trajectory passes through each waypoint)")
    
    # Define different time steps for each segment (optional)
    # Option 1: Uniform time step (use None or single value)
    # dt_list = None  # Uses default dt for all stages
    
    # Option 2: Different time step for each waypoint segment
    # Example: smaller dt for first segment (more precise), larger for later segments
    # dt_list = None  # Set to None for uniform, or specify list like [0.005, 0.01, 0.015]
    # 注意：使用推力分配时，暂时使用统一的dt，避免Boost.Python错误
    dt_list = None  # 暂时禁用不同dt，使用统一dt: [0.005, 0.01, 0.015]
    
    # Option 3: Specify arrival times for each waypoint (in seconds)
    # If provided, will automatically compute steps_per_segment based on arrival times
    # This overrides equal step distribution
    # 
    # 重要说明：
    # - arrival_times是累积时间（从t=0开始到该航点的总时间）
    # - 例如：[0.5, 1.0, 1.5] 表示：
    #     * 航点1在0.5秒到达（第1段用时0.5秒）
    #     * 航点2在1.0秒到达（第2段用时0.5秒 = 1.0 - 0.5）
    #     * 航点3在1.5秒到达（第3段用时0.5秒 = 1.5 - 1.0）
    # 
    # 修改每段时长的方法：
    # 方法1：使用arrival_times（推荐，更直观）
    # arrival_times是累积时间（从t=0开始到该航点的总时间）
    # arrival_times = None  # Set to None to use equal distribution
    # arrival_times = [0.5, 1.0, 1.5]  # 示例：每段都是0.5秒
    arrival_times = [3., 8.5]  # 两个航点：第1段3.0s，第2段2.0s
    # arrival_times = [0.3, 1.2, 2.0]  # 示例：第1段0.3s（快速），第2段0.9s，第3段0.8s
    
    # Option 4: Directly specify steps per segment (highest priority, overrides arrival_times)
    # If provided, directly sets the number of steps for each segment
    # Example: [100, 150, 110] means segment 1 has 100 steps, segment 2 has 150 steps, segment 3 has 110 steps
    # Note: steps_per_segment should sum to horizon (will be auto-adjusted if not)
    steps_per_segment = None  # Set to None to use arrival_times or equal distribution
    # steps_per_segment = [1000, 1500, 1100]  # Directly specify steps for each segment

    # 若显式给定arrival_times且未手动给steps_per_segment，则优先让总时域对齐最后到达时刻
    # 避免出现“期望到达4.0s，但实际总预测时间是4.68s”的时间轴错配
    if arrival_times is not None and steps_per_segment is None and len(arrival_times) > 0:
        if arrival_times[-1] > 10.0:
            print(f"\n[Warning] arrival_times is interpreted in seconds. Current final time = {arrival_times[-1]:.3f}s")
            print("          If you intended milliseconds, divide by 1000 first.")
        horizon_from_arrival = max(1, int(np.round(arrival_times[-1] / dt)))
        if horizon_from_arrival != horizon:
            print(f"\n[Time Alignment] horizon adjusted by arrival_times:")
            print(f"  old horizon: {horizon} ({horizon * dt:.3f}s)")
            print(f"  new horizon: {horizon_from_arrival} ({horizon_from_arrival * dt:.3f}s)")
            horizon = horizon_from_arrival

            # 重新创建MPC对象，使内部horizon与时间设定一致
            if use_thrust_allocation:
                mpc = SE3MPC(
                    mass=mass,
                    dt=dt,
                    horizon=horizon,
                    minimize_z_force=minimize_z_force,
                    inertia_matrix=inertia_matrix,
                    allocation_matrix=allocation_matrix,
                    thrust_min=thrust_min,
                    thrust_max=thrust_max,
                    cone_angle=cone_angle,
                    track_orientation=(not ignore_orientation_tracking),
                )
            else:
                mpc = SE3MPC(
                    mass=mass,
                    dt=dt,
                    horizon=horizon,
                    minimize_z_force=minimize_z_force,
                    inertia_matrix=inertia_matrix,
                    track_orientation=(not ignore_orientation_tracking),
                    body_z_only=body_z_only_direct,
                )

            max_iters = max(200, 200 + (horizon - 40) // 2)
            max_iters = min(max_iters, 400)
    
    # Terminal velocity soft constraint (mild): reduce final overshoot without over-constraining trajectory
    terminal_velocity_zero = True
    # 适当降低末端速度权重，减小末端“猛刹车”导致的力/矩跳变
    terminal_vel_weight_mult = 30.0
    terminal_omega_weight_mult = 5.0
    
    try:
        solver, problem = mpc.solve(
            x0, xdes_list, 
            max_iters=max_iters, 
            Rdes_list=None if position_only_tracking else Rdes_list,
            use_multiple_shooting=True,  # Enable multiple shooting
            dt_list=dt_list,  # Optional: different time steps per segment
            arrival_times=arrival_times,  # Optional: desired arrival times for each waypoint
            steps_per_segment=steps_per_segment,  # Optional: directly specify steps per segment
            terminal_velocity_zero=terminal_velocity_zero,  # Enforce zero velocity at terminal state
            terminal_vel_weight_mult=terminal_vel_weight_mult,
            terminal_omega_weight_mult=terminal_omega_weight_mult,
        )
    except Exception as e:
        print(f"Error during solve: {e}")
        import traceback
        traceback.print_exc()
        # Try to get more info from boost::python error
        import sys
        if hasattr(sys, 'last_value'):
            print(f"Last exception: {sys.last_value}")
        raise
    
    print(f"Solver converged: {solver.results.conv}")
    print(f"Final cost: {solver.results.traj_cost:.6f}")
    print(f"Number of iterations: {solver.results.num_iters}")
    
    # Extract trajectory
    xs_traj = solver.results.xs.tolist()
    us_traj = solver.results.us.tolist()
    
    # Check terminal velocity (if constraint was enabled)
    if terminal_velocity_zero:
        final_state = xs_traj[-1]
        final_vel = final_state[7:10]  # Linear velocity
        final_omega = final_state[10:13]  # Angular velocity
        vel_magnitude = np.linalg.norm(final_vel)
        omega_magnitude = np.linalg.norm(final_omega)
        print(f"\nTerminal velocity constraint enabled:")
        print(f"  Final linear velocity: [{final_vel[0]:.6f}, {final_vel[1]:.6f}, {final_vel[2]:.6f}] m/s")
        print(f"  Final linear velocity magnitude: {vel_magnitude:.6f} m/s")
        print(f"  Final angular velocity: [{final_omega[0]:.6f}, {final_omega[1]:.6f}, {final_omega[2]:.6f}] rad/s")
        print(f"  Final angular velocity magnitude: {omega_magnitude:.6f} rad/s")
    
    # Print force/thrust statistics
    print(f"\nControl Input Statistics:")
    if mpc.use_thrust_allocation:
        # 使用推力分配：控制输入是各旋翼的推力
        thrusts_raw = np.array(us_traj)  # Shape: (horizon, n_rotors)
        thrusts = np.clip(thrusts_raw, mpc.thrust_allocator.thrust_min, mpc.thrust_allocator.thrust_max)
        print(f"  Thrust allocation mode: {mpc.n_rotors} rotors")
        if mpc.u_hover is not None:
            print(f"  4-output reference (u_ref, hover): {np.array2string(mpc.u_hover, precision=4)} N")
            if np.any(mpc.u_hover < mpc.thrust_allocator.thrust_min):
                print(f"  [Warning] hover reference is below thrust_min; constraints and reference are inconsistent.")
                print(f"            Consider increasing mass or reducing thrust_min.")
        print(f"  Thrust per rotor:")
        for i in range(mpc.n_rotors):
            print(f"    Rotor {i+1}: raw[{thrusts_raw[:, i].min():.4f}, {thrusts_raw[:, i].max():.4f}] N, mean: {thrusts_raw[:, i].mean():.4f} N")
            print(f"             clipped[{thrusts[:, i].min():.4f}, {thrusts[:, i].max():.4f}] N, mean: {thrusts[:, i].mean():.4f} N")
        
        # 打印每个时间步的推力值
        print(f"\n  Detailed Thrust Forces Over Time:")
        print(f"  {'Time (s)':<10} ", end="")
        for i in range(mpc.n_rotors):
            print(f"Rotor{i+1} (N){'':<8}", end="")
        print()
        print(f"  {'-' * 10} ", end="")
        for i in range(mpc.n_rotors):
            print(f"{'-' * 15}", end="")
        print()
        
        # 打印每个时间步的推力（采样显示，避免打印太多）
        sample_step = max(1, len(us_traj) // 50)  # 最多打印50个时间步
        for t_idx in range(0, len(us_traj), sample_step):
            t = t_idx * dt
            print(f"  {t:>8.4f}  ", end="")
            for i in range(mpc.n_rotors):
                print(f"{thrusts_raw[t_idx, i]:>12.4f}  ", end="")
            print()
        
        # 如果采样了，打印提示
        if sample_step > 1:
            print(f"  ... (showing every {sample_step} steps, total {len(us_traj)} steps)")
        
        # 打印初始和最终推力
        print(f"\n  Initial thrusts (t=0.0s):")
        print(f"    ", end="")
        for i in range(mpc.n_rotors):
            print(f"Rotor {i+1}: {thrusts_raw[0, i]:.4f} N  ", end="")
        print()
        
        print(f"  Final thrusts (t={len(us_traj)*dt:.4f}s):")
        print(f"    ", end="")
        for i in range(mpc.n_rotors):
            print(f"Rotor {i+1}: {thrusts_raw[-1, i]:.4f} N  ", end="")
        print()
        
        # 计算质心的wrench（通过分配矩阵）
        wrenches = np.array([mpc.thrust_allocator.compute_wrench(u) for u in thrusts])
        forces = wrenches[:, 0:3]
        torques = wrenches[:, 3:6]
        
        print(f"  Resulting body wrench (from allocation matrix):")
        print(f"    Force [Fx, Fy, Fz]:")
        print(f"      Fx: [{forces[:, 0].min():.4f}, {forces[:, 0].max():.4f}] N, mean: {forces[:, 0].mean():.4f} N")
        print(f"      Fy: [{forces[:, 1].min():.4f}, {forces[:, 1].max():.4f}] N, mean: {forces[:, 1].mean():.4f} N")
        print(f"      Fz: [{forces[:, 2].min():.4f}, {forces[:, 2].max():.4f}] N, mean: {forces[:, 2].mean():.4f} N")
        print(f"    Torque [Mx, My, Mz]:")
        print(f"      Mx: [{torques[:, 0].min():.4f}, {torques[:, 0].max():.4f}] N⋅m, mean: {torques[:, 0].mean():.4f} N⋅m")
        print(f"      My: [{torques[:, 1].min():.4f}, {torques[:, 1].max():.4f}] N⋅m, mean: {torques[:, 1].mean():.4f} N⋅m")
        print(f"      Mz: [{torques[:, 2].min():.4f}, {torques[:, 2].max():.4f}] N⋅m, mean: {torques[:, 2].mean():.4f} N⋅m")
        
        # 检查推力约束
        print(f"  Thrust constraints:")
        for i in range(mpc.n_rotors):
            violations_min = np.sum(thrusts_raw[:, i] < mpc.thrust_allocator.thrust_min[i])
            violations_max = np.sum(thrusts_raw[:, i] > mpc.thrust_allocator.thrust_max[i])
            if violations_min > 0:
                print(f"    Rotor {i+1}: {violations_min} raw violations of minimum thrust ({mpc.thrust_allocator.thrust_min[i]:.2f} N)")
            if violations_max > 0:
                print(f"    Rotor {i+1}: {violations_max} raw violations of maximum thrust ({mpc.thrust_allocator.thrust_max[i]:.2f} N)")
    else:
        # 直接控制模式：控制输入是质心的force和torque
        forces = np.array([u[0:3] for u in us_traj])  # Extract forces from control sequence
        torques = np.array([u[3:6] for u in us_traj])  # Extract torques from control sequence
        print(f"  Direct control mode: force and torque")
        print(f"  Force range:")
        print(f"    Fx: [{forces[:, 0].min():.4f}, {forces[:, 0].max():.4f}] N, mean: {forces[:, 0].mean():.4f} N")
        print(f"    Fy: [{forces[:, 1].min():.4f}, {forces[:, 1].max():.4f}] N, mean: {forces[:, 1].mean():.4f} N")
        print(f"    Fz: [{forces[:, 2].min():.4f}, {forces[:, 2].max():.4f}] N, mean: {forces[:, 2].mean():.4f} N")
        print(f"  Torque range:")
        print(f"    Mx: [{torques[:, 0].min():.4f}, {torques[:, 0].max():.4f}] N⋅m, mean: {torques[:, 0].mean():.4f} N⋅m")
        print(f"    My: [{torques[:, 1].min():.4f}, {torques[:, 1].max():.4f}] N⋅m, mean: {torques[:, 1].mean():.4f} N⋅m")
        print(f"    Mz: [{torques[:, 2].min():.4f}, {torques[:, 2].max():.4f}] N⋅m, mean: {torques[:, 2].mean():.4f} N⋅m")
        print(f"  Force magnitudes:")
        force_magnitudes = np.linalg.norm(forces, axis=1)
        print(f"    Mean force magnitude: {force_magnitudes.mean():.4f} N")
        print(f"    Max force magnitude: {force_magnitudes.max():.4f} N")
        print(f"    Z-direction force (Fz) statistics:")
        print(f"      Mean |Fz|: {np.abs(forces[:, 2]).mean():.4f} N")
        print(f"      Max |Fz|: {np.abs(forces[:, 2]).max():.4f} N")
        if minimize_z_force:
            print(f"  Note: Z-direction force minimization enabled (weight = {mpc.w_force[2, 2]:.4f})")
        # --- 可选 thrust-QP 后处理层：将 wrench_ref -> thrust -> wrench_exec ---
        # 仅在 direct-force 模式下启用；不改变 DDP 求解，只用于分析/可视化
        T_traj_qp = None
        wrench_exec_qp = None
        if use_thrust_qp_post_layer and solve_thrust_qp_trajectory is not None and build_example_allocation_matrix is not None:
            print("\nApplying thrust-QP post layer on direct-force wrench trajectory...")
            wrench_ref_traj = np.hstack([forces, torques])  # (N, 6)
            # 使用与示例相同的四旋翼分配矩阵（可按需要替换为真实机体参数）
            A_qp = build_example_allocation_matrix(d=0.2, k_torque=0.1)
            thrust_min_qp = 0.5
            thrust_max_qp = 60.0
            lambda_track = 1.0
            lambda_smooth = 5e-2
            T_traj_qp, wrench_exec_qp = solve_thrust_qp_trajectory(
                A_qp,
                wrench_ref_traj,
                thrust_min=thrust_min_qp,
                thrust_max=thrust_max_qp,
                lambda_track=lambda_track,
                lambda_smooth=lambda_smooth,
            )
            err_qp = np.linalg.norm(wrench_exec_qp - wrench_ref_traj, axis=1)
            print(f"  Thrust-QP: mean ||A T - wrench_ref|| = {err_qp.mean():.4f}, max = {err_qp.max():.4f}")
            for i in range(A_qp.shape[1]):
                print(
                    f"  Rotor {i+1}: T in [{T_traj_qp[:, i].min():.3f}, "
                    f"{T_traj_qp[:, i].max():.3f}] N, mean={T_traj_qp[:, i].mean():.3f} N"
                )
            # 后续详细打印/绘图使用经QP层修正后的 wrench_exec_qp
            forces = wrench_exec_qp[:, 0:3]
            torques = wrench_exec_qp[:, 3:6]
    
    # Extract trajectory (re-assign after checking)
    xs_traj = solver.results.xs.tolist()
    us_traj = solver.results.us.tolist()
    
    # Simulate forward
    print("\nSimulating trajectory...")
    X = np.zeros((len(xs_traj), mpc.nx))
    # 原始控制序列（直接来自求解器）
    U_raw = np.zeros((len(us_traj), mpc.nu))
    
    for i in range(len(xs_traj)):
        X[i, :] = xs_traj[i]
    for i in range(len(us_traj)):
        U_raw[i, :] = us_traj[i]

    # === 对控制做一次简单的时间平滑，减小force/torque的跳变（仅用于可视化） ===
    # 使用一阶指数平滑：U_s[k] = (1-alpha)*U_s[k-1] + alpha*U_raw[k]
    # alpha 越小，越平滑；这里取 0.3 作为折中
    alpha_smooth = 0.3
    U = np.zeros_like(U_raw)
    if len(U) > 0:
        U[0, :] = U_raw[0, :]
        for k in range(1, len(U)):
            U[k, :] = (1.0 - alpha_smooth) * U[k - 1, :] + alpha_smooth * U_raw[k, :]
    
    # ========== 详细调试输出：每一时刻的force和torque ==========
    print("\n" + "="*70)
    print("详细调试：每一时刻的Force和Torque")
    print("="*70)
    
    # 如果使用推力分配，使用后处理函数计算force（与DDP分离）
    # 这样可以独立验证force计算是否正确
    if mpc.use_thrust_allocation:
        # 从DDP优化结果中提取推力轨迹和状态轨迹
        thrusts_trajectory = np.array(us_traj)  # Shape: (horizon, n_rotors)
        states_trajectory = np.array(X)  # Shape: (horizon+1, 13) [pos(3), quat(4), vel(3), omega(3)]
        
        # 重要：状态轨迹比推力轨迹多一个（初始状态）
        # 在转换时，使用states_trajectory[0:len(thrusts_trajectory)]来匹配
        # 或者使用states_trajectory[1:]来跳过初始状态
        # 这里我们使用states_trajectory[0:len(thrusts_trajectory)]，因为force是在每个时间步开始时计算的
        states_trajectory_for_force = states_trajectory[0:len(thrusts_trajectory)]  # 匹配推力轨迹的长度
        
        # 使用后处理函数计算force（分层处理，与DDP分离）
        # 从thrust_allocator中获取分配矩阵
        allocation_matrix = mpc.thrust_allocator.get_allocation_matrix()
        times_force, forces_body, forces_world, torques, wrenches = compute_forces_with_allocation_matrix_post_processing(
            allocation_matrix, 
            thrusts_trajectory, 
            dt,
            states_trajectory=states_trajectory_for_force,  # 使用匹配长度的状态轨迹
            convert_to_world_frame=True  # 重要：转换到world frame
        )
        
        print(f"\n每一时刻的Force和Torque（通过推力分配矩阵计算，后处理）:")
        print(f"{'Time(s)':<10} {'Fx_body(N)':<14} {'Fy_body(N)':<14} {'Fz_body(N)':<14} {'Fx_world(N)':<14} {'Fy_world(N)':<14} {'Fz_world(N)':<14} {'Mx(Nm)':<12} {'My(Nm)':<12} {'Mz(Nm)':<12}")
        print("-" * 140)
        
        # 打印所有时刻（每5个时刻打印一次，避免输出太多）
        print_step = max(1, len(us_traj) // 50)  # 打印约50个时刻
        for i in range(0, len(us_traj), print_step):
            t = times_force[i]
            Fb = forces_body[i]
            Fw = forces_world[i]
            M = torques[i]
            print(f"{t:<10.4f} {Fb[0]:<14.4f} {Fb[1]:<14.4f} {Fb[2]:<14.4f} {Fw[0]:<14.4f} {Fw[1]:<14.4f} {Fw[2]:<14.4f} {M[0]:<12.4f} {M[1]:<12.4f} {M[2]:<12.4f}")
        
        # 打印统计信息
        print(f"\nForce统计（Body Frame）:")
        print(f"  Fx_body: [{forces_body[:, 0].min():.4f}, {forces_body[:, 0].max():.4f}] N, mean: {forces_body[:, 0].mean():.4f} N")
        print(f"  Fy_body: [{forces_body[:, 1].min():.4f}, {forces_body[:, 1].max():.4f}] N, mean: {forces_body[:, 1].mean():.4f} N")
        print(f"  Fz_body: [{forces_body[:, 2].min():.4f}, {forces_body[:, 2].max():.4f}] N, mean: {forces_body[:, 2].mean():.4f} N")
        print(f"  |F_body|: [{np.linalg.norm(forces_body, axis=1).min():.4f}, {np.linalg.norm(forces_body, axis=1).max():.4f}] N")
        print(f"\nForce统计（World Frame - 考虑姿态旋转）:")
        print(f"  Fx_world: [{forces_world[:, 0].min():.4f}, {forces_world[:, 0].max():.4f}] N, mean: {forces_world[:, 0].mean():.4f} N")
        print(f"  Fy_world: [{forces_world[:, 1].min():.4f}, {forces_world[:, 1].max():.4f}] N, mean: {forces_world[:, 1].mean():.4f} N")
        print(f"  Fz_world: [{forces_world[:, 2].min():.4f}, {forces_world[:, 2].max():.4f}] N, mean: {forces_world[:, 2].mean():.4f} N")
        print(f"  |F_world|: [{np.linalg.norm(forces_world, axis=1).min():.4f}, {np.linalg.norm(forces_world, axis=1).max():.4f}] N")
        
        # 打印航点时刻的详细信息
        # 注意：这里假设使用了multiple shooting
        if len(desired_points) > 1:
            print(f"\n航点时刻的详细信息:")
            print(f"{'Waypoint':<12} {'Time(s)':<12} {'Position':<30} {'Desired Pos':<30} {'Error(m)':<12} {'Force(N)':<30} {'Torque(Nm)':<30}")
            print("-" * 140)
            
            # 计算航点时刻索引
            waypoint_stage_indices = []
            n_segments = len(desired_points)
            steps_per_seg = len(X) // n_segments
            for i in range(1, n_segments + 1):
                idx = min(i * steps_per_seg - 1, len(X) - 1)
                waypoint_stage_indices.append(idx)
            
            for wp_idx, stage_idx in enumerate(waypoint_stage_indices):
                if stage_idx < len(X):
                    t = stage_idx * dt
                    pos_act = X[stage_idx, 0:3]
                    pos_des = desired_points[wp_idx]['position']
                    pos_error = np.linalg.norm(pos_act - pos_des)
                    
                    if stage_idx < len(forces_world):
                        F_body = forces_body[stage_idx]
                        F_world = forces_world[stage_idx]
                        M = torques[stage_idx]
                        F_body_str = f"[{F_body[0]:.2f},{F_body[1]:.2f},{F_body[2]:.2f}]"
                        F_world_str = f"[{F_world[0]:.2f},{F_world[1]:.2f},{F_world[2]:.2f}]"
                        M_str = f"[{M[0]:.2f},{M[1]:.2f},{M[2]:.2f}]"
                    else:
                        F_body_str = "N/A"
                        F_world_str = "N/A"
                        M_str = "N/A"
                    
                    print(f"Waypoint {wp_idx+1:<3} {t:<12.4f} {str(pos_act):<30} {str(pos_des):<30} {pos_error:<12.4f} F_body:{F_body_str} F_world:{F_world_str} {M_str:<30}")
    else:
        # 直接控制模式
        forces = np.array([u[0:3] for u in us_traj])
        torques = np.array([u[3:6] for u in us_traj])
        
        print(f"\n每一时刻的Force和Torque（直接控制）:")
        print(f"{'Time(s)':<10} {'Fx(N)':<12} {'Fy(N)':<12} {'Fz(N)':<12} {'Mx(Nm)':<12} {'My(Nm)':<12} {'Mz(Nm)':<12} {'|F|(N)':<12}")
        print("-" * 100)
        
        print_step = max(1, len(us_traj) // 50)
        for i in range(0, len(us_traj), print_step):
            t = i * dt
            Fx, Fy, Fz = forces[i]
            Mx, My, Mz = torques[i]
            F_mag = np.linalg.norm(forces[i])
            print(f"{t:<10.4f} {Fx:<12.4f} {Fy:<12.4f} {Fz:<12.4f} {Mx:<12.4f} {My:<12.4f} {Mz:<12.4f} {F_mag:<12.4f}")
    
    print("="*70)
    
    # Plot results
    print("Plotting results...")
    times = np.arange(len(X)) * dt
    
    # Position trajectory
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    fig.suptitle('Position Trajectory')
    labels = ['X', 'Y', 'Z']
    for i in range(3):
        axes[i].plot(times, X[:, i], 'b-', label='Actual', linewidth=2)
        # Plot multiple desired points
        for j, point in enumerate(desired_points):
            axes[i].axhline(y=point['position'][i], color='r', linestyle='--', 
                          alpha=0.5, label=f'Waypoint {j+1}' if i == 0 else '')
        axes[i].set_ylabel(f'{labels[i]} [m]')
        if i == 0:
            axes[i].legend()
        axes[i].grid(True)
    axes[-1].set_xlabel('Time [s]')
    plt.tight_layout()
    
    # 3D trajectory with multiple waypoints and orientations
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(X[:, 0], X[:, 1], X[:, 2], 'b-', linewidth=2, label='Trajectory', alpha=0.7)
    ax.scatter(x0[0], x0[1], x0[2], color='green', s=100, label='Start', marker='o')
    
    # Arrow length for orientation visualization
    arrow_length = 0.15
    
    # Plot multiple desired waypoints with desired orientations
    colors = ['red', 'orange', 'purple', 'brown', 'pink']
    for j, point in enumerate(desired_points):
        pos = point['position']
        R_des = point['rotation']
        ax.scatter(pos[0], pos[1], pos[2], 
                  color=colors[j % len(colors)], s=150, 
                  label=f'Waypoint {j+1}', marker='*')
        
        # Plot desired orientation using z-axis direction (or all three axes)
        # z-axis direction (blue arrow)
        z_dir_des = R_des @ np.array([0, 0, 1])  # z-axis in world frame
        ax.quiver(pos[0], pos[1], pos[2], 
                 z_dir_des[0] * arrow_length, z_dir_des[1] * arrow_length, z_dir_des[2] * arrow_length,
                 color='blue', arrow_length_ratio=0.3, linewidth=2, alpha=0.6, 
                 label='Desired z-axis' if j == 0 else '')
        
        # x-axis direction (red arrow)
        x_dir_des = R_des @ np.array([1, 0, 0])
        ax.quiver(pos[0], pos[1], pos[2],
                 x_dir_des[0] * arrow_length * 0.8, x_dir_des[1] * arrow_length * 0.8, x_dir_des[2] * arrow_length * 0.8,
                 color='red', arrow_length_ratio=0.3, linewidth=1.5, alpha=0.5,
                 label='Desired x-axis' if j == 0 else '')
        
        # y-axis direction (green arrow)
        y_dir_des = R_des @ np.array([0, 1, 0])
        ax.quiver(pos[0], pos[1], pos[2],
                 y_dir_des[0] * arrow_length * 0.8, y_dir_des[1] * arrow_length * 0.8, y_dir_des[2] * arrow_length * 0.8,
                 color='green', arrow_length_ratio=0.3, linewidth=1.5, alpha=0.5,
                 label='Desired y-axis' if j == 0 else '')
    
    # Plot actual orientations along trajectory (sample some points)
    sample_step = max(1, len(X) // 15)  # Sample ~15 points along trajectory for better visualization
    for i in range(0, len(X), sample_step):
        pos_act = X[i, 0:3]
        q_act = X[i, 3:7]
        q_act = q_act / np.linalg.norm(q_act)
        quat_act = pin.Quaternion(q_act[3], q_act[0], q_act[1], q_act[2])
        R_act = quat_act.toRotationMatrix()
        
        # Actual z-axis direction (cyan/dark blue arrow - main axis)
        z_dir_act = R_act @ np.array([0, 0, 1])
        ax.quiver(pos_act[0], pos_act[1], pos_act[2],
                 z_dir_act[0] * arrow_length * 0.7, z_dir_act[1] * arrow_length * 0.7, z_dir_act[2] * arrow_length * 0.7,
                 color='darkblue', arrow_length_ratio=0.3, linewidth=2, alpha=0.6,
                 label='Actual z-axis' if i == 0 else '')
        
        # Actual x-axis direction (magenta/pink arrow)
        x_dir_act = R_act @ np.array([1, 0, 0])
        ax.quiver(pos_act[0], pos_act[1], pos_act[2],
                 x_dir_act[0] * arrow_length * 0.5, x_dir_act[1] * arrow_length * 0.5, x_dir_act[2] * arrow_length * 0.5,
                 color='magenta', arrow_length_ratio=0.3, linewidth=1.5, alpha=0.5,
                 label='Actual x-axis' if i == 0 else '')
        
        # Actual y-axis direction (yellow/orange arrow)
        y_dir_act = R_act @ np.array([0, 1, 0])
        ax.quiver(pos_act[0], pos_act[1], pos_act[2],
                 y_dir_act[0] * arrow_length * 0.5, y_dir_act[1] * arrow_length * 0.5, y_dir_act[2] * arrow_length * 0.5,
                 color='orange', arrow_length_ratio=0.3, linewidth=1.5, alpha=0.5,
                 label='Actual y-axis' if i == 0 else '')
    
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title('3D SE3 Trajectory with Orientations\n(Desired: R/G/B arrows at waypoints, Actual: DarkBlue/Magenta/Orange arrows along trajectory)')
    ax.legend(loc='upper left', fontsize=7, ncol=2)
    ax.grid(True)
    plt.tight_layout()
    
    # Create a separate 3D figure showing only orientations more clearly
    fig2 = plt.figure(figsize=(14, 10))
    ax2 = fig2.add_subplot(111, projection='3d')
    
    # Plot trajectory
    ax2.plot(X[:, 0], X[:, 1], X[:, 2], 'b-', linewidth=1.5, label='Trajectory', alpha=0.5)
    ax2.scatter(x0[0], x0[1], x0[2], color='green', s=100, label='Start', marker='o', zorder=5)
    
    # Plot desired orientations at waypoints (larger, more visible)
    arrow_length_des = 0.2
    for j, point in enumerate(desired_points):
        pos = point['position']
        R_des = point['rotation']
        ax2.scatter(pos[0], pos[1], pos[2], 
                  color=colors[j % len(colors)], s=200, 
                  label=f'Waypoint {j+1}', marker='*', zorder=5)
        
        # Desired x, y, z axes
        x_dir_des = R_des @ np.array([1, 0, 0])
        y_dir_des = R_des @ np.array([0, 1, 0])
        z_dir_des = R_des @ np.array([0, 0, 1])
        
        ax2.quiver(pos[0], pos[1], pos[2], 
                 x_dir_des[0] * arrow_length_des, x_dir_des[1] * arrow_length_des, x_dir_des[2] * arrow_length_des,
                 color='red', arrow_length_ratio=0.4, linewidth=3, alpha=0.8,
                 label='Desired x' if j == 0 else '')
        ax2.quiver(pos[0], pos[1], pos[2],
                 y_dir_des[0] * arrow_length_des, y_dir_des[1] * arrow_length_des, y_dir_des[2] * arrow_length_des,
                 color='green', arrow_length_ratio=0.4, linewidth=3, alpha=0.8,
                 label='Desired y' if j == 0 else '')
        ax2.quiver(pos[0], pos[1], pos[2],
                 z_dir_des[0] * arrow_length_des, z_dir_des[1] * arrow_length_des, z_dir_des[2] * arrow_length_des,
                 color='blue', arrow_length_ratio=0.4, linewidth=3, alpha=0.8,
                 label='Desired z' if j == 0 else '')
    
    # Plot actual orientations along trajectory (more points, clearer)
    arrow_length_act = 0.15
    sample_step_act = max(1, len(X) // 20)  # Sample more points
    for i in range(0, len(X), sample_step_act):
        pos_act = X[i, 0:3]
        q_act = X[i, 3:7]
        q_act = q_act / np.linalg.norm(q_act)
        quat_act = pin.Quaternion(q_act[3], q_act[0], q_act[1], q_act[2])
        R_act = quat_act.toRotationMatrix()
        
        # Actual x, y, z axes
        x_dir_act = R_act @ np.array([1, 0, 0])
        y_dir_act = R_act @ np.array([0, 1, 0])
        z_dir_act = R_act @ np.array([0, 0, 1])
        
        ax2.quiver(pos_act[0], pos_act[1], pos_act[2],
                 x_dir_act[0] * arrow_length_act, x_dir_act[1] * arrow_length_act, x_dir_act[2] * arrow_length_act,
                 color='magenta', arrow_length_ratio=0.3, linewidth=2, alpha=0.6,
                 label='Actual x' if i == 0 else '')
        ax2.quiver(pos_act[0], pos_act[1], pos_act[2],
                 y_dir_act[0] * arrow_length_act, y_dir_act[1] * arrow_length_act, y_dir_act[2] * arrow_length_act,
                 color='orange', arrow_length_ratio=0.3, linewidth=2, alpha=0.6,
                 label='Actual y' if i == 0 else '')
        ax2.quiver(pos_act[0], pos_act[1], pos_act[2],
                 z_dir_act[0] * arrow_length_act, z_dir_act[1] * arrow_length_act, z_dir_act[2] * arrow_length_act,
                 color='darkblue', arrow_length_ratio=0.3, linewidth=2, alpha=0.6,
                 label='Actual z' if i == 0 else '')
    
    ax2.set_xlabel('X [m]', fontsize=10)
    ax2.set_ylabel('Y [m]', fontsize=10)
    ax2.set_zlabel('Z [m]', fontsize=10)
    ax2.set_title('3D SE3 Trajectory with Full Orientations\n(Desired: R/G/B at waypoints, Actual: Magenta/Orange/DarkBlue along path)', fontsize=11)
    ax2.legend(loc='upper left', fontsize=7, ncol=2)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Control inputs
    if mpc.use_thrust_allocation:
        thrust_ref = mpc.u_hover.copy() if mpc.u_hover is not None else None
        # 使用推力分配模式：绘制各旋翼推力 + body/world力对比
        fig, axes = plt.subplots(3, 1, figsize=(12, 11))
        fig.suptitle('Control Inputs: Rotor Thrusts and Body/World Forces', fontsize=14)
        
        # 绘制各旋翼的推力
        rotor_colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
        for i in range(mpc.n_rotors):
            axes[0].plot(times[:-1], U[:, i], 
                        color=rotor_colors[i % len(rotor_colors)], 
                        linewidth=2, 
                        label=f'Rotor {i+1}', 
                        alpha=0.8)
            if thrust_ref is not None:
                axes[0].axhline(y=thrust_ref[i],
                                color=rotor_colors[i % len(rotor_colors)],
                                linestyle=':',
                                alpha=0.7,
                                linewidth=1.2,
                                label=f'Ref Rotor {i+1}' if i == 0 else None)
        
        # 添加推力限制线
        if mpc.thrust_allocator.thrust_max[0] > 0:
            axes[0].axhline(y=mpc.thrust_allocator.thrust_max[0], 
                            color='r', linestyle='--', alpha=0.5, 
                            linewidth=1.5, label='Max thrust')
        if mpc.thrust_allocator.thrust_min[0] > 0:
            axes[0].axhline(y=mpc.thrust_allocator.thrust_min[0], 
                            color='g', linestyle='--', alpha=0.5, 
                            linewidth=1.5, label='Min thrust')
        
        axes[0].set_ylabel('Thrust [N]', fontsize=12)
        axes[0].set_title('Individual Rotor Thrusts Over Time', fontsize=12)
        axes[0].legend(loc='best', fontsize=9, ncol=min(4, mpc.n_rotors + 2))
        axes[0].grid(True, alpha=0.3)
        
        # 绘制通过分配矩阵计算得到的body/world力
        # 这里显式重算，保证控制图中的force与当前姿态轨迹严格对齐
        thrusts_plot = U.copy()  # shape: (horizon, n_rotors)
        states_plot = X[0:len(thrusts_plot), :]  # 对齐状态与控制长度
        _, forces_body_plot, forces_world_plot, torques, _ = compute_forces_with_allocation_matrix_post_processing(
            mpc.thrust_allocator.get_allocation_matrix(),
            thrusts_plot,
            dt,
            states_trajectory=states_plot,
            convert_to_world_frame=True
        )

        axes[1].plot(times[:-1], forces_body_plot[:, 0], 'r-', linewidth=2, label='Fx_body', alpha=0.8)
        axes[1].plot(times[:-1], forces_body_plot[:, 1], 'g-', linewidth=2, label='Fy_body', alpha=0.8)
        axes[1].plot(times[:-1], forces_body_plot[:, 2], 'b-', linewidth=2, label='Fz_body', alpha=0.8)
        axes[1].set_ylabel('Force [N]', fontsize=12)
        axes[1].set_title('Resulting Body Forces (from Allocation Matrix)', fontsize=12)
        axes[1].legend(loc='best', fontsize=9)
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(times[:-1], forces_world_plot[:, 0], 'r--', linewidth=2, label='Fx_world', alpha=0.8)
        axes[2].plot(times[:-1], forces_world_plot[:, 1], 'g--', linewidth=2, label='Fy_world', alpha=0.8)
        axes[2].plot(times[:-1], forces_world_plot[:, 2], 'b--', linewidth=2, label='Fz_world', alpha=0.8)
        axes[2].set_ylabel('Force [N]', fontsize=12)
        axes[2].set_title('Resulting World Forces (R @ F_body)', fontsize=12)
        axes[2].legend(loc='best', fontsize=9)
        axes[2].grid(True, alpha=0.3)
        axes[2].set_xlabel('Time [s]', fontsize=12)
        
        plt.tight_layout()
        
        # 单独绘制力矩
        fig2, ax2 = plt.subplots(1, 1, figsize=(10, 4))
        fig2.suptitle('Resulting Body Torques (from Allocation Matrix)', fontsize=12)
        ax2.plot(times[:-1], torques[:, 0], 'r-', linewidth=2, label='Mx', alpha=0.8)
        ax2.plot(times[:-1], torques[:, 1], 'g-', linewidth=2, label='My', alpha=0.8)
        ax2.plot(times[:-1], torques[:, 2], 'b-', linewidth=2, label='Mz', alpha=0.8)
        ax2.set_ylabel('Torque [N⋅m]', fontsize=12)
        ax2.set_xlabel('Time [s]', fontsize=12)
        ax2.legend(loc='best', fontsize=9)
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 额外绘制：所有旋翼推力在同一张图上（更清晰的对比）
        fig3, ax3 = plt.subplots(1, 1, figsize=(12, 5))
        fig3.suptitle('All Rotor Thrusts Comparison', fontsize=14)
        for i in range(mpc.n_rotors):
            ax3.plot(times[:-1], U[:, i], 
                    color=rotor_colors[i % len(rotor_colors)], 
                    linewidth=2.5, 
                    label=f'Rotor {i+1} (T{i+1})', 
                    alpha=0.85,
                    marker='o' if mpc.n_rotors <= 4 else None,
                    markersize=3 if mpc.n_rotors <= 4 else 0)
            if thrust_ref is not None:
                ax3.axhline(y=thrust_ref[i],
                            color=rotor_colors[i % len(rotor_colors)],
                            linestyle=':',
                            alpha=0.6,
                            linewidth=1.0,
                            label='Rotor reference' if i == 0 else None)
        
        # 添加推力限制区域
        if mpc.thrust_allocator.thrust_max[0] > 0:
            ax3.axhspan(ymin=mpc.thrust_allocator.thrust_max[0], 
                       ymax=mpc.thrust_allocator.thrust_max[0] * 1.1,
                       color='red', alpha=0.1, label='Max thrust limit')
        if mpc.thrust_allocator.thrust_min[0] >= 0:
            ax3.axhspan(ymin=mpc.thrust_allocator.thrust_min[0] * 0.9,
                       ymax=mpc.thrust_allocator.thrust_min[0],
                       color='green', alpha=0.1, label='Min thrust limit')
        
        ax3.set_ylabel('Thrust [N]', fontsize=12)
        ax3.set_xlabel('Time [s]', fontsize=12)
        ax3.legend(loc='best', fontsize=9, ncol=min(4, mpc.n_rotors))
        ax3.grid(True, alpha=0.3)
        plt.tight_layout()
        
    else:
        # 直接控制模式：绘制force和torque
        fig, axes = plt.subplots(2, 1, figsize=(10, 6))
        fig.suptitle('Control Inputs: Force and Torque', fontsize=14)
        axes[0].plot(times[:-1], U[:, 0:3], linewidth=2)
        axes[0].set_ylabel('Force [N]', fontsize=12)
        axes[0].legend(['Fx', 'Fy', 'Fz'], fontsize=9)
        axes[0].grid(True, alpha=0.3)
        axes[0].set_title('Forces', fontsize=12)
        axes[1].plot(times[:-1], U[:, 3:6], linewidth=2)
        axes[1].set_ylabel('Torque [N⋅m]', fontsize=12)
        axes[1].legend(['Mx', 'My', 'Mz'], fontsize=9)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_title('Torques', fontsize=12)
        axes[-1].set_xlabel('Time [s]', fontsize=12)
        plt.tight_layout()
    
    # Quaternion trajectory (for visualization, but we use rotation matrices in cost)
    fig, axes = plt.subplots(4, 1, figsize=(10, 8))
    fig.suptitle('Quaternion Trajectory (State Representation)')
    labels_q = ['qx', 'qy', 'qz', 'qw']
    colors = ['red', 'orange', 'purple', 'brown', 'pink']
    for i in range(4):
        axes[i].plot(times, X[:, 3+i], 'b-', linewidth=2, label='Actual')
        # Plot desired quaternions from waypoints
        for j, xdes_wp in enumerate(xdes_list):
            axes[i].axhline(y=xdes_wp[3+i], color=colors[j % len(colors)], 
                          linestyle='--', alpha=0.5, 
                          label=f'Waypoint {j+1}' if i == 0 else '')
        axes[i].set_ylabel(labels_q[i])
        if i == 0:
            axes[i].legend()
        axes[i].grid(True)
    axes[-1].set_xlabel('Time [s]')
    plt.tight_layout()
    
    # Plot rotation error (computed from rotation matrices on SE3 manifold using log map)
    if mpc.track_orientation:
        print("\nComputing rotation errors using SE3 log map (log(Rdes^T * R))...")
        # Compute errors for each waypoint
        rot_errors_all = []
        waypoint_labels = []
        colors_rot = ['red', 'orange', 'purple', 'brown', 'pink']
        
        for wp_idx, point in enumerate(desired_points):
            rot_errors = np.zeros((len(X), 3))
            Rdes = point['rotation']
            
            for i in range(len(X)):
                q = X[i, 3:7]
                q = q / np.linalg.norm(q)
                quat = pin.Quaternion(q[3], q[0], q[1], q[2])
                R = quat.toRotationMatrix()
                
                # Compute rotation error on SE3 manifold: R_err = Rdes^T * R
                R_err = Rdes.T @ R
                
                # Convert to log map (so(3) representation)
                try:
                    so3 = pin.SO3(R_err)
                    rot_errors[i, :] = pin.log(so3)
                except:
                    trace = np.trace(R_err)
                    angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
                    if angle > 1e-6:
                        skew = (R_err - R_err.T) / (2 * np.sin(angle))
                        axis = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
                        axis = axis / np.linalg.norm(axis)
                        rot_errors[i, :] = angle * axis
                    else:
                        rot_errors[i, :] = np.zeros(3)
            
            error_magnitude = np.linalg.norm(rot_errors, axis=1)
            max_error_idx = np.argmax(error_magnitude)
            min_error_idx = np.argmin(error_magnitude)
            final_error = error_magnitude[-1]
            mean_error = np.mean(error_magnitude)
            
            print(f"\n  Waypoint {wp_idx+1} Orientation Error (SE3 log map):")
            print(f"    Max error: {error_magnitude[max_error_idx]:.6f} rad ({np.degrees(error_magnitude[max_error_idx]):.3f}°) at t={times[max_error_idx]:.3f}s")
            print(f"    Min error: {error_magnitude[min_error_idx]:.6f} rad ({np.degrees(error_magnitude[min_error_idx]):.3f}°) at t={times[min_error_idx]:.3f}s")
            print(f"    Mean error: {mean_error:.6f} rad ({np.degrees(mean_error):.3f}°)")
            print(f"    Final error: {final_error:.6f} rad ({np.degrees(final_error):.3f}°)")
            print(f"    Final error components [rx, ry, rz]: [{rot_errors[-1, 0]:.6f}, {rot_errors[-1, 1]:.6f}, {rot_errors[-1, 2]:.6f}] rad")
            
            rot_errors_all.append(rot_errors)
            waypoint_labels.append(f'Waypoint {wp_idx+1}')
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 8))
        fig.suptitle('Rotation Error on SE3 Manifold (Log Map: log(Rdes^T * R) in so(3))')
        labels_rot = ['rx (log map)', 'ry (log map)', 'rz (log map)']
        
        for i in range(3):
            for wp_idx, rot_errors in enumerate(rot_errors_all):
                axes[i].plot(times, rot_errors[:, i], color=colors_rot[wp_idx % len(colors_rot)],
                            linewidth=2, label=waypoint_labels[wp_idx], alpha=0.7)
            axes[i].axhline(y=0, color='black', linestyle='--', alpha=0.3, linewidth=1)
            axes[i].set_ylabel(f'{labels_rot[i]} [rad]')
            axes[i].grid(True, alpha=0.3)
            if i == 0:
                axes[i].legend(loc='upper right', fontsize=8)
        axes[-1].set_xlabel('Time [s]')
        plt.tight_layout()
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        fig.suptitle('Rotation Error Magnitude: ||log(Rdes^T * R)|| on SE3 Manifold')
        for wp_idx, rot_errors in enumerate(rot_errors_all):
            error_magnitude = np.linalg.norm(rot_errors, axis=1)
            ax.plot(times, error_magnitude, color=colors_rot[wp_idx % len(colors_rot)],
                   linewidth=2, label=waypoint_labels[wp_idx], alpha=0.7)
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.3, linewidth=1)
        ax.set_ylabel('Rotation Error Magnitude [rad]')
        ax.set_xlabel('Time [s]')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
    else:
        print("\nOrientation tracking disabled: skipping orientation error plots/statistics.")
    
    # Print position error summary
    print("\n" + "=" * 60)
    print("Position Error Summary:")
    print("=" * 60)
    for wp_idx, point in enumerate(desired_points):
        pos_des = point['position']
        # Find closest point in trajectory to this waypoint
        pos_errors = np.linalg.norm(X[:, 0:3] - pos_des, axis=1)
        min_error_idx = np.argmin(pos_errors)
        min_error = pos_errors[min_error_idx]
        final_pos_error = np.linalg.norm(X[-1, 0:3] - pos_des)
        mean_pos_error = np.mean(pos_errors)
        print(f"  Waypoint {wp_idx+1} (desired: [{pos_des[0]:.3f}, {pos_des[1]:.3f}, {pos_des[2]:.3f}]):")
        print(f"    Min distance: {min_error:.6f} m at t={times[min_error_idx]:.3f}s")
        print(f"    Mean distance: {mean_pos_error:.6f} m")
        print(f"    Final distance: {final_pos_error:.6f} m")
        print(f"    Final position: [{X[-1, 0]:.6f}, {X[-1, 1]:.6f}, {X[-1, 2]:.6f}]")
    
    plt.show()
    
    print("\nSE3 MPC DDP completed!")


if __name__ == '__main__':
    main()
