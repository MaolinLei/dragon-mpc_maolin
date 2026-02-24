#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
时间优化 + 置信域约束模块
=========================

功能：
1. Time-optimal control: 最小化总时间，同时满足动力学约束
2. Time-free optimization: 将时间步长 dt 作为优化变量
3. Trust region constraints: 限制状态和控制的变化范围，确保轨迹可信

应用场景：
- 让轨迹更快（最小化总时间）
- 让轨迹更平坦（平滑性约束）
- 让轨迹更可信（置信域约束）
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, Bounds
import aligator
import pinocchio as pin


class TimeOptimalCost(aligator.StageFunction):
    """
    时间最优代价函数：最小化时间步长 dt
    在 DDP 中，这会被添加到每个 stage 的代价中
    """
    def __init__(self, ndx, nu, dt_ref=0.01, weight=1.0):
        """
        Args:
            ndx: 状态维度
            nu: 控制维度
            dt_ref: 参考时间步长（用于归一化）
            weight: 时间代价权重
        """
        super().__init__(ndx, nu, 1)  # 输出1个标量（时间代价）
        self._ndx = ndx
        self._nu = nu
        self.dt_ref = dt_ref
        self.weight = weight
    
    def __getinitargs__(self):
        return (self._ndx, self._nu, self.dt_ref, self.weight)
    
    def evaluate(self, x, u, data):
        """
        计算时间代价：weight * (dt / dt_ref)^2
        注意：这里 dt 是 stage 的时间步长，需要从外部传入
        为了简化，我们使用固定的时间代价（实际应用中 dt 应该是优化变量）
        """
        # 简化版本：返回固定时间代价
        # 实际应用中，dt 应该作为优化变量传入
        data.value[0] = self.weight * (1.0 / self.dt_ref) ** 2
    
    def computeJacobians(self, x, u, data):
        """时间代价对状态和控制的雅可比（这里为0，因为时间代价不依赖于状态/控制）"""
        if hasattr(data, 'Jx'):
            data.Jx[:] = 0.0
        if hasattr(data, 'Ju'):
            data.Ju[:] = 0.0


class SmoothnessCost(aligator.StageFunction):
    """
    平滑性代价函数：惩罚状态和控制的变化率
    让轨迹更平坦、更平滑
    """
    def __init__(self, ndx, nu, x_prev=None, u_prev=None, weight=0.1):
        """
        Args:
            ndx: 状态维度
            nu: 控制维度
            x_prev: 前一步状态（用于计算变化率）
            u_prev: 前一步控制（用于计算变化率）
            weight: 平滑性权重
        """
        super().__init__(ndx, nu, 1)
        self._ndx = ndx
        self._nu = nu
        self.x_prev = x_prev if x_prev is not None else np.zeros(ndx)
        self.u_prev = u_prev if u_prev is not None else np.zeros(nu)
        self.weight = weight
    
    def __getinitargs__(self):
        return (self._ndx, self._nu, self.x_prev, self.u_prev, self.weight)
    
    def evaluate(self, x, u, data):
        """
        计算平滑性代价：weight * (||x - x_prev||^2 + ||u - u_prev||^2)
        """
        dx = x - self.x_prev
        du = u - self.u_prev
        smoothness_cost = self.weight * (np.sum(dx**2) + np.sum(du**2))
        data.value[0] = smoothness_cost
    
    def computeJacobians(self, x, u, data):
        """平滑性代价的雅可比"""
        if hasattr(data, 'Jx'):
            data.Jx[:] = 2.0 * self.weight * (x - self.x_prev)
        if hasattr(data, 'Ju'):
            data.Ju[:] = 2.0 * self.weight * (u - self.u_prev)


class TrustRegionResidual(aligator.StageFunction):
    """
    置信域约束残差函数
    限制状态和控制在可信区域内（相对于参考轨迹）
    """
    def __init__(self, ndx, nu, x_ref, u_ref, delta_x_max, delta_u_max):
        """
        Args:
            ndx: 状态维度
            nu: 控制维度
            x_ref: 参考状态（置信域中心）
            u_ref: 参考控制（置信域中心）
            delta_x_max: 状态置信域半径（最大允许偏差）
            delta_u_max: 控制置信域半径（最大允许偏差）
        """
        super().__init__(ndx, nu, 1)  # 输出1个标量（违反程度）
        self._ndx = ndx
        self._nu = nu
        self.x_ref = np.array(x_ref, dtype=np.float64)
        self.u_ref = np.array(u_ref, dtype=np.float64)
        self.delta_x_max = float(delta_x_max)
        self.delta_u_max = float(delta_u_max)
    
    def __getinitargs__(self):
        return (self._ndx, self._nu, self.x_ref, self.u_ref, 
                self.delta_x_max, self.delta_u_max)
    
    def evaluate(self, x, u, data):
        """
        计算置信域违反程度：
        violation = max(||x - x_ref|| / delta_x_max - 1, ||u - u_ref|| / delta_u_max - 1, 0)
        如果 violation > 0，说明超出了置信域
        """
        dx = x - self.x_ref
        du = u - self.u_ref
        
        dx_norm = np.linalg.norm(dx)
        du_norm = np.linalg.norm(du)
        
        violation_x = max(0.0, dx_norm / max(self.delta_x_max, 1e-6) - 1.0)
        violation_u = max(0.0, du_norm / max(self.delta_u_max, 1e-6) - 1.0)
        
        violation = max(violation_x, violation_u)
        data.value[0] = violation
    
    def computeJacobians(self, x, u, data):
        """置信域违反程度的雅可比"""
        dx = x - self.x_ref
        du = u - self.u_ref
        
        dx_norm = np.linalg.norm(dx)
        du_norm = np.linalg.norm(du)
        
        violation_x = max(0.0, dx_norm / max(self.delta_x_max, 1e-6) - 1.0)
        violation_u = max(0.0, du_norm / max(self.delta_u_max, 1e-6) - 1.0)
        
        if hasattr(data, 'Jx'):
            data.Jx[:] = 0.0
            if violation_x > 0 and dx_norm > 1e-6:
                # 违反状态置信域
                data.Jx[:] = (dx / dx_norm) / max(self.delta_x_max, 1e-6)
        
        if hasattr(data, 'Ju'):
            data.Ju[:] = 0.0
            if violation_u > 0 and du_norm > 1e-6:
                # 违反控制置信域
                data.Ju[:] = (du / du_norm) / max(self.delta_u_max, 1e-6)


def optimize_time_free_trajectory(
    x0, xdes_list, dynamics_func, dt_min=0.005, dt_max=0.05, 
    dt_init=0.01, max_iters=100, trust_region=True, smoothness=True
):
    """
    时间自由优化：将时间步长 dt 作为优化变量
    
    Args:
        x0: 初始状态
        xdes_list: 期望状态列表
        dynamics_func: 动力学函数 f(x, u, dt) -> x_next
        dt_min: 最小时间步长
        dt_max: 最大时间步长
        dt_init: 初始时间步长
        max_iters: 最大迭代次数
        trust_region: 是否使用置信域约束
        smoothness: 是否使用平滑性约束
    
    Returns:
        xs: 优化后的状态轨迹
        us: 优化后的控制轨迹
        dts: 优化后的时间步长序列
        total_time: 总时间
    """
    N = len(xdes_list)
    ndx = len(x0)
    nu = 6  # 假设控制维度为6（force + torque）
    
    # 优化变量：[u_0, u_1, ..., u_{N-1}, dt_0, dt_1, ..., dt_{N-1}]
    # 总维度：N * nu + N
    n_vars = N * nu + N
    
    def objective(vars):
        """目标函数：最小化总时间 + 平滑性代价"""
        us = vars[:N*nu].reshape(N, nu)
        dts = vars[N*nu:].reshape(N)
        
        # 1. 总时间代价
        total_time_cost = np.sum(dts)
        
        # 2. 平滑性代价（控制变化率）
        smoothness_cost = 0.0
        if smoothness:
            for k in range(1, N):
                du = us[k] - us[k-1]
                smoothness_cost += 0.1 * np.sum(du**2)
        
        return total_time_cost + smoothness_cost
    
    def constraints(vars):
        """约束函数：动力学约束 + 置信域约束"""
        us = vars[:N*nu].reshape(N, nu)
        dts = vars[N*nu:].reshape(N)
        
        # 前向积分
        xs = [x0]
        x = x0.copy()
        
        constraints_list = []
        
        for k in range(N):
            u = us[k]
            dt = dts[k]
            
            # 动力学约束：x_{k+1} = f(x_k, u_k, dt_k)
            x_next = dynamics_func(x, u, dt)
            
            # 约束：x_next 应该接近 xdes_list[k]
            constraint = x_next - xdes_list[k]
            constraints_list.extend(constraint)
            
            # 置信域约束（如果启用）
            if trust_region:
                dx = x - xdes_list[k] if k > 0 else np.zeros(ndx)
                du = u
                dx_norm = np.linalg.norm(dx)
                du_norm = np.linalg.norm(du)
                
                # 限制状态和控制偏差
                delta_x_max = 2.0  # 状态置信域半径
                delta_u_max = 10.0  # 控制置信域半径
                
                if dx_norm > delta_x_max:
                    constraints_list.append(dx_norm - delta_x_max)
                if du_norm > delta_u_max:
                    constraints_list.append(du_norm - delta_u_max)
            
            x = x_next
            xs.append(x)
        
        return np.array(constraints_list)
    
    # 初始猜测
    us_init = np.zeros(N * nu)
    dts_init = np.full(N, dt_init)
    vars_init = np.concatenate([us_init, dts_init])
    
    # 边界约束
    bounds = Bounds(
        lb=np.concatenate([np.full(N*nu, -np.inf), np.full(N, dt_min)]),
        ub=np.concatenate([np.full(N*nu, np.inf), np.full(N, dt_max)])
    )
    
    # 优化
    result = minimize(
        objective,
        vars_init,
        method='SLSQP',
        bounds=bounds,
        constraints={'type': 'eq', 'fun': constraints},
        options={'maxiter': max_iters}
    )
    
    if not result.success:
        print(f"Warning: Time-free optimization did not converge: {result.message}")
    
    # 提取结果
    us_opt = result.x[:N*nu].reshape(N, nu)
    dts_opt = result.x[N*nu:].reshape(N)
    
    # 前向积分得到状态轨迹
    xs_opt = [x0]
    x = x0.copy()
    for k in range(N):
        x = dynamics_func(x, us_opt[k], dts_opt[k])
        xs_opt.append(x)
    
    total_time = np.sum(dts_opt)
    
    return np.array(xs_opt), us_opt, dts_opt, total_time


def add_time_optimal_to_stage(stage_cost, space, dt_ref=0.01, time_weight=0.1):
    """
    向 stage 代价中添加时间最优项
    
    Args:
        stage_cost: aligator.CostStack
        space: aligator 流形空间
        dt_ref: 参考时间步长
        time_weight: 时间代价权重
    """
    time_cost_res = TimeOptimalCost(space.ndx, 6, dt_ref, time_weight)
    stage_cost.addCost(aligator.QuadraticResidualCost(
        space, time_cost_res, np.eye(1)
    ))


def add_smoothness_to_stage(stage_cost, space, x_prev, u_prev, smooth_weight=0.1):
    """
    向 stage 代价中添加平滑性项
    
    Args:
        stage_cost: aligator.CostStack
        space: aligator 流形空间
        x_prev: 前一步状态
        u_prev: 前一步控制
        smooth_weight: 平滑性权重
    """
    smooth_cost_res = SmoothnessCost(space.ndx, 6, x_prev, u_prev, smooth_weight)
    stage_cost.addCost(aligator.QuadraticResidualCost(
        space, smooth_cost_res, np.eye(1)
    ))


def add_trust_region_to_stage(stage_cost, space, x_ref, u_ref, 
                              delta_x_max=2.0, delta_u_max=10.0, trust_weight=100.0):
    """
    向 stage 代价中添加置信域约束
    
    Args:
        stage_cost: aligator.CostStack
        space: aligator 流形空间
        x_ref: 参考状态（置信域中心）
        u_ref: 参考控制（置信域中心）
        delta_x_max: 状态置信域半径
        delta_u_max: 控制置信域半径
        trust_weight: 置信域约束权重
    """
    trust_res = TrustRegionResidual(space.ndx, 6, x_ref, u_ref, delta_x_max, delta_u_max)
    stage_cost.addCost(aligator.QuadraticResidualCost(
        space, trust_res, trust_weight * np.eye(1)
    ))


if __name__ == "__main__":
    print("时间优化 + 置信域约束模块")
    print("=" * 50)
    print("功能：")
    print("1. TimeOptimalCost: 最小化时间步长")
    print("2. SmoothnessCost: 惩罚状态和控制变化率")
    print("3. TrustRegionResidual: 限制在置信域内")
    print("4. optimize_time_free_trajectory: 时间自由优化")
    print("=" * 50)
