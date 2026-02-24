# ADMM+DDP 框架的数学原理

## 1. 问题表述

### 1.1 原始优化问题

我们考虑一个欠驱动多旋翼无人机的轨迹优化问题。系统的状态为 $x \in \mathbb{R}^{13}$（位置、四元数、线速度、角速度），控制输入为推力分配 $T \in \mathbb{R}^{4}$（4个旋翼的推力）。

**原始优化问题**：

$$
\begin{aligned}
\min_{X, U, T} \quad & J(X, U) + R(T) \\
\text{s.t.} \quad & x_{k+1} = f(x_k, u_k), \quad k = 0, \ldots, N-1 \\
& u_k = A \cdot T_k, \quad k = 0, \ldots, N-1 \\
& T_{\min} \leq T_k \leq T_{\max}, \quad k = 0, \ldots, N-1 \\
& x_0 = x_{\text{init}} \\
& x_k \in \mathcal{X}, \quad k = 0, \ldots, N
\end{aligned}
$$

其中：
- $X = [x_0, x_1, \ldots, x_N]$：状态轨迹
- $U = [u_0, u_1, \ldots, u_{N-1}]$：理想wrench轨迹（6维：$[F_x, F_y, F_z, M_x, M_y, M_z]^T$）
- $T = [T_0, T_1, \ldots, T_{N-1}]$：推力分配轨迹（4维）
- $J(X, U)$：轨迹跟踪代价（位置、姿态、速度等）
- $R(T)$：推力平滑代价
- $A \in \mathbb{R}^{6 \times 4}$：推力分配矩阵（将4个旋翼推力映射到6维wrench）
- $f(x, u)$：SE3动力学模型

### 1.2 耦合约束

关键约束是理想wrench $U$ 与推力分配 $T$ 之间的耦合：

$$
u_k = A \cdot T_k, \quad \forall k
$$

这个约束将**高层的理想轨迹规划**（DDP优化 $U$）与**低层的物理推力分配**（QP优化 $T$）耦合在一起。

---

## 2. ADMM 分解

### 2.1 增广拉格朗日函数

为了解耦问题，我们引入辅助变量并构造增广拉格朗日函数：

$$
\mathcal{L}_\rho(X, U, T, \lambda) = J(X, U) + R(T) + \sum_{k=0}^{N-1} \lambda_k^T (u_k - A T_k) + \frac{\rho}{2} \sum_{k=0}^{N-1} \|u_k - A T_k\|^2
$$

其中：
- $\lambda_k \in \mathbb{R}^6$：拉格朗日乘数（对偶变量）
- $\rho > 0$：惩罚参数

### 2.2 问题分解

ADMM将原问题分解为两个子问题：

1. **X-update（DDP子问题）**：优化理想轨迹 $X, U$
2. **T-update（QP子问题）**：优化推力分配 $T$

---

## 3. ADMM 迭代步骤

### 3.1 X-update（DDP子问题）

**子问题**：

$$
\begin{aligned}
(X^{t+1}, U^{t+1}) = \arg\min_{X, U} \quad & J(X, U) + \sum_{k=0}^{N-1} \lambda_k^T u_k + \frac{\rho}{2} \sum_{k=0}^{N-1} \|u_k - A T_k^t\|^2 \\
\text{s.t.} \quad & x_{k+1} = f(x_k, u_k), \quad k = 0, \ldots, N-1 \\
& x_0 = x_{\text{init}} \\
& x_k \in \mathcal{X}, \quad k = 0, \ldots, N
\end{aligned}
$$

**求解方法**：使用**DDP（Differential Dynamic Programming）**求解。

**DDP算法**：
- 使用Proximal DDP（ProxDDP）求解器
- 通过反向传播计算价值函数的Hessian
- 前向传播更新轨迹
- 支持multiple shooting，确保轨迹通过航点

**代价函数**：
$$
J_{\text{DDP}}(X, U) = \sum_{k=0}^{N-1} \ell_k(x_k, u_k) + \ell_N(x_N)
$$

其中每步代价包括：
- 位置跟踪误差：$\|p_k - p_{\text{des},k}\|^2$
- 姿态跟踪误差：$\|\log(R_{\text{des},k}^T R_k)\|^2$（SE(3)流形上的log map）
- 速度惩罚：$\|v_k\|^2$
- 控制惩罚：$\|u_k - u_{\text{ref}}\|^2$
- **ADMM惩罚项**：$\frac{\rho}{2}\|u_k - A T_k^t + \lambda_k/\rho\|^2$

### 3.2 T-update（QP子问题）

**子问题**：

$$
\begin{aligned}
T^{t+1} = \arg\min_{T} \quad & \sum_{k=0}^{N-1} \left[ \frac{\rho}{2} \|A T_k - (u_k^{t+1} + \lambda_k^t/\rho)\|^2 + \frac{w_s}{2} \|T_k - T_{k-1}\|^2 \right] \\
\text{s.t.} \quad & T_{\min} \leq T_k \leq T_{\max}, \quad k = 0, \ldots, N-1
\end{aligned}
$$

**求解方法**：每步独立求解一个**二次规划（QP）**问题。

**第 $k$ 步的QP**：

$$
\begin{aligned}
\min_{T_k} \quad & \frac{1}{2} T_k^T H_k T_k + g_k^T T_k \\
\text{s.t.} \quad & T_{\min} \leq T_k \leq T_{\max}
\end{aligned}
$$

其中：
- $H_k = A^T A + w_s I_4$（Hessian矩阵）
- $g_k = -A^T (u_k^{t+1} + \lambda_k^t/\rho) - w_s T_{k-1}$（梯度）
- $w_s$：推力平滑权重

**求解器**：使用 `scipy.optimize.minimize` 的 SLSQP 方法。

### 3.3 拉格朗日乘数更新

$$
\lambda_k^{t+1} = \lambda_k^t + \rho (u_k^{t+1} - A T_k^{t+1}), \quad k = 0, \ldots, N-1
$$

这个更新步骤推动 $u_k$ 和 $A T_k$ 逐渐一致。

---

## 4. ADMM 算法流程

**完整算法**：

```
初始化：T^0, λ^0, ρ > 0
For t = 0, 1, 2, ... (ADMM迭代):
    // X-update: 使用DDP优化理想轨迹
    (X^{t+1}, U^{t+1}) ← DDP求解器(
        min J(X,U) + Σ[λ_k^T u_k + (ρ/2)||u_k - A T_k^t||^2]
    )
    
    // T-update: 使用QP优化推力分配
    For k = 0, ..., N-1:
        T_k^{t+1} ← QP求解器(
            min (ρ/2)||A T_k - (u_k^{t+1} + λ_k^t/ρ)||^2 + (w_s/2)||T_k - T_{k-1}||^2
            s.t. T_min ≤ T_k ≤ T_max
        )
    
    // 拉格朗日乘数更新
    λ_k^{t+1} ← λ_k^t + ρ (u_k^{t+1} - A T_k^{t+1}),  ∀k
    
    // 收敛检查
    primal_residual = ||U^{t+1} - A T^{t+1}||
    dual_residual = ρ ||A (T^{t+1} - T^t)||
    If (primal_residual < ε_primal) and (dual_residual < ε_dual):
        break
```

---

## 5. 收敛性分析

### 5.1 残差定义

**原始残差（Primal Residual）**：
$$
r_{\text{primal}}^t = \|U^{t+1} - A T^{t+1}\|
$$

衡量耦合约束的违反程度。

**对偶残差（Dual Residual）**：
$$
r_{\text{dual}}^t = \rho \|A (T^{t+1} - T^t)\|
$$

衡量对偶变量的变化。

### 5.2 收敛条件

ADMM收敛当且仅当：
- **原始残差**：$r_{\text{primal}}^t < \varepsilon_{\text{primal}}$
- **对偶残差**：$r_{\text{dual}}^t < \varepsilon_{\text{dual}}$

其中 $\varepsilon_{\text{primal}}$ 和 $\varepsilon_{\text{dual}}$ 是预设的容差。

### 5.3 惩罚参数 $\rho$ 的选择

- **$\rho$ 太小**：原始残差收敛慢，对偶残差收敛快
- **$\rho$ 太大**：原始残差收敛快，对偶残差收敛慢
- **自适应策略**：可以根据残差比例动态调整 $\rho$

---

## 6. 数学优势

### 6.1 问题分解的优势

1. **解耦复杂性**：
   - DDP处理非线性动力学和复杂代价函数
   - QP处理简单的线性约束（推力上下界）

2. **计算效率**：
   - DDP：利用动态规划结构，高效求解轨迹优化
   - QP：每步独立求解，可并行化

3. **灵活性**：
   - 可以独立调整DDP和QP的求解精度
   - 可以轻松替换求解器（如用OSQP替代SLSQP）

### 6.2 与直接优化的对比

**直接优化方法**（将 $T$ 作为DDP的控制输入）：
- ❌ 控制空间维度高（4维推力 vs 6维wrench）
- ❌ 需要处理推力约束，增加DDP复杂度
- ❌ 难以利用wrench的物理意义

**ADMM分解方法**：
- ✅ DDP在理想的6维wrench空间优化（物理意义清晰）
- ✅ QP在低维推力空间处理约束（简单高效）
- ✅ 通过ADMM迭代保证一致性

---

## 7. 实现细节

### 7.1 推力分配矩阵 $A$

对于标准四旋翼（X型配置）：

$$
A = \begin{bmatrix}
0 & 0 & 0 & 0 \\  % Fx (body)
0 & 0 & 0 & 0 \\  % Fy (body)
1 & 1 & 1 & 1 \\  % Fz (body) = T1 + T2 + T3 + T4
0 & d & 0 & -d \\ % Mx = d(T2 - T4)
d & 0 & -d & 0 \\ % My = d(T1 - T3)
k & -k & k & -k   % Mz = k(T1 - T2 + T3 - T4)
\end{bmatrix}
$$

其中：
- $d$：旋翼到质心的距离
- $k$：反扭矩系数

### 7.2 欠驱动约束

对于欠驱动多旋翼（只能产生body-z方向的力）：
- $F_x^{\text{body}} = 0$，$F_y^{\text{body}} = 0$
- 只有 $F_z^{\text{body}}$ 和力矩 $[M_x, M_y, M_z]^T$ 可控
- 水平力通过姿态倾斜产生：$F_{\text{world}} = R(\theta, \phi) \cdot [0, 0, F_z]^T$

### 7.3 Multiple Shooting

DDP使用multiple shooting确保轨迹通过每个航点：
- 将时间轴分为多个段，每段对应一个航点
- 在航点处施加高权重的位置/姿态约束
- 保证轨迹精确通过所有航点

---

## 8. 当前实现的限制与改进方向

### 8.1 当前实现的近似

**理想ADMM**：在DDP的代价函数中加入ADMM惩罚项：
$$
J_{\text{DDP}}(X, U) = \sum_{k=0}^{N-1} \ell_k(x_k, u_k) + \frac{\rho}{2} \sum_{k=0}^{N-1} \|u_k - A T_k^t + \lambda_k^t/\rho\|^2
$$

**当前实现**：
- DDP优化时不包含ADMM惩罚项（因为不修改`se3_mpc_ddp.py`）
- 在DDP之后，通过后处理将$U_{\text{ref}}$向$A T - \lambda/\rho$方向调整：
  $$
  U_{\text{ref}} \leftarrow (1-\alpha) U_{\text{ref}} + \alpha (A T - \lambda/\rho)
  $$
  其中$\alpha$随迭代次数逐渐增加（但保持保守，$\alpha \leq 0.25$）

### 8.2 初始猜测的处理

**重要**：每次ADMM迭代中，DDP调用都使用**干净的初始猜测**：
- 状态轨迹初始化为：$x_k = x_0$（所有状态相同）
- 控制轨迹初始化为：$u_k = 0$或悬停推力
- **不依赖**上一次ADMM迭代的轨迹结果

这确保了每次DDP优化都是独立的，不会因为上一次的轨迹而产生偏差。

### 8.3 姿态误差大的原因

如果出现较大的姿态误差（如期望pitch=12.66°，实际=2.86°），可能的原因：

1. **欠驱动约束**：多旋翼只能产生body-z方向的力，水平力需要通过姿态倾斜产生
2. **DDP优化出的理想姿态**可能在实际的推力约束下难以实现
3. **ADMM后处理只调整了$U_{\text{ref}}$**，没有调整$X_{\text{ref}}$（状态轨迹）
4. **ADMM惩罚项缺失**：DDP优化时没有考虑与$A T$的一致性

### 8.4 改进方向

1. **在DDP代价函数中加入ADMM惩罚项**：
   - 修改`se3_mpc_ddp.py`的`create_stage`方法
   - 添加`ControlErrorResidual`：$\|u_k - (A T_k - \lambda_k/\rho)\|^2$
   - 权重设为$\rho/2$

2. **同时调整状态轨迹**：
   - 在ADMM后处理中，不仅调整$U_{\text{ref}}$，也调整$X_{\text{ref}}$
   - 根据调整后的$U_{\text{ref}}$，通过动力学前向传播更新$X_{\text{ref}}$

3. **增加ADMM迭代次数**：
   - 当前默认3次，可以增加到5-10次
   - 观察原始残差和对偶残差的收敛情况

---

## 9. 总结

ADMM+DDP框架通过以下方式解决欠驱动多旋翼轨迹优化问题：

1. **问题分解**：将复杂的轨迹优化问题分解为DDP（轨迹规划）和QP（推力分配）两个子问题
2. **迭代求解**：通过ADMM迭代，逐步使理想wrench和实际推力分配一致
3. **收敛保证**：在凸优化假设下，ADMM保证收敛到全局最优解
4. **实际应用**：对于非凸问题（如SE3轨迹优化），ADMM通常能找到良好的局部最优解

这种方法的优势在于**结合了DDP的轨迹优化能力和QP的约束处理能力**，同时保持了计算效率和数值稳定性。

**当前实现的改进空间**：在DDP代价函数中直接加入ADMM惩罚项，可以更准确地实现ADMM算法，减少姿态误差。
