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

# Global space object to avoid serialization issues
_global_space_cache = {}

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
    def __init__(self, space, nu: int, mass: float):
        self.mass = mass
        # Inertia matrix (simplified as identity, can be customized)
        self.inertia = np.eye(3)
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
        return (self.__class__, (_global_space_cache[key], self._nu, self.mass))
    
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
        
        f = u[0:3]
        tau = u[3:6]
        
        # Normalize quaternion
        q = q / np.linalg.norm(q)
        
        # Convert quaternion to rotation matrix
        quat = pin.Quaternion(q[3], q[0], q[1], q[2])  # w, x, y, z
        R = quat.toRotationMatrix()
        
        # State derivatives
        dp_dt = v  # Position derivative
        
        # Velocity derivative: dv/dt = R @ f / m + g
        gravity = np.array([0, 0, -9.81])
        dv_dt = R @ f / self.mass + gravity
        
        # Quaternion derivative: dq/dt = 0.5 * q * [0, omega]
        # Simplified: dq/dt = 0.5 * quaternion_multiply(q, [0, omega_x, omega_y, omega_z])
        omega_quat = pin.Quaternion(0, omega[0], omega[1], omega[2])
        dq_quat = quat * omega_quat
        dq_dt = 0.5 * np.array([dq_quat.x, dq_quat.y, dq_quat.z, dq_quat.w])
        
        # Angular velocity derivative: domega/dt = I^-1 @ tau
        domega_dt = self.inertia_inv @ tau
        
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
            
            omega_quat = pin.Quaternion(0, omega[0], omega[1], omega[2])
            dq_quat = quat * omega_quat
            dq_dt = 0.5 * np.array([dq_quat.x, dq_quat.y, dq_quat.z, dq_quat.w])
            domega_dt = self.inertia_inv @ tau
            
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
            Ju[7:10, 0:3] = R / self.mass
            
            # domega_dt/dtau = I^-1
            Ju[10:13, 3:6] = self.inertia_inv
            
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
            Ju[7:10, 0:3] = R / self.mass
            
            # domega_dt/dtau = I^-1
            Ju[10:13, 3:6] = self.inertia_inv
            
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
    
    def __init__(self, mass=1.0, dt=0.02, horizon=50, minimize_z_force=True):
        self.mass = mass
        self.dt = dt
        self.horizon = horizon
        
        # State dimension: [p(3), q(4), v(3), omega(3)] = 13
        # Tangent space dimension for SE3: 6 (position 3 + rotation 3)
        # But we use full state representation
        self.nx = 13  # Full state dimension
        self.ndx = 13  # Tangent space dimension (simplified)
        self.nu = 6   # Control: [force(3), torque(3)]
        
        # Create a simple Euclidean space (we'll handle SE3 constraints in cost)
        # For proper SE3 manifold, would need aligator.manifolds.SE3Manifold if available
        self.space = aligator.manifolds.EuclideanSpace(self.ndx)
        
        # Create ODE and integrator using global space cache
        # Store space in global cache
        key = (self.ndx,)
        if key not in _global_space_cache:
            _global_space_cache[key] = self.space
        self.ode = SE3DynamicsODE(_global_space_cache[key], self.nu, self.mass)
        self.integrator = aligator.dynamics.IntegratorRK2(self.ode, self.dt)
        
        # Cost weights
        self.w_pos = 10.0 * np.eye(3)  # Position tracking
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
        
        self.w_torque = 0.01 * np.eye(3)  # Torque penalty
    
    def create_stage(self, xdes, Rdes=None, is_waypoint=False, waypoint_weight=1000.0, dt=None):
        """
        Create a stage for the MPC
        xdes: desired state [p(3), q(4), v(3), omega(3)]
        Rdes: desired rotation matrix (3x3), if None, computed from quaternion in xdes
        is_waypoint: If True, use higher weights to enforce waypoint constraint
        waypoint_weight: Multiplier for waypoint weights (default: 1000.0)
        dt: Time step for this stage (if None, uses self.dt)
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
        rcost.addCost(aligator.QuadraticResidualCost(
            self.space, pos_res, w_mult * self.w_pos))
        
        # Rotation error cost (using rotation matrix on SE3 manifold)
        if Rdes is None:
            # Convert quaternion to rotation matrix
            q_des = xdes[3:7]
            q_des = q_des / np.linalg.norm(q_des)
            quat_des = pin.Quaternion(q_des[3], q_des[0], q_des[1], q_des[2])
            Rdes = quat_des.toRotationMatrix()
        
        rot_res = SE3RotationResidual(self.space.ndx, self.nu, Rdes)
        rcost.addCost(aligator.QuadraticResidualCost(
            self.space, rot_res, w_mult * self.w_rot))
        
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
        w_u = np.block([[self.w_force, np.zeros((3, 3))],
                       [np.zeros((3, 3)), self.w_torque]])
        rcost.addCost(aligator.QuadraticControlCost(self.space, np.zeros(self.nu), w_u))
        
        # Use specified dt or default
        stage_dt = dt if dt is not None else self.dt
        
        # Create integrator with specified time step
        # If dt is different, create a new integrator with that dt
        if stage_dt != self.dt:
            # Create a new ODE instance for this stage (needs different dt)
            # Note: We need to create a new dynamics object with the new dt
            stage_ode = SE3DynamicsODE(_global_space_cache[(self.ndx,)], self.nu, self.mass)
            stage_integrator = aligator.dynamics.IntegratorRK2(stage_ode, stage_dt)
        else:
            # Use default integrator
            stage_integrator = self.integrator
        
        # Create stage model with integrator
        stm = aligator.StageModel(rcost, stage_integrator)
        
        return stm
    
    def solve(self, x0, xdes_list, max_iters=50, Rdes_list=None, use_multiple_shooting=False, dt_list=None, arrival_times=None, steps_per_segment=None, terminal_velocity_zero=True):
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
                
                # Create stage with target waypoint and specified time step
                stage = self.create_stage(xdes_list[target_waypoint], Rdes_list[target_waypoint], dt=stage_dt)
                
                # Add high-weight constraint if this is a waypoint stage
                if i in waypoint_stage_indices:
                    wp_idx = waypoint_stage_indices.index(i)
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
                    if Rdes_wp is not None:
                        rot_res_wp = SE3RotationResidual(self.space.ndx, self.nu, Rdes_wp)
                        waypoint_cost.addCost(aligator.QuadraticResidualCost(
                            self.space, rot_res_wp, 1000.0 * self.w_rot))
                    
                    # Combine waypoint cost with stage cost
                    # Note: We need to merge costs, but Aligator may not support this directly
                    # Instead, we'll modify the stage creation to include waypoint cost
                    # For now, we'll add it to the stage's cost stack
                    # This is a workaround - ideally we'd use constraints
                    stage_cost = stage.cost
                    if hasattr(stage_cost, 'addCost'):
                        stage_cost.addCost(aligator.QuadraticResidualCost(
                            self.space, pos_res_wp, 1000.0 * self.w_pos))
                        if Rdes_wp is not None:
                            rot_res_wp = SE3RotationResidual(self.space.ndx, self.nu, Rdes_wp)
                            stage_cost.addCost(aligator.QuadraticResidualCost(
                                self.space, rot_res_wp, 1000.0 * self.w_rot))
                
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
            stages = [self.create_stage(xdes_list[i], Rdes_list[i]) 
                     for i in range(self.horizon)]
        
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
        
        # Position terminal cost
        pos_selection = np.hstack([np.eye(3), np.zeros((3, self.ndx - 3))])
        pos_res_term = aligator.LinearFunctionComposition(
            state_res_term, pos_selection, np.zeros(3)
        )
        term_cost.addCost(aligator.QuadraticResidualCost(
            self.space, pos_res_term, 100.0 * self.w_pos))
        
        # Rotation terminal cost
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
            # Use very high weight to strongly enforce zero velocity (1000x normal weight)
            term_cost.addCost(aligator.QuadraticResidualCost(
                self.space, vel_res_term, 1000.0 * self.w_vel))  # Very high weight to enforce zero velocity
            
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
            # Use very high weight to strongly enforce zero angular velocity (1000x normal weight)
            term_cost.addCost(aligator.QuadraticResidualCost(
                self.space, omega_res_term, 1000.0 * self.w_omega))  # Very high weight to enforce zero angular velocity
        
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
        xs = [x0.copy() for _ in range(self.horizon + 1)]
        us = [np.zeros(self.nu) for _ in range(self.horizon)]
        
        # Solve
        solver.run(problem, xs, us)
        
        return solver, problem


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
        'min_horizon': 40,      # Minimum steps
        'max_horizon': 800,      # Maximum steps
        'target_speed': 0.0,    # Expected speed (m/s)
        'safety_factor': 1.8    # Safety margin
    }
    
    # Other parameters
    mass = 1.0
    nsim = 100
    
    # Initial state: [p(3), q(4), v(3), omega(3)]
    x0 = np.zeros(13)
    x0[0:3] = np.array([0.0, 0.0, 0.0])  # Initial position
    x0[3:7] = np.array([0.0, 0.0, 0.0, 1.0])  # Identity quaternion (w, x, y, z)
    # x0[7:10] and x0[10:13] are zero (zero velocities)
    
    # Define multiple desired points (trajectory) using rotation matrices
    # Example: create a trajectory with 3 waypoints
    desired_points = [
        {
            'position': np.array([0.5, 0.5, 0.5]),
            'rotation': pin.AngleAxis(np.pi / 6, np.array([0, 0, 1])).toRotationMatrix()  # 30 deg around z
        },
        {
            'position': np.array([1.0, 1.0, 1.0]),
            'rotation': pin.AngleAxis(np.pi / 4, np.array([0, 1, 0])).toRotationMatrix()  # 45 deg around z
        },
        {
            'position': np.array([1.5, 1.5, 1.5]),
            'rotation': pin.AngleAxis(np.pi / 3, np.array([1, 0, 0])).toRotationMatrix()  # 60 deg around z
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
    for i, point in enumerate(desired_points):
        # Convert rotation matrix to axis-angle for compact display
        R = point['rotation']
        # Extract rotation angle and axis
        trace = np.trace(R)
        angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
        if angle > 1e-6:
            # Extract axis from skew-symmetric part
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
    
    # Create MPC
    # minimize_z_force: If True, add higher penalty for z-direction force to minimize it
    minimize_z_force = True  # Set to True to minimize z-direction force (positive z = upward)
    mpc = SE3MPC(mass=mass, dt=dt, horizon=horizon, minimize_z_force=minimize_z_force)
    
    # Solve initial problem with multiple desired points
    # Adaptive iteration count: longer horizons may need more iterations
    # Base: 50 iterations, add 1 per 2 horizon steps beyond 40
    max_iters = max(100, 100 + (horizon - 40) // 2)
    max_iters = min(max_iters, 150)  # Cap at 150 to avoid excessive computation
    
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
    dt_list = [0.005, 0.01, 0.015]  # Different dt for each of 3 segments
    
    # Option 3: Specify arrival times for each waypoint (in seconds)
    # If provided, will automatically compute steps_per_segment based on arrival times
    # This overrides equal step distribution
    arrival_times = None  # Set to None to use equal distribution
    # arrival_times = [0.5, 1.0, 1.5]  # Waypoint 1 at 0.5s, waypoint 2 at 1.0s, waypoint 3 at 1.5s
    
    # Option 4: Directly specify steps per segment (highest priority, overrides arrival_times)
    # If provided, directly sets the number of steps for each segment
    # Example: [100, 150, 110] means segment 1 has 100 steps, segment 2 has 150 steps, segment 3 has 110 steps
    # Note: steps_per_segment should sum to horizon (will be auto-adjusted if not)
    # steps_per_segment = None  # Set to None to use arrival_times or equal distribution
    steps_per_segment = [100, 150, 110]  # Directly specify steps for each segment
    
    # Terminal velocity constraint: set final velocity to zero
    terminal_velocity_zero = True  # Set to True to enforce zero velocity at terminal state
    
    try:
        solver, problem = mpc.solve(
            x0, xdes_list, 
            max_iters=max_iters, 
            Rdes_list=Rdes_list,
            use_multiple_shooting=True,  # Enable multiple shooting
            dt_list=dt_list,  # Optional: different time steps per segment
            arrival_times=arrival_times,  # Optional: desired arrival times for each waypoint
            steps_per_segment=steps_per_segment,  # Optional: directly specify steps per segment
            terminal_velocity_zero=terminal_velocity_zero  # Enforce zero velocity at terminal state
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
    
    # Print force statistics (especially z-direction force)
    print(f"\nForce Statistics:")
    forces = np.array([u[0:3] for u in us_traj])  # Extract forces from control sequence
    print(f"  Force range:")
    print(f"    Fx: [{forces[:, 0].min():.4f}, {forces[:, 0].max():.4f}] N, mean: {forces[:, 0].mean():.4f} N")
    print(f"    Fy: [{forces[:, 1].min():.4f}, {forces[:, 1].max():.4f}] N, mean: {forces[:, 1].mean():.4f} N")
    print(f"    Fz: [{forces[:, 2].min():.4f}, {forces[:, 2].max():.4f}] N, mean: {forces[:, 2].mean():.4f} N")
    print(f"  Force magnitudes:")
    force_magnitudes = np.linalg.norm(forces, axis=1)
    print(f"    Mean force magnitude: {force_magnitudes.mean():.4f} N")
    print(f"    Max force magnitude: {force_magnitudes.max():.4f} N")
    print(f"    Z-direction force (Fz) statistics:")
    print(f"      Mean |Fz|: {np.abs(forces[:, 2]).mean():.4f} N")
    print(f"      Max |Fz|: {np.abs(forces[:, 2]).max():.4f} N")
    if minimize_z_force:
        print(f"  Note: Z-direction force minimization enabled (weight = {mpc.w_force[2, 2]:.4f})")
    
    # Extract trajectory (re-assign after checking)
    xs_traj = solver.results.xs.tolist()
    us_traj = solver.results.us.tolist()
    
    # Simulate forward
    print("\nSimulating trajectory...")
    X = np.zeros((len(xs_traj), mpc.nx))
    U = np.zeros((len(us_traj), mpc.nu))
    
    for i in range(len(xs_traj)):
        X[i, :] = xs_traj[i]
    for i in range(len(us_traj)):
        U[i, :] = us_traj[i]
    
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
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    fig.suptitle('Control Inputs')
    axes[0].plot(times[:-1], U[:, 0:3])
    axes[0].set_ylabel('Force [N]')
    axes[0].legend(['Fx', 'Fy', 'Fz'])
    axes[0].grid(True)
    axes[0].set_title('Forces')
    axes[1].plot(times[:-1], U[:, 3:6])
    axes[1].set_ylabel('Torque [Nm]')
    axes[1].legend(['Tx', 'Ty', 'Tz'])
    axes[1].grid(True)
    axes[1].set_title('Torques')
    axes[-1].set_xlabel('Time [s]')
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
            
            # Convert to log map (so(3) representation) - this is the SE3 manifold error
            # log: SO(3) -> so(3), where so(3) is the Lie algebra (3D vector)
            try:
                so3 = pin.SO3(R_err)
                rot_errors[i, :] = pin.log(so3)  # Log map: rotation matrix -> so(3) vector
            except:
                # Fallback: manual computation using axis-angle (log map formula)
                trace = np.trace(R_err)
                angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
                if angle > 1e-6:
                    skew = (R_err - R_err.T) / (2 * np.sin(angle))
                    axis = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
                    axis = axis / np.linalg.norm(axis)
                    rot_errors[i, :] = angle * axis  # Log map: angle * axis
                else:
                    rot_errors[i, :] = np.zeros(3)
        
        # Compute error statistics
        error_magnitude = np.linalg.norm(rot_errors, axis=1)
        max_error_idx = np.argmax(error_magnitude)
        min_error_idx = np.argmin(error_magnitude)
        final_error = error_magnitude[-1]
        mean_error = np.mean(error_magnitude)
        
        # Print orientation error statistics
        print(f"\n  Waypoint {wp_idx+1} Orientation Error (SE3 log map):")
        print(f"    Max error: {error_magnitude[max_error_idx]:.6f} rad ({np.degrees(error_magnitude[max_error_idx]):.3f}°) at t={times[max_error_idx]:.3f}s")
        print(f"    Min error: {error_magnitude[min_error_idx]:.6f} rad ({np.degrees(error_magnitude[min_error_idx]):.3f}°) at t={times[min_error_idx]:.3f}s")
        print(f"    Mean error: {mean_error:.6f} rad ({np.degrees(mean_error):.3f}°)")
        print(f"    Final error: {final_error:.6f} rad ({np.degrees(final_error):.3f}°)")
        print(f"    Final error components [rx, ry, rz]: [{rot_errors[-1, 0]:.6f}, {rot_errors[-1, 1]:.6f}, {rot_errors[-1, 2]:.6f}] rad")
        
        rot_errors_all.append(rot_errors)
        waypoint_labels.append(f'Waypoint {wp_idx+1}')
    
    # Plot rotation errors for each waypoint (log map components)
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
    
    # Also plot rotation error magnitude (norm of log map)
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
