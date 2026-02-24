#!/usr/bin/env python3

"""
Standalone Dragon MPC script that runs without ROS
This maintains the original functionality while adding the option to use ROS
"""

import sys
import os
import numpy as np
import time
import matplotlib.pyplot as plt

# Add the parent directory to the path to access dragon_mpc package
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
sys.path.insert(0, parent_dir)

# Import dragon modules
from dragon_mpc.dragon_pinocchio import DragonRobot
from dragon_mpc.dragon_aligator import DragonDynamics
import aligator
import pinocchio as pin

VISUALIZE = False  # Set to True if you want to visualize the robot (but needs zmq server running)

class MPCConfig:
    """Configuration class for MPC parameters"""
    def __init__(self):
        self.mpc_horizon = 20
        self.dt = 0.02
        self.nsim = 100
        self.max_iters = 50
        self.initial_max_iters = 50
        self.tolerance = 1e-3
        self.mu_init = 1e-6
        # Control weights (split gimbals vs link joints)
        self.w_u_thrust = 1e-4
        self.w_u_gimbal = 1e-2
        self.w_u_link = 1e-2
    
    @classmethod
    def load_defaults(cls):
        """Load default configuration"""
        return cls()

def main():
    """Main function that runs the original dragon MPC code"""
    print("Running Dragon MPC in standalone mode...")
    
    # Load MPC configuration
    config = MPCConfig.load_defaults()
    
    # Use absolute paths relative to the script location
    urdf_path = os.path.join(parent_dir, "dragon_mpc", "model", "robot.urdf")
    mesh_dir = os.path.join(parent_dir, "dragon_mpc", "model")
    
    # Check if files exist
    if not os.path.exists(urdf_path):
        print(f"Error: URDF file not found at {urdf_path}")
        return
        
    if not os.path.exists(mesh_dir):
        print(f"Error: Mesh directory not found at {mesh_dir}")
        return
    
    # Initialize robot
    robot = DragonRobot(
        urdf_path, mesh_dir, locked_joint_names=[],
        load_visual_model=VISUALIZE
    )

    # Set initial configuration
    q = robot.q.copy()
    q[0:3] = np.array([0.0, 0.0, 0.0])  # Set position to (0.0, 0.0, 0.0)

    q[0:7] = np.array([0.846553, 0.420521, 0.0847645, 0.00130326, -0.000586209, 0.889085, -0.457739])
    q[3:7] = q[3:7]/np.linalg.norm(q[3:7])  # Normalize quaternion component

    # rot0 = pin.AngleAxis(0, np.array([0, 0, 1]))  # Identity rotation
    
    # q[3:7] = pin.Quaternion(rot0).coeffs()  # Set orientation to identity quaternion
    print(f"Initial configuration (first 10 elements): {q[:10]}")

    q[10] = np.pi/2 
    q[14] = np.pi/2  
    q[18] = np.pi/2  
    
    # Visualize initial configuration
    if VISUALIZE:
        robot.visualize(q)
    robot.set_config(q)
    
    # Initialize state
    x0 = np.concatenate((q, np.zeros(robot.model.nv)))

    # Initialize dragon dynamics
    dragon = DragonDynamics(
        robot,
        w_u_thrust=config.w_u_thrust,
        w_u_gimbal=config.w_u_gimbal,
        w_u_link=config.w_u_link,
    )
    dragon_integrator = dragon.create_integrator(dragon.create_dynamics([True, True, True, True]))
    ode_data = dragon_integrator.createData()

    # MPC parameters - now using config
    tf = config.nsim * config.dt  # in seconds
    times = np.linspace(0, tf, config.nsim + 1)

    # Target states
    xdes = x0.copy()

    com_offset = np.array([0.0, 0.0, 0.3])
    com_des = dragon.com0.copy() + com_offset  # Desired center of mass position

    # Create MPC stages
    print(f"Creating MPC stages with horizon={config.mpc_horizon} and dt={config.dt}...")
    stages = [dragon.createStage([True, True, True, True], xdes, com_des=com_des) for _ in range(config.mpc_horizon)]

    # Terminal cost
    cent_mom_ter = aligator.CentroidalMomentumResidual(
        dragon.space.ndx, dragon.nu, dragon.robot.model, np.zeros(6)
    )
    
    term_cost = aligator.CostStack(dragon.space, dragon.nu)
    term_cost.addCost(aligator.QuadraticResidualCost(dragon.space, cent_mom_ter, np.eye(6)))

    # Create optimization problem
    problem = aligator.TrajOptProblem(x0, stages, term_cost)

    # Solver configuration - now using config
    solver = aligator.SolverProxDDP(config.tolerance, config.mu_init, verbose=aligator.VerboseLevel.QUIET)
    solver.rollout_type = aligator.ROLLOUT_NONLINEAR
    solver.max_iters = config.initial_max_iters
    solver.sa_strategy = aligator.SA_LINESEARCH_NONMONOTONE
    solver.force_initial_condition = True
    solver.filter.beta = 1e-5
    solver.setup(problem)

    # Initial guess
    xs = [x0] * (config.mpc_horizon + 1)
    us = [dragon.neutral_input for _ in range(config.mpc_horizon)]

    print("Running initial MPC solve...")
    solver.run(problem, xs, us)

    # Initialize simulation
    x_curr = xs[0].copy()
    us = solver.results.us.tolist().copy()

    # Storage for results
    X = np.zeros((config.nsim + 1, dragon.space.nx))
    X[0, :] = x0
    U = np.zeros((config.nsim, dragon.nu))
    # Split control storage (gimbals vs link joints)
    U_gimbal = np.zeros((config.nsim, len(dragon.gimbal_joint_names)))
    U_link = np.zeros((config.nsim, len(dragon.link_joint_names)))
    
    solver.max_iters = config.max_iters

    print(f"Starting MPC simulation for {config.nsim} steps...")
    
    # Main simulation loop
    for i in range(config.nsim):
        start_time = time.time()

        # Shift horizon
        # xs = xs[1:] + [xs[-1]]
        # us = us[1:] + [us[-1]]
        
        print("current position: ", x_curr[:3])
     
        # Update problem with current state
        problem.x0_init = x_curr.copy()
        # solver.setup(problem)
        solver.run(problem, xs, us)

        # Get control input
        ctrl_input = solver.results.us.tolist()[0]
        U[i, :] = ctrl_input
        u_split = dragon.split_control(ctrl_input)
        if U_gimbal.shape[1] == len(u_split["gimbal"]):
            U_gimbal[i, :] = u_split["gimbal"]
        if U_link.shape[1] == len(u_split["link"]):
            U_link[i, :] = u_split["link"]

        # Print timing information
        iter_time = time.time() - start_time
        print(f"Iteration {i+1}/{config.nsim} - Time: {iter_time:.4f}s")

        # Forward simulation
        # dragon_integrator.forward(x_curr, ctrl_input, ode_data)
        x_curr = solver.results.xs[1].copy() #ode_data.xnext.copy()

        # Store results
        X[i+1, :] = x_curr.copy()

        # Update for next iteration
        xs = [x_curr] * (config.mpc_horizon + 1)
        if VISUALIZE:
            robot.visualize(x_curr[:robot.model.nq])
        us = solver.results.us.tolist().copy()

    print("Simulation completed!")
    print(f"Final config: {X[-1, :robot.model.nq]}")
    print(f"Final velocity: {X[-1, robot.model.nq:]}")

    # Plot results
    print("Plotting results...")
    
    # Plot thrust forces
    fig, axes = plt.subplots(4, 1, figsize=(10, 8))
    fig.suptitle('Thrust Forces (World Frame)')
    
    for i in range(4):
        axes[i].plot(times[:-1], U[:, 3*i:3*i+3])
        axes[i].set_title(f'Thruster {i+1}')
        axes[i].set_ylabel('Force [N]')
        axes[i].legend(['Fx', 'Fy', 'Fz'])
        axes[i].grid(True)
    
    axes[-1].set_xlabel('Time [s]')
    plt.tight_layout()

    # Plot joint controls (accelerations): gimbals vs link joints
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.suptitle("Joint Controls (Acceleration Part of u): Gimbals vs Link Joints")
    t_u = times[:-1]
    for j, name in enumerate(dragon.gimbal_joint_names):
        axes[0].plot(t_u, U_gimbal[:, j], label=name)
    axes[0].set_ylabel("Gimbal acc cmd")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(ncol=2, fontsize=8)

    for j, name in enumerate(dragon.link_joint_names):
        axes[1].plot(t_u, U_link[:, j], label=name)
    axes[1].set_ylabel("Link joint acc cmd")
    axes[1].set_xlabel("Time [s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(ncol=2, fontsize=8)
    plt.tight_layout()
    
    # Plot thrust forces in body/local frame
    fig, axes = plt.subplots(4, 1, figsize=(10, 8))
    fig.suptitle('Thrust Forces (Local/Body Frame)')
    
    # Convert thrust forces to local frame for each time step
    U_local = np.zeros_like(U)
    for i in range(config.nsim):
        q_current = X[i, :robot.model.nq]  # Current configuration
        thrust_world = U[i, :12].reshape((4, 3))  # World frame thrusts
        thrust_local = robot.convert_world_thrust_to_local(thrust_world, q_current)
        U_local[i, :12] = thrust_local.flatten()
        U_local[i, 12:] = U[i, 12:]  # Copy other control inputs unchanged
    
    for i in range(4):
        axes[i].plot(times[:-1], U_local[:, 3*i:3*i+3])
        axes[i].set_title(f'Thruster {i+1} (Local Frame)')
        axes[i].set_ylabel('Force [N]')
        axes[i].legend(['Fx_local', 'Fy_local', 'Fz_local'])
        axes[i].grid(True)
    
    axes[-1].set_xlabel('Time [s]')
    plt.tight_layout()
    
    # Plot position
    fig, axes = plt.subplots(3, 1, figsize=(10, 6))
    fig.suptitle('Position')
    
    labels = ['X', 'Y', 'Z']
    for i in range(3):
        axes[i].plot(times, X[:, i])
        axes[i].set_ylabel(f'{labels[i]} [m]')
        axes[i].grid(True)
    
    axes[-1].set_xlabel('Time [s]')
    plt.tight_layout()
    
    # Plot center of mass trajectory
    print("Computing center of mass trajectory...")
    q_trajectory = X[:, :robot.model.nq]  # Extract configurations
    com_trajectory = robot.get_com_position(q_trajectory)
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 6))
    fig.suptitle('Center of Mass Trajectory')
    
    labels = ['X', 'Y', 'Z']
    colors = ['b', 'r', 'g']
    
    for i in range(3):
        axes[i].plot(times, com_trajectory[:, i], colors[i], label=f'CoM {labels[i]}')
        axes[i].axhline(y=com_des[i], color=colors[i], linestyle='--', alpha=0.7, label=f'Target {labels[i]}')
        axes[i].set_ylabel(f'CoM {labels[i]} [m]')
        axes[i].legend()
        axes[i].grid(True)
    
    axes[-1].set_xlabel('Time [s]')
    plt.tight_layout()
    
    # Plot 3D center of mass trajectory
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot trajectory
    ax.plot(com_trajectory[:, 0], com_trajectory[:, 1], com_trajectory[:, 2], 'b-', linewidth=2, label='CoM Trajectory')
    
    # Plot initial and final positions
    ax.scatter(com_trajectory[0, 0], com_trajectory[0, 1], com_trajectory[0, 2], 
               color='green', s=100, label='Start', marker='o')
    ax.scatter(com_trajectory[-1, 0], com_trajectory[-1, 1], com_trajectory[-1, 2], 
               color='red', s=100, label='End', marker='s')
    
    # Plot target position
    ax.scatter(com_des[0], com_des[1], com_des[2], 
               color='orange', s=150, label='Target', marker='*')
    
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title('3D Center of Mass Trajectory')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    
    # Plot gimbal angles
    fig, axes = plt.subplots(4, 1, figsize=(10, 8))
    fig.suptitle('Gimbal Angles')
    
    gimbal_indices = [
        [7, 8],   # gimbal 1 (roll, pitch)
        [11, 12], # gimbal 2 (roll, pitch)
        [15, 16], # gimbal 3 (roll, pitch)
        [19, 20]  # gimbal 4 (roll, pitch)
    ]
    
    for i, indices in enumerate(gimbal_indices):
        axes[i].plot(times, X[:, indices])
        axes[i].set_title(f'Gimbal {i+1}')
        axes[i].set_ylabel('Angle [rad]')
        axes[i].legend(['Roll', 'Pitch'])
        axes[i].grid(True)
    
    axes[-1].set_xlabel('Time [s]')
    plt.tight_layout()
    
    plt.show()
    
    print("Dragon MPC standalone execution completed!")
    print("Configuration Summary:")
    print(f"  MPC Horizon: {config.mpc_horizon} steps")
    print(f"  Time step: {config.dt} seconds")
    print(f"  Total simulation steps: {config.nsim}")
    print(f"  Max iterations per solve: {config.max_iters}")


if __name__ == '__main__':
    main()
