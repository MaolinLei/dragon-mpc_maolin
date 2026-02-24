#!/usr/bin/env python3

import rospy
import numpy as np
import os
import sys

from geometry_msgs.msg import Pose, Twist, PoseStamped
from geometry_msgs.msg import Pose, Twist, PoseStamped
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from spinal.msg import FourAxisCommand

# Add the parent directory to the path to access dragon_mpc package
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
sys.path.insert(0, parent_dir)


from dragon_mpc.dragon_pinocchio import DragonRobot
from dragon_mpc.dragon_aligator import DragonDynamics
import aligator
import pinocchio as pin



class DragonMPCNode:
    def __init__(self):
        rospy.init_node('dragon_mpc_node', anonymous=True)
        
        self.urdf_path = rospy.get_param('~urdf_path', 
                                       os.path.join(parent_dir, 'dragon_mpc', 'model', 'robot.urdf'))
        self.mesh_dir = rospy.get_param('~mesh_dir',
                                      os.path.join(parent_dir, 'dragon_mpc', 'model'))
        self.locked_joints = rospy.get_param('~locked_joints', 
                                           ["rotor1", "rotor2", "rotor3", "rotor4"])
        self.control_rate = rospy.get_param('~control_rate', 50.0)  # Hz
        
        # Initialize variables
        self.current_state = None  # Will be a vector [q, v] for Aligator
        self.target_state = None
        self.dragon_robot = None
        self.dragon_dynamics = None
        self.mpc_solver = None
        self.mpc_problem = None
        self.mpc_init_attempted = False  # Flag to prevent multiple init attempts
        self.mpc_initialized = False  # Flag to track if MPC is initialized
        
        # MPC state variables
        self.xs = None  # State trajectory
        self.us = None  # Control trajectory
        
        # Joint conversion matrices
        self.joint_states_to_pinocchio_matrix = None
        self.pinocchio_to_joint_states_matrix = None
        self.joint_states_names = None
        self.pinocchio_joint_names = None
        
        # Initialize Dragon robot
        self.init_dragon_robot()
        
        # Initialize joint conversion matrices
        self.init_joint_conversion_matrices()
        
        self.print_conversion_matrices()
        
        self.init_current_state() # Initialize current state vector [q, v] with NaN values
        

        
        # JSK aerial robot interface - publishers
        self.thrust_ctrl_pub = rospy.Publisher('/dragon/four_axes/command', FourAxisCommand, queue_size=1)
        self.gimbal_ctrl_pub = rospy.Publisher('/dragon/gimbal_ctrl', JointState, queue_size=1)
        self.joints_ctrl_pub = rospy.Publisher('/dragon/joints_ctrl', JointState, queue_size=1)
        
        # Subscribers - essential ones
        self.joint_state_sub = rospy.Subscriber('/dragon/joint_states', JointState, self.joint_state_callback)
        self.odom_sub = rospy.Subscriber('/dragon/uav/baselink/odom', Odometry, self.odom_callback)
        self.target_sub = rospy.Subscriber('target_pose', Pose, self.target_pose_callback)
        
        # Timer for control loop
        self.control_timer = rospy.Timer(rospy.Duration(1.0/self.control_rate), self.control_loop)
        
        rospy.loginfo("Dragon MPC Node initialized")
        
    def init_dragon_robot(self):
        """Initialize the Dragon robot model"""
        try:
            if not os.path.exists(self.urdf_path):
                rospy.logerr(f"URDF file not found: {self.urdf_path}")
                return
                
            self.dragon_robot = DragonRobot(
                urdf_path=self.urdf_path,
                mesh_dir=self.mesh_dir,
                locked_joint_names=self.locked_joints
            )
            

            rospy.loginfo("Dragon robot model initialized successfully")
            
        except Exception as e:
            rospy.logerr(f"Failed to initialize Dragon robot: {e}")
            self.dragon_robot = None
            self.dragon_dynamics = None
            
    def init_mpc_solver(self):
        """Initialize the MPC solver"""
        try:
            if not self.is_state_fully_initialized():
                rospy.logwarn("Cannot initialize MPC solver: dynamics not ready or state not fully initialized")
                return
            
            self.dragon_robot.set_config(self.get_q_from_state())
            
            # Initialize MPC dynamics - parameters are loaded from dragon_aligator.py
            self.dragon_dynamics = DragonDynamics(self.dragon_robot)
                
            # MPC horizon from dragon_aligator
            self.mpc_horizon = 20  # Default horizon
            
            # Initial desired state
            xdes = self.current_state.copy()
            # Set specific joint configurations for desired state

            com_des = self.dragon_dynamics.com0.copy() + np.array([0.0, 0.0, 0.2])
            
            # Create MPC stages
            rospy.loginfo("Creating MPC stages...")
            stages = [
                self.dragon_dynamics.createStage([True, True, True, True], xdes, com_des=com_des) 
                for _ in range(self.mpc_horizon)
            ]
            
            # Terminal cost
            cent_mom_ter = aligator.CentroidalMomentumResidual(
                self.dragon_dynamics.space.ndx, self.dragon_dynamics.nu, 
                self.dragon_dynamics.robot.model, np.zeros(6)
            )
            
            term_cost = aligator.CostStack(self.dragon_dynamics.space, self.dragon_dynamics.nu)
            term_cost.addCost(aligator.QuadraticResidualCost(
                self.dragon_dynamics.space, cent_mom_ter, 1000.0 * np.eye(6)
            ))
            
            # Create optimization problem
            self.mpc_problem = aligator.TrajOptProblem(self.current_state, stages, term_cost)
            
            # Solver configuration
            TOL = 1e-3
            mu_init = 1e-8
            max_iters = 1
            verbose = aligator.VerboseLevel.QUIET
            
            self.mpc_solver = aligator.SolverProxDDP(TOL, mu_init, verbose=verbose)
            self.mpc_solver.rollout_type = aligator.ROLLOUT_LINEAR
            self.mpc_solver.max_iters = max_iters
            self.mpc_solver.sa_strategy = aligator.SA_FILTER
            self.mpc_solver.force_initial_condition = True
            self.mpc_solver.filter.beta = 1e-5
            
            # Run initial solve with error handling
            rospy.loginfo("Setting up initial trajectory...")
            try:
                # Create a copy of current state for the initial solve
                self.xs = [self.current_state.copy() for _ in range(self.mpc_horizon + 1)]
                self.us = [self.dragon_dynamics.neutral_input.copy() for _ in range(self.mpc_horizon)]
                
                self.mpc_problem.x0_init = self.current_state.copy()
                self.mpc_solver.setup(self.mpc_problem)
                
                rospy.loginfo(f"Running initial MPC solve at state {self.current_state}...")
                
                # Solve MPC
                self.mpc_solver.run(self.mpc_problem, self.xs, self.us)
                                
                # Update trajectory for next iteration
                self.xs = self.mpc_solver.results.xs.tolist().copy()
                self.us = self.mpc_solver.results.us.tolist().copy()

                rospy.loginfo(f"feedback gains: {self.mpc_solver.results.gains[0][:self.dragon_dynamics.nu, :3]}")

                self.mpc_solver.max_iters = 1
                self.mpc_initialized = True
                
                rospy.loginfo("MPC solver initialized successfully with initial solve")
                # Skip initial solve to avoid segfault - will solve on first control iteration
                    
            except Exception as solve_error:
                rospy.logerr(f"Error during MPC setup: {solve_error}")
                # Reset solver if setup fails
                self.mpc_solver = None
                self.mpc_problem = None
                self.mpc_init_attempted = False
                return
            
        except Exception as e:
            rospy.logerr(f"Failed to initialize MPC solver: {e}")
            self.mpc_solver = None
            self.mpc_problem = None
    
   
    def joint_states_to_pinocchio_order(self, joint_names, joint_values):
        """
        Convert joint values from joint_states order to Pinocchio order using matrix multiplication.
        
        Args:
            joint_names: List of joint names from joint_states topic
            joint_values: List/array of joint values from joint_states topic
            
        Returns:
            np.array: Joint values in Pinocchio order
        """
        # Create input vector, handling cases where joint_names don't match expected order
        input_vector = np.zeros(len(self.joint_states_names))
        
        for i, name in enumerate(joint_names):
            if i < len(joint_values) and name in self.joint_states_names:
                idx = self.joint_states_names.index(name)
                input_vector[idx] = joint_values[i]
        
        # Matrix-vector multiplication for conversion
        return self.joint_states_to_pinocchio_matrix @ input_vector
    
    def pinocchio_to_joint_states_order(self, pinocchio_values):
        """
        Convert joint values from Pinocchio order to joint_states order using matrix multiplication.
        
        Args:
            pinocchio_values: Joint values in Pinocchio order
            
        Returns:
            tuple: (joint_names, joint_values) in joint_states order
        """
        # Ensure input is numpy array
        pinocchio_array = np.array(pinocchio_values)
        
        # Pad or truncate to expected size
        if len(pinocchio_array) < len(self.pinocchio_joint_names):
            padded_array = np.zeros(len(self.pinocchio_joint_names))
            padded_array[:len(pinocchio_array)] = pinocchio_array
            pinocchio_array = padded_array
        elif len(pinocchio_array) > len(self.pinocchio_joint_names):
            pinocchio_array = pinocchio_array[:len(self.pinocchio_joint_names)]
        
        # Matrix-vector multiplication for conversion
        joint_states_values = self.pinocchio_to_joint_states_matrix @ pinocchio_array
        
        return self.joint_states_names.copy(), joint_states_values.tolist()

    def update_pinocchio_configuration(self, joint_names, joint_positions, joint_velocities=None):
        """
        Update the Pinocchio configuration with joint values from joint_states topic.
        Uses fast matrix-based conversion.
        
        Args:
            joint_names: List of joint names from joint_states
            joint_positions: List of joint positions from joint_states
            joint_velocities: List of joint velocities from joint_states (optional)
        """
        if self.current_state is None or self.dragon_robot is None:
            return
        
        # Convert joint values to Pinocchio order using fast matrix multiplication
        pinocchio_positions = self.joint_states_to_pinocchio_order(joint_names, joint_positions)
        
        # Get q and v from current state vector [q, v]
        nq = self.dragon_robot.model.nq
        
        # Update configuration (starting after free-flyer base at index 7)
        start_idx = 7  # After free-flyer base (7 DOF: 3 position + 4 quaternion)
        end_idx = start_idx + len(pinocchio_positions)
        
        if end_idx <= nq:
            self.current_state[start_idx:end_idx] = pinocchio_positions
        
        # Update velocities if provided
        if joint_velocities is not None and len(joint_velocities) == len(joint_positions):
            pinocchio_velocities = self.joint_states_to_pinocchio_order(joint_names, joint_velocities)
            
            # Update velocity (starting after free-flyer base at index 6 for velocity space)
            vel_start_idx = nq + 6  # nq + free-flyer velocity DOF
            vel_end_idx = vel_start_idx + len(pinocchio_velocities)
            
            if vel_end_idx <= len(self.current_state):
                self.current_state[vel_start_idx:vel_end_idx] = pinocchio_velocities
        else:
            # Initialize joint velocities to zero if not provided
            vel_start_idx = nq + 6  # nq + free-flyer velocity DOF
            vel_end_idx = vel_start_idx + len(pinocchio_positions)
            
            if vel_end_idx <= len(self.current_state):
                # Only set to zero if currently NaN
                nan_mask = np.isnan(self.current_state[vel_start_idx:vel_end_idx])
                self.current_state[vel_start_idx:vel_end_idx][nan_mask] = 0.0

    def init_current_state(self):
        """Initialize current state vector [q, v] with NaN values before first data is received"""
        if self.dragon_robot is None:
            return
            
        try:
            # Initialize with NaN values - will be filled by callbacks
            nq = self.dragon_robot.model.nq
            nv = self.dragon_robot.model.nv
            self.current_state = np.full(nq + nv, np.nan)
            
            rospy.loginfo("Current state initialized with NaN values, waiting for callback data to fill it")
            
        except Exception as e:
            rospy.logerr(f"Failed to initialize current state: {e}")

    def joint_state_callback(self, msg):
        """Handle joint state messages with proper joint ordering"""
        if self.dragon_robot is None or self.current_state is None:
            return
            
        # Use the new conversion function to update Pinocchio configuration
        self.update_pinocchio_configuration(msg.name, msg.position, msg.velocity)
        
        # # Initialize MPC solver if state is fully populated (no NaN values)
        # if self.mpc_solver is None and not self.mpc_init_attempted and self.is_state_fully_initialized():
        #     rospy.loginfo("State fully populated, initializing MPC solver")
        #     self.init_mpc_solver()
        #     self.mpc_init_attempted = True

    
    def odom_callback(self, msg):
        """Handle odometry messages - updates both pose and velocity"""
        if self.dragon_robot is None or self.current_state is None:
            return
            
        # Update position and orientation from odometry
        pose = msg.pose.pose
        self.current_state[0] = pose.position.x
        self.current_state[1] = pose.position.y
        self.current_state[2] = pose.position.z
        self.current_state[3] = pose.orientation.x
        self.current_state[4] = pose.orientation.y
        self.current_state[5] = pose.orientation.z
        self.current_state[6] = pose.orientation.w
        
        # Update base velocities from odometry (transform from world to body frame)
        nq = self.dragon_robot.model.nq
        twist = msg.twist.twist
        
        # Get current orientation as rotation matrix using Pinocchio
        quat = np.array([pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w])
        rotation_matrix = pin.Quaternion(quat).toRotationMatrix()
        
        # Transform linear velocities from world frame to body frame
        linear_vel_world = np.array([twist.linear.x, twist.linear.y, twist.linear.z])
        linear_vel_body = rotation_matrix.T @ linear_vel_world  # R^T * v_world = v_body
        
        # Transform angular velocities from world frame to body frame
        angular_vel_world = np.array([twist.angular.x, twist.angular.y, twist.angular.z])
        angular_vel_body = rotation_matrix.T @ angular_vel_world  # R^T * omega_world = omega_body
        
        # Update state with body frame velocities
        self.current_state[nq + 0] = linear_vel_body[0]
        self.current_state[nq + 1] = linear_vel_body[1]
        self.current_state[nq + 2] = linear_vel_body[2]
        
        self.current_state[nq + 3] = angular_vel_body[0]
        self.current_state[nq + 4] = angular_vel_body[1]
        self.current_state[nq + 5] = angular_vel_body[2]
        
        # Initialize MPC solver if state is fully populated (no NaN values)
        if self.mpc_solver is None and not self.mpc_init_attempted and self.is_state_fully_initialized():
            rospy.loginfo("State fully populated, initializing MPC solver")
            self.init_mpc_solver()
            self.mpc_init_attempted = True

    
    def target_pose_callback(self, msg):
        """Handle target pose messages"""
        self.target_state = {
            'pose': msg,
            'time': rospy.Time.now()
        }
    


    def control_loop(self, event):
        """Main control loop with MPC"""
        if self.dragon_robot is None or not self.is_state_fully_initialized() or not self.mpc_initialized:
            return
            
        # Compute MPC control
        control_input = self.compute_mpc_control()
                    
        if control_input is not None:
            # Publish control commands
            self.publish_control_commands(control_input)
        else:
            # Publish default command for 4 motors
            self.publish_default_commands()
            
    def compute_mpc_control(self):
        """Compute MPC control input"""
            
        # Update target if available
        if self.target_state and 'pose' in self.target_state:
            self.update_mpc_target()
        
        # Shift horizon (receding horizon)
        if self.xs is not None and self.us is not None:
            
            self.xs = [self.current_state] * (self.mpc_horizon+1)
            # self.us = self.us[1:] + [self.us[-1]]
            
            # Update problem with current state
            self.mpc_problem.x0_init = self.current_state.copy()
            self.mpc_solver.setup(self.mpc_problem)
            
            # Solve MPC
            self.mpc_solver.run(self.mpc_problem, self.xs, self.us)
            
            # Get control input
            ctrl_input = self.mpc_solver.results.us.tolist()[0]
            
            # Update trajectory for next iteration
            self.xs = [self.current_state] * (self.mpc_horizon+1)
            self.us = self.mpc_solver.results.us.tolist().copy()

            
            return self.convert_control_input(ctrl_input)
            
        return None
        

    def update_mpc_target(self):
        """Update MPC target from target state"""
        if self.target_state is None or 'pose' not in self.target_state:
            return
            
        # Extract target position
        target_pos = np.array([
            self.target_state['pose'].position.x,
            self.target_state['pose'].position.y,
            self.target_state['pose'].position.z
        ])
        
        # Update center of mass target in dynamics
        # This is a simplified approach - in practice you might want to
        # update the cost function or create new stages
        if hasattr(self.dragon_dynamics, 'com0'):
            self.dragon_dynamics.com0[:3] = target_pos

    def convert_control_input(self, ctrl_input):
        """Convert raw MPC control input to structured format for 4 motors - fastest implementation"""
        # Extract thrust forces (first 12 elements for 4 motors with 3D forces)
        thrust_forces = np.array(ctrl_input[:12]).reshape((4, 3))
        
        # Convert thrust forces to local z-components using DragonRobot
        current_q = self.current_state[:self.dragon_robot.model.nq]  # Direct access, no function call
        thrust_z_local = self.dragon_robot.convert_thrust_forces_to_local_z(ctrl_input, q=current_q)
        
        # Directly extract and separate gimbal and joint accelerations (hardcoded indices)
        # Based on pinocchio_joint_names order:
        # ['gimbal1_roll', 'gimbal1_pitch', 'joint1_pitch', 'joint1_yaw',
        #  'gimbal2_roll', 'gimbal2_pitch', 'joint2_pitch', 'joint2_yaw', 
        #  'gimbal3_roll', 'gimbal3_pitch', 'joint3_pitch', 'joint3_yaw',
        #  'gimbal4_roll', 'gimbal4_pitch']
        
        # Gimbal indices: 0,1,4,5,8,9,12,13 (8 gimbal joints)
        # Joint indices: 2,3,6,7,10,11 (6 other joints)
        
        joint_acc = ctrl_input[12:26]  # Extract 14 joint accelerations directly
        
        # Hardcoded gimbal accelerations extraction (indices 0,1,4,5,8,9,12,13)
        gimbal_accelerations = np.array([
            joint_acc[0], joint_acc[1],     # gimbal1_roll, gimbal1_pitch
            joint_acc[4], joint_acc[5],     # gimbal2_roll, gimbal2_pitch  
            joint_acc[8], joint_acc[9],     # gimbal3_roll, gimbal3_pitch
            joint_acc[12], joint_acc[13]    # gimbal4_roll, gimbal4_pitch
        ])
        
        # Hardcoded other joint accelerations extraction (indices 2,3,6,7,10,11)
        other_joint_accelerations = np.array([
            joint_acc[2], joint_acc[3],     # joint1_pitch, joint1_yaw
            joint_acc[6], joint_acc[7],     # joint2_pitch, joint2_yaw
            joint_acc[10], joint_acc[11]    # joint3_pitch, joint3_yaw
        ])
        
        return {
            'thrust_z_local': thrust_z_local,
            'gimbal_accelerations': gimbal_accelerations,  # Direct gimbal accelerations
            'joint_accelerations': other_joint_accelerations,  # Direct joint accelerations
            'raw_input': ctrl_input
        }
            
    def publish_control_commands(self, control_input):
        """Publish control commands using JSK interface for exactly 4 motors - fastest implementation"""
        # Publish FourAxisCommand for high-level control
        flight_msg = FourAxisCommand()
        thrust_z = control_input['thrust_z_local']
        flight_msg.base_thrust = [float(thrust_z[0]), float(thrust_z[1]), 
                                 float(thrust_z[2]), float(thrust_z[3])]
        self.thrust_ctrl_pub.publish(flight_msg)
        
        # Fast joint integration and publishing - no checks, direct computation
        dt = 0.05  # Hardcoded timestep (1/20Hz)
        nq = self.dragon_robot.model.nq
        
        # Current joint states (hardcoded indices - skip base: q[7:21], v[nq+6:nq+20])
        current_joint_pos = self.current_state[7:21]  # 14 joint positions  
        current_joint_vel = self.current_state[nq+6:nq+20]  # 14 joint velocities
        
        # Direct gimbal integration (8 gimbal joints)
        gimbal_acc = control_input['gimbal_accelerations']
        gimbal_vel_new = current_joint_vel[[1,0,5,4,9,8,13,12]] + gimbal_acc * dt  # Reorder to joint_states
        gimbal_pos_new = current_joint_pos[[1,0,5,4,9,8,13,12]] + current_joint_vel[[1,0,5,4,9,8,13,12]] * dt + 0.5 * gimbal_acc * dt**2
        
        # Direct joint integration (6 other joints)  
        joint_acc = control_input['joint_accelerations']
        joint_vel_new = current_joint_vel[[2,3,6,7,10,11]] + joint_acc * dt
        joint_pos_new = current_joint_pos[[2,3,6,7,10,11]] + current_joint_vel[[2,3,6,7,10,11]] * dt + 0.5 * joint_acc * dt**2
        
        # Publish gimbal commands (hardcoded names)
        gimbal_msg = JointState()
        gimbal_msg.header.stamp = rospy.Time.now()
        gimbal_msg.name = ['gimbal1_pitch', 'gimbal1_roll', 'gimbal2_pitch', 'gimbal2_roll',
                          'gimbal3_pitch', 'gimbal3_roll', 'gimbal4_pitch', 'gimbal4_roll']
        gimbal_msg.position = gimbal_pos_new.tolist()
        gimbal_msg.velocity = [0.0] * 8 # gimbal_vel_new.tolist()
        gimbal_msg.effort = [0.0] * 8
        self.gimbal_ctrl_pub.publish(gimbal_msg)
        
        # Publish joint commands (hardcoded names)
        joint_msg = JointState()
        joint_msg.header.stamp = rospy.Time.now()
        joint_msg.name = ['joint1_pitch', 'joint1_yaw', 'joint2_pitch', 'joint2_yaw',
                         'joint3_pitch', 'joint3_yaw']
        joint_msg.position = joint_pos_new.tolist()
        joint_msg.velocity = [0.0] * 6 # joint_vel_new.tolist()
        joint_msg.effort = [0.0] * 6
        self.joints_ctrl_pub.publish(joint_msg)
            
    def publish_default_commands(self):
        """Publish default hover commands for 4-motor system"""
        # Default hover command
        rospy.logerr("Control input is None, publishing default command")
        flight_msg = FourAxisCommand()
        
        # Default to level attitude (roll=0, pitch=0, yaw=0)
        flight_msg.angles = [0.0, 0.0, 0.0]
        
        # Default hover thrust for 4 motors
        flight_msg.base_thrust = [2.45, 2.45, 2.45, 2.45]
        
        self.thrust_ctrl_pub.publish(flight_msg)
    
    def init_joint_conversion_matrices(self):
        """
        Initialize selection matrices for fast joint order conversion.
        These matrices allow conversion using matrix-vector multiplication instead of dictionary lookups.
        """
        # Define the joint orders
        self.joint_states_names = [
            'gimbal1_pitch', 'gimbal1_roll', 'gimbal2_pitch', 'gimbal2_roll',
            'gimbal3_pitch', 'gimbal3_roll', 'gimbal4_pitch', 'gimbal4_roll',
            'joint1_pitch', 'joint1_yaw', 'joint2_pitch', 'joint2_yaw',
            'joint3_pitch', 'joint3_yaw'
        ]
        
        self.pinocchio_joint_names = [
            'gimbal1_roll', 'gimbal1_pitch', 'joint1_pitch', 'joint1_yaw',
            'gimbal2_roll', 'gimbal2_pitch', 'joint2_pitch', 'joint2_yaw',
            'gimbal3_roll', 'gimbal3_pitch', 'joint3_pitch', 'joint3_yaw',
            'gimbal4_roll', 'gimbal4_pitch'
        ]
        
        # Create joint_states to Pinocchio conversion matrix
        n_joints = len(self.joint_states_names)
        self.joint_states_to_pinocchio_matrix = np.zeros((n_joints, n_joints))
        
        for i, pin_joint in enumerate(self.pinocchio_joint_names):
            if pin_joint in self.joint_states_names:
                j = self.joint_states_names.index(pin_joint)
                self.joint_states_to_pinocchio_matrix[i, j] = 1.0
        
        # Create Pinocchio to joint_states conversion matrix (transpose)
        self.pinocchio_to_joint_states_matrix = self.joint_states_to_pinocchio_matrix.T
        
        rospy.loginfo("Joint conversion matrices initialized")
        rospy.logdebug(f"joint_states to Pinocchio matrix shape: {self.joint_states_to_pinocchio_matrix.shape}")
        rospy.logdebug(f"Pinocchio to joint_states matrix shape: {self.pinocchio_to_joint_states_matrix.shape}")

    def get_joint_conversion_matrices(self):
        """
        Get the joint conversion matrices for external use.
        
        Returns:
            tuple: (joint_states_to_pinocchio_matrix, pinocchio_to_joint_states_matrix, 
                   joint_states_names, pinocchio_joint_names)
        """
        return (
            self.joint_states_to_pinocchio_matrix,
            self.pinocchio_to_joint_states_matrix,
            self.joint_states_names,
            self.pinocchio_joint_names
        )
    
    def print_conversion_matrices(self):
        """Print the conversion matrices for debugging purposes."""
        if self.joint_states_to_pinocchio_matrix is not None:
            rospy.loginfo("Joint conversion matrices:")
            rospy.loginfo(f"joint_states names: {self.joint_states_names}")
            rospy.loginfo(f"Pinocchio names: {self.pinocchio_joint_names}")
            rospy.loginfo("joint_states to Pinocchio matrix:")
            rospy.loginfo(f"\n{self.joint_states_to_pinocchio_matrix}")
            rospy.loginfo("Pinocchio to joint_states matrix:")
            rospy.loginfo(f"\n{self.pinocchio_to_joint_states_matrix}")
        else:
            rospy.logwarn("Conversion matrices not initialized")
    
    def is_state_fully_initialized(self):
        """Check if current state is fully initialized (no NaN values)"""
        if self.current_state is None:
            return False
        return not np.any(np.isnan(self.current_state))


    def get_q_from_state(self):
        """Extract configuration q from current state vector [q, v]"""
        nq = self.dragon_robot.model.nq
        return self.current_state[:nq]
    
    def get_v_from_state(self):
        """Extract velocity v from current state vector [q, v]"""
        nq = self.dragon_robot.model.nq
        return self.current_state[nq:]
    
    def set_q_in_state(self, q):
        """Set configuration q in current state vector [q, v]"""
        nq = self.dragon_robot.model.nq
        self.current_state[:nq] = q
    
    def set_v_in_state(self, v):
        """Set velocity v in current state vector [q, v]"""
        nq = self.dragon_robot.model.nq
        self.current_state[nq:] = v




def main():
    try:
        node = DragonMPCNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logerr(f"Error in dragon_mpc_node: {e}")


if __name__ == '__main__':
    main()
