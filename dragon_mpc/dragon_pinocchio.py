from logging import root
import pinocchio as pin
from pinocchio.utils import zero
import numpy as np

try:
    import meshcat
    from pinocchio.visualize import MeshcatVisualizer
except ImportError:
    print("MeshcatVisualizer not available. Install meshcat to use visualization features.")



class DragonRobot:
    def __init__(self, 
                 urdf_path, 
                 mesh_dir,
                 q_init=None,
                 locked_joint_names=[], 
                 load_visual_model=True,
                 servo_joint_names=["gimbal1_roll", "gimbal1_pitch", "gimbal2_roll", "gimbal2_pitch", "gimbal3_roll", "gimbal3_pitch", "gimbal4_roll", "gimbal4_pitch"]):
        # Load full model and data
        # NOTE:
        # - Some URDFs contain empty <visual><geometry></geometry></visual> blocks.
        # - Loading visual geometries then prints repeated parser errors although dynamics model is usable.
        # - For non-visual runs, loading only the kinematic/dynamic model avoids this noise.
        if load_visual_model:
            self.full_model, self.full_collision, self.full_visual = pin.buildModelsFromUrdf(
                urdf_path, mesh_dir, pin.JointModelFreeFlyer()
            )
        else:
            self.full_model = pin.buildModelFromUrdf(urdf_path, pin.JointModelFreeFlyer())
            self.full_collision = pin.GeometryModel()
            self.full_visual = pin.GeometryModel()

        self.full_data = self.full_model.createData()

        if q_init is None:
            self.q_full = pin.neutral(self.full_model)
        else: self.q_full = q_init

        # Immediately build reduced model if joints specified
        if len(locked_joint_names) > 0:
            ids = [self.full_model.getJointId(j) for j in locked_joint_names]
            if load_visual_model and getattr(self.full_visual, "ngeoms", 0) > 0:
                self.model, self.visual = pin.buildReducedModel(
                    self.full_model, self.full_visual, ids, self.q_full
                )
            else:
                self.model = pin.buildReducedModel(self.full_model, ids, self.q_full)
                self.visual = pin.GeometryModel()
            self.data = self.model.createData()
            self.q = pin.neutral(self.model)  # Neutral configuration for the reduced model

        else:
            self.model = self.full_model
            self.visual = self.full_visual
            self.data = self.full_data
            self.q = self.q_full

        # Build selection matrices for servos
        self.servo_joint_names = list(set(servo_joint_names) - set(locked_joint_names))
        n_servo = len(self.servo_joint_names)
        # Position selection matrix
        self.servo_selection_matrix = np.zeros((n_servo, self.model.nq))
        # Velocity selection matrix
        self.servo_velocity_selection_matrix = np.zeros((n_servo, self.model.nv))
        for i, name in enumerate(self.servo_joint_names):
            jid = self.model.getJointId(name)
            idx_q = self.model.joints[jid].idx_q
            idx_v = self.model.joints[jid].idx_v
            self.servo_selection_matrix[i, idx_q] = 1.0
            self.servo_velocity_selection_matrix[i, idx_v] = 1.0

        joint_names = list(set(["joint1_pitch","joint1_yaw", "joint2_pitch", "joint2_yaw", "joint3_pitch", "joint3_yaw"]) - set(locked_joint_names))
        self.joint_selection_matrix = np.zeros((joint_names.__len__(), self.model.nq) )
        self.joint_vel_selection_matrix = np.zeros((joint_names.__len__(), self.model.nv) )
        for i, name in enumerate(joint_names):
            jid = self.model.getJointId(name)
            idx_q = self.model.joints[jid].idx_q
            idx_v = self.model.joints[jid].idx_v
            self.joint_selection_matrix[i, idx_q] = 1.0
            self.joint_vel_selection_matrix[i, idx_v] = 1.0

        # self.thrust_frame_names = ["gimbal1_pitch_module", "gimbal2_pitch_module", "gimbal3_pitch_module", "gimbal4_pitch_module"]
        self.thrust_frame_names = ["thrust1", "thrust2", "thrust3", "thrust4"]
        self.thrust_frame_ids = [self.model.getFrameId(name) for name in self.thrust_frame_names]

        self.thrust_joint_names = ["gimbal1_pitch", "gimbal2_pitch", "gimbal3_pitch", "gimbal4_pitch"] # These are the joints to which the thrust frame is attached
        self.thrust_joint_ids = [self.model.getJointId(name) for name in self.thrust_joint_names]

        # self.thrust_frame_ids = self.thrust_joint_ids  # Use joint IDs for thrust frames

        self.num_joints_servo = len(self.servo_joint_names)  # Number of servo joints
        self.num_joints_torque = len(joint_names)  # Number of joints that can apply torque (excluding thrust joints and floating base)
        self.num_thrust_joints = len(self.thrust_joint_names)  # Number of thrust joints

        self.num_inputs = self.num_joints_servo + self.num_joints_torque + self.num_thrust_joints  # Total number of inputs (servo commands, joint torques, thrust forces)

        pin.computeAllTerms(self.model, self.data, self.q, np.zeros(self.model.nv))  # Precompute all terms for the model

    def set_config(self, q):
        """
        Set the configuration of the robot.
        """
        if q.shape[0] != self.model.nq:
            raise ValueError(f"Configuration vector must have {self.model.nq} elements, got {q.shape[0]}")
        self.q = q.copy()
        pin.computeAllTerms(self.model, self.data, self.q, np.zeros(self.model.nv))
    
    def print_joints(self):
        # Print joint details
        for idx, joint in enumerate(self.model.joints):
            name = self.model.names[idx]
            print(f"Joint {idx}: {name}, type={joint.shortname()}")
            if joint.nq > 0:
                lo = self.model.lowerPositionLimit[joint.idx_q:joint.idx_q+joint.nq]
                hi = self.model.upperPositionLimit[joint.idx_q:joint.idx_q+joint.nq]
                print(f"  limits: [{lo}, {hi}]")

    def compute_thrust_jacobian(self, q, frame_names=["thrust1", "thrust2", "thrust3", "thrust4"], rframe=pin.ReferenceFrame.LOCAL):
        """
        Compute the thrust Jacobian in the local thrust frames of the robot.

        """
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        pin.computeJointJacobians(self.model, self.data, q)

        thrust_jacobian = np.zeros((frame_names.__len__(), self.model.nv))
        for i, frame_name in enumerate(frame_names):
            fid = self.model.getFrameId(frame_name)
            thrust_jacobian[i, :] = pin.getFrameJacobian(self.model, self.data, fid, rframe)[2, :]  # Get Z translational part of the Jacobian

        return thrust_jacobian.T
    
    def compute_thrust_jacobian_joint_local(self, q, frame_names=["gimbal1_pitch", "gimbal2_pitch", "gimbal3_pitch", "gimbal4_pitch"]):
        """
        Compute the thrust Jacobian in the local gimbal joint frames.
        This is needed for computing the derivative of such jacobians with pinocchio.
        """
        pin.computeJointJacobians(self.model, self.data, q)

        thrust_jacobian = np.zeros((frame_names.__len__(), self.model.nv))
        for i, frame_name in enumerate(frame_names):
            jid = self.model.getJointId(frame_name)
            thrust_jacobian[i, :] = pin.getJointJacobian(self.model, self.data, jid, pin.ReferenceFrame.LOCAL)[2, :]  # Get Z translational part of the Jacobian

        return thrust_jacobian.T
    
    

    def compute_allocation_matrix(self, q):
        """
        Compute the allocation matrix for the thrust forces.
        This is a matrix that maps thrust forces to body wrench.
        """
        thrust_jacobian = self.compute_thrust_jacobian(q)
        allocation_matrix = thrust_jacobian[:6, :]  # Take only the first 6 rows (body wrench)
        return allocation_matrix



    def compute_forward_dynamics(self, q, v, joint_torques, servo_pos_command, thrust_forces, dt=None):
        # Build torque vector
        tau = np.zeros(self.model.nv)

        # Alternative way to compute thrust forces, to be added to the torque vector
        # thrust_jacobian = robot.compute_thrust_jacobian_joint_local(robot.q)
        # f_ext = thrust_jacobian @ thrust_forces

        f_ext = self.thrust_to_forces(thrust_forces)  # Convert thrust forces to forces in the local thrust frames
        # servo commands
        tau += self.servo_control(q, v, servo_pos_command)  # Proportional control for servos
        # torques coming from the joints
        tau += self.joint_vel_selection_matrix.T @ joint_torques  # Add joint torques

        # Compute acceleration
        a = pin.aba(self.model, self.data, q, v, tau, f_ext)
        if dt is not None:
            # Symplectic Euler
            v_next = v + dt * a
            q_next = pin.integrate(self.model, q, v_next * dt)
            return q_next, v_next, a
        return a
    
    def compute_forward_dynamics_derivative(self, q, v, joint_torques, servo_pos_command, thrust_forces):
        """
        Compute the forward dynamics derivative using the ABA method.
        This is used for computing the Jacobian of the forward dynamics.
        """
        # Build torque vector
        tau = np.zeros(self.model.nv)
        tau += self.servo_control(q, v, servo_pos_command)  # Proportional control for servos
        tau += self.joint_vel_selection_matrix.T @ joint_torques  # Add joint torques

        f_ext = self.thrust_to_forces(thrust_forces)  # Convert thrust forces to forces in the local thrust frames

        pin.computeABADerivatives(self.model, self.data, q, v, tau, f_ext)

        da_dq = self.data.ddq_dq  # Derivative of acceleration w.r.t. position
        da_dv = self.data.ddq_dv  # Derivative of acceleration w.r.t. velocity
        da_dtau = self.data.Minv  # Derivative of

        Jx = np.zeros((self.model.nq + self.model.nv, self.model.nq + self.model.nv))

    def servo_control(self, q, v, servo_pos_command):
        """
        Compute the servo control torques based on the current position and velocity.
        This is used to control the servos to reach the desired position.
        """
        servo_pos = self.servo_selection_matrix @ q
        servo_vel = self.servo_velocity_selection_matrix @ v
        tau_servo = self.servo_velocity_selection_matrix.T @ ( 10.0 * (servo_pos_command - servo_pos) + 5.0 * ((-1) * servo_vel) )
        return tau_servo

    


    def extract_thrust_z_components(self, thrust_forces_3d, q=None):
        """
        Extract the z-component of 3D thrust forces in the local thrust frame.
        
        Args:
            thrust_forces_3d: 3D thrust forces array of shape (4, 3) or (12,) 
                              representing [fx, fy, fz] for each thruster
            q: Current configuration (optional, uses self.q if None)
            
        Returns:
            thrust_z: Z-components of thrust forces in local frame (4,)
        """
        if q is None:
            q = self.q
            
        # Reshape input if it's a flat array
        if thrust_forces_3d.shape == (12,):
            thrust_forces_3d = thrust_forces_3d.reshape((4, 3))
        
        # Update kinematics
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        
        thrust_z = np.zeros(4)
        
        for i, frame_id in enumerate(self.thrust_frame_ids):
            # Get frame placement
            frame_placement = self.data.oMf[frame_id]
            
            # Get rotation matrix from world to local frame
            R_world_to_local = frame_placement.rotation.T
            
            # Transform force from world to local frame and extract z-component
            thrust_z[i] = (R_world_to_local @ thrust_forces_3d[i])[2]
        
        return thrust_z
    
    def convert_world_thrust_to_local(self, thrust_forces_world, q=None):
        """
        Convert thrust forces from world frame to local thrust frames.
        
        Args:
            thrust_forces_world: Thrust forces in world frame, shape (4, 3) or (12,)
                                representing [fx, fy, fz] for each thruster
            q: Current configuration (optional, uses self.q if None)
            
        Returns:
            thrust_forces_local: Thrust forces in local frames, shape (4, 3)
        """
        if q is None:
            q = self.q
            
        # Reshape input if it's a flat array
        if thrust_forces_world.shape == (12,):
            thrust_forces_world = thrust_forces_world.reshape((4, 3))
        
        # Update kinematics
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        
        thrust_forces_local = np.zeros((4, 3))
        
        for i, frame_id in enumerate(self.thrust_frame_ids):
            # Get frame placement
            frame_placement = self.data.oMf[frame_id]
            
            # Get rotation matrix from world to local frame
            R_world_to_local = frame_placement.rotation.T
            
            # Transform force from world to local frame
            thrust_forces_local[i] = R_world_to_local @ thrust_forces_world[i]

        return thrust_forces_local


    def get_com_position(self, q=None):
        """
        Compute the center of mass position for a given configuration or trajectory.
        
        Args:
            q: Configuration vector/matrix (optional, uses self.q if None)
               - If 1D array: single configuration, shape (nq,)
               - If 2D array: trajectory of configurations, shape (n_steps, nq)
            
        Returns:
            com_pos: Center of mass position(s)
                    - If q is 1D: returns [x, y, z] 
                    - If q is 2D: returns array shape (n_steps, 3)
        """
        if q is None:
            q = self.q
            
        q = np.asarray(q)
        
        # Handle single configuration case
        if q.ndim == 1:
            # Update kinematics
            pin.forwardKinematics(self.model, self.data, q)
            # Compute center of mass
            com_pos = pin.centerOfMass(self.model, self.data, q)
            return com_pos
            
        # Handle trajectory case
        elif q.ndim == 2:
            n_steps = q.shape[0]
            com_trajectory = np.zeros((n_steps, 3))
            
            for i in range(n_steps):
                # Update kinematics
                pin.forwardKinematics(self.model, self.data, q[i])
                # Compute center of mass
                com_trajectory[i] = pin.centerOfMass(self.model, self.data, q[i])
                
            return com_trajectory
        else:
            raise ValueError(f"Invalid input shape: q should be 1D or 2D array, got shape {q.shape}")
    
    # Keep backward compatibility alias

    
    def convert_thrust_forces_to_local_z(self, ctrl_input, q=None):
        """
        Convert MPC control input thrust forces to local z-components.
        
        Args:
            ctrl_input: Control input array where first 12 elements are thrust forces
            
        Returns:
            thrust_z: Z-components in local thrust frames (4,)
        """
        # Extract thrust forces (first 12 elements, reshape to 4x3)
        thrust_forces_3d = np.array(ctrl_input[:12]).reshape((4, 3))
        
        # Extract z-components in local frames
        return self.extract_thrust_z_components(thrust_forces_3d, q)

    def thrust_to_forces(self, thrust_forces):
        """
        Convert thrust forces to forces in the local thrust frames.
        This is used to apply the thrust forces to the robot.
        """
        f_ext = [pin.Force.Zero() for j in range(self.model.njoints)]
        for i, name in enumerate(self.thrust_joint_names):
            jid = self.model.getJointId(name)
            f_ext[jid].linear = np.array([0, 0, thrust_forces[i]])

        return f_ext

    def visualize(self, q=None, open_browser=True, zmq_url='tcp://127.0.0.1:6000'):
        if not hasattr(self, 'viz'):
            self.viz = MeshcatVisualizer(self.model, self.full_collision, self.visual)
            self.mc_vis = meshcat.Visualizer(zmq_url=zmq_url)
            self.viz.initViewer(self.mc_vis, open=open_browser, loadModel=True)
            self.viz.loadViewerModel()
            print("Visualization URL:", self.mc_vis.url())
        q_loc = q if q is not None else self.q
        self.viz.display(q_loc)
        

    




if __name__ == '__main__':
    urdf_path = "/home/tom/Work/Progetti/Dragon/catkin_ws/src/dragon_mpc/dragon_mpc/model/robot.urdf"
    mesh_dir = "/home/tom/Work/Progetti/Dragon/catkin_ws/src/dragon_mpc/dragon_mpc/model"
    
    robot = DragonRobot(urdf_path, mesh_dir)

    q = robot.q.copy()
    q[0:3] = np.array([0, 0, 0.5])  # Set position to (0, 0, 1)
    # q[9] = 0.5  # Set joint1_pitch to 0.5
    # q[12] = -0.5  # Set joint2_pitch to 0.5
    # q[7:17] = np.random.uniform(-1, 1, size=10)  # Randomize some other joint angles
    
    robot.visualize(q)

    print(robot.compute_forward_dynamics(q, np.zeros(robot.model.nv), np.zeros(robot.num_joints_torque), servo_pos_command=np.zeros(robot.num_joints_servo), thrust_forces=(9.81 * robot.data.mass[0] / 4 * np.ones(4)), dt=0.1))

    robot.compute_forward_dynamics_derivative(q, np.zeros(robot.model.nv), np.zeros(robot.num_joints_torque), servo_pos_command=np.zeros(robot.num_joints_servo), thrust_forces=(9.81 * robot.data.mass[0] / 4 * np.ones(4)))

    print("Thrust Jacobian:", robot.compute_thrust_jacobian(q))

    robot.print_joints()

    v = np.zeros(robot.model.nv)
    joint_torques = {'joint1_pitch':1.0}
    ext_forces = {'rotor1':np.array([0,0,-1,0,0,0])}
    # q, v, a = robot.compute_forward_dynamics(q, v, joint_torques, ext_forces, dt=0.01)
    # print("New state and acceleration:", q, v, a)
