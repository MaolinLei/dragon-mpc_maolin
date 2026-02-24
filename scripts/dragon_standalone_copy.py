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

# Optional: custom ADMM SOCP solver (same interface used in SE3 scripts)
if '/home/mlei/scop_solver' not in sys.path:
    sys.path.insert(0, '/home/mlei/scop_solver')
try:
    from socp import admm_socp as _admm_socp
    HAS_CUSTOM_SOCP = True
except Exception:
    _admm_socp = None
    HAS_CUSTOM_SOCP = False

VISUALIZE = False  # Legacy switch; config.enable_visualization controls actual viewer use.

class MPCConfig:
    """Configuration class for MPC parameters"""
    def __init__(self):
        self.mpc_horizon = 80
        self.dt = 0.01
        # Simulation total time
        self.total_time = 20.0  # seconds
        self.nsim = max(1, int(np.round(self.total_time / self.dt)))
        # Reference horizon padding:
        # 0 means reference reaches goal at the last simulation step.
        self.reference_padding_steps = 0
        self.max_iters = 120
        self.initial_max_iters = 120
        self.tolerance = 1e-3
        self.mu_init = 1e-6
        # DDP robustness
        self.enable_ddp_retry = True
        self.ddp_retry_max_iters = 80
        self.ddp_retry_uses_neutral_guess = True
        self.enable_ddp_iter_trajectory_plot = True
        self.ddp_iter_trajectory_plot_only_global = True
        self.ddp_iter_plot_stride = 1
        self.ddp_iter_plot_max_curves = 40
        self.ddp_iter_receding_log_every = 20
        self.max_state_vel_abs = 30.0
        self.max_state_abs = 1e4
        # Joint/base velocity limits (state-level hard clipping)
        self.enable_joint_velocity_limits = True
        self.use_urdf_joint_velocity_limits = True
        self.joint_velocity_limit_scale = 1.0
        self.max_base_linear_vel = 4.0
        self.max_base_angular_vel = 6.0
        self.max_gimbal_joint_vel = 5.0
        self.max_link_joint_vel = 3.0
        # Head-level SE3 planning (global layer): collision-aware frame reference
        self.enable_head_se3_planner = True
        self.head_se3_clearance_extra = 0.03
        self.head_se3_activation_scale = 1.5
        self.head_se3_repulsion_gain = 0.06
        self.head_se3_smooth_weight = 0.20
        self.head_se3_iters = 8
        self.head_se3_max_step = 0.03
        # Control weights (split gimbals vs link joints)
        self.w_u_thrust = 1e-4
        self.w_u_gimbal = 1.5e-1
        self.w_u_link = 3e-2
        # CoM planning options
        self.com_offset = np.array([0.0, 0.0, 0.2])
        self.com_stage_weight = 30.0
        self.com_terminal_weight = 600.0
        self.cent_mom_weight_scale = 2.0
        # Target frame tracking (DDP upper layer): global planning target
        self.target_frame_name = "gimbal4_roll_module"
        self.target_frame_offset = np.array([0.18, 0.00, 0.10])  # world offset from initial frame pose
        self.target_frame_stage_weight = 40.0
        self.target_frame_terminal_weight = 1200.0
        # CoG stability anchor (relative CoG wrt gimbal1 while tracking gimbal4)
        self.enable_com_relative_anchor = True
        self.com_anchor_frame_name = "gimbal1_roll_module"
        self.com_anchor_blend = 0.25
        self.com_anchor_rel_offset_target = np.array([0.0, 0.0, 0.02])
        # Joint global goals (also used to induce whole-body motion planning)
        self.enable_joint_goal_reference = True
        self.joint_goal_values = {
            "gimbal1_roll": -0.05,
            "gimbal1_pitch": 0.08,
            "gimbal2_roll": -0.03,
            "gimbal2_pitch": 0.06,
            "gimbal3_roll": 0.03,
            "gimbal3_pitch": 0.06,
            "gimbal4_roll": 0.08,
            "gimbal4_pitch": 0.05,
            "joint1_pitch": 1.52,
            "joint1_yaw": 0.03,
            "joint2_pitch": 1.55,
            "joint2_yaw": -0.03,
            "joint3_pitch": 1.57,
            "joint3_yaw": 0.03,
        }
        # Target frame attitude tracking (RPY offset from start orientation, deg)
        self.target_frame_rpy_offset_deg = np.array([0.0, 0.0, 0.0])
        self.target_frame_orientation_stage_weight = 30.0
        self.target_frame_orientation_terminal_weight = 800.0
        # Soft obstacle avoidance around tracked frame (DDP upper layer)
        self.enable_obstacle_avoidance = True
        self.obstacles = [
            {"center": [0.10, 0.00, 0.50], "radius": 0.10, "safety_margin": 0.03},
            {"center": [0.15, 0.00, 1.00], "radius": 0.10, "safety_margin": 0.03},
        ]
        self.collision_cost_weight = 2000.0
        # Whole-body collision (4 straight links represented as line segments)
        self.enable_whole_body_collision = True
        self.whole_body_collision_weight = 1500.0
        self.whole_body_link_radius = 0.03
        self.whole_body_link_margin = 0.01
        # Whole-body segment source:
        # - True: auto-build segments from URDF frame tree (recommended for dragon model changes)
        # - False: use manually specified segment list below
        self.whole_body_segments_from_urdf = True
        self.whole_body_urdf_min_segment_length = 0.02
        self.whole_body_urdf_max_segments = 80
        self.whole_body_urdf_exclude_frames = {"universe", "root_joint"}
        self.whole_body_urdf_verbose = True
        # Simplified whole-body collision model: 4 spheres on 4 rods.
        # Implemented as zero-length segments (start=end=frame), solved with same residual.
        self.whole_body_use_rod_spheres = True
        self.whole_body_rod_sphere_frames = [
            "gimbal1_roll_module",
            "gimbal2_roll_module",
            "gimbal3_roll_module",
            "gimbal4_roll_module",
        ]
        self.whole_body_rod_sphere_radius = 0.08
        self.whole_body_rod_sphere_margin = 0.02
        self.whole_body_segments = [
            {"start_frame": "fc_link", "end_frame": "gimbal1_roll_module"},
            {"start_frame": "fc_link", "end_frame": "gimbal2_roll_module"},
            {"start_frame": "fc_link", "end_frame": "gimbal3_roll_module"},
            {"start_frame": "fc_link", "end_frame": "gimbal4_roll_module"},
        ]
        self.whole_body_plot_stride = 12
        # Control pipeline:
        # - "two_stage_global_ddp_socp": solve one global DDP trajectory first, then run local SOCP tracking
        # - "receding_ddp_socp": solve DDP at every MPC step (old behavior)
        self.control_pipeline = "two_stage_global_ddp_socp"
        # Keep global DDP tractable; reference is time-resampled to nsim.
        self.global_ddp_horizon = 400
        self.global_ref_resample_to_nsim = True
        # Two-stage outer feedback loop:
        # global DDP -> local rollout -> local X/U warm-start next global DDP
        self.two_stage_feedback_iters = 2
        self.two_stage_warmstart_from_local = True
        self.two_stage_warmstart_use_socp_control = True
        # 外部 SE3 全局轨迹（两 pose）作为 Layer-1 参考
        # True: 调用 scripts/se3_global_ddp_planner.py 的核心函数生成 X_ref
        # False: 使用本脚本内置的最小 jerk / 碰撞推开参考
        self.use_external_se3_global_ref = False
        self.external_se3_global_ref_max_iters = 220
        self.external_se3_mass = 4.0
        # Waypoint global reference (from se3_planning_and_tracking_verygood.py style)
        self.use_waypoint_reference = True
        self.waypoint_num = 2
        # False: waypoint position template is interpreted relative to frame_start.
        # True : waypoint position template is interpreted in world frame.
        self.waypoint_positions_world = False
        self.waypoint_position_offset = np.zeros(3)
        self.waypoint_max_desired_pitch_deg = 18.0
        self.waypoint_pitch_schedule_gain_deg = 80.0
        self.waypoint_force_last_upright = True
        # Receding-horizon reference update
        self.shift_warm_start = True
        # Global reference tracking feedback (used in two-stage mode before SOCP filtering)
        self.enable_ref_feedback = True
        self.ref_preview_steps = 4
        self.ref_use_ddp_pose_targets = True
        self.ref_ff_blend = 1.0
        self.ref_kp_com = 1.2
        self.ref_kd_com = 1.0
        self.ref_kp_frame = 1.0
        self.ref_force_delta_max = 6.0  # [N], clamp on total force correction
        self.ref_kp_att = 4.0
        self.ref_kd_att = 1.5
        self.ref_tau_delta_max = 2.0  # [N*m], clamp on attitude correction torque
        self.ref_use_joint_ff = True
        self.ref_joint_kp = 4.0
        self.ref_joint_kd = 1.2
        self.ref_gimbal_center_kp = 10.0
        self.ref_gimbal_center_kd = 3.0
        self.ref_joint_scale_min = 0.2
        self.ref_authority_guard_margin = 4.0
        # Lower-layer joint input semantics: velocity command converted to acceleration
        self.lower_joint_input_mode = "velocity"  # "velocity" or "acceleration"
        self.lower_joint_vel_gain = 4.0
        self.lower_joint_pos_gain = 1.2
        self.lower_joint_ff_blend = 0.4
        # Command smoothness knobs (for smoother motion)
        self.enable_nominal_force_smoothing = True
        self.nominal_force_alpha = 0.25
        self.nominal_force_rate_limit = 1.2  # [N] per step per force component
        self.enable_joint_cmd_smoothing = True
        self.joint_cmd_alpha = 0.35
        self.joint_cmd_rate_limit = 2.5  # [rad/s^2] per step per joint-acc command
        self.enable_force_cmd_smoothing_after_socp = True
        self.force_cmd_alpha = 0.22
        self.force_cmd_rate_limit = 0.9  # [N] per step per force component
        # Stability diagnostics (for reporting)
        self.com_max_speed = 1.5
        self.com_max_acc = 4.0
        # Plant rollout
        self.use_integrator_rollout = True
        # Low-level SOCP stability filter (forces only)
        self.enable_low_level_socp = True
        self.socp_rho = 8.0
        self.socp_max_iter = 500
        self.socp_tol = 8e-4
        self.socp_w_track = 12.0
        self.socp_w_smooth = 0.12
        self.socp_w_balance = 1.0
        self.socp_tilt_max_deg = 35.0
        self.socp_fz_min = 5.0
        self.socp_fz_max = 36.0
        # Near-obstacle hard constraints in SOCP (linearized one-step push constraints).
        self.enable_socp_hard_collision = True
        self.socp_collision_activation_scale = 1.4
        self.socp_collision_margin = 0.01
        self.socp_collision_lookahead_dt = 0.03
        self.socp_collision_push_gain = 1.0
        self.socp_collision_max_constraints = 12
        self.socp_collision_feas_margin = 1e-3
        self.min_total_lift_margin = 2.0   # [N], enforce total upward force >= m*g + margin
        self.com_min_height = 0.05         # [m], CoM height hard floor
        self.com_height_guard = 0.03       # [m], pre-trigger for emergency fallback
        self.com_low_alt_guard_extra = 0.08
        self.com_low_alt_upward_acc_min = 0.2  # [m/s^2] extra upward accel demand at low altitude
        self.com_height_lookahead_mult = 2.0
        self.enable_emergency_fallback = True
        self.emergency_kp_z = 8.0
        self.emergency_kd_z = 4.0
        self.emergency_gimbal_kp = 10.0
        self.emergency_gimbal_kd = 4.0
        self.emergency_joint_acc_max = 20.0
        # Joint acceleration saturation (controllability/robustness)
        self.max_gimbal_joint_acc = 20.0
        self.max_link_joint_acc = 30.0
        # Controllability diagnostics / optional guard
        self.enable_control_authority_guard = False
        self.control_authority_sigma_min = 1e-3
        self.control_authority_cond_max = 1e6
        # External force port at each gimbal end (same ordering as thrust1..thrust4).
        self.enable_gimbal_force_port = False
        self.gimbal_force_port_frame = "world"  # "world" or "local"
        self.gimbal_force_constant = np.zeros((4, 3))
        self.gimbal_force_sine_amp = np.zeros((4, 3))
        self.gimbal_force_sine_freq_hz = 1.0
        self.print_control_layout = True
        self.print_socp_admm_every = 10
        self.print_joint_state = True
        self.print_joint_state_every = 100
        self.print_joint_state_include_velocity = True
        self.print_joint_state_max_joints = 14
        # Pinocchio visualizer (URDF playback)
        self.enable_visualization = True
        self.visualization_backend = "auto"  # auto | meshcat | gepetto
        self.visualization_open_viewer = True
        self.visualization_zmq_url = "tcp://127.0.0.1:6000"
        self.visualize_online = False
        self.visualize_online_stride = 5
        self.visualize_playback = True
        self.visualization_playback_stride = 3
        self.visualization_realtime = True
        self.plot_joint_q_tracking = True
        self.plot_com_anchor_relative = True
        self.plot_socp_projection_diagnostics = True
        # URDF TF visualization (frame transform trajectories)
        self.enable_tf_plots = True
        self.tf_frames_to_plot = [
            "fc_link",
            "gimbal1_roll_module",
            "gimbal2_roll_module",
            "gimbal3_roll_module",
            "gimbal4_roll_module",
            "thrust1",
            "thrust2",
            "thrust3",
            "thrust4",
        ]
        self.tf_max_frames = 8
        self.tf_axis_scale = 0.06
        self.tf_snapshot_count = 7
    
    @classmethod
    def load_defaults(cls):
        """Load default configuration"""
        return cls()


def minimum_jerk_profile(s):
    s = np.clip(s, 0.0, 1.0)
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def build_com_reference(com_start, com_goal, n_points):
    if n_points < 2:
        return np.vstack([com_start.copy(), com_goal.copy()])
    s = np.linspace(0.0, 1.0, n_points)
    alpha = minimum_jerk_profile(s)[:, None]
    return (1.0 - alpha) * com_start[None, :] + alpha * com_goal[None, :]


def build_joint_position_reference(robot, q_start, joint_goal_values, n_points):
    """
    Build whole-body joint-position reference trajectory from URDF joint names.
    Free-flyer part is kept from q_start.
    """
    q0 = np.asarray(q_start, dtype=float).copy()
    q_goal = q0.copy()
    goal_map = joint_goal_values if isinstance(joint_goal_values, dict) else {}
    for jname, qdes in goal_map.items():
        try:
            jid = int(robot.model.getJointId(str(jname)))
            if jid <= 0:
                continue
            idx_q = int(robot.model.joints[jid].idx_q)
            nq_j = int(robot.model.joints[jid].nq)
            if nq_j != 1 or idx_q < 0 or (idx_q + 1) > robot.model.nq:
                continue
            q_goal[idx_q] = float(qdes)
        except Exception:
            continue

    if n_points < 2:
        return np.vstack([q0, q_goal])
    s = np.linspace(0.0, 1.0, n_points)
    alpha = minimum_jerk_profile(s)[:, None]
    q_ref = (1.0 - alpha) * q0[None, :] + alpha * q_goal[None, :]

    # Keep base quaternion normalized for every reference point.
    for k in range(len(q_ref)):
        qquat = q_ref[k, 3:7]
        qn = np.linalg.norm(qquat)
        if qn < 1e-9:
            q_ref[k, 3:7] = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            q_ref[k, 3:7] = qquat / qn
    return q_ref


def build_anchor_relative_com_reference(
    robot,
    q_ref_traj,
    anchor_frame_name,
    rel_offset_target=np.zeros(3),
):
    """
    Build CoM reference from anchor-frame trajectory:
      com_ref[k] = p_anchor[k] + rel_ref[k]
    where rel_ref moves from initial (CoM-anchor) to target offset.
    """
    q_ref_arr = np.asarray(q_ref_traj, dtype=float)
    n_points = q_ref_arr.shape[0]
    if n_points < 1:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))

    anchor_ref = np.zeros((n_points, 3))
    com_raw = np.zeros((n_points, 3))
    for k in range(n_points):
        qk = q_ref_arr[k]
        anchor_ref[k] = get_frame_world_position(robot, qk, anchor_frame_name)
        com_raw[k] = compute_com_world(robot, qk)

    rel0 = com_raw[0] - anchor_ref[0]
    rel_goal = rel0 + np.asarray(rel_offset_target, dtype=float).reshape(3)
    rel_ref = build_com_reference(rel0, rel_goal, n_points)
    com_ref = anchor_ref + rel_ref
    return anchor_ref, com_ref, rel_ref


def get_frame_world_position(robot, q, frame_name):
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    fid = robot.model.getFrameId(frame_name)
    return robot.data.oMf[fid].translation.copy()


def get_frame_world_pose(robot, q, frame_name):
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    fid = robot.model.getFrameId(frame_name)
    pose = robot.data.oMf[fid]
    return pose.translation.copy(), pose.rotation.copy()


def build_frame_reference(frame_start, frame_goal, n_points):
    if n_points < 2:
        return np.vstack([frame_start.copy(), frame_goal.copy()])
    s = np.linspace(0.0, 1.0, n_points)
    alpha = minimum_jerk_profile(s)[:, None]
    return (1.0 - alpha) * frame_start[None, :] + alpha * frame_goal[None, :]


def build_waypoints_like_se3_planning(
    num_waypoints,
    frame_start,
    positions_world=True,
    position_offset=np.zeros(3),
    max_desired_pitch_deg=18.0,
    pitch_schedule_gain_deg=80.0,
    force_last_upright=True,
):
    """
    Build waypoint list using the same shape/orientation schedule used in
    se3_planning_and_tracking_verygood.py.
    """
    n_wp = max(1, int(num_waypoints))
    offset = np.asarray(position_offset, dtype=float).reshape(3)
    frame_start = np.asarray(frame_start, dtype=float).reshape(3)
    desired_points = []

    for i in range(n_wp):
        s = (i + 1) / n_wp
        pos = np.array(
            [
                0.5 * s,
                0.6 * np.sin(2.0 * np.pi * s),
                0.4 + 0.5 * s + 0.1 * np.sin(np.pi * s),
            ],
            dtype=float,
        )
        if not bool(positions_world):
            pos = frame_start + pos
        pos = pos + offset

        if bool(force_last_upright) and i == (n_wp - 1):
            rotation = np.eye(3)
        elif i < (n_wp // 2):
            rotation = np.eye(3)
        else:
            raw_pitch = np.deg2rad(float(pitch_schedule_gain_deg) * (s - 0.5))
            pitch = np.clip(
                raw_pitch,
                -np.deg2rad(float(max_desired_pitch_deg)),
                np.deg2rad(float(max_desired_pitch_deg)),
            )
            rotation = pin.AngleAxis(float(pitch), np.array([0.0, 1.0, 0.0])).toRotationMatrix()

        desired_points.append(
            {
                "position": pos.copy(),
                "rotation": rotation.copy(),
            }
        )
    return desired_points


def build_xdes_rdes_from_waypoints(desired_points):
    """
    Convert waypoint dict list to SE3 state targets:
      xdes_list: list of [p(3), q(4), v(3), w(3)] (13D, v/w zeros)
      Rdes_list: list of 3x3 desired rotations
    """
    xdes_list = []
    Rdes_list = []
    for pt in desired_points:
        xd = np.zeros(13, dtype=float)
        xd[0:3] = np.asarray(pt["position"], dtype=float).reshape(3)
        q = pin.Quaternion(np.asarray(pt["rotation"], dtype=float).reshape(3, 3))
        xd[3:7] = np.array([q.x, q.y, q.z, q.w], dtype=float)
        xdes_list.append(xd)
        Rdes_list.append(np.asarray(pt["rotation"], dtype=float).reshape(3, 3).copy())
    return xdes_list, Rdes_list


def build_piecewise_frame_reference_from_waypoints(
    frame_start,
    frame_start_rot,
    desired_points,
    n_points,
    dt,
):
    """
    Piecewise minimum-jerk reference from start pose through waypoints.
    Returns:
      frame_pos_ref, frame_rot_ref, meta
    """
    n_points = max(2, int(n_points))
    points = [np.asarray(frame_start, dtype=float).reshape(3).copy()]
    rots = [np.asarray(frame_start_rot, dtype=float).reshape(3, 3).copy()]
    for pt in desired_points:
        points.append(np.asarray(pt["position"], dtype=float).reshape(3).copy())
        rots.append(np.asarray(pt["rotation"], dtype=float).reshape(3, 3).copy())

    n_segments = len(points) - 1
    if n_segments <= 0:
        out_p = np.repeat(points[0][None, :], n_points, axis=0)
        out_R = np.repeat(rots[0][None, :, :], n_points, axis=0)
        return out_p, out_R, {
            "n_segments": 0,
            "steps_per_segment": [],
            "waypoint_stage_indices": [],
            "desired_arrival_times": [],
            "actual_arrival_times": [],
        }

    total_steps = n_points - 1
    base_steps = total_steps // n_segments
    rem_steps = total_steps % n_segments
    steps_per_segment = [
        int(base_steps + (1 if i < rem_steps else 0)) for i in range(n_segments)
    ]
    if any(s <= 0 for s in steps_per_segment):
        steps_per_segment = [1 for _ in range(n_segments)]
        steps_per_segment[-1] += int(total_steps - n_segments)

    waypoint_stage_indices = []
    stage_acc = 0
    for ns in steps_per_segment:
        stage_acc += int(ns)
        waypoint_stage_indices.append(stage_acc - 1)

    desired_arrival_times = [
        float((i + 1) * (total_steps * float(dt) / max(n_segments, 1)))
        for i in range(n_segments)
    ]
    actual_arrival_times = []
    t_now = 0.0
    for ns in steps_per_segment:
        t_now += float(ns) * float(dt)
        actual_arrival_times.append(float(t_now))

    p_chunks = []
    R_chunks = []
    for i_seg in range(n_segments):
        p0 = points[i_seg]
        p1 = points[i_seg + 1]
        R0 = rots[i_seg]
        R1 = rots[i_seg + 1]
        n_seg = max(1, int(steps_per_segment[i_seg]))
        s = np.linspace(0.0, 1.0, n_seg + 1)
        alpha = minimum_jerk_profile(s)

        p_seg = (1.0 - alpha)[:, None] * p0[None, :] + alpha[:, None] * p1[None, :]
        R_seg = build_frame_rotation_reference(R0, R1, n_seg + 1)

        if i_seg > 0:
            p_seg = p_seg[1:, :]
            R_seg = R_seg[1:, :, :]
        p_chunks.append(p_seg)
        R_chunks.append(R_seg)

    frame_pos_ref = np.vstack(p_chunks)
    frame_rot_ref = np.vstack(R_chunks)
    if frame_pos_ref.shape[0] != n_points:
        frame_pos_ref = resample_rows_linear(frame_pos_ref, n_points)
    if frame_rot_ref.shape[0] != n_points:
        # Rotation uses nearest-neighbor index resampling to keep valid SO(3) matrices.
        idx = np.linspace(0.0, float(frame_rot_ref.shape[0] - 1), n_points)
        idx = np.clip(np.round(idx).astype(int), 0, frame_rot_ref.shape[0] - 1)
        frame_rot_ref = frame_rot_ref[idx]

    meta = {
        "n_segments": int(n_segments),
        "steps_per_segment": steps_per_segment,
        "waypoint_stage_indices": waypoint_stage_indices,
        "desired_arrival_times": desired_arrival_times,
        "actual_arrival_times": actual_arrival_times,
    }
    return frame_pos_ref, frame_rot_ref, meta


def _rotation_to_quat_xyzw(R):
    q = pin.Quaternion(R)
    out = np.array([q.x, q.y, q.z, q.w], dtype=float)
    return out / max(np.linalg.norm(out), 1e-12)


def _quat_xyzw_to_rotation(q_xyzw):
    q = np.asarray(q_xyzw, dtype=float).reshape(4)
    q = q / max(np.linalg.norm(q), 1e-12)
    return pin.Quaternion(float(q[3]), float(q[0]), float(q[1]), float(q[2])).toRotationMatrix()


def _quat_slerp_xyzw(q0, q1, alpha):
    q0 = np.asarray(q0, dtype=float).reshape(4)
    q1 = np.asarray(q1, dtype=float).reshape(4)
    q0 = q0 / max(np.linalg.norm(q0), 1e-12)
    q1 = q1 / max(np.linalg.norm(q1), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        q = (1.0 - alpha) * q0 + alpha * q1
        return q / max(np.linalg.norm(q), 1e-12)
    theta0 = np.arccos(dot)
    sin_theta0 = np.sin(theta0)
    theta = theta0 * alpha
    s0 = np.sin(theta0 - theta) / max(sin_theta0, 1e-12)
    s1 = np.sin(theta) / max(sin_theta0, 1e-12)
    q = s0 * q0 + s1 * q1
    return q / max(np.linalg.norm(q), 1e-12)


def build_frame_rotation_reference(R_start, R_goal, n_points):
    if n_points < 2:
        return np.stack([R_start.copy(), R_goal.copy()], axis=0)
    q0 = _rotation_to_quat_xyzw(R_start)
    q1 = _rotation_to_quat_xyzw(R_goal)
    s = np.linspace(0.0, 1.0, n_points)
    alpha = minimum_jerk_profile(s)
    out = np.zeros((n_points, 3, 3))
    for k, a in enumerate(alpha):
        qk = _quat_slerp_xyzw(q0, q1, float(a))
        out[k] = _quat_xyzw_to_rotation(qk)
    return out


def resample_frame_reference_from_se3_states(x_ref_se3, n_points):
    """
    将 SE3 轨迹状态 [p(3), q(4), ...] 重采样为 frame 参考：
    - frame_pos_ref: (n_points, 3)
    - frame_rot_ref: (n_points, 3, 3)
    """
    x_ref = np.asarray(x_ref_se3, dtype=float)
    if x_ref.ndim != 2 or x_ref.shape[1] < 7 or x_ref.shape[0] < 2:
        raise ValueError("x_ref_se3 must have shape (N, >=7), N>=2")
    if n_points < 2:
        raise ValueError("n_points must be >= 2")

    n_src = x_ref.shape[0]
    grid = np.linspace(0.0, float(n_src - 1), int(n_points))
    idx0 = np.floor(grid).astype(int)
    idx1 = np.ceil(grid).astype(int)
    alpha = (grid - idx0).astype(float)

    pos0 = x_ref[idx0, 0:3]
    pos1 = x_ref[idx1, 0:3]
    frame_pos_ref = (1.0 - alpha)[:, None] * pos0 + alpha[:, None] * pos1

    frame_rot_ref = np.zeros((n_points, 3, 3))
    for k in range(n_points):
        q0 = x_ref[idx0[k], 3:7]
        q1 = x_ref[idx1[k], 3:7]
        qk = _quat_slerp_xyzw(q0, q1, float(alpha[k]))
        frame_rot_ref[k] = _quat_xyzw_to_rotation(qk)

    return frame_pos_ref, frame_rot_ref


def resample_rows_linear(arr_in, n_out):
    """
    Linear resampling along time axis for row-wise trajectories.
    Input shape: (N, d), Output shape: (n_out, d)
    """
    arr = np.asarray(arr_in, dtype=float)
    if arr.ndim != 2:
        raise ValueError("resample_rows_linear expects 2D array")
    n_src = int(arr.shape[0])
    n_out = int(max(1, n_out))
    if n_src < 1:
        raise ValueError("resample_rows_linear expects at least one source row")
    if n_src == n_out:
        return arr.copy()
    if n_src == 1:
        return np.repeat(arr, n_out, axis=0)
    grid = np.linspace(0.0, float(n_src - 1), n_out)
    idx0 = np.floor(grid).astype(int)
    idx1 = np.ceil(grid).astype(int)
    alpha = (grid - idx0)[:, None]
    return (1.0 - alpha) * arr[idx0] + alpha * arr[idx1]


def build_head_se3_reference_with_collision(
    frame_start,
    frame_goal,
    n_points,
    obstacles,
    clearance_extra=0.03,
    activation_scale=1.5,
    repulsion_gain=0.06,
    smooth_weight=0.20,
    n_iters=8,
    max_step=0.03,
):
    """
    Build a collision-aware SE3 head-position reference (translation only).
    The path keeps endpoints fixed and applies iterative repulsion + smoothing.
    """
    path = build_frame_reference(frame_start, frame_goal, n_points)
    if n_points <= 2 or len(obstacles) == 0:
        return path

    start = np.asarray(frame_start, dtype=float).reshape(3)
    goal = np.asarray(frame_goal, dtype=float).reshape(3)
    n_iters = max(1, int(n_iters))
    max_step = max(1e-6, float(max_step))
    repulsion_gain = float(repulsion_gain)
    smooth_weight = float(smooth_weight)
    activation_scale = max(1.0, float(activation_scale))
    clearance_extra = max(0.0, float(clearance_extra))

    for _ in range(n_iters):
        updates = np.zeros_like(path)
        for k in range(1, n_points - 1):
            p = path[k]
            push = np.zeros(3)
            for obs in obstacles:
                c = np.asarray(obs["center"], dtype=float).reshape(3)
                r_safe = (
                    float(obs["radius"])
                    + float(obs.get("safety_margin", 0.0))
                    + clearance_extra
                )
                r_act = activation_scale * r_safe
                diff = p - c
                dist = float(np.linalg.norm(diff))
                if dist > r_act:
                    continue
                if dist < 1e-8:
                    dir_guess = path[k] - path[k - 1]
                    if np.linalg.norm(dir_guess) < 1e-9:
                        n_hat = np.array([0.0, 0.0, 1.0])
                    else:
                        n_hat = dir_guess / np.linalg.norm(dir_guess)
                else:
                    n_hat = diff / dist
                scale = (r_act - dist) / max(r_act, 1e-9)
                push += repulsion_gain * scale * n_hat

            # Keep trajectory smooth and time-ordered.
            smooth_term = 0.5 * (path[k - 1] + path[k + 1]) - path[k]
            updates[k] = push + smooth_weight * smooth_term

        step_norm = np.linalg.norm(updates, axis=1)
        for k in range(1, n_points - 1):
            if step_norm[k] > max_step:
                updates[k] *= max_step / step_norm[k]
        path[1:-1] += updates[1:-1]
        path[0] = start
        path[-1] = goal

    return path


def compute_frame_path_min_clearance(path_xyz, obstacles):
    if len(obstacles) == 0:
        return np.inf
    min_clear = np.inf
    for p in np.asarray(path_xyz, dtype=float):
        for obs in obstacles:
            c = np.asarray(obs["center"], dtype=float).reshape(3)
            safe_r = float(obs["radius"]) + float(obs.get("safety_margin", 0.0))
            clear = float(np.linalg.norm(p - c) - safe_r)
            min_clear = min(min_clear, clear)
    return float(min_clear)


def _frame_exists(robot, frame_name):
    fid = int(robot.model.getFrameId(str(frame_name)))
    return 0 <= fid < len(robot.model.frames)


def build_whole_body_segments_from_urdf(robot, config: MPCConfig):
    """
    Auto-build whole-body collision segments from URDF frame tree.
    """
    model = robot.model
    q_ref = robot.q.copy()
    pin.forwardKinematics(model, robot.data, q_ref)
    pin.updateFramePlacements(model, robot.data)

    segs = []
    seen = set()
    excluded = set(str(x) for x in getattr(config, "whole_body_urdf_exclude_frames", []))
    min_len = float(getattr(config, "whole_body_urdf_min_segment_length", 0.0))
    max_n = int(getattr(config, "whole_body_urdf_max_segments", 200))

    for fid, fr in enumerate(model.frames):
        if int(fr.type) != int(pin.FrameType.BODY):
            continue
        child_name = str(fr.name)
        if child_name in excluded:
            continue

        # Climb frame tree to find nearest BODY ancestor (parent frame can be JOINT/FIXED frame).
        parent_fid = int(fr.parentFrame)
        hop = 0
        while 0 <= parent_fid < len(model.frames) and parent_fid != fid and hop < len(model.frames):
            pfr = model.frames[parent_fid]
            if int(pfr.type) == int(pin.FrameType.BODY) and str(pfr.name) not in excluded:
                break
            parent_next = int(pfr.parentFrame)
            if parent_next == parent_fid:
                parent_fid = -1
                break
            parent_fid = parent_next
            hop += 1
        if parent_fid < 0 or parent_fid >= len(model.frames) or parent_fid == fid:
            continue
        parent_name = str(model.frames[parent_fid].name)

        key = (parent_name, child_name)
        if key in seen:
            continue
        seen.add(key)

        p0 = robot.data.oMf[parent_fid].translation.copy()
        p1 = robot.data.oMf[fid].translation.copy()
        seg_len = float(np.linalg.norm(p1 - p0))
        if seg_len < min_len:
            continue

        segs.append(
            {
                "start_frame": parent_name,
                "end_frame": child_name,
                "radius": float(getattr(config, "whole_body_link_radius", 0.03)),
                "safety_margin": float(getattr(config, "whole_body_link_margin", 0.01)),
            }
        )
        if len(segs) >= max_n:
            break

    return segs


def build_whole_body_collision_config(robot, config: MPCConfig, obstacles):
    if (not config.enable_whole_body_collision) or len(obstacles) == 0:
        return None

    if bool(getattr(config, "whole_body_use_rod_spheres", False)):
        segments = []
        for fname in getattr(config, "whole_body_rod_sphere_frames", []):
            fstr = str(fname)
            if not _frame_exists(robot, fstr):
                print(f"[Warning] skip rod-sphere frame ({fstr}): frame not found in model")
                continue
            segments.append(
                {
                    "start_frame": fstr,
                    "end_frame": fstr,
                    "radius": float(getattr(config, "whole_body_rod_sphere_radius", config.whole_body_link_radius)),
                    "safety_margin": float(getattr(config, "whole_body_rod_sphere_margin", config.whole_body_link_margin)),
                }
            )
        if bool(getattr(config, "whole_body_urdf_verbose", False)):
            print(f"[Info] Whole-body rod-sphere model: {len(segments)} spheres")
    elif bool(getattr(config, "whole_body_segments_from_urdf", False)):
        segments = build_whole_body_segments_from_urdf(robot, config)
        if bool(getattr(config, "whole_body_urdf_verbose", False)):
            print(
                "[Info] Whole-body segments from URDF: "
                f"{len(segments)} segments"
            )
    else:
        segments = []
        for seg in config.whole_body_segments:
            s_name = str(seg["start_frame"])
            e_name = str(seg["end_frame"])
            if (not _frame_exists(robot, s_name)) or (not _frame_exists(robot, e_name)):
                print(
                    f"[Warning] skip body segment ({s_name} -> {e_name}): frame not found in model"
                )
                continue
            seg_use = {
                "start_frame": s_name,
                "end_frame": e_name,
                "radius": float(seg.get("radius", config.whole_body_link_radius)),
                "safety_margin": float(seg.get("safety_margin", config.whole_body_link_margin)),
            }
            segments.append(seg_use)

    if len(segments) == 0:
        return None

    return {
        "segments": segments,
        "obstacles": obstacles,
        "weight": float(config.whole_body_collision_weight),
    }


def closest_point_on_segment(p0, p1, c):
    d = p1 - p0
    dd = float(d @ d)
    if dd < 1e-12:
        return p0.copy(), 0.0
    alpha = float(((c - p0) @ d) / dd)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    p_closest = p0 + alpha * d
    return p_closest, alpha


def point_segment_distance(p0, p1, c):
    p_closest, _ = closest_point_on_segment(p0, p1, c)
    return float(np.linalg.norm(c - p_closest))


def get_body_segments_world(robot, q, body_segments):
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    out = []
    for seg in body_segments:
        sid = robot.model.getFrameId(seg["start_frame"])
        eid = robot.model.getFrameId(seg["end_frame"])
        p0 = robot.data.oMf[sid].translation.copy()
        p1 = robot.data.oMf[eid].translation.copy()
        out.append(
            {
                "start_frame": seg["start_frame"],
                "end_frame": seg["end_frame"],
                "p0": p0,
                "p1": p1,
                "radius": float(seg.get("radius", 0.0)),
                "safety_margin": float(seg.get("safety_margin", 0.0)),
            }
        )
    return out


def draw_body_segments(ax, robot, q, body_segments, color, linewidth=2.0, alpha=1.0, label=None):
    segs_world = get_body_segments_world(robot, q, body_segments)
    first = True
    for seg in segs_world:
        p0 = seg["p0"]
        p1 = seg["p1"]
        ax.plot(
            [p0[0], p1[0]],
            [p0[1], p1[1]],
            [p0[2], p1[2]],
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            label=label if first else None,
        )
        first = False
    return segs_world


def compute_whole_body_collision_stats(robot, q_trajectory, body_collision):
    if body_collision is None:
        return {"min_clearance": np.inf, "num_penetration": 0, "worst": None}

    segments = body_collision.get("segments", [])
    obstacles = body_collision.get("obstacles", [])
    min_clearance = np.inf
    num_penetration = 0
    worst = None

    for k in range(len(q_trajectory)):
        segs_world = get_body_segments_world(robot, q_trajectory[k], segments)
        for si, seg in enumerate(segs_world):
            base_safe = float(seg["radius"] + seg["safety_margin"])
            for oi, obs in enumerate(obstacles):
                c = np.asarray(obs["center"], dtype=float)
                obs_safe = float(obs["radius"] + obs.get("safety_margin", 0.0))
                safe_dist = base_safe + obs_safe
                dist = point_segment_distance(seg["p0"], seg["p1"], c)
                clearance = dist - safe_dist
                if clearance < min_clearance:
                    min_clearance = clearance
                    worst = {
                        "step": int(k),
                        "segment_index": int(si),
                        "obstacle_index": int(oi),
                        "clearance": float(clearance),
                        "start_frame": seg["start_frame"],
                        "end_frame": seg["end_frame"],
                    }
                if clearance < 0.0:
                    num_penetration += 1

    return {
        "min_clearance": float(min_clearance),
        "num_penetration": int(num_penetration),
        "worst": worst,
    }


def build_thrust_wrench_matrix(robot, q, com_world):
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    A_wrench = np.zeros((6, 12))
    R_world_frames = []
    for i, fid in enumerate(robot.thrust_frame_ids):
        p_i = robot.data.oMf[fid].translation
        R_wi = robot.data.oMf[fid].rotation
        A_wrench[0:3, 3 * i:3 * i + 3] = np.eye(3)
        A_wrench[3:6, 3 * i:3 * i + 3] = pin.skew(p_i - com_world)
        R_world_frames.append(R_wi.copy())
    return A_wrench, R_world_frames


def build_local_z_wrench_matrix(robot, q, com_world):
    """
    Build reduced wrench map B such that:
      wrench = B @ t, where t_i is scalar thrust along each rotor local +z axis.
    """
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    B = np.zeros((6, 4))
    z_axes = []
    for i, fid in enumerate(robot.thrust_frame_ids):
        p_i = robot.data.oMf[fid].translation
        z_i = robot.data.oMf[fid].rotation[:, 2].copy()
        B[0:3, i] = z_i
        B[3:6, i] = np.cross(p_i - com_world, z_i)
        z_axes.append(z_i)
    return B, z_axes


def compute_com_world(robot, q):
    return pin.centerOfMass(robot.model, robot.data, q).copy()


def get_thrust_axes_world(robot, q):
    """
    Return thrust frame axes in world frame for each rotor.
    axes[i]["z"] is the local +z direction of thruster i expressed in world.
    """
    pin.forwardKinematics(robot.model, robot.data, q)
    pin.updateFramePlacements(robot.model, robot.data)
    axes = []
    for fid in robot.thrust_frame_ids:
        R_wi = robot.data.oMf[fid].rotation
        axes.append(
            {
                "x": R_wi[:, 0].copy(),
                "y": R_wi[:, 1].copy(),
                "z": R_wi[:, 2].copy(),
            }
        )
    return axes


def compute_control_authority_metrics(local_z_axes):
    """
    Returns basic authority metrics derived from world-frame local-z directions.
    """
    D = np.column_stack(local_z_axes)  # (3,4)
    svals = np.linalg.svd(D, compute_uv=False)
    sigma_min = float(svals[-1]) if len(svals) > 0 else 0.0
    sigma_max = float(svals[0]) if len(svals) > 0 else 0.0
    cond = float(sigma_max / max(sigma_min, 1e-12))
    return {
        "sigma_min": sigma_min,
        "sigma_max": sigma_max,
        "cond": cond,
    }


def clip_joint_accelerations(dragon, u_in, cfg: MPCConfig):
    u = np.asarray(u_in, dtype=float).copy()
    if len(dragon.u_gimbal_indices) > 0:
        u[dragon.u_gimbal_indices] = np.clip(
            u[dragon.u_gimbal_indices],
            -float(cfg.max_gimbal_joint_acc),
            float(cfg.max_gimbal_joint_acc),
        )
    if len(dragon.u_link_indices) > 0:
        u[dragon.u_link_indices] = np.clip(
            u[dragon.u_link_indices],
            -float(cfg.max_link_joint_acc),
            float(cfg.max_link_joint_acc),
        )
    return u


def project_forces_to_local_z_feasible(dragon, q_curr, f_block_world, cfg: MPCConfig):
    """
    Project 4x3 world-frame rotor forces to local-z-only form and enforce basic lift feasibility.
    """
    f_in = np.asarray(f_block_world, dtype=float).reshape(4, 3)
    thrust_axes = get_thrust_axes_world(dragon.robot, q_curr)
    z_axes = [ax["z"].copy() for ax in thrust_axes]
    z_mat = np.vstack(z_axes)  # (4,3)
    z_world_coeff = z_mat[:, 2].copy()

    # local scalar thrust from projection
    t = np.array([float(f_in[i] @ z_axes[i]) for i in range(4)], dtype=float)
    t = np.clip(t, float(cfg.socp_fz_min), float(cfg.socp_fz_max))

    # Lift lower bound guard
    lift_lb = float(dragon.mass) * 9.81 + float(cfg.min_total_lift_margin)
    lift_now = float(z_world_coeff @ t)
    if lift_now < lift_lb:
        z_pos = np.maximum(z_world_coeff, 0.0)
        denom = float(z_pos @ z_pos)
        if denom > 1e-9:
            alpha = (lift_lb - lift_now) / denom
            t = np.clip(t + alpha * z_pos, float(cfg.socp_fz_min), float(cfg.socp_fz_max))

    f_proj = np.zeros((4, 3))
    for i in range(4):
        f_proj[i, :] = z_axes[i] * t[i]
    return f_proj, z_axes, t


def apply_reference_feedback_to_control(
    dragon,
    x_curr,
    x_ref,
    u_ff,
    com_ref_k,
    frame_ref_k,
    cfg: MPCConfig,
):
    """
    Two-stage mode helper:
    - Start from global DDP feedforward control u_ff
    - Add lightweight state feedback (CoM/frame force correction + joint PD)
    - Leave final force feasibility to low-level SOCP filter
    """
    ff_blend = float(np.clip(cfg.ref_ff_blend, 0.0, 1.0))
    u_ff = np.asarray(u_ff, dtype=float).reshape(-1)
    if u_ff.shape[0] != dragon.nu:
        u_ff = dragon.neutral_input.copy()
    u_out = ff_blend * u_ff + (1.0 - ff_blend) * dragon.neutral_input.copy()
    if not bool(getattr(cfg, "ref_use_joint_ff", True)):
        u_out[dragon.u_joint_slice] = 0.0
    if u_out.shape[0] != dragon.nu:
        return clip_joint_accelerations(dragon, u_out, cfg)

    nq = dragon.robot.model.nq
    nv = dragon.robot.model.nv
    x_curr = np.asarray(x_curr, dtype=float).reshape(-1)
    x_ref = np.asarray(x_ref, dtype=float).reshape(-1)
    if x_curr.shape[0] < (nq + nv) or x_ref.shape[0] < (nq + nv):
        return clip_joint_accelerations(dragon, u_out, cfg)

    q_curr = x_curr[:nq]
    v_curr = x_curr[nq:nq + nv]
    q_ref = x_ref[:nq]
    v_ref = x_ref[nq:nq + nv]

    # Pure feedforward mode: keep two-stage architecture, but skip extra feedback terms.
    if not cfg.enable_ref_feedback:
        return clip_joint_accelerations(dragon, u_out, cfg)

    # 1) Force correction in world frame
    com_curr = compute_com_world(dragon.robot, q_curr)
    com_des = np.asarray(com_ref_k, dtype=float).reshape(3)
    frame_des = np.asarray(frame_ref_k, dtype=float).reshape(3)
    frame_curr = get_frame_world_position(dragon.robot, q_curr, cfg.target_frame_name)
    v_lin_curr = v_curr[:3] if len(v_curr) >= 3 else np.zeros(3)
    v_lin_ref = v_ref[:3] if len(v_ref) >= 3 else np.zeros(3)

    a_fb = (
        float(cfg.ref_kp_com) * (com_des - com_curr)
        + float(cfg.ref_kd_com) * (v_lin_ref - v_lin_curr)
        + float(cfg.ref_kp_frame) * (frame_des - frame_curr)
    )
    f_delta_total = float(dragon.mass) * a_fb
    delta_norm = float(np.linalg.norm(f_delta_total))
    max_delta = float(max(1e-6, cfg.ref_force_delta_max))
    if delta_norm > max_delta:
        f_delta_total *= max_delta / delta_norm

    f_block = u_out[:12].reshape(4, 3)
    f_block += (f_delta_total / 4.0)[None, :]

    # 1.1) Optional attitude damping/feedback torque mapped to rotor forces
    if float(cfg.ref_kp_att) > 0.0 or float(cfg.ref_kd_att) > 0.0:
        q_curr_base = q_curr[3:7].copy()
        q_ref_base = q_ref[3:7].copy()
        q_curr_n = np.linalg.norm(q_curr_base)
        q_ref_n = np.linalg.norm(q_ref_base)
        if q_curr_n > 1e-9 and q_ref_n > 1e-9:
            q_curr_base /= q_curr_n
            q_ref_base /= q_ref_n
            R_curr = pin.Quaternion(
                q_curr_base[3], q_curr_base[0], q_curr_base[1], q_curr_base[2]
            ).toRotationMatrix()
            R_ref = pin.Quaternion(
                q_ref_base[3], q_ref_base[0], q_ref_base[1], q_ref_base[2]
            ).toRotationMatrix()
            try:
                rot_err = pin.log3(R_ref.T @ R_curr)
            except Exception:
                rot_err = np.zeros(3)
            w_curr = v_curr[3:6] if len(v_curr) >= 6 else np.zeros(3)
            w_ref = v_ref[3:6] if len(v_ref) >= 6 else np.zeros(3)
            tau_delta = (
                -float(cfg.ref_kp_att) * rot_err
                -float(cfg.ref_kd_att) * (w_curr - w_ref)
            )
            tau_norm = float(np.linalg.norm(tau_delta))
            tau_max = float(max(1e-6, cfg.ref_tau_delta_max))
            if tau_norm > tau_max:
                tau_delta *= tau_max / tau_norm
            if np.any(np.isfinite(tau_delta)):
                A_wrench, _ = build_thrust_wrench_matrix(dragon.robot, q_curr, com_curr)
                rhs_w = np.concatenate([np.zeros(3), tau_delta])
                delta_f, *_ = np.linalg.lstsq(A_wrench, rhs_w, rcond=None)
                f_block += np.asarray(delta_f).reshape(4, 3)

    force_comp_lim = 2.0 * float(cfg.socp_fz_max)
    f_block = np.clip(
        np.nan_to_num(f_block, nan=0.0, posinf=force_comp_lim, neginf=-force_comp_lim),
        -force_comp_lim,
        force_comp_lim,
    )

    # Project nominal forces to local-z realizable set before SOCP.
    f_block, z_axes, _ = project_forces_to_local_z_feasible(dragon, q_curr, f_block, cfg)
    u_out[:12] = f_block.reshape(12)

    # Control-authority-aware scaling for joint motions.
    z_coeff = np.array([z[2] for z in z_axes], dtype=float)
    t_pick = np.where(z_coeff >= 0.0, float(cfg.socp_fz_max), float(cfg.socp_fz_min))
    lift_cap = float(np.sum(z_coeff * t_pick))
    lift_req = float(dragon.mass) * 9.81 + float(cfg.min_total_lift_margin) + float(cfg.ref_authority_guard_margin)
    denom_scale = max(0.25 * float(dragon.mass) * 9.81, 1e-6)
    authority_scale = np.clip(
        (lift_cap - lift_req) / denom_scale,
        float(cfg.ref_joint_scale_min),
        1.0,
    )

    # 2) Joint acceleration PD around global DDP reference state
    center_gain_scale = 1.0 + 2.0 * (1.0 - authority_scale)
    for jname in dragon.joint_ctrl_names:
        if (jname not in dragon.joint_name_to_q_index) or (jname not in dragon.joint_name_to_u_index):
            continue
        q_idx = int(dragon.joint_name_to_q_index[jname])
        u_idx = int(dragon.joint_name_to_u_index[jname])
        jid = int(dragon.robot.model.getJointId(jname))
        v_idx = int(dragon.robot.model.joints[jid].idx_v)
        if q_idx >= nq or v_idx >= nv or u_idx >= dragon.nu:
            continue
        q_err = float(q_ref[q_idx] - q_curr[q_idx])
        v_err = float(v_ref[v_idx] - v_curr[v_idx])
        u_cmd = float(cfg.ref_joint_kp) * q_err + float(cfg.ref_joint_kd) * v_err
        if jname in dragon.gimbal_joint_names:
            u_cmd += (
                -float(cfg.ref_gimbal_center_kp) * center_gain_scale * float(q_curr[q_idx])
                -float(cfg.ref_gimbal_center_kd) * center_gain_scale * float(v_curr[v_idx])
            )
        u_out[u_idx] += u_cmd

    # If lift authority degrades, suppress joint accelerations to recover attitude.
    u_out[dragon.u_joint_slice] *= authority_scale

    return clip_joint_accelerations(dragon, u_out, cfg)


def apply_lower_joint_velocity_input(
    dragon,
    x_curr,
    x_ref_k,
    x_ref_next,
    u_nominal,
    cfg: MPCConfig,
):
    """
    Lower-layer joint input mode:
    - velocity mode: use joint velocity targets (finite-diff on reference q) and map to acceleration command
    - acceleration mode: keep nominal joint accelerations
    """
    mode = str(getattr(cfg, "lower_joint_input_mode", "acceleration")).strip().lower()
    if mode != "velocity":
        return clip_joint_accelerations(dragon, u_nominal, cfg)

    u_out = np.asarray(u_nominal, dtype=float).copy()
    x_arr = np.asarray(x_curr, dtype=float).reshape(-1)
    x_ref_k = np.asarray(x_ref_k, dtype=float).reshape(-1)
    x_ref_next = np.asarray(x_ref_next, dtype=float).reshape(-1)
    nq = dragon.robot.model.nq
    nv = dragon.robot.model.nv
    if (
        x_arr.shape[0] < (nq + nv)
        or x_ref_k.shape[0] < (nq + nv)
        or x_ref_next.shape[0] < (nq + nv)
    ):
        return clip_joint_accelerations(dragon, u_out, cfg)

    q_curr = x_arr[:nq]
    v_curr = x_arr[nq:nq + nv]
    q_ref_k = x_ref_k[:nq]
    q_ref_next = x_ref_next[:nq]
    dt = max(float(cfg.dt), 1e-6)
    kv = float(cfg.lower_joint_vel_gain)
    kp = float(cfg.lower_joint_pos_gain)
    ff_blend = float(np.clip(cfg.lower_joint_ff_blend, 0.0, 1.0))
    v_low, v_up = compute_state_velocity_bounds(dragon, cfg)

    for jname in dragon.joint_ctrl_names:
        if (jname not in dragon.joint_name_to_q_index) or (jname not in dragon.joint_name_to_u_index):
            continue
        q_idx = int(dragon.joint_name_to_q_index[jname])
        u_idx = int(dragon.joint_name_to_u_index[jname])
        jid = int(dragon.robot.model.getJointId(jname))
        v_idx = int(dragon.robot.model.joints[jid].idx_v)
        if q_idx >= nq or v_idx >= nv or u_idx >= dragon.nu:
            continue

        v_des = float((q_ref_next[q_idx] - q_ref_k[q_idx]) / dt)
        if v_idx < len(v_low):
            v_des = float(np.clip(v_des, v_low[v_idx], v_up[v_idx]))
        acc_vel = kv * (v_des - float(v_curr[v_idx]))
        acc_pos = kp * (float(q_ref_k[q_idx]) - float(q_curr[q_idx]))
        acc_cmd = acc_vel + acc_pos
        # Keep predicted next-step joint velocity inside limits.
        if v_idx < len(v_low):
            v_next = float(v_curr[v_idx]) + dt * float(acc_cmd)
            if v_next > v_up[v_idx]:
                acc_cmd = (float(v_up[v_idx]) - float(v_curr[v_idx])) / dt
            elif v_next < v_low[v_idx]:
                acc_cmd = (float(v_low[v_idx]) - float(v_curr[v_idx])) / dt
        u_out[u_idx] = ff_blend * float(u_nominal[u_idx]) + (1.0 - ff_blend) * acc_cmd

    return clip_joint_accelerations(dragon, u_out, cfg)


def build_emergency_hover_control(dragon, x_curr, cfg: MPCConfig):
    """
    Emergency fallback: prioritize not falling.
    Use local-z-only thrust and recover gimbal posture toward zero.
    """
    x_arr = np.asarray(x_curr, dtype=float).reshape(-1)
    nq = dragon.robot.model.nq
    nv = dragon.robot.model.nv
    q_curr = x_arr[:nq]
    v_curr = x_arr[nq:nq + nv]

    com_world = compute_com_world(dragon.robot, q_curr)
    z_com = float(com_world[2])
    vz = float(v_curr[2]) if len(v_curr) >= 3 else 0.0

    z_ref = float(cfg.com_min_height + cfg.com_height_guard)
    az_cmd = float(cfg.emergency_kp_z) * (z_ref - z_com) + float(cfg.emergency_kd_z) * (0.0 - vz)
    fz_total = float(dragon.mass) * (9.81 + az_cmd)
    fz_total = np.clip(
        fz_total,
        4.0 * float(cfg.socp_fz_min),
        4.0 * float(cfg.socp_fz_max),
    )
    # Enforce "local-z-only thrust": f_i_world = t_i * z_i_world.
    thrust_axes = get_thrust_axes_world(dragon.robot, q_curr)
    D = np.column_stack([ax["z"] for ax in thrust_axes])  # (3,4)
    F_target = np.array([0.0, 0.0, fz_total], dtype=float)
    # Least-squares projection to realizable world force under local-z-only thrust model.
    t_local, *_ = np.linalg.lstsq(D, F_target, rcond=None)
    t_local = np.asarray(t_local, dtype=float).reshape(4)
    t_local = np.clip(t_local, float(cfg.socp_fz_min), float(cfg.socp_fz_max))

    u_safe = dragon.neutral_input.copy()
    for i in range(4):
        u_safe[3 * i:3 * i + 3] = thrust_axes[i]["z"] * t_local[i]
    # Emergency posture recovery: drive gimbal joints toward zero to regain authority.
    u_safe[dragon.u_joint_slice] = 0.0
    for name in dragon.gimbal_joint_names:
        q_idx = dragon.joint_name_to_q_index[name]
        jid = dragon.robot.model.getJointId(name)
        v_idx = int(dragon.robot.model.joints[jid].idx_v)
        qj = float(q_curr[q_idx])
        vj = float(v_curr[v_idx]) if v_idx < len(v_curr) else 0.0
        acc_cmd = -float(cfg.emergency_gimbal_kp) * qj - float(cfg.emergency_gimbal_kd) * vj
        u_idx = dragon.joint_name_to_u_index[name]
        u_safe[u_idx] = np.clip(
            acc_cmd,
            -float(cfg.emergency_joint_acc_max),
            float(cfg.emergency_joint_acc_max),
        )
    return clip_joint_accelerations(dragon, u_safe, cfg)


def socp_stability_filter_forces(
    dragon, x_curr, u_nominal, f_prev, cfg: MPCConfig, body_collision=None
):
    """
    Low-level SOCP filter on thrust forces only:
    - Track nominal forces
    - Keep 6D wrench (around CoM) close to nominal with slack
    - Enforce local-z-only thrust: local Fx=0, Fy=0 for each thruster
    - Enforce per-thruster local Fz bounds
    """
    if (not cfg.enable_low_level_socp) or (not HAS_CUSTOM_SOCP):
        return u_nominal.copy(), {"status": "disabled_or_no_solver"}

    x_arr = np.asarray(x_curr, dtype=float).reshape(-1)
    nq = dragon.robot.model.nq
    nv = dragon.robot.model.nv
    q_curr = x_arr[:nq]
    v_curr = x_arr[nq:nq + nv]

    u_nom = np.asarray(u_nominal, dtype=float).reshape(-1)
    u_out = u_nom.copy()
    f_nom = u_nom[:12].copy()
    if f_prev is None:
        f_prev = f_nom.copy()

    # Linearized wrench around current CoM
    com_world = pin.centerOfMass(dragon.robot.model, dragon.robot.data, q_curr).copy()
    A_wrench, R_world_frames = build_thrust_wrench_matrix(dragon.robot, q_curr, com_world)
    b_wrench = A_wrench @ f_nom

    n_f = 12
    idx_t_track = 12
    idx_t_smooth = 13
    idx_t_balance = 14
    idx_s0 = 15
    n_var = 21

    # Equalities:
    # 1) Wrench consistency with slack: A_wrench f - s = b_wrench
    # 2) Local-z-only thrust: for each i, (x_i^T f_i)=0 and (y_i^T f_i)=0
    n_eq = 6 + 8
    A_eq = np.zeros((n_eq, n_var))
    b_eq = np.zeros(n_eq)
    A_eq[:6, :n_f] = A_wrench
    A_eq[:6, idx_s0:idx_s0 + 6] = -np.eye(6)
    b_eq[:6] = b_wrench.copy()

    local_z_axes = []
    eq_row = 6
    for i in range(4):
        sl = slice(3 * i, 3 * i + 3)
        R_wi = R_world_frames[i]
        lx = R_wi[:, 0]
        ly = R_wi[:, 1]
        lz = R_wi[:, 2]
        local_z_axes.append(lz.copy())

        A_eq[eq_row, sl] = lx
        b_eq[eq_row] = 0.0
        eq_row += 1
        A_eq[eq_row, sl] = ly
        b_eq[eq_row] = 0.0
        eq_row += 1

    authority = compute_control_authority_metrics(local_z_axes)
    if cfg.enable_control_authority_guard:
        if (
            authority["sigma_min"] < float(cfg.control_authority_sigma_min)
            or authority["cond"] > float(cfg.control_authority_cond_max)
        ):
            return u_nom.copy(), {
                "status": "low_control_authority",
                "sigma_min": authority["sigma_min"],
                "cond": authority["cond"],
            }

    c = np.zeros(n_var)
    c[idx_t_track] = float(cfg.socp_w_track)
    c[idx_t_smooth] = float(cfg.socp_w_smooth)
    c[idx_t_balance] = float(cfg.socp_w_balance)

    m_dim = 12
    Fs, gs, hs, ds = [], [], [], []

    def add_soc(F_raw, g_raw, h_raw, d_raw):
        F_pad = np.zeros((m_dim, n_var))
        g_pad = np.zeros(m_dim)
        rr = F_raw.shape[0]
        F_pad[:rr, :] = F_raw
        g_pad[:rr] = g_raw
        Fs.append(F_pad)
        gs.append(g_pad)
        hs.append(h_raw.copy())
        ds.append(float(d_raw))

    # ||f - f_nom|| <= t_track
    F1 = np.zeros((12, n_var))
    F1[:, :12] = np.eye(12)
    g1 = -f_nom.copy()
    h1 = np.zeros(n_var)
    h1[idx_t_track] = 1.0
    add_soc(F1, g1, h1, 0.0)

    # ||f - f_prev|| <= t_smooth
    F2 = np.zeros((12, n_var))
    F2[:, :12] = np.eye(12)
    g2 = -f_prev.copy()
    h2 = np.zeros(n_var)
    h2[idx_t_smooth] = 1.0
    add_soc(F2, g2, h2, 0.0)

    # ||W_balance * s|| <= t_balance
    Wb = np.diag([1.0, 1.0, 1.0, 0.35, 0.35, 0.35])
    F3 = np.zeros((6, n_var))
    F3[:, idx_s0:idx_s0 + 6] = Wb
    g3 = np.zeros(6)
    h3 = np.zeros(n_var)
    h3[idx_t_balance] = 1.0
    add_soc(F3, g3, h3, 0.0)

    # Per-thruster local-z bounds
    F0_lin = np.zeros((1, n_var))
    g0_lin = np.zeros(1)
    for i in range(4):
        sl = slice(3 * i, 3 * i + 3)
        lz = local_z_axes[i]

        # lz f_i >= fz_min
        h_lb = np.zeros(n_var)
        h_lb[sl] = lz
        add_soc(F0_lin, g0_lin, h_lb, -float(cfg.socp_fz_min))

        # lz f_i <= fz_max
        h_ub = np.zeros(n_var)
        h_ub[sl] = -lz
        add_soc(F0_lin, g0_lin, h_ub, float(cfg.socp_fz_max))

    # Total upward force lower bound: sum(Fz_world) >= m*g + margin
    h_lift = np.zeros(n_var)
    for i in range(4):
        h_lift[3 * i + 2] = 1.0
    mg = float(dragon.mass) * 9.81
    lift_lb = mg + float(cfg.min_total_lift_margin)
    add_soc(F0_lin, g0_lin, h_lift, -lift_lb)

    # Height safeguards (linear on total Fz_world)
    # z_next ~= z + vz*t + 0.5*(Fz_total/m - g)*t^2 >= z_min
    com_world = compute_com_world(dragon.robot, q_curr)
    z_com = float(com_world[2])
    vz = float(v_curr[2]) if len(v_curr) >= 3 else 0.0
    dt = float(cfg.dt)
    z_min = float(cfg.com_min_height)

    def _required_fz_for_height(t_h):
        req = float(dragon.mass) * (
            (2.0 * (z_min - z_com - vz * t_h) / max(t_h * t_h, 1e-6)) + 9.81
        )
        return max(0.0, req)

    req_fz_1 = _required_fz_for_height(dt)
    dt2 = max(dt * float(cfg.com_height_lookahead_mult), dt)
    req_fz_2 = _required_fz_for_height(dt2)
    req_fz_from_height = max(req_fz_1, req_fz_2)

    # At low altitude, force a minimum upward acceleration margin.
    if z_com < (z_min + float(cfg.com_height_guard) + float(cfg.com_low_alt_guard_extra)):
        req_fz_from_height = max(
            req_fz_from_height,
            mg + float(dragon.mass) * float(cfg.com_low_alt_upward_acc_min),
        )

    lift_lb = max(lift_lb, req_fz_from_height)

    # Check upward force capacity under local-z-only model.
    max_upward_cap = 0.0
    for i in range(4):
        zcoef = float(local_z_axes[i][2])
        t_pick = float(cfg.socp_fz_max) if zcoef >= 0.0 else float(cfg.socp_fz_min)
        max_upward_cap += zcoef * t_pick
    lift_cap_margin = max_upward_cap - float(cfg.socp_collision_feas_margin)
    if lift_cap_margin <= 0.0:
        return u_nom.copy(), {
            "status": "insufficient_upward_authority",
            "lift_lb": float(lift_lb),
            "lift_cap": float(max_upward_cap),
            "sigma_min": authority["sigma_min"],
            "cond": authority["cond"],
        }
    lift_lb_requested = float(lift_lb)
    lift_lb = float(min(lift_lb_requested, lift_cap_margin))
    lift_lb_clipped = lift_lb < lift_lb_requested
    add_soc(F0_lin, g0_lin, h_lift, -lift_lb)

    # Near-obstacle hard constraints (whole-body segments, linearized one-step push).
    collision_active = 0
    if (
        cfg.enable_socp_hard_collision
        and body_collision is not None
        and len(body_collision.get("segments", [])) > 0
        and len(body_collision.get("obstacles", [])) > 0
    ):
        segs_world = get_body_segments_world(dragon.robot, q_curr, body_collision["segments"])
        obs_list = body_collision["obstacles"]
        dt_col = max(float(cfg.socp_collision_lookahead_dt), dt)
        v_lin = np.array(v_curr[:3], dtype=float) if len(v_curr) >= 3 else np.zeros(3)
        g_world = np.array([0.0, 0.0, -9.81])
        candidates = []
        for si, seg in enumerate(segs_world):
            p0 = seg["p0"]
            p1 = seg["p1"]
            seg_safe = float(seg["radius"] + seg["safety_margin"])
            for oi, obs in enumerate(obs_list):
                c_obs = np.asarray(obs["center"], dtype=float)
                obs_safe = float(obs["radius"] + obs.get("safety_margin", 0.0))
                safe_dist = seg_safe + obs_safe
                p_closest, _ = closest_point_on_segment(p0, p1, c_obs)
                diff = p_closest - c_obs
                dist = float(np.linalg.norm(diff))
                clearance = dist - safe_dist
                if dist > float(cfg.socp_collision_activation_scale) * safe_dist:
                    continue
                if dist < 1e-8:
                    n_hat = np.array([0.0, 0.0, 1.0])
                else:
                    n_hat = diff / dist

                # n^T (p + v*dt + 0.5*(F/m + g)dt^2 - c) >= safe+margin
                drift = float(
                    n_hat @ (p_closest - c_obs + v_lin * dt_col + 0.5 * g_world * (dt_col ** 2))
                )
                rhs_push = (
                    (safe_dist + float(cfg.socp_collision_margin) - drift)
                    * (2.0 * float(dragon.mass) / max(dt_col * dt_col, 1e-6))
                    * float(cfg.socp_collision_push_gain)
                )
                candidates.append(
                    {
                        "clearance": clearance,
                        "n_hat": n_hat,
                        "rhs": float(rhs_push),
                        "segment_index": si,
                        "obstacle_index": oi,
                    }
                )

        candidates.sort(key=lambda x: x["clearance"])
        for cstr in candidates[: int(cfg.socp_collision_max_constraints)]:
            n_hat = cstr["n_hat"]
            rhs_push = cstr["rhs"]
            # Feasibility upper bound under local-z-only bounds.
            max_push = 0.0
            for i in range(4):
                coeff = float(n_hat @ local_z_axes[i])
                t_pick = float(cfg.socp_fz_max) if coeff >= 0.0 else float(cfg.socp_fz_min)
                max_push += coeff * t_pick
            if rhs_push > (max_push - float(cfg.socp_collision_feas_margin)):
                return u_nom.copy(), {
                    "status": "infeasible_collision_hard",
                    "rhs": float(rhs_push),
                    "max_push": float(max_push),
                    "segment_index": int(cstr["segment_index"]),
                    "obstacle_index": int(cstr["obstacle_index"]),
                    "sigma_min": authority["sigma_min"],
                    "cond": authority["cond"],
                }

            h_push = np.zeros(n_var)
            for i in range(4):
                h_push[3 * i:3 * i + 3] = n_hat
            # n^T F_total >= rhs_push
            add_soc(F0_lin, g0_lin, h_push, -rhs_push)
            collision_active += 1

    # t >= 0
    for tidx in (idx_t_track, idx_t_smooth, idx_t_balance):
        h_t = np.zeros(n_var)
        h_t[tidx] = 1.0
        add_soc(F0_lin, g0_lin, h_t, 0.0)

    x0 = np.zeros(n_var)
    x0[:12] = f_nom
    x0[idx_t_track] = max(float(np.linalg.norm(f_nom - f_nom)), 0.1)
    x0[idx_t_smooth] = max(float(np.linalg.norm(f_nom - f_prev)), 0.1)
    x0[idx_t_balance] = 0.1

    try:
        x_sol, info = _admm_socp(
            A_eq, b_eq, c,
            Fs, gs, hs, ds,
            rho=float(cfg.socp_rho),
            max_iter=int(cfg.socp_max_iter),
            tol=float(cfg.socp_tol),
            verbose_every=0,
            x0=x0,
        )
        ok = info["status"] in ("solved", "max_iter") and np.all(np.isfinite(x_sol[:12]))
        if ok:
            u_out[:12] = x_sol[:12]
            info["collision_hard_active"] = int(collision_active)
            info["sigma_min"] = authority["sigma_min"]
            info["cond"] = authority["cond"]
            info["lift_lb_requested"] = float(lift_lb_requested)
            info["lift_lb_used"] = float(lift_lb)
            info["lift_cap"] = float(max_upward_cap)
            info["lift_lb_clipped"] = bool(lift_lb_clipped)
            return u_out, info
        info["collision_hard_active"] = int(collision_active)
        info["sigma_min"] = authority["sigma_min"]
        info["cond"] = authority["cond"]
        info["lift_lb_requested"] = float(lift_lb_requested)
        info["lift_lb_used"] = float(lift_lb)
        info["lift_cap"] = float(max_upward_cap)
        info["lift_lb_clipped"] = bool(lift_lb_clipped)
        return u_nom.copy(), info
    except Exception as e:
        return u_nom.copy(), {"status": f"exception: {e}"}


def build_gimbal_force_callback(config: MPCConfig):
    amp = np.asarray(config.gimbal_force_sine_amp, dtype=float).reshape(4, 3)
    if np.allclose(amp, 0.0):
        return None
    freq_hz = float(config.gimbal_force_sine_freq_hz)

    def _callback(t, q):
        tt = 0.0 if t is None else float(t)
        return amp * np.sin(2.0 * np.pi * freq_hz * tt)

    return _callback


def build_mpc_problem(
    dragon,
    x_init,
    xdes,
    com_ref,
    frame_ref,
    frame_rot_ref,
    frame_name,
    frame_stage_weight,
    frame_rot_stage_weight,
    frame_terminal_weight,
    frame_rot_terminal_weight,
    obstacles,
    collision_weight,
    body_collision,
    start_idx,
    horizon,
    com_terminal_weight,
):
    cont_states = [True, True, True, True]
    stages = []
    for k in range(horizon):
        ref_idx = min(start_idx + k + 1, len(com_ref) - 1)
        frame_track = {
            "name": frame_name,
            "position": frame_ref[ref_idx],
            "weight": frame_stage_weight,
            "rotation": frame_rot_ref[ref_idx],
            "orientation_weight": frame_rot_stage_weight,
        }
        stages.append(
            dragon.createStage(
                cont_states,
                xdes,
                com_des=com_ref[ref_idx],
                frame_track=frame_track,
                obstacles=obstacles,
                collision_weight=collision_weight,
                body_collision=body_collision,
            )
        )

    term_cost = aligator.CostStack(dragon.space, dragon.nu)
    cent_mom_ter = aligator.CentroidalMomentumResidual(
        dragon.space.ndx, dragon.nu, dragon.robot.model, np.zeros(6)
    )
    term_cost.addCost(
        aligator.QuadraticResidualCost(dragon.space, cent_mom_ter, np.eye(6))
    )

    com_term_idx = min(start_idx + horizon, len(com_ref) - 1)
    com_term_res = aligator.CenterOfMassTranslationResidual(
        dragon.space.ndx, dragon.nu, dragon.robot.model, com_ref[com_term_idx]
    )
    term_cost.addCost(
        aligator.QuadraticResidualCost(
            dragon.space, com_term_res, com_terminal_weight * np.eye(3)
        )
    )
    frame_term_res = aligator.FrameTranslationResidual(
        dragon.space.ndx,
        dragon.nu,
        dragon.robot.model,
        frame_ref[com_term_idx],
        dragon.robot.model.getFrameId(name=frame_name),
    )
    term_cost.addCost(
        aligator.QuadraticResidualCost(
            dragon.space, frame_term_res, frame_terminal_weight * np.eye(3)
        )
    )
    if frame_rot_terminal_weight > 0.0:
        frame_term_pose = pin.SE3(
            frame_rot_ref[com_term_idx],
            frame_ref[com_term_idx],
        )
        frame_term_pose_res = aligator.FramePlacementResidual(
            dragon.space.ndx,
            dragon.nu,
            dragon.robot.model,
            frame_term_pose,
            dragon.robot.model.getFrameId(name=frame_name),
        )
        W_frame_rot = np.zeros((6, 6))
        W_frame_rot[3:, 3:] = frame_rot_terminal_weight * np.eye(3)
        term_cost.addCost(
            aligator.QuadraticResidualCost(
                dragon.space, frame_term_pose_res, W_frame_rot
            )
        )
    return aligator.TrajOptProblem(x_init, stages, term_cost)


def set_axes_equal_3d(ax, xyz):
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] == 0:
        return
    xyz_min = xyz.min(axis=0)
    xyz_max = xyz.max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    half = 0.5 * np.max(xyz_max - xyz_min)
    half = max(half * 1.05, 1e-3)
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    try:
        ax.set_box_aspect((1.0, 1.0, 1.0))
    except Exception:
        pass


def _safe_matrix_to_rpy(R):
    try:
        return pin.rpy.matrixToRpy(R)
    except Exception:
        return np.zeros(3)


def draw_tf_axes(ax, origin, R, axis_scale=0.06, alpha=1.0, linewidth=1.2):
    colors = ("r", "g", "b")
    for i, c in enumerate(colors):
        tip = origin + axis_scale * R[:, i]
        ax.plot(
            [origin[0], tip[0]],
            [origin[1], tip[1]],
            [origin[2], tip[2]],
            color=c,
            alpha=alpha,
            linewidth=linewidth,
        )


def draw_spherical_obstacles_3d(
    ax,
    obstacles,
    alpha_safety=0.18,
    alpha_body=0.30,
    color_safety="yellow",
    color_body="red",
):
    """
    Draw spherical obstacles and their safety shells on a 3D axis.
    Returns a list of bbox points for axis auto-scaling.
    """
    bbox_pts = []
    if obstacles is None or len(obstacles) == 0:
        return bbox_pts

    uu = np.linspace(0.0, 2.0 * np.pi, 20)
    vv = np.linspace(0.0, np.pi, 20)
    for oi, obs in enumerate(obstacles):
        c = np.asarray(obs["center"], dtype=float).reshape(3)
        r = float(obs["radius"])
        rs = r + float(obs.get("safety_margin", 0.0))

        x = c[0] + r * np.outer(np.cos(uu), np.sin(vv))
        y = c[1] + r * np.outer(np.sin(uu), np.sin(vv))
        z = c[2] + r * np.outer(np.ones_like(uu), np.cos(vv))
        xs = c[0] + rs * np.outer(np.cos(uu), np.sin(vv))
        ys = c[1] + rs * np.outer(np.sin(uu), np.sin(vv))
        zs = c[2] + rs * np.outer(np.ones_like(uu), np.cos(vv))

        ax.plot_surface(
            xs, ys, zs, alpha=alpha_safety, color=color_safety, edgecolor="none"
        )
        ax.plot_surface(
            x, y, z,
            alpha=alpha_body,
            color=color_body,
            edgecolor="none",
            label="Obstacle" if oi == 0 else None,
        )
        ax.scatter(
            c[0], c[1], c[2],
            c="k",
            s=24,
            marker="x",
            label="Obstacle center" if oi == 0 else None,
        )
        bbox_pts.append(np.vstack([c - rs, c + rs]))
    return bbox_pts


def compute_tf_trajectories(robot, q_trajectory, frame_names):
    model = robot.model
    data = robot.data

    valid = []
    missing = []
    for name in frame_names:
        fid = int(model.getFrameId(str(name)))
        if 0 <= fid < len(model.frames):
            valid.append((str(name), fid))
        else:
            missing.append(str(name))

    n_steps = len(q_trajectory)
    tf_data = {}
    for name, _ in valid:
        tf_data[name] = {
            "pos": np.zeros((n_steps, 3)),
            "rpy": np.zeros((n_steps, 3)),
            "R": np.zeros((n_steps, 3, 3)),
            "trans_delta": np.zeros(n_steps),
            "rot_delta_deg": np.zeros(n_steps),
        }

    for k in range(n_steps):
        qk = q_trajectory[k]
        pin.forwardKinematics(model, data, qk)
        pin.updateFramePlacements(model, data)
        for name, fid in valid:
            pose = data.oMf[fid]
            p = pose.translation.copy()
            R = pose.rotation.copy()
            tf_data[name]["pos"][k] = p
            tf_data[name]["R"][k] = R
            tf_data[name]["rpy"][k] = _safe_matrix_to_rpy(R)

    for name, _ in valid:
        p0 = tf_data[name]["pos"][0]
        R0 = tf_data[name]["R"][0]
        tf_data[name]["trans_delta"] = np.linalg.norm(
            tf_data[name]["pos"] - p0[None, :], axis=1
        )
        for k in range(n_steps):
            R_rel = R0.T @ tf_data[name]["R"][k]
            try:
                ang = np.linalg.norm(pin.log3(R_rel))
                tf_data[name]["rot_delta_deg"][k] = np.degrees(ang)
            except Exception:
                tf_data[name]["rot_delta_deg"][k] = 0.0

    valid_names = [name for name, _ in valid]
    return tf_data, valid_names, missing


def compute_state_velocity_bounds(dragon, config: MPCConfig):
    """
    Build per-state velocity bounds (lower/upper) for nv.
    """
    nv = int(dragon.robot.model.nv)
    vmax = float(max(1e-6, getattr(config, "max_state_vel_abs", 30.0)))
    v_low = -vmax * np.ones(nv)
    v_up = vmax * np.ones(nv)

    if not bool(getattr(config, "enable_joint_velocity_limits", True)):
        return v_low, v_up

    # Free-flyer base velocity limits.
    if nv >= 6:
        max_lin = float(max(1e-6, getattr(config, "max_base_linear_vel", vmax)))
        max_ang = float(max(1e-6, getattr(config, "max_base_angular_vel", vmax)))
        v_low[0:3] = np.maximum(v_low[0:3], -max_lin)
        v_up[0:3] = np.minimum(v_up[0:3], max_lin)
        v_low[3:6] = np.maximum(v_low[3:6], -max_ang)
        v_up[3:6] = np.minimum(v_up[3:6], max_ang)

    use_urdf = bool(getattr(config, "use_urdf_joint_velocity_limits", True))
    scale = float(max(0.0, getattr(config, "joint_velocity_limit_scale", 1.0)))
    vel_limit_model = np.asarray(dragon.robot.model.velocityLimit, dtype=float).reshape(-1)

    for jname in dragon.joint_ctrl_names:
        if jname not in dragon.joint_name_to_q_index:
            continue
        try:
            jid = int(dragon.robot.model.getJointId(str(jname)))
            v_idx = int(dragon.robot.model.joints[jid].idx_v)
        except Exception:
            continue
        if v_idx < 0 or v_idx >= nv:
            continue

        lim = np.nan
        if use_urdf and v_idx < vel_limit_model.shape[0]:
            lv = float(vel_limit_model[v_idx])
            if np.isfinite(lv) and lv > 1e-9:
                lim = scale * lv
        if not np.isfinite(lim):
            if jname in dragon.gimbal_joint_names:
                lim = float(getattr(config, "max_gimbal_joint_vel", vmax))
            else:
                lim = float(getattr(config, "max_link_joint_vel", vmax))
        lim = max(float(lim), 1e-6)
        v_low[v_idx] = max(v_low[v_idx], -lim)
        v_up[v_idx] = min(v_up[v_idx], lim)

    return v_low, v_up


def clip_state_velocity_vector(v_vec, dragon, config: MPCConfig):
    v = np.asarray(v_vec, dtype=float).reshape(-1)
    v_low, v_up = compute_state_velocity_bounds(dragon, config)
    n = min(v.shape[0], v_low.shape[0], v_up.shape[0])
    if n <= 0:
        return v
    out = v.copy()
    out[:n] = np.clip(out[:n], v_low[:n], v_up[:n])
    return out


def sanitize_state_vector(x, dragon, config: MPCConfig):
    nq = dragon.robot.model.nq
    nv = dragon.robot.model.nv
    nx = nq + nv
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    if x_arr.shape[0] != nx:
        x_safe = dragon.x_neutral.copy()
        n_copy = min(nx, x_arr.shape[0])
        x_safe[:n_copy] = x_arr[:n_copy]
    else:
        x_safe = x_arr.copy()

    x_safe = np.nan_to_num(x_safe, nan=0.0, posinf=config.max_state_abs, neginf=-config.max_state_abs)
    x_safe[:nq] = np.clip(x_safe[:nq], -config.max_state_abs, config.max_state_abs)
    x_safe[nq:] = np.clip(x_safe[nq:], -config.max_state_vel_abs, config.max_state_vel_abs)
    x_safe[nq:] = clip_state_velocity_vector(x_safe[nq:], dragon, config)

    # Normalize free-flyer quaternion if present.
    if nq >= 7:
        qquat = x_safe[3:7]
        qn = float(np.linalg.norm(qquat))
        if (not np.isfinite(qn)) or qn < 1e-9:
            x_safe[3:7] = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            x_safe[3:7] = qquat / qn
    return x_safe


def sanitize_control_vector(u, dragon, config: MPCConfig):
    u_arr = np.asarray(u, dtype=float).reshape(-1)
    if u_arr.shape[0] != dragon.nu:
        u_safe = dragon.neutral_input.copy()
        n_copy = min(dragon.nu, u_arr.shape[0])
        u_safe[:n_copy] = u_arr[:n_copy]
    else:
        u_safe = u_arr.copy()
    u_safe = np.nan_to_num(u_safe, nan=0.0, posinf=config.max_state_abs, neginf=-config.max_state_abs)
    # Keep force part reasonable; joint acceleration clipping is done later as well.
    u_safe[:12] = np.clip(u_safe[:12], -2.0 * config.socp_fz_max, 2.0 * config.socp_fz_max)
    return u_safe


def format_joint_state_snapshot(
    dragon,
    x_state,
    joint_names=None,
    include_velocity=True,
    max_joints=None,
):
    """
    Build a compact joint-state string by joint name:
      name: q=..., dq=...
    """
    x_arr = np.asarray(x_state, dtype=float).reshape(-1)
    nq = dragon.robot.model.nq
    nv = dragon.robot.model.nv
    if x_arr.shape[0] < (nq + nv):
        return ""
    q = x_arr[:nq]
    v = x_arr[nq:nq + nv]

    if joint_names is None:
        names = list(dragon.joint_ctrl_names)
    else:
        names = [str(n) for n in joint_names]
    if max_joints is not None:
        names = names[: max(0, int(max_joints))]

    chunks = []
    for jname in names:
        if jname not in dragon.joint_name_to_q_index:
            continue
        q_idx = int(dragon.joint_name_to_q_index[jname])
        if q_idx < 0 or q_idx >= nq:
            continue
        q_val = float(q[q_idx])
        if include_velocity:
            try:
                jid = int(dragon.robot.model.getJointId(jname))
                v_idx = int(dragon.robot.model.joints[jid].idx_v)
                dq_val = float(v[v_idx]) if (0 <= v_idx < nv) else 0.0
            except Exception:
                dq_val = 0.0
            chunks.append(f"{jname}: q={q_val:+.4f}, dq={dq_val:+.4f}")
        else:
            chunks.append(f"{jname}: q={q_val:+.4f}")
    return "; ".join(chunks)


def smooth_nominal_force_command(u_nominal, u_nominal_prev, cfg: MPCConfig):
    """
    Smooth force part of nominal command before SOCP:
    - optional per-step rate limit
    - low-pass blending
    """
    u_out = np.asarray(u_nominal, dtype=float).copy()
    if u_nominal_prev is None:
        return u_out
    if not bool(getattr(cfg, "enable_nominal_force_smoothing", False)):
        return u_out

    u_prev = np.asarray(u_nominal_prev, dtype=float).reshape(-1)
    if u_prev.shape[0] < 12 or u_out.shape[0] < 12:
        return u_out

    f_prev = u_prev[:12].copy()
    f_tar = u_out[:12].copy()
    dmax = float(max(0.0, getattr(cfg, "nominal_force_rate_limit", 0.0)))
    if dmax > 0.0:
        f_tar = f_prev + np.clip(f_tar - f_prev, -dmax, dmax)
    alpha = float(np.clip(getattr(cfg, "nominal_force_alpha", 1.0), 0.0, 1.0))
    u_out[:12] = (1.0 - alpha) * f_prev + alpha * f_tar
    return u_out


def smooth_applied_control_command(dragon, u_curr, u_prev, cfg: MPCConfig):
    """
    Optional smoothing after SOCP:
    - joint acc part smoothing (default on)
    - force part smoothing (default off, because SOCP already ensures feasibility)
    """
    u_out = np.asarray(u_curr, dtype=float).copy()
    if u_prev is None:
        return u_out
    up = np.asarray(u_prev, dtype=float).reshape(-1)
    if up.shape[0] != u_out.shape[0]:
        return u_out

    # Joint acceleration smoothing
    if bool(getattr(cfg, "enable_joint_cmd_smoothing", False)):
        jp = up[dragon.u_joint_slice].copy()
        jt = u_out[dragon.u_joint_slice].copy()
        j_dmax = float(max(0.0, getattr(cfg, "joint_cmd_rate_limit", 0.0)))
        if j_dmax > 0.0:
            jt = jp + np.clip(jt - jp, -j_dmax, j_dmax)
        j_alpha = float(np.clip(getattr(cfg, "joint_cmd_alpha", 1.0), 0.0, 1.0))
        u_out[dragon.u_joint_slice] = (1.0 - j_alpha) * jp + j_alpha * jt

    # Optional force smoothing after SOCP
    if bool(getattr(cfg, "enable_force_cmd_smoothing_after_socp", False)):
        fp = up[:12].copy()
        ft = u_out[:12].copy()
        f_dmax = float(max(0.0, getattr(cfg, "force_cmd_rate_limit", 0.0)))
        if f_dmax > 0.0:
            ft = fp + np.clip(ft - fp, -f_dmax, f_dmax)
        f_alpha = float(np.clip(getattr(cfg, "force_cmd_alpha", 1.0), 0.0, 1.0))
        u_out[:12] = (1.0 - f_alpha) * fp + f_alpha * ft

    return u_out


def create_pinocchio_visualizer(robot, cfg: MPCConfig):
    """
    Create Pinocchio visualizer for URDF playback.
    Backends: auto | meshcat | gepetto.
    Returns (viz_obj_or_none, backend_name_or_reason)
    """
    backend_req = str(getattr(cfg, "visualization_backend", "auto")).strip().lower()
    backends = []
    if backend_req == "auto":
        backends = ["meshcat", "gepetto"]
    elif backend_req in ("meshcat", "gepetto"):
        backends = [backend_req]
    else:
        backends = ["meshcat", "gepetto"]

    model = robot.model
    collision = robot.full_collision if hasattr(robot, "full_collision") else pin.GeometryModel()
    visual = robot.visual if hasattr(robot, "visual") else pin.GeometryModel()

    errs = []
    for b in backends:
        if b == "meshcat":
            try:
                from pinocchio.visualize import MeshcatVisualizer

                viz = MeshcatVisualizer(model, collision, visual)
                open_viewer = bool(getattr(cfg, "visualization_open_viewer", True))
                try:
                    # Preferred path on modern pinocchio+meshcat (no external server needed).
                    viz.initViewer(open=open_viewer, loadModel=True)
                except Exception:
                    import meshcat

                    # Fallback path for older API/server setups.
                    zmq_url = str(getattr(cfg, "visualization_zmq_url", "tcp://127.0.0.1:6000"))
                    viewer = meshcat.Visualizer(zmq_url=zmq_url)
                    viz.initViewer(viewer, open=open_viewer, loadModel=True)
                viz.loadViewerModel()
                return viz, "meshcat"
            except Exception as e:
                errs.append(f"meshcat: {e}")
        elif b == "gepetto":
            try:
                import warnings
                from pinocchio.visualize import GepettoVisualizer

                viz = GepettoVisualizer(model, collision, visual)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    viz.initViewer(loadModel=True)
                viz.loadViewerModel()
                return viz, "gepetto"
            except Exception as e:
                errs.append(f"gepetto: {e}")
    return None, "; ".join(errs) if len(errs) > 0 else "no_backend"


def playback_trajectory_in_visualizer(viz, q_trajectory, dt, stride=1, realtime=True):
    """
    Play q trajectory in created Pinocchio visualizer.
    """
    q_arr = np.asarray(q_trajectory, dtype=float)
    if q_arr.ndim != 2 or q_arr.shape[0] < 1:
        return
    stride = max(1, int(stride))
    dt_sleep = max(0.0, float(dt) * stride)
    for k in range(0, q_arr.shape[0], stride):
        viz.display(q_arr[k])
        if realtime and dt_sleep > 0.0:
            time.sleep(dt_sleep)
    if (q_arr.shape[0] - 1) % stride != 0:
        viz.display(q_arr[-1])


def _to_python_nested(obj):
    """
    Convert Boost/Python vector-like containers to native nested Python lists.
    """
    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:
            pass
    if isinstance(obj, (list, tuple)):
        return [_to_python_nested(v) for v in obj]
    try:
        return [_to_python_nested(v) for v in obj]
    except Exception:
        return obj


def extract_ddp_iter_history_from_callback(history_cb, dragon, config: MPCConfig, horizon):
    """
    Extract per-iteration DDP trajectories from aligator.HistoryCallback.
    Returns:
      iter_xs: list of trajectories, each trajectory is list of states (len=horizon+1)
      iter_values: list of merit/cost values (if available)
    """
    iter_xs = []
    iter_values = []
    hx = _to_python_nested(getattr(history_cb, "xs", []))
    if isinstance(hx, (list, tuple)):
        for it in hx:
            it_py = _to_python_nested(it)
            if not isinstance(it_py, (list, tuple)):
                continue
            xs_k = []
            for xk in it_py:
                try:
                    x_arr = np.asarray(xk, dtype=float).reshape(-1)
                    if x_arr.shape[0] != dragon.space.nx:
                        continue
                    xs_k.append(sanitize_state_vector(x_arr, dragon, config))
                except Exception:
                    continue
            if len(xs_k) == int(horizon) + 1:
                iter_xs.append(xs_k)

    hv = _to_python_nested(getattr(history_cb, "values", []))
    if isinstance(hv, (list, tuple)):
        for vv in hv:
            try:
                vf = float(vv)
                if np.isfinite(vf):
                    iter_values.append(vf)
            except Exception:
                continue
    return iter_xs, iter_values


def plot_ddp_iteration_trajectory_history(ddp_iter_solve_history, config: MPCConfig, obstacles=None):
    """
    Plot per-iteration DDP trajectory bundles on one shared 3D figure,
    so trajectories from different DDP solves can be compared directly.
    """
    if len(ddp_iter_solve_history) == 0:
        return
    max_curves = max(1, int(getattr(config, "ddp_iter_plot_max_curves", 40)))
    stride_cfg = max(1, int(getattr(config, "ddp_iter_plot_stride", 1)))

    valid_records = []
    for rec in ddp_iter_solve_history:
        iter_xs = rec.get("iter_xs", [])
        if len(iter_xs) == 0:
            continue
        n_iters = len(iter_xs)
        ids = list(range(0, n_iters, stride_cfg))
        if len(ids) > max_curves:
            ids = np.linspace(0, n_iters - 1, max_curves, dtype=int).tolist()
            ids = sorted(set(int(v) for v in ids))
        valid_records.append((rec, ids))

    if len(valid_records) == 0:
        return

    # Single shared trajectory figure for all DDP solves.
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection='3d')
    solve_colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(2, len(valid_records))))
    pts_all = []
    n_plotted_solves = 0
    for rec_idx, (rec, ids) in enumerate(valid_records):
        iter_xs = rec.get("iter_xs", [])
        n_iters = len(iter_xs)
        if n_iters == 0:
            continue
        base_color = solve_colors[rec_idx % len(solve_colors)]
        tag = rec.get("tag", f"solve_{rec_idx}")

        for idx in ids:
            xs_it = np.asarray(iter_xs[idx], dtype=float)
            if xs_it.ndim != 2 or xs_it.shape[1] < 3:
                continue
            p = xs_it[:, 0:3]
            pts_all.append(p)
            is_final = (idx == n_iters - 1)
            iter_phase = float(idx) / max(float(n_iters - 1), 1.0)
            alpha = 0.18 + 0.55 * iter_phase
            lw = 2.6 if is_final else 1.0
            ls = '-' if is_final else '--'
            ax.plot(
                p[:, 0], p[:, 1], p[:, 2],
                color=base_color,
                linewidth=lw,
                linestyle=ls,
                alpha=(0.95 if is_final else alpha),
                label=(f"{tag} | final iter={idx}" if is_final else None),
            )

        try:
            p_start = np.asarray(iter_xs[0][0], dtype=float).reshape(-1)[:3]
            p_end = np.asarray(iter_xs[-1][-1], dtype=float).reshape(-1)[:3]
            ax.scatter(
                p_start[0], p_start[1], p_start[2],
                c=[base_color], s=40, marker='o',
                label=f"{tag} | start",
            )
            ax.scatter(
                p_end[0], p_end[1], p_end[2],
                c=[base_color], s=45, marker='s',
                label=f"{tag} | end",
            )
        except Exception:
            pass
        n_plotted_solves += 1

    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title(
        "DDP Iteration Trajectories (All Solves in One Figure) "
        f"| solves={n_plotted_solves}"
    )
    ax.grid(True, alpha=0.3)
    obs_pts = draw_spherical_obstacles_3d(
        ax,
        obstacles if obstacles is not None else [],
        alpha_safety=0.20,
        alpha_body=0.34,
    )
    for bb in obs_pts:
        pts_all.append(bb)
    if len(pts_all) > 0:
        set_axes_equal_3d(ax, np.vstack(pts_all))
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()

    # Single merit trace figure for all solves.
    has_any_values = False
    figv, axv = plt.subplots(1, 1, figsize=(9, 4))
    for rec_idx, (rec, _) in enumerate(valid_records):
        iter_values = rec.get("iter_values", [])
        if not isinstance(iter_values, (list, tuple)) or len(iter_values) <= 1:
            continue
        has_any_values = True
        tag = rec.get("tag", f"solve_{rec_idx}")
        c = solve_colors[rec_idx % len(solve_colors)]
        axv.plot(
            np.arange(len(iter_values)),
            np.asarray(iter_values, dtype=float),
            '-o',
            ms=2.8,
            linewidth=1.2,
            color=c,
            label=tag,
        )
    if has_any_values:
        axv.set_xlabel("DDP Iter")
        axv.set_ylabel("Merit/Value")
        axv.set_title("DDP Merit Trace (All Solves)")
        axv.grid(True, alpha=0.3)
        axv.legend(fontsize=8, ncol=2)
        plt.tight_layout()
    else:
        plt.close(figv)


def build_ddp_warm_start_from_local_rollout(
    x_rollout,
    u_rollout,
    horizon,
    dragon,
    config: MPCConfig,
):
    """
    Build DDP warm-start trajectories (xs/us) from local rollout results.
    - x_rollout: local simulated states, shape (N+1, nx)
    - u_rollout: local applied controls, shape (N, nu)
    Returns:
      xs_ws (len=horizon+1), us_ws (len=horizon)
    """
    horizon = int(max(1, horizon))
    x_arr = np.asarray(x_rollout, dtype=float)
    u_arr = np.asarray(u_rollout, dtype=float)

    if x_arr.ndim != 2 or x_arr.shape[0] < 2:
        raise ValueError("x_rollout must have shape (N+1, nx), N>=1")
    if u_arr.ndim != 2 or u_arr.shape[0] < 1:
        raise ValueError("u_rollout must have shape (N, nu), N>=1")

    x_safe = np.vstack([sanitize_state_vector(xk, dragon, config) for xk in x_arr])
    u_safe = np.vstack([sanitize_control_vector(uk, dragon, config) for uk in u_arr])

    xs_arr = resample_rows_linear(x_safe, horizon + 1)
    us_arr = resample_rows_linear(u_safe, horizon)

    xs_ws = [sanitize_state_vector(xk, dragon, config) for xk in xs_arr]
    us_ws = [sanitize_control_vector(uk, dragon, config) for uk in us_arr]
    return xs_ws, us_ws


def _seq_to_numpy_list(seq):
    if hasattr(seq, "tolist"):
        seq = seq.tolist()
    return [np.asarray(v, dtype=float).copy() for v in seq]


def solve_ddp_with_retry(
    solver,
    problem,
    xs_guess,
    us_guess,
    dragon,
    config: MPCConfig,
    x_curr,
    horizon=None,
):
    """
    Robust DDP solve with sanitization + optional retry to avoid NaN crashes.
    Returns:
      ok, xs_sol, us_sol, status_msg, iter_xs_hist, iter_values_hist
    """
    if horizon is None:
        if len(us_guess) > 0 and len(xs_guess) == (len(us_guess) + 1):
            horizon = int(len(us_guess))
        else:
            horizon = int(config.mpc_horizon)
    horizon = int(max(1, horizon))
    x_curr_safe = sanitize_state_vector(x_curr, dragon, config)

    xs_try0 = [sanitize_state_vector(x, dragon, config) for x in xs_guess]
    us_try0 = [sanitize_control_vector(u, dragon, config) for u in us_guess]
    if len(xs_try0) != horizon + 1:
        xs_try0 = [x_curr_safe.copy() for _ in range(horizon + 1)]
    if len(us_try0) != horizon:
        us_try0 = [dragon.neutral_input.copy() for _ in range(horizon)]

    attempts = [("warm_start", xs_try0, us_try0)]
    if config.enable_ddp_retry and config.ddp_retry_uses_neutral_guess:
        xs_neutral = [x_curr_safe.copy() for _ in range(horizon + 1)]
        us_neutral = [dragon.neutral_input.copy() for _ in range(horizon)]
        attempts.append(("neutral_start", xs_neutral, us_neutral))

    last_err = "unknown"
    iter_xs_best = []
    iter_values_best = []
    max_iters_bak = int(getattr(solver, "max_iters", config.max_iters))
    for attempt_id, (name, xs_try, us_try) in enumerate(attempts):
        hist_cb = None
        cb_key = None
        try:
            if attempt_id == 0:
                solver.max_iters = max_iters_bak
            else:
                solver.max_iters = min(max_iters_bak, int(config.ddp_retry_max_iters))
            if bool(getattr(config, "enable_ddp_iter_trajectory_plot", False)):
                try:
                    cb_key = f"hist_ddp_{int(time.time() * 1e6)}_{attempt_id}"
                    hist_cb = aligator.HistoryCallback(solver, True, True)
                    solver.registerCallback(cb_key, hist_cb)
                except Exception:
                    hist_cb = None
                    cb_key = None
            solver.run(problem, xs_try, us_try)
            xs_sol = _seq_to_numpy_list(solver.results.xs)
            us_sol = _seq_to_numpy_list(solver.results.us)
            if len(xs_sol) != horizon + 1 or len(us_sol) != horizon:
                raise RuntimeError(
                    f"invalid trajectory size xs={len(xs_sol)}, us={len(us_sol)}, "
                    f"expected ({horizon + 1}, {horizon})"
                )
            finite_x = all(np.all(np.isfinite(xk)) for xk in xs_sol)
            finite_u = all(np.all(np.isfinite(uk)) for uk in us_sol)
            if not (finite_x and finite_u):
                raise RuntimeError("solver returned non-finite xs/us")
            if cb_key is not None:
                try:
                    cb_obj = solver.getCallback(cb_key)
                    iter_xs_best, iter_values_best = extract_ddp_iter_history_from_callback(
                        cb_obj, dragon, config, horizon
                    )
                except Exception:
                    iter_xs_best, iter_values_best = [], []
            elif hist_cb is not None:
                try:
                    iter_xs_best, iter_values_best = extract_ddp_iter_history_from_callback(
                        hist_cb, dragon, config, horizon
                    )
                except Exception:
                    iter_xs_best, iter_values_best = [], []
            xs_sol = [sanitize_state_vector(xk, dragon, config) for xk in xs_sol]
            us_sol = [sanitize_control_vector(uk, dragon, config) for uk in us_sol]
            if len(iter_xs_best) == 0:
                # Fallback: at least keep final solved trajectory.
                iter_xs_best = [[x.copy() for x in xs_sol]]
                try:
                    iter_values_best = [float(getattr(solver.results, "traj_cost", np.nan))]
                except Exception:
                    iter_values_best = []
            return True, xs_sol, us_sol, f"ok:{name}", iter_xs_best, iter_values_best
        except Exception as e:
            last_err = str(e)
            if attempt_id + 1 < len(attempts):
                print(f"[Warning] DDP solve failed ({name}): {e}; retrying...")
        finally:
            if cb_key is not None:
                try:
                    solver.removeCallback(cb_key)
                except Exception:
                    pass
    solver.max_iters = max_iters_bak

    xs_fallback = [x_curr_safe.copy() for _ in range(horizon + 1)]
    us_fallback = [dragon.neutral_input.copy() for _ in range(horizon)]
    return False, xs_fallback, us_fallback, f"failed:{last_err}", [], []

def main():
    """Main function that runs the original dragon MPC code"""
    print("Running Dragon MPC in standalone mode...")
    
    # Load MPC configuration
    config = MPCConfig.load_defaults()
    pipeline_mode = str(config.control_pipeline).strip().lower()
    use_two_stage_pipeline = pipeline_mode in (
        "two_stage_global_ddp_socp",
        "two_stage",
        "global_ddp_socp",
    )
    print("Control structure:")
    if bool(getattr(config, "use_waypoint_reference", False)):
        print("  Layer-1: Waypoint-based SE3 reference planning")
    elif bool(getattr(config, "use_external_se3_global_ref", False)):
        print("  Layer-1: External SE3 global DDP reference")
    else:
        print("  Layer-1: Head SE3 collision-aware reference planning")
    if use_two_stage_pipeline:
        print("  Layer-2: Global whole-body DDP + local SOCP-ADMM tracking + feedback warm-start")
        print(
            "  Two-stage feedback iters: "
            f"{max(1, int(getattr(config, 'two_stage_feedback_iters', 1)))}"
        )
    else:
        print("  Layer-2: Receding whole-body DDP + SOCP-ADMM force filter")
    print(
        "  Low-level joint input mode: "
        f"{config.lower_joint_input_mode} (integrated by dynamics)"
    )
    print(
        "  Smoothness: "
        f"force_nominal={'on' if config.enable_nominal_force_smoothing else 'off'}, "
        f"joint_cmd={'on' if config.enable_joint_cmd_smoothing else 'off'}, "
        f"socp_w_smooth={config.socp_w_smooth:.3f}"
    )
    print(
        "  Iter limits: "
        f"DDP initial/max/retry={int(config.initial_max_iters)}/{int(config.max_iters)}/{int(config.ddp_retry_max_iters)}, "
        f"SOCP-ADMM max_iter={int(config.socp_max_iter)}"
    )
    if bool(getattr(config, "enable_ddp_iter_trajectory_plot", False)):
        print(
            "  DDP iter trajectory plot: on "
            f"(only_global={'yes' if getattr(config, 'ddp_iter_trajectory_plot_only_global', True) else 'no'}, "
            f"stride={int(getattr(config, 'ddp_iter_plot_stride', 1))}, "
            f"max_curves={int(getattr(config, 'ddp_iter_plot_max_curves', 40))})"
        )
    if bool(getattr(config, "enable_visualization", False)):
        print(
            "  Visualization: Pinocchio "
            f"(backend={getattr(config, 'visualization_backend', 'auto')}, "
            f"online={'on' if getattr(config, 'visualize_online', False) else 'off'}, "
            f"playback={'on' if getattr(config, 'visualize_playback', True) else 'off'})"
        )
    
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
    enable_visualization = bool(getattr(config, "enable_visualization", False))
    robot = DragonRobot(
        urdf_path, mesh_dir, locked_joint_names=[],
        load_visual_model=enable_visualization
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
    
    # Initialize Pinocchio visualizer (optional)
    viz = None
    viz_backend = "none"
    if enable_visualization:
        viz, viz_backend = create_pinocchio_visualizer(robot, config)
        if viz is not None:
            try:
                viz.display(q)
                print(f"[Viz] Enabled Pinocchio visualizer backend: {viz_backend}")
            except Exception as e:
                print(f"[Viz] Viewer display failed: {e}")
                viz = None
                viz_backend = "display_failed"
        else:
            print(f"[Viz] Visualization unavailable: {viz_backend}")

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
    # Keep model integration step consistent with MPC config.
    if abs(float(dragon.dt) - float(config.dt)) > 1e-12:
        print(f"[Info] Sync dynamics dt: {dragon.dt:.4f}s -> {config.dt:.4f}s")
    dragon.dt = float(config.dt)
    if bool(getattr(config, "enable_joint_velocity_limits", True)):
        v_low, v_up = compute_state_velocity_bounds(dragon, config)
        print("Joint/base velocity limits enabled:")
        if len(v_up) >= 6:
            print(
                f"  Base linear [m/s]: ±{float(np.max(np.abs(v_up[0:3]))):.3f}, "
                f"base angular [rad/s]: ±{float(np.max(np.abs(v_up[3:6]))):.3f}"
            )
        jchunks = []
        for jname in dragon.joint_ctrl_names:
            try:
                jid = int(dragon.robot.model.getJointId(str(jname)))
                v_idx = int(dragon.robot.model.joints[jid].idx_v)
            except Exception:
                continue
            if 0 <= v_idx < len(v_up):
                jchunks.append(f"{jname}: [{v_low[v_idx]:.2f}, {v_up[v_idx]:.2f}]")
        if len(jchunks) > 0:
            print("  Joint dq limits [rad/s]: " + "; ".join(jchunks))
    if config.print_control_layout:
        print("\n=== Control Vector Layout ===")
        dragon.print_control_layout()
        u_example = dragon.pack_control_from_named_inputs(
            thrust_world_4x3=np.array([
                [0.0, 0.0, dragon.thrust_hover_single[2]],
                [0.0, 0.0, dragon.thrust_hover_single[2]],
                [0.0, 0.0, dragon.thrust_hover_single[2]],
                [0.0, 0.0, dragon.thrust_hover_single[2]],
            ]),
            joint_acc_by_name={"gimbal1_roll": 0.0, "joint1_pitch": 0.0},
        )
        print(f"Example u vector (len={len(u_example)}): {np.array2string(u_example, precision=4)}")
        gimbal_q0 = dragon.get_joint_positions_by_name(x0[:robot.model.nq], dragon.gimbal_joint_names)
        print(f"Initial gimbal joint values [rad]: {gimbal_q0}")
        uz_example = dragon.pack_u_with_gimbal_q(u_example, x0[:robot.model.nq])
        print(
            f"Example combined vector [u ; gimbal_q] (len={len(uz_example)}): "
            f"{np.array2string(uz_example, precision=4)}"
        )
        uz_all_joint = dragon.pack_u_with_joint_q(u_example, x0[:robot.model.nq])
        print(
            f"Example combined vector [u ; all_joint_q] (len={len(uz_all_joint)}): "
            f"{np.array2string(uz_all_joint, precision=4)}"
        )
    dragon.configure_gimbal_force_port(
        enabled=config.enable_gimbal_force_port,
        frame=config.gimbal_force_port_frame,
        constant_force=config.gimbal_force_constant,
        callback=build_gimbal_force_callback(config),
    )
    if config.enable_gimbal_force_port:
        print("Gimbal force port enabled")
        print(f"  frame: {config.gimbal_force_port_frame}")
        print(f"  constant [N]:\n{np.array2string(np.asarray(config.gimbal_force_constant), precision=4)}")
        print(
            f"  sine amp [N]:\n{np.array2string(np.asarray(config.gimbal_force_sine_amp), precision=4)}, "
            f"freq={config.gimbal_force_sine_freq_hz:.3f} Hz"
        )
    dragon_integrator = dragon.create_integrator(dragon.create_dynamics([True, True, True, True]))
    ode_data = dragon_integrator.createData()

    # MPC parameters - now using config
    tf = config.nsim * config.dt  # in seconds
    times = np.linspace(0, tf, config.nsim + 1)

    # Target states (global DDP terminal target)
    xdes = x0.copy()
    n_ref_points = int(config.nsim + 1 + max(0, int(config.reference_padding_steps)))

    # Joint global reference (from URDF joints)
    q_joint_ref_global = build_joint_position_reference(
        robot,
        x0[:robot.model.nq],
        config.joint_goal_values if config.enable_joint_goal_reference else {},
        n_ref_points,
    )
    if config.enable_joint_goal_reference and len(q_joint_ref_global) > 0:
        xdes[:robot.model.nq] = q_joint_ref_global[-1].copy()

    # Explicit CoM planning:
    # - absolute CoM path to desired offset
    # - optionally blended with CoM path relative to gimbal1 anchor
    com_start = dragon.com0.copy()
    com_des_abs = com_start + config.com_offset
    com_ref_abs = build_com_reference(com_start, com_des_abs, n_ref_points)

    if config.enable_com_relative_anchor:
        anchor_ref_global, com_ref_anchor, rel_ref_anchor = build_anchor_relative_com_reference(
            robot,
            q_joint_ref_global,
            config.com_anchor_frame_name,
            rel_offset_target=config.com_anchor_rel_offset_target,
        )
        blend = float(np.clip(config.com_anchor_blend, 0.0, 1.0))
        com_ref_global = (1.0 - blend) * com_ref_abs + blend * com_ref_anchor
    else:
        anchor_ref_global = np.zeros((n_ref_points, 3))
        rel_ref_anchor = np.zeros((n_ref_points, 3))
        com_ref_global = com_ref_abs

    com_des = com_ref_global[-1].copy()
    obstacles = config.obstacles if config.enable_obstacle_avoidance else []
    frame_start, frame_start_rot = get_frame_world_pose(
        robot, x0[:robot.model.nq], config.target_frame_name
    )
    frame_goal = frame_start + np.asarray(config.target_frame_offset, dtype=float).reshape(3)
    rpy_off = np.deg2rad(np.asarray(config.target_frame_rpy_offset_deg, dtype=float).reshape(3))
    R_off = pin.rpy.rpyToMatrix(float(rpy_off[0]), float(rpy_off[1]), float(rpy_off[2]))
    frame_goal_rot = frame_start_rot @ R_off
    rpy_start = np.degrees(_safe_matrix_to_rpy(frame_start_rot))
    rpy_goal = np.degrees(_safe_matrix_to_rpy(frame_goal_rot))

    frame_ref_source = "builtin_interp"
    used_external_se3_ref = False
    used_waypoint_ref = False
    waypoint_meta = None
    desired_points = []
    waypoint_xdes_list = []
    waypoint_Rdes_list = []

    if bool(getattr(config, "use_waypoint_reference", False)):
        desired_points = build_waypoints_like_se3_planning(
            num_waypoints=int(getattr(config, "waypoint_num", 2)),
            frame_start=frame_start,
            positions_world=bool(getattr(config, "waypoint_positions_world", True)),
            position_offset=np.asarray(getattr(config, "waypoint_position_offset", np.zeros(3)), dtype=float),
            max_desired_pitch_deg=float(getattr(config, "waypoint_max_desired_pitch_deg", 18.0)),
            pitch_schedule_gain_deg=float(getattr(config, "waypoint_pitch_schedule_gain_deg", 80.0)),
            force_last_upright=bool(getattr(config, "waypoint_force_last_upright", True)),
        )
        waypoint_xdes_list, waypoint_Rdes_list = build_xdes_rdes_from_waypoints(desired_points)
        frame_ref_global, frame_rot_ref_global, waypoint_meta = build_piecewise_frame_reference_from_waypoints(
            frame_start=frame_start,
            frame_start_rot=frame_start_rot,
            desired_points=desired_points,
            n_points=n_ref_points,
            dt=float(config.dt),
        )
        frame_goal = desired_points[-1]["position"].copy()
        frame_goal_rot = desired_points[-1]["rotation"].copy()
        rpy_goal = np.degrees(_safe_matrix_to_rpy(frame_goal_rot))
        used_waypoint_ref = True
        frame_ref_source = "waypoint_piecewise_reference"
    elif bool(getattr(config, "use_external_se3_global_ref", False)):
        try:
            from se3_global_ddp_planner import GlobalDDPConfig as SE3GlobalDDPConfig
            from se3_global_ddp_planner import plan_global_trajectory_ddp as plan_se3_global_ddp

            se3_cfg = SE3GlobalDDPConfig(
                dt=float(config.dt),
                total_time=float(tf),
                mass=float(getattr(config, "external_se3_mass", 4.0)),
                max_iters=int(getattr(config, "external_se3_global_ref_max_iters", 120)),
                start_pos=tuple(float(v) for v in frame_start),
                start_rpy_deg=tuple(float(v) for v in rpy_start),
                goal_pos=tuple(float(v) for v in frame_goal),
                goal_rpy_deg=tuple(float(v) for v in rpy_goal),
            )
            se3_plan = plan_se3_global_ddp(se3_cfg)
            x_ref_se3 = np.asarray(se3_plan["X_ref"], dtype=float)
            frame_ref_global, frame_rot_ref_global = resample_frame_reference_from_se3_states(
                x_ref_se3, n_ref_points
            )
            used_external_se3_ref = True
            frame_ref_source = "external_se3_global_ddp"
        except Exception as e:
            print(f"[Warning] External SE3 global reference failed: {e}; fallback to built-in reference.")

    if (not used_waypoint_ref) and (not used_external_se3_ref):
        if config.enable_head_se3_planner:
            frame_ref_global = build_head_se3_reference_with_collision(
                frame_start,
                frame_goal,
                n_ref_points,
                obstacles=obstacles,
                clearance_extra=config.head_se3_clearance_extra,
                activation_scale=config.head_se3_activation_scale,
                repulsion_gain=config.head_se3_repulsion_gain,
                smooth_weight=config.head_se3_smooth_weight,
                n_iters=config.head_se3_iters,
                max_step=config.head_se3_max_step,
            )
            frame_ref_source = "builtin_head_se3_planner"
        else:
            frame_ref_global = build_frame_reference(
                frame_start, frame_goal, n_ref_points
            )
            frame_ref_source = "builtin_minimum_jerk_interp"
        frame_rot_ref_global = build_frame_rotation_reference(
            frame_start_rot,
            frame_goal_rot,
            n_ref_points,
        )
    print(f"CoM initial: {np.array2string(com_start, precision=4)}")
    print(f"CoM target : {np.array2string(com_des, precision=4)}")
    if config.enable_com_relative_anchor:
        print(
            f"CoM stability anchor: {config.com_anchor_frame_name}, "
            f"blend={config.com_anchor_blend:.2f}, "
            f"rel_offset_target={np.array2string(np.asarray(config.com_anchor_rel_offset_target), precision=4)}"
        )
    print(f"Frame track name : {config.target_frame_name}")
    print(f"Frame start [m]  : {np.array2string(frame_start, precision=4)}")
    print(f"Frame goal [m]   : {np.array2string(frame_goal, precision=4)}")
    print(f"Frame ref source : {frame_ref_source}")
    print(
        "Reference timeline: "
        f"n_ref_points={n_ref_points}, padding={int(config.reference_padding_steps)}"
    )
    print(
        "Frame start RPY [deg]: "
        f"[{rpy_start[0]:.2f}, {rpy_start[1]:.2f}, {rpy_start[2]:.2f}]"
    )
    print(
        "Frame goal  RPY [deg]: "
        f"[{rpy_goal[0]:.2f}, {rpy_goal[1]:.2f}, {rpy_goal[2]:.2f}]"
    )
    if used_waypoint_ref:
        print(
            f"Using multiple shooting method with {len(desired_points)} waypoints"
        )
        if waypoint_meta is not None:
            print(f"  Using specified steps per segment: {waypoint_meta['steps_per_segment']}")
            print(f"  Waypoint stage indices: {waypoint_meta['waypoint_stage_indices']}")
            print(f"  Steps per segment: {waypoint_meta['steps_per_segment']}")
            print(
                f"  Desired arrival times: "
                f"{[round(t, 3) for t in waypoint_meta['desired_arrival_times']]} seconds"
            )
            print(
                f"  Actual arrival times: "
                f"{[f'{t:.3f}' for t in waypoint_meta['actual_arrival_times']]} seconds"
            )
            print(f"  Time step: {float(config.dt):.4f}s (uniform)")
        print("Desired waypoint orientations (RPY, deg):")
        print(
            "  Waypoint position mode: "
            f"{'world' if bool(getattr(config, 'waypoint_positions_world', True)) else 'relative_to_frame_start'}"
        )
        for wi, pt in enumerate(desired_points):
            rpy_wp = np.degrees(_safe_matrix_to_rpy(pt["rotation"]))
            print(
                f"  WP{wi + 1:02d}: "
                f"pos={np.array2string(np.asarray(pt['position']), precision=4)}, "
                f"rpy=[{rpy_wp[0]:.2f}, {rpy_wp[1]:.2f}, {rpy_wp[2]:.2f}]"
            )
        print(
            f"  waypoint targets prepared: xdes_list={len(waypoint_xdes_list)}, "
            f"Rdes_list={len(waypoint_Rdes_list)}"
        )
    if config.enable_joint_goal_reference:
        print(f"Joint goal reference enabled: {len(config.joint_goal_values)} joints")
    print(
        "Whole-body optimization dimensions: "
        f"nx={dragon.space.nx}, nu={dragon.nu} "
        f"(force states=12, joint-acc states={dragon.nu - 12})"
    )
    if (not used_external_se3_ref) and config.enable_head_se3_planner:
        head_clear = compute_frame_path_min_clearance(frame_ref_global, obstacles)
        print(
            "Head SE3 planner: enabled "
            f"(iters={config.head_se3_iters}, min_clearance={head_clear:.4f} m)"
        )
    if len(obstacles) > 0:
        print(f"Obstacle avoidance enabled: {len(obstacles)} spheres")
        for oi, obs in enumerate(obstacles):
            c_obs = np.asarray(obs.get("center", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
            r_obs = float(obs.get("radius", 0.0))
            m_obs = float(obs.get("safety_margin", 0.0))
            print(
                f"  Obstacle#{oi + 1}: center={np.array2string(c_obs, precision=4)}, "
                f"radius={r_obs:.3f}, safety_margin={m_obs:.3f}, safe_radius={r_obs + m_obs:.3f}"
            )
    else:
        print("Obstacle avoidance disabled or obstacle list is empty.")
    body_collision = build_whole_body_collision_config(robot, config, obstacles)
    if body_collision is not None:
        if config.whole_body_use_rod_spheres:
            seg_src = "rod-sphere"
        elif config.whole_body_segments_from_urdf:
            seg_src = "URDF"
        else:
            seg_src = "manual"
        print(
            "Whole-body collision enabled: "
            f"{len(body_collision['segments'])} segments ({seg_src}) vs {len(body_collision['obstacles'])} obstacles"
        )

    # Tune stability-related running costs
    dragon.w_com = config.com_stage_weight * np.eye(3)
    dragon.w_cent_mom = config.cent_mom_weight_scale * dragon.w_cent_mom

    # Create DDP problem:
    # - two-stage mode: solve one global horizon trajectory first
    # - receding mode: solve short horizon and update every step
    if use_two_stage_pipeline:
        if config.global_ddp_horizon is None:
            ddp_horizon = int(config.nsim)
        else:
            ddp_horizon = int(config.global_ddp_horizon)
    else:
        ddp_horizon = int(config.mpc_horizon)
    ddp_horizon = max(1, ddp_horizon)
    print(f"Creating MPC problem with horizon={ddp_horizon}, dt={config.dt}...")
    problem = build_mpc_problem(
        dragon,
        x0,
        xdes,
        com_ref_global,
        frame_ref_global,
        frame_rot_ref_global,
        config.target_frame_name,
        config.target_frame_stage_weight,
        config.target_frame_orientation_stage_weight,
        config.target_frame_terminal_weight,
        config.target_frame_orientation_terminal_weight,
        obstacles,
        config.collision_cost_weight,
        body_collision,
        start_idx=0,
        horizon=ddp_horizon,
        com_terminal_weight=config.com_terminal_weight,
    )

    # Solver configuration - now using config
    solver = aligator.SolverProxDDP(config.tolerance, config.mu_init, verbose=aligator.VerboseLevel.QUIET)
    solver.rollout_type = aligator.ROLLOUT_NONLINEAR
    solver.max_iters = config.initial_max_iters
    solver.sa_strategy = aligator.SA_LINESEARCH_NONMONOTONE
    solver.force_initial_condition = True
    solver.filter.beta = 1e-5
    solver.setup(problem)

    # Initial guess
    xs = [x0.copy() for _ in range(ddp_horizon + 1)]
    us = [dragon.neutral_input.copy() for _ in range(ddp_horizon)]

    if use_two_stage_pipeline:
        print("Running initial global DDP solve...")
    else:
        print("Running initial MPC solve...")
    ok0, xs, us, ddp_status0, ddp_iter_xs0, ddp_iter_vals0 = solve_ddp_with_retry(
        solver, problem, xs, us, dragon, config, x0, horizon=ddp_horizon
    )
    if not ok0:
        print(f"[Warning] Initial DDP solve failed: {ddp_status0}. Continue with safe fallback.")

    global_x_ref = [x.copy() for x in xs]
    global_u_ref = [u.copy() for u in us]
    global_warm_xs = [x.copy() for x in xs]
    global_warm_us = [u.copy() for u in us]

    if use_two_stage_pipeline:
        two_stage_outer_iters = max(1, int(getattr(config, "two_stage_feedback_iters", 1)))
    else:
        two_stage_outer_iters = 1

    ddp_status_hist = []
    X = None
    U = None
    U_nominal = None
    U_port_force_world = None
    U_socp = None
    U_gimbal = None
    U_link = None
    socp_status = []
    socp_sigma_min_hist = []
    socp_cond_hist = []
    socp_collision_active_hist = []
    ddp_iter_solve_history = []
    ddp_iter_record_only_global = bool(getattr(config, "ddp_iter_trajectory_plot_only_global", True))

    def _record_ddp_iter_history(tag, status, iter_xs, iter_values, outer_idx=None, step_idx=None):
        if not bool(getattr(config, "enable_ddp_iter_trajectory_plot", False)):
            return
        if iter_xs is None or len(iter_xs) == 0:
            return
        ddp_iter_solve_history.append(
            {
                "tag": str(tag),
                "status": str(status),
                "outer_idx": None if outer_idx is None else int(outer_idx),
                "step_idx": None if step_idx is None else int(step_idx),
                "iter_xs": iter_xs,
                "iter_values": iter_values if iter_values is not None else [],
            }
        )

    if use_two_stage_pipeline or (not ddp_iter_record_only_global):
        _record_ddp_iter_history(
            "global_initial",
            ddp_status0,
            ddp_iter_xs0,
            ddp_iter_vals0,
            outer_idx=0,
            step_idx=None,
        )

    solver.max_iters = config.max_iters

    for outer_it in range(two_stage_outer_iters):
        if use_two_stage_pipeline:
            print(
                f"\n=== Two-stage Outer Iteration {outer_it + 1}/{two_stage_outer_iters} "
                "(global -> local) ==="
            )
            if outer_it > 0:
                print("Running global DDP refinement with local warm-start (X/U)...")
                ok_g, xs, us, ddp_status_g, ddp_iter_xs_g, ddp_iter_vals_g = solve_ddp_with_retry(
                    solver,
                    problem,
                    global_warm_xs,
                    global_warm_us,
                    dragon,
                    config,
                    x0,
                    horizon=ddp_horizon,
                )
                if not ok_g:
                    print(
                        f"[Warning] Global DDP refinement failed: {ddp_status_g}. "
                        "Continue with safe fallback."
                    )
                if use_two_stage_pipeline or (not ddp_iter_record_only_global):
                    _record_ddp_iter_history(
                        f"global_refine_outer{outer_it + 1}",
                        ddp_status_g,
                        ddp_iter_xs_g,
                        ddp_iter_vals_g,
                        outer_idx=outer_it + 1,
                        step_idx=None,
                    )
                ddp_status0 = ddp_status_g
            ddp_status_hist.append(ddp_status0)
            global_x_ref = [x.copy() for x in xs]
            global_u_ref = [u.copy() for u in us]
            if bool(getattr(config, "global_ref_resample_to_nsim", True)):
                gx_arr = (
                    np.asarray(global_x_ref, dtype=float)
                    if len(global_x_ref) > 0
                    else np.repeat(x0[None, :], 2, axis=0)
                )
                gu_arr = (
                    np.asarray(global_u_ref, dtype=float)
                    if len(global_u_ref) > 0
                    else np.repeat(dragon.neutral_input[None, :], 1, axis=0)
                )
                gx_arr = resample_rows_linear(gx_arr, config.nsim + 1)
                gu_arr = resample_rows_linear(gu_arr, config.nsim)
                global_x_ref = [sanitize_state_vector(xk, dragon, config) for xk in gx_arr]
                global_u_ref = [sanitize_control_vector(uk, dragon, config) for uk in gu_arr]
            else:
                if len(global_u_ref) < config.nsim:
                    u_pad = global_u_ref[-1].copy() if len(global_u_ref) > 0 else dragon.neutral_input.copy()
                    global_u_ref += [u_pad.copy() for _ in range(config.nsim - len(global_u_ref))]
                else:
                    global_u_ref = global_u_ref[:config.nsim]
                if len(global_x_ref) < (config.nsim + 1):
                    x_pad = global_x_ref[-1].copy() if len(global_x_ref) > 0 else x0.copy()
                    global_x_ref += [x_pad.copy() for _ in range(config.nsim + 1 - len(global_x_ref))]
                else:
                    global_x_ref = global_x_ref[:config.nsim + 1]
            print(
                "Global DDP reference ready: "
                f"xs={len(global_x_ref)}, us={len(global_u_ref)} "
                f"(ddp_horizon={ddp_horizon}, nsim={config.nsim})"
            )
        else:
            if outer_it == 0:
                ddp_status_hist = [ddp_status0]

        # Initialize simulation for this rollout
        x_curr = sanitize_state_vector(x0, dragon, config)
        X = np.zeros((config.nsim + 1, dragon.space.nx))
        X[0, :] = x0
        U = np.zeros((config.nsim, dragon.nu))  # applied control (after gimbal-force port)
        U_nominal = np.zeros((config.nsim, dragon.nu))  # raw MPC output
        U_port_force_world = np.zeros((config.nsim, 12))
        U_socp = np.zeros((config.nsim, dragon.nu))
        socp_status = []
        socp_sigma_min_hist = []
        socp_cond_hist = []
        socp_collision_active_hist = []
        socp_base_status_hist = []
        socp_lift_req_hist = []
        socp_lift_used_hist = []
        socp_lift_cap_hist = []
        socp_lift_clip_hist = []
        socp_proj_nom_gap_hist = []
        socp_proj_socp_gap_hist = []
        socp_proj_lift_nom_hist = []
        socp_proj_lift_socp_hist = []
        U_gimbal = np.zeros((config.nsim, len(dragon.gimbal_joint_names)))
        U_link = np.zeros((config.nsim, len(dragon.link_joint_names)))
        f_prev_filter = dragon.neutral_input[:12].copy()
        u_prev_nominal = dragon.neutral_input.copy()
        u_prev_applied = dragon.neutral_input.copy()

        print(f"Starting MPC simulation for {config.nsim} steps...")
        if bool(getattr(config, "print_joint_state", False)):
            q0_now = x_curr[:robot.model.nq]
            com0_now = compute_com_world(dragon.robot, q0_now)
            anchor0_now = get_frame_world_position(dragon.robot, q0_now, config.com_anchor_frame_name)
            rel0_now = com0_now - anchor0_now
            js0 = format_joint_state_snapshot(
                dragon,
                x_curr,
                joint_names=dragon.joint_ctrl_names,
                include_velocity=bool(getattr(config, "print_joint_state_include_velocity", True)),
                max_joints=getattr(config, "print_joint_state_max_joints", None),
            )
            print(
                f"[JointState] step=0/{config.nsim}, "
                f"CoM={np.array2string(com0_now, precision=4)}, "
                f"CoM-anchor={np.array2string(rel0_now, precision=4)}"
            )
            if len(js0) > 0:
                print(f"  {js0}")

        # Main simulation loop
        for i in range(config.nsim):
            start_time = time.time()
            print("current position: ", x_curr[:3])
            if use_two_stage_pipeline:
                preview_steps = max(0, int(getattr(config, "ref_preview_steps", 0)))
                ref_u_idx = min(i, len(global_u_ref) - 1)
                ref_x_idx = min(i + preview_steps, len(global_x_ref) - 1)
                ref_x_idx_next = min(ref_x_idx + 1, len(global_x_ref) - 1)
                ref_r_idx = min(i + 1 + preview_steps, len(com_ref_global) - 1)
                if bool(getattr(config, "ref_use_ddp_pose_targets", False)):
                    q_ref_track = global_x_ref[ref_x_idx][:robot.model.nq]
                    com_ref_track = compute_com_world(dragon.robot, q_ref_track)
                    frame_ref_track = get_frame_world_position(
                        dragon.robot, q_ref_track, config.target_frame_name
                    )
                else:
                    com_ref_track = com_ref_global[ref_r_idx]
                    frame_ref_track = frame_ref_global[ref_r_idx]
                ctrl_input_nominal = apply_reference_feedback_to_control(
                    dragon,
                    x_curr,
                    global_x_ref[ref_x_idx],
                    global_u_ref[ref_u_idx],
                    com_ref_track,
                    frame_ref_track,
                    config,
                )
                x_ref_low_k = global_x_ref[ref_x_idx]
                x_ref_low_next = global_x_ref[ref_x_idx_next]
            else:
                if config.shift_warm_start and len(xs) == config.mpc_horizon + 1 and len(us) == config.mpc_horizon:
                    xs_guess = [x_curr.copy()] + [x.copy() for x in xs[2:]] + [xs[-1].copy()]
                    us_guess = [u.copy() for u in us[1:]] + [us[-1].copy()]
                else:
                    xs_guess = [x_curr.copy() for _ in range(config.mpc_horizon + 1)]
                    us_guess = [dragon.neutral_input.copy() for _ in range(config.mpc_horizon)]

                # Rebuild receding-horizon problem with stage-wise CoM references
                problem = build_mpc_problem(
                    dragon,
                    x_curr,
                    xdes,
                    com_ref_global,
                    frame_ref_global,
                    frame_rot_ref_global,
                    config.target_frame_name,
                    config.target_frame_stage_weight,
                    config.target_frame_orientation_stage_weight,
                    config.target_frame_terminal_weight,
                    config.target_frame_orientation_terminal_weight,
                    obstacles,
                    config.collision_cost_weight,
                    body_collision,
                    start_idx=i,
                    horizon=config.mpc_horizon,
                    com_terminal_weight=config.com_terminal_weight,
                )
                solver.setup(problem)
                ddp_ok, xs, us, ddp_status, ddp_iter_xs_step, ddp_iter_vals_step = solve_ddp_with_retry(
                    solver, problem, xs_guess, us_guess, dragon, config, x_curr, horizon=config.mpc_horizon
                )
                ddp_status_hist.append(ddp_status)
                if not ddp_iter_record_only_global:
                    rec_every = max(1, int(getattr(config, "ddp_iter_receding_log_every", 20)))
                    if (i % rec_every == 0) or (i + 1 == config.nsim):
                        _record_ddp_iter_history(
                            f"receding_step_{i+1}",
                            ddp_status,
                            ddp_iter_xs_step,
                            ddp_iter_vals_step,
                            outer_idx=outer_it + 1,
                            step_idx=i + 1,
                        )
                if not ddp_ok:
                    print(f"[Warning] Step {i + 1}: DDP failed ({ddp_status}), using safe fallback trajectory.")

                # Get control input
                ctrl_input_nominal = us[0].copy()
                x_ref_low_k = xs[0]
                x_ref_low_next = xs[min(1, len(xs) - 1)]

            # Lower-layer joint channel: velocity command -> acceleration control.
            ctrl_input_nominal = apply_lower_joint_velocity_input(
                dragon,
                x_curr,
                x_ref_low_k,
                x_ref_low_next,
                ctrl_input_nominal,
                config,
            )
            ctrl_input_nominal = smooth_nominal_force_command(
                ctrl_input_nominal, u_prev_nominal, config
            )
            u_prev_nominal = ctrl_input_nominal.copy()
            ctrl_input_socp, info_socp = socp_stability_filter_forces(
                dragon,
                x_curr,
                ctrl_input_nominal,
                f_prev_filter,
                config,
                body_collision=body_collision,
            )
            if config.enable_emergency_fallback:
                com_now = compute_com_world(dragon.robot, x_curr[:robot.model.nq])
                vz_now = float(x_curr[robot.model.nq + 2]) if len(x_curr) > robot.model.nq + 2 else 0.0
                raw_socp_status = str(info_socp.get("status", "unknown"))
                socp_ok = raw_socp_status in ("solved", "max_iter")
                risk_fall = (com_now[2] < (config.com_min_height + config.com_height_guard)) and (vz_now < 0.0)
                if (not socp_ok) or risk_fall:
                    ctrl_input_socp = build_emergency_hover_control(dragon, x_curr, config)
                    reason = "socp_fail" if not socp_ok else "com_low_descending"
                    info_socp["socp_status_before_fallback"] = raw_socp_status
                    info_socp["status"] = f"fallback_{reason}"
            base_socp_status = str(
                info_socp.get("socp_status_before_fallback", info_socp.get("status", "unknown"))
            )
            lift_req_now = float(
                info_socp.get("lift_lb_requested", info_socp.get("lift_lb", np.nan))
            )
            lift_used_now = float(
                info_socp.get("lift_lb_used", info_socp.get("lift_lb", np.nan))
            )
            lift_cap_now = float(info_socp.get("lift_cap", np.nan))
            log_socp_now = (i % max(1, int(config.print_socp_admm_every)) == 0)
            if log_socp_now or str(info_socp.get("status", "")).startswith("fallback_"):
                iter_raw = info_socp.get("iter", "N/A")
                try:
                    r_raw = float(info_socp.get("r", np.nan))
                    r_str = f"{r_raw:.2e}" if np.isfinite(r_raw) else "N/A"
                except Exception:
                    r_str = "N/A"
                extra_msg = ""
                if "socp_status_before_fallback" in info_socp:
                    extra_msg = f", base_status={info_socp['socp_status_before_fallback']}"
                if np.isfinite(lift_req_now) and np.isfinite(lift_cap_now):
                    extra_msg += (
                        f", lift_req={lift_req_now:.2f}, "
                        f"lift_cap={lift_cap_now:.2f}, "
                        f"lift_margin={lift_cap_now - lift_req_now:.2f}"
                    )
                if bool(info_socp.get("lift_lb_clipped", False)):
                    try:
                        lift_used = float(info_socp.get("lift_lb_used", np.nan))
                        lift_req = float(info_socp.get("lift_lb_requested", np.nan))
                        lift_clip_str = (
                            f"{lift_used:.2f}/{lift_req:.2f}"
                            if (np.isfinite(lift_used) and np.isfinite(lift_req))
                            else "N/A"
                        )
                    except Exception:
                        lift_clip_str = "N/A"
                    extra_msg += (
                        f", lift_clip={lift_clip_str}"
                    )
                print(
                    "  [SOCP-ADMM] "
                    f"status={info_socp.get('status', 'N/A')}, "
                    f"iter={iter_raw}, r={r_str}, "
                    f"collision_hard_active={info_socp.get('collision_hard_active', 0)}"
                    f"{extra_msg}"
                )
            if not str(info_socp.get("status", "")).startswith("fallback_"):
                ctrl_input_socp = smooth_applied_control_command(
                    dragon, ctrl_input_socp, u_prev_applied, config
                )
            # Saturate joint accelerations for robustness/controllability.
            ctrl_input_socp = clip_joint_accelerations(dragon, ctrl_input_socp, config)
            u_prev_applied = ctrl_input_socp.copy()
            f_prev_filter = ctrl_input_socp[:12].copy()
            socp_status.append(info_socp.get("status", "unknown"))
            socp_sigma_min_hist.append(float(info_socp.get("sigma_min", np.nan)))
            socp_cond_hist.append(float(info_socp.get("cond", np.nan)))
            socp_collision_active_hist.append(int(info_socp.get("collision_hard_active", 0)))
            socp_base_status_hist.append(base_socp_status)
            socp_lift_req_hist.append(lift_req_now)
            socp_lift_used_hist.append(lift_used_now)
            socp_lift_cap_hist.append(lift_cap_now)
            socp_lift_clip_hist.append(1.0 if bool(info_socp.get("lift_lb_clipped", False)) else 0.0)

            # Stability projection diagnostics: distance to local-z feasible projection.
            try:
                f_nom_world = np.asarray(ctrl_input_nominal[:12], dtype=float).reshape(4, 3)
                f_socp_world = np.asarray(ctrl_input_socp[:12], dtype=float).reshape(4, 3)
                f_nom_proj, z_axes_dbg, t_nom_dbg = project_forces_to_local_z_feasible(
                    dragon, x_curr[:robot.model.nq], f_nom_world, config
                )
                f_socp_proj, _, t_socp_dbg = project_forces_to_local_z_feasible(
                    dragon, x_curr[:robot.model.nq], f_socp_world, config
                )
                socp_proj_nom_gap_hist.append(float(np.linalg.norm((f_nom_world - f_nom_proj).reshape(-1))))
                socp_proj_socp_gap_hist.append(float(np.linalg.norm((f_socp_world - f_socp_proj).reshape(-1))))
                z_world_coeff_dbg = np.array([z[2] for z in z_axes_dbg], dtype=float)
                socp_proj_lift_nom_hist.append(float(z_world_coeff_dbg @ t_nom_dbg))
                socp_proj_lift_socp_hist.append(float(z_world_coeff_dbg @ t_socp_dbg))
            except Exception:
                socp_proj_nom_gap_hist.append(np.nan)
                socp_proj_socp_gap_hist.append(np.nan)
                socp_proj_lift_nom_hist.append(np.nan)
                socp_proj_lift_socp_hist.append(np.nan)

            ctrl_input, f_port_world = dragon.apply_gimbal_force_port(
                ctrl_input_socp,
                x_curr[:robot.model.nq],
                t=times[i],
                return_force=True,
            )
            U_nominal[i, :] = ctrl_input_nominal
            U_socp[i, :] = ctrl_input_socp
            U[i, :] = ctrl_input
            U_port_force_world[i, :] = f_port_world.reshape(12)
            u_split = dragon.split_control(ctrl_input)
            if U_gimbal.shape[1] == len(u_split["gimbal"]):
                U_gimbal[i, :] = u_split["gimbal"]
            if U_link.shape[1] == len(u_split["link"]):
                U_link[i, :] = u_split["link"]

            # Print timing information
            iter_time = time.time() - start_time
            print(f"Iteration {i+1}/{config.nsim} - Time: {iter_time:.4f}s")

            # Forward simulation
            if config.use_integrator_rollout:
                dragon_integrator.forward(x_curr, ctrl_input, ode_data)
                x_curr = sanitize_state_vector(ode_data.xnext, dragon, config)
            else:
                x_curr = sanitize_state_vector(xs[1], dragon, config)

            # Store results
            X[i+1, :] = x_curr.copy()
            if bool(getattr(config, "print_joint_state", False)):
                every = max(1, int(getattr(config, "print_joint_state_every", 100)))
                should_log_joint = ((i + 1) % every == 0) or ((i + 1) == config.nsim)
                if should_log_joint:
                    qk_now = x_curr[:robot.model.nq]
                    comk_now = compute_com_world(dragon.robot, qk_now)
                    anchork_now = get_frame_world_position(
                        dragon.robot, qk_now, config.com_anchor_frame_name
                    )
                    relk_now = comk_now - anchork_now
                    jsk = format_joint_state_snapshot(
                        dragon,
                        x_curr,
                        joint_names=dragon.joint_ctrl_names,
                        include_velocity=bool(getattr(config, "print_joint_state_include_velocity", True)),
                        max_joints=getattr(config, "print_joint_state_max_joints", None),
                    )
                    print(
                        f"[JointState] step={i+1}/{config.nsim}, "
                        f"CoM={np.array2string(comk_now, precision=4)}, "
                        f"CoM-anchor={np.array2string(relk_now, precision=4)}"
                    )
                    if len(jsk) > 0:
                        print(f"  {jsk}")

            # Update for next iteration
            if viz is not None and bool(getattr(config, "visualize_online", False)):
                vis_stride = max(1, int(getattr(config, "visualize_online_stride", 5)))
                if ((i + 1) % vis_stride == 0) or ((i + 1) == config.nsim):
                    try:
                        viz.display(x_curr[:robot.model.nq])
                    except Exception:
                        pass

        if use_two_stage_pipeline and outer_it < (two_stage_outer_iters - 1):
            if bool(getattr(config, "two_stage_warmstart_from_local", True)):
                try:
                    use_socp_u = bool(getattr(config, "two_stage_warmstart_use_socp_control", True))
                    u_rollout_ws = U_socp if use_socp_u else U_nominal
                    global_warm_xs, global_warm_us = build_ddp_warm_start_from_local_rollout(
                        X, u_rollout_ws, ddp_horizon, dragon, config
                    )
                    global_warm_xs[0] = sanitize_state_vector(x0, dragon, config)
                    print(
                        "[Two-stage] Warm-start prepared from local rollout: "
                        f"xs={len(global_warm_xs)}, us={len(global_warm_us)}, "
                        f"u_source={'socp' if use_socp_u else 'nominal'}"
                    )
                except Exception as e:
                    print(f"[Warning] Failed to build local->global warm-start: {e}")
            else:
                global_warm_xs = [x.copy() for x in xs]
                global_warm_us = [u.copy() for u in us]

    print("Simulation completed!")
    print(f"Final config: {X[-1, :robot.model.nq]}")
    print(f"Final velocity: {X[-1, robot.model.nq:]}")
    if len(ddp_status_hist) > 0:
        ddp_fail = sum(1 for s in ddp_status_hist if str(s).startswith("failed:"))
        if use_two_stage_pipeline:
            print(
                "DDP solve status (global plan): "
                f"failures={ddp_fail}/{len(ddp_status_hist)} "
                f"({100.0 * ddp_fail / max(len(ddp_status_hist), 1):.1f}%)"
            )
        else:
            print(
                "DDP solve status: "
                f"failures={ddp_fail}/{len(ddp_status_hist)} "
                f"({100.0 * ddp_fail / max(len(ddp_status_hist), 1):.1f}%)"
            )
    if len(socp_status) > 0:
        solved_count = sum(1 for s in socp_status if s in ("solved", "max_iter"))
        fallback_count = sum(1 for s in socp_status if str(s).startswith("fallback_"))
        insufficient_upward_count = sum(
            1 for s in socp_base_status_hist if str(s) == "insufficient_upward_authority"
        )
        print(
            f"Low-level SOCP status: solved/max_iter {solved_count}/{len(socp_status)} "
            f"({100.0 * solved_count / max(len(socp_status), 1):.1f}%)"
        )
        if fallback_count > 0:
            print(f"Emergency fallback triggered: {fallback_count} steps")
        if insufficient_upward_count > 0:
            print(
                "SOCP base status insufficient_upward_authority: "
                f"{insufficient_upward_count}/{len(socp_status)} steps"
            )
        lift_req_arr = np.asarray(socp_lift_req_hist, dtype=float)
        lift_cap_arr = np.asarray(socp_lift_cap_hist, dtype=float)
        valid_lift = np.isfinite(lift_req_arr) & np.isfinite(lift_cap_arr)
        if np.any(valid_lift):
            lift_margin_arr = lift_cap_arr[valid_lift] - lift_req_arr[valid_lift]
            print(
                "Lift feasibility margin (cap - req) [N]: "
                f"mean={np.mean(lift_margin_arr):.3f}, "
                f"min={np.min(lift_margin_arr):.3f}, "
                f"max={np.max(lift_margin_arr):.3f}"
            )
    if len(socp_sigma_min_hist) > 0:
        sigma_arr = np.asarray(socp_sigma_min_hist, dtype=float)
        cond_arr = np.asarray(socp_cond_hist, dtype=float)
        n_active = int(np.sum(np.asarray(socp_collision_active_hist) > 0))
        sigma_f = sigma_arr[np.isfinite(sigma_arr)]
        cond_f = cond_arr[np.isfinite(cond_arr)]
        sigma_mean = float(np.mean(sigma_f)) if sigma_f.size > 0 else np.nan
        sigma_min = float(np.min(sigma_f)) if sigma_f.size > 0 else np.nan
        cond_mean = float(np.mean(cond_f)) if cond_f.size > 0 else np.nan
        cond_max = float(np.max(cond_f)) if cond_f.size > 0 else np.nan
        print(
            "Control authority (thrust local-z directions): "
            f"sigma_min mean={sigma_mean:.4e}, min={sigma_min:.4e}; "
            f"cond mean={cond_mean:.2f}, max={cond_max:.2f}"
        )
        if config.enable_socp_hard_collision:
            print(
                "SOCP hard collision constraints: "
                f"active_steps={n_active}/{len(socp_collision_active_hist)}, "
                f"max_active_per_step={int(np.max(socp_collision_active_hist)) if len(socp_collision_active_hist) > 0 else 0}"
            )
    if len(socp_proj_nom_gap_hist) > 0:
        proj_nom_arr = np.asarray(socp_proj_nom_gap_hist, dtype=float)
        proj_socp_arr = np.asarray(socp_proj_socp_gap_hist, dtype=float)
        if np.any(np.isfinite(proj_nom_arr)):
            print(
                "Force projection gap ||f - P_localz(f)|| [N]: "
                f"nominal mean={np.nanmean(proj_nom_arr):.3f}, "
                f"socp mean={np.nanmean(proj_socp_arr):.3f}"
            )
    if config.enable_gimbal_force_port:
        port_norm = np.linalg.norm(U_port_force_world.reshape(config.nsim, 4, 3), axis=2)
        print(
            "Gimbal force port magnitude stats [N]: "
            f"mean={port_norm.mean():.4f}, max={port_norm.max():.4f}"
        )

    # Plot results
    print("Plotting results...")
    if bool(getattr(config, "enable_ddp_iter_trajectory_plot", False)):
        print(
            "DDP iter trajectory bundles captured: "
            f"{len(ddp_iter_solve_history)} solve(s)"
        )
        if len(ddp_iter_solve_history) > 0:
            plot_ddp_iteration_trajectory_history(
                ddp_iter_solve_history,
                config,
                obstacles=obstacles,
            )
    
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

    if config.enable_gimbal_force_port:
        fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
        fig.suptitle('External Force Port at Gimbal Ends (World Frame)')
        for i in range(4):
            f_i = U_port_force_world[:, 3 * i:3 * i + 3]
            axes[i].plot(times[:-1], f_i[:, 0], label='Fx_port')
            axes[i].plot(times[:-1], f_i[:, 1], label='Fy_port')
            axes[i].plot(times[:-1], f_i[:, 2], label='Fz_port')
            axes[i].set_ylabel(f'Port {i+1} [N]')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend(fontsize=8, ncol=3)
        axes[-1].set_xlabel('Time [s]')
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
    com_ref_plot = com_ref_global[:config.nsim + 1]
    q_ref_plot = resample_rows_linear(np.asarray(q_joint_ref_global, dtype=float), config.nsim + 1)

    # Joint-motion diagnostics for controlled multi-link joints.
    joint_delta_report = []
    for jname in dragon.joint_ctrl_names:
        if jname not in dragon.joint_name_to_q_index:
            continue
        q_idx = int(dragon.joint_name_to_q_index[jname])
        if q_idx < 0 or q_idx >= q_trajectory.shape[1]:
            continue
        dq_final = float(q_trajectory[-1, q_idx] - q_trajectory[0, q_idx])
        dq_peak = float(np.max(np.abs(q_trajectory[:, q_idx] - q_trajectory[0, q_idx])))
        dq_ref_final = float(q_ref_plot[-1, q_idx] - q_ref_plot[0, q_idx])
        joint_delta_report.append((jname, dq_final, dq_peak, dq_ref_final))
    if len(joint_delta_report) > 0:
        print("Controlled-joint motion summary [rad]:")
        for jname, dq_final, dq_peak, dq_ref_final in joint_delta_report:
            q_idx = int(dragon.joint_name_to_q_index[jname])
            q_start = float(q_trajectory[0, q_idx])
            q_end = float(q_trajectory[-1, q_idx])
            q_ref_end = float(q_ref_plot[-1, q_idx])
            print(
                f"  {jname}: q0={q_start:+.4f}, qT={q_end:+.4f}, qRefT={q_ref_end:+.4f}, "
                f"actual_final_delta={dq_final:+.4f}, actual_peak_delta={dq_peak:.4f}, "
                f"ref_final_delta={dq_ref_final:+.4f}"
            )

    # CoM tracking/stability diagnostics
    com_err = com_trajectory - com_ref_plot
    com_err_norm = np.linalg.norm(com_err, axis=1)
    com_vel = np.diff(com_trajectory, axis=0) / config.dt
    com_acc = np.diff(com_vel, axis=0) / config.dt
    vel_norm = np.linalg.norm(com_vel, axis=1) if com_vel.size > 0 else np.array([0.0])
    acc_norm = np.linalg.norm(com_acc, axis=1) if com_acc.size > 0 else np.array([0.0])
    print(
        f"CoM tracking error: mean={com_err_norm.mean():.4f} m, "
        f"max={com_err_norm.max():.4f} m, final={com_err_norm[-1]:.4f} m"
    )
    print(
        f"CoM stability metrics: max|v_com|={vel_norm.max():.4f} m/s, "
        f"max|a_com|={acc_norm.max():.4f} m/s^2"
    )
    if vel_norm.max() > config.com_max_speed:
        print(f"[Warning] CoM max speed exceeds limit {config.com_max_speed:.2f} m/s")
    if acc_norm.max() > config.com_max_acc:
        print(f"[Warning] CoM max acceleration exceeds limit {config.com_max_acc:.2f} m/s^2")
    # 6D CoG balance proxy: centroidal momentum norm
    cent_mom = np.zeros((config.nsim + 1, 6))
    for k in range(config.nsim + 1):
        qk = X[k, :robot.model.nq]
        vk = X[k, robot.model.nq:robot.model.nq + robot.model.nv]
        pin.ccrba(robot.model, robot.data, qk, vk)
        cent_mom[k, :] = robot.data.hg.vector
    cent_mom_norm = np.linalg.norm(cent_mom, axis=1)
    print(
        f"Centroidal momentum |h|: mean={cent_mom_norm.mean():.4f}, "
        f"max={cent_mom_norm.max():.4f}, final={cent_mom_norm[-1]:.4f}"
    )

    # CoM relative to anchor frame (default: first gimbal root module).
    anchor_traj = np.zeros((config.nsim + 1, 3))
    for k in range(config.nsim + 1):
        anchor_traj[k] = get_frame_world_position(robot, q_trajectory[k], config.com_anchor_frame_name)
    com_rel_anchor_actual = com_trajectory - anchor_traj
    rel_ref_anchor_plot = resample_rows_linear(np.asarray(rel_ref_anchor, dtype=float), config.nsim + 1)
    com_rel_anchor_err = com_rel_anchor_actual - rel_ref_anchor_plot
    com_rel_anchor_err_norm = np.linalg.norm(com_rel_anchor_err, axis=1)
    print(
        f"CoM relative-to-anchor error ({config.com_anchor_frame_name}): "
        f"mean={com_rel_anchor_err_norm.mean():.4f} m, "
        f"max={com_rel_anchor_err_norm.max():.4f} m, "
        f"final={com_rel_anchor_err_norm[-1]:.4f} m"
    )

    # Tracked frame trajectory diagnostics
    frame_ref_plot = frame_ref_global[:config.nsim + 1]
    frame_rot_ref_plot = frame_rot_ref_global[:config.nsim + 1]
    frame_traj = np.zeros_like(frame_ref_plot)
    frame_rot_traj = np.zeros((config.nsim + 1, 3, 3))
    for k in range(config.nsim + 1):
        p_k, R_k = get_frame_world_pose(robot, q_trajectory[k], config.target_frame_name)
        frame_traj[k] = p_k
        frame_rot_traj[k] = R_k
    frame_err = frame_traj - frame_ref_plot
    frame_err_norm = np.linalg.norm(frame_err, axis=1)
    print(
        f"Frame tracking error ({config.target_frame_name}): "
        f"mean={frame_err_norm.mean():.4f} m, "
        f"max={frame_err_norm.max():.4f} m, final={frame_err_norm[-1]:.4f} m"
    )
    frame_rot_err = np.zeros(config.nsim + 1)
    for k in range(config.nsim + 1):
        R_err = frame_rot_ref_plot[k].T @ frame_rot_traj[k]
        try:
            frame_rot_err[k] = np.linalg.norm(pin.log3(R_err))
        except Exception:
            frame_rot_err[k] = 0.0
    print(
        f"Frame orientation tracking error ({config.target_frame_name}): "
        f"mean={np.degrees(frame_rot_err).mean():.2f} deg, "
        f"max={np.degrees(frame_rot_err).max():.2f} deg, "
        f"final={np.degrees(frame_rot_err[-1]):.2f} deg"
    )
    if len(obstacles) > 0:
        min_clearance = np.inf
        for p in frame_traj:
            for obs in obstacles:
                c = np.asarray(obs["center"], dtype=float)
                r_safe = float(obs["radius"]) + float(obs.get("safety_margin", 0.0))
                clearance = float(np.linalg.norm(p - c) - r_safe)
                min_clearance = min(min_clearance, clearance)
        print(f"Frame-obstacle minimum clearance: {min_clearance:.4f} m")

    body_collision_stats = compute_whole_body_collision_stats(robot, q_trajectory, body_collision)
    if body_collision is not None:
        min_body_clear = body_collision_stats["min_clearance"]
        n_pen = body_collision_stats["num_penetration"]
        print(f"Whole-body obstacle minimum clearance: {min_body_clear:.4f} m")
        if n_pen > 0:
            worst = body_collision_stats["worst"]
            print(
                "[Warning] Whole-body collision penetration detected: "
                f"{n_pen} samples, worst={worst['clearance']:.4f} m "
                f"at step={worst['step']} on segment "
                f"{worst['start_frame']}->{worst['end_frame']} vs obstacle #{worst['obstacle_index'] + 1}"
            )
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 6))
    fig.suptitle('Center of Mass Trajectory')
    
    labels = ['X', 'Y', 'Z']
    colors = ['b', 'r', 'g']
    
    for i in range(3):
        axes[i].plot(times, com_trajectory[:, i], colors[i], label=f'CoM {labels[i]}')
        axes[i].plot(
            times, com_ref_plot[:, i], color=colors[i], linestyle='--', alpha=0.8,
            label=f'Ref {labels[i]}'
        )
        axes[i].set_ylabel(f'CoM {labels[i]} [m]')
        axes[i].legend()
        axes[i].grid(True)
    
    axes[-1].set_xlabel('Time [s]')
    plt.tight_layout()

    if bool(getattr(config, "plot_com_anchor_relative", True)):
        fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
        fig.suptitle(f"CoM Relative To Anchor: {config.com_anchor_frame_name}")
        rel_labels = ["dX", "dY", "dZ"]
        for j in range(3):
            axes[j].plot(times, com_rel_anchor_actual[:, j], label="Actual")
            axes[j].plot(times, rel_ref_anchor_plot[:, j], "--", label="Ref")
            axes[j].set_ylabel(f"{rel_labels[j]} [m]")
            axes[j].grid(True, alpha=0.3)
            axes[j].legend(fontsize=8)
        axes[-1].set_xlabel("Time [s]")
        plt.tight_layout()

        fig, ax = plt.subplots(1, 1, figsize=(10, 3.2))
        ax.plot(times, com_rel_anchor_err_norm, color="tab:red")
        ax.set_title("CoM Relative-to-Anchor Error Norm")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Error [m]")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

    if bool(getattr(config, "plot_joint_q_tracking", True)):
        fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
        fig.suptitle("Controlled Joint Position Tracking (q): Actual vs Global Ref")

        for jname in dragon.gimbal_joint_names:
            if jname not in dragon.joint_name_to_q_index:
                continue
            q_idx = int(dragon.joint_name_to_q_index[jname])
            axes[0].plot(times, q_trajectory[:, q_idx], linewidth=1.2, label=f"{jname} act")
            axes[0].plot(times, q_ref_plot[:, q_idx], "--", linewidth=1.0, alpha=0.75, label=f"{jname} ref")
        axes[0].set_ylabel("Gimbal q [rad]")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(ncol=2, fontsize=8)

        for jname in dragon.link_joint_names:
            if jname not in dragon.joint_name_to_q_index:
                continue
            q_idx = int(dragon.joint_name_to_q_index[jname])
            axes[1].plot(times, q_trajectory[:, q_idx], linewidth=1.2, label=f"{jname} act")
            axes[1].plot(times, q_ref_plot[:, q_idx], "--", linewidth=1.0, alpha=0.75, label=f"{jname} ref")
        axes[1].set_ylabel("Link q [rad]")
        axes[1].set_xlabel("Time [s]")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(ncol=2, fontsize=8)
        plt.tight_layout()

    if bool(getattr(config, "plot_socp_projection_diagnostics", True)):
        lift_req_arr = np.asarray(socp_lift_req_hist, dtype=float)
        lift_used_arr = np.asarray(socp_lift_used_hist, dtype=float)
        lift_cap_arr = np.asarray(socp_lift_cap_hist, dtype=float)
        proj_nom_arr = np.asarray(socp_proj_nom_gap_hist, dtype=float)
        proj_socp_arr = np.asarray(socp_proj_socp_gap_hist, dtype=float)
        proj_lift_nom_arr = np.asarray(socp_proj_lift_nom_hist, dtype=float)
        proj_lift_socp_arr = np.asarray(socp_proj_lift_socp_hist, dtype=float)

        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        fig.suptitle("SOCP / Local-z Projection Stability Diagnostics")
        axes[0].plot(t_u, proj_nom_arr, label="||f_nom - P_localz(f_nom)||")
        axes[0].plot(t_u, proj_socp_arr, label="||f_socp - P_localz(f_socp)||")
        axes[0].set_ylabel("Projection gap [N]")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)

        axes[1].plot(t_u, lift_req_arr, label="lift_req")
        axes[1].plot(t_u, lift_used_arr, label="lift_used")
        axes[1].plot(t_u, lift_cap_arr, label="lift_cap")
        axes[1].plot(t_u, proj_lift_nom_arr, "--", linewidth=1.0, label="proj_lift_nom")
        axes[1].plot(t_u, proj_lift_socp_arr, "--", linewidth=1.0, label="proj_lift_socp")
        axes[1].set_ylabel("Lift [N]")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(ncol=3, fontsize=8)

        fallback_flag = np.array([1.0 if str(s).startswith("fallback_") else 0.0 for s in socp_status], dtype=float)
        insufficient_flag = np.array(
            [1.0 if str(s) == "insufficient_upward_authority" else 0.0 for s in socp_base_status_hist],
            dtype=float,
        )
        collision_active_arr = np.asarray(socp_collision_active_hist, dtype=float)
        lift_clip_arr = np.asarray(socp_lift_clip_hist, dtype=float)
        axes[2].plot(t_u, fallback_flag, label="fallback_flag")
        axes[2].plot(t_u, insufficient_flag, label="insufficient_upward_flag")
        axes[2].plot(t_u, lift_clip_arr, label="lift_clip_flag")
        axes[2].plot(t_u, collision_active_arr, label="collision_hard_active")
        axes[2].set_ylabel("Flags / count")
        axes[2].set_xlabel("Time [s]")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(ncol=4, fontsize=8)
        plt.tight_layout()

    fig, axes = plt.subplots(3, 1, figsize=(10, 6))
    fig.suptitle(f'Frame Tracking: {config.target_frame_name}')
    labels = ['X', 'Y', 'Z']
    for i in range(3):
        axes[i].plot(times, frame_traj[:, i], label=f'Actual {labels[i]}')
        axes[i].plot(times, frame_ref_plot[:, i], '--', label=f'Ref {labels[i]}')
        axes[i].set_ylabel(f'{labels[i]} [m]')
        axes[i].grid(True, alpha=0.3)
        axes[i].legend()
    axes[-1].set_xlabel('Time [s]')
    plt.tight_layout()

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
    fig.suptitle(f'Frame Orientation Tracking: {config.target_frame_name}')
    rpy_ref = np.degrees(np.array([_safe_matrix_to_rpy(R) for R in frame_rot_ref_plot]))
    rpy_act = np.degrees(np.array([_safe_matrix_to_rpy(R) for R in frame_rot_traj]))
    rpy_labels = ["Roll", "Pitch", "Yaw"]
    for j in range(3):
        axes[0, j].plot(times, rpy_act[:, j], label='Actual')
        axes[0, j].plot(times, rpy_ref[:, j], '--', label='Ref')
        axes[0, j].set_ylabel(f'{rpy_labels[j]} [deg]')
        axes[0, j].grid(True, alpha=0.3)
        axes[0, j].legend(fontsize=8)
        axes[1, j].plot(times, rpy_act[:, j] - rpy_ref[:, j], color='tab:red')
        axes[1, j].set_ylabel(f'{rpy_labels[j]} Err [deg]')
        axes[1, j].set_xlabel('Time [s]')
        axes[1, j].grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Plot 3D center of mass trajectory
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot trajectory
    ax.plot(com_trajectory[:, 0], com_trajectory[:, 1], com_trajectory[:, 2], 'b-', linewidth=2, label='CoM Trajectory')
    ax.plot(
        com_ref_plot[:, 0], com_ref_plot[:, 1], com_ref_plot[:, 2],
        'k--', linewidth=1.5, alpha=0.8, label='CoM Reference'
    )
    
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
    set_axes_equal_3d(ax, np.vstack([com_trajectory, com_ref_plot, com_des[None, :]]))
    plt.tight_layout()

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(frame_traj[:, 0], frame_traj[:, 1], frame_traj[:, 2], 'b-', linewidth=2, label='Frame Trajectory')
    ax.plot(frame_ref_plot[:, 0], frame_ref_plot[:, 1], frame_ref_plot[:, 2], 'k--', linewidth=1.5, label='Frame Reference')
    ax.scatter(frame_traj[0, 0], frame_traj[0, 1], frame_traj[0, 2], c='green', s=80, marker='o', label='Start')
    ax.scatter(frame_traj[-1, 0], frame_traj[-1, 1], frame_traj[-1, 2], c='red', s=80, marker='s', label='End')
    body_plot_points = []
    if body_collision is not None:
        seg_defs = body_collision["segments"]
        stride = max(1, int(config.whole_body_plot_stride))
        sample_ids = list(range(0, config.nsim + 1, stride))
        if sample_ids[-1] != config.nsim:
            sample_ids.append(config.nsim)
        for k in sample_ids[1:-1]:
            segs_k = draw_body_segments(
                ax, robot, q_trajectory[k], seg_defs,
                color='gray', linewidth=1.0, alpha=0.20
            )
            for seg in segs_k:
                body_plot_points.append(seg["p0"])
                body_plot_points.append(seg["p1"])
        segs_start = draw_body_segments(
            ax, robot, q_trajectory[0], seg_defs,
            color='green', linewidth=2.2, alpha=0.90, label='Body Links @ Start'
        )
        segs_end = draw_body_segments(
            ax, robot, q_trajectory[-1], seg_defs,
            color='magenta', linewidth=2.2, alpha=0.90, label='Body Links @ End'
        )
        for seg in segs_start + segs_end:
            body_plot_points.append(seg["p0"])
            body_plot_points.append(seg["p1"])

    if len(obstacles) > 0:
        uu = np.linspace(0, 2 * np.pi, 20)
        vv = np.linspace(0, np.pi, 20)
        for oi, obs in enumerate(obstacles):
            c = np.asarray(obs["center"], dtype=float)
            r = float(obs["radius"])
            rs = r + float(obs.get("safety_margin", 0.0))
            x = c[0] + r * np.outer(np.cos(uu), np.sin(vv))
            y = c[1] + r * np.outer(np.sin(uu), np.sin(vv))
            z = c[2] + r * np.outer(np.ones_like(uu), np.cos(vv))
            xs = c[0] + rs * np.outer(np.cos(uu), np.sin(vv))
            ys = c[1] + rs * np.outer(np.sin(uu), np.sin(vv))
            zs = c[2] + rs * np.outer(np.ones_like(uu), np.cos(vv))
            ax.plot_surface(xs, ys, zs, alpha=0.15, color='yellow', edgecolor='none')
            ax.plot_surface(x, y, z, alpha=0.25, color='red', edgecolor='none', label='Obstacle' if oi == 0 else None)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title(f'3D Frame Tracking: {config.target_frame_name}')
    ax.grid(True)
    ax.legend()
    pts = [frame_traj, frame_ref_plot]
    if len(body_plot_points) > 0:
        pts.append(np.asarray(body_plot_points, dtype=float))
    if len(obstacles) > 0:
        for obs in obstacles:
            c = np.asarray(obs["center"], dtype=float)
            rs = float(obs["radius"]) + float(obs.get("safety_margin", 0.0))
            pts.append(np.vstack([c - rs, c + rs]))
    set_axes_equal_3d(ax, np.vstack(pts))
    plt.tight_layout()

    # Plot whole UAV skeleton (4 straight links) along trajectory snapshots
    if body_collision is not None:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(
            frame_traj[:, 0], frame_traj[:, 1], frame_traj[:, 2],
            'k--', linewidth=1.4, alpha=0.75, label='Tracked Frame Path'
        )

        if len(obstacles) > 0:
            uu = np.linspace(0, 2 * np.pi, 20)
            vv = np.linspace(0, np.pi, 20)
            for oi, obs in enumerate(obstacles):
                c = np.asarray(obs["center"], dtype=float)
                r = float(obs["radius"])
                rs = r + float(obs.get("safety_margin", 0.0))
                x = c[0] + r * np.outer(np.cos(uu), np.sin(vv))
                y = c[1] + r * np.outer(np.sin(uu), np.sin(vv))
                z = c[2] + r * np.outer(np.ones_like(uu), np.cos(vv))
                xs = c[0] + rs * np.outer(np.cos(uu), np.sin(vv))
                ys = c[1] + rs * np.outer(np.sin(uu), np.sin(vv))
                zs = c[2] + rs * np.outer(np.ones_like(uu), np.cos(vv))
                ax.plot_surface(xs, ys, zs, alpha=0.15, color='yellow', edgecolor='none')
                ax.plot_surface(
                    x, y, z,
                    alpha=0.25, color='red', edgecolor='none',
                    label='Obstacle' if oi == 0 else None
                )

        seg_defs = body_collision["segments"]
        ns = min(8, config.nsim + 1)
        sample_ids = np.linspace(0, config.nsim, num=ns, dtype=int)
        cmap = plt.cm.viridis
        body_pts = []
        for j, k in enumerate(sample_ids):
            ratio = 0.0 if ns <= 1 else j / (ns - 1)
            color = cmap(ratio)
            lbl = None
            if j == 0:
                lbl = "Body Links @ Start"
            elif j == ns - 1:
                lbl = "Body Links @ End"
            segs_k = draw_body_segments(
                ax, robot, q_trajectory[k], seg_defs,
                color=color, linewidth=2.0 if j in (0, ns - 1) else 1.4,
                alpha=0.85 if j in (0, ns - 1) else 0.35,
                label=lbl,
            )
            for seg in segs_k:
                body_pts.append(seg["p0"])
                body_pts.append(seg["p1"])

        ax.scatter(
            frame_traj[0, 0], frame_traj[0, 1], frame_traj[0, 2],
            c='green', s=80, marker='o', label='Frame Start'
        )
        ax.scatter(
            frame_traj[-1, 0], frame_traj[-1, 1], frame_traj[-1, 2],
            c='blue', s=80, marker='s', label='Frame End'
        )
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        ax.set_zlabel('Z [m]')
        ax.set_title('Whole UAV (4-Line-Link Approx) Snapshots')
        ax.grid(True)
        ax.legend()

        pts = [frame_traj]
        if len(body_pts) > 0:
            pts.append(np.asarray(body_pts, dtype=float))
        if len(obstacles) > 0:
            for obs in obstacles:
                c = np.asarray(obs["center"], dtype=float)
                rs = float(obs["radius"]) + float(obs.get("safety_margin", 0.0))
                pts.append(np.vstack([c - rs, c + rs]))
        set_axes_equal_3d(ax, np.vstack(pts))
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

    # Plot URDF TF trajectories and transform changes
    if config.enable_tf_plots:
        tf_data, valid_tf_frames, missing_tf_frames = compute_tf_trajectories(
            robot, q_trajectory, config.tf_frames_to_plot
        )
        if len(missing_tf_frames) > 0:
            print(f"[TF] Missing frames skipped: {missing_tf_frames}")
        if len(valid_tf_frames) > 0:
            max_tf = max(1, int(config.tf_max_frames))
            plot_tf_frames = valid_tf_frames[:max_tf]
            if len(valid_tf_frames) > max_tf:
                print(
                    f"[TF] Plotting first {max_tf}/{len(valid_tf_frames)} frames: "
                    f"{plot_tf_frames}"
                )
            else:
                print(f"[TF] Plotting frames: {plot_tf_frames}")

            # 1) Delta translation / delta rotation versus time
            fig_tf_delta, axes_tf_delta = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
            fig_tf_delta.suptitle("URDF TF Change Over Time")
            for fname in plot_tf_frames:
                axes_tf_delta[0].plot(
                    times, tf_data[fname]["trans_delta"], linewidth=1.3, label=fname
                )
                axes_tf_delta[1].plot(
                    times, tf_data[fname]["rot_delta_deg"], linewidth=1.3, label=fname
                )
            axes_tf_delta[0].set_ylabel("||p(t)-p(0)|| [m]")
            axes_tf_delta[1].set_ylabel("angle(R(0)^T R(t)) [deg]")
            axes_tf_delta[1].set_xlabel("Time [s]")
            axes_tf_delta[0].grid(True, alpha=0.3)
            axes_tf_delta[1].grid(True, alpha=0.3)
            axes_tf_delta[0].legend(ncol=2, fontsize=8)
            axes_tf_delta[1].legend(ncol=2, fontsize=8)
            plt.tight_layout()

            # 2) 3D TF path for selected frames
            fig_tf_3d = plt.figure(figsize=(11, 8))
            ax_tf_3d = fig_tf_3d.add_subplot(111, projection='3d')
            all_tf_pts = []
            for fname in plot_tf_frames:
                pos = tf_data[fname]["pos"]
                ax_tf_3d.plot(pos[:, 0], pos[:, 1], pos[:, 2], linewidth=1.6, label=fname)
                ax_tf_3d.scatter(pos[0, 0], pos[0, 1], pos[0, 2], s=20, c='green', alpha=0.8)
                ax_tf_3d.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], s=20, c='red', alpha=0.8)
                all_tf_pts.append(pos)
            ax_tf_3d.set_xlabel("X [m]")
            ax_tf_3d.set_ylabel("Y [m]")
            ax_tf_3d.set_zlabel("Z [m]")
            ax_tf_3d.set_title("URDF TF Trajectories (Selected Frames)")
            ax_tf_3d.grid(True, alpha=0.3)
            ax_tf_3d.legend(ncol=2, fontsize=8)
            if len(all_tf_pts) > 0:
                set_axes_equal_3d(ax_tf_3d, np.vstack(all_tf_pts))
            plt.tight_layout()

            # 3) Detailed XYZ + RPY for one key frame
            detail_frame = (
                config.target_frame_name
                if config.target_frame_name in tf_data
                else plot_tf_frames[0]
            )
            fig_tf_detail, axes_tf_detail = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
            fig_tf_detail.suptitle(f"TF Detail: {detail_frame}")
            pos_det = tf_data[detail_frame]["pos"]
            rpy_det_deg = np.degrees(tf_data[detail_frame]["rpy"])
            xyz_labels = ["X", "Y", "Z"]
            rpy_labels = ["Roll", "Pitch", "Yaw"]
            for j in range(3):
                axes_tf_detail[0, j].plot(times, pos_det[:, j], linewidth=1.5)
                axes_tf_detail[0, j].set_ylabel(f"{xyz_labels[j]} [m]")
                axes_tf_detail[0, j].grid(True, alpha=0.3)
                axes_tf_detail[1, j].plot(times, rpy_det_deg[:, j], linewidth=1.5)
                axes_tf_detail[1, j].set_ylabel(f"{rpy_labels[j]} [deg]")
                axes_tf_detail[1, j].set_xlabel("Time [s]")
                axes_tf_detail[1, j].grid(True, alpha=0.3)
            plt.tight_layout()

            # 4) Snapshot axes (TF triads) for base + tracked frame
            snapshot_frames = []
            for cand in ("fc_link", detail_frame):
                if cand in tf_data and cand not in snapshot_frames:
                    snapshot_frames.append(cand)
            if len(snapshot_frames) == 0:
                snapshot_frames = [plot_tf_frames[0]]

            fig_tf_axes = plt.figure(figsize=(11, 8))
            ax_tf_axes = fig_tf_axes.add_subplot(111, projection='3d')
            ns = max(2, int(config.tf_snapshot_count))
            sample_ids = np.linspace(0, len(times) - 1, num=ns, dtype=int)
            pts_axes = []
            for sidx, k in enumerate(sample_ids):
                alpha = 0.25 + 0.75 * (sidx / max(ns - 1, 1))
                for fname in snapshot_frames:
                    p = tf_data[fname]["pos"][k]
                    R = tf_data[fname]["R"][k]
                    draw_tf_axes(
                        ax_tf_axes,
                        p,
                        R,
                        axis_scale=float(config.tf_axis_scale),
                        alpha=float(alpha),
                        linewidth=1.1 if sidx < ns - 1 else 1.8,
                    )
                    pts_axes.append(p)
            for fname in snapshot_frames:
                pos = tf_data[fname]["pos"]
                ax_tf_axes.plot(
                    pos[:, 0], pos[:, 1], pos[:, 2], linestyle='--', linewidth=1.1, label=fname
                )
                pts_axes.append(pos)
            ax_tf_axes.set_xlabel("X [m]")
            ax_tf_axes.set_ylabel("Y [m]")
            ax_tf_axes.set_zlabel("Z [m]")
            ax_tf_axes.set_title("TF Axes Snapshots (red=x, green=y, blue=z)")
            ax_tf_axes.grid(True, alpha=0.3)
            ax_tf_axes.legend(fontsize=8)
            if len(pts_axes) > 0:
                pts_stack = []
                for p in pts_axes:
                    arr = np.asarray(p, dtype=float)
                    if arr.ndim == 1:
                        pts_stack.append(arr[None, :])
                    else:
                        pts_stack.append(arr)
                set_axes_equal_3d(ax_tf_axes, np.vstack(pts_stack))
            plt.tight_layout()
    
    if viz is not None and bool(getattr(config, "visualize_playback", True)):
        try:
            print(
                f"[Viz] Playback trajectory with backend={viz_backend}, "
                f"stride={int(getattr(config, 'visualization_playback_stride', 3))}"
            )
            playback_trajectory_in_visualizer(
                viz,
                q_trajectory,
                config.dt,
                stride=int(getattr(config, "visualization_playback_stride", 3)),
                realtime=bool(getattr(config, "visualization_realtime", True)),
            )
        except Exception as e:
            print(f"[Viz] Playback failed: {e}")

    plt.show()
    
    print("Dragon MPC standalone execution completed!")
    print("Configuration Summary:")
    print(f"  Control pipeline: {config.control_pipeline}")
    print(f"  MPC Horizon: {config.mpc_horizon} steps")
    print(f"  Time step: {config.dt} seconds")
    print(f"  Total simulation steps: {config.nsim}")
    if use_two_stage_pipeline:
        print(f"  Global DDP horizon: {ddp_horizon} steps")
    print(f"  Max iterations per solve: {config.max_iters}")


if __name__ == '__main__':
    main()
