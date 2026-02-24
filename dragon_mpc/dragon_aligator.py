from mimetypes import init
from tkinter import BOTH
from .dragon_pinocchio import DragonRobot

import aligator
import numpy as np
import pinocchio as pin
import time

import matplotlib.pyplot as plt

class ForceRotatedResidual(aligator.StageFunction):
    def __init__(self, ndx: int, nu: int, frame_name: str, force_size: int, model: pin.Model):
        self.ndx = ndx
        self.frame_name = frame_name
        self.force_size = force_size
        self.rmodel = model.copy()

        self.frame_id = self.rmodel.getFrameId(name=self.frame_name)
        
        self.input_idx = None
        match self.frame_name:
            case "thrust1":
                self.input_idx = range(0, 3)
            case "thrust2":
                self.input_idx = range(3, 6)
            case "thrust3":
                self.input_idx = range(6, 9)
            case "thrust4":
                self.input_idx = range(9, 12)
            case _:
                raise ValueError(f"Invalide frame_id: {self.frame_name}")
        
        self.rdata = self.rmodel.createData()

        super().__init__(self.ndx, nu, self.force_size)


    def __getinitargs__(self):
        return (self.ndx, self.nu, self.frame_name, self.force_size, self.rmodel)

    def evaluate(self, x, u, data) -> None:
        # Compute the rotated force for the given frame
        q = x[:self.rmodel.nq]
        
        pin.forwardKinematics(self.rmodel, self.rdata, q)
        frame_pose: pin.SE3 = pin.updateFramePlacement(self.rmodel, self.rdata, self.frame_id)
        force = u[self.input_idx]
        rotated_force = frame_pose.rotation.T @ force
        data.value[:] = rotated_force

        

    def computeJacobians(self, x, u, data):
        q = x[:self.rmodel.nq]
        pin.forwardKinematics(self.rmodel, self.rdata, q)
        frame_pose: pin.SE3 = pin.updateFramePlacement(self.rmodel, self.rdata, self.frame_id)
        pin.computeJointJacobians(self.rmodel, self.rdata)
        force = u[self.input_idx]
        data.Jx[:, :self.rmodel.nv] = frame_pose.rotation.T @ pin.skew(force) @ pin.getFrameJacobian(self.rmodel, self.rdata, self.frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[3:6, :]
        data.Ju[:, self.input_idx] = frame_pose.rotation.T




class FrameSphereCollisionResidual(aligator.StageFunction):
    """
    Soft collision residual around one tracked frame:
      r_i = max(0, (radius_i + margin_i) - ||p_frame - c_i||)
    """

    def __init__(self, ndx: int, nu: int, frame_name: str, obstacles, model: pin.Model):
        self.ndx = ndx
        self.rmodel = model.copy()
        self.frame_name = str(frame_name)
        self.frame_id = self.rmodel.getFrameId(self.frame_name)
        self.obstacles = []
        for obs in obstacles:
            center = np.asarray(obs["center"], dtype=float).reshape(3)
            radius = float(obs["radius"])
            safety_margin = float(obs.get("safety_margin", 0.0))
            self.obstacles.append(
                {"center": center, "radius": radius, "safety_margin": safety_margin}
            )
        self.rdata = self.rmodel.createData()
        super().__init__(self.ndx, nu, len(self.obstacles))

    def __getinitargs__(self):
        return (self.ndx, self.nu, self.frame_name, self.obstacles, self.rmodel)

    def evaluate(self, x, u, data) -> None:
        q = x[:self.rmodel.nq]
        pin.forwardKinematics(self.rmodel, self.rdata, q)
        frame_pose: pin.SE3 = pin.updateFramePlacement(self.rmodel, self.rdata, self.frame_id)
        p_frame = frame_pose.translation
        for i, obs in enumerate(self.obstacles):
            diff = p_frame - obs["center"]
            dist = float(np.linalg.norm(diff))
            safe_r = float(obs["radius"] + obs["safety_margin"])
            data.value[i] = max(0.0, safe_r - dist)

    def computeJacobians(self, x, u, data):
        q = x[:self.rmodel.nq]
        pin.forwardKinematics(self.rmodel, self.rdata, q)
        pin.updateFramePlacement(self.rmodel, self.rdata, self.frame_id)
        pin.computeJointJacobians(self.rmodel, self.rdata, q)
        p_frame = self.rdata.oMf[self.frame_id].translation
        J_frame_lin = pin.getFrameJacobian(
            self.rmodel,
            self.rdata,
            self.frame_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )[0:3, :]

        data.Jx[:, :] = 0.0
        data.Ju[:, :] = 0.0
        for i, obs in enumerate(self.obstacles):
            diff = p_frame - obs["center"]
            dist = float(np.linalg.norm(diff))
            safe_r = float(obs["radius"] + obs["safety_margin"])
            if dist < safe_r and dist > 1e-9:
                grad_p = -(diff / dist)
                data.Jx[i, :self.rmodel.nv] = grad_p @ J_frame_lin


class LinkSphereCollisionResidual(aligator.StageFunction):
    """
    Soft collision residual for body line-segments vs spherical obstacles:
      r_ij = max(0, (r_link_i + margin_i + r_obs_j + margin_j) - d(segment_i, center_j))
    """

    def __init__(self, ndx: int, nu: int, segments, obstacles, model: pin.Model):
        self.ndx = ndx
        self.rmodel = model.copy()
        self.rdata = self.rmodel.createData()

        self.segments = []
        for seg in segments:
            s_name = str(seg["start_frame"])
            e_name = str(seg["end_frame"])
            self.segments.append(
                {
                    "start_frame": s_name,
                    "end_frame": e_name,
                    "start_id": self.rmodel.getFrameId(s_name),
                    "end_id": self.rmodel.getFrameId(e_name),
                    "radius": float(seg.get("radius", 0.0)),
                    "safety_margin": float(seg.get("safety_margin", 0.0)),
                }
            )

        self.obstacles = []
        for obs in obstacles:
            self.obstacles.append(
                {
                    "center": np.asarray(obs["center"], dtype=float).reshape(3),
                    "radius": float(obs["radius"]),
                    "safety_margin": float(obs.get("safety_margin", 0.0)),
                }
            )

        self.n_res = len(self.segments) * len(self.obstacles)
        super().__init__(self.ndx, nu, self.n_res)

    def __getinitargs__(self):
        segs = []
        for seg in self.segments:
            segs.append(
                {
                    "start_frame": seg["start_frame"],
                    "end_frame": seg["end_frame"],
                    "radius": seg["radius"],
                    "safety_margin": seg["safety_margin"],
                }
            )
        obs = []
        for o in self.obstacles:
            obs.append(
                {
                    "center": o["center"].copy(),
                    "radius": o["radius"],
                    "safety_margin": o["safety_margin"],
                }
            )
        return (self.ndx, self.nu, segs, obs, self.rmodel)

    @staticmethod
    def _closest_point_on_segment(p0, p1, c):
        d = p1 - p0
        dd = float(d @ d)
        if dd < 1e-12:
            return p0.copy(), 0.0, dd
        alpha = float(((c - p0) @ d) / dd)
        alpha = float(np.clip(alpha, 0.0, 1.0))
        return p0 + alpha * d, alpha, dd

    def evaluate(self, x, u, data) -> None:
        q = x[:self.rmodel.nq]
        pin.forwardKinematics(self.rmodel, self.rdata, q)
        pin.updateFramePlacements(self.rmodel, self.rdata)

        ridx = 0
        for seg in self.segments:
            p0 = self.rdata.oMf[seg["start_id"]].translation
            p1 = self.rdata.oMf[seg["end_id"]].translation
            for obs in self.obstacles:
                c = obs["center"]
                p_closest, _, _ = self._closest_point_on_segment(p0, p1, c)
                diff = p_closest - c
                dist = float(np.linalg.norm(diff))
                safe_dist = (
                    float(seg["radius"])
                    + float(seg["safety_margin"])
                    + float(obs["radius"])
                    + float(obs["safety_margin"])
                )
                data.value[ridx] = max(0.0, safe_dist - dist)
                ridx += 1

    def computeJacobians(self, x, u, data):
        q = x[:self.rmodel.nq]
        pin.forwardKinematics(self.rmodel, self.rdata, q)
        pin.updateFramePlacements(self.rmodel, self.rdata)
        pin.computeJointJacobians(self.rmodel, self.rdata, q)

        data.Jx[:, :] = 0.0
        data.Ju[:, :] = 0.0

        ridx = 0
        for seg in self.segments:
            sid = seg["start_id"]
            eid = seg["end_id"]
            p0 = self.rdata.oMf[sid].translation
            p1 = self.rdata.oMf[eid].translation
            J0 = pin.getFrameJacobian(
                self.rmodel, self.rdata, sid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )[0:3, :]
            J1 = pin.getFrameJacobian(
                self.rmodel, self.rdata, eid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )[0:3, :]

            for obs in self.obstacles:
                c = obs["center"]
                p_closest, alpha, dd = self._closest_point_on_segment(p0, p1, c)
                diff = p_closest - c
                dist = float(np.linalg.norm(diff))
                safe_dist = (
                    float(seg["radius"])
                    + float(seg["safety_margin"])
                    + float(obs["radius"])
                    + float(obs["safety_margin"])
                )
                if dist < safe_dist and dist > 1e-9:
                    if dd < 1e-12:
                        J_closest = J0
                    else:
                        # Approximate Jacobian: keep alpha fixed for stability.
                        J_closest = (1.0 - alpha) * J0 + alpha * J1
                    grad_p = -(diff / dist)
                    data.Jx[ridx, :self.rmodel.nv] = grad_p @ J_closest
                ridx += 1


class DragonDynamics():
    def __init__(
        self,
        robot,
        q=None,
        w_u_thrust=1e-4,
        w_u_gimbal=1e-2,
        w_u_link=1e-2,
    ):

        nq = robot.model.nq
        nv = robot.model.nv
        self.nk = 4
        self.force_size = 3
        self.u_thrust_dim = self.nk * self.force_size
        self.nu = nv - 6 + self.u_thrust_dim
        self.space = aligator.manifolds.MultibodyPhaseSpace(robot.model)
        
        if q is not None:
            robot.set_config(q)

        x0 = np.concatenate((robot.q, np.zeros(nv)))
        u0 = np.zeros(self.nu)
        self.com0 = pin.centerOfMass(robot.model, robot.data, x0[:nq])

        self.dt = 50e-3  # Timestep

        mu = 0.8  # Friction coefficient
        mass = pin.computeTotalMass(robot.model)
        self.mass = float(mass)
        self.gravity = np.array([0, 0, -9.81])

        self.thrust_hover_single = np.array([0, 0, - mass * self.gravity[2]]) / 4.0  # Single thrust force for hovering
        self.thrust_hover = np.tile(self.thrust_hover_single, self.nk)  # Replicate for all thrusters

        self.neutral_input = np.concatenate((self.thrust_hover, np.zeros(robot.model.nv - 6)))
        print("Neutral input:", self.neutral_input)

        self.x_neutral = np.concatenate((pin.neutral(robot.model), np.zeros(robot.model.nv)))

        # Control layout: u = [thrust_forces(12), joint_accelerations(14)]
        # Joint acceleration ordering follows the multibody velocity order (idx_v), excluding the floating base.
        self.u_thrust_slice = slice(0, self.u_thrust_dim)
        self.u_joint_slice = slice(self.u_thrust_dim, self.nu)
        joint_entries = []
        for jid in range(robot.model.njoints):
            jmodel = robot.model.joints[jid]
            if int(jmodel.nv) == 1 and int(jmodel.idx_v) >= 6:
                joint_entries.append((int(jmodel.idx_v), jid, robot.model.names[jid]))
        joint_entries.sort(key=lambda x: x[0])
        self.joint_ctrl_names = [name for _, _, name in joint_entries]
        self.joint_ctrl_jids = [jid for _, jid, _ in joint_entries]
        self.joint_ctrl_dim = len(self.joint_ctrl_names)
        if self.joint_ctrl_dim != (nv - 6):
            print(
                f"[Warning] joint_ctrl_dim={self.joint_ctrl_dim} != (nv-6)={nv-6}; "
                "control layout may be inconsistent with dynamics"
            )

        self.joint_name_to_u_index = {
            name: self.u_joint_slice.start + i for i, name in enumerate(self.joint_ctrl_names)
        }
        self.joint_name_to_q_index = {
            name: int(robot.model.joints[jid].idx_q) for jid, name in zip(self.joint_ctrl_jids, self.joint_ctrl_names)
        }
        self.gimbal_joint_names = [n for n in self.joint_ctrl_names if n.startswith("gimbal")]
        self.link_joint_names = [n for n in self.joint_ctrl_names if n.startswith("joint")]
        self.u_gimbal_indices = [self.joint_name_to_u_index[n] for n in self.gimbal_joint_names]
        self.u_link_indices = [self.joint_name_to_u_index[n] for n in self.link_joint_names]
        self.q_gimbal_indices = [self.joint_name_to_q_index[n] for n in self.gimbal_joint_names]
        self.q_link_indices = [self.joint_name_to_q_index[n] for n in self.link_joint_names]

        # Cost weights

        self.w_com = 10*np.eye(3)

        self.w_x = np.ones(self.space.ndx) * 1e-1
        self.w_x[0:3] = 0.0 
        self.w_x[3:6] = 0.0
        self.w_x[-nv:] = 1e-2
        self.w_x = np.diag(self.w_x)

        # Control weights (split gimbals vs link joints)
        w_u_diag = np.ones(self.nu) * 1e-2
        w_u_diag[self.u_thrust_slice] = float(w_u_thrust)
        for idx in self.u_gimbal_indices:
            w_u_diag[int(idx)] = float(w_u_gimbal)
        for idx in self.u_link_indices:
            w_u_diag[int(idx)] = float(w_u_link)
        self.w_u = np.diag(w_u_diag)

        self.w_thrust = np.diag([1e1, 1e1, 1e-4])

        # Joint posture regularization (toward xdes / warm posture)
        self.w_joints = np.ones(robot.num_joints_torque) * 1e-2

        # self.w_trans = np.ones(3) * 100
        # self.w_trans = np.diag(self.w_trans)

        self.w_cent_mom = np.array([1e-3 ,1e-3, 1e-3, 2e-2, 2e-2, 2e-2])  # Weights for centroidal momentum
        self.w_cent_mom = np.diag(self.w_cent_mom)


        self.robot = robot

        # External force port at each gimbal end (same 4 end-effectors as thrust frames).
        # The port force is additive to u[0:12] (world-frame thrust-force part).
        self._gimbal_force_port_enabled = False
        self._gimbal_force_port_frame = "world"  # "world" or "local"
        self._gimbal_force_port_const = np.zeros((self.nk, self.force_size))
        self._gimbal_force_port_callback = None

    def _as_force_4x3(self, forces, name="forces"):
        arr = np.asarray(forces, dtype=float)
        if arr.shape == (self.nk, self.force_size):
            return arr.copy()
        if arr.shape == (self.nk * self.force_size,):
            return arr.reshape(self.nk, self.force_size).copy()
        raise ValueError(
            f"{name} must have shape ({self.nk}, {self.force_size}) or ({self.nk * self.force_size},), got {arr.shape}"
        )

    def configure_gimbal_force_port(self, enabled=False, frame="world", constant_force=None, callback=None):
        """
        Configure external force port at 4 gimbal ends.

        Args:
            enabled: whether port is active.
            frame: frame of provided forces ("world" or "local").
            constant_force: static force command, shape (4,3) or (12,).
            callback: optional callable (t, q) -> (4,3) or (12,) for time-varying forces.
        """
        if frame not in ("world", "local"):
            raise ValueError(f"frame must be 'world' or 'local', got {frame}")
        self._gimbal_force_port_enabled = bool(enabled)
        self._gimbal_force_port_frame = str(frame)
        if constant_force is None:
            self._gimbal_force_port_const = np.zeros((self.nk, self.force_size))
        else:
            self._gimbal_force_port_const = self._as_force_4x3(constant_force, name="constant_force")
        self._gimbal_force_port_callback = callback

    def clear_gimbal_force_port(self):
        self.configure_gimbal_force_port(
            enabled=False,
            frame="world",
            constant_force=np.zeros((self.nk, self.force_size)),
            callback=None,
        )

    def _force_local_to_world(self, q, f_local):
        f_world = np.zeros((self.nk, self.force_size))
        pin.forwardKinematics(self.robot.model, self.robot.data, q)
        pin.updateFramePlacements(self.robot.model, self.robot.data)
        for i, fid in enumerate(self.robot.thrust_frame_ids):
            R_wf = self.robot.data.oMf[fid].rotation
            f_world[i, :] = R_wf @ f_local[i, :]
        return f_world

    def get_gimbal_force_world(self, q, t=None):
        """
        Return external gimbal-end forces in world frame, shape (4,3).
        """
        if not self._gimbal_force_port_enabled:
            return np.zeros((self.nk, self.force_size))

        f_cmd = self._gimbal_force_port_const.copy()
        if self._gimbal_force_port_callback is not None:
            f_cmd = f_cmd + self._as_force_4x3(
                self._gimbal_force_port_callback(t, q), name="callback_force"
            )

        if self._gimbal_force_port_frame == "world":
            return f_cmd
        return self._force_local_to_world(q, f_cmd)

    def apply_gimbal_force_port(self, u, q, t=None, return_force=False):
        """
        Add external gimbal-end forces into thrust-force part of control input.

        Args:
            u: control input, shape (nu,)
            q: configuration, shape (nq,)
            t: optional time for force callback
            return_force: if True, return (u_applied, f_world_4x3)
        """
        u_arr = np.asarray(u, dtype=float).reshape(-1).copy()
        if len(u_arr) != self.nu:
            raise ValueError(f"u must have length {self.nu}, got {len(u_arr)}")

        f_world = self.get_gimbal_force_world(q=q, t=t)
        u_arr[self.u_thrust_slice] += f_world.reshape(self.u_thrust_dim)
        if return_force:
            return u_arr, f_world
        return u_arr

    def split_control(self, u):
        u = np.asarray(u, dtype=float).reshape(-1)
        thrust = u[self.u_thrust_slice].reshape(self.nk, self.force_size)
        joint_acc = u[self.u_joint_slice].copy()
        gimbal = u[self.u_gimbal_indices].copy()
        link = u[self.u_link_indices].copy()
        return {
            "thrust": thrust,
            "joint_acc": joint_acc,
            "joint_names": list(self.joint_ctrl_names),
            "gimbal": gimbal,
            "gimbal_names": list(self.gimbal_joint_names),
            "link": link,
            "link_names": list(self.link_joint_names),
        }

    def control_layout_dict(self):
        """
        Return index mapping of control vector u.
        """
        thrust_layout = {}
        for i, frame_name in enumerate(self.robot.thrust_frame_names):
            k0 = 3 * i
            thrust_layout[frame_name] = {
                "Fx": int(self.u_thrust_slice.start + k0 + 0),
                "Fy": int(self.u_thrust_slice.start + k0 + 1),
                "Fz": int(self.u_thrust_slice.start + k0 + 2),
            }
        joint_layout = {
            name: int(self.joint_name_to_u_index[name]) for name in self.joint_ctrl_names
        }
        gimbal_q_layout = {
            name: int(self.joint_name_to_q_index[name]) for name in self.gimbal_joint_names
        }
        link_q_layout = {
            name: int(self.joint_name_to_q_index[name]) for name in self.link_joint_names
        }
        return {
            "thrust_world": thrust_layout,
            "joint_acc": joint_layout,
            "gimbal_q": gimbal_q_layout,
            "link_q": link_q_layout,
            "u_dim": int(self.nu),
        }

    def print_control_layout(self):
        layout = self.control_layout_dict()
        print(f"Control vector u dimension: {layout['u_dim']}")
        print("Thrust part (world frame):")
        for frame_name, idxs in layout["thrust_world"].items():
            print(
                f"  {frame_name}: Fx->u[{idxs['Fx']}], Fy->u[{idxs['Fy']}], Fz->u[{idxs['Fz']}]"
            )
        print("Joint part (acc cmd):")
        for name, idx in layout["joint_acc"].items():
            print(f"  {name}: u[{idx}]")
        print("Joint position index in q (state):")
        for name, idx in layout["gimbal_q"].items():
            print(f"  {name}: q[{idx}]")

    def pack_control_from_named_inputs(self, thrust_world_4x3, joint_acc_by_name=None):
        """
        Build a single control vector u from:
          - thrust forces at thrust1..4 in world frame, shape (4,3) or (12,)
          - joint acceleration commands given by joint name dict

        Example:
          u = pack_control_from_named_inputs(
              thrust_world_4x3=np.array([[0,0,20],[0,0,20],[0,0,20],[0,0,20]]),
              joint_acc_by_name={"gimbal1_roll": 0.2, "joint1_pitch": -0.1}
          )
        """
        u = self.pack_control(thrust=thrust_world_4x3)
        if joint_acc_by_name is None:
            return u
        for name, value in joint_acc_by_name.items():
            if name not in self.joint_name_to_u_index:
                valid = ", ".join(self.joint_ctrl_names)
                raise ValueError(f"Unknown joint name '{name}'. Valid names: {valid}")
            u[self.joint_name_to_u_index[name]] = float(value)
        return u

    def get_joint_positions_by_name(self, q, joint_names=None):
        """
        Read joint position values from configuration q by joint names.
        """
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if len(q_arr) != self.robot.model.nq:
            raise ValueError(f"q must have length {self.robot.model.nq}, got {len(q_arr)}")
        if joint_names is None:
            joint_names = list(self.joint_ctrl_names)
        out = {}
        for name in joint_names:
            if name not in self.joint_name_to_q_index:
                valid = ", ".join(self.joint_ctrl_names)
                raise ValueError(f"Unknown joint name '{name}'. Valid names: {valid}")
            out[name] = float(q_arr[self.joint_name_to_q_index[name]])
        return out

    def pack_u_with_gimbal_q(self, u, q):
        """
        Build a single vector [u ; gimbal_joint_positions].
        """
        u_arr = np.asarray(u, dtype=float).reshape(-1)
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if len(u_arr) != self.nu:
            raise ValueError(f"u must have length {self.nu}, got {len(u_arr)}")
        if len(q_arr) != self.robot.model.nq:
            raise ValueError(f"q must have length {self.robot.model.nq}, got {len(q_arr)}")
        gimbal_q = np.array([q_arr[idx] for idx in self.q_gimbal_indices], dtype=float)
        return np.concatenate([u_arr, gimbal_q], axis=0)

    def pack_u_with_joint_q(self, u, q, joint_names=None):
        """
        Build a single vector [u ; q_joint_values], where q_joint_values follow joint_names order.
        If joint_names is None, use all controllable joints (link + gimbal).
        """
        u_arr = np.asarray(u, dtype=float).reshape(-1)
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if len(u_arr) != self.nu:
            raise ValueError(f"u must have length {self.nu}, got {len(u_arr)}")
        if len(q_arr) != self.robot.model.nq:
            raise ValueError(f"q must have length {self.robot.model.nq}, got {len(q_arr)}")
        if joint_names is None:
            joint_names = list(self.joint_ctrl_names)
        q_joint = []
        for name in joint_names:
            if name not in self.joint_name_to_q_index:
                valid = ", ".join(self.joint_ctrl_names)
                raise ValueError(f"Unknown joint name '{name}'. Valid names: {valid}")
            q_joint.append(float(q_arr[self.joint_name_to_q_index[name]]))
        return np.concatenate([u_arr, np.asarray(q_joint, dtype=float)], axis=0)

    def pack_control(self, thrust=None, gimbal=None, link=None, joint_acc=None):
        u = self.neutral_input.copy()

        if thrust is not None:
            thrust_arr = np.asarray(thrust, dtype=float)
            if thrust_arr.shape == (self.u_thrust_dim,):
                u[self.u_thrust_slice] = thrust_arr
            else:
                u[self.u_thrust_slice] = thrust_arr.reshape(self.u_thrust_dim)

        if joint_acc is not None:
            joint_acc_arr = np.asarray(joint_acc, dtype=float).reshape(-1)
            if len(joint_acc_arr) != self.joint_ctrl_dim:
                raise ValueError(f"joint_acc must have length {self.joint_ctrl_dim}, got {len(joint_acc_arr)}")
            u[self.u_joint_slice] = joint_acc_arr
            return u

        if gimbal is not None:
            gimbal_arr = np.asarray(gimbal, dtype=float).reshape(-1)
            if len(gimbal_arr) != len(self.gimbal_joint_names):
                raise ValueError(
                    f"gimbal must have length {len(self.gimbal_joint_names)}, got {len(gimbal_arr)}"
                )
            for i, name in enumerate(self.gimbal_joint_names):
                u[self.joint_name_to_u_index[name]] = gimbal_arr[i]

        if link is not None:
            link_arr = np.asarray(link, dtype=float).reshape(-1)
            if len(link_arr) != len(self.link_joint_names):
                raise ValueError(f"link must have length {len(self.link_joint_names)}, got {len(link_arr)}")
            for i, name in enumerate(self.link_joint_names):
                u[self.joint_name_to_u_index[name]] = link_arr[i]

        return u


    def create_dynamics(self, cont_states):
        dynamics = aligator.dynamics.KinodynamicsFwdDynamics(
            self.space, self.robot.model, self.gravity, cont_states, self.robot.thrust_frame_ids, self.force_size
        )
        return dynamics
    
    def create_integrator(self, ode):
        integrator = aligator.dynamics.IntegratorRK2(ode, self.dt)
        return integrator



    def createStage(
        self,
        cont_states,
        xdes,
        com_des,
        frame_track=None,
        obstacles=None,
        collision_weight=0.0,
        body_collision=None,
    ):
        rcost = aligator.CostStack(self.space, self.nu)

        cent_mom = aligator.CentroidalMomentumResidual(
            self.space.ndx, self.nu, self.robot.model, np.zeros(6)
        )

        cent_mom_der = aligator.CentroidalMomentumDerivativeResidual(
            self.space.ndx, self.robot.model, self.gravity, cont_states, self.robot.thrust_frame_ids, self.force_size
        )

        state_res = aligator.StateErrorResidual(self.space, self.nu, xdes)
        joints_res = aligator.LinearFunctionComposition(state_res, np.hstack([self.robot.joint_vel_selection_matrix, np.zeros((self.robot.num_joints_torque, self.robot.model.nv))]), np.zeros(self.robot.num_joints_torque))

        # frame_res = aligator.FrameTranslationResidual(
        #         self.space.ndx, self.nu, self.robot.model, xdes[0:3], self.robot.model.getFrameId(name="link1")
        #     )
        # rcost.addCost(aligator.QuadraticResidualCost(self.space, frame_res, self.w_ee))

        com_pose = aligator.CenterOfMassTranslationResidual(self.space.ndx, self.nu, self.robot.model, com_des)


        rcost.addCost(aligator.QuadraticStateCost(self.space, self.nu, xdes, self.w_x))
        rcost.addCost(aligator.QuadraticControlCost(self.space, self.neutral_input, self.w_u))


        res_forces1 = ForceRotatedResidual(self.space.ndx, self.nu, "thrust1", 3, self.robot.model)
        res_forces2 = ForceRotatedResidual(self.space.ndx, self.nu, "thrust2", 3, self.robot.model)
        res_forces3 = ForceRotatedResidual(self.space.ndx, self.nu, "thrust3", 3, self.robot.model)
        res_forces4 = ForceRotatedResidual(self.space.ndx, self.nu, "thrust4", 3, self.robot.model)


        rcost.addCost(aligator.QuadraticResidualCost(self.space, res_forces1, self.w_thrust))
        rcost.addCost(aligator.QuadraticResidualCost(self.space, res_forces2, self.w_thrust))
        rcost.addCost(aligator.QuadraticResidualCost(self.space, res_forces3, self.w_thrust))
        rcost.addCost(aligator.QuadraticResidualCost(self.space, res_forces4, self.w_thrust))

        rcost.addCost(aligator.QuadraticResidualCost(self.space, cent_mom, self.w_cent_mom))
        rcost.addCost(aligator.QuadraticResidualCost(self.space, cent_mom_der, self.w_cent_mom))

        rcost.addCost(aligator.QuadraticResidualCost(self.space, com_pose, self.w_com))
        if frame_track is not None:
            frame_name = str(frame_track.get("name", ""))
            frame_target = np.asarray(
                frame_track.get("position", np.zeros(3)), dtype=float
            ).reshape(3)
            frame_weight = float(frame_track.get("weight", 1.0))
            frame_id = self.robot.model.getFrameId(name=frame_name)
            frame_res = aligator.FrameTranslationResidual(
                self.space.ndx,
                self.nu,
                self.robot.model,
                frame_target,
                frame_id,
            )
            rcost.addCost(
                aligator.QuadraticResidualCost(
                    self.space, frame_res, frame_weight * np.eye(3)
                )
            )
            frame_rot_target = frame_track.get("rotation", None)
            frame_rot_weight = float(frame_track.get("orientation_weight", 0.0))
            if frame_rot_target is not None and frame_rot_weight > 0.0:
                frame_rot_target = np.asarray(frame_rot_target, dtype=float).reshape(3, 3)
                frame_pose_target = pin.SE3(frame_rot_target, frame_target)
                frame_pose_res = aligator.FramePlacementResidual(
                    self.space.ndx,
                    self.nu,
                    self.robot.model,
                    frame_pose_target,
                    frame_id,
                )
                W_pose = np.zeros((6, 6))
                W_pose[3:, 3:] = frame_rot_weight * np.eye(3)
                rcost.addCost(
                    aligator.QuadraticResidualCost(
                        self.space, frame_pose_res, W_pose
                    )
                )

            if obstacles is not None and len(obstacles) > 0 and collision_weight > 0.0:
                coll_res = FrameSphereCollisionResidual(
                    self.space.ndx, self.nu, frame_name, obstacles, self.robot.model
                )
                rcost.addCost(
                    aligator.QuadraticResidualCost(
                        self.space,
                        coll_res,
                        float(collision_weight) * np.eye(len(obstacles)),
                    )
                )

        if body_collision is not None:
            segs = body_collision.get("segments", [])
            body_obs = body_collision.get("obstacles", [])
            body_weight = float(body_collision.get("weight", 0.0))
            if len(segs) > 0 and len(body_obs) > 0 and body_weight > 0.0:
                body_res = LinkSphereCollisionResidual(
                    self.space.ndx, self.nu, segs, body_obs, self.robot.model
                )
                n_body_res = len(segs) * len(body_obs)
                rcost.addCost(
                    aligator.QuadraticResidualCost(
                        self.space,
                        body_res,
                        body_weight * np.eye(n_body_res),
                    )
                )

        rcost.addCost(
            aligator.QuadraticResidualCost(
                self.space, joints_res, np.diag(self.w_joints)
            )
        )
        # for i in range(len(cont_pos)):
        #     frame_res = aligator.FrameTranslationResidual(
        #         self.space.ndx, self.nu, self.robot.model, cont_pos[i], self.robot.thrust_frame_ids[i]
        #     )
        #     rcost.addCost(aligator.QuadraticResidualCost(self.space, frame_res, self.w_trans))

        ode = self.create_dynamics(cont_states)
        stm = aligator.StageModel(rcost, self.create_integrator(ode))


        # for i in range(len(cont_states)):
            
            # control_limits = aligator.ControlBoxFunction(self.space.ndx)

            # cone_cstr = aligator.CentroidalFrictionConeResidual(self.space.ndx, self.nu, i, 0.1, 1e-5)
            # stm.addConstraint(cone_cstr, aligator.constraints.NegativeOrthant())
                # frame_res = aligator.FrameTranslationResidual(
                #     self.space.ndx, self.nu, self.robot.model, cont_pos[i], self.robot.thrust_frame_ids[i]
                # )
                # stm.addConstraint(frame_res, aligator.constraints.EqualityConstraintSet())

        # state_res = aligator.StateErrorResidual(self.space, self.nu, self.x_neutral)
        # joints_res = aligator.LinearFunctionComposition(state_res, np.hstack([self.robot.joint_vel_selection_matrix, np.zeros((self.robot.num_joints_torque, self.robot.model.nv))]), np.zeros(self.robot.num_joints_torque))

        stm.addConstraint(joints_res, aligator.constraints.BoxConstraint(- np.pi/2 * np.ones(self.robot.num_joints_torque), np.pi/2 * np.ones(self.robot.num_joints_torque)))

        # stm.addConstraint(res_forces1, aligator.constraints.BoxConstraint(- np.array([1e-3, 1e-3, -1.0]), np.array([1e-3, 1e-3, 40.0])))
        # stm.addConstraint(res_forces2, aligator.constraints.BoxConstraint(- np.array([1e-3, 1e-3, -1.0]), np.array([1e-3, 1e-3, 40.0])))
        # stm.addConstraint(res_forces3, aligator.constraints.BoxConstraint(- np.array([1e-3, 1e-3, -1.0]), np.array([1e-3, 1e-3, 40.0])))
        # stm.addConstraint(res_forces4, aligator.constraints.BoxConstraint(- np.array([1e-3, 1e-3, -1.0]), np.array([1e-3, 1e-3, 40.0])))

        stm.addConstraint(res_forces1[2], aligator.constraints.BoxConstraint(np.array([5.0]), np.array([36.0])))
        stm.addConstraint(res_forces2[2], aligator.constraints.BoxConstraint(np.array([5.0]), np.array([36.0])))
        stm.addConstraint(res_forces3[2], aligator.constraints.BoxConstraint(np.array([5.0]), np.array([36.0])))
        stm.addConstraint(res_forces4[2], aligator.constraints.BoxConstraint(np.array([5.0]), np.array([36.0])))

        stm.addConstraint(res_forces1[:2], aligator.constraints.EqualityConstraintSet())
        stm.addConstraint(res_forces2[:2], aligator.constraints.EqualityConstraintSet())
        stm.addConstraint(res_forces3[:2], aligator.constraints.EqualityConstraintSet())
        stm.addConstraint(res_forces4[:2], aligator.constraints.EqualityConstraintSet())

        return stm


if __name__ == '__main__':
    urdf_path = "/home/tom/repo/dragon-mpc/src/model/robot.urdf"
    mesh_dir = "/home/tom/repo/dragon-mpc/src/model"
    # robot = DragonRobot(urdf_path, mesh_dir, locked_joint_names=["rotor1", "rotor2", "rotor3", "rotor4", "gimbal1_pitch", "gimbal2_pitch", "gimbal3_pitch", "gimbal4_pitch", "gimbal1_roll", "gimbal2_roll", "gimbal3_roll", "gimbal4_roll"])
    robot = DragonRobot(urdf_path, mesh_dir, locked_joint_names=["rotor1", "rotor2", "rotor3", "rotor4"])


    q = robot.q.copy()
    q[0:3] = np.array([0.0, 0, 0.5])  # Set position to (0, 0, 1)

    q[8] = 0.0
    q[10] = np.pi/2 
    q[14] = np.pi/2  
    q[18] = np.pi/2  
    # q[7:17] = np.random.uniform(-1, 1, size=10)  # Randomize some other joint angles
    robot.visualize(q)

    robot.set_config(q)
    

    x0 = np.concatenate((q, np.zeros(robot.model.nv)))

    dragon = DragonDynamics(robot)

    dragon_integrator = dragon.create_integrator(dragon.create_dynamics([True, True, True, True]))

    ode_data = dragon_integrator.createData()

    nsim = 100

    nsteps = 20
    tf = nsim * dragon.dt  # in seconds
    times = np.linspace(0, tf, nsim + 1)

    xdes = x0.copy()
    xdes[8] = 0.0
    # xdes[0:3] = np.array([0.2, 0, 0.5])  # Desired position

    com_des = dragon.com0.copy() + np.array([0.2, 0.0, 0.1])  # Desired center of mass position


    stages = [dragon.createStage([True, True, True, True], xdes, com_des=com_des) for _ in range(nsteps)]

    # cent_mom_der_ter = aligator.CentroidalMomentumDerivativeResidual(
    #         dragon.space.ndx, dragon.robot.model, dragon.gravity, [True, True, True, True], dragon.robot.thrust_frame_ids, dragon.force_size
    #     )
    cent_mom_ter = aligator.CentroidalMomentumResidual(
            dragon.space.ndx, dragon.nu, dragon.robot.model, np.zeros(6)
        )
    # stages[-1].addConstraint(cent_mom_cst_ter, aligator.constraints.EqualityConstraintSet())

    # w_xterm = dragon.w_x.copy()
    term_cost = aligator.CostStack(dragon.space, dragon.nu)
    term_cost.addCost(aligator.QuadraticResidualCost(dragon.space, cent_mom_ter, 1e3*np.eye(6)))

    problem = aligator.TrajOptProblem(x0, stages, term_cost)

    TOL = 1e-3
    mu_init = 1e-8
    max_iters = 4
    verbose = aligator.VerboseLevel.QUIET
    solver = aligator.SolverProxDDP(TOL, mu_init, verbose=verbose)
    # solver = aligator.SolverFDDP(TOL, verbose=verbose)
    solver.rollout_type = aligator.ROLLOUT_LINEAR
    solver.max_iters = max_iters
    solver.sa_strategy = aligator.SA_FILTER   # SA_LINESEARCH_NONMONOTONE or SA_FILTER

    solver.force_initial_condition = True
    solver.filter.beta = 1e-5
    solver.setup(problem)

    xs = [x0] * (nsteps+1)
    us = [dragon.neutral_input for _ in range(nsteps)]

    solver.run(problem, xs, us)

    x_curr = xs[0].copy()

    # xs = solver.results.xs.tolist().copy()

    xs_next = xs.copy()
    us = solver.results.us.tolist().copy()

    X = np.zeros((nsim + 1, dragon.space.nx))
    X[0, :] = x0
    U = np.ones((nsim, dragon.nu))

    for i in range(nsim):



        # xs = solver.results.xs.tolist().copy()
        # us = solver.results.us.tolist().copy()

        # stages = [dragon.createStage([True, True, True, True], xdes) for _ in range(nsteps)]

        # w_xterm = dragon.w_x.copy()
        # term_cost = aligator.CostStack(dragon.space, dragon.nu)

        

        start_time = time.time()

        xs = xs[1:] + [xs[-1]]
        us = us[1:] + [us[-1]]
        # vs = solver.results.vs.tolist().copy()
        # lams = solver.results.lams.tolist().copy()
     
        problem.x0_init = x_curr.copy()
        solver.setup(problem)
        solver.run(problem, xs, us)#, vs, lams)

        ctrl_input = solver.results.us.tolist()[0]

        U[i, :] = ctrl_input

        iter_time = time.time() - start_time
        print(f"Iteration {i} time: {iter_time:.4f} seconds")

        xs_next = solver.results.xs.tolist().copy()
        dragon_integrator.forward(xs_next[0], ctrl_input, ode_data)
        x_curr = ode_data.xnext.copy()

        X[i+1, :] = x_curr.copy()

        xs = [x_curr] * (nsteps+1)

        robot.visualize(x_curr[:robot.model.nq])
        
        us = solver.results.us.tolist().copy()
        # xs = solver.results.xs.tolist().copy()
        # xs[0] = x_curr.copy()

        # print(results.xs[1])
        # problem = aligator.TrajOptProblem(results.xs[1], stages, term_cost)
        # # problem.x0_init = xs_init[1].copy()
        # solver.setup(problem)


    results = solver.results

    xs_opt = results.xs.tolist().copy()
    us_opt = results.us.tolist().copy()




    print("Final config:", X[-1, :robot.model.nq])
    print("Final velocity:", X[-1, robot.model.nq:])


    fig, ax = plt.subplots(4, 1)

    ax[0].plot(times[:-1], U.T[:][0], label="Thrust x")
    ax[1].plot(times[:-1], U.T[:][3], label="Thrust x")
    ax[2].plot(times[:-1], U.T[:][6], label="Thrust x")
    ax[3].plot(times[:-1], U.T[:][9], label="Thrust x")

    fig, ax = plt.subplots(4, 1)

    ax[0].plot(times[:-1], U.T[:][1], label="Thrust y")
    ax[1].plot(times[:-1], U.T[:][1+3], label="Thrust y")
    ax[2].plot(times[:-1], U.T[:][1+6], label="Thrust y")
    ax[3].plot(times[:-1], U.T[:][1+9], label="Thrust y")

    fig, ax = plt.subplots(4, 1)

    ax[0].plot(times[:-1], U.T[:][2], label="Thrust z")
    ax[1].plot(times[:-1], U.T[:][2+3], label="Thrust z")
    ax[2].plot(times[:-1], U.T[:][2+6], label="Thrust z")
    ax[3].plot(times[:-1], U.T[:][2+9], label="Thrust z")
    # ax.plot(times[:-1], [us_opt[:][2+3*i] for i in range(4)], label="Thrust z")


    fig, ax = plt.subplots(3, 1)
    ax[0].plot(times, X[:, 0], label="x")
    ax[0].plot(times, X[:, 1], label="y")
    ax[0].plot(times, X[:, 2], label="z")

    fig, ax = plt.subplots(4, 1)

    ax[0].plot(times, X.T[:][7:9].T, label="gimbal 1")
    ax[1].plot(times, X.T[:][11:13, :].T, label="gimbal 2")
    ax[2].plot(times, X.T[:][15:17, :].T, label="gimabl 3")
    ax[3].plot(times, X.T[:][19:21, :].T, label="gimbal 4")
    fig.legend()

    plt.show()
