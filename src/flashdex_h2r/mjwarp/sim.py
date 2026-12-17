"""MuJoCo-Warp physics for one training group: one model per task (its sealed scene.xml, only the timestep
changed), each with the worlds of the environments assigned to that task.

Stepping launches every task's captured graph: the pose servos of the robot's free wrists, then mjw.step.
Reads after a step see the post-integration state: a
captured kinematics/com_pos/com_vel pass refreshes body poses and velocities without touching qpos, qvel, the
solver or the contacts, so contact data stay those of the last solve (the PhysX contact-sensor timing).

The pose servo is the benchmark's (docs/evaluation/protocol.md, UniSim floating_root_servo): before every
physics step each free joint gets the generalized force F = kp_t (p* - p) - kd_t v (world, at the body
origin) and tau = kp_r Log(q^-1 q*) - kd_r w (body frame), on the shortest arc with a 180-degree tie turning
towards the first nonzero imaginary component made positive, written to qfrc_applied.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.types import OverflowType


class SimulationOverflow(RuntimeError):
    pass


SERVO_GAINS = ("kp_translation", "kd_translation", "kp_rotation", "kd_rotation")


@wp.kernel
def _pose_servo(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), target: wp.array3d(dtype=float),
                qadr: wp.array(dtype=int), dadr: wp.array(dtype=int), gains: wp.array2d(dtype=float),
                qfrc: wp.array2d(dtype=float)):
    w, k = wp.tid()
    a, v = qadr[k], dadr[k]
    kp_t, kd_t, kp_r, kd_r = gains[k, 0], gains[k, 1], gains[k, 2], gains[k, 3]
    for i in range(3):
        qfrc[w, v + i] = kp_t * (target[w, k, i] - qpos[w, a + i]) - kd_t * qvel[w, v + i]
    q = wp.normalize(wp.vec4(qpos[w, a + 3], qpos[w, a + 4], qpos[w, a + 5], qpos[w, a + 6]))
    t = wp.normalize(wp.vec4(target[w, k, 3], target[w, k, 4], target[w, k, 5], target[w, k, 6]))
    # r = conj(q) t, wxyz
    rw = q[0] * t[0] + q[1] * t[1] + q[2] * t[2] + q[3] * t[3]
    rx = q[0] * t[1] - t[0] * q[1] - (q[2] * t[3] - q[3] * t[2])
    ry = q[0] * t[2] - t[0] * q[2] - (q[3] * t[1] - q[1] * t[3])
    rz = q[0] * t[3] - t[0] * q[3] - (q[1] * t[2] - q[2] * t[1])
    lead = rw                                   # sign rule: w, or at 180 deg the first nonzero imaginary
    if rw == 0.0:
        lead = rz
        if ry != 0.0:
            lead = ry
        if rx != 0.0:
            lead = rx
    sign = float(1.0)
    if lead < 0.0:
        sign = -1.0
    s = wp.sqrt(rx * rx + ry * ry + rz * rz)
    scale = float(0.0)
    if s > 0.0:
        scale = sign * 2.0 * wp.atan2(s, sign * rw) / s
    qfrc[w, v + 3] = kp_r * scale * rx - kd_r * qvel[w, v + 3]
    qfrc[w, v + 4] = kp_r * scale * ry - kd_r * qvel[w, v + 4]
    qfrc[w, v + 5] = kp_r * scale * rz - kd_r * qvel[w, v + 5]


@dataclass
class TaskModel:
    """Host-side model of one task and the name -> index tables the views need."""

    name: str
    mjm: mujoco.MjModel
    body: dict = field(default_factory=dict)
    joint: dict = field(default_factory=dict)

    @classmethod
    def load(cls, name: str, scene_xml: str, timestep: float) -> "TaskModel":
        mjm = mujoco.MjModel.from_xml_path(scene_xml)
        mjm.opt.timestep = timestep
        tm = cls(name, mjm)
        tm.body = {mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b): b for b in range(mjm.nbody)}
        tm.joint = {mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in range(mjm.njnt)}
        return tm


class TaskSim:
    """Device data of one task with nworld worlds; torch views share the warp memory.

    servos: free joint name -> pose servo gains (the robot semantics' pose_servos). servo_target (W, n, 7)
    holds each servo's world target (position, wxyz quaternion) in servo_joints order, initially the rest pose."""

    def __init__(self, tm: TaskModel, nworld: int, nconmax: int, njmax: int, device: str,
                 servos: dict | None = None) -> None:
        self.tm, self.nworld, self.device = tm, nworld, device
        self.m = mjw.put_model(tm.mjm)
        self.d = mjw.make_data(tm.mjm, nworld=nworld, nconmax=nconmax, njmax=njmax)
        self.nconmax, self.njmax = nconmax, njmax
        t = wp.to_torch
        self.qpos, self.qvel, self.ctrl = t(self.d.qpos), t(self.d.qvel), t(self.d.ctrl)
        self.xfrc = t(self.d.xfrc_applied)                      # (W, nbody, 6): force, torque at the COM
        self.xpos, self.xquat = t(self.d.xpos), t(self.d.xquat)
        self.cvel, self.subtree_com = t(self.d.cvel), t(self.d.subtree_com)
        self.qfrc_actuator = t(self.d.qfrc_actuator)
        self.overflow = t(self.d.overflow)
        self.nacon = t(self.d.nacon)
        self.contact_geom = t(self.d.contact.geom)              # (naconmax, 2)
        self.contact_world = t(self.d.contact.worldid)          # (naconmax,)
        self.naconmax = self.contact_geom.shape[0]
        self._contact_ids = wp.array(np.arange(self.naconmax, dtype=np.int32), dtype=int, device=device)
        self._contact_force_wp = wp.zeros(self.naconmax, dtype=wp.spatial_vector, device=device)
        self.contact_force = t(self._contact_force_wp)          # (naconmax, 6) world frame, on geom[1]
        self.root = torch.as_tensor(tm.mjm.body_rootid, device=device, dtype=torch.long)
        self.qfrc_applied = t(self.d.qfrc_applied)
        servos = servos or {}
        self.servo_joints = list(servos)
        jids = [tm.joint[n] for n in self.servo_joints]
        if any(tm.mjm.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE for j in jids):
            raise ValueError(f"{tm.name}: pose servos need free joints")
        qadr = tm.mjm.jnt_qposadr[jids].astype(np.int32)
        self._servo_qadr = wp.array(qadr, dtype=int, device=device)
        self._servo_dadr = wp.array(tm.mjm.jnt_dofadr[jids].astype(np.int32), dtype=int, device=device)
        self._servo_gains = wp.array(np.array([[float(servos[n][g]) for g in SERVO_GAINS] for n in self.servo_joints],
                                              np.float32).reshape(-1, 4), dtype=float, device=device)
        rest = np.stack([tm.mjm.qpos0[a:a + 7] for a in qadr]) if jids else np.zeros((0, 7))
        self.servo_target = torch.as_tensor(np.tile(rest, (nworld, 1, 1)), dtype=torch.float32,
                                            device=device).contiguous()
        self._servo_target_wp = wp.from_torch(self.servo_target)
        self._graphs: dict[str, object] = {}

    def apply_servos(self) -> None:
        if self.servo_joints:
            wp.launch(_pose_servo, dim=(self.nworld, len(self.servo_joints)),
                      inputs=[self.d.qpos, self.d.qvel, self._servo_target_wp, self._servo_qadr, self._servo_dadr,
                              self._servo_gains], outputs=[self.d.qfrc_applied], device=self.device)

    def capture(self) -> None:
        """Capture servo + step, kinematics refresh and contact-force extraction as CUDA graphs."""
        with wp.ScopedCapture(device=self.device) as cap:
            self.apply_servos()
            mjw.step(self.m, self.d)
        self._graphs["step"] = cap.graph
        with wp.ScopedCapture(device=self.device) as cap:
            mjw.kinematics(self.m, self.d)
            mjw.com_pos(self.m, self.d)
            mjw.com_vel(self.m, self.d)
        self._graphs["kinematics"] = cap.graph
        with wp.ScopedCapture(device=self.device) as cap:
            mjw.contact_force(self.m, self.d, self._contact_ids, True, self._contact_force_wp)
        self._graphs["contact_force"] = cap.graph

    def launch(self, name: str) -> None:
        wp.capture_launch(self._graphs[name])

    def forward_full(self) -> None:
        """A full forward (collision and solve included), used once to initialise the worlds."""
        mjw.forward(self.m, self.d)

    def check_overflow(self, phase: str, *, warn_iteration_limit: bool = False) -> None:
        if not bool((self.overflow != 0).any()):
            return
        masks = self.overflow.cpu().to(torch.int64)
        flags = {f.name: int(((masks & int(f)) != 0).sum()) for f in OverflowType if bool((masks & int(f)).any())}
        if warn_iteration_limit and "ITERATIONS" in flags:
            logging.getLogger(__name__).warning("%s: MJWarp solver iteration limit reached during %s (worlds: %d)",
                                                self.tm.name, phase, flags["ITERATIONS"])
            if not (masks & ~int(OverflowType.ITERATIONS)).any():
                return
        raise SimulationOverflow(f"{self.tm.name}: MJWarp overflow during {phase}: {flags}; contacts "
                                 f"{int(self.nacon.item())}/{self.naconmax}, njmax {self.njmax}")


def link_net_force(body1_link: torch.Tensor, body2_link: torch.Tensor, force2: torch.Tensor,
                   world: torch.Tensor, valid: torch.Tensor, nworld: int, nlink: int) -> torch.Tensor:
    """Per-link net contact force (nworld, nlink, 3) from per-contact records: +force on body2's link,
    -force on body1's link (links < 0 are not robot links). The deployment client calls the same function on
    the benchmark's contact records."""
    out = torch.zeros(nworld * nlink + 1, 3, device=force2.device, dtype=force2.dtype)
    sink = nworld * nlink
    i2 = torch.where(valid & (body2_link >= 0), world * nlink + body2_link.clamp(min=0), sink)
    i1 = torch.where(valid & (body1_link >= 0), world * nlink + body1_link.clamp(min=0), sink)
    out.index_add_(0, i2, force2)
    out.index_add_(0, i1, -force2)
    return out[:sink].view(nworld, nlink, 3)


_STREAMS: dict[str, torch.cuda.Stream] = {}
_WP_STREAMS: dict[int, object] = {}


class MultiSim:
    """Every task of a group; the env range [start, start + nworld) of task k maps onto its worlds."""

    def __init__(self, models: list[TaskModel], nworlds: list[int], device: str, nconmax: int, njmax: int,
                 servos: dict | None = None) -> None:
        wp.init()
        torch_stream = torch.cuda.current_stream(device)
        if torch_stream == torch.cuda.default_stream(device):  # graph capture cannot use the legacy stream
            # one stream per device and process, kept alive for every simulation warp has bound to it
            key = str(torch.device(device))
            if key not in _STREAMS:
                _STREAMS[key] = torch.cuda.Stream(device=device)
            torch_stream = _STREAMS[key]
            torch_stream.wait_stream(torch.cuda.current_stream(device))
            torch.cuda.set_stream(torch_stream)
        self.torch_stream = torch_stream
        # one warp wrapper per CUDA stream: a dropped wrapper unregisters the stream for the others
        if torch_stream.cuda_stream not in _WP_STREAMS:
            _WP_STREAMS[torch_stream.cuda_stream] = wp.stream_from_torch(torch_stream)
        wp.set_stream(_WP_STREAMS[torch_stream.cuda_stream])
        self.device = device
        self.sims = [TaskSim(tm, n, nconmax, njmax, device, servos) for tm, n in zip(models, nworlds)]
        self.starts = np.concatenate([[0], np.cumsum(nworlds)[:-1]]).astype(int).tolist()
        self.num_envs = int(sum(nworlds))
        self.env_task = torch.repeat_interleave(torch.arange(len(models), device=device),
                                                torch.as_tensor(nworlds, device=device))
        self.env_world = torch.cat([torch.arange(n, device=device) for n in nworlds])
        self.kinematics_stale = True
        self.steps = 0

    def capture(self) -> None:
        for s in self.sims:
            s.forward_full()
        for s in self.sims:
            s.capture()

    def step(self) -> None:
        for s in self.sims:
            s.launch("step")
        self.kinematics_stale = True
        self.steps += 1

    def refresh(self) -> None:
        if self.kinematics_stale:
            for s in self.sims:
                s.launch("kinematics")
            self.kinematics_stale = False

    def contact_forces(self) -> None:
        for s in self.sims:
            s.launch("contact_force")

    def split(self, env_ids: torch.Tensor | None):
        """[(task k, worlds of k, positions in env_ids)] for a subset of environments (None: all)."""
        out = []
        if env_ids is None:
            for k, s in enumerate(self.sims):
                out.append((k, None, None))
            return out
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        tasks = self.env_task[env_ids]
        for k in torch.unique(tasks).tolist():
            pos = torch.nonzero(tasks == k).squeeze(-1)
            out.append((k, self.env_world[env_ids[pos]], pos))
        return out

    def check_overflow(self, phase: str, *, warn_iteration_limit: bool = False) -> None:
        for s in self.sims:
            s.check_overflow(phase, warn_iteration_limit=warn_iteration_limit)
