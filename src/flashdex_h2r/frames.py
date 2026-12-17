"""The benchmark's frames as the state source of the training views (deployment, no physics).

FrameMultiSim has the MultiSim surface the views read (per task: qpos, qvel, ctrl, xfrc, xpos, xquat, cvel,
subtree_com, ...). Each frame writes the robot joints (robot_q, robot_dq by name in the protocol's joint
layout: a free wrist's 7 q and 6 v columns are its qpos and qvel), every free object root
(pose and world velocity at the body origin from `bodies`) and the articulation joints (object_q, object_dq);
the same task model then runs CPU MuJoCo kinematics/com_pos/com_vel, so bodies, sites and link-origin
velocities follow the same definitions as in training. Contact records become per-link net forces through
the training's link_net_force; the first frame (no solve yet) has none, like the training reset.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

import simulator.isaacsim  # noqa: F401  (puts the vendored mjlab-compat on sys.path, as in training)
from h2r_io import joint_layout  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply_inverse  # noqa: E402

from .mjwarp.sim import TaskModel, link_net_force


class FrameTaskSim:
    def __init__(self, tm: TaskModel, nworld: int, device: str, servos: dict | None = None) -> None:
        self.tm, self.nworld, self.device = tm, nworld, device
        m = tm.mjm
        self.m, self.datas = m, [mujoco.MjData(m) for _ in range(nworld)]
        z = lambda *s: torch.zeros(*s, device=device)  # noqa: E731
        self.qpos = torch.as_tensor(np.tile(m.qpos0, (nworld, 1)), device=device, dtype=torch.float32)
        self.qvel, self.ctrl = z(nworld, m.nv), z(nworld, m.nu)
        self.xfrc = z(nworld, m.nbody, 6)
        self.xpos, self.xquat = z(nworld, m.nbody, 3), z(nworld, m.nbody, 4)
        self.cvel, self.subtree_com = z(nworld, m.nbody, 6), z(nworld, m.nbody, 3)
        self.qfrc_actuator = z(nworld, m.nv)
        self.root = torch.as_tensor(m.body_rootid, device=device, dtype=torch.long)
        self.overflow = torch.zeros(nworld, dtype=torch.int32, device=device)
        # the views write each pose servo's target here; the controller sends it to the benchmark
        self.servo_joints = list(servos or {})
        self.servo_target = torch.zeros(nworld, len(self.servo_joints), 7, device=device)

    def kinematics(self) -> None:
        qpos, qvel = self.qpos.double().cpu().numpy(), self.qvel.double().cpu().numpy()
        xpos, xquat, cvel, com = [], [], [], []
        for w, d in enumerate(self.datas):
            d.qpos[:], d.qvel[:] = qpos[w], qvel[w]
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            mujoco.mj_comVel(self.m, d)
            xpos.append(d.xpos.copy())
            xquat.append(d.xquat.copy())
            cvel.append(d.cvel.copy())
            com.append(d.subtree_com.copy())
        for dst, src in ((self.xpos, xpos), (self.xquat, xquat), (self.cvel, cvel), (self.subtree_com, com)):
            dst.copy_(torch.as_tensor(np.stack(src), dtype=torch.float32))

    def check_overflow(self, phase: str) -> None:
        pass


class FrameMultiSim:
    """One task, one world per evaluation episode."""

    simulates = False

    def __init__(self, models: list[TaskModel], nworlds: list[int], device: str, servos: dict | None = None) -> None:
        if len(models) != 1:
            raise ValueError("the deployment state source holds the evaluated task only")
        self.device = device
        self.sims = [FrameTaskSim(models[0], nworlds[0], device, servos)]
        self.starts = [0]
        self.num_envs = nworlds[0]
        self.env_task = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.env_world = torch.arange(self.num_envs, device=device)
        self.kinematics_stale = True
        self.steps = 0
        self.records = None

    def capture(self) -> None:
        pass

    def step(self) -> None:
        raise RuntimeError("the deployment state source does not simulate")

    def refresh(self) -> None:
        if self.kinematics_stale:
            self.sims[0].kinematics()
            self.kinematics_stale = False

    def contact_forces(self) -> None:
        pass

    def split(self, env_ids):
        if env_ids is None:
            return [(0, None, None)]
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        return [(0, self.env_world[env_ids], torch.arange(len(env_ids), device=self.device))]

    def check_overflow(self, phase: str) -> None:
        pass


class FrameState:
    """Writes benchmark frames into a FrameMultiSim."""

    def __init__(self, sim: FrameMultiSim, hello: dict) -> None:
        self.sim = sim
        s = sim.sims[0]
        m, tm = s.m, s.tm
        joint = lambda n: tm.joint[n]  # noqa: E731
        layout = joint_layout({"joint_names": hello["joint_names"], "joint_units": hello["joint_units"]})
        self.robot_q, self.robot_v, self.q_cols, self.v_cols = [], [], [], []
        for n, (qs, vs) in layout.items():
            qa, da = int(m.jnt_qposadr[joint(n)]), int(m.jnt_dofadr[joint(n)])
            self.q_cols += list(range(qs.start, qs.stop))
            self.robot_q += list(range(qa, qa + qs.stop - qs.start))
            self.v_cols += list(range(vs.start, vs.stop))
            self.robot_v += list(range(da, da + vs.stop - vs.start))
        obj = hello["object"]
        self.roots = []
        for root in obj["roots"].values():
            j = joint(root["joint"])
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"object root {root['joint']} is not a free joint")
            self.roots.append((root["body"], int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])))
        self.joints = [(int(m.jnt_qposadr[joint(n)]), int(m.jnt_dofadr[joint(n)])) for n in obj["joints"].values()]
        self.root_bodies = [r[0] for r in self.roots]

    def write(self, rows: list[int], episodes: list[dict]) -> None:
        s = self.sim.sims[0]
        q = torch.as_tensor([e["robot_q"] for e in episodes], dtype=torch.float32, device=s.device)[:, self.q_cols]
        v = torch.as_tensor([e["robot_dq"] for e in episodes], dtype=torch.float32, device=s.device)[:, self.v_cols]
        w = torch.as_tensor(rows, device=s.device)
        s.qpos[w[:, None], torch.as_tensor(self.robot_q, device=s.device)] = q
        s.qvel[w[:, None], torch.as_tensor(self.robot_v, device=s.device)] = v
        for body, qa, da in self.roots:
            b = torch.as_tensor([e["bodies"][body] for e in episodes], dtype=torch.float32, device=s.device)
            s.qpos[w, qa:qa + 7] = b[:, 0:7]
            s.qvel[w, da:da + 3] = b[:, 7:10]
            s.qvel[w, da + 3:da + 6] = quat_apply_inverse(b[:, 3:7], b[:, 10:13])
        if self.joints:
            oq = torch.as_tensor([e["object_q"] for e in episodes], dtype=torch.float32, device=s.device)
            ov = torch.as_tensor([e["object_dq"] for e in episodes], dtype=torch.float32, device=s.device)
            for i, (qa, da) in enumerate(self.joints):
                s.qpos[w, qa] = oq[:, i]
                s.qvel[w, da] = ov[:, i]
        self.sim.kinematics_stale = True
        self.sim.steps += 1


class FrameContacts:
    """ContactLinks.force from the frames' contact records (body names -> links of the task model)."""

    def __init__(self, links, tm: TaskModel) -> None:
        self.links = links
        self.body_link = {mujoco.mj_id2name(tm.mjm, mujoco.mjtObj.mjOBJ_BODY, b): l
                          for b, l in enumerate(links.body_link[0])}

    def write(self, rows: list[int], episodes: list[dict]) -> None:
        L = self.links
        dev = L.device
        b1, b2, f, world = [], [], [], []
        for r, e in zip(rows, episodes):
            c = e.get("contacts")
            if c is None:
                raise ValueError("frame without contact observation")
            if c["solve_tick"] is None:
                continue  # initial frame: no solve yet (the training reset zeroes the link forces)
            for rec in c["records"]:
                b1.append(self.body_link.get(rec["body1"], -1))
                b2.append(self.body_link.get(rec["body2"], -1))
                f.append(rec["force_on_body2_world"])
                world.append(r)
        n = L.sim.num_envs
        if f:
            net = link_net_force(torch.as_tensor(b1, device=dev), torch.as_tensor(b2, device=dev),
                                 torch.as_tensor(f, device=dev, dtype=torch.float32), torch.as_tensor(world, device=dev),
                                 torch.ones(len(f), dtype=torch.bool, device=dev), n, 2 * L.L)
        else:
            net = torch.zeros(n, 2 * L.L, 3, device=dev)
        L._force = net
        L._step = L.sim.steps
        L.reset_since_step.zero_()
