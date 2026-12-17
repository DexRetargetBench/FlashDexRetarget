"""mjlab-shaped views over MultiSim: the surface simulator/isaacsim/{entity,scene,sim,sensors}.py give the
native env code, with the same conventions (wxyz, world frame, link-origin linear velocity, wrench at the COM).

Environments are contiguous per task. A single-hand task reads the absent hand's joints and bodies
at the constant parked pose of the group's two-handed robot model.
"""

from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_apply_inverse, quat_mul

from simulator.isaacsim.entity import _Cached, _FreshnessClock
from simulator.isaacsim.sensors import (
    AlllinkContactAdapter,
    AlllinkContactPosAdapter,
    FingertipContactAdapter,
    FingertipPenetrationAdapter,
    LinkContactBank,
)

from .sim import MultiSim, link_net_force


def _t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), device=device, dtype=dtype)


# ── robot ────────────────────────────────────────────────────────────────────────────────────────


class RobotData:
    def __init__(self, view: "RobotView") -> None:
        self._v = view

    joint_pos = property(lambda self: self._v._joint("qpos"))
    joint_vel = property(lambda self: self._v._joint("qvel"))
    joint_pos_target = property(lambda self: self._v._target)
    soft_joint_pos_limits = property(lambda self: self._v._limits)
    default_joint_pos = property(lambda self: self._v._default_q)
    default_joint_vel = property(lambda self: torch.zeros_like(self._v._default_q))
    qfrc_actuator = property(lambda self: self._v._joint("qfrc_actuator"))
    body_link_pos_w = property(lambda self: self._v._bodies()[0])
    body_link_quat_w = property(lambda self: self._v._bodies()[1])
    body_link_lin_vel_w = property(lambda self: self._v._bodies()[2])
    body_link_ang_vel_w = property(lambda self: self._v._bodies()[3])
    root_link_pos_w = property(lambda self: self.body_link_pos_w[:, 0])
    root_link_quat_w = property(lambda self: self.body_link_quat_w[:, 0])
    root_link_lin_vel_w = property(lambda self: self.body_link_lin_vel_w[:, 0])
    root_link_ang_vel_w = property(lambda self: self.body_link_ang_vel_w[:, 0])
    site_pos_w = property(lambda self: self._v._sites()[0])
    site_quat_w = property(lambda self: self._v._sites()[1])
    site_lin_vel_w = property(lambda self: self._v._sites()[2])
    site_ang_vel_w = property(lambda self: self._v._sites()[3])


class RobotView:
    """The group's two-handed robot across every task's model (entity order = robot model order, except
    that the root body is right_root_1, the first moving wrist link, like the native R_forearm_pos_x_link)."""

    is_fixed_base = True

    def __init__(self, sim: MultiSim, robot_model: mujoco.MjModel, spec_fn, task_models, task_hands,
                 parked: dict[str, float], clock: _FreshnessClock) -> None:
        dev = sim.device
        self.sim, self.device, self._clock = sim, dev, clock
        self._cache = _Cached(clock)
        m = robot_model
        name = lambda t, i: mujoco.mj_id2name(m, t, i)  # noqa: E731
        self.joint_names = [name(mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
        bodies = [name(mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]
        self.body_names = ["right_root_1"] + [b for b in bodies if b != "right_root_1"]
        self.num_joints = len(self.joint_names)
        self.site_names = [name(mujoco.mjtObj.mjOBJ_SITE, s) for s in range(m.nsite)]
        body_index = {b: i for i, b in enumerate(self.body_names)}
        self._site_parent = _t([body_index[name(mujoco.mjtObj.mjOBJ_BODY, m.site_bodyid[s])] for s in range(m.nsite)],
                               dev, torch.long)
        self._site_lpos = _t(m.site_pos, dev)
        self._site_lquat = _t(m.site_quat, dev)
        self.cfg = SimpleNamespace(spec_fn=spec_fn)
        B, J = sim.num_envs, self.num_joints
        self._limits = _t(m.jnt_range, dev).unsqueeze(0).expand(B, -1, -1).contiguous()
        self._target = torch.zeros(B, J, device=dev)
        self._default_q = torch.zeros(B, J, device=dev)

        # Placeholder joint values and their forward kinematics in entity body order.
        d = mujoco.MjData(m)
        park = np.zeros(J)
        for j, n in enumerate(self.joint_names):
            if n in parked:
                park[j] = parked[n]
                d.qpos[m.jnt_qposadr[j]] = parked[n]
        mujoco.mj_kinematics(m, d)
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in self.body_names]
        self._park_q = _t(park, dev)
        self._park_xpos = _t(d.xpos[ids], dev)
        self._park_xquat = _t(d.xquat[ids], dev)

        # per task: qpos / dof / actuator address of every joint, body id of every entity body (-1: parked)
        self._qadr, self._dadr, self._act, self._jmiss, self._bid, self._bmiss = [], [], [], [], [], []
        for tm, hands in zip(task_models, task_hands, strict=True):
            jm = tm.mjm
            act_of = {int(jm.actuator_trnid[a, 0]): a for a in range(jm.nu)
                      if jm.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
            qadr, dadr, act, miss = [], [], [], []
            for n in self.joint_names:
                j = tm.joint.get(n, -1)
                if j < 0 and (n.partition("_")[0] in hands or n not in parked):
                    raise ValueError(f"{tm.name}: robot joint {n} missing and not parked")
                qadr.append(jm.jnt_qposadr[j] if j >= 0 else 0)
                dadr.append(jm.jnt_dofadr[j] if j >= 0 else 0)
                act.append(act_of[j] if j >= 0 else 0)
                miss.append(j < 0)
            bid = [tm.body.get(b, -1) for b in self.body_names]
            self._qadr.append(_t(qadr, dev, torch.long))
            self._dadr.append(_t(dadr, dev, torch.long))
            self._act.append(_t(act, dev, torch.long))
            self._jmiss.append(_t(miss, dev, torch.bool))
            self._bid.append(_t([max(b, 0) for b in bid], dev, torch.long))
            self._bmiss.append(_t([b < 0 for b in bid], dev, torch.bool))
        self._has_jmiss = [bool(x.any()) for x in self._jmiss]
        self._has_bmiss = [bool(x.any()) for x in self._bmiss]
        self.data = RobotData(self)

    # mjlab name lookups
    def find_sites(self, names, preserve_order: bool = False):
        from mjlab.utils.lab_api.string import resolve_matching_names

        return resolve_matching_names(names, self.site_names, preserve_order)

    def find_joints(self, names, preserve_order: bool = False):
        from mjlab.utils.lab_api.string import resolve_matching_names

        return resolve_matching_names(names, self.joint_names, preserve_order)

    def find_bodies(self, names, preserve_order: bool = False):
        from mjlab.utils.lab_api.string import resolve_matching_names

        return resolve_matching_names(names, self.body_names, preserve_order)

    def find_joints_by_actuator_names(self, names):
        """Joint (= actuator target) names -> entity joint ids, in input order."""
        out = []
        for n in names:
            if n not in self.joint_names:
                raise KeyError(f"unknown actuator/joint name {n!r}")
            out.append(self.joint_names.index(n))
        return out, list(names)

    # reads
    def _joint(self, field: str) -> torch.Tensor:
        def fetch():
            parts = []
            for k, s in enumerate(self.sim.sims):
                src = getattr(s, field)
                adr = self._dadr[k] if field != "qpos" else self._qadr[k]
                x = src[:, adr]
                if self._has_jmiss[k]:
                    fill = self._park_q if field == "qpos" else torch.zeros_like(self._park_q)
                    x = torch.where(self._jmiss[k], fill, x)
                parts.append(x)
            return torch.cat(parts, 0)

        return self._cache.get(field, fetch)

    def _bodies(self):
        def fetch():
            self.sim.refresh()
            pos, quat, lin, ang = [], [], [], []
            for k, s in enumerate(self.sim.sims):
                bid = self._bid[k]
                p, q = s.xpos[:, bid], s.xquat[:, bid]
                cv = s.cvel[:, bid]
                com = s.subtree_com[:, s.root[bid]]
                w = cv[..., :3]
                v = cv[..., 3:] + torch.cross(w, p - com, dim=-1)
                miss = self._bmiss[k]
                if self._has_bmiss[k]:
                    p = torch.where(miss[:, None], self._park_xpos, p)
                    q = torch.where(miss[:, None], self._park_xquat, q)
                    v = torch.where(miss[:, None], torch.zeros_like(v), v)
                    w = torch.where(miss[:, None], torch.zeros_like(w), w)
                pos.append(p)
                quat.append(q)
                lin.append(v)
                ang.append(w)
            return tuple(torch.cat(x, 0) for x in (pos, quat, lin, ang))

        return self._cache.get("bodies", fetch)

    def _sites(self):
        def fetch():
            pos, quat, lin, ang = self._bodies()
            bp, bq, bl, ba = (x[:, self._site_parent] for x in (pos, quat, lin, ang))
            B = bp.shape[0]
            r = quat_apply(bq, self._site_lpos.unsqueeze(0).expand(B, -1, -1))
            return bp + r, quat_mul(bq, self._site_lquat.unsqueeze(0).expand(B, -1, -1)), \
                bl + torch.cross(ba, r, dim=-1), ba

        return self._cache.get("sites", fetch)

    # writes
    def write_joint_state_to_sim(self, position, velocity, joint_ids=None, env_ids=None) -> None:
        assert joint_ids is None, "full-state writes only"
        rows = torch.arange(self.sim.num_envs, device=self.device) if env_ids is None else \
            torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        for k, worlds, pos in self.sim.split(rows):
            s = self.sim.sims[k]
            sel = slice(None) if pos is None else pos
            w = torch.arange(s.nworld, device=self.device) if worlds is None else worlds
            keep = ~self._jmiss[k]
            qa, da, ac = self._qadr[k][keep], self._dadr[k][keep], self._act[k][keep]
            p, v = position[sel][:, keep], velocity[sel][:, keep]
            s.qpos[w[:, None], qa] = p
            s.qvel[w[:, None], da] = v
            s.ctrl[w[:, None], ac] = p
        self._target[rows] = position
        self._apply_parked_targets()
        self.sim.kinematics_stale = True
        self._clock.bump()

    def set_joint_position_target(self, target, joint_ids=None) -> None:
        ids = slice(None) if joint_ids is None else torch.as_tensor(joint_ids, device=self.device)
        self._target[:, ids] = target
        self._apply_parked_targets()

    def _apply_parked_targets(self) -> None:
        start = 0
        for k, s in enumerate(self.sim.sims):
            if self._has_jmiss[k]:
                rows = slice(start, start + s.nworld)
                self._target[rows] = torch.where(self._jmiss[k], self._park_q, self._target[rows])
            start += s.nworld

    def write_targets(self) -> None:
        start = 0
        for k, s in enumerate(self.sim.sims):
            keep = ~self._jmiss[k]
            s.ctrl[:, self._act[k][keep]] = self._target[start:start + s.nworld][:, keep]
            start += s.nworld

    def reset(self, env_ids=None) -> None:
        pass


# ── objects ──────────────────────────────────────────────────────────────────────────────────────


class _Indexing:
    def __init__(self, body_ids: torch.Tensor) -> None:
        self.body_ids = body_ids


class ObjectData:
    def __init__(self, view: "ObjectView") -> None:
        self._v = view
        self.indexing = view.indexing

    body_link_pos_w = property(lambda self: self._v._state()[0].unsqueeze(1))
    body_link_quat_w = property(lambda self: self._v._state()[1].unsqueeze(1))
    body_link_lin_vel_w = property(lambda self: self._v._state()[2].unsqueeze(1))
    body_link_ang_vel_w = property(lambda self: self._v._state()[3].unsqueeze(1))
    root_link_pos_w = property(lambda self: self._v._state()[0])
    root_link_quat_w = property(lambda self: self._v._state()[1])
    default_root_state = property(lambda self: self._v._default_root_state)


class BodySet:
    """Per environment a list of bodies of its task (padded to P with the last valid one): states, wrenches,
    inertia. Backs the per-hand object (P = 1) and the §4.10 motion sets."""

    def __init__(self, sim: MultiSim, task_models, bodies: list[list[str]], clock: _FreshnessClock,
                 width: int | None = None) -> None:
        """width: the padded body count P, the group's (the packed references use it) when only some of its
        tasks are simulated."""
        dev = sim.device
        self.sim, self.device, self._clock = sim, dev, clock
        self._cache = _Cached(clock)
        self.P = max(len(b) for b in bodies) if width is None else int(width)
        if self.P < max(len(b) for b in bodies):
            raise ValueError("body set wider than its padding")
        self._bid, self.count, inertia, mass, free = [], [], [], [], []
        for tm, names in zip(task_models, bodies):
            ids = [tm.body[n] for n in names]
            ids = ids + [ids[-1]] * (self.P - len(ids))
            self._bid.append(_t(ids, dev, torch.long))
            self.count.append(len(names))
            jm = tm.mjm
            Rm = np.stack([_quat_mat(jm.body_iquat[b]) for b in ids])
            inertia.append(Rm @ np.stack([np.diag(jm.body_inertia[b]) for b in ids]) @ Rm.transpose(0, 2, 1))
            mass.append(jm.body_mass[ids])
            fj = []
            for b in ids:
                j = jm.body_jntadr[b]
                is_free = jm.body_jntnum[b] == 1 and jm.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                fj.append((int(jm.jnt_qposadr[j]), int(jm.jnt_dofadr[j])) if is_free else (-1, -1))
            free.append(fj)
        self._inertia_task = [_t(x, dev) for x in inertia]          # (P, 3, 3) body frame, about the COM
        self._mass_task = [_t(x, dev) for x in mass]
        self._free = free
        counts = torch.as_tensor(self.count, device=dev)
        self.env_count = counts[sim.env_task]                          # (B,)
        self.valid = torch.arange(self.P, device=dev)[None] < self.env_count[:, None]  # (B, P)

    def state(self):
        def fetch():
            self.sim.refresh()
            out = [[], [], [], []]
            for k, s in enumerate(self.sim.sims):
                bid = self._bid[k]
                p, q = s.xpos[:, bid], s.xquat[:, bid]
                cv = s.cvel[:, bid]
                w = cv[..., :3]
                v = cv[..., 3:] + torch.cross(w, p - s.subtree_com[:, s.root[bid]], dim=-1)
                for lst, x in zip(out, (p, q, v, w)):
                    lst.append(x)
            return tuple(torch.cat(x, 0) for x in out)                 # (B, P, ...)

        return self._cache.get("state", fetch)

    def inertia(self) -> torch.Tensor:
        return torch.cat([x.expand(s.nworld, -1, -1, -1) for x, s in zip(self._inertia_task, self.sim.sims)], 0)

    def mass(self) -> torch.Tensor:
        return torch.cat([x.expand(s.nworld, -1) for x, s in zip(self._mass_task, self.sim.sims)], 0)

    def write_wrench(self, force: torch.Tensor, torque: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """force, torque (B, P, 3) world frame at each body COM; mask (B, P) selects the written entries."""
        valid = self.valid if mask is None else self.valid & mask
        start = 0
        for k, s in enumerate(self.sim.sims):
            rows = slice(start, start + s.nworld)
            start += s.nworld
            bid, ok = self._bid[k], valid[rows]
            cur = s.xfrc[:, bid]                                         # (n, P, 6)
            new = torch.cat([force[rows], torque[rows]], -1)
            s.xfrc[:, bid] = torch.where(ok[..., None], new, cur)

    def write_root(self, root_state: torch.Tensor, env_ids, body: int = 0) -> None:
        """root_state (N, 13) [pos, wxyz, link-origin lin vel (world), ang vel (world)] of a free-root body."""
        rows = torch.as_tensor(env_ids, device=self.device, dtype=torch.long) if env_ids is not None else None
        for k, worlds, pos in self.sim.split(rows):
            qadr, dadr = self._free[k][body]
            if qadr < 0:
                continue  # not a free root: the full object state write sets it
            s = self.sim.sims[k]
            w = torch.arange(s.nworld, device=self.device) if worlds is None else worlds
            st = root_state if pos is None else root_state[pos]
            s.qpos[w, qadr:qadr + 7] = st[:, 0:7]
            s.qvel[w, dadr:dadr + 3] = st[:, 7:10]
            s.qvel[w, dadr + 3:dadr + 6] = quat_apply_inverse(st[:, 3:7], st[:, 10:13])
        self.sim.kinematics_stale = True
        self._clock.bump()


class ObjectView:
    """mjlab Entity surface of one hand's object (its primary body); alias rows (the left hand sharing the
    right hand's body in a mixed group) read that body and never write."""

    is_fixed_base = False

    def __init__(self, bodies: BodySet, alias: torch.Tensor | None, gid: int) -> None:
        self._b = bodies
        self.device = bodies.device
        self._alias = alias
        self.indexing = _Indexing(torch.tensor([gid], device=self.device))
        B = bodies.sim.num_envs
        self._default_root_state = torch.zeros(B, 13, device=self.device)
        self._default_root_state[:, 3] = 1.0
        self.data = ObjectData(self)

    def _state(self):
        p, q, v, w = self._b.state()
        return p[:, 0], q[:, 0], v[:, 0], w[:, 0]

    def write_root_state_to_sim(self, root_state, env_ids=None) -> None:
        ids = torch.arange(self._b.sim.num_envs, device=self.device) if env_ids is None else \
            torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if self._alias is not None:
            keep = ~self._alias[ids]
            ids, root_state = ids[keep], root_state[keep]
        if ids.numel():
            self._b.write_root(root_state, ids)

    def write_external_wrench_to_sim(self, forces, torques, env_ids=None) -> None:
        B = self._b.sim.num_envs
        f = torch.zeros(B, self._b.P, 3, device=self.device)
        t = torch.zeros_like(f)
        rows = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        f[rows, 0] = forces.reshape(-1, 3)
        t[rows, 0] = torques.reshape(-1, 3)
        mask = torch.zeros(B, self._b.P, dtype=torch.bool, device=self.device)
        mask[rows, 0] = True
        if self._alias is not None:
            mask &= ~self._alias[:, None]
        self._b.write_wrench(f, t, mask)

    def reset(self, env_ids=None) -> None:
        pass


def _quat_mat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, np.float64))
    return R.reshape(3, 3)


# ── contacts ─────────────────────────────────────────────────────────────────────────────────────


class ContactLinks:
    """Per-link net contact force of both hands (B, 2 * L, 3): every contact of every geom of the link's body
    (the PhysX per-link sensor), from the last solve; zero for environments reset since the last step."""

    def __init__(self, sim: MultiSim, task_models, links: dict[str, list[str]]) -> None:
        dev = sim.device
        self.sim, self.device = sim, dev
        self.sides = list(links)
        self.L = len(links[self.sides[0]])
        names = [b for s in self.sides for b in links[s]]
        self.link_names = names
        self._geom_link, self.body_link = [], []
        for tm in task_models:
            jm = tm.mjm
            bl = body_link_table(jm, names)
            self.body_link.append(bl)
            gl = [bl[int(jm.geom_bodyid[g])] for g in range(jm.ngeom)]
            self._geom_link.append(_t(gl + [-1], dev, torch.long))       # index -1 (flex) maps to the sentinel
        # Without physics (the deployment state source) the forces come from the frames' contact records,
        # written by frames.FrameContacts; until the first one they are zero, as after a training reset.
        self._step = -1 if getattr(sim, "simulates", True) else sim.steps
        self._force = torch.zeros(sim.num_envs, len(names), 3, device=dev)
        self.reset_since_step = torch.zeros(sim.num_envs, dtype=torch.bool, device=dev)

    def force(self) -> torch.Tensor:
        if self._step != self.sim.steps:
            self.sim.contact_forces()
            parts = []
            for k, s in enumerate(self.sim.sims):
                g = s.contact_geom.long()
                gl = self._geom_link[k]
                valid = torch.arange(s.naconmax, device=self.device) < s.nacon[0]
                net = link_net_force(gl[g[:, 0]], gl[g[:, 1]], s.contact_force[:, :3], s.contact_world.long(),
                                     valid, s.nworld, 2 * self.L)
                parts.append(net)
            self._force = torch.cat(parts, 0)
            self._step = self.sim.steps
            self.reset_since_step.zero_()
        return torch.where(self.reset_since_step[:, None, None], torch.zeros_like(self._force), self._force)

    def side(self, side: str) -> torch.Tensor:
        i = self.sides.index(side)
        return self.force()[:, i * self.L:(i + 1) * self.L]


def body_link_table(m: mujoco.MjModel, links: list[str]) -> list[int]:
    """Per body: the contact link it belongs to (itself or its nearest listed ancestor; fixed children such as
    pads count for their link), -1 for bodies outside the links."""
    index = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n): i for i, n in enumerate(links)}
    out = []
    for b in range(m.nbody):
        a = b
        while a > 0 and a not in index:
            a = int(m.body_parentid[a])
        out.append(index.get(a, -1))
    return out


class LinkBank(LinkContactBank):
    """The native SDF-gated contact bank, fed by ContactLinks instead of PhysX link sensors."""

    def __init__(self, links: ContactLinks, side: str, clock, device: str) -> None:
        super().__init__([], clock, device)
        self._links = links
        self.side = side

    def force(self) -> torch.Tensor:
        s = self._fresh()
        if "force" not in s:
            s["force"] = self._links.side(self.side)
        return s["force"]


# ── scene and sim adapters ───────────────────────────────────────────────────────────────────────


class _ModelTables:
    """The batched model fields the native terms read (mass for the disabled perturbation, gravity for the
    constant gravity curriculum, which on Isaac is likewise not applied to the physics)."""

    def __init__(self, device: str) -> None:
        self.body_mass = torch.ones(1, 3, device=device)
        self.body_inertia = torch.ones(1, 3, 3, device=device)
        self.body_iquat = torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 3], device=device)
        self.opt = SimpleNamespace(gravity=np.array([0.0, 0.0, -9.81]))


class SimAdapter:
    def __init__(self, sim: MultiSim) -> None:
        self.multi = sim
        self.device = sim.device
        self.model = _ModelTables(sim.device)
        sleep = int(mujoco.mjtEnableBit.mjENBL_SLEEP) if hasattr(mujoco.mjtEnableBit, "mjENBL_SLEEP") else 0
        self.mj_model = SimpleNamespace(opt=SimpleNamespace(enableflags=sleep))  # the Isaac adapter's flag
        self.data = SimpleNamespace()
        self._clock: _FreshnessClock | None = None
        self.scene: "SceneAdapter | None" = None

    def step(self) -> None:
        self.multi.step()
        if self.scene is not None:
            self.scene.contacts.reset_since_step.zero_()

    def forward(self) -> None:
        self.multi.refresh()
        if self._clock is not None:
            self._clock.bump()

    def sense(self) -> None:
        pass

    def reset(self, env_ids=None) -> None:
        pass

    def expand_model_fields(self, fields) -> None:
        if fields:
            raise NotImplementedError(f"domain-randomization model fields are not supported: {fields}")


class SceneAdapter:
    def __init__(self, sim: MultiSim, clock: _FreshnessClock) -> None:
        self.multi = sim
        self.device = sim.device
        self._clock = clock
        self.entities: dict[str, object] = {}
        self.sensors: dict[str, object] = {}
        self.sensor_context = None
        self._origins = torch.zeros(sim.num_envs, 3, device=sim.device)
        self.robot: RobotView | None = None
        self.object_bodies: dict[str, BodySet] = {}
        self.contacts: ContactLinks | None = None

    num_envs = property(lambda self: self.multi.num_envs)
    env_origins = property(lambda self: self._origins)

    def __getitem__(self, name: str):
        if name in self.entities:
            return self.entities[name]
        if name in self.sensors:
            return self.sensors[name]
        raise KeyError(name)

    def __contains__(self, name: str) -> bool:
        return name in self.entities or name in self.sensors

    def keys(self):
        return list(self.entities) + list(self.sensors)

    def write_data_to_sim(self) -> None:
        self.robot.write_targets()

    def update(self, dt: float) -> None:
        pass

    def reset(self, env_ids=None) -> None:
        rows = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        for k, worlds, pos in self.multi.split(None if env_ids is None else torch.as_tensor(env_ids)):
            s = self.multi.sims[k]
            if worlds is None:
                s.xfrc.zero_()
            else:
                s.xfrc[worlds] = 0.0
        self.contacts.reset_since_step[rows] = True
        self._clock.bump()

    def set_object_reference(self, refs: list[dict]) -> None:
        """Per task: its object joints' (qpos address, dof address) layout and the clip's 60 Hz reference
        qpos / qvel in the same joint order (refs[k] = {"joint_names", "qpos", "qvel"})."""
        self._obj_ref = []
        for s, ref in zip(self.multi.sims, refs):
            jm, tm = s.tm.mjm, s.tm
            qadr, dadr = [], []
            for n in ref["joint_names"]:
                j = tm.joint[n]
                width = {int(mujoco.mjtJoint.mjJNT_FREE): (7, 6), int(mujoco.mjtJoint.mjJNT_BALL): (4, 3)}.get(
                    int(jm.jnt_type[j]), (1, 1))
                qadr += list(range(jm.jnt_qposadr[j], jm.jnt_qposadr[j] + width[0]))
                dadr += list(range(jm.jnt_dofadr[j], jm.jnt_dofadr[j] + width[1]))
            q = torch.as_tensor(ref["qpos"], device=self.device, dtype=torch.float32)
            v = torch.as_tensor(ref["qvel"], device=self.device, dtype=torch.float32)
            if q.shape[1] != len(qadr) or v.shape[1] != len(dadr):
                raise ValueError(f"{tm.name}: object reference width differs from the task model")
            self._obj_ref.append((_t(qadr, self.device, torch.long), _t(dadr, self.device, torch.long), q, v))

    def write_object_reference(self, env_ids: torch.Tensor, frames: torch.Tensor, zero_vel: bool) -> None:
        """Every object joint of the reset environments at its reference frame (all objects, passive ones
        included); frames (len(env_ids),) are frame indices into each environment's task clip."""
        for k, worlds, pos in self.multi.split(env_ids):
            s = self.multi.sims[k]
            qadr, dadr, q, v = self._obj_ref[k]
            f = frames[pos].clamp(max=q.shape[0] - 1)
            s.qpos[worlds[:, None], qadr] = q[f]
            s.qvel[worlds[:, None], dadr] = 0.0 if zero_vel else v[f]
        self.multi.kinematics_stale = True
        self._clock.bump()
