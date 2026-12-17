"""The native motion-tracking terms on the MJWarp backend, extended to the §4.10 composite objects.

A hand's object is a set of bodies of its task (motion set, primary first; the contact set is a subset).
Geometric terms are evaluated per body: point cloud observation and reference delta, point-cloud matching
reward (radius normalised per body), SDF / normals and the contact gating (minimum over the contact set),
object assist (each motion-set body pulled to its own reference), drop termination and the success metrics
(worst body). Pose terms (object pose in the wrist frame, future window, velocities) keep the primary body. With
a single body every term reduces to the native expression; rigid tasks also keep the native point sampling.
Resets write every object joint of the task (free roots, hinges, carried and passive objects) at the reset
frame of the reference.

The robot's wrist coordinates carry a base rotation per clip (flashdex_h2r.wrist): the robot view reads them
back nearest the command's current reference, and the reference forward kinematics runs clip by clip on the
wrist chain with that clip's bases.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from mjlab.utils.lab_api.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_conjugate,
    quat_error_magnitude,
    quat_from_matrix,
    quat_mul,
)

from envs.object_points import obj_surface_keypoints
from envs.observations.base import _rotate_vec_world_to_wrist
from envs.observations.motion_tracking import MotionTrackingObs
from envs.rewards.base import _cmd, _mean_over_sides, _side_idx
from envs.rewards.motion_tracking import MotionTrackingRewards, _worst_k_mean
from envs.terminations.motion_tracking import MotionTrackingTerminations, side_fail
from evaluation.callbacks.rollout_record import RolloutRecord
from simulator.isaacsim.commands_isaac import IsaacMotionTrackingCommand, IsaacMotionTrackingCommandCfg
from utils.sdf import bake_object_sdf_grid

SURFACE = {"candidate_count": 16384, "seed": 0}  # the bench scoring sampler (conf/evaluation/metrics)


def sample_surface(vertices: np.ndarray, faces: np.ndarray, n: int, identity: str) -> np.ndarray:
    """Area-weighted triangle candidates, then deterministic farthest-point sampling from the first candidate
    (the benchmark's surface sampling, reimplemented here)."""
    tri = np.asarray(vertices, np.float64)[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    keep = area > 0
    tri, w = tri[keep], area[keep] / area[keep].sum()
    seed = int.from_bytes(hashlib.sha256(f'{SURFACE["seed"]}:{identity}'.encode()).digest()[:16], "big")
    rng = np.random.Generator(np.random.PCG64(seed))
    count = SURFACE["candidate_count"]
    t = tri[rng.choice(len(tri), size=count, p=w)]
    u, v = rng.random((2, count))
    r = np.sqrt(u)
    cand = (1 - r[:, None]) * t[:, 0] + (r * (1 - v))[:, None] * t[:, 1] + (r * v)[:, None] * t[:, 2]
    chosen, dist, idx = [], np.full(count, np.inf), 0
    for i in range(n):
        chosen.append(idx)
        dist = np.minimum(dist, np.sum((cand - cand[idx]) ** 2, axis=1))
        idx = int(np.argmax(dist))
    return cand[chosen]


@dataclass(kw_only=True)
class H2RMotionTrackingCommandCfg(IsaacMotionTrackingCommandCfg):
    def build(self, env) -> "H2RMotionTrackingCommand":
        return H2RMotionTrackingCommand(self, env)


class H2RMotionTrackingCommand(IsaacMotionTrackingCommand):
    def __init__(self, cfg, env) -> None:
        if cfg.ref_noise.enable or cfg.object.static_offset.enable or cfg.object.perturb.enabled:
            raise NotImplementedError("ref_noise / static_offset / perturb assume one rigid object per hand")
        super().__init__(cfg, env)
        self._load_h2r_bodies()
        self.robot.anchor_fn = lambda: self.ref_joint_pos

    _REF_FK = ("_robot_ref_tip_pos", "_robot_ref_level1_pos", "_robot_ref_all_pos", "_robot_ref_all_lin_vel",
               "_robot_ref_tip_lin_vel", "_robot_ref_wrist_pos", "_robot_ref_wrist_quat")

    def _compute_robot_ref_state(self) -> None:
        """The native reference forward kinematics, clip by clip on the wrist chain with the clip's bases."""
        lib, robot = self.motion_lib, self.robot
        joint_pos, joint_vel, spec_fn = lib.robot_joint_pos, lib.robot_joint_vel, robot.cfg.spec_fn
        parts: dict[str, list] = {k: [] for k in self._REF_FK}
        try:
            for clip, (a, n) in enumerate(zip(lib.length_starts.tolist(), lib._motion_num_frames.tolist())):
                bases = {side: robot.case_bases[clip, i].numpy() for i, side in enumerate(("left", "right"))}
                lib.robot_joint_pos, lib.robot_joint_vel = joint_pos[a:a + n], joint_vel[a:a + n]
                robot.cfg.spec_fn = lambda b=bases: robot.spec_for(b)
                super()._compute_robot_ref_state()
                for k in self._REF_FK:
                    parts[k].append(getattr(self, k))
        finally:
            lib.robot_joint_pos, lib.robot_joint_vel, robot.cfg.spec_fn = joint_pos, joint_vel, spec_fn
        for k in self._REF_FK:
            setattr(self, k, torch.cat(parts[k], 0))

    # ── packed composite data ──────────────────────────────────────────────────────────────────

    def _packed(self) -> dict:
        p = getattr(self, "_h2r_packed_cache", None)
        if p is None:
            p = torch.load(str(self.cfg.motion_file), map_location="cpu", weights_only=False)
            self._h2r_packed_cache = p
        return p

    def _load_h2r_bodies(self) -> None:
        p, dev = self._packed(), self.device
        self._body_ref = {}
        for side in self._side_list:
            self._body_ref[side] = {k: p[f"obj_{side}_body_{k}"].to(dev) for k in ("pos", "rotmat", "vel", "angvel")}
            self._body_ref[side]["count"] = p[f"obj_{side}_body_count"].to(dev)
            self._body_ref[side]["contact"] = p[f"obj_{side}_body_contact"].to(dev)
        self._load_h2r_points()

    def _load_h2r_points(self) -> None:
        """(S, 128, 3) object-local points and (S, 128) body index per side: the native points for slots with
        one body, the bench sampler per body (128 split evenly) for composite slots."""
        p, pool = self._packed(), Path(str(self.cfg.motion_file)).resolve().parent
        self._h2r_points, self._h2r_point_body = {}, {}
        n_points = 128
        native = obj_surface_keypoints(self, self.device, n_points, 2048)
        for side in self._side_list:
            pts = native[side].clone()
            if pts.dim() == 2:
                pts = pts[None]
            body = torch.zeros(pts.shape[0], n_points, dtype=torch.long, device=self.device)
            for s, dirs in enumerate(p[f"{side}_object_body_mesh_dirs"]):
                if len(dirs) == 1:
                    continue
                import trimesh

                split = [n_points // len(dirs) + (1 if i < n_points % len(dirs) else 0) for i in range(len(dirs))]
                rows, idx = [], []
                for b, (d, k) in enumerate(zip(dirs, split)):
                    mesh = trimesh.load(pool / d / "visual.obj", force="mesh", process=False)
                    rows.append(sample_surface(mesh.vertices, mesh.faces, k, Path(d).name))
                    idx += [b] * k
                pts[s] = torch.as_tensor(np.concatenate(rows), dtype=torch.float32, device=self.device)
                body[s] = torch.as_tensor(idx, device=self.device)
            self._h2r_points[side] = pts
            self._h2r_point_body[side] = body

    def h2r_points(self, side: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Per env object-local points (B, 128, 3) and their body index (B, 128)."""
        slot = self.active_obj_slot(side)
        return self._h2r_points[side][slot], self._h2r_point_body[side][slot]

    # ── per-body states ────────────────────────────────────────────────────────────────────────

    def body_valid(self, side: str) -> torch.Tensor:
        """(B, P) motion-set bodies that exist for each env's clip."""
        cnt = self._body_ref[side]["count"][self.motion_ids]
        P = self._body_ref[side]["pos"].shape[1]
        return torch.arange(P, device=self.device)[None] < cnt[:, None]

    def ref_body(self, side: str, flat_ids: torch.Tensor | None = None):
        ids = self._motion_flat_ids if flat_ids is None else flat_ids
        r = self._body_ref[side]
        return r["pos"][ids], r["rotmat"][ids], r["vel"][ids], r["angvel"][ids]

    def sim_body(self, side: str):
        """(B, P, ...) pos, wxyz, link-origin lin vel, ang vel of the side's motion-set bodies."""
        return self._env.scene.object_bodies[side].state()

    # ── SDF over the contact set ───────────────────────────────────────────────────────────────

    def _init_object_sdf(self, cfg) -> None:
        self._obj_sdf_grids = {}
        self._obj_sdf_extent = float(cfg.object.sdf.grid_extent)
        self._obj_sdf_n = int(cfg.object.sdf.grid_n)
        p, pool = self._packed(), Path(str(cfg.motion_file)).resolve().parent
        self._sdf_body = {}
        for side in self.motion_lib.hand_sides:
            dirs_all = p[f"{side}_object_body_mesh_dirs"]
            contact = p[f"obj_{side}_body_contact"]
            cmax = max(int(contact[s].sum()) for s in range(len(dirs_all)))
            grids, body_idx, valid = [], [], []
            for s, dirs in enumerate(dirs_all):
                cb = [b for b in range(len(dirs)) if bool(contact[s, b])]
                g = [bake_object_sdf_grid(str(pool / dirs[b] / "visual.obj"), 1.0, self._obj_sdf_extent,
                                          self._obj_sdf_n, device=str(self.device)) for b in cb]
                pad = cmax - len(g)
                grids.append(torch.stack(g + [torch.zeros_like(g[0])] * pad))
                body_idx.append(cb + [cb[-1]] * pad)
                valid.append([True] * len(cb) + [False] * pad)
            self._obj_sdf_grids[side] = torch.stack(grids)                       # (S, C, 4, N, N, N)
            self._sdf_body[side] = (torch.as_tensor(body_idx, device=self.device),
                                    torch.as_tensor(valid, device=self.device))

    def _packing(self, slot: torch.Tensor, S: int):
        """Env -> (slot, row) packing of the native grouped grid_sample. Each env's slot is fixed (per-env-object
        mode: training draws and evaluation plans stay on the env's own slot), so it is computed once."""
        key = (S, slot.shape[0])
        cache = self.__dict__.setdefault("_h2r_packing", {})
        if key not in cache:
            if not torch.equal(slot, self.active_obj_slot("right")):
                raise RuntimeError("SDF packing assumes the per-env slots")
            order = torch.argsort(slot)
            counts = torch.bincount(slot, minlength=S)
            starts = torch.cumsum(torch.cat([counts.new_zeros(1), counts[:-1]]), 0)
            within = torch.arange(slot.shape[0], device=self.device) - starts[slot[order]]
            cache[key] = (order, within, int(counts.max().item()))
        return cache[key]

    def _query_grid(self, grid: torch.Tensor, slot: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        """The native packed grid_sample of a slot-indexed (S, 4, N, N, N) grid at object-local points."""
        S = grid.shape[0]
        B, K = local.shape[0], local.shape[1]
        norm_zyx = (local / self._obj_sdf_extent).flip(-1)
        order, within, n_max = self._packing(slot, S)
        packed = norm_zyx.new_zeros(S, n_max, K, 3)
        packed[slot[order], within] = norm_zyx[order]
        o = torch.nn.functional.grid_sample(grid, packed.reshape(S, n_max * K, 1, 1, 3), mode="bilinear",
                                            padding_mode="border", align_corners=True)
        o = o.view(S, 4, n_max, K).permute(0, 2, 3, 1)
        out = norm_zyx.new_empty(B, K, 4)
        out[order] = o[slot[order], within]
        return out

    def sdf_query(self, world_pts, side, obj_trans=None, obj_quat=None, env_ids=None):
        """(sdf, grad_world) of the side's contact set: the nearest body's signed distance and outward normal."""
        from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

        if side not in self._obj_sdf_grids:
            raise KeyError(f"sdf_query: no SDF grid for side {side!r}")
        if obj_trans is not None or obj_quat is not None or env_ids is not None:
            raise NotImplementedError("pose overrides belong to the disabled ref_noise path")
        squeeze = world_pts.dim() == 2
        if squeeze:
            world_pts = world_pts.unsqueeze(1)
        B, K = world_pts.shape[0], world_pts.shape[1]
        slot = self.active_obj_slot(side)
        bidx, bvalid = self._sdf_body[side]
        pos, quat, _, _ = self.sim_body(side)
        grids = self._obj_sdf_grids[side]
        best_sdf, best_grad = None, None
        rows = torch.arange(B, device=self.device)
        for c in range(grids.shape[1]):
            b = bidx[slot, c]
            t, q = pos[rows, b], quat[rows, b]
            qk = q[:, None, :].expand(B, K, 4)
            local = quat_apply_inverse(qk, world_pts - t[:, None, :])
            out = self._query_grid(grids[:, c], slot, local)
            sdf = out[..., 0]
            g = out[..., 1:]
            g = quat_apply(qk, g / g.norm(dim=-1, keepdim=True).clamp(min=1e-6))
            sdf = torch.where(bvalid[slot, c][:, None], sdf, torch.full_like(sdf, float("inf")))
            if best_sdf is None:
                best_sdf, best_grad = sdf, g
            else:
                closer = sdf < best_sdf
                best_sdf = torch.where(closer, sdf, best_sdf)
                best_grad = torch.where(closer[..., None], g, best_grad)
        if squeeze:
            best_sdf, best_grad = best_sdf.squeeze(1), best_grad.squeeze(1)
        return best_sdf, best_grad

    # ── metrics (worst body), assist (every body), resets (every object joint) ─────────────────

    def _update_metrics(self) -> None:
        super()._update_metrics()
        if not self.has_objects:
            return
        for side in self._side_list:
            p = side[0]
            rp, rR, _, _ = self.ref_body(side)
            sp, sq, _, _ = self.sim_body(side)
            valid = self.body_valid(side)
            et = torch.norm(rp - sp, dim=-1)
            er = quat_error_magnitude(quat_from_matrix(rR), sq)
            self.metrics[f"error_obj_trans_{p}"] = torch.where(valid, et, torch.zeros_like(et)).amax(dim=1)
            self.metrics[f"error_obj_rot_{p}"] = torch.where(valid, er, torch.zeros_like(er)).amax(dim=1)

    def _apply_object_assist(self) -> None:
        if not (self.cfg.object.pin_objects and self.has_objects):
            return
        if self.cfg.object.pin_mode == "none":
            return
        if self.cfg.object.pin_mode != "xfrc":
            raise ValueError(f"unknown pin_mode={self.cfg.object.pin_mode!r}")
        x = self.cfg.object.xfrc
        if float(x.omega_rot) > 0.0 or float(x.contact_scale) < 1.0 or x.implicit_damping or not x.rot_inertia_scale:
            raise NotImplementedError("H2R assist implements the flashdexretarget xfrc configuration")
        col = lambda t: t.reshape(t.shape[0], 1, -1).to(self.device)  # noqa: E731  (B,) or (B, 3) -> (B, 1, k)
        kp_pos = col(self._xfrc_kp_pos_env) if self._xfrc_kp_pos_env is not None else x.kp.pos
        kd_pos = col(self._xfrc_kv_pos_env) if self._xfrc_kv_pos_env is not None else x.kd.pos
        kp_rot = col(self._xfrc_kp_rot_env) if self._xfrc_kp_rot_env is not None else x.kp.rot
        kd_rot = col(self._xfrc_kv_rot_env) if self._xfrc_kv_rot_env is not None else x.kd.rot
        fr = self._xfrc_force_range
        scene = self._env.scene
        for side in self._side_list:
            bodies = scene.object_bodies[side]
            rp, rR, rv, rw = self.ref_body(side)
            sp, sq, sv, sw = self.sim_body(side)
            if not x.vel_feedforward:
                rv, rw = torch.zeros_like(sv), torch.zeros_like(sw)
            force = kp_pos * (rp - sp) + kd_pos * (rv - sv)
            aa = axis_angle_from_quat(quat_mul(quat_from_matrix(rR), quat_conjugate(sq)))
            Rs = matrix_from_quat(sq)
            I_world = Rs @ bodies.inertia() @ Rs.transpose(-1, -2)
            torque = torch.einsum("bpij,bpj->bpi", I_world, kp_rot * aa + kd_rot * (rw - sw))
            if fr is not None:
                force, torque = force.clamp(-fr, fr), torque.clamp(-fr, fr)
            mask = self.body_valid(side)
            alias = getattr(scene, "alias_left", None)
            if side == "left" and alias is not None:
                mask = mask & ~alias[:, None]
            bodies.write_wrench(force, torque, mask)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self._env.scene.write_object_reference(env_ids, self.motion_steps[env_ids], bool(self.cfg.object.zero_init_vel))
        self._obj_state_version = getattr(self, "_obj_state_version", 0) + 1


# ── observations, rewards, terminations ──────────────────────────────────────────────────────────


def _body_points_world(command: H2RMotionTrackingCommand, side: str, pos, R, pts, idx) -> torch.Tensor:
    rows = torch.arange(pts.shape[0], device=pts.device)[:, None]
    return pos[rows, idx] + torch.einsum("bpij,bpj->bpi", R[rows, idx], pts)


class H2RMotionTrackingObs(MotionTrackingObs):
    @staticmethod
    def obj_point_cloud_wrist(env, command_name: str, n_points: int = 128, n_obj_verts: int = 2048) -> torch.Tensor:
        """Per-body object surface points at the current sim poses, per-side wrist frame."""
        command = cast(H2RMotionTrackingCommand, env.command_manager.get_term(command_name))
        out = []
        for side in command._side_list:
            pts, idx = command.h2r_points(side)
            sp, sq, _, _ = command.sim_body(side)
            out.append(_body_points_world(command, side, sp, matrix_from_quat(sq), pts, idx))
        world = torch.stack(out, dim=1)
        rel = world - command.robot_wrist_trans_w[:, :, None, :]
        wrist = _rotate_vec_world_to_wrist(rel, command)
        return wrist.reshape(wrist.shape[0], -1)

    @staticmethod
    def ref_future_obj_point_cloud_delta_wrist(env, command_name: str, n_points: int = 128,
                                               n_obj_verts: int = 2048) -> torch.Tensor:
        """Per-point next-reference minus current-sim position, per body, per-side wrist frame."""
        command = cast(H2RMotionTrackingCommand, env.command_manager.get_term(command_name))
        nfi = command._next_motion_flat_ids()
        out = []
        for side in command._side_list:
            pts, idx = command.h2r_points(side)
            sp, sq, _, _ = command.sim_body(side)
            np_, nR, _, _ = command.ref_body(side, nfi)
            cur = _body_points_world(command, side, sp, matrix_from_quat(sq), pts, idx)
            nxt = _body_points_world(command, side, np_, nR, pts, idx)
            out.append(nxt - cur)
        d = _rotate_vec_world_to_wrist(torch.stack(out, dim=1), command)
        return d.reshape(d.shape[0], -1)


class H2RMotionTrackingRewards(MotionTrackingRewards):
    @staticmethod
    def _obj_pcd_match_error_exp(env, command_name: str, scale: float, side: str, n_points: int = 128,
                                 n_obj_verts: int = 2048, topk_frac: float = 1.0, topk: int = 0,
                                 deadband: float = 0.0, norm_radius: float = 0.0) -> torch.Tensor:
        command = cast(H2RMotionTrackingCommand, _cmd(env, command_name))
        pts, idx = command.h2r_points(side)
        if norm_radius > 0.0:  # per body: each body's points rescaled to norm_radius
            P = int(command._body_ref[side]["pos"].shape[1])
            norm = pts.norm(dim=-1)
            onehot = torch.nn.functional.one_hot(idx, P).to(pts.dtype)          # (B, K, P)
            body_max = (norm[..., None] * onehot).amax(dim=1).clamp_min(1e-6)     # (B, P)
            pts = pts * (norm_radius / body_max.gather(1, idx))[..., None]
        rp, rR, _, _ = command.ref_body(side)
        sp, sq, _, _ = command.sim_body(side)
        rows = torch.arange(pts.shape[0], device=pts.device)[:, None]
        dR = rR[rows, idx] - matrix_from_quat(sq)[rows, idx]
        dt = rp[rows, idx] - sp[rows, idx]
        d = (dt + torch.einsum("bpij,bpj->bpi", dR, pts)).norm(dim=-1)
        error = _worst_k_mean(d, topk, topk_frac)
        if deadband > 0.0:
            error = torch.clamp(error - deadband, min=0.0)
        rew = torch.exp(-scale * error)
        ungated = getattr(command, "_pcd_ungated", None)
        if ungated is None:
            ungated = command._pcd_ungated = {}
        ungated[side] = rew
        return rew

    @staticmethod
    def tracking_obj_pcd_match_error_exp(env, command_name: str, scale: float, n_points: int = 128,
                                         n_obj_verts: int = 2048, topk_frac: float = 1.0, topk: int = 0,
                                         deadband: float = 0.0, side: str | None = None,
                                         norm_radius: float = 0.0) -> torch.Tensor:
        return _mean_over_sides(
            env, command_name, side,
            lambda s: H2RMotionTrackingRewards._obj_pcd_match_error_exp(
                env, command_name, scale, s, n_points, n_obj_verts, topk_frac, topk, deadband, norm_radius))


class H2RMotionTrackingTerminations(MotionTrackingTerminations):
    @staticmethod
    def object_dropped(env, command_name: str, drop_margin: float, floor_z: float | None = None) -> torch.Tensor:
        """Any motion-set body more than drop_margin below its reference (native: the hand's object)."""
        command = cast(H2RMotionTrackingCommand, env.command_manager.get_term(command_name))
        per_side = []
        for side in command._side_list:
            rp, _, _, _ = command.ref_body(side)
            sp, _, _, _ = command.sim_body(side)
            low = sp[..., 2] < (rp[..., 2] - drop_margin)
            if floor_z is not None:
                low = low | (sp[..., 2] < floor_z)
            per_side.append((low & command.body_valid(side)).any(dim=1))
        dropped = torch.stack(per_side, dim=1)
        side_fail(env, "object_dropped", dropped)
        return torch.any(dropped, dim=-1)


class H2RRolloutRecord(RolloutRecord):
    """The native success-archive record plus what open-loop replay needs: the reset joint state and, per
    step, the joint position targets the step was simulated with (after action decoding and filtering)."""

    def on_start(self, env) -> None:
        super().on_start(env)
        if not self.enabled:
            return
        robot = self.cmd.robot
        self._initial = torch.cat([robot.data.joint_pos, robot.data.joint_vel], -1).detach().to("cpu")
        self._targets: list[torch.Tensor] = []

    def on_step(self, env) -> None:
        super().on_step(env)
        if self.enabled:
            self._targets.append(self.cmd.robot.data.joint_pos_target.detach().to("cpu", torch.float32))

    def collect_state(self, active_mask=None):
        out = super().collect_state(active_mask)
        if not self.enabled:
            return out
        sel = slice(None) if active_mask is None else active_mask.cpu()
        out["initial"] = self._initial[sel]
        out["targets"] = torch.stack(self._targets, 0)[:, sel] if self._targets else None
        return out

    def rollout_arrays(self, states, env_index):
        out = super().rollout_arrays(states, env_index)
        if out is None:
            return None
        offset = 0
        for s in states:
            n = int(s["valid_steps_per_env"].shape[0])
            if env_index < offset + n:
                row = env_index - offset
                steps = out["joint_pos"].shape[0]
                J = self.cmd.robot.num_joints
                out["initial_joint_pos"] = s["initial"][row, :J].numpy()
                out["initial_joint_vel"] = s["initial"][row, J:].numpy()
                out["joint_pos_target"] = s["targets"][:steps, row].numpy()
                out["joint_names"] = np.array(self.cmd.robot.joint_names)
                return out
            offset += n
        return out
