"""One sealed benchmark task -> the method's clip (native human_demo/<clip>.npz layout, 60 Hz) and object sets.

Hand reference: the task's decoded MANO joints/vertices and world wrist rotation go through the native
clips.mano_reference (native fingertip vertices, wrist rebase) and the native 30 -> 60 Hz resampling. Three
copies of the first frame lead the clip so that, after the native IK smoothing drops three frames, frame k of
the method's reference is common time k / 60 s.

Objects: each hand gets one interaction object by the native rule of the task's dataset (TACO: wrist-centre
assignment, OakInk2: MANO-link contact counts, HOT3D, ARCTIC and DexterHand: the single object).
Its parts form the hand's contact set; the part with the most link contacts is the primary part (its pose
drives the native per-hand object terms). An object no hand holds but that one hand's object touches most
joins that hand's motion set (§4.10 of the integration plan); the rest stay passive.
"""

from __future__ import annotations

import functools
import itertools
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from h2r_io import mano as h2r_mano
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from retarget.human_demo import clips as C
from retarget.human_demo.sources.base import _resample

FPS = 60.0
PAD_FRAMES = 3                                  # frames the native best_run smoothing drops
MANO_TIP_VERTEX = {                             # config/retarget/import_human_demo.yaml
    "right": {"thumb": 745, "index": 317, "middle": 444, "ring": 556, "pinky": 673},
    "left": {"thumb": 745, "index": 317, "middle": 445, "ring": 556, "pinky": 673},
}
CONTACT_M = 0.01                                # config/retarget/source/oakink2.yaml contact
NATIVE_RULE = {"taco": "taco", "oakink2": "oakink2", "hot3d": "single", "arctic": "single", "dexterhand": "single"}


# ── geometry of the task model ───────────────────────────────────────────────────────────────────


@dataclass
class BodyMesh:
    """Triangle mesh of one body's visual geom(s) in the body frame."""

    vertices: np.ndarray
    faces: np.ndarray


def _geom_mesh_local(m: mujoco.MjModel, g: int) -> tuple[np.ndarray, np.ndarray]:
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(np.float64)
    f = m.mesh_face[m.mesh_faceadr[mid]: m.mesh_faceadr[mid] + m.mesh_facenum[mid]].astype(np.int64)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    return v @ R.reshape(3, 3).T + m.geom_pos[g], f


def body_visual_mesh(m: mujoco.MjModel, geom_names) -> BodyMesh:
    """Concatenated visual mesh geoms of one body, in that body's frame (the bench scoring surface)."""
    verts, faces, n = [], [], 0
    for name in geom_names:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if g < 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError(f"visual geom {name!r} is not a mesh in the task model")
        v, f = _geom_mesh_local(m, g)
        verts.append(v)
        faces.append(f + n)
        n += len(v)
    return BodyMesh(np.concatenate(verts), np.concatenate(faces))


def body_collision_geoms(m: mujoco.MjModel, body: str) -> list[int]:
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]


# ── MANO skinning (OakInk2 rule) ─────────────────────────────────────────────────────────────────


class _NoChumpy(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return type(name, (), {"__setstate__": lambda self, state: self.__dict__.update(state)})
        return super().find_class(module, name)


@functools.cache
def mano_link_of_vertex(mano_dir: str, side: str) -> np.ndarray:
    """(778,) MANO link each vertex follows: argmax of the skinning weights (smplx lbs_weights)."""
    path = Path(mano_dir) / f"MANO_{side.upper()}.pkl"
    with h2r_mano.legacy_mano_pickle(), open(path, "rb") as fh:
        weights = np.asarray(_NoChumpy(fh, encoding="latin1").load()["weights"])
    return weights.argmax(1)


# ── per-hand reference ───────────────────────────────────────────────────────────────────────────


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(q[..., [1, 2, 3, 0]]).as_matrix()


def _pad(x: np.ndarray) -> np.ndarray:
    return np.concatenate([np.repeat(x[:1], PAD_FRAMES, axis=0), x], axis=0)


def hand_arrays(hand, side: str, src_hz: float) -> dict[str, np.ndarray]:
    """Native mano_<side>_* clip arrays at 60 Hz (padded) from the task's decoded hand."""
    joints16 = np.asarray(hand.joints_m[:, :16], np.float64)
    verts = np.asarray(hand.vertices_m, np.float64)
    rot = _quat_to_mat(np.asarray(hand.mano_quat[:, 0], np.float64))
    wrist_pos, wrist_rot, joints20 = C.mano_reference(joints16, verts, rot, side, MANO_TIP_VERTEX[side])
    return {
        f"mano_{side}_wrist_pos": _pad(_resample(wrist_pos.astype(np.float64), src_hz, FPS)).astype(np.float32),
        f"mano_{side}_wrist_rot": _pad(_resample(wrist_rot.astype(np.float64), src_hz, FPS, rot=True)).astype(np.float32),
        f"mano_{side}_joints": _pad(_resample(joints20.astype(np.float64), src_hz, FPS)).astype(np.float32),
    }


def part_pose_60(demo, part: str) -> np.ndarray:
    """(T60 + pad, 4, 4) float64 world pose of one part, natively resampled (linear / slerp)."""
    pos, quat = demo.part_pose(part)
    rot = _quat_to_mat(np.asarray(quat, np.float64))
    pos = _resample(np.asarray(pos, np.float64), demo.reference_hz, FPS)
    rot = _resample(rot, demo.reference_hz, FPS, rot=True)
    pose = np.tile(np.eye(4), (len(pos), 1, 1))
    pose[:, :3, :3], pose[:, :3, 3] = rot, pos
    return _pad(pose)


def joint_angle_60(demo, joint) -> np.ndarray:
    return _pad(_resample(np.asarray(joint.position_rad, np.float64)[:, None], demo.reference_hz, FPS))[:, 0]


# ── object sets ──────────────────────────────────────────────────────────────────────────────────


@dataclass
class HandObjects:
    obj: str                         # interaction object the hand holds
    primary: str                     # its part driving the native per-hand terms
    motion: list[str]                # parts in the motion set, primary first
    contact: list[str]               # parts in the contact set (the held object's parts)
    carried: list[str] = field(default_factory=list)  # whole objects carried by the held one


@dataclass
class ObjectPlan:
    hands: dict[str, HandObjects]
    passive: list[str]
    counts: dict                     # the contact statistics behind the choices


class _Near:
    """Nearest-vertex distance below a bound (the native Source.near, on the task's body meshes)."""

    def __init__(self, meshes: dict[str, BodyMesh]):
        self.trees = {p: (cKDTree(mm.vertices), mm.vertices.min(0), mm.vertices.max(0)) for p, mm in meshes.items()}

    def __call__(self, part: str, pts: np.ndarray, bound: float) -> np.ndarray:
        tree, lo, hi = self.trees[part]
        d = np.full(len(pts), np.inf)
        box = ((pts >= lo - bound) & (pts <= hi + bound)).all(1)
        if box.any():
            d[box] = tree.query(pts[box], distance_upper_bound=bound)[0]
        return d


def _local(points: np.ndarray, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """(T, N, 3) world points -> part frame for per-frame poses (T, 3), (T, 3, 3)."""
    return np.einsum("tji,tnj->tni", rot, points - pos[:, None])


def plan_objects(task, meshes: dict[str, BodyMesh], mano_dir: str) -> ObjectPlan:
    demo = task.demo
    objects = demo.objects
    sides = list(task.hand_sides)
    part_of = {p: name for name, o in objects.items() for p in o.parts}
    poses = {p: demo.part_pose(p) for p in part_of}
    pose_rot = {p: _quat_to_mat(np.asarray(q, np.float64)) for p, (_, q) in poses.items()}
    pose_pos = {p: np.asarray(x, np.float64) for p, (x, _) in poses.items()}
    near = _Near(meshes)
    hands = demo.hands

    def link_counts(side: str) -> dict[str, int]:
        """Per part: MANO links x frames with a vertex within CONTACT_M of the part (native _held count)."""
        verts = np.asarray(hands[side].vertices_m, np.float64)
        link_of = mano_link_of_vertex(mano_dir, side)
        out = {}
        for p in part_of:
            local = _local(verts, pose_pos[p], pose_rot[p])
            d = near(p, local.reshape(-1, 3), CONTACT_M).reshape(verts.shape[:2]) < CONTACT_M
            out[p] = int(sum(int(d[:, link_of == k].any(1).sum()) for k in range(16)))
        return out

    rule = NATIVE_RULE.get(demo.dataset)
    if rule is None:
        raise ValueError(f"dataset {demo.dataset!r} has no FlashDexRetarget object-assignment rule")
    counts = {s: link_counts(s) for s in sides}
    held: dict[str, str] = {}
    if rule == "single" or len(objects) == 1:
        if len(objects) != 1:
            raise ValueError(f"{demo.dataset}: one interaction object expected, got {list(objects)}")
        held = {s: next(iter(objects)) for s in sides}
    elif rule == "taco":
        # base.assign: least total mean wrist - object-centre distance over permutations
        wrists = {s: np.asarray(hands[s].joints_m[:, 0], np.float64) for s in sides}
        centres = {}
        for name, o in objects.items():
            p = o.root_part
            centres[name] = pose_rot[p] @ meshes[p].vertices.mean(0) + pose_pos[p]
        dist = {(s, o): float(np.linalg.norm(w - c, axis=1).mean()) for s, w in wrists.items() for o, c in centres.items()}
        pick = min(itertools.permutations(centres, len(wrists)), key=lambda q: sum(dist[k] for k in zip(wrists, q)))
        held = dict(zip(wrists, pick))
    elif rule == "oakink2":
        # sources/oakink2._held: the object the hand's MANO links touch the most link-frames
        for s in sides:
            per_obj = {name: sum(counts[s][p] for p in o.parts) for name, o in objects.items()}
            best = max(per_obj, key=lambda k: (per_obj[k], -list(objects).index(k)))
            if per_obj[best] <= 0:
                raise ValueError(f"{s} hand touches no interaction object; the native rule has no fallback")
            held[s] = best

    hand_sets: dict[str, HandObjects] = {}
    for s in sides:
        o = objects[held[s]]
        parts = list(o.parts)
        primary = max(parts, key=lambda p: (counts[s][p], -parts.index(p)))
        if counts[s][primary] <= 0:
            primary = o.root_part
        contact = [primary] + [p for p in parts if p != primary]
        hand_sets[s] = HandObjects(held[s], primary, list(contact), list(contact))

    # objects nobody holds: join the hand whose held object touches them most, else stay passive
    unheld = [name for name in objects if name not in held.values()]
    obj_counts: dict[str, dict[str, int]] = {}
    passive = []
    for name in unheld:
        o = objects[name]
        per_side = {}
        for s in sides:
            n = 0
            for up in o.parts:
                pts = meshes[up].vertices
                if len(pts) > 2000:
                    pts = pts[np.linspace(0, len(pts) - 1, 2000).astype(int)]
                world = np.einsum("tij,nj->tni", pose_rot[up], pts) + pose_pos[up][:, None]
                hit = np.zeros(len(world), bool)
                for hp in hand_sets[s].contact:
                    local = _local(world, pose_pos[hp], pose_rot[hp])
                    hit |= (near(hp, local.reshape(-1, 3), CONTACT_M).reshape(world.shape[:2]) < CONTACT_M).any(1)
                n = max(n, int(hit.sum()))
            per_side[s] = n
        obj_counts[name] = per_side
        top = max(per_side.values()) if per_side else 0
        if top <= 0:
            passive.append(name)
            continue
        for s in sides:
            if per_side[s] == top:
                hand_sets[s].carried.append(name)
                hand_sets[s].motion += [p for p in o.parts]
    return ObjectPlan(hand_sets, passive, {"hand_link_frames": counts, "object_frames": obj_counts,
                                           "rule": rule, "held": held})


# ── object reference state (all objects, task-model joint order) ────────────────────────────────


def object_reference_state(task, model: mujoco.MjModel) -> dict:
    """Per-frame qpos / qvel (60 Hz, padded) of every object joint of the task model, from the common
    reference; velocities are the native build_motion_pt velocity / angular_velocity (sigma 2 frames)."""
    from retarget.build_motion_pt import angular_velocity, velocity

    demo = task.demo
    dt, sigma = 1.0 / FPS, 2
    names, qpos_cols, qvel_cols = [], [], []
    for o in demo.objects.values():
        if o.root_joint:
            pose = part_pose_60(demo, o.root_part)
            quat = Rotation.from_matrix(pose[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
            quat = _continuous(quat)
            lin = velocity(pose[:, :3, 3], dt, sigma)
            ang_w = angular_velocity(pose[:, :3, :3], dt, sigma)
            ang_b = np.einsum("tji,tj->ti", pose[:, :3, :3], ang_w)  # free joint: body-frame angular velocity
            names.append(o.root_joint)
            qpos_cols.append(np.concatenate([pose[:, :3, 3], quat], 1))
            qvel_cols.append(np.concatenate([lin, ang_b], 1))
        for j in o.joints:
            a = joint_angle_60(demo, j)
            names.append(j.mjcf_name)
            qpos_cols.append(a[:, None])
            qvel_cols.append(velocity(a[:, None], dt, sigma))
    for n in names:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) < 0:
            raise ValueError(f"object joint {n} missing from the task model")
    return {"object_joint_names": np.array(names),
            "object_qpos": np.concatenate(qpos_cols, 1).astype(np.float32),
            "object_qvel": np.concatenate(qvel_cols, 1).astype(np.float32)}


def _continuous(q: np.ndarray) -> np.ndarray:
    q = q.copy()
    for t in range(1, len(q)):
        if np.dot(q[t], q[t - 1]) < 0:
            q[t] = -q[t]
    return q
