"""The benchmark's Sharpa Wave in the method's terms.

The common robot (a task's robot package) keeps its joints, actuators, bodies and dynamics. A private copy
gets the native tracking/contact sites of assets/robot/sharpa/bimanual.xml (same parent bodies: the finger
bodies are identical, the native palm body R/L_forearm_rot_y_link is the common <side>_hand_C_MC) and its
collision geoms named by their native role (collision_hand_<side>_<part>_<k>), so the native IK, quality
checks and contact links find them.

Each wrist of the common robot is a free joint driven by a pose servo. The method works in six wrist
coordinates (flashdex_h2r.wrist); wrist_chain_spec replaces the free joints by a six-joint chain with those
names for the private models that need joints (the IK, the forward kinematics of a reference).
"""

from __future__ import annotations

import functools
from pathlib import Path

import mujoco
import numpy as np

from common.robot_naming import set_robot_naming

from . import wrist as W

REPO = Path(__file__).resolve().parents[2]
NATIVE_MJCF = REPO / "assets" / "robot" / "sharpa" / "bimanual.xml"
SIDES = ("right", "left")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
NATIVE_PALM = {"R_forearm_rot_y_link": "right_hand_C_MC", "L_forearm_rot_y_link": "left_hand_C_MC"}
ROBOT_NAME = "vw_free_sharpa_wave"

# Native role of each collision body (sharpa_bimanual.yaml collisions, by parent body); elastomer pads are "tip".
_ROLE = {"hand_C_MC": "palm_0", "thumb_MC": "thumb_2", "thumb_PP": "thumb_1", "thumb_DP": "thumb_0",
         "pinky_MC": "pinky_4"}
for _f in ("index", "middle", "ring", "pinky"):
    _ROLE.update({f"{_f}_MCP_VL": f"{_f}_3", f"{_f}_PP": f"{_f}_2", f"{_f}_MP": f"{_f}_1", f"{_f}_DP": f"{_f}_0"})


def palm_body(side: str) -> str:
    return f"{side}_hand_C_MC"


def contact_links(side: str) -> list[str]:
    """The 21 contact links of config/envs/robot/sharpa_bimanual.yaml, palm first, in the common names."""
    links = [palm_body(side), f"{side}_thumb_MC", f"{side}_thumb_PP", f"{side}_thumb_DP"]
    for f in ("index", "middle", "ring"):
        links += [f"{side}_{f}_{b}" for b in ("MCP_VL", "PP", "MP", "DP")]
    links += [f"{side}_pinky_{b}" for b in ("MC", "MCP_VL", "PP", "MP", "DP")]
    return links


def install_naming(semantics: dict) -> None:
    """The six wrist coordinates and the palm body of each hand for the native retargeting and command code,
    after checking that the package's hands have the free pose-servoed wrist this adaptation expects."""
    hands = semantics["hands"]
    for s, h in hands.items():
        if h["arm"] != {"joints": [W.free_joint(s)], "control": "pose"} or h["wrist_body"] != palm_body(s):
            raise ValueError(f"{s} hand: expected the free wrist {W.free_joint(s)} under pose control, "
                             f"wrist body {palm_body(s)}")
        if semantics["pose_servos"][W.free_joint(s)]["body"] != W.carriage(s):
            raise ValueError(f"{s} hand: the pose servo does not act on {W.carriage(s)}")
    set_robot_naming({s: W.joint_names(s) for s in hands}, {s: palm_body(s) for s in hands})


@functools.cache
def native_sites() -> tuple[dict, ...]:
    """Every native site whose parent body exists in the common model, with its parent in common names."""
    m = mujoco.MjModel.from_xml_path(str(NATIVE_MJCF))
    out = []
    for s in range(m.nsite):
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.site_bodyid[s])
        body = NATIVE_PALM.get(body, body)
        if not body.startswith(("right_", "left_")):
            continue
        out.append(dict(name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s), body=body,
                        pos=m.site_pos[s].copy(), quat=m.site_quat[s].copy(), type=int(m.site_type[s]),
                        size=m.site_size[s].copy()))
    return tuple(out)


def collision_role_names(m: mujoco.MjModel) -> dict[int, str]:
    """Collision geom id -> native role name collision_hand_<side>_<part>_<k|tip>."""
    out, used = {}, set()
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        side = next((s for s in SIDES if body.startswith(f"{s}_")), None)
        if side is None:
            continue
        key = body[len(side) + 1:]
        if key not in _ROLE:
            raise ValueError(f"collision geom on {body} has no native role")
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        role = _ROLE[key]
        if "elastomer" in name:
            role = role.rsplit("_", 1)[0] + "_tip"
        full = f"collision_hand_{side}_{role}"
        if full in used:
            raise ValueError(f"two collision geoms map to {full}")
        used.add(full)
        out[g] = full
    return out


def robot_spec(mjcf: str | Path, *, sites: bool = True, rename_collisions: bool = True) -> mujoco.MjSpec:
    """The common robot MJCF with absolute mesh paths, the native sites and native collision names."""
    mjcf = Path(mjcf)
    spec = mujoco.MjSpec.from_file(str(mjcf))
    meshdir = mjcf.parent / (spec.meshdir or "")
    for mesh in spec.meshes:
        if mesh.file and not Path(mesh.file).is_absolute():
            mesh.file = str((meshdir / mesh.file).resolve())
    spec.meshdir = ""
    if rename_collisions:
        model = spec.compile()
        names = collision_role_names(model)
        geoms = list(spec.geoms)
        if len(geoms) != model.ngeom:
            raise RuntimeError("spec and compiled model disagree on geoms")
        for g, name in names.items():
            geoms[g].name = name
    if sites:
        bodies = {b.name: b for b in spec.bodies}
        for site in native_sites():
            if site["body"] not in bodies:
                continue
            s = bodies[site["body"]].add_site(name=site["name"], pos=site["pos"], quat=site["quat"],
                                              size=site["size"])
            s.type = mujoco.mjtGeom(site["type"])
            s.group = 4
    return spec


def rest_position(spec_or_model, side: str) -> np.ndarray:
    """p0: the wrist carriage's rest position, the origin of the translation coordinates."""
    if isinstance(spec_or_model, mujoco.MjSpec):
        return np.asarray(spec_or_model.body(W.carriage(side)).pos, dtype=np.float64).copy()
    return spec_or_model.body(W.carriage(side)).pos.astype(np.float64).copy()


def wrist_chain_spec(spec: mujoco.MjSpec, bases: dict[str, np.ndarray] | None = None) -> mujoco.MjSpec:
    """spec with each free wrist replaced (in place) by the six coordinate joints of flashdex_h2r.wrist:
    slides along the world axes, then hinges about the axes of base @ Rx @ Ry @ Rz. The carriage keeps its rest
    position and is turned to the base rotation B (default identity); the slide axes are B's rows, so they
    act along the world axes. Limits are those of the package's URDF chain."""
    bases = bases or {}
    for side in SIDES:
        body = spec.body(W.carriage(side))
        if body is None:
            continue
        free = spec.joint(W.free_joint(side))
        spec.delete(free)
        base = np.asarray(bases.get(side, np.eye(3)), dtype=np.float64)
        body.quat = W.np_matrix_to_quat(base).tolist()
        for i, name in enumerate(W.joint_names(side)):
            hinge = i >= 3
            axis = np.eye(3)[i % 3] if hinge else base[i]
            lim = W.ROTATION_LIMIT if hinge else W.TRANSLATION_LIMIT
            body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE if hinge else mujoco.mjtJoint.mjJNT_SLIDE,
                           axis=axis.tolist(), range=[-lim, lim], limited=mujoco.mjtLimited.mjLIMITED_TRUE)
    return spec


def joint_order(m: mujoco.MjModel, names) -> np.ndarray:
    return np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names])


def within_joint_range(pose: dict, scene_xml: str | Path) -> dict:
    """An initial pose with every limited scalar joint clipped to its range in the task scene (a free wrist's
    7-number pose passes unchanged). The IK reference (and a simulated rollout state) can sit marginally beyond
    a limit, e.g. 3e-4 rad past a finger PIP stop, which the benchmark rejects as an initial pose; the policy's
    own targets are clipped to the same limits."""
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    out = {}
    for name, value in pose.items():
        j = m.joint(name).id
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            out[name] = [float(v) for v in value]
            continue
        lo, hi = m.jnt_range[j]
        out[name] = float(np.clip(value, lo, hi)) if m.jnt_limited[j] else float(value)
    return out
