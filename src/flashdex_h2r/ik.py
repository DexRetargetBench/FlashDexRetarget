"""The native physics IK (retarget/robot_hand/ik.py) on the common robot and the task's geometry.

The private IK model is built the native way (robot_hand/scene.py build): robot first with the native IK
dynamics, contacts only through explicit pairs (hand-static, hand-object, object-static, object-object across
different objects, fingertip self pairs), each object a free body welded to its reference. What changes is the
geometry: the robot is the task's robot (native sites and collision names, actuators in qpos order so the
solver's ctrl = qpos assignments hold), the statics are the task's table / floor / supports / fixed meshes, and
every interaction part is its own welded body with the task's collision hulls.

The common robot's free wrists become the six-joint wrist chain (robot.wrist_chain_spec) with a base rotation
per hand chosen from the reference's wrist orientations (ik_bases), so the solver stays far from the chain's
singularity; a hand the task does not use is removed, as in the native single-hand model. The solution is
handed on as wrist world poses (wrist_poses), which do not depend on that parameterization.
"""

from __future__ import annotations

import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from common.robot_naming import palm_body
from retarget.human_demo import clips as C
from retarget.robot_hand.ik import TIPS, _ik_model, _track, best_run
from retarget.robot_hand.scene import _ik_dynamics

from . import robot as R
from . import wrist as W
from .inputs import _geom_mesh_local


def _mat_to_quat(rot: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(rot).as_quat()[..., [3, 0, 1, 2]]


def ik_bases(clip: dict, sides) -> dict[str, tuple[np.ndarray, float]]:
    """Per hand: (base rotation, margin rad) of the wrist chain for the reference's palm-body orientations (the
    MANO wrist target is the native palm site's, the site sits on the palm body)."""
    out = {}
    for s in sides:
        site = next(x for x in R.native_sites() if x["name"] == f"{s}_palm")
        rot = np.asarray(clip[f"mano_{s}_wrist_rot"], np.float64) @ W.np_quat_to_matrix(site["quat"]).T
        out[s] = W.choose_base(rot)
    return out


def robot_ik_spec(task, sides, bases: dict[str, np.ndarray]) -> mujoco.MjSpec:
    """The task's robot with the IK's wrist chains, the hands of sides only."""
    spec = R.robot_spec(task.robot.mjcf)
    for s in R.SIDES:
        if s not in sides:
            spec.delete(spec.body(W.carriage(s)))
    return R.wrist_chain_spec(spec, bases)


def wrist_poses(qpos: np.ndarray, names: list[str], sides, bases: dict[str, np.ndarray],
                rest: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per hand: (T, 7) wrist world pose (position, wxyz) of an IK solution qpos (T, n) with joint names."""
    out = {}
    for s in sides:
        coords = qpos[:, [names.index(n) for n in W.joint_names(s)]].astype(np.float64)
        pos, quat = W.np_coords_to_pose(coords, bases[s], rest[s])
        back = W.np_pose_to_coords(pos, quat, bases[s], rest[s], coords)
        if not np.allclose(back, coords, atol=1e-6):
            raise RuntimeError(f"{s} wrist: pose -> coordinates does not return the IK solution")
        out[s] = np.hstack([pos, quat])
    return out


def build_ik_spec(task, scene_cfg, model: mujoco.MjModel, sides,
                  bases: dict[str, np.ndarray]) -> tuple[mujoco.MjSpec, list[str], dict]:
    """(spec, object target names, info). model: the compiled task scene (geometry source)."""
    spec = robot_ik_spec(task, sides, bases)
    joints = [j for j in spec.joints]
    for act in list(spec.actuators):
        spec.delete(act)
    for j in joints:  # one position actuator per joint, in qpos order (the solver assigns ctrl = qpos)
        act = spec.add_actuator(name=f"{j.name}_ik", target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=1.0)
    for g in spec.geoms:
        g.contype, g.conaffinity = 0, 0
    _ik_dynamics(spec, scene_cfg)

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    statics: list[str] = []
    for key, env in task.demo.environment.items():
        for k, gname in enumerate(env.get("collision_geoms") or []):
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            name = f"static_{key}_{k}"
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, data.geom_xmat[g])
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                v, f = _geom_mesh_local(model, g)
                body_R = data.xmat[model.geom_bodyid[g]].reshape(3, 3)
                v = v @ body_R.T + data.xpos[model.geom_bodyid[g]]
                spec.add_mesh(name=name, uservert=v.reshape(-1).tolist(), userface=f.reshape(-1).tolist())
                spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                                        contype=0, conaffinity=0)
            else:
                spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom(model.geom_type[g]),
                                        size=model.geom_size[g].tolist(), pos=data.geom_xpos[g].tolist(),
                                        quat=quat.tolist(), contype=0, conaffinity=0)
            statics.append(name)

    names, obj_geoms, owner = [], {}, {}
    for obj in task.demo.objects.values():
        for part, body in obj.parts.items():
            i = len(names)
            n = f"obj{i}_object"
            b = spec.worldbody.add_body(name=f"obj{i}")
            b.add_joint(name=f"obj{i}_joint", type=mujoco.mjtJoint.mjJNT_FREE,
                        armature=scene_cfg.object_armature, frictionloss=scene_cfg.object_frictionloss)
            obj_geoms[n] = []
            for k, g in enumerate(_part_collisions(model, body)):
                v, f = _geom_mesh_local(model, g)
                spec.add_mesh(name=f"obj{i}_m{k}", uservert=v.reshape(-1).tolist(), userface=f.reshape(-1).tolist())
                gname = f"obj{i}_object_{k}"
                b.add_geom(name=gname, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"obj{i}_m{k}", contype=0,
                           conaffinity=0, density=scene_cfg.object_density)
                obj_geoms[n].append(gname)
            b.add_site(name=n, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.02, 0.03])
            names.append(n)
            owner[n] = (obj.name, part)

    solref, friction = list(scene_cfg.pair_solref), list(scene_cfg.pair_friction)

    def pair(a: str, b: str, fr=friction) -> None:
        spec.add_pair(name=f"{a}_{b}", geomname1=a, geomname2=b, solref=solref, friction=fr, condim=3)

    hand = [g.name for g in spec.geoms if g.name.startswith("collision_hand_")]
    for h in hand:
        for s in statics:
            pair(s, h)
    for geoms in obj_geoms.values():
        for g in geoms:
            for h in hand + statics:
                pair(h, g)
    obj_names = list(obj_geoms)
    for i, a in enumerate(obj_names):
        for b in obj_names[i + 1:]:
            if owner[a][0] != owner[b][0]:
                for ga in obj_geoms[a]:
                    for gb in obj_geoms[b]:
                        pair(ga, gb, list(scene_cfg.object_pair_friction))
    sides = [s for s in R.SIDES if any(h.startswith(f"collision_hand_{s}_") for h in hand)]
    done: set[tuple[str, str]] = set()  # native fingertip-link self-collision rule
    for a in (h for h in hand if "0" in h):
        side = "right" if "right" in a else "left"
        other = "left" if side == "right" else "right"
        for b in hand:
            cross = len(sides) == 2 and other in b and ("0" in b or "1" in b)
            same = side in b and "0" in b
            if b != a and (cross or same) and (a, b) not in done and (b, a) not in done:
                pair(a, b)
                done.add((a, b))
    return spec, names, {"owner": owner, "statics": statics, "pairs": len(spec.pairs)}


def _part_collisions(model: mujoco.MjModel, body: str) -> list[int]:
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    return [g for g in range(model.ngeom) if model.geom_bodyid[g] == b
            and (model.geom_contype[g] or model.geom_conaffinity[g])
            and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]


def reference(clip: dict, sides, obj_names: list[str], part_pose: dict[str, np.ndarray],
              owner: dict) -> np.ndarray:
    """(T, n, 7) target pos + wxyz quat: per side palm + 5 tips (native order), then every object part."""
    T = C.num_frames(clip)
    out = []
    for s in sides:
        q = _mat_to_quat(clip[f"mano_{s}_wrist_rot"])
        out.append(np.hstack([clip[f"mano_{s}_wrist_pos"], q]))
        for tip in C.tips(clip, s).transpose(1, 0, 2):
            out.append(np.hstack([tip, np.tile([1.0, 0.0, 0.0, 0.0], (T, 1))]))
    for n in obj_names:
        pose = part_pose[owner[n][1]]
        out.append(np.hstack([pose[:, :3, 3], _mat_to_quat(pose[:, :3, :3])]))
    return np.stack(out, axis=1)


def target_names(sides) -> list[str]:
    return [f"{s}_{b}" for s in sides for b in ("palm",) + TIPS]


# ── one attempt (a worker process) ───────────────────────────────────────────────────────────────

_CTX: dict = {}


def _init(ctx: dict) -> None:
    _CTX.clear()
    _CTX.update(ctx)


def _attempt(k: int) -> tuple:
    c = _CTX
    t0 = time.time()
    R.install_naming(c["semantics"])
    spec = c["spec_fn"]()
    names = target_names(c["sides"]) + c["obj_names"]
    m = _ik_model(spec, names, c["cfg"])
    seed = c["seed"] if k == 0 else zlib.crc32(f"{c['seed']}#{k}".encode())
    lines: list[str] = []
    qpos, errs = _track(m, c["ref"], names, c["sides"], c["cfg"], c["fps"], seed, False, lines.append,
                        columns=names, objects=c["obj_names"])
    run = (qpos[:, : m.nq - 7 * len(c["obj_names"])], errs, lines)
    pen = quality(c["spec_fn"]().compile(), c, run_qpos=best_run([run], c["cfg"]))["hand_obj_pen_max_m"]
    return (*run, pen), time.time() - t0


def run_attempts(ctx: dict, attempts: int, workers: int) -> tuple[dict, list[float]]:
    """All attempts in parallel (fork: the context, incl. the spec factory, is inherited, not pickled), then the
    native best_run (lowest mean fingertip error + pen_weight x max hand-object penetration)."""
    if workers <= 1:
        _init(ctx)
        results = [_attempt(k) for k in range(attempts)]
    else:
        import multiprocessing as mp

        with ProcessPoolExecutor(max_workers=min(workers, attempts), mp_context=mp.get_context("fork"),
                                 initializer=_init, initargs=(ctx,)) as ex:
            results = list(ex.map(_attempt, range(attempts)))
    runs = [r for r, _ in results]
    return best_run(runs, ctx["cfg"]), [s for _, s in results]


# ── quality (native robot_hand/quality.flags on the private IK model) ────────────────────────────


def quality(model: mujoco.MjModel, c: dict, run_qpos: dict) -> dict:
    """The native flags: palm acceleration, fingertip error to MANO, hand-object and hand-static penetration.
    hand_far_below_desk needs the native support disks and is not computed (the task has a table instead)."""
    th = c["cfg"].quality
    crop = run_qpos["crop"]
    qpos = run_qpos["qpos"]
    T = len(qpos)
    clip = c["clip"]
    sides = c["sides"]
    d = mujoco.MjData(model)
    nq_robot = qpos.shape[1]
    hand_ids = {g for g in range(model.ngeom) if (model.geom(g).name or "").startswith("collision_hand_")}
    static_ids = {g for g in range(model.ngeom) if (model.geom(g).name or "").startswith("static_")}
    obj_ids = {g for g in range(model.ngeom) if "_object_" in (model.geom(g).name or "")}
    tip_sites = {s: [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{s}_{t}") for t in TIPS] for s in sides}
    mano_tips = {s: C.tips(clip, s)[crop:] for s in sides}
    palm = {s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, palm_body(s)) for s in sides}
    palm_pos = {s: np.zeros((T, 3)) for s in sides}
    obj_q = []
    for n in c["obj_names"]:
        pose = c["part_pose"][c["owner"][n][1]][crop:]
        obj_q.append(np.hstack([pose[:, :3, 3], _mat_to_quat(pose[:, :3, :3])]))
    tip_err, desk_pen, obj_pen = [], np.zeros(T), np.zeros(T)
    for t in range(T):
        d.qpos[:nq_robot] = qpos[t]
        for i, q in enumerate(obj_q):
            d.qpos[nq_robot + 7 * i: nq_robot + 7 * i + 7] = q[t]
        mujoco.mj_forward(model, d)
        for s in sides:
            palm_pos[s][t] = d.xpos[palm[s]]
        tip_err.append(np.concatenate([np.linalg.norm(d.site_xpos[tip_sites[s]] - mano_tips[s][t], axis=1)
                                       for s in sides]))
        for con in d.contact[: d.ncon]:
            pair, depth = {con.geom1, con.geom2}, max(0.0, -float(con.dist))
            if pair & hand_ids and pair & obj_ids:
                obj_pen[t] = max(obj_pen[t], depth)
            elif pair & hand_ids and pair & static_ids:
                desk_pen[t] = max(desk_pen[t], depth)
    tip_err = np.asarray(tip_err)
    fps = c["fps"]
    acc = [0.0]
    for s in sides:
        v = np.linalg.norm(np.diff(palm_pos[s], axis=0), axis=1) * fps
        if len(v) > 1:
            acc.append(float(np.abs(np.diff(v)).max() * fps))
    out = {
        "palm_acc_max": max(acc),
        "tip_err_median_m": float(np.median(tip_err)),
        "tip_far_frac": float((tip_err > th.tip_tracking.max_dist).mean()),
        "hand_obj_pen_max_m": float(obj_pen.max()),
        "hand_desk_pen_frames": int((desk_pen[th.hand_desk_penetration.after:] > th.hand_desk_penetration.max_depth).sum()),
    }
    flagged = {
        "palm_acc_spike": out["palm_acc_max"] > th.palm_acc_spike.max_acc,
        "tip_tracking": out["tip_far_frac"] > th.tip_tracking.max_frac,
        "hand_obj_penetration": out["hand_obj_pen_max_m"] > th.hand_obj_penetration.max_depth,
        "hand_desk_penetration": out["hand_desk_pen_frames"] >= th.hand_desk_penetration.frames,
    }
    out["flags"] = ";".join(n for n, bad in flagged.items() if bad)
    return out
