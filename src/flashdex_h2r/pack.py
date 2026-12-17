"""pack: the prepared tasks of one training group -> the native motion.pt plus the H2R group index.

    python -m flashdex_h2r.pack --prepared P1 [P2 ...] --robot ROBOT_PACKAGE --output DIR [--wrist-base reference]

The native retarget/build_motion_pt.build packs the clips (one object slot per task: object ids are prefixed by
the clip) into DIR/motion.pt next to DIR/objects/<id>/visual.obj. H2R additions written into motion.pt:

- h2r_cases: per clip, its case identity; h2r_object_state: per clip, every object joint's 60 Hz reference
  qpos / qvel (task-model joint names) for resets.
- obj_<side>_body_*: per side the motion-set bodies (primary first, padded to the group maximum), their
  reference pos / rotmat / vel / angvel, the per-clip body count and contact-set mask.
- tips_distance_<side>: the native fingertip-to-object distance, taken over the hand's whole contact set.

The robot's joints are the method's (flashdex_h2r.wrist): per hand six wrist coordinates, then the fingers. The
prepared wrist poses become coordinates with the policy's base rotation B per hand: chosen per reference
(--wrist-base reference, the default) or one per side over the whole group (--wrist-base side), each reference
unwrapped to continuous coordinates. The bases go into DIR/group.json; training and both clients read them.

A single-hand task's other hand (ROBOT_PACKAGE must have both hands) is parked at a fixed pose 2 m above the
workspace (base rotation identity), its MANO reference the forward kinematics of that pose, its object the
active hand's. DIR/group.json indexes the cases, slots, task directories, wrist bases, the parked poses and
each case's initial robot pose in the benchmark's joints; the SDF grids of every body mesh are baked into the
native cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from h2r_io import load_robot  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from flashdex_h2r import robot as R  # noqa: E402
from flashdex_h2r import wrist as W  # noqa: E402
from flashdex_h2r.prepare import load_prepared, sha256  # noqa: E402
from retarget.build_motion_pt import angular_velocity, build, velocity  # noqa: E402
from retarget.human_demo import clips as C  # noqa: E402

FORMAT = "flashdex-h2r-group-v2"
WRIST_BASES = ("reference", "side")
REPO = SRC.parent
PACK_CFG = OmegaConf.load(REPO / "config" / "retarget" / "kinematic_retargeting.yaml")
BODY_MAPPING = [("thumb_MC", "thumb_proximal"), ("thumb_PP", "thumb_intermediate"), ("thumb_DP", "thumb_distal")] + [
    (f"{f}_{b}", f"{f}_{m}") for f in ("index", "middle", "ring", "pinky")
    for b, m in (("MCP_VL", "proximal"), ("MP", "intermediate"), ("DP", "distal"))]


def parked_pose(m: mujoco.MjModel, side: str) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Park one wrist 2 m above the workspace and derive its MANO reference from forward kinematics.
    m: the robot with identity-based wrist chains."""
    d = mujoco.MjData(m)
    q = {}
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if name.startswith(f"{side}_"):
            lo, hi = m.jnt_range[j]
            q[name] = float(np.clip(2.0 if name == f"{side}_z_joint" else 0.0, lo, hi))
            d.qpos[m.jnt_qposadr[j]] = q[name]
    mujoco.mj_kinematics(m, d)
    palm = m.site(f"{side}_palm").id
    named = {}
    for body, mano in BODY_MAPPING:
        named[mano] = d.xpos[m.body(f"{side}_{body}").id].copy()
    for f in R.FINGERS:
        named[f"{f}_tip"] = d.site_xpos[m.site(f"track_hand_{side}_{f}_tip").id].copy()
    ref = {"wrist_pos": d.site_xpos[palm].copy(), "wrist_rot": d.site_xmat[palm].reshape(3, 3).copy(),
           "joints": np.stack([named[n] for n in C.MANO_JOINT_NAMES])}
    return q, ref


def bench_pose(q: dict[str, float], side: str, base: np.ndarray, rest: np.ndarray) -> dict:
    """One hand's method joint values -> the benchmark's: the free wrist's 7-number pose, the fingers as they are."""
    coords = np.array([q[n] for n in W.joint_names(side)])
    pos, quat = W.np_coords_to_pose(coords, base, rest)
    out = {n: v for n, v in q.items() if n not in W.joint_names(side)}
    out[W.free_joint(side)] = [float(v) for v in np.r_[pos, quat]]
    return out


def wrist_bases(loaded, mode: str) -> list[dict[str, np.ndarray]]:
    """Per case, per used hand: the policy's base rotation for its prepared wrist poses."""
    rot = [{s: W.np_quat_to_matrix(clip[f"wrist_{s}_pose"][:, 3:]) for s in man["hand_sides"]}
           for _, man, clip in loaded]
    if mode == "reference":
        return [{s: W.choose_base(r)[0] for s, r in case.items()} for case in rot]
    shared = {s: W.choose_base(np.concatenate([case[s] for case in rot if s in case]))[0]
              for s in R.SIDES if any(s in case for case in rot)}
    return [{s: shared[s] for s in case} for case in rot]


def _slug(case_id: str) -> str:
    return case_id.replace("/", "__").replace("+", "_")


def pack(prepared: list[Path], robot_pkg: Path, output: Path, workers: int, wrist_base: str = "reference") -> dict:
    if wrist_base not in WRIST_BASES:
        raise ValueError(f"--wrist-base must be one of {WRIST_BASES}")
    output.mkdir(parents=True, exist_ok=False)
    robot = load_robot(robot_pkg)
    if robot.name != R.ROBOT_NAME or set(robot.hands) != {"left", "right"}:
        raise ValueError(f"{robot_pkg}: a two-handed {R.ROBOT_NAME} package is required")
    R.install_naming(robot.semantics)
    rmodel = R.wrist_chain_spec(R.robot_spec(robot.mjcf)).compile()
    joint_names = [mujoco.mj_id2name(rmodel, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(rmodel.njnt)]
    rest = {s: R.rest_position(rmodel, s) for s in R.SIDES}
    parked = {s: parked_pose(rmodel, s) for s in R.SIDES}

    clips_dir = output / "clips"
    clips_dir.mkdir()
    cases, pmax = [], 1
    loaded = []
    for i, path in enumerate(prepared):
        man, clip = load_prepared(path)
        loaded.append((path, man, clip))
        pmax = max([pmax] + [len(clip[f"obj_{s}_bodies"]) for s in man["hand_sides"]])
    bases = wrist_bases(loaded, wrist_base)
    for i, (path, man, clip) in enumerate(loaded):
        case_id = f"{man['dataset']}/{man['profile']}/{R.ROBOT_NAME}"
        key = f"{i:02d}__{_slug(case_id)}"
        sides = list(man["hand_sides"])
        missing = next((s for s in R.SIDES if s not in sides), None)
        park_q = parked[missing][0] if missing else {}
        T = int(man["frames"])
        out = {k: v for k, v in clip.items()
               if not k.startswith(("obj_", "object_", "finger_", "wrist_", "ik_wrist_"))}
        # robot qpos in the group robot's joint order: wrist coordinates with the case's bases, the fingers;
        # joints the task lacks take the parked pose
        src = {n: clip["finger_qpos"][:, c] for c, n in enumerate(clip["finger_joint_names"].tolist())}
        for s in sides:
            pose = clip[f"wrist_{s}_pose"].astype(np.float64)
            coords = W.np_unwrap(pose[:, :3], pose[:, 3:], bases[i][s], rest[s])
            src.update({n: coords[:, k] for k, n in enumerate(W.joint_names(s))})
        qpos = np.zeros((T, len(joint_names)), np.float32)
        for j, name in enumerate(joint_names):
            if name in src:
                qpos[:, j] = src[name]
            elif name in park_q:
                qpos[:, j] = park_q[name]
            else:
                raise ValueError(f"{case_id}: joint {name} missing and not parked")
        out["qpos"] = qpos
        bodies = {}
        for s in R.SIDES:
            src = sides[0] if s == missing else s
            parts = clip[f"obj_{src}_bodies"].tolist()
            out[f"obj_{s}_pose"] = clip[f"obj_{src}_pose"]
            out[f"obj_{s}_id"] = np.array(f"{key}__{parts[0]}")
            bodies[s] = {"parts": parts, "mjcf": [man["objects"]["parts"][p] for p in parts],
                         "contact": clip[f"obj_{src}_body_contact"].tolist()}
        if missing:
            for field, value in parked[missing][1].items():
                out[f"mano_{missing}_{field}"] = np.broadcast_to(value, (T, *value.shape)).astype(np.float32)
        for p in sorted({p for o in man["objects"]["parts"] for p in [o]}):
            src = path / "objects" / p / "visual.obj"
            dst = output / "objects" / f"{key}__{p}" / "visual.obj"
            dst.parent.mkdir(parents=True)
            shutil.copy2(src, dst)
        np.savez(clips_dir / f"{key}.npz", **out)
        case_bases = {s: bases[i].get(s, np.eye(3)) for s in R.SIDES}
        initial = dict(man["initial_robot"])
        if missing:
            initial.update(bench_pose(park_q, missing, case_bases[missing], rest[missing]))
        cases.append({
            "case_id": case_id, "key": key, "slot": i, "task_id": man["task_id"], "task_path": man["task_path"],
            "demo_id": man["demo_id"],
            "robot_id": man["robot_id"], "dataset": man["dataset"], "profile": man["profile"],
            "hand_sides": sides, "placeholder_left": missing == "left", "placeholder_right": missing == "right",
            "frames": T,
            "prepared": str(path), "prepared_sha256": sha256(path / "prepared.json"),
            "objects": man["objects"],
            "bodies": bodies,
            "wrist_bases": {s: b.tolist() for s, b in case_bases.items()},
            "initial_robot": initial,
        })

    fps = 60.0
    build(clips_dir, output, fps, PACK_CFG.pack, names=None)
    packed = torch.load(output / "motion.pt", map_location="cpu", weights_only=False)
    names = list(packed["motion_filename"])
    if names != [c["key"] for c in cases]:
        raise RuntimeError(f"native build reordered the clips: {names}")
    if packed[f"motion_object_slot_right"].tolist() != list(range(len(cases))):
        raise RuntimeError("expected one object slot per task")
    _augment(packed, loaded, cases, pmax, output, fps)
    packed["h2r_cases"] = [c["case_id"] for c in cases]
    torch.save(packed, output / "motion.pt")
    _bake_sdf(output, workers)

    group = {
        "format": FORMAT,
        "robot": {"package": str(robot_pkg.resolve()), "robot_id": robot.robot_id, "joint_names": joint_names,
                  "wrist_rest": {s: p.tolist() for s, p in rest.items()},
                  "parked_left": parked["left"][0], "parked_right": parked["right"][0]},
        "wrist_base": wrist_base,
        "fps": fps, "max_bodies": pmax, "cases": cases,
        "files": {"motion.pt": sha256(output / "motion.pt")},
    }
    (output / "group.json").write_text(json.dumps(group, indent=1))
    return group


def _augment(packed: dict, loaded, cases, pmax: int, output: Path, fps: float) -> None:
    dt, sigma = 1.0 / fps, int(PACK_CFG.pack.vel_sigma)
    starts, lens = packed["length_starts"].tolist(), packed["motion_num_frames"].tolist()
    F = int(sum(lens))
    for s in ("right", "left"):
        pos = np.zeros((F, pmax, 3), np.float32)
        rot = np.tile(np.eye(3, dtype=np.float32), (F, pmax, 1, 1))
        vel = np.zeros((F, pmax, 3), np.float32)
        ang = np.zeros((F, pmax, 3), np.float32)
        count = np.zeros(len(cases), np.int64)
        contact = np.zeros((len(cases), pmax), bool)
        tips = packed[f"tips_distance_{s}"].numpy().copy()
        for i, (path, man, clip) in enumerate(loaded):
            src = s if s in man["hand_sides"] else man["hand_sides"][0]
            pose = clip[f"obj_{src}_body_pose"].astype(np.float64)  # (T, P, 4, 4)
            P = pose.shape[1]
            a, n = starts[i], lens[i]
            for b in range(pmax):
                bb = min(b, P - 1)  # padding repeats the last body; count masks it out
                pos[a:a + n, b] = pose[:, bb, :3, 3]
                rot[a:a + n, b] = pose[:, bb, :3, :3]
                vel[a:a + n, b] = velocity(pose[:, bb, :3, 3], dt, sigma)
                ang[a:a + n, b] = angular_velocity(pose[:, bb, :3, :3], dt, sigma)
            count[i] = P
            contact[i, :P] = clip[f"obj_{src}_body_contact"]
            cases[i]["bodies"][s]["count"] = P
            if s in man["hand_sides"] and contact[i, :P].sum() > 1:
                tips[a:a + n] = _tips_distance_contact_set(packed, s, a, n, pose, contact[i, :P], output,
                                                           cases[i]["key"], clip[f"obj_{src}_bodies"].tolist())
        packed[f"obj_{s}_body_pos"] = torch.from_numpy(pos)
        packed[f"obj_{s}_body_rotmat"] = torch.from_numpy(rot)
        packed[f"obj_{s}_body_vel"] = torch.from_numpy(vel)
        packed[f"obj_{s}_body_angvel"] = torch.from_numpy(ang)
        packed[f"obj_{s}_body_count"] = torch.from_numpy(count)
        packed[f"obj_{s}_body_contact"] = torch.from_numpy(contact)
        packed[f"tips_distance_{s}"] = torch.from_numpy(tips)
        packed[f"{s}_object_body_mesh_dirs"] = [
            [f"objects/{c['key']}__{p}" for p in c["bodies"][s]["parts"]] for c in cases]
    packed["h2r_object_state"] = [
        {"joint_names": clip["object_joint_names"].tolist(), "qpos": torch.from_numpy(clip["object_qpos"]),
         "qvel": torch.from_numpy(clip["object_qvel"])} for _, _, clip in loaded]


def _tips_distance_contact_set(packed, side, a, n, pose, contact, output, key, parts) -> np.ndarray:
    """Native tip_contacts distance (nearest visual-mesh vertex), minimised over the contact-set bodies."""
    from retarget.build_motion_pt import tip_contacts

    meshes = C.ObjectMeshes(output)
    joints = packed[f"mano_{side}_joints"][a:a + n].numpy().astype(np.float64)
    cols = [C.MANO_JOINT_NAMES.index(f"{f}_tip") for f in C.FINGERS]
    best = np.full((n, 5), np.inf)
    for b, p in enumerate(parts):
        if not contact[b]:
            continue
        mesh = meshes.get(f"{key}__{p}")
        dist, _, _ = tip_contacts(joints[:, cols], pose[:, b], mesh["verts"], mesh["tree"],
                                  float(PACK_CFG.pack.contact_threshold))
        best = np.minimum(best, dist)
    return best.astype(np.float32)


def _bake_sdf(output: Path, workers: int) -> None:
    """Every body mesh's SDF grid into the native cache (<mesh dir>/.sdf_cache), at the training grid size."""
    from utils.sdf import bake_object_sdf_grid

    sdf = PACK_CFG.sdf
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    for mesh in sorted((output / "objects").glob("*/visual.obj")):
        bake_object_sdf_grid(str(mesh), 1.0, float(sdf.extent), int(sdf.grid_n), device="cpu", bake_device=device)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", type=Path, nargs="+", required=True, help="prepared task directories, in order")
    ap.add_argument("--robot", type=Path, required=True, help="the two-handed robot package")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--wrist-base", choices=WRIST_BASES, default="reference",
                    help="granularity of the policy's wrist base rotations: per reference and hand, or per side")
    args = ap.parse_args(argv)
    group = pack([p.resolve() for p in args.prepared], args.robot.resolve(), args.output.resolve(), args.workers,
                 args.wrist_base)
    print(f"[pack] {len(group['cases'])} cases, max {group['max_bodies']} bodies per hand -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
