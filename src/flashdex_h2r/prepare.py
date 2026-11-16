"""prepare: one sealed benchmark task -> the method's prepared reference (native clip + native IK).

    python -m flashdex_h2r.prepare --task TASK --output DIR [--mano-root /datasets/mano] [--workers 6]

Writes DIR/clip.npz (the native retargeted/<clip>.npz layout at 60 Hz, frame k = common time k/60 s, with
the robot qpos named by qpos_joint_names), DIR/objects/<part>/visual.obj (body-frame visual meshes) and
DIR/prepared.json (task identity, object sets, IK statistics and file hashes; written last).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from flashdex_h2r import inputs as I  # noqa: E402
from flashdex_h2r import robot as R  # noqa: E402
from flashdex_h2r.h2r_io import load_task  # noqa: E402
from flashdex_h2r.ik import build_ik_spec, quality, run_attempts, target_names  # noqa: E402

FORMAT = "flashdex-h2r-prepared-v1"
REPO = SRC.parent
IK_CONFIG = REPO / "config" / "retarget" / "kinematic_retargeting.yaml"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ik_config(overrides: list[str]):
    cfg = OmegaConf.load(IK_CONFIG)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg.retarget


def prepare(task_dir: Path, output: Path, mano_root: str, workers: int, ik_overrides: list[str]) -> dict:
    t_start = time.time()
    task = load_task(task_dir)
    if task.robot.name != R.ROBOT_NAME:
        raise ValueError(f"robot {task.robot.name!r}: the H2R path supports {R.ROBOT_NAME} only")
    R.install_naming(task.robot.semantics)
    output.mkdir(parents=True, exist_ok=False)
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    demo = task.demo
    parts = {p: body for o in demo.objects.values() for p, body in o.parts.items()}
    meshes = {p: I.body_visual_mesh(model, [f"{p}_visual"]) for p in parts}
    plan = I.plan_objects(task, meshes, mano_root)

    sides = tuple(s for s in R.SIDES if s in task.hand_sides)
    clip: dict = {"fps": np.float32(I.FPS)}
    for s in sides:
        clip.update(I.hand_arrays(demo.hands[s], s, demo.reference_hz))
    part_pose = {p: I.part_pose_60(demo, p) for p in parts}
    for s in sides:
        clip[f"obj_{s}_pose"] = part_pose[plan.hands[s].primary].astype(np.float32)
        clip[f"obj_{s}_id"] = np.array(plan.hands[s].primary)
    n_frames = len(clip[f"mano_{sides[0]}_wrist_pos"])
    expected = 2 * (len(demo.time_s) - 1) + 1 + I.PAD_FRAMES
    if n_frames != expected:
        raise RuntimeError(f"60 Hz reference has {n_frames} frames, expected {expected}")

    cfg = ik_config(ik_overrides)
    t_ik = time.time()

    def spec_fn():
        return build_ik_spec(task, cfg.scene, model)[0]

    spec, obj_names, info = build_ik_spec(task, cfg.scene, model)
    ref = I_reference(clip, sides, obj_names, part_pose, info["owner"])
    seed_name = f"{demo.dataset}__{demo.profile}"
    ctx = dict(semantics=task.robot.semantics, spec_fn=spec_fn, sides=sides, obj_names=obj_names, ref=ref,
               cfg=cfg, fps=I.FPS, seed=__import__("zlib").crc32(seed_name.encode()), clip=clip,
               part_pose=part_pose, owner=info["owner"])
    res, attempt_seconds = run_attempts(ctx, int(cfg.attempts), workers)
    ik_seconds = time.time() - t_ik
    crop = res["crop"]
    if crop != I.PAD_FRAMES:
        raise RuntimeError(f"native best_run cropped {crop} frames, the reference pads {I.PAD_FRAMES}")
    flags = quality(spec.compile(), ctx, res)

    robot_model = R.robot_spec(task.robot.mjcf).compile()
    qpos_names = [mujoco.mj_id2name(robot_model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(robot_model.njnt)]
    out = {k: (v[crop:] if isinstance(v, np.ndarray) and v.ndim > 0 and len(v) == n_frames else v)
           for k, v in clip.items()}
    out["qpos"] = res["qpos"].astype(np.float32)
    out["qpos_joint_names"] = np.array(qpos_names)
    out["ik_tip_err_mean_m"] = np.float64(res["tip_error_mean_m"])
    out["ik_restarts"] = np.int64(len(res["log"]) - 1)
    T = len(out["qpos"])
    if T != len(demo.time_s) * 2 - 1:
        raise RuntimeError(f"prepared reference has {T} frames for {len(demo.time_s)} common frames")
    for s in sides:
        h = plan.hands[s]
        out[f"obj_{s}_bodies"] = np.array(h.motion)
        out[f"obj_{s}_body_pose"] = np.stack([part_pose[p][crop:] for p in h.motion], 1).astype(np.float32)
        out[f"obj_{s}_body_contact"] = np.array([p in h.contact for p in h.motion])
    state = I.object_reference_state(task, model)
    out.update({k: (v[crop:] if v.ndim > 1 else v) for k, v in state.items()})
    np.savez(output / "clip.npz", **out)

    files = {"clip.npz": sha256(output / "clip.npz")}
    for p, mm in meshes.items():
        path = output / "objects" / p / "visual.obj"
        path.parent.mkdir(parents=True)
        trimesh.Trimesh(mm.vertices, mm.faces, process=False).export(path)
        files[str(path.relative_to(output))] = sha256(path)

    initial = dict(zip(qpos_names, map(float, out["qpos"][0])))
    manifest = {
        "format": FORMAT,
        "task_id": task.task_id, "demo_id": demo.demo_id, "robot_id": task.robot.robot_id,
        "task_path": str(task_dir),
        "dataset": demo.dataset, "profile": demo.profile, "hand_sides": list(sides),
        "reference_hz": I.FPS, "frames": T, "duration_s": float(demo.duration_s),
        "time_alignment": "frame k = common time k/60 s; 3 leading copies of frame 0 absorb the native smoothing crop",
        "objects": {
            "rule": plan.counts["rule"],
            "hands": {s: {"object": h.obj, "primary": h.primary, "motion": h.motion, "contact": h.contact,
                          "carried": h.carried} for s, h in plan.hands.items()},
            "passive": plan.passive,
            "parts": {p: body for p, body in parts.items()},
            "counts": plan.counts,
        },
        "initial_robot": initial,
        "ik": {"config": OmegaConf.to_container(cfg, resolve=True), "targets": target_names(sides) + obj_names,
               "pairs": info["pairs"], "tip_error_mean_m": float(res["tip_error_mean_m"]),
               "restarts": int(len(res["log"]) - 1), "log": res["log"], "quality": flags,
               "attempt_seconds": attempt_seconds, "seconds": ik_seconds, "workers": workers},
        "seconds": time.time() - t_start,
        "source": {"method_commit": _git_head(), "mujoco": mujoco.__version__},
        "files": files,
    }
    (output / "prepared.json").write_text(json.dumps(manifest, indent=1, default=_json))
    return manifest


def I_reference(clip, sides, obj_names, part_pose, owner):
    from flashdex_h2r.ik import reference

    return reference(clip, sides, obj_names, part_pose, owner)


def _json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def _git_head() -> str | None:
    try:
        import subprocess

        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def load_prepared(path: Path) -> tuple[dict, dict]:
    """(prepared.json, clip arrays) after checking every recorded file hash."""
    path = Path(path)
    manifest = json.loads((path / "prepared.json").read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} directory")
    for rel, digest in manifest["files"].items():
        if sha256(path / rel) != digest:
            raise ValueError(f"{path / rel} differs from prepared.json")
    with np.load(path / "clip.npz", allow_pickle=False) as z:
        clip = {k: z[k] for k in z.files}
    return manifest, clip


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mano-root", default=os.environ.get("MANO_ROOT", "/datasets/mano"))
    ap.add_argument("--workers", type=int, default=6, help="processes for the IK attempts (native: one per attempt)")
    ap.add_argument("--ik", action="append", default=[],
                    help="override of config/retarget/kinematic_retargeting.yaml, e.g. retarget.attempts=2 (debug only)")
    args = ap.parse_args(argv)
    m = prepare(args.task.resolve(), args.output.resolve(), args.mano_root, args.workers, args.ik)
    print(f"[prepare] {m['dataset']}/{m['profile']}: {m['frames']} frames, tip error "
          f"{m['ik']['tip_error_mean_m'] * 1e3:.1f} mm, flags [{m['ik']['quality']['flags']}], "
          f"{m['seconds']:.0f} s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
