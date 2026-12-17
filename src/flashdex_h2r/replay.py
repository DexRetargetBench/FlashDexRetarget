"""replay: open-loop replay of the native success archive (method identity "flashdexretarget-replay").

    python -m flashdex_h2r.replay --socket SOCK --run RUN [--output DIR]

The archive is the native one: during training every clip's first rollout that passed the native evaluation
(from frame 0, deterministic, no assist) is saved once and never replaced (train/success/). This client
submits that rollout's joint position targets (the 60 Hz targets the training physics was stepped with,
recorded by H2RRolloutRecord) without reading observations; the initial pose is the rollout's reset pose. The
wrist coordinates become each wrist's 7-number world pose with the case's base rotations. A
task with no archived rollout has nothing to replay: the client refuses to start and the run counts as a
failure (it never falls back to the closed-loop policy).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

METHOD = "flashdexretarget-replay"


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_archive(run: Path, task_id: str) -> tuple[dict, dict, Path | None]:
    """(training record, group case, archived rollout or None) for one task."""
    training = json.loads((run / "h2r_training.json").read_text())
    group = json.loads((Path(training["group"]) / "group.json").read_text())
    case = next((c for c in group["cases"] if c["task_id"] == task_id), None)
    if case is None:
        raise ValueError(f"task {task_id} is not in the training group")
    manifest = Path(training["final_checkpoint"]).parents[1] / "success" / "manifest.json"
    if not manifest.exists():
        return training, case, None
    saved = {int(e["motion_id"]): e for e in json.loads(manifest.read_text()).get("saved", [])}
    entry = saved.get(int(case["slot"]))
    if entry is None:
        return training, case, None
    path = manifest.parent / entry["rollout"]
    return training, case | {"archive_entry": entry}, path


def bench_targets(names: list[str], values: np.ndarray, joints: list[str], bases: dict, rest: dict) -> list[dict]:
    """Rows (T, J) of the method's joint values -> per row the benchmark's {joint: value}: fingers as they
    are, each free wrist its world pose from the six coordinates."""
    from flashdex_h2r import wrist as W

    out = [{} for _ in range(len(values))]
    for n in joints:
        side = n.partition("_")[0]
        if n == W.free_joint(side):
            coords = values[:, [names.index(c) for c in W.joint_names(side)]]
            pos, quat = W.np_coords_to_pose(coords, np.asarray(bases[side]), np.asarray(rest[side]))
            col = np.hstack([pos, quat]).tolist()
            for row, v in zip(out, col):
                row[n] = v
        else:
            col = values[:, names.index(n)].tolist()
            for row, v in zip(out, col):
                row[n] = float(v)
    return out


class Replay:
    def __init__(self, run: Path) -> None:
        self.run = Path(run).resolve()
        self.trace: list[dict] = []

    def start_request(self, hello: dict) -> dict:
        from h2r_io import client

        training, case, path = find_archive(self.run, hello["task_id"])
        if path is None:
            raise RuntimeError(f"no archived successful rollout for {case['case_id']}: nothing to replay")
        with np.load(path, allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        names = arr["joint_names"].tolist()
        group = json.loads((Path(training["group"]) / "group.json").read_text())
        self.targets = bench_targets(names, arr["joint_pos_target"].astype(np.float64), hello["joint_names"],
                                     case["wrist_bases"], group["robot"]["wrist_rest"])
        control_dt = 1.0 / round(1.0 / float(training["control_dt_s"]))
        self.ticks = client.control_ticks(hello, control_dt)
        steps_needed = hello["end_tick"] // self.ticks
        if len(self.targets) < steps_needed:
            raise RuntimeError(f"archived rollout has {len(self.targets)} control steps, the task needs {steps_needed}")
        init = bench_targets(names, arr["initial_joint_pos"][None].astype(np.float64), hello["joint_names"],
                             case["wrist_bases"], group["robot"]["wrist_rest"])[0]
        from flashdex_h2r.robot import within_joint_range

        initial = within_joint_range(init, Path(case["task_path"]) / "scene.xml")
        ids = [e["episode_id"] for e in hello["episodes"]]
        # The archive is a by-product of training, not the training's checkpoint artifact: its hash is reported
        # as archive_sha256 (a build record's checkpoint check then reads "unverified", not a mismatch).
        from omegaconf import OmegaConf

        from flashdex_h2r.controller import interaction_steps

        steps = int(case["archive_entry"]["first_saved_env_step"])
        cfg = OmegaConf.load(self.run / "resolved_config.yaml")
        controller = {"checkpoint": str(path), "archive_sha256": sha256(path),
                      "completed_iterations": interaction_steps(cfg, steps), "completed_env_steps": steps,
                      "progress_unit": "interaction_steps_at_archiving", "training_run": str(self.run),
                      "training_final_checkpoint_sha256": training.get("final_checkpoint_sha256")}
        return client.start_request(hello, method=METHOD, controller=controller,
                                    initial_robot={i: dict(initial) for i in ids}, control_dt_s=control_dt,
                                    bodies=[], contacts=False)

    def step(self, frames: dict) -> dict | None:
        if frames["done"]:
            return None
        commands = {}
        for e in frames["episodes"]:
            if e["done"]:
                continue
            k = e["tick"] // self.ticks
            if e["tick"] != k * self.ticks:
                raise ValueError(f"frame at tick {e['tick']} is not on the control grid")
            commands[e["episode_id"]] = {"tick": e["tick"], "joint_targets": self.targets[min(k, len(self.targets) - 1)]}
            self.trace.append({"episode": e["episode_id"], "k": k, "tick": e["tick"]})
        return {"type": "step", "commands": commands}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    args = ap.parse_args(argv)
    from flashdex_h2r.client_loop import run

    run(Replay(args.run), args.socket, args.timeout_s, args.output)


if __name__ == "__main__":
    main()
