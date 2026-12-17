"""train: one FlashDexRetarget policy for one H2R training group on MuJoCo-Warp.

    python -m flashdex_h2r.train --group GROUP --output RUN [--device cuda:0] [Hydra overrides ...]

The configuration is the native config/flashdexretarget.yaml with the benchmark robot (envs/robot=sharpa_h2r),
the MJWarp simulator (envs/simulator=mjwarp: 240 Hz x 4 = 60 Hz control) and the h2r overlay (composite-object
terms, the native 500M env steps, native stop-when-all-solved, replay buffer in host memory). Everything else, the FlashSAC
learner and the native evaluation/success archive included, is the native code. RUN receives train/ (the native
checkpoint layout: step<N>/, final/, success/), logs/ and h2r_training.json (identity and outcome).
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
REPO = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

FORMAT = "flashdex-h2r-training-v2"
RECIPE = "flashdex-h2r-train-v2"  # MJWarp backend, Isaac contact-sensor definition, composite objects, free wrist
BASE_OVERRIDES = ["envs/robot@robot=sharpa_h2r", "envs/simulator@simulator=mjwarp", "+h2r=default"]


def compose(group: Path, output: Path, overrides: list[str]):
    import hydra
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", lambda s: eval(s), replace=True)
    ov = BASE_OVERRIDES + [f"commands.motion_file={group / 'motion.pt'}", f"save_path={output / 'train'}",
                           f"logger.wandb.run_name=flashdexretarget-h2r-{group.name}"] + list(overrides)
    with hydra.initialize_config_dir(version_base=None, config_dir=str(REPO / "config")):
        cfg = hydra.compose(config_name="flashdexretarget", overrides=ov)
    OmegaConf.resolve(cfg)
    return cfg, ov


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", type=Path, required=True, help="output of flashdex_h2r.pack")
    ap.add_argument("--output", type=Path, required=True, help="new run directory")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. num_envs=256 num_env_steps=2000000")
    args = ap.parse_args(argv)
    group, output = args.group.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg, overrides = compose(group, output, [f"device={args.device}"] + args.overrides)

    import torch
    from omegaconf import OmegaConf

    os.chdir(output)  # native logger writes logs/rsl_rl/ relative to the working directory
    (output / "resolved_config.yaml").write_text(OmegaConf.to_yaml(cfg))
    from common.logger import setup_logger
    from common.utils import configure_torch_backends, set_seed
    from flashdex_h2r.mjwarp.create import create_envs_h2r
    from runner.off_policy_runner import OffPolicyRunner

    class Runner(OffPolicyRunner):
        stop = None

        def _all_solved(self, eval_metrics, env_step):
            done = super()._all_solved(eval_metrics, env_step)
            if done:
                self.stop = {"reason": "all_solved", "env_steps": int(env_step)}
            return done

    set_seed(cfg.seed)
    configure_torch_backends()
    t0 = time.time()
    train_env, eval_env = create_envs_h2r(cfg, group, cfg.device)
    setup_seconds = time.time() - t0
    setup_logger(cfg.logger, cfg.runner)
    runner = Runner(train_env, cfg.runner, cfg.eval, eval_env, headless=True)
    record = {
        "format": FORMAT, "recipe": RECIPE, "group": str(group),
        "group_sha256": _sha(group / "group.json"), "motion_sha256": _sha(group / "motion.pt"),
        "cases": [c["case_id"] for c in json.loads((group / "group.json").read_text())["cases"]],
        "overrides": overrides, "seed": int(cfg.seed), "num_envs": int(cfg.num_envs),
        "physics_dt_s": float(cfg.sim.dt), "decimation": int(cfg.decimation),
        "control_dt_s": float(cfg.sim.dt) * int(cfg.decimation), "budget_env_steps": int(cfg.num_env_steps),
        "setup_seconds": setup_seconds, "method_commit": _git_head(), "method_tree_modified": _git_modified(),
        "torch": torch.__version__,
        "mujoco_warp": __import__("importlib.metadata").metadata.version("mujoco-warp"),
    }
    (output / "h2r_training.json").write_text(json.dumps(record, indent=1))
    t1 = time.time()
    runner.learn(num_learning_iterations=int(cfg.runner.max_iterations), init_at_random_ep_len=True)
    final_steps = int(cfg.step_offset) + int(cfg.runner.max_iterations) * int(cfg.num_train_envs)
    record["outcome"] = runner.stop or {"reason": "budget", "env_steps": final_steps}
    record["train_seconds"] = time.time() - t1
    final = Path(str(runner._save_path_base)) / "final"
    record["final_checkpoint"] = str(final / "flashsac.pt")
    record["final_checkpoint_sha256"] = _sha(final / "flashsac.pt")
    (final / "h2r_checkpoint.json").write_text(json.dumps({
        "format": FORMAT, "recipe": RECIPE, "completed_env_steps": record["outcome"]["env_steps"],
        "stop": record["outcome"]["reason"], "group_sha256": record["group_sha256"],
        "motion_sha256": record["motion_sha256"], "control_dt_s": record["control_dt_s"]}, indent=1))
    (output / "h2r_training.json").write_text(json.dumps(record, indent=1))
    print(f"[train] {record['outcome']} in {record['train_seconds']:.0f} s -> {final}", flush=True)
    try:
        import wandb

        if wandb.run is not None:
            wandb.finish()
    except Exception:
        pass
    sys.stdout.flush()
    os._exit(0)


def _git_head():
    try:
        import subprocess

        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def _git_modified():
    """Whether tracked or untracked source files differ from method_commit (None if unknown)."""
    try:
        import subprocess

        out = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "src", "config", "third_party"],
                             capture_output=True, text=True, check=True).stdout
        return bool(out.strip())
    except Exception:
        return None


if __name__ == "__main__":
    main()
