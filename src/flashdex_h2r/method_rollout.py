"""method_rollout: one task rolled out in the training simulation, as the benchmark's method rollout.

    python -m flashdex_h2r.method_rollout --deployment policy|replay --run RUN --task TASK --output DIR \
        [--device cuda:0]

Next to its independent evaluation the benchmark reports how a method does in its own simulator
(`method-sim`, self-reported). This entry runs what an evaluation client deploys in the simulation the policy
was trained in (MJWarp with the run's resolved configuration: 240 Hz physics, 4 steps per 60 Hz control step)
and writes the generalized coordinates after every physics step as an `h2r-method-rollout-v1` package
(h2r_io.method_rollout), which `h2r-bench import-method-rollout` scores:

- policy: the final checkpoint in closed loop on the native observations (flashdex_h2r.evaluate);
- replay: the archived successful rollout's joint targets in open loop (flashdex_h2r.replay).

Each reports the method identity, controller record and initial pose of its client's start request. The
environment is the native evaluation's (reference from frame 0, deterministic actions, no object assist, no
terminations, no curriculum, no noise), except for the start: the evaluation's initial state (the client's
pose, the task's object start state, every velocity zero) replaces the native reset, which starts with the
reference velocities. MJWarp is not bitwise reproducible, so WORLDS worlds run from that one state. The
verdict of each world is the native evaluation's pass rule (TrackingPerformance).
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf, open_dict  # noqa: E402

from flashdex_h2r import controller as closed_loop  # noqa: E402
from flashdex_h2r import replay as open_loop  # noqa: E402
from h2r_io import load_task  # noqa: E402
from h2r_io.method_rollout import state_names, write_method_rollout  # noqa: E402
from flashdex_h2r.robot import within_joint_range  # noqa: E402

WORLDS = 10
# How the rollout is run; the benchmark accepts a method rollout only as such.
CONDITIONS = {
    "initial_state": "evaluation",  # the client's initial pose, the task's object start state (start_at)
    "initial_velocity": "zero",
    "assistance": "none",  # native evaluation mode: no object assist; no wrench is applied (checked)
    "disturbance": "none",  # the recipe has no perturbation, reset noise or observation noise in evaluation
    "action": "deterministic",  # the policy's deterministic action, or the archived targets
}


# ── what the evaluation clients deploy ───────────────────────────────────────────────────────────


def policy(run: Path, training: dict, cfg, case: dict):
    """flashdex_h2r.evaluate: the final checkpoint, started at the IK first frame."""
    checkpoint = Path(training["final_checkpoint"])
    meta = checkpoint.parent / "h2r_checkpoint.json"
    steps = json.loads(meta.read_text()).get("completed_env_steps") if meta.exists() else None
    controller = {"checkpoint": str(checkpoint), "sha256": closed_loop.sha256(checkpoint),
                  "completed_iterations": closed_loop.interaction_steps(cfg, steps), "completed_env_steps": steps,
                  "progress_unit": "interaction_steps", "training_run": str(run),
                  "recipe": training.get("recipe"), "group": str(Path(training["group"]))}
    return closed_loop.METHOD, controller, case["initial_robot"], None


def replay(run: Path, training: dict, cfg, case: dict):
    """flashdex_h2r.replay: the archived rollout's joint targets, started at its reset pose."""
    _, case, path = open_loop.find_archive(run, case["task_id"])
    if path is None:
        raise RuntimeError(f"no archived successful rollout for {case['case_id']}: nothing to replay")
    with np.load(path, allow_pickle=False) as z:
        joints, initial, targets = z["joint_names"].tolist(), z["initial_joint_pos"], z["joint_pos_target"]
    group = json.loads((Path(training["group"]) / "group.json").read_text())
    pose = open_loop.bench_targets(joints, initial[None].astype(np.float64), list(case["initial_robot"]),
                                   case["wrist_bases"],
                                   group["robot"]["wrist_rest"])[0]
    steps = int(case["archive_entry"]["first_saved_env_step"])
    controller = {"checkpoint": str(path), "archive_sha256": open_loop.sha256(path),
                  "completed_iterations": closed_loop.interaction_steps(cfg, steps), "completed_env_steps": steps,
                  "progress_unit": "interaction_steps_at_archiving", "training_run": str(run),
                  "training_final_checkpoint_sha256": training.get("final_checkpoint_sha256")}
    return open_loop.METHOD, controller, pose, (joints, targets)


DEPLOYMENTS = {"policy": policy, "replay": replay}


# ── states by name ───────────────────────────────────────────────────────────────────────────────


def state_columns(model, task) -> dict:
    """qpos addresses in the method's model of the package's state columns (h2r_io state_names), by name; a
    free wrist takes its 7 qpos columns (the protocol's pose layout)."""
    import mujoco

    names, binding = state_names(task), task.object_binding
    address = lambda joint: int(model.joint(joint).qposadr[0])  # noqa: E731
    width = lambda joint: 7 if model.joint(joint).type[0] == mujoco.mjtJoint.mjJNT_FREE else 1  # noqa: E731
    return {"robot_q": [address(n) + i for n in names["joint_names"] for i in range(width(n))],
            "object_roots": [address(binding["roots"][n]["joint"]) for n in names["object_roots"]],
            "object_q": [address(binding["joints"][n]) for n in names["object_joints"]]}


def initial_qpos(model, task, pose: dict) -> np.ndarray:
    """The evaluation initial state as the model's qpos: the robot at `pose`, the objects at the task's start."""
    names, columns, start = state_names(task), state_columns(model, task), task.initial_object_state
    qpos = np.full(model.nq, np.nan)
    qpos[columns["robot_q"]] = np.concatenate([np.atleast_1d(np.asarray(pose[n], np.float64))
                                               for n in names["joint_names"]])
    for address, name in zip(columns["object_roots"], names["object_roots"]):
        qpos[address:address + 7] = start["object_roots"][name]
    qpos[columns["object_q"]] = [start["object_joints"][n] for n in names["object_joints"]]
    if np.isnan(qpos).any():
        raise ValueError("the task model has joints besides the task's robot and objects")
    return qpos


def package_states(qpos: np.ndarray, columns: dict, physics_dt: float) -> dict:
    """The package arrays of one world from its qpos after every physics step (the first row is the start)."""
    roots = np.add.outer(np.asarray(columns["object_roots"], dtype=int), np.arange(7))
    return {"time_s": np.arange(len(qpos)) * physics_dt, "robot_q": qpos[:, columns["robot_q"]],
            "object_root_poses": qpos[:, roots], "object_q": qpos[:, columns["object_q"]]}


def episode(qpos: np.ndarray, verdict: dict, columns: dict, physics_dt: float) -> dict:
    """One world as a package episode. A world whose simulation diverged ends at its last finite state and
    fails, whatever the native rule made of its errors."""
    finite = np.isfinite(qpos).all(axis=1)
    if not finite.all():
        qpos = qpos[:int(finite.argmin())]
        verdict = {**verdict, "success": False, "reason": "the simulation state became non-finite",
                   "ended_at_s": (len(qpos) - 1) * physics_dt}
    metrics = {name: value if np.isfinite(value) else None for name, value in verdict["metrics"].items()}
    return {"states": package_states(qpos, columns, physics_dt), "verdict": {**verdict, "metrics": metrics}}


# ── the training simulation ──────────────────────────────────────────────────────────────────────


def build_env(cfg, group: Path, slot: int, worlds: int, device: str):
    """The training environment of one clip in `worlds` worlds, in the native evaluation mode."""
    from evaluation.isaac import SharedEvalEnv
    from simulator.isaacsim.env import IsaacEnvCfg, IsaacManagerBasedRlEnv

    from flashdex_h2r.mjwarp.create import build_managers, build_scene

    with open_dict(cfg):
        cfg.num_envs = worlds
    scene, sim, _, _ = build_scene(cfg, group, device, num_envs=worlds, env_slots=torch.full((worlds,), slot))
    env = IsaacManagerBasedRlEnv(IsaacEnvCfg(decimation=int(cfg.decimation), physics_dt=float(cfg.sim.dt),
                                             episode_length_s=1.0e9, seed=None, num_envs=worlds,
                                             **build_managers(cfg)), scene, sim, device=device)
    SharedEvalEnv(env, cfg.eval).enter_eval()  # frame 0, no reset noise, no assist, terminations or curriculum
    env.command_manager.get_term(cfg.eval.command_name).motion_ids[:] = slot
    return env


def load_agent(cfg, env, checkpoint: Path):
    """The FlashSAC agent of a checkpoint, built as in training (with a token replay buffer)."""
    from agents import build_agent
    from envs.vec_env import FlatObsVecEnv

    kind = torch.device(env.device).type
    with open_dict(cfg):
        cfg.runner.agent.update({"buffer_max_length": 1024, "buffer_min_length": 1, "buffer_device_type": kind,
                                 "device_type": kind, "use_compile": False})
    flat = FlatObsVecEnv.from_env(env, share_obs=bool(cfg.share_actor_critic_obs),
                                  reward_heads=OmegaConf.to_container(cfg.runner.agent.reward_heads, resolve=True))
    agent = build_agent(cfg.runner.agent, flat, flat.reset()[1], cfg.eval.command_name)
    agent.load(str(checkpoint.parent))
    return agent


def start_at(env, qpos: np.ndarray) -> dict:
    """A native evaluation reset whose state is replaced by `qpos` at rest in every world; returns the
    observation of that state. The position targets hold the written pose, as after a native reset."""
    scene, sim, robot = env.scene, env.scene.multi.sims[0], env.scene.robot
    env.reset()
    sim.qpos[:] = torch.as_tensor(qpos, dtype=sim.qpos.dtype, device=sim.qpos.device)
    sim.qvel.zero_()
    scene.multi.kinematics_stale = True
    scene._clock.bump()
    robot.write_joint_state_to_sim(robot.data.joint_pos, torch.zeros_like(robot.data.joint_vel))
    env.sim.forward()
    return env.observation_manager.compute(update_history=True)


def policy_step(env, agent, obs: dict) -> dict:
    """One control step of the native evaluation rollout (evaluation.evaluate._rollout)."""
    from evaluation.evaluate import _flat_actor_obs

    keys = sorted(key for key in obs if key not in ("actor", "critic"))
    action = agent.act(_flat_actor_obs(obs, keys), deterministic=True)
    return env.step(torch.as_tensor(np.asarray(action), device=env.device))[0]


def target_step(env, target: torch.Tensor) -> None:
    """One control step of env.step with given joint targets (entity order) in place of an action: the physics
    steps and the command (reference frame, native metrics), without rewards and observations."""
    env.scene.robot.set_joint_position_target(target.expand(env.num_envs, -1))
    for _ in range(env.cfg.decimation):
        env._sim_step_counter += 1
        env.scene.write_data_to_sim()
        env.sim.step()
        env._bump_clock()
    env.sim.forward()
    env.command_manager.compute(dt=env.step_dt)


def verdicts(perf) -> list[dict]:
    """Per world the native evaluation's verdict (the rule of the success archive, evaluation.evaluate)."""
    state = [perf.collect_state()]
    passed = ~perf.per_env_fail_obj(state)[:, perf.k1_idx] & perf.per_env_scored(state)
    count = state[0]["count_per_env"].clamp(min=1.0)[:, None]
    position = (state[0]["metric_sums"]["error_obj_trans"] / count).amax(dim=1)
    rotation = torch.rad2deg(state[0]["metric_sums"]["error_obj_rot"] / count).amax(dim=1)
    return [{"success": ok, "reason": None if ok else f"mean object error {100 * p:.1f} cm, {r:.1f} deg",
             "ended_at_s": None,  # the native evaluation has no terminations (a diverged world: see episode)
             "metrics": {"object_error_m": p, "object_error_deg": r}}
            for ok, p, r in zip(passed.tolist(), position.tolist(), rotation.tolist())]


# ── export ───────────────────────────────────────────────────────────────────────────────────────


@torch.no_grad()
def export(deployment: str, run: Path, task_path: Path, output: Path, device: str = "cuda:0",
           worlds: int = WORLDS) -> Path:
    """Write the method rollout of one task of the run's training group.

    Raises:
        ValueError: the task is not in the group, or the run does not use the native object criterion.
        RuntimeError: nothing is archived for the task (replay), or a world left the declared conditions.
    """
    from hydra.utils import instantiate

    run, task = Path(run).resolve(), load_task(task_path)
    training = json.loads((run / "h2r_training.json").read_text())
    cfg, group = OmegaConf.load(run / "resolved_config.yaml"), Path(training["group"])
    case = next((c for c in json.loads((group / "group.json").read_text())["cases"]
                 if c["task_id"] == task.task_id), None)
    if case is None:
        raise ValueError(f"task {task.task_id} is not in the run's training group")
    if str(cfg.eval.get("success_criterion", "obj")) != "obj":
        raise ValueError("the verdict implements the native object criterion (eval.success_criterion=obj)")
    method, controller, pose, archive = DEPLOYMENTS[deployment](run, training, cfg, case)
    pose = within_joint_range({n: pose[n] for n in state_names(task)["joint_names"]},
                              Path(case["task_path"]) / "scene.xml")  # as the clients propose it
    # The training periods, exact (the config stores them rounded; MJWarp steps in single precision).
    control_dt = 1.0 / round(1.0 / (float(cfg.sim.dt) * int(cfg.decimation)))
    physics_dt, steps = control_dt / int(cfg.decimation), round(task.duration_s / control_dt)

    env = build_env(cfg, group, int(case["slot"]), worlds, device)
    sim, robot = env.scene.multi.sims[0], env.scene.robot
    if archive is None:
        agent = load_agent(cfg, env, Path(training["final_checkpoint"]))
    else:
        joints, targets = archive
        if len(targets) < steps:
            raise RuntimeError(f"archived rollout has {len(targets)} control steps, the task needs {steps}")
        targets = torch.as_tensor(targets[:, [joints.index(n) for n in robot.joint_names]], device=device)
    perf = instantiate(next(cb for cb in cfg.eval.callbacks if cb._target_.endswith(".TrackingPerformance")))

    physics_step, recorded = env.sim.step, []

    def recorded_step() -> None:
        physics_step()
        recorded.append(sim.qpos.clone())

    env.sim.step = recorded_step  # every physics step of env.step and target_step
    obs = start_at(env, initial_qpos(sim.tm.mjm, task, pose))
    recorded.append(sim.qpos.clone())
    perf.on_start(env)
    for k in range(steps):
        if archive is None:
            obs = policy_step(env, agent, obs)
        else:
            target_step(env, targets[k])
        perf.on_step(env)
    env.scene.multi.check_overflow("the method rollout", warn_iteration_limit=True)
    if bool(sim.xfrc.any()):
        raise RuntimeError("an external wrench was applied during the rollout")

    qpos = torch.stack(recorded, dim=1).double().cpu().numpy()  # (worlds, physics steps + 1, nq)
    columns, limits = state_columns(sim.tm.mjm, task), perf.thresholds
    criteria = (f"Native evaluation rule (TrackingPerformance, object criterion): for each hand, the error of "
                f"its object (the worst body of a composite object), averaged over the control steps after the "
                f"first {perf.grace_steps}, is at most {100 * limits['obj_trans']:g} cm and "
                f"{limits['obj_rot_deg']:g} deg. The native evaluation, which filled the success archive, "
                f"starts with the reference velocities; this rollout starts at rest.")
    return write_method_rollout(
        output, task, method=method, controller=controller, training_seed=int(training["seed"]),
        simulator={"name": "mjwarp", "version": version("mujoco-warp"), "physics_dt_s": physics_dt,
                   "control_dt_s": control_dt, "device": torch.cuda.get_device_name(device),
                   "deterministic": False},
        conditions=CONDITIONS, criteria=criteria,
        episodes=[episode(q, verdict, columns, physics_dt) for q, verdict in zip(qpos, verdicts(perf))])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deployment", choices=sorted(DEPLOYMENTS), required=True)
    ap.add_argument("--run", type=Path, required=True, help="a flashdex_h2r.train run")
    ap.add_argument("--task", type=Path, required=True, help="task directory of one case of the run's group")
    ap.add_argument("--output", type=Path, required=True, help="new package directory")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    torch.set_num_threads(4)  # as flashdex_h2r.evaluate
    print(export(args.deployment, args.run, args.task, args.output, args.device))


if __name__ == "__main__":
    main()
