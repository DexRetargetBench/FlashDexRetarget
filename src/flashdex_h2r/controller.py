"""The trained FlashDexRetarget policy as a benchmark controller (closed loop, no physics).

The training stack is rebuilt for the evaluated task with the benchmark frames as its state source
(frames.FrameMultiSim): the same views, command, observation and action managers and the native
evaluation settings (start frame 0, no reset noise, no object assist). Per control step (60 Hz):

    frame k (state at k/60 s) -> views; command.compute (reference index k + 1, the native "next reference")
    -> observations -> FlashSAC deterministic action -> process_action (EMA) -> apply_action (residual decode)
    -> joint position targets: the fingers as they are, each wrist's six coordinates as its 7-number world
    pose (the pose servo's target, flashdex_h2r.wrist with the case's base rotations).

The first frame follows a native reset: managers reset, the command at index 1, link forces zero.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from . import robot as R
from . import wrist as W
from .frames import FrameContacts, FrameMultiSim, FrameState

METHOD = "flashdexretarget"
PROTOCOL = "h2r-evaluation-v2"
COVERAGE = "robot-all-v1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def interaction_steps(cfg, env_steps):
    """Interaction steps completed since the start of training, including the runs a resumed run continued.

    `env_steps` counts from the start (a resumed run starts at `step_offset`); every run of a group uses the
    same number of training environments."""
    if env_steps is None:
        return None
    return int(env_steps) // int(cfg.num_train_envs)


class Controller:
    def __init__(self, run: Path, checkpoint: Path | None = None, device: str = "cuda:0") -> None:
        self.run = Path(run).resolve()
        self.training = json.loads((self.run / "h2r_training.json").read_text())
        OmegaConf.register_new_resolver("eval", lambda s: eval(s), replace=True)
        self.cfg = OmegaConf.load(self.run / "resolved_config.yaml")
        self.group = Path(self.training["group"])
        self.checkpoint = Path(checkpoint) if checkpoint else Path(self.training["final_checkpoint"]).parent
        meta = self.checkpoint / "h2r_checkpoint.json"
        self.meta = json.loads(meta.read_text()) if meta.exists() else {}
        self.device = device
        # the training control period (240 Hz x 4), exact: the config stores the physics step rounded
        self.control_dt = 1.0 / round(1.0 / (float(self.cfg.sim.dt) * int(self.cfg.decimation)))
        self.trace: list[dict] = []

    # ── start ──────────────────────────────────────────────────────────────────────────────────

    def _check(self, hello: dict) -> dict:
        if hello.get("protocol") != PROTOCOL:
            raise ValueError(f"Unsupported protocol {hello.get('protocol')!r}")
        group = json.loads((self.group / "group.json").read_text())
        case = next((c for c in group["cases"] if c["task_id"] == hello["task_id"]), None)
        if case is None:
            raise ValueError(f"task {hello['task_id']} is not in the policy's training group")
        if hello["robot_name"] != R.ROBOT_NAME or hello["demo_id"] != case["demo_id"] \
                or hello["robot_id"] != case["robot_id"]:
            raise ValueError("hello does not match the prepared task")
        obs = hello["observation"]
        if not obs.get("contacts") or obs.get("contact_coverage") != COVERAGE:
            raise ValueError(f"contact observation with coverage {COVERAGE} is required "
                             "(start the server with contact_sensing.include_robot_robot=true)")
        return case

    def _build(self, hello: dict, case: dict) -> None:
        from agents import build_agent
        from envs.vec_env import FlatObsVecEnv
        from simulator.isaacsim.env import IsaacEnvCfg, IsaacManagerBasedRlEnv

        from .mjwarp.create import build_managers, build_scene

        cfg = self.cfg
        B = len(hello["episodes"])
        with open_dict(cfg):
            cfg.num_envs = B
            cfg.scene.num_envs = B
            cfg.runner.agent.buffer_max_length = 1024
            cfg.runner.agent.buffer_min_length = 1
            cfg.runner.agent.buffer_device_type = "cuda" if self.device.startswith("cuda") else "cpu"
            cfg.runner.agent.device_type = "cuda" if self.device.startswith("cuda") else "cpu"
            cfg.runner.agent.use_compile = False
        slots = torch.full((B,), int(case["slot"]), dtype=torch.long)
        scene, sim, _, _ = build_scene(cfg, self.group, self.device, num_envs=B, env_slots=slots,
                                       sim_factory=lambda models, nw, servos: FrameMultiSim(models, nw, self.device,
                                                                                            servos))
        env_cfg = IsaacEnvCfg(decimation=int(cfg.decimation), physics_dt=float(cfg.sim.dt),
                              episode_length_s=1.0e9, seed=None, num_envs=B, **build_managers(cfg))
        env = IsaacManagerBasedRlEnv(env_cfg, scene, sim, device=self.device)
        cmd = env.command_manager.get_term(cfg.commands.name)
        ev = cfg.eval
        cmd.set_eval_mode(sampling_mode=ev.command.sampling_mode,
                          noise_to_initial_level=float(ev.command.noise_to_initial_level),
                          start_frame=int(ev.command.start_frame))
        cmd._xfrc_curr_ctrl = None
        cmd.cfg.object.pin_objects = False
        cmd.motion_ids[:] = int(case["slot"])
        self.env, self.cmd, self.scene = env, cmd, scene
        self.state = FrameState(scene.multi, hello)
        self.contacts = FrameContacts(scene.contacts, scene.multi.sims[0].tm)
        flat = FlatObsVecEnv.from_env(env, share_obs=bool(cfg.share_actor_critic_obs),
                                      reward_heads=OmegaConf.to_container(cfg.runner.agent.reward_heads, resolve=True))
        _, env_info = flat.reset()
        self.agent = build_agent(cfg.runner.agent, flat, env_info, ev.command_name)
        self.agent.load(str(self.checkpoint))
        self.enc_keys = sorted(k for k in env.observation_manager.active_terms if k not in ("actor", "critic"))
        robot = scene.robot
        self.wrists = {W.free_joint(s): i for i, s in enumerate(("left", "right"))}  # the views' wrist order
        self.joint_cols = {n: robot.joint_names.index(n) for n in hello["joint_names"] if n not in self.wrists}
        if set(hello["joint_names"]) != set(self.joint_cols) | set(self.wrists):
            raise ValueError("the task's joints differ from the policy's robot")

    def start_request(self, hello: dict) -> dict:
        from h2r_io import client

        case = self._check(hello)
        self.ticks = client.control_ticks(hello, self.control_dt)
        self._build(hello, case)
        self.ids = [e["episode_id"] for e in hello["episodes"]]
        self.case, self.hello = case, hello
        names = hello["joint_names"]
        from .robot import within_joint_range

        init = within_joint_range({n: case["initial_robot"][n] for n in names}, Path(case["task_path"]) / "scene.xml")
        bodies = sorted({b for side in case["bodies"].values() for b in side["mjcf"]}
                        | set(self.state.root_bodies))
        ckpt = self.checkpoint / "flashsac.pt"
        steps = self.meta.get("completed_env_steps")
        # The native training clock: interaction steps (one control step of every training environment).
        controller = {"checkpoint": str(ckpt), "sha256": sha256(ckpt),
                      "completed_iterations": interaction_steps(self.cfg, steps), "completed_env_steps": steps,
                      "progress_unit": "interaction_steps", "training_run": str(self.run),
                      "recipe": self.training.get("recipe"), "group": str(self.group)}
        self.k = None
        return client.start_request(hello, method=METHOD, controller=controller,
                                    initial_robot={i: dict(init) for i in self.ids},
                                    control_dt_s=self.control_dt, bodies=bodies, contacts=True)

    # ── control ────────────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def step(self, frames: dict) -> dict | None:
        if frames["done"]:
            return None
        t0 = time.perf_counter()
        env = self.env
        rows, eps = [], []
        for row, e in enumerate(frames["episodes"]):
            if not e["done"]:
                rows.append(row)
                eps.append(e)
        k = eps[0]["tick"] // self.ticks
        if any(e["tick"] != k * self.ticks for e in eps):
            raise ValueError("episodes out of lockstep")
        if self.k is None:
            if k != 0:
                raise ValueError(f"first frame at tick {eps[0]['tick']}")
            env.reset()                                  # native reset: managers, LPF, command index 1
            self.cmd.motion_ids[:] = int(self.case["slot"])
        elif k != self.k + 1:
            raise ValueError(f"frame {k} after frame {self.k}")
        self.state.write(rows, eps)
        self.contacts.write(rows, eps)
        self.scene._clock.bump()
        if self.k is not None:
            env.episode_length_buf += 1
            env.command_manager.compute(dt=env.step_dt)  # reference index k + 1
        obs = env.observation_manager.compute(update_history=True)
        self.last_obs = obs  # diagnostics: the observation groups and the action of this step
        flat = torch.cat([obs["actor"]] + [obs[key] for key in self.enc_keys], dim=-1) if self.enc_keys \
            else obs["actor"]
        action = torch.as_tensor(np.asarray(self.agent.act(flat, deterministic=True)), device=self.device)
        self.last_action = action
        env.action_manager.process_action(action)
        env.action_manager.apply_action()
        robot = self.scene.robot
        target = robot.data.joint_pos_target
        fingers = target[:, list(self.joint_cols.values())].cpu().numpy()
        pos, quat = robot.wrist_pose(target[:, robot._wrist_cols])
        poses = torch.cat([pos, quat], -1).double().cpu().numpy()          # (B, 2, 7)
        self.k = k
        commands = {}
        for r, e in zip(rows, eps):
            joint_targets = dict(zip(self.joint_cols, fingers[r].tolist()))
            joint_targets.update({n: poses[r, i].tolist() for n, i in self.wrists.items()})
            commands[e["episode_id"]] = {"tick": e["tick"], "joint_targets": joint_targets}
        self.trace.append({"k": k, "tick": eps[0]["tick"], "motion_step": int(self.cmd.motion_steps[0]),
                           "active": len(rows), "seconds": time.perf_counter() - t0})
        return {"type": "step", "commands": commands}
