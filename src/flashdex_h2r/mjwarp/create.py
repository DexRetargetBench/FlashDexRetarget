"""create_envs for the H2R group: the counterpart of simulator/isaacsim/create.py in its per-env-object mode
(one object slot per task, environments allotted by motion count, each environment on its slot's task)."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from omegaconf import open_dict

from envs import build_actions, build_commands, build_curriculum, build_events, build_observations, build_rewards, \
    build_terminations
from simulator.isaacsim.create import _alloc_by_motion_count
from simulator.isaacsim.entity import _FreshnessClock
from simulator.isaacsim.env import IsaacEnvCfg, IsaacManagerBasedRlEnv
from simulator.isaacsim.sensors import (
    AlllinkContactAdapter,
    AlllinkContactPosAdapter,
    FingertipContactAdapter,
    FingertipPenetrationAdapter,
)

from .. import robot as R
from h2r_io import load_robot, load_task
from .sim import MultiSim, TaskModel
from .views import BodySet, ContactLinks, LinkBank, ObjectView, RobotView, SceneAdapter, SimAdapter


def load_group(group_dir: Path) -> tuple[dict, dict]:
    group = json.loads((group_dir / "group.json").read_text())
    if group.get("format") != "flashdex-h2r-group-v2":
        raise ValueError(f"{group_dir}: not an H2R training group")
    packed = torch.load(group_dir / "motion.pt", map_location="cpu", weights_only=False)
    return group, packed


def body_bounds(m: mujoco.MjModel) -> dict[str, float]:
    """Per body: max over its collision geoms of |geom offset| + bounding radius (native mjcf_meta.body_bound)."""
    out: dict[str, float] = {}
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        out[b] = max(out.get(b, 0.0), float(np.linalg.norm(m.geom_pos[g])) + float(m.geom_rbound[g]))
    return out


def build_scene(cfg, group_dir: Path, device: str, num_envs: int | None = None, env_slots: torch.Tensor | None = None,
                sim_factory=None):
    """(scene adapter, sim adapter, group, packed); fills cfg.commands.object like the Isaac path.

    Training: environments allotted over every slot by motion count, physics from MultiSim. The deployment
    client passes env_slots (every env on its task's slot) and a sim_factory(models, nworlds) of the same shape
    whose state comes from the benchmark's frames; only the slots that have environments get a model.
    The robot entity has the method's joints (robot.wrist_chain_spec); the task models' free wrists are driven
    by the robot's pose servos."""
    group, packed = load_group(group_dir)
    robot = load_robot(group["robot"]["package"])
    R.install_naming(robot.semantics)
    spec_fn = lambda: R.wrist_chain_spec(R.robot_spec(robot.mjcf))  # noqa: E731
    servos = robot.semantics["pose_servos"]
    robot_model = spec_fn().compile()
    cases = group["cases"]
    S = len(cases)
    if packed["motion_object_slot_right"].tolist() != list(range(S)):
        raise ValueError("expected one object slot per task, in case order")

    motion_cfg = cfg.commands
    pool = group_dir.resolve()
    dirs = {s: list(packed[f"{s}_object_mesh_dirs"]) for s in ("right", "left")}
    shared = [dirs["right"][i] == dirs["left"][i] for i in range(S)]
    all_shared, mixed = all(shared), any(shared) and not all(shared)
    with open_dict(motion_cfg.object):
        motion_cfg.object.entity_names = {s: ("object_right" if all_shared else f"object_{s}") for s in ("right", "left")}
        motion_cfg.object.shared_slots = shared if mixed else None
        motion_cfg.object.mesh_paths = {s: [str(pool / d / "visual.obj") for d in dirs[s]] for s in ("right", "left")}
        motion_cfg.object.mesh_scales = {s: [1.0] * S for s in ("right", "left")}

    if num_envs is not None:
        with open_dict(cfg):
            cfg.scene.num_envs = int(num_envs)
    if env_slots is None:
        assigned = _alloc_by_motion_count(cfg, packed["motion_object_slot_right"].long(), S)
    else:
        assigned = torch.as_tensor(env_slots, dtype=torch.long)
        if bool((assigned[1:] < assigned[:-1]).any()):
            raise ValueError("environments must be grouped by slot in ascending order")
    counts = torch.bincount(assigned, minlength=S).tolist()
    live = [k for k in range(S) if counts[k] > 0]
    if env_slots is None and len(live) != S:
        raise ValueError(f"every task needs an environment: {counts}")
    nworlds = [counts[k] for k in live]

    timestep = float(cfg.sim.dt)
    models = []
    for k in live:
        c = cases[k]
        task = load_task(c["task_path"])
        if task.task_id != c["task_id"]:
            raise ValueError(f"{c['case_id']}: task directory holds a different task")
        models.append(TaskModel.load(c["key"], str(task.scene_xml), timestep))
    if sim_factory is None:
        mw = cfg.sim.mjwarp
        multi = MultiSim(models, nworlds, device, int(mw.nconmax), int(mw.njmax), servos)
    else:
        multi = sim_factory(models, nworlds, servos)
    cases_live = [cases[k] for k in live]

    clock = _FreshnessClock()
    scene = SceneAdapter(multi, clock)
    scene.assigned_obj_slot = assigned.to(device)
    sim = SimAdapter(multi)
    sim._clock, sim.scene = clock, scene

    parked = group["robot"]["parked_left"] | group["robot"].get("parked_right", {})
    robot_view = RobotView(multi, robot_model, spec_fn, models, [c["hand_sides"] for c in cases_live], parked, clock,
                           [c["wrist_bases"] for c in cases_live], group["robot"]["wrist_rest"])
    robot_view.spec_for = lambda bases: R.wrist_chain_spec(R.robot_spec(robot.mjcf), bases)
    robot_view.case_bases = torch.as_tensor([[c["wrist_bases"][s] for s in ("left", "right")] for c in cases],
                                            dtype=torch.float64)  # (S, 2, 3, 3), every case: the reference FK
    scene.robot = robot_view
    scene.entities[cfg.robot.entity_name] = robot_view

    for side in ("right", "left"):
        scene.object_bodies[side] = BodySet(multi, models, [c["bodies"][side]["mjcf"] for c in cases_live], clock,
                                            width=packed[f"obj_{side}_body_pos"].shape[1])
    slot_t = torch.as_tensor(shared, device=device)[scene.assigned_obj_slot]
    scene.alias_left = slot_t if mixed else None
    scene.entities["object_right"] = ObjectView(scene.object_bodies["right"], None, 1)
    if not all_shared:
        scene.entities["object_left"] = ObjectView(scene.object_bodies["left"], scene.alias_left, 2)
    scene.obj_inertia_stack = {s: torch.stack([scene.object_bodies[s]._inertia_task[live.index(k)][0]
                                               if k in live else torch.eye(3, device=device) for k in range(S)])
                               for s in ("right", "left")}
    scene.set_object_reference([packed["h2r_object_state"][k] for k in live])

    links = {s: R.contact_links(s) for s in ("right", "left")}
    contacts = ContactLinks(multi, models, links)
    scene.contacts = contacts
    bounds = body_bounds(robot_model)
    banks = {}
    for side in ("right", "left"):
        bank = LinkBank(contacts, side, clock, device)
        bank.margins = torch.tensor([bounds.get(b, 0.03) + 0.015 for b in links[side]], dtype=torch.float32,
                                    device=device)
        tip_bodies = [mujoco.mj_id2name(robot_model, mujoco.mjtObj.mjOBJ_BODY,
                                        robot_model.site_bodyid[robot_model.site(f"contact_{side}_{f}_tip").id])
                      for f in R.FINGERS]
        bank.tip_rows = tuple(links[side].index(b) for b in tip_bodies)
        ids, _ = robot_view.find_bodies(links[side], preserve_order=True)
        bank.link_pos_fn = lambda ids=tuple(ids): robot_view.data.body_link_pos_w[:, list(ids)]
        p = side[0]
        scene.sensors[f"{p}_alllink_contact"] = AlllinkContactAdapter(bank)
        scene.sensors[f"{p}_alllink_contact_pos"] = AlllinkContactPosAdapter(bank)
        scene.sensors[f"{p}_fingertip_contact"] = FingertipContactAdapter(bank)
        scene.sensors[f"{p}_fingertip_penetration"] = FingertipPenetrationAdapter(bank, side=side)
        banks[side] = bank

    def _bind(slot_fn, cmd_fn) -> None:
        for bank in banks.values():
            bank.command_fn = cmd_fn

    scene._bind_sensor_callbacks = _bind
    multi.capture()
    return scene, sim, group, packed


def build_managers(cfg):
    entity, command = cfg.robot.entity_name, cfg.commands.name
    return dict(
        observations=build_observations(cfg.obs, command_name=command, entity_name=entity),
        rewards=build_rewards(cfg.rewards, command_name=command, entity_name=entity),
        commands=build_commands(cfg.commands),
        actions=build_actions(cfg.actions),
        terminations=build_terminations(cfg.terminations, command_name=command, entity_name=entity),
        curriculum=build_curriculum(cfg.curriculum, command_name=command, entity_name=entity),
        events=build_events(cfg.events),
    )


def create_envs_h2r(cfg, group_dir: Path, device: str):
    """(train_env, eval_env) for one group, wrapper-compatible with the native create_envs."""
    from mjlab.rl import RslRlVecEnvWrapper

    from evaluation.isaac import SharedEvalEnv, build_eval_plan

    scene, sim, group, packed = build_scene(cfg, group_dir, device)
    managers = build_managers(cfg)
    env_cfg = IsaacEnvCfg(decimation=int(cfg.decimation), physics_dt=float(cfg.sim.dt),
                          episode_length_s=float(cfg.episode_length_s), seed=cfg.get("seed", None),
                          num_envs=int(scene.num_envs), **managers)
    env = IsaacManagerBasedRlEnv(env_cfg, scene, sim, device=device)
    cmd = env.command_manager.get_term(cfg.eval.command_name)
    env._isaac_eval_plan = build_eval_plan(scene.assigned_obj_slot, cmd.motion_lib.traj_obj_slot["right"],
                                           int(cfg.eval.num_per_motion))
    cfg.eval.callbacks[0]._target_ = "evaluation.isaac.IsaacMotionTrackingEvalSetup"
    print(f"[h2r] {len(group['cases'])} tasks, {scene.num_envs} envs "
          f"({torch.bincount(scene.assigned_obj_slot).tolist()}), eval sweep {len(env._isaac_eval_plan)} batches",
          flush=True)
    return RslRlVecEnvWrapper(env), SharedEvalEnv(env, cfg.eval)
