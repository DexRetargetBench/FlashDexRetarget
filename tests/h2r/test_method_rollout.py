"""The method rollout export (flashdex_h2r.method_rollout).

The name mapping, the package and the replay deployment record run anywhere. The rollout itself needs a CUDA
device and a training run:

    FDR_H2R_RUN=<training run> [FDR_H2R_DEVICE=cuda:0] python -m pytest tests/h2r/test_method_rollout.py -q
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from flashdex_h2r import method_rollout
from h2r_io import load_task
from h2r_io.method_rollout import CONDITIONS, load_method_rollout, write_method_rollout
from flashdex_h2r.robot import within_joint_range

RUN = os.environ.get("FDR_H2R_RUN")
DEVICE = os.environ.get("FDR_H2R_DEVICE", "cuda:0")

# qpos order: the box (7), its lid, then the robot joints b, a. The task names them in another order.
SCENE = """<mujoco><compiler angle="radian"/><worldbody>
  <body name="box"><freejoint name="box_free"/><geom type="box" size=".02 .02 .02"/>
    <body><joint name="box_lid" axis="0 1 0" range="0 1.5"/><geom type="box" size=".02 .02 .005" pos="0 0 .03"/></body>
  </body>
  <body pos="0 0 1"><joint name="b" type="slide" range="-1 1"/><geom size=".01"/>
    <body><joint name="a" range="-0.5 0.5"/><geom size=".01" pos=".05 0 0"/></body>
  </body>
</worldbody></mujoco>"""


def _task(joint_names=("a", "b")):
    return SimpleNamespace(
        task_id="t", demo=SimpleNamespace(demo_id="d"),
        robot=SimpleNamespace(robot_id="r", semantics={"joint_names": list(joint_names),
                                                       "joint_units": [{"a": "rad", "b": "m"}[n] for n in joint_names]}),
        object_binding={"roots": {"box": {"body": "box", "joint": "box_free"}}, "joints": {"lid": "box_lid"}},
        initial_object_state={"object_roots": {"box": [0.3, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]},
                              "object_joints": {"lid": 0.2}})


def _hello(task, case, worlds):
    """The fields of the evaluation's hello that the clients read."""
    return {"type": "hello", "protocol": "h2r-evaluation-v2", "task_id": case["task_id"],
            "demo_id": task.demo.demo_id, "robot_id": task.robot.robot_id, "robot_name": task.robot.name,
            "dt_s": 1 / 300, "end_tick": round(task.duration_s * 300),
            "joint_names": task.robot.semantics["joint_names"], "joint_units": task.robot.semantics["joint_units"],
            "object": task.object_binding,
            "observation": {"contacts": True, "contact_coverage": "robot-all-v1"},
            "episodes": [{"episode_id": f"seed-{i}", "seed": i} for i in range(worlds)]}


def test_rollout_iteration_limit_keeps_other_overflow_checks(caplog):
    from mujoco_warp._src.types import OverflowType
    from flashdex_h2r.mjwarp.sim import SimulationOverflow, TaskSim

    sim = SimpleNamespace(tm=SimpleNamespace(name="case"), nacon=torch.tensor(0), naconmax=10, njmax=10,
                          overflow=torch.tensor([0, int(OverflowType.ITERATIONS)]))
    TaskSim.check_overflow(sim, "export", warn_iteration_limit=True)
    assert "solver iteration limit reached during export (worlds: 1)" in caplog.text
    with pytest.raises(SimulationOverflow, match="ITERATIONS"):
        TaskSim.check_overflow(sim, "strict")
    for flag in (OverflowType.NEFC, OverflowType.LS_ITERATIONS):
        sim.overflow[1] = int(OverflowType.ITERATIONS | flag)
        with pytest.raises(SimulationOverflow, match=flag.name):
            TaskSim.check_overflow(sim, "export", warn_iteration_limit=True)


def test_states_are_mapped_by_name_and_written_as_a_package(tmp_path):
    model, task = mujoco.MjModel.from_xml_string(SCENE), _task()
    start = method_rollout.initial_qpos(model, task, {"a": 0.1, "b": -0.4})
    assert start.tolist() == [0.3, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0, 0.2, -0.4, 0.1]
    with pytest.raises(ValueError):  # joint b is in the model but not in the task: its start would be undefined
        method_rollout.initial_qpos(model, _task(["a"]), {"a": 0.1})

    qpos = start + 0.01 * np.arange(5)[:, None] * np.array([1, 0, 0, 0, 0, 0, 0, 2, 3, 4])
    states = method_rollout.package_states(qpos, method_rollout.state_columns(model, task), 1 / 240)
    np.testing.assert_array_equal(states["time_s"], np.arange(5) / 240)
    np.testing.assert_array_equal(states["robot_q"], qpos[:, [9, 8]])
    np.testing.assert_array_equal(states["object_root_poses"], qpos[:, None, :7])
    np.testing.assert_array_equal(states["object_q"], qpos[:, [7]])

    # A world that diverges ends at its last finite state and fails; its undefined metrics are dropped.
    diverged = qpos.copy()
    diverged[3:, 9] = np.nan
    cut = method_rollout.episode(diverged, {"success": True, "reason": None, "ended_at_s": None,
                                            "metrics": {"object_error_m": float("nan")}},
                                 method_rollout.state_columns(model, task), 1 / 240)
    assert len(cut["states"]["time_s"]) == 3 and cut["verdict"]["ended_at_s"] == pytest.approx(2 / 240)
    assert cut["verdict"]["success"] is False and cut["verdict"]["metrics"] == {"object_error_m": None}
    whole = method_rollout.episode(qpos, {"success": True, "reason": None, "ended_at_s": None, "metrics": {}},
                                   method_rollout.state_columns(model, task), 1 / 240)
    assert len(whole["states"]["time_s"]) == 5 and whole["verdict"]["success"] is True

    verdict = {"success": True, "reason": None, "ended_at_s": None, "metrics": {"object_error_m": 0.01}}
    package = write_method_rollout(
        tmp_path / "rollout", task, method="flashdexretarget", controller={"sha256": "0"}, training_seed=42,
        simulator={"name": "mjwarp", "version": "3", "physics_dt_s": 1 / 240, "control_dt_s": 1 / 60,
                   "device": "gpu", "deterministic": False},
        conditions=method_rollout.CONDITIONS, criteria="native", episodes=[{"states": states, "verdict": verdict}])
    manifest, (loaded,) = load_method_rollout(package, task)
    assert manifest["conditions"] == CONDITIONS  # the only ones the benchmark imports
    np.testing.assert_array_equal(loaded["robot_q"][0], [0.1, -0.4])


def test_replay_deployment_is_the_replay_clients_start_request(tmp_path):
    """Method, controller record and initial pose equal what flashdex_h2r.replay sends to the evaluation."""
    from flashdex_h2r.replay import Replay

    run, group, task_dir = tmp_path / "run", tmp_path / "group", tmp_path / "task"
    archive = run / "train" / "success"
    for directory in (run / "train" / "final", archive / "rollouts", group, task_dir):
        directory.mkdir(parents=True)
    (task_dir / "scene.xml").write_text(SCENE)
    (run / "train" / "final" / "flashsac.pt").write_bytes(b"checkpoint")
    case = {"case_id": "toy/clip/sharpa_wave", "task_id": "t", "slot": 3, "task_path": str(task_dir),
            "wrist_bases": {}, "initial_robot": {"a": 0.0, "b": 0.0}}  # no free wrist in the toy robot
    (group / "group.json").write_text(json.dumps({"cases": [case], "robot": {"wrist_rest": {}}}))
    training = {"group": str(group), "final_checkpoint": str(run / "train" / "final" / "flashsac.pt"),
                "final_checkpoint_sha256": "f", "control_dt_s": 0.0166666668}
    (run / "h2r_training.json").write_text(json.dumps(training))
    (run / "resolved_config.yaml").write_text("step_offset: 0\nnum_train_envs: 2048\n")
    (archive / "manifest.json").write_text(json.dumps(
        {"saved": [{"motion_id": 3, "rollout": "rollouts/m00003.npz", "first_saved_env_step": 4096}]}))
    targets = np.arange(18, dtype=np.float32).reshape(6, 3)
    np.savez(archive / "rollouts" / "m00003.npz", joint_names=np.array(["b", "a", "parked"]),
             initial_joint_pos=np.array([-0.4, 0.7, 2.0], np.float32), joint_pos_target=targets)  # a beyond its range

    hello = {"task_id": "t", "demo_id": "d", "robot_id": "r", "dt_s": 1 / 300, "end_tick": 25,
             "joint_names": ["a", "b"], "episodes": [{"episode_id": "seed-0", "seed": 0}]}
    start = Replay(run).start_request(hello)
    method, controller, pose, (joints, archived) = method_rollout.replay(
        run.resolve(), training, OmegaConf.load(run / "resolved_config.yaml"), case)
    assert (method, controller) == (start["binding"]["method"], start["binding"]["controller"])
    assert within_joint_range({n: pose[n] for n in ["a", "b"]}, task_dir / "scene.xml") \
        == start["initial_robot"]["seed-0"] == {"a": 0.5, "b": pytest.approx(-0.4)}
    assert joints == ["b", "a", "parked"]
    np.testing.assert_array_equal(archived, targets)


@pytest.mark.skipif(not RUN or not torch.cuda.is_available(), reason="needs FDR_H2R_RUN and CUDA")
@pytest.mark.parametrize("deployment", ["policy", "replay"])
def test_rollout_starts_at_the_evaluation_state_and_records_every_physics_step(deployment, tmp_path):
    """The first task of the run's group, two worlds: the client's start request, the evaluation initial
    state as the first state, one state per 240 Hz step to the end of the task."""
    from flashdex_h2r.controller import Controller
    from flashdex_h2r.replay import Replay, find_archive

    run = Path(RUN).resolve()
    training = json.loads((run / "h2r_training.json").read_text())
    case = json.loads((Path(training["group"]) / "group.json").read_text())["cases"][0]
    task = load_task(case["task_path"])
    if deployment == "replay" and find_archive(run, case["task_id"])[2] is None:
        pytest.skip("the first task has no archived rollout")
    package = method_rollout.export(deployment, run, task.path, tmp_path / "rollout", DEVICE, worlds=2)
    manifest, episodes = load_method_rollout(package, task)
    client = Controller(run, device=DEVICE) if deployment == "policy" else Replay(run)
    start = client.start_request(_hello(task, case, 2))
    assert manifest["binding"] == start["binding"]
    assert manifest["conditions"] == CONDITIONS and manifest["simulator"]["deterministic"] is False
    steps = round(task.duration_s * 60)
    initial, objects = start["initial_robot"]["seed-0"], task.initial_object_state
    for states, entry in zip(episodes, manifest["episodes"]):
        np.testing.assert_allclose(states["time_s"], np.arange(4 * steps + 1) / 240, rtol=0, atol=1e-12)
        np.testing.assert_allclose(states["robot_q"][0], np.concatenate(
            [np.atleast_1d(initial[n]) for n in manifest["joint_names"]]), atol=1e-6)
        np.testing.assert_allclose(states["object_root_poses"][0],
                                   [objects["object_roots"][n] for n in manifest["object_roots"]], atol=1e-6)
        np.testing.assert_allclose(states["object_q"][0],
                                   [objects["object_joints"][n] for n in manifest["object_joints"]], atol=1e-6)
        assert entry["verdict"]["ended_at_s"] is None and entry["verdict"]["success"] in (True, False)
        assert set(entry["verdict"]["metrics"]) == {"object_error_m", "object_error_deg"}
