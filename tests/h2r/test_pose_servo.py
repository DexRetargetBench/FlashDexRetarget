"""The MJWarp pose servo of the free wrists (flashdex_h2r.mjwarp.sim) against the benchmark's documented law.

The benchmark pins UniSim's floating_root_servo to the same law (h2r-bench tests/evaluation/backends/
test_pose_servo.py); here the training physics follows it on a task scene, stepped at the evaluation's 300 Hz.

    FDR_H2R_TASK=<suite>/tasks/<dataset>/<sequence>/vw_free_sharpa_wave [FDR_H2R_DEVICE=cuda:0] \
        python -m pytest tests/h2r/test_pose_servo.py -q
"""

from __future__ import annotations

import os

import mujoco
import numpy as np
import pytest
import torch

TASK = os.environ.get("FDR_H2R_TASK")
DEVICE = os.environ.get("FDR_H2R_DEVICE", "cuda:0")
DT = 1 / 300

pytestmark = pytest.mark.skipif(not TASK or not torch.cuda.is_available(), reason="needs FDR_H2R_TASK and CUDA")


def _mul(a, b):
    return np.r_[a[0] * b[0] - a[1:] @ b[1:], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


def law(qpos, qvel, target, gains):
    """The benchmark's generalized force of one free joint (h2r-bench test_pose_servo.law)."""
    kp_t, kd_t, kp_r, kd_r = gains
    q = qpos[3:] / np.linalg.norm(qpos[3:])
    rel = _mul(q * [1, -1, -1, -1], target[3:] / np.linalg.norm(target[3:]))
    if rel[0] < 0 or (rel[0] == 0 and rel[1:][np.flatnonzero(rel[1:])[0]] < 0):
        rel = -rel
    n = np.linalg.norm(rel[1:])
    err = 2 * np.arctan2(n, rel[0]) * rel[1:] / n if n > 0 else np.zeros(3)
    return np.r_[kp_t * (target[:3] - qpos[:3]) - kd_t * qvel[:3], kp_r * err - kd_r * qvel[3:]]


def _unit(rotvec):
    a = np.linalg.norm(rotvec)
    return np.r_[np.cos(a / 2), np.sin(a / 2) * np.asarray(rotvec) / a] if a else np.array([1.0, 0, 0, 0])


def test_servo_follows_the_documented_law():
    from h2r_io import load_task

    from flashdex_h2r.mjwarp.sim import SERVO_GAINS, MultiSim, TaskModel

    torch.cuda.set_device(torch.device(DEVICE))
    task = load_task(TASK)
    servos = task.robot.semantics["pose_servos"]
    tm = TaskModel.load("t", str(task.scene_xml), DT)
    m = tm.mjm
    rng = np.random.default_rng(0)
    nworld, steps = 4, 60
    sim = MultiSim([tm], [nworld], DEVICE, 384, 1536, servos)
    ts = sim.sims[0]
    joints = ts.servo_joints
    qadr = [m.jnt_qposadr[tm.joint[n]] for n in joints]
    dadr = [m.jnt_dofadr[tm.joint[n]] for n in joints]
    gains = [[float(servos[n][g]) for g in SERVO_GAINS] for n in joints]
    # hands 1 m above the scene and 0.6 m apart (no contacts), random orientations, velocities and targets;
    # world 3 gets one 180-degree target (the tie rule)
    q0 = np.tile(m.qpos0, (nworld, 1))
    v0 = np.zeros((nworld, m.nv))
    target = np.zeros((nworld, len(joints), 7))
    for w in range(nworld):
        for k, (a, v) in enumerate(zip(qadr, dadr)):
            quat = _unit(rng.normal(size=3))
            q0[w, a:a + 3] = [0.0, 0.3 if "right" in joints[k] else -0.3, 1.0] + rng.normal(0, 0.02, 3)
            q0[w, a + 3:a + 7] = quat
            v0[w, v:v + 6] = rng.normal(0, 0.3, 6)
            turn = _unit(rng.normal(size=3)) if w < 3 else np.r_[0.0, 0.0, 0.0, -1.0]
            target[w, k] = np.r_[q0[w, a:a + 3] + rng.normal(0, 0.05, 3), _mul(quat, turn)]
    q0, v0 = q0.astype(np.float32).astype(float), v0.astype(np.float32).astype(float)
    ts.qpos.copy_(torch.as_tensor(q0))
    ts.qvel.copy_(torch.as_tensor(v0))
    ts.servo_target.copy_(torch.as_tensor(target))
    sim.capture()
    got = []
    for _ in range(steps):
        sim.step()
        got.append(np.c_[ts.qpos.cpu().numpy(), ts.qvel.cpu().numpy()])
    sim.check_overflow("servo test")
    got = np.stack(got, 1)

    d = mujoco.MjData(m)
    for w in range(nworld):
        d.qpos[:], d.qvel[:] = q0[w], v0[w]
        d.qfrc_applied[:] = 0
        mujoco.mj_forward(m, d)
        assert d.ncon == 0
        for t in range(steps):
            for k, (a, v) in enumerate(zip(qadr, dadr)):
                d.qfrc_applied[v:v + 6] = law(d.qpos[a:a + 7].copy(), d.qvel[v:v + 6].copy(), target[w, k], gains[k])
            mujoco.mj_step(m, d)
            for a, v in zip(qadr, dadr):
                np.testing.assert_allclose(got[w, t, a:a + 7], d.qpos[a:a + 7], atol=2e-4,
                                           err_msg=f"world {w} step {t}: wrist pose")
                np.testing.assert_allclose(got[w, t, m.nq + v:m.nq + v + 6], d.qvel[v:v + 6], atol=5e-3,
                                           err_msg=f"world {w} step {t}: wrist velocity")
    # the servo moves the wrists towards their targets
    for k, a in enumerate(qadr):
        before = np.linalg.norm(q0[:, a:a + 3] - target[:, k, :3], axis=1)
        after = np.linalg.norm(got[:, -1, a:a + 3] - target[:, k, :3], axis=1)
        assert (after < before).all()
