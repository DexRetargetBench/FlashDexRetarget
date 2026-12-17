"""The six wrist coordinates against the free wrist of the common robot (flashdex_h2r.wrist, robot.wrist_chain_spec).

The model tests need the robot package of a suite:

    FDR_H2R_ROBOT=<suite>/robots/vw_free_sharpa_wave-left-right python -m pytest tests/h2r/test_wrist.py -q
"""

from __future__ import annotations

import math
import os

import mujoco
import numpy as np
import pytest
import torch

from flashdex_h2r import wrist as W

ROBOT = os.environ.get("FDR_H2R_ROBOT")


def _random_rot(rng, n):
    q = rng.normal(size=(n, 4))
    return W.np_quat_to_matrix(q / np.linalg.norm(q, axis=1, keepdims=True))


def _random_base(rng):
    return _random_rot(rng, 1)[0]


def test_quaternion_round_trip():
    rng = np.random.default_rng(0)
    rot = _random_rot(rng, 500)
    q = W.np_matrix_to_quat(rot)
    assert (q[:, 0] >= 0).all()
    np.testing.assert_allclose(W.np_quat_to_matrix(q), rot, atol=1e-12)
    ref = np.zeros((500, 4))
    for i in range(500):
        mujoco.mju_mat2Quat(ref[i], rot[i].reshape(-1))
    ref *= np.sign(ref[:, :1])
    np.testing.assert_allclose(q, ref, atol=1e-12)


def test_pose_round_trip_takes_the_nearest_candidate():
    rng = np.random.default_rng(1)
    base, p0 = _random_base(rng), rng.normal(size=3)
    coords = np.hstack([rng.normal(size=(1000, 3)), rng.uniform(-6.0, 6.0, (1000, 3))])
    coords[:, 4] = rng.uniform(-1.4, 1.4, 1000)                  # away from |pitch| = pi/2
    pos, quat = W.np_coords_to_pose(coords, base, p0)
    anchor = coords + np.hstack([np.zeros((1000, 3)), rng.uniform(-0.5, 0.5, (1000, 3))])
    back = W.np_pose_to_coords(pos, quat, base, p0, anchor)
    np.testing.assert_allclose(back, coords, atol=1e-9)
    # the second solution, shifted by whole turns, gives the same pose and is found from a nearby anchor
    other = coords.copy()
    other[:, 3:] = coords[:, 3:] + [math.pi, 0.0, math.pi]
    other[:, 4] = math.pi - coords[:, 4]
    other[:, 3:] += 2 * math.pi * rng.integers(-1, 2, (1000, 3))
    pos2, quat2 = W.np_coords_to_pose(other, base, p0)
    np.testing.assert_allclose(pos2, pos, atol=1e-12)
    np.testing.assert_allclose(np.abs((quat2 * quat).sum(1)), 1.0, atol=1e-12)
    np.testing.assert_allclose(W.np_pose_to_coords(pos, quat, base, p0, other + 0.1), other, atol=1e-9)


def test_velocity_maps_are_inverse_and_match_finite_differences():
    rng = np.random.default_rng(2)
    base, p0 = _random_base(rng), np.zeros(3)
    coords = torch.as_tensor(np.hstack([rng.normal(size=(200, 3)), rng.uniform(-3, 3, (200, 3))]))
    coords[:, 4] = torch.as_tensor(rng.uniform(-1.3, 1.3, 200))
    rates = torch.as_tensor(rng.normal(size=(200, 6)))
    lin, ang = W.rates_to_velocity(rates, coords)
    torch.testing.assert_close(W.velocity_to_rates(lin, ang, coords), rates, atol=1e-10, rtol=0)
    h = 1e-6
    b = torch.as_tensor(base)
    r0 = b @ W.euler_matrix(coords[:, 3:])
    r1 = b @ W.euler_matrix(coords[:, 3:] + h * rates[:, 3:])
    skew = r0.transpose(-1, -2) @ (r1 - r0) / h                 # R^T dR = [omega_body]x
    omega = torch.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], -1)
    torch.testing.assert_close(omega, ang, atol=1e-5, rtol=0)
    torch.testing.assert_close(lin, rates[:, :3])


def test_unwrap_is_continuous_through_whole_turns():
    t = np.linspace(0.0, 1.0, 400)
    coords = np.stack([0.1 * t, 0 * t, 0 * t, 9.0 * t - 1.0, 0.6 * np.sin(6 * t), -8.0 * t + 0.5], 1)
    base = W.np_quat_to_matrix(np.array([0.9, 0.1, -0.3, 0.2]))
    p0 = np.array([0.0, 0.15, 0.0])
    pos, quat = W.np_coords_to_pose(coords, base, p0)
    out = W.np_unwrap(pos, quat, base, p0)
    turns = (out - coords) / (2 * math.pi)                      # the same trajectory up to whole turns
    np.testing.assert_allclose(turns, np.round(turns[:1]).repeat(len(t), 0), atol=1e-9)
    np.testing.assert_allclose(turns[:, :3], 0.0, atol=1e-12)
    assert np.all(np.abs(out[:, 3:].max(0) + out[:, 3:].min(0)) <= 2 * math.pi)  # range centred within a turn
    assert np.round(turns[0, 3]) == -1                          # roll in [-1, 8] -> [-1 - 2 pi, 8 - 2 pi]


def test_choose_base_keeps_the_reference_away_from_the_singularity():
    rng = np.random.default_rng(3)
    # hand z axes within 50 deg of a random direction: the best singular axis is at least 40 deg from all
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    tilt = np.deg2rad(rng.uniform(0, 50, 300))
    perp = np.cross(d, rng.normal(size=(300, 3)))
    perp /= np.linalg.norm(perp, axis=1, keepdims=True)
    z = np.cos(tilt)[:, None] * d + np.sin(tilt)[:, None] * perp
    rots = []
    for zz in z:
        x = np.cross(rng.normal(size=3), zz)
        x /= np.linalg.norm(x)
        rots.append(np.stack([x, np.cross(zz, x), zz], 1))
    rots = np.asarray(rots)
    base, marg = W.choose_base(rots)
    np.testing.assert_allclose(base @ base.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(base) > 0
    assert marg >= np.deg2rad(40.0)
    assert float(W.margin(torch.as_tensor(z), torch.as_tensor(base))) == pytest.approx(marg, abs=1e-9)
    cand = W.np_euler_candidates(rots, base)[:, 0]
    assert np.abs(cand[:, 1]).max() <= math.pi / 2 - marg + 1e-9
    roll = cand[:, 0]
    assert abs(math.atan2(np.sin(roll).mean(), np.cos(roll).mean())) < 1e-9


@pytest.mark.skipif(not ROBOT, reason="needs FDR_H2R_ROBOT")
def test_chain_model_matches_the_free_wrist():
    """The chain model and the common robot with the free wrist set to coords_to_pose put every body and site
    at the same place, and the chain's joint velocities map onto the free joint's qvel."""
    from h2r_io import load_robot

    from flashdex_h2r import robot as R

    robot = load_robot(ROBOT)
    R.install_naming(robot.semantics)
    free = R.robot_spec(robot.mjcf).compile()
    rng = np.random.default_rng(4)
    bases = {s: _random_base(rng) for s in R.SIDES}
    chain = R.wrist_chain_spec(R.robot_spec(robot.mjcf), bases).compile()
    names = [chain.joint(j).name for j in range(chain.njnt)]
    assert chain.nq == chain.nv == free.nq - 2 and chain.nbody == free.nbody and chain.nsite == free.nsite
    for s in R.SIDES:
        k = names.index(f"{s}_x_joint")
        assert names[k:k + 6] == list(W.joint_names(s))
    dc, df = mujoco.MjData(chain), mujoco.MjData(free)
    for _ in range(20):
        qc = np.zeros(chain.nq)
        vc = rng.normal(size=chain.nv)
        for j, n in enumerate(names):
            lo, hi = chain.jnt_range[j]
            qc[chain.jnt_qposadr[j]] = rng.uniform(max(lo, -2.0), min(hi, 2.0)) if chain.jnt_limited[j] else 0.0
        dc.qpos[:], dc.qvel[:] = qc, vc
        for j in range(free.njnt):
            n = free.joint(j).name
            a, v = free.jnt_qposadr[j], free.jnt_dofadr[j]
            if free.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                side = n.split("_")[0]
                ids = [names.index(w) for w in W.joint_names(side)]
                coords = qc[chain.jnt_qposadr[ids]]
                pos, quat = W.np_coords_to_pose(coords, bases[side], R.rest_position(free, side))
                df.qpos[a:a + 3], df.qpos[a + 3:a + 7] = pos, quat
                lin, ang = W.rates_to_velocity(torch.as_tensor(vc[chain.jnt_dofadr[ids]]), torch.as_tensor(coords))
                df.qvel[v:v + 3], df.qvel[v + 3:v + 6] = lin.numpy(), ang.numpy()
            else:
                k = names.index(n)
                df.qpos[a], df.qvel[v] = qc[chain.jnt_qposadr[k]], vc[chain.jnt_dofadr[k]]
        for m, d in ((chain, dc), (free, df)):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_comVel(m, d)
        np.testing.assert_allclose(dc.xpos, df.xpos, atol=1e-9)
        np.testing.assert_allclose(dc.xmat, df.xmat, atol=1e-9)
        np.testing.assert_allclose(dc.site_xpos, df.site_xpos, atol=1e-9)
        np.testing.assert_allclose(dc.cvel, df.cvel, atol=1e-8)
