"""The MuJoCo-Warp backend of the H2R adaptation against CPU MuJoCo, and the deployment client against training.

Needs a CUDA device and a packed group (flashdex_h2r.pack):

    FDR_H2R_GROUP=<group dir> [FDR_H2R_RUN=<training run>] [FDR_H2R_DEVICE=cuda:0] \
        python -m pytest tests/h2r -q

FDR_H2R_RUN (a run of flashdex_h2r.train on that group; FDR_H2R_CHECKPOINT selects one of its checkpoint
directories, by default the final one) enables the deployment test.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

GROUP = os.environ.get("FDR_H2R_GROUP")
RUN = os.environ.get("FDR_H2R_RUN")
CHECKPOINT = os.environ.get("FDR_H2R_CHECKPOINT")  # a checkpoint directory of RUN; default: its final one
DEVICE = os.environ.get("FDR_H2R_DEVICE", "cuda:0")

pytestmark = pytest.mark.skipif(not GROUP or not torch.cuda.is_available(), reason="needs FDR_H2R_GROUP and CUDA")


def _cfg(tmp: Path):
    from flashdex_h2r.train import compose

    cfg, _ = compose(Path(GROUP).resolve(), tmp, [f"device={DEVICE}"])
    return cfg


@pytest.fixture(scope="module")
def group():
    return json.loads((Path(GROUP) / "group.json").read_text())


@pytest.fixture(scope="module")
def scene(tmp_path_factory, group):
    """Two environments per task of the group, on MJWarp."""
    from flashdex_h2r.mjwarp.create import build_scene

    torch.cuda.set_device(torch.device(DEVICE))
    S = len(group["cases"])
    slots = torch.arange(S).repeat_interleave(2)
    cfg = _cfg(tmp_path_factory.mktemp("cfg"))
    scene, sim, _, packed = build_scene(cfg, Path(GROUP).resolve(), DEVICE, num_envs=len(slots), env_slots=slots)
    return scene, packed


def _cpu(tm, qpos, qvel):
    d = mujoco.MjData(tm.mjm)
    d.qpos[:], d.qvel[:] = qpos, qvel
    mujoco.mj_kinematics(tm.mjm, d)
    mujoco.mj_comPos(tm.mjm, d)
    mujoco.mj_comVel(tm.mjm, d)
    return d


def _body_velocity(m, d, b):
    """(linear, angular) world-frame velocity at the body origin."""
    res = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, b, res, 0)
    return res[3:], res[:3]


def _random_state(m, rng):
    q, v = m.qpos0.copy(), rng.normal(0, 0.5, m.nv)
    for j in range(m.njnt):
        a = m.jnt_qposadr[j]
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            q[a:a + 3] += rng.normal(0, 0.05, 3)
            quat = rng.normal(size=4)
            q[a + 3:a + 7] = quat / np.linalg.norm(quat)
        elif int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (-0.5, 0.5))
            q[a] = rng.uniform(lo, hi)
    return q, v


def test_robot_and_object_kinematics_follow_cpu_mujoco(scene):
    scene, _ = scene
    multi, robot = scene.multi, scene.robot
    rng = np.random.default_rng(0)
    states = []
    for s in multi.sims:
        rows = [_random_state(s.tm.mjm, rng) for _ in range(s.nworld)]
        s.qpos.copy_(torch.as_tensor(np.stack([r[0] for r in rows]), dtype=torch.float32))
        s.qvel.copy_(torch.as_tensor(np.stack([r[1] for r in rows]), dtype=torch.float32))
        states.append(rows)
    multi.kinematics_stale = True
    scene._clock.bump()
    pos, quat = robot.data.body_link_pos_w.cpu().numpy(), robot.data.body_link_quat_w.cpu().numpy()
    lin, ang = robot.data.body_link_lin_vel_w.cpu().numpy(), robot.data.body_link_ang_vel_w.cpu().numpy()
    site_pos, site_lin = robot.data.site_pos_w.cpu().numpy(), robot.data.site_lin_vel_w.cpu().numpy()
    bodies = {side: [x.cpu().numpy() for x in scene.object_bodies[side].state()] for side in ("right", "left")}
    site_parent, site_lpos = robot._site_parent.cpu().numpy(), robot._site_lpos.cpu().numpy()
    row = 0
    for k, s in enumerate(multi.sims):
        m = s.tm.mjm
        for qpos, qvel in states[k]:
            d = _cpu(s.tm, qpos, qvel)
            for i, name in enumerate(robot.body_names):
                b = s.tm.body.get(name, -1)
                if b < 0:
                    continue  # parked placeholder
                v, w = _body_velocity(m, d, b)
                np.testing.assert_allclose(pos[row, i], d.xpos[b], atol=2e-5)
                assert abs(abs(np.dot(quat[row, i], d.xquat[b])) - 1) < 1e-5
                np.testing.assert_allclose(lin[row, i], v, atol=2e-4, rtol=1e-4)
                np.testing.assert_allclose(ang[row, i], w, atol=2e-4, rtol=1e-4)
            for j in range(len(site_parent)):
                b = s.tm.body.get(robot.body_names[site_parent[j]], -1)
                if b < 0:
                    continue  # on the parked placeholder hand
                R = d.xmat[b].reshape(3, 3)
                r = R @ site_lpos[j]
                v, w = _body_velocity(m, d, b)
                np.testing.assert_allclose(site_pos[row, j], d.xpos[b] + r, atol=2e-5)
                np.testing.assert_allclose(site_lin[row, j], v + np.cross(w, r), atol=3e-4, rtol=1e-4)
            for side, (p, q, v, w) in bodies.items():
                bs = scene.object_bodies[side]
                for i, b in enumerate(bs._bid[k].tolist()):
                    lv, av = _body_velocity(m, d, b)
                    np.testing.assert_allclose(p[row, i], d.xpos[b], atol=2e-5)
                    np.testing.assert_allclose(v[row, i], lv, atol=2e-4, rtol=1e-4)
                    np.testing.assert_allclose(w[row, i], av, atol=2e-4, rtol=1e-4)
            row += 1


def _contact_state(scene, packed, group):
    """Per task prefer the most contacts among frames with matching CPU and MJWarp pairs (robot and every
    object joint written from the clip), applied to every world of that task."""
    multi, robot = scene.multi, scene.robot
    best = []
    for k, s in enumerate(multi.sims):
        with np.load(Path(GROUP) / "clips" / f"{group['cases'][k]['key']}.npz") as z:
            q = torch.as_tensor(z["qpos"], device=multi.device, dtype=torch.float32)
        assert q.shape[1] == robot.num_joints
        counts = []
        for f in range(0, len(q), 5):
            _write_frame(scene, k, q[f], f)
            s.forward_full()
            torch.cuda.synchronize()
            counts.append((int(s.nacon.item()), f))
        # The two collision pipelines may yield different manifolds. Select the most
        # populated comparable frame for the CPU force check, leaving the independent
        # device aggregation check active even if this clip has no comparable frame.
        frame = max(counts)[1]
        m = s.tm.mjm
        d = mujoco.MjData(m)
        for _, candidate in sorted(counts, reverse=True):
            _write_frame(scene, k, q[candidate], candidate)
            s.forward_full()
            d.qpos[:], d.qvel[:], d.ctrl[:] = (v[0].cpu().numpy() for v in (s.qpos, s.qvel, s.ctrl))
            mujoco.mj_forward(m, d)
            n = int(s.nacon.item())
            pairs = s.contact_geom[:n][s.contact_world[:n] == 0].cpu().tolist()
            if pairs and sorted(map(tuple, pairs)) == sorted((c.geom1, c.geom2) for c in d.contact):
                frame = candidate
                break
        best.append(frame)
        _write_frame(scene, k, q[best[-1]], best[-1])
        s.forward_full()
    torch.cuda.synchronize()
    return best


def _write_frame(scene, k, robot_q, frame):
    multi, robot = scene.multi, scene.robot
    s = multi.sims[k]
    start = multi.starts[k]
    rows = torch.arange(start, start + s.nworld, device=multi.device)
    robot.write_joint_state_to_sim(robot_q.expand(s.nworld, -1), torch.zeros(s.nworld, robot_q.shape[0],
                                                                          device=multi.device), env_ids=rows)
    scene.write_object_reference(rows, torch.full((s.nworld,), frame, device=multi.device), zero_vel=True)


def test_link_contact_forces_follow_cpu_mujoco(scene, group):
    """Per-link net force (every contact of every geom of the link, + on body2, - on body1) after a full
    MJWarp forward: equal to the same sum over MJWarp's own contacts computed here, and to the sum over CPU
    mj_contactForce wherever both engines find the same contact pairs (mesh collision can differ between
    them in deep object-object overlaps, which then changes the whole solve)."""
    scene, packed = scene
    multi, links = scene.multi, scene.contacts
    frames = _contact_state(scene, packed, group)
    multi.steps += 1  # invalidate the cached forces
    force = links.force().cpu().numpy()
    multi.contact_forces()
    row, compared = 0, 0
    for k, s in enumerate(multi.sims):
        m = s.tm.mjm
        bl = links.body_link[k]
        n = int(s.nacon.item())
        geom, world = s.contact_geom[:n].cpu().numpy(), s.contact_world[:n].cpu().numpy()
        f2 = s.contact_force[:n, :3].double().cpu().numpy()

        def aggregate(pairs):
            out = np.zeros((2 * links.L, 3))
            for g1, g2, fw in pairs:
                l1, l2 = bl[m.geom_bodyid[g1]], bl[m.geom_bodyid[g2]]
                if l2 >= 0:
                    out[l2] += fw
                if l1 >= 0:
                    out[l1] -= fw
            return out

        for w in range(s.nworld):
            own = aggregate((geom[c, 0], geom[c, 1], f2[c]) for c in np.flatnonzero(world == w))
            np.testing.assert_allclose(force[row + w], own, atol=1e-4, rtol=1e-5)
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:], d.ctrl[:] = (x[0].double().cpu().numpy() for x in (s.qpos, s.qvel, s.ctrl))
        mujoco.mj_forward(m, d)
        cpu = []
        for c in range(d.ncon):
            f6 = np.zeros(6)
            mujoco.mj_contactForce(m, d, c, f6)
            cpu.append((d.contact[c].geom1, d.contact[c].geom2, d.contact[c].frame.reshape(3, 3).T @ f6[:3]))
        same = sorted((a, b) for a, b, _ in cpu) == sorted(map(tuple, geom[world == 0].tolist()))
        expect = aggregate(cpu)
        scale = max(1.0, float(np.abs(expect).max()))
        err = np.abs(force[row] - expect).max()
        print(f"[contact] task {k} frame {frames[k]}: {d.ncon} CPU / {int((world == 0).sum())} MJWarp contacts, "
              f"same pairs {same}, max |F| {scale:.2f} N, max difference {err:.4f} N")
        if same:
            assert err < 0.02 * scale + 0.05
            compared += int(np.abs(expect).max() > 0.1)
        row += s.nworld
    assert compared, "no contacting state with the same contact pairs in both engines"


def test_reset_writes_every_object_joint_at_its_reference(scene, group):
    scene, packed = scene
    multi = scene.multi
    for k, s in enumerate(multi.sims):
        qadr, dadr, q, v = scene._obj_ref[k]
        f = q.shape[0] // 2
        rows = torch.arange(multi.starts[k], multi.starts[k] + s.nworld, device=multi.device)
        scene.write_object_reference(rows, torch.full((s.nworld,), f, device=multi.device), zero_vel=False)
        torch.testing.assert_close(s.qpos[:, qadr], q[f].expand(s.nworld, -1))
        torch.testing.assert_close(s.qvel[:, dadr], v[f].expand(s.nworld, -1))


def test_wrist_coordinates_read_and_write_the_free_wrist(scene):
    """Wrist coordinates written as a joint state put each free wrist at coords_to_pose (velocities through
    rates_to_velocity) and its servo target there; read back they return; targets reach the servo as poses."""
    from flashdex_h2r import wrist as W

    scene, _ = scene
    robot, multi = scene.robot, scene.multi
    B, J = scene.num_envs, robot.num_joints
    gen = torch.Generator(device=robot.device).manual_seed(0)
    lo, hi = robot._limits[..., 0], robot._limits[..., 1]
    q = robot._default_q.clone()
    v = torch.zeros(B, J, device=robot.device)
    wc = robot._wrist_cols.reshape(-1)
    q[:, wc] = torch.rand(B, wc.numel(), device=robot.device, generator=gen) * 2 - 1
    q[:, robot._wrist_cols[:, 4]] *= 1.2                                  # |pitch| < 1.2 rad
    q[:, robot._wrist_cols[:, 3:]] *= 3.0
    fc = robot._finger_cols
    q[:, fc] = lo[:, fc] + (hi[:, fc] - lo[:, fc]) * torch.rand(B, fc.numel(), device=robot.device, generator=gen)
    v[:] = torch.randn(B, J, device=robot.device, generator=gen) * 0.5
    robot._park_q[:] = 0.0  # no parked override in this check: every joint is written as given
    for k in range(len(robot._park)):
        robot._park[k][:] = False
    robot._has_park = [False] * len(robot._park)
    robot.write_joint_state_to_sim(q, v)
    pos, quat = W.coords_to_pose(q[:, robot._wrist_cols], robot._base, robot._rest)
    lin, ang = W.rates_to_velocity(v[:, robot._wrist_cols], q[:, robot._wrist_cols])
    fq, fv = robot._free_state()
    torch.testing.assert_close(fq[..., :3], pos, atol=1e-5, rtol=0)
    torch.testing.assert_close((fq[..., 3:] * quat).sum(-1).abs(), torch.ones(B, 2, device=robot.device), atol=1e-5, rtol=0)
    torch.testing.assert_close(fv, torch.cat([lin, ang], -1), atol=1e-5, rtol=0)
    rq, rv = robot.data.joint_pos, robot.data.joint_vel
    torch.testing.assert_close(rq, q, atol=2e-5, rtol=0)
    torch.testing.assert_close(rv, v, atol=2e-3, rtol=1e-4)
    target = q + 0.1 * torch.randn(B, J, device=robot.device, generator=gen)
    robot.set_joint_position_target(target)
    robot.write_targets()
    tpos, tquat = W.coords_to_pose(target[:, robot._wrist_cols], robot._base, robot._rest)
    for k, s in enumerate(multi.sims):
        rows = slice(multi.starts[k], multi.starts[k] + s.nworld)
        st = s.servo_target[:, robot._servo[k]]
        torch.testing.assert_close(st[..., :3], tpos[rows], atol=1e-5, rtol=0)
        torch.testing.assert_close((st[..., 3:] * tquat[rows]).sum(-1).abs(), torch.ones(s.nworld, 2, device=robot.device),
                                   atol=1e-5, rtol=0)
        torch.testing.assert_close(s.ctrl[:, robot._fa[k]], target[rows][:, fc])


def test_unused_hand_is_held_at_the_parked_pose(tmp_path_factory, group):
    """A single-hand task's other hand: its reference is the parked pose (MANO reference its forward
    kinematics), its targets are forced there whatever the policy sends."""
    from flashdex_h2r.mjwarp.create import build_scene

    single = [k for k, c in enumerate(group["cases"]) if len(c["hand_sides"]) == 1]
    if not single:
        pytest.skip("no single-hand task in this group")
    torch.cuda.set_device(torch.device(DEVICE))
    slots = torch.tensor(single).repeat_interleave(2)
    cfg = _cfg(tmp_path_factory.mktemp("cfg_parked"))
    scene, _, _, packed = build_scene(cfg, Path(GROUP).resolve(), DEVICE, num_envs=len(slots), env_slots=slots)
    robot, multi = scene.robot, scene.multi
    for i, k in enumerate(single):
        case = group["cases"][k]
        active, = case["hand_sides"]
        side = "right" if active == "left" else "left"
        rows = slice(multi.starts[i], multi.starts[i] + multi.sims[i].nworld)
        park = robot._park[i]
        assert [n for n, p in zip(robot.joint_names, park.tolist()) if p] == [
            n for n in robot.joint_names if n.startswith(f"{side}_")]
        start = int(packed["length_starts"][k])
        end = start + int(packed["motion_num_frames"][k])
        ref = packed["joint_pos"][start:end]
        torch.testing.assert_close(ref[:, park.cpu()], robot._park_q[park].cpu().expand(end - start, -1))
        n = multi.sims[i].nworld
        robot.write_joint_state_to_sim(ref[:1].to(robot.device).expand(n, -1), torch.zeros(n, robot.num_joints,
                                       device=robot.device), env_ids=torch.arange(rows.start, rows.stop, device=robot.device))
        palm = robot.site_names.index(f"{side}_palm")
        wrist_ref = packed[f"mano_{side}_wrist_pos"][start]
        torch.testing.assert_close(robot.data.site_pos_w[rows.start, palm].cpu(), wrist_ref, atol=1e-5, rtol=0)
        assert case["bodies"][side] == case["bodies"][active]
        robot.set_joint_position_target(torch.randn(scene.num_envs, robot.num_joints, device=robot.device))
        torch.testing.assert_close(robot.data.joint_pos_target[rows][:, park], robot._park_q[park].expand(n, -1))


# ── deployment ───────────────────────────────────────────────────────────────────────────────────


def _frames_from_training(multi, k, rows, hello, step, body_names, last):
    """The benchmark's frame for each world of task k: joints by name, object roots and joints, the
    requested bodies (pose and world velocity at the origin) and the last solve's contact records."""
    s = multi.sims[k]
    m = s.tm.mjm
    multi.refresh()
    qpos, qvel = s.qpos.double().cpu().numpy(), s.qvel.double().cpu().numpy()
    xpos, xquat = s.xpos.double().cpu().numpy(), s.xquat.double().cpu().numpy()
    cvel, com = s.cvel.double().cpu().numpy(), s.subtree_com.double().cpu().numpy()
    width = lambda n: 7 if m.jnt_type[s.tm.joint[n]] == mujoco.mjtJoint.mjJNT_FREE else 1  # noqa: E731
    jq = [m.jnt_qposadr[s.tm.joint[n]] + i for n in hello["joint_names"] for i in range(width(n))]
    jv = [m.jnt_dofadr[s.tm.joint[n]] + i for n in hello["joint_names"] for i in range(6 if width(n) == 7 else 1)]
    oj = [s.tm.joint[n] for n in hello["object"]["joints"].values()]
    records = [[] for _ in range(s.nworld)]
    if step > 0:
        multi.contact_forces()
        n = int(s.nacon.item())
        geom = s.contact_geom[:n].cpu().numpy()
        world = s.contact_world[:n].cpu().numpy()
        force = s.contact_force[:n, :3].double().cpu().numpy()
        name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])  # noqa: E731
        for c in range(n):
            records[world[c]].append({"body1": name(geom[c, 0]), "body2": name(geom[c, 1]),
                                      "force_on_body2_world": force[c].tolist()})
    episodes = []
    for w in range(s.nworld):
        bodies = {}
        for b in body_names:
            i = s.tm.body[b]
            ang = cvel[w, i, :3]
            lin = cvel[w, i, 3:] + np.cross(ang, xpos[w, i] - com[w, m.body_rootid[i]])
            bodies[b] = [*xpos[w, i], *xquat[w, i], *lin, *ang]
        episodes.append({"episode_id": hello["episodes"][w]["episode_id"], "done": False,
                         "tick": step * last["ticks"], "robot_q": qpos[w, jq].tolist(), "robot_dq": qvel[w, jv].tolist(),
                         "object_q": [float(qpos[w, m.jnt_qposadr[j]]) for j in oj],
                         "object_dq": [float(qvel[w, m.jnt_dofadr[j]]) for j in oj], "bodies": bodies,
                         "contacts": {"solve_tick": None if step == 0 else step * last["ticks"],
                                      "records": records[w]}})
    return {"type": "frames", "done": False, "episodes": episodes}


def _term_differences(manager, a, b):
    out = {}
    for group, terms in manager.active_terms.items():
        if group not in a or not isinstance(a[group], torch.Tensor):
            continue
        start = 0
        for term, dims in zip(terms, manager.group_obs_term_dim[group]):
            n = int(np.prod(dims))
            d = float((a[group][:, start:start + n] - b[group][:, start:start + n]).abs().max())
            if d > 1e-4:
                out[f"{group}/{term}"] = round(d, 5)
            start += n
    return out


def _hello(case, task, joint_names, B):
    from flashdex_h2r import robot as R

    return {"type": "hello", "protocol": "h2r-evaluation-v2", "task_id": case["task_id"], "demo_id": case["demo_id"],
            "robot_id": case["robot_id"], "robot_name": R.ROBOT_NAME, "dt_s": 1 / 240, "end_tick": 240,
            "joint_names": joint_names, "joint_units": task.robot.semantics["joint_units"],
            "object": task.object_binding,
            "observation": {"contacts": True, "contact_coverage": "robot-all-v1"},
            "episodes": [{"episode_id": f"seed-{i}", "seed": i} for i in range(B)]}


@pytest.mark.skipif(not RUN, reason="needs FDR_H2R_RUN")
@pytest.mark.parametrize("device, compile", [("cpu", True), ("cpu", False), (DEVICE, False)])
def test_the_step_graph_equals_the_managers(group, device, compile):
    """The traced step against the same managers run directly, on states, contact forces, reference frames and
    controller states it was not traced on; a non-finite observation takes the direct path."""
    from flashdex_h2r.controller import Controller
    from h2r_io import load_task
    from h2r_io.method_rollout import state_names

    case = group["cases"][0]
    task = load_task(case["task_path"])
    ctrl = Controller(Path(RUN), checkpoint=CHECKPOINT, device=device, compile=compile)
    ctrl.start_request(_hello(case, task, state_names(task)["joint_names"], 2))
    graph, cmd = ctrl.graph, ctrl.cmd
    frame, slots, gen = graph.sim.sims[0], len(graph.FRAME) + 1, torch.Generator().manual_seed(0)
    noise = lambda x, scale: x + scale * torch.randn(x.shape, generator=gen).to(x)  # noqa: E731
    last = int(cmd.motion_num_frames[0]) - 1
    with torch.no_grad():
        for step in (0, 1, last // 2, last - 1, last):
            frame.qpos, frame.qvel = noise(frame.qpos, 0.01), noise(frame.qvel, 0.5)
            graph.sim.kinematics_stale = True
            x = list(graph._inputs())
            x[slots - 1] = noise(x[slots - 1], 3.0)
            for i, (_, name) in enumerate(graph.slots):
                x[slots + i] = torch.full_like(x[slots + i], step) if name == "motion_steps" else \
                    x[slots + i] if name == "_lpf_pending" and step == 0 else \
                    torch.zeros_like(x[slots + i]) if name == "_lpf_pending" else noise(x[slots + i], 0.05)
            state = [getattr(o, k) for o, k in graph.slots]
            direct = [v.clone() for v in graph._forward(*x)]
            graph._restore(state)
            for a, b in zip(graph.graph(*x), direct, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=2e-3 if device != "cpu" else 2e-5)
        graph.links._force = graph.links._force.clone()
        graph.links._force[0, 0, 0] = float("nan")
        graph.links.reset_since_step.zero_()
        obs, action, fingers, poses = graph.step()
        assert all(torch.isfinite(v).all() for v in (*obs.values(), action)) and np.isfinite(fingers).all()


@pytest.mark.skipif(not RUN, reason="needs FDR_H2R_RUN")
@pytest.mark.parametrize("slot", [0, 1, 2])
def test_deployment_reproduces_the_training_policy_step_by_step(group, slot, tmp_path):
    """The training env (MJWarp, native evaluation settings) and the deployment client fed with that env's
    states as benchmark frames issue the same joint targets over 24 control steps."""
    from agents import build_agent
    from envs.vec_env import FlatObsVecEnv
    from flashdex_h2r import robot as R
    from flashdex_h2r.controller import Controller
    from h2r_io import load_task
    from h2r_io.method_rollout import state_names
    from flashdex_h2r.mjwarp.create import build_managers, build_scene
    from omegaconf import OmegaConf, open_dict
    from simulator.isaacsim.env import IsaacEnvCfg, IsaacManagerBasedRlEnv

    if slot >= len(group["cases"]):
        pytest.skip("slot not in group")
    torch.cuda.set_device(torch.device(DEVICE))
    case = group["cases"][slot]
    task = load_task(case["task_path"])
    B = 2
    joint_names = state_names(task)["joint_names"]
    hello = _hello(case, task, joint_names, B)
    ctrl = Controller(Path(RUN), checkpoint=CHECKPOINT, device=DEVICE)
    start = ctrl.start_request(hello)
    body_names = start["requirements"]["bodies"]

    # the reference: the training stack on MJWarp, native evaluation settings
    cfg = OmegaConf.load(Path(RUN) / "resolved_config.yaml")
    with open_dict(cfg):
        cfg.num_envs = B
        cfg.scene.num_envs = B
        cfg.runner.agent.buffer_max_length = 1024
        cfg.runner.agent.buffer_min_length = 1
        cfg.runner.agent.buffer_device_type = "cuda"
        cfg.runner.agent.use_compile = False
        # The benchmark episode runs to its end; the native early terminations would reset the reference env
        # (and its targets) mid-comparison, so the reference keeps only the time limit.
        for name in [n for n in cfg.terminations if n not in ("_target_", "time_out")]:
            del cfg.terminations[name]
    scene, sim, _, _ = build_scene(cfg, Path(ctrl.group), DEVICE, num_envs=B, env_slots=torch.full((B,), slot))
    env = IsaacManagerBasedRlEnv(IsaacEnvCfg(decimation=int(cfg.decimation), physics_dt=float(cfg.sim.dt),
                                             episode_length_s=1.0e9, seed=None, num_envs=B, **build_managers(cfg)),
                                 scene, sim, device=DEVICE)
    cmd = env.command_manager.get_term(cfg.commands.name)
    ev = cfg.eval
    cmd.set_eval_mode(sampling_mode=ev.command.sampling_mode, noise_to_initial_level=float(ev.command.noise_to_initial_level),
                      start_frame=int(ev.command.start_frame))
    cmd._xfrc_curr_ctrl = None
    cmd.cfg.object.pin_objects = False
    cmd.motion_ids[:] = slot
    flat = FlatObsVecEnv.from_env(env, share_obs=bool(cfg.share_actor_critic_obs),
                                  reward_heads=OmegaConf.to_container(cfg.runner.agent.reward_heads, resolve=True))
    _, info = flat.reset()
    agent = build_agent(cfg.runner.agent, flat, info, ev.command_name)
    agent.load(str(ctrl.checkpoint))
    enc = sorted(k for k in env.observation_manager.active_terms if k not in ("actor", "critic"))
    obs, _ = env.reset()
    cmd.motion_ids[:] = slot
    last = {"ticks": ctrl.ticks}

    def flat(targets):
        """Targets by name -> one vector; a wrist pose's quaternion with w >= 0."""
        out = []
        for n in joint_names:
            x = np.atleast_1d(np.asarray(targets[n], np.float64))
            if len(x) == 7 and x[3] < 0:
                x = np.r_[x[:3], -x[3:]]
            out.append(x)
        return np.concatenate(out)

    def training_targets():
        robot = scene.robot
        t = robot.data.joint_pos_target
        pos, quat = robot.wrist_pose(t[:, robot._wrist_cols])
        out = []
        for r in range(B):
            row = {n: float(t[r, robot.joint_names.index(n)]) for n in joint_names if n in robot.joint_names}
            row.update({f"{side}_wrist_joint": torch.cat([pos[r, i], quat[r, i]]).double().cpu().numpy()
                        for i, side in enumerate(("left", "right"))})
            out.append(flat(row))
        return np.stack(out)

    worst = 0.0
    with torch.no_grad():
        for step in range(24):
            frames = _frames_from_training(scene.multi, 0, None, hello, step, body_names, last)
            x_obs = {k: v.clone() for k, v in obs.items()}
            x = torch.cat([obs["actor"]] + [obs[k] for k in enc], -1) if enc else obs["actor"]
            action = torch.as_tensor(np.asarray(agent.act(x, deterministic=True)), device=DEVICE)
            obs, _, term, _, _ = env.step(action)  # the targets of this control step stay set after it
            expect = training_targets()
            reply = ctrl.step(frames)
            got = np.stack([flat(reply["commands"][e["episode_id"]]["joint_targets"]) for e in frames["episodes"]])
            worst = max(worst, float(np.abs(got - expect).max()))
            if np.abs(got - expect).max() >= 2e-3:
                pytest.fail(f"step {step}: {np.abs(got - expect).max():.2e} rad; observation differences: "
                            f"{_term_differences(env.observation_manager, x_obs, ctrl.last_obs)}; action difference "
                            f"{float((action - ctrl.last_action).abs().max()):.2e}; "
                            f"input difference {float((x - torch.cat([ctrl.last_obs['actor']] + [ctrl.last_obs[k] for k in enc], -1)).abs().max()):.2e}")
            assert not bool(env.reset_buf.any()), "the reference env reset within the compared window"
    print(f"[deploy] slot {slot}: max target difference {worst:.2e} rad over 24 steps")


def test_success_archive_records_the_targets_each_step_ran_with(tmp_path):
    """H2RRolloutRecord: per evaluated step the joint targets the physics was stepped with, and the reset
    joint state. Rerunning the recorded actions from the same reset reproduces those targets."""
    from agents import build_agent
    from envs.vec_env import FlatObsVecEnv
    from evaluation.evaluate import _rollout
    from flashdex_h2r.mjwarp.create import create_envs_h2r
    from flashdex_h2r.mjwarp.terms import H2RRolloutRecord
    from hydra.utils import instantiate
    from omegaconf import OmegaConf, open_dict

    torch.cuda.set_device(torch.device(DEVICE))
    cfg = _cfg(tmp_path)
    S = len(json.loads((Path(GROUP) / "group.json").read_text())["cases"])
    with open_dict(cfg):
        cfg.num_envs = cfg.scene.num_envs = 2 * S
        cfg.num_train_envs = 2 * S
        cfg.eval.num_per_motion = 1
        cfg.runner.agent.buffer_max_length = 1024
        cfg.runner.agent.buffer_min_length = 1
        cfg.runner.agent.buffer_device_type = "cuda"
        cfg.runner.agent.use_compile = False
    train_env, eval_env = create_envs_h2r(cfg, Path(GROUP).resolve(), DEVICE)
    raw = eval_env.unwrapped
    flat = FlatObsVecEnv.from_env(raw, share_obs=bool(cfg.share_actor_critic_obs),
                                  reward_heads=OmegaConf.to_container(cfg.runner.agent.reward_heads, resolve=True))
    _, info = flat.reset()
    agent = build_agent(cfg.runner.agent, flat, info, cfg.eval.command_name)  # untrained: any actions do
    callbacks = [instantiate(cb) for cb in cfg.eval.callbacks]
    record = next(cb for cb in callbacks if isinstance(cb, H2RRolloutRecord))
    states = _rollout(agent, eval_env, callbacks, DEVICE)  # one sweep over every clip (the longest sets the time)
    arrays = record.rollout_arrays(states[id(record)], 0)
    J = raw.scene.robot.num_joints
    assert arrays["joint_pos_target"].shape == (arrays["joint_pos"].shape[0], J)
    assert arrays["initial_joint_pos"].shape == (J,)
    assert list(arrays["joint_names"]) == raw.scene.robot.joint_names
    # Rerun batch 0 with the recorded actions: the same reset and the same per-step targets.
    setup = next(cb for cb in callbacks if hasattr(cb, "set_batch"))
    setup.set_batch(0, raw.eval_k, raw.eval_num_motions)
    setup.on_eval_setup(raw)
    eval_env.reset()
    row = int(torch.nonzero(setup.active_mask)[0])
    np.testing.assert_allclose(raw.scene.robot.data.joint_pos[row].cpu().numpy(), arrays["initial_joint_pos"],
                               atol=1e-6)
    actions = torch.as_tensor(arrays["actions"], device=DEVICE)
    for k in range(12):
        full = torch.zeros(raw.num_envs, actions.shape[1], device=DEVICE)
        full[row] = actions[k]
        with torch.no_grad():
            eval_env.step(full)
        np.testing.assert_allclose(raw.scene.robot.data.joint_pos_target[row].cpu().numpy(),
                                   arrays["joint_pos_target"][k], atol=1e-5)
    if hasattr(eval_env, "exit_eval"):
        eval_env.exit_eval()
