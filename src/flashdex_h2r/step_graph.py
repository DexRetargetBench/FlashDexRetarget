"""One control step of the deployed policy (observations, action, decoding) as a traced graph.

The managers build the observation from about a thousand small tensor operations. At deployment batch sizes
their Python dispatch, not the arithmetic, is the cost of a step. Every step runs the same operations on
tensors of the same shapes, so StepGraph records them once and replays them without Python: compiled by
TorchInductor on the CPU, interpreted by TorchScript on a GPU or without compile. The recorded function is
the managers' own code; run directly it is the reference the graph is checked against.

Compiling needs a C++ compiler and takes about a minute for new tensor shapes. PyTorch keeps the result in
TORCHINDUCTOR_CACHE_DIR (default /tmp/torchinductor_<user>), and later starts reuse it.
"""

from __future__ import annotations

import warnings

import torch
from torch.fx.experimental.proxy_tensor import make_fx

WARMUP = 4  # the first call compiles; the TorchScript executor profiles a few before it optimizes the graph


class StepGraph:
    """step() -> (observation groups, action, finger targets (B, F), wrist target poses (B, 2, 7)), from the state
    the last frame wrote. Everything a step reads that changes between steps is an input of the graph (FRAME, the
    contact forces and the slots); everything it changes is an output."""

    FRAME = ("qpos", "qvel", "xpos", "xquat", "cvel", "subtree_com")

    def __init__(self, env, command, agent, finger_cols: list[int], compile: bool = True) -> None:
        self.env, self.agent = env, agent
        self.robot, self.sim, self.links = env.scene.robot, env.scene.multi, env.scene.contacts
        self.finger_cols = torch.as_tensor(finger_cols, device=env.device)
        # The policy's inputs: the critic group repeats the actor's and only training reads it.
        self.groups = ["actor", *sorted(k for k in env.observation_manager.active_terms if k not in ("actor", "critic"))]
        manager = env.action_manager
        self.slots = [(command, "motion_steps"), (self.robot, "_target"),
                      *((manager, k) for k in ("_action", "_prev_action", "_prev_prev_action"))]
        for term in manager._terms.values():
            self.slots += [(term, k) for k in ("_raw_actions", "_lpf_state", "_lpf_pending") if hasattr(term, k)]
        self._check_state()
        agent._alg.actor.requires_grad_(False)  # deployment only: a trace cannot hold parameters that need gradients
        if str(env.device).startswith("cuda"):
            torch._C._jit_set_texpr_fuser_enabled(False)  # compiling the fused kernels of this graph takes minutes
        self.compile = compile and str(env.device) == "cpu"
        self.graph = self._trace()

    def _check_state(self) -> None:
        """Refuse terms that carry state the graph does not pass from step to step."""
        manager = self.env.observation_manager
        carried = [f"{g}/{name}" for g in self.groups for name in manager.active_terms[g] if "history" in name
                   or name in manager._group_obs_term_history_buffer.get(g, {})
                   or name in manager._group_obs_term_delay_buffer.get(g, {})]
        carried += [name for name, term in self.env.action_manager._terms.items() if hasattr(term, "fabric_joint_vel")]
        if carried:
            raise NotImplementedError(f"terms with history, delay or fabric state: {carried}")

    def _inputs(self) -> tuple[torch.Tensor, ...]:
        self.sim.refresh()
        frame = self.sim.sims[0]
        return (*(getattr(frame, k) for k in self.FRAME), self.links.force(), *(getattr(o, k) for o, k in self.slots))

    def _forward(self, *x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        env, frame, n = self.env, self.sim.sims[0], len(self.FRAME)
        held = [getattr(frame, k) for k in self.FRAME]
        links, force, was_reset = self.links, self.links._force, self.links.reset_since_step
        try:
            for k, v in zip(self.FRAME, x):
                setattr(frame, k, v)
            links._force, links.reset_since_step = x[n], torch.zeros_like(was_reset)  # force() applied the mask
            for (o, k), v in zip(self.slots, x[n + 1:]):
                setattr(o, k, v.clone())  # the managers write these in place
            env.scene._clock.bump()
            obs = [env.observation_manager.compute_group(g, update_history=True) for g in self.groups]
            flat = torch.cat(obs, dim=-1)
            action = self.agent.act_inference(flat)
            env.action_manager.process_action(action)
            env.action_manager.apply_action()
            target = self.robot.data.joint_pos_target
            pos, quat = self.robot.wrist_pose(target[:, self.robot._wrist_cols])
            out = torch.cat([target[:, self.finger_cols], torch.cat([pos, quat], -1).flatten(1)], -1)
            return (torch.isfinite(flat).all(), out, action, *obs, *(getattr(o, k) for o, k in self.slots))
        finally:
            for k, v in zip(self.FRAME, held):
                setattr(frame, k, v)
            links._force, links.reset_since_step = force, was_reset
            env.scene._clock.bump()

    def _recorded(self, *x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """_forward without its branches on tensor values: the non-finite check (step() does it) and the memo."""
        groups = [self.env.observation_manager.cfg[g] for g in self.groups]
        policies = [g.nan_policy for g in groups]
        try:
            self.robot.memoize_wrist = False
            for g in groups:
                g.nan_policy = "disabled"
            return self._forward(*x)
        finally:
            self.robot.memoize_wrist = True
            for g, policy in zip(groups, policies):
                g.nan_policy = policy

    def _restore(self, values) -> None:
        for (o, k), v in zip(self.slots, values):
            setattr(o, k, v)

    @torch.no_grad()
    def _trace(self):
        """Record the graph on the current state and warm it up; the state is left as it was."""
        x = tuple(v.clone() for v in self._inputs())
        state = x[len(self.FRAME) + 1:]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", torch.jit.TracerWarning)
                if self.compile:
                    graph = torch.compile(make_fx(self._recorded)(*x), fullgraph=True)
                else:
                    graph = torch.jit.trace(self._recorded, x, check_trace=False)
            for _ in range(WARMUP):
                graph(*x)
        finally:
            self._restore(state)
        return graph

    @torch.no_grad()
    def step(self):
        x = self._inputs()
        y = self.graph(*x)
        if not y[0]:  # the managers replace non-finite observation values, a branch the graph does not have
            y = self._forward(*x)
        n = 3 + len(self.groups)
        self._restore(y[n:])
        out = y[1].cpu().numpy()
        f = len(self.finger_cols)
        return dict(zip(self.groups, y[3:n])), y[2], out[:, :f], out[:, f:].reshape(len(out), 2, 7).astype(float)
