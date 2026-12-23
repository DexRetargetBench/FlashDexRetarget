"""Six wrist coordinates of the method <-> the world pose of the benchmark's free wrist.

The common robot moves each wrist with a free joint and a pose servo. The native recipe (IK reference, residual
action, joint observations) works on six wrist joints: three translations along the world axes from the wrist
carriage's rest position p0, then three rotations. Here the rotations carry a constant base rotation B:

    position = p0 + (x, y, z),   rotation = B @ Rx(roll) @ Ry(pitch) @ Rz(yaw)

The coordinates are singular where the hand's z axis is parallel to B's x axis (|pitch| = 90 deg), so B is
chosen per reference to keep that axis far from the hand's z axis over the whole reference
(https://github.com/DexRetargetBench/FlashDexRetarget/issues/1). Pose -> coordinates has two Euler solutions, each
2 pi periodic per component; a readback takes the candidate nearest an anchor (the current reference
coordinates, or the previous frame while unwrapping a reference).

Torch functions over (..., k) batches; quaternions are MuJoCo's (w, x, y, z). NumPy callers use the np_*
wrappers (float64 on the CPU).
"""

from __future__ import annotations

import math

import numpy as np
import torch

AXES = ("x", "y", "z", "roll", "pitch", "yaw")
TRANSLATION_LIMIT = 5.0   # the bench robot's URDF wrist chain: +-5 m slides, +-6.2 rad hinges
ROTATION_LIMIT = 6.2


def joint_names(side: str) -> tuple[str, ...]:
    """The six wrist coordinates, named as the wrist chain of the robot package's hand URDF."""
    return tuple(f"{side}_{a}_joint" for a in AXES)


def free_joint(side: str) -> str:
    return f"{side}_wrist_joint"


def carriage(side: str) -> str:
    return f"{side}_wrist_carriage"


# ── rotations ────────────────────────────────────────────────────────────────────────────────────


def _axis_rot(angle: torch.Tensor, axis: int) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    one, zero = torch.ones_like(angle), torch.zeros_like(angle)
    if axis == 0:
        rows = [one, zero, zero, zero, c, -s, zero, s, c]
    elif axis == 1:
        rows = [c, zero, s, zero, one, zero, -s, zero, c]
    else:
        rows = [c, -s, zero, s, c, zero, zero, zero, one]
    return torch.stack(rows, -1).reshape(*angle.shape, 3, 3)


def euler_matrix(rpy: torch.Tensor) -> torch.Tensor:
    """Rx(roll) @ Ry(pitch) @ Rz(yaw)."""
    return _axis_rot(rpy[..., 0], 0) @ _axis_rot(rpy[..., 1], 1) @ _axis_rot(rpy[..., 2], 2)


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).reshape(*q.shape[:-1], 3, 3)


def matrix_to_quat(m: torch.Tensor) -> torch.Tensor:
    """Unit quaternion with w >= 0 (Shepperd's method, every branch evaluated and the stable one selected)."""
    m00, m11, m22 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    cand = torch.stack([
        torch.stack([1 + m00 + m11 + m22, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
                     m[..., 1, 0] - m[..., 0, 1]], -1),
        torch.stack([m[..., 2, 1] - m[..., 1, 2], 1 + m00 - m11 - m22, m[..., 0, 1] + m[..., 1, 0],
                     m[..., 0, 2] + m[..., 2, 0]], -1),
        torch.stack([m[..., 0, 2] - m[..., 2, 0], m[..., 0, 1] + m[..., 1, 0], 1 - m00 + m11 - m22,
                     m[..., 1, 2] + m[..., 2, 1]], -1),
        torch.stack([m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1],
                     1 - m00 - m11 + m22], -1),
    ], -2)                                                      # (..., 4 branches, 4)
    k = torch.stack([m00 + m11 + m22, m00, m11, m22], -1).argmax(-1)
    q = torch.take_along_dim(cand, k[..., None, None].expand(*k.shape, 1, 4), -2).squeeze(-2)
    q = q / q.norm(dim=-1, keepdim=True)
    return torch.where(q[..., :1] < 0, -q, q)


def _wrap(a: torch.Tensor) -> torch.Tensor:
    """Into [-pi, pi)."""
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


# ── coordinates <-> pose ─────────────────────────────────────────────────────────────────────────


def coords_to_pose(coords: torch.Tensor, base: torch.Tensor, p0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(position, wxyz quaternion) of the wrist for coordinates (..., 6), base (..., 3, 3), rest position (..., 3)."""
    return p0 + coords[..., :3], matrix_to_quat(base @ euler_matrix(coords[..., 3:]))


def euler_candidates(rot: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """(..., 2, 3): both (roll, pitch, yaw) with base @ Rx Ry Rz = rot; the first has |pitch| <= pi/2."""
    r = base.transpose(-1, -2) @ rot
    pitch = torch.asin(r[..., 0, 2].clamp(-1.0, 1.0))
    roll = torch.atan2(-r[..., 1, 2], r[..., 2, 2])
    yaw = torch.atan2(-r[..., 0, 1], r[..., 0, 0])
    first = torch.stack([roll, pitch, yaw], -1)
    second = torch.stack([roll + math.pi, math.pi - pitch, yaw + math.pi], -1)
    return torch.stack([first, second], -2)


def nearest_rotation(rot: torch.Tensor, base: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """(roll, pitch, yaw) of rot nearest anchor (..., 3) over both Euler solutions and their 2 pi shifts."""
    cand = euler_candidates(rot, base)
    delta = _wrap(cand - anchor[..., None, :])
    pick = delta.norm(dim=-1).argmin(-1)
    delta = torch.take_along_dim(delta, pick[..., None, None].expand(*pick.shape, 1, 3), -2).squeeze(-2)
    return anchor + delta


def pose_to_coords(pos: torch.Tensor, quat: torch.Tensor, base: torch.Tensor, p0: torch.Tensor,
                   anchor: torch.Tensor) -> torch.Tensor:
    """Coordinates (..., 6) of a wrist pose, the rotation part nearest anchor (..., 6)."""
    return torch.cat([pos - p0, nearest_rotation(quat_to_matrix(quat), base, anchor[..., 3:])], -1)


# ── velocities ───────────────────────────────────────────────────────────────────────────────────


def rates_to_velocity(rates: torch.Tensor, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(world linear velocity, body angular velocity) of the wrist for coordinate rates (..., 6) at coords: the
    free joint's qvel layout. omega_body = Rz^T Ry^T ex droll + Rz^T ey dpitch + ez dyaw."""
    p, y = coords[..., 4], coords[..., 5]
    cp, sp, cy, sy = torch.cos(p), torch.sin(p), torch.cos(y), torch.sin(y)
    dr, dp, dy = rates[..., 3], rates[..., 4], rates[..., 5]
    w = torch.stack([cp * cy * dr + sy * dp, -cp * sy * dr + cy * dp, sp * dr + dy], -1)
    return rates[..., :3], w


def velocity_to_rates(lin: torch.Tensor, ang_body: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Coordinate rates (..., 6) of the free joint's (world linear, body angular) velocity at coords. The
    roll and yaw rates scale with 1 / cos(pitch): the base rotation keeps the reference far from pitch = 90 deg."""
    p, y = coords[..., 4], coords[..., 5]
    cp, sp, cy, sy = torch.cos(p), torch.sin(p), torch.cos(y), torch.sin(y)
    wx, wy, wz = ang_body.unbind(-1)
    dr = (cy * wx - sy * wy) / cp
    dp = sy * wx + cy * wy
    dy = wz - sp * dr
    return torch.cat([lin, torch.stack([dr, dp, dy], -1)], -1)


# ── references and the base rotation ─────────────────────────────────────────────────────────────


def unwrap(pos: torch.Tensor, quat: torch.Tensor, base: torch.Tensor, p0: torch.Tensor) -> torch.Tensor:
    """Coordinates (T, 6) of a pose trajectory (T, 3), (T, 4): frame 0 on the |pitch| <= pi/2 solution, every
    later frame the candidate nearest its predecessor, then each rotation coordinate shifted by whole turns so
    that its range is centred on 0 (the limits are +-ROTATION_LIMIT)."""
    rot = quat_to_matrix(quat)
    out = torch.empty(len(pos), 6, dtype=pos.dtype, device=pos.device)
    out[:, :3] = pos - p0
    prev = euler_candidates(rot[0], base)[0]
    out[0, 3:] = prev
    for t in range(1, len(pos)):
        prev = nearest_rotation(rot[t], base, prev)
        out[t, 3:] = prev
    mid = 0.5 * (out[:, 3:].amax(0) + out[:, 3:].amin(0))
    out[:, 3:] -= 2 * math.pi * torch.round(mid / (2 * math.pi))
    return out


def margin(z_axes: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """Smallest angle (rad) between the hand z axes (N, 3) and the singular direction +-base[:, 0]."""
    return torch.acos((z_axes @ base[:, 0]).abs().max().clamp(max=1.0))


def _fibonacci_hemisphere(n: int) -> np.ndarray:
    k = np.arange(n) + 0.5
    z = k / n                                                   # z in (0, 1): +-u are the same singularity
    phi = k * math.pi * (3.0 - math.sqrt(5.0))
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)


def singular_axis(z_axes: np.ndarray, samples: int = 4096, refine: int = 3) -> tuple[np.ndarray, float]:
    """(unit u, margin rad): the direction farthest in the worst case from every hand z axis (N, 3), i.e.
    argmin_u max_t |z_t . u|, by a deterministic hemisphere grid refined around the best point."""
    z = np.asarray(z_axes, dtype=np.float64)
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    cand = _fibonacci_hemisphere(samples)
    best = cand[np.abs(z @ cand.T).max(0).argmin()]
    step = 2.0 * math.sqrt(4.0 * math.pi / (2 * samples))       # about two grid spacings
    for _ in range(refine):
        a = np.cross(best, [1.0, 0.0, 0.0] if abs(best[0]) < 0.9 else [0.0, 1.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(best, a)
        g = np.linspace(-step, step, 41)
        da, db = np.meshgrid(g, g)
        local = best + da.reshape(-1, 1) * a + db.reshape(-1, 1) * b
        local /= np.linalg.norm(local, axis=1, keepdims=True)
        best = local[np.abs(z @ local.T).max(0).argmin()]
        step /= 10.0
    worst = float(np.abs(z @ best).max())
    return best, math.acos(min(worst, 1.0))


def _shortest_arc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit a to unit b by the shortest arc."""
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -1.0 + 1e-12:                                        # opposite: half turn about any normal of a
        n = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        n /= np.linalg.norm(n)
        return 2.0 * np.outer(n, n) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def choose_base(rot: np.ndarray) -> tuple[np.ndarray, float]:
    """(base rotation B, margin rad) for the wrist rotations (N, 3, 3) of one reference: B's x axis is the
    singular_axis of the hand z axes, and the twist about it centres the first-solution roll (circular mean 0)."""
    rot = np.asarray(rot, dtype=np.float64)
    u, marg = singular_axis(rot[:, :, 2])
    base = _shortest_arc(np.array([1.0, 0.0, 0.0]), u)
    roll = np_euler_candidates(rot, base)[:, 0, 0]
    mean = math.atan2(np.sin(roll).mean(), np.cos(roll).mean())
    base = base @ _axis_rot(torch.tensor(mean, dtype=torch.float64), 0).numpy()
    return base, marg


# ── NumPy wrappers ───────────────────────────────────────────────────────────────────────────────


def _t(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float64))


def np_coords_to_pose(coords, base, p0) -> tuple[np.ndarray, np.ndarray]:
    pos, quat = coords_to_pose(_t(coords), _t(base), _t(p0))
    return pos.numpy(), quat.numpy()


def np_pose_to_coords(pos, quat, base, p0, anchor) -> np.ndarray:
    return pose_to_coords(_t(pos), _t(quat), _t(base), _t(p0), _t(anchor)).numpy()


def np_euler_candidates(rot, base) -> np.ndarray:
    return euler_candidates(_t(rot), _t(base)).numpy()


def np_unwrap(pos, quat, base, p0) -> np.ndarray:
    return unwrap(_t(pos), _t(quat), _t(base), _t(p0)).numpy()


def np_matrix_to_quat(m) -> np.ndarray:
    return matrix_to_quat(_t(m)).numpy()


def np_quat_to_matrix(q) -> np.ndarray:
    return quat_to_matrix(_t(q)).numpy()
