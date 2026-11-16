"""Wrist joint and palm body names the retargeting and the motion command look up. The defaults are the
names in assets/robot/<robot>/*.xml; a robot model with other wrist names (e.g. the benchmark's Sharpa
Wave) installs its own with set_robot_naming before building anything."""

from __future__ import annotations

_AXES = ("pos_x", "pos_y", "pos_z", "rot_z", "rot_x", "rot_y")
_NATIVE_WRIST = {
    "right": tuple(f"R_forearm_{a}_joint" for a in _AXES),
    "left": tuple(f"L_forearm_{a}_joint" for a in _AXES),
}
_NATIVE_PALM = {"right": "R_forearm_rot_y_link", "left": "L_forearm_rot_y_link"}

_wrist: dict[str, tuple[str, ...]] = dict(_NATIVE_WRIST)
_palm: dict[str, str] = dict(_NATIVE_PALM)


def wrist_joints(side: str) -> tuple[str, ...]:
    """The six wrist joints of a hand: three translations, then three rotations."""
    return _wrist[side]


def palm_body(side: str) -> str:
    return _palm[side]


def is_wrist_joint(name: str) -> bool:
    return any(name in joints for joints in _wrist.values())


def set_robot_naming(wrist: dict[str, tuple[str, ...]], palm: dict[str, str]) -> None:
    for side, joints in wrist.items():
        if len(joints) != 6:
            raise ValueError(f"{side}: six wrist joints expected (3 translations, 3 rotations), got {joints}")
    _wrist.clear()
    _wrist.update({side: tuple(joints) for side, joints in wrist.items()})
    _palm.clear()
    _palm.update(palm)


def reset_robot_naming() -> None:
    set_robot_naming(_NATIVE_WRIST, _NATIVE_PALM)
