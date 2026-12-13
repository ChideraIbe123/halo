"""The policies a suite can run: anything that maps the environment's 24 state numbers to its 6 action numbers
(`scenespec/policy/env.py` lists both).

A reference is a path to the weights of the team's network (.npz), or "package.module:name" naming a callable that
returns a fresh policy for one episode, so a policy may keep state between frames.
"""

import importlib
from pathlib import Path

import numpy as np

from scenespec.compile import TABLE_TOP_M
from scenespec.controller import (
    CLEARANCE_M,
    FINGER_REACH_BELOW_PINCH_M,
    GRASP_BELOW_TOP_M,
    LIFTED_M,
    MIN_GRASP_HEIGHT_M,
    MIN_LIFT_M,
    WIDE_ENOUGH_FOR_GRIPPER_M,
)
from scenespec.geometry import WALL_M
from scenespec.policy.env import Mlp


def load_policy(reference):
    """A function that returns a fresh policy for one episode."""
    if str(reference).endswith(".npz"):
        network = Mlp(dict(np.load(reference)))
        return lambda: network
    module, _, name = str(reference).partition(":")
    if not name:
        raise ValueError(f"policy {reference!r} is neither a .npz file nor module:name")
    return getattr(importlib.import_module(module), name)


def policy_name(reference):
    """The name a policy's results are filed under."""
    return Path(reference).stem if str(reference).endswith(".npz") else str(reference).rpartition(":")[2]


class Feedback:
    """A hand-written closed-loop pick and place, as a policy of a different kind from a trained network.

    It reads the object every frame and follows it down to the grasp, checks after the lift that the object came
    along and starts over when it did not, and sets the object down at the height the scripted controller uses.
    A step is over when the commanded point has reached its goal and the arm has had a moment to arrive.
    """

    STEP_M = 0.015  # the commanded fingertip moves at most this far per frame
    ARRIVE_FRAMES = {
        "above": 2,
        "down": 12,
        "lift": 4,
        "carry": 3,
        "lower": 9,
    }  # frames to wait once the command is at its goal
    CLOSE_FRAMES, OPEN_FRAMES = 15, 15

    def __init__(self):
        self.phase, self.waited, self.command, self.hold, self.yaw2, self.start_z = "above", 0, None, None, None, None

    def _enter(self, phase):
        self.phase, self.waited = phase, 0

    def __call__(self, state):
        state = np.asarray(state, dtype=float)
        tip, obj, height = state[0:3], state[6:9], float(state[14])
        target, half, top, container = state[15:17], float(state[17]), float(state[18]), state[19] > 0.5
        grasp = max(height / 2, height - GRASP_BELOW_TOP_M, MIN_GRASP_HEIGHT_M)
        if not container:
            bottom = top + 0.005
        elif half >= WIDE_ENOUGH_FOR_GRIPPER_M:
            bottom = 2 * WALL_M + 0.015
        else:
            bottom = max(2 * WALL_M + 0.015, top + 0.005 + FINGER_REACH_BELOW_PINCH_M - grasp)
        lift = TABLE_TOP_M + max(MIN_LIFT_M, top + CLEARANCE_M + grasp)
        release = np.array([target[0], target[1], TABLE_TOP_M + bottom + grasp])
        if self.command is None:
            self.command, self.start_z = tip.copy(), float(obj[2])
        if self.phase in ("above", "down"):
            self.yaw2 = state[9:11].copy()
        goal, closed = {
            "above": (np.array([obj[0], obj[1], lift]), 0.0),
            "down": (np.array([obj[0], obj[1], TABLE_TOP_M + grasp]), 0.0),
            "close": (self.hold, 1.0),
            "lift": (None if self.hold is None else np.array([self.hold[0], self.hold[1], lift]), 1.0),
            "carry": (np.array([target[0], target[1], lift]), 1.0),
            "lower": (release, 1.0),
            "open": (release, 0.0),
            "retreat": (np.array([target[0], target[1], lift]), 0.0),
        }[self.phase]
        step = goal - self.command
        distance = float(np.linalg.norm(step))
        if distance > 0:
            self.command = self.command + step * min(1.0, self.STEP_M / distance)
        if distance <= self.STEP_M:
            self.waited += 1
        if self.phase == "close" and self.waited > self.CLOSE_FRAMES:
            self._enter("lift")
        elif self.phase == "open" and self.waited > self.OPEN_FRAMES:
            self._enter("retreat")
        elif self.phase in self.ARRIVE_FRAMES and self.waited > self.ARRIVE_FRAMES[self.phase]:
            if self.phase == "down":
                self.hold = goal.copy()
            lifted = obj[2] - self.start_z > LIFTED_M
            self._enter(
                {
                    "above": "down",
                    "down": "close",
                    "lift": "carry" if lifted else "above",
                    "carry": "lower",
                    "lower": "open",
                }[self.phase]
            )
        return np.array([*self.command, self.yaw2[0], self.yaw2[1], closed])


def feedback():
    """A fresh hand-written closed-loop policy for one episode."""
    return Feedback()
