"""The policies a suite can run: anything that maps the environment's 24 state numbers to its 6 action numbers
(`scenespec/policy/env.py` lists both).

A reference is a path to the weights of the team's network (.npz), or "package.module:name" naming a callable that
returns a fresh policy for one episode, so a policy may keep state between frames.
"""

import importlib
from pathlib import Path

import numpy as np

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
