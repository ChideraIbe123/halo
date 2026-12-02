"""Robot profiles: everything robot- and dataset-specific in one JSON file (robots/<name>.json), so the pipeline is
not hard-wired to DROID. A profile names the arm / gripper MJCF (MuJoCo Menagerie paths), how the gripper mounts on
the flange, the TCP site and its offset from the dataset's end-effector pose, the gripper command scale and stroke,
the finger-pad bodies (for "grasped" = contact with both pads), the control rate, and the dataset column names.
Packs record the profile name; the default is DROID's Franka + Robotiq."""
import json
from functools import lru_cache
from pathlib import Path

ROBOTS = Path(__file__).resolve().parents[2] / "robots"
DEFAULT = "droid_franka_robotiq"


@lru_cache(maxsize=None)
def load(name=DEFAULT):
    p = Path(name)
    path = p if p.suffix == ".json" and p.exists() else ROBOTS / f"{name}.json"
    prof = json.loads(path.read_text())
    prof["tcp_site_full"] = prof["gripper_prefix"] + prof["tcp_site"]
    prof["driver_joint_full"] = prof["gripper_prefix"] + prof["driver_joint"]
    return prof


def column(d, prof, key):
    """Stack a per-frame dataset column (arrays per row) into an array."""
    import numpy as np
    return np.stack(d[prof["columns"][key]].map(np.ravel).to_numpy())


@lru_cache(maxsize=None)
def joint_limits(name, menagerie="third_party/mujoco_menagerie"):
    """(n, 2) joint ranges of the profile's arm (from its MJCF)."""
    import mujoco
    import numpy as np
    prof = load(name)
    m = mujoco.MjModel.from_xml_path(str(Path(menagerie) / prof["arm_mjcf"]))
    return np.array([m.jnt_range[m.joint(j).id] for j in prof["arm_joints"]])


def choose(name, q, menagerie="third_party/mujoco_menagerie"):
    """The profile (or one of its listed alternates) whose joint limits contain the recorded joints -- e.g. DROID
    mixes Panda and FR3 arms (same kinematics, different ranges). Prefers the named profile; None if none fits."""
    import numpy as np
    for cand in [name] + list(load(name).get("alternates", [])):
        lim = joint_limits(cand, menagerie)
        if ((q >= lim[:, 0] - 1e-6) & (q <= lim[:, 1] + 1e-6)).all():
            return cand
    return None


@lru_cache(maxsize=None)
def pad_extent_behind_tcp(name, menagerie="third_party/mujoco_menagerie"):
    """How far the finger pads reach behind the TCP site along the approach axis (towards the palm), from the gripper
    model's pad collision geoms. A grasped object must extend at least this far beyond the grasp point for the pads to
    hold it, rather than a sliver (2F-85: ~0.033 m)."""
    import mujoco
    import numpy as np
    prof = load(name)
    m = mujoco.MjModel.from_xml_path(str(Path(menagerie) / prof["gripper_mjcf"]))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    s = m.site(prof["tcp_site"]).id
    axis = d.site_xmat[s].reshape(3, 3)[:, 2]  # approach axis (towards the fingertips)
    reach = 0.0
    for g in range(m.ngeom):
        # pad surfaces only ("pad" bodies; the grasp-contact list also includes the long follower links)
        if "pad" in m.body(m.geom_bodyid[g]).name and (m.geom_contype[g] or m.geom_conaffinity[g]):
            R = d.geom_xmat[g].reshape(3, 3)
            half = float(np.abs(R.T @ axis) @ m.geom_size[g][:3]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else float(m.geom_rbound[g])
            reach = max(reach, float((d.site_xpos[s] - d.geom_xpos[g]) @ axis) + half)
    return reach
