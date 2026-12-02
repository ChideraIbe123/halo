"""Adapter for pose-only teleop datasets (no joint angles, no measured gripper width), e.g. LeRobot
berkeley_autolab_ur5: state = TCP xyz + quaternion (x, y, z, w) + binary gripper command.

For each episode:
  1. joint targets by damped least-squares IK on the robot profile's MuJoCo model (position + full orientation of
     the TCP site, warm-started frame to frame from the profile's home pose); the remaining tracking error is
     reported per episode so unreachable / inconsistent episodes are visible, not hidden;
  2. a canonical episode table (columns named in the robot profile) -> <out>/data/chunk-000/file-000.parquet;
  3. a task spec WITHOUT argus-lite labels: a synthetic skeleton (one segment + gripper open / close events) and the
     dataset's instruction, compiled by rlgym.compile_tasks (object / destination parsed from the instruction).

  PYTHONPATH=src .venv/bin/python -m rlgym.convert_pose_dataset --src ~/rl-gym-data/ur5 \
      --robot berkeley_ur5_robotiq --out ~/rl-gym-data/ur5_canonical --tasks data/tasks/ur5 --episodes 0-99
"""
import argparse
import json
from pathlib import Path

import numpy as np

MENAGERIE = Path("third_party/mujoco_menagerie")


def table_contacts(model, prof, Q, table_top):
    """Fraction of frames where the arm is physically invalid: a robot geom below the table top inside the table's
    footprint (geometric test on each geom's world AABB -- moving a static table geom after compilation does not
    update MuJoCo's collisions, which silently hid every table contact), or robot self-collision (MuJoCo contacts)."""
    import mujoco
    tid = model.geom("table").id
    tc, ts = model.geom_pos[tid], model.geom_size[tid]
    arm = [model.joint(j).qposadr[0] for j in prof["arm_joints"]]
    world, obj = 0, model.body("obj").id
    robot = [g for g in range(model.ngeom) if model.geom_bodyid[g] not in (world, obj) and (model.geom_contype[g] or model.geom_conaffinity[g])]
    unit = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    bad = 0
    for q in Q[::2]:
        d = mujoco.MjData(model)
        d.qpos[arm] = q
        mujoco.mj_forward(model, d)
        below = False
        for g in robot:
            pts = (unit * model.geom_aabb[g, 3:] + model.geom_aabb[g, :3]) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            inside = (np.abs(pts[:, 0] - tc[0]) < ts[0]) & (np.abs(pts[:, 1] - tc[1]) < ts[1])
            if (inside & (pts[:, 2] < table_top - 0.002)).any():
                below = True
                break
        selfhit = any(c.dist < -0.002 and model.geom_bodyid[c.geom1] not in (world, obj) and model.geom_bodyid[c.geom2] not in (world, obj)
                      for c in d.contact[: d.ncon])
        bad += below or selfhit
    return bad / max(len(Q[::2]), 1)


def ik_branch(model, prof, pos, rot, table_top):
    """IK from several starting configurations (elbow up / down, shoulder variants); a 6-DoF arm has discrete
    solution branches and the warm-started solver keeps the branch it starts in. Keep the trajectory whose links never
    touch the table (fewest contact frames), ties broken by IK error."""
    import mujoco
    home = np.array(prof.get("home_q", np.zeros(len(prof["arm_joints"]))), float)
    seeds = [home]
    if len(home) == 6:
        for lift, elbow in ((-1.0, 1.8), (-2.2, -1.8), (-0.6, 2.4), (-2.6, -2.4)):
            s = home.copy(); s[1], s[2] = lift, elbow; seeds.append(s)
    best = None
    for seed in seeds:
        p = dict(prof); p["home_q"] = list(seed)
        Q, ep, er, outside = ik_trajectory(model, mujoco.MjData(model), p, pos, rot)
        score = (table_contacts(model, prof, Q, table_top), outside, float(np.percentile(ep, 95)))
        if best is None or score < best[0]:
            best = (score, Q, ep, er, outside)
    return best[1], best[2], best[3], best[4], best[0][0]


def ik_trajectory(model, data, prof, pos, rot, iters=60, w_rot=0.5, damping=1e-4):
    import mujoco
    arm = [model.joint(j).qposadr[0] for j in prof["arm_joints"]]
    dofs = [model.jnt_dofadr[model.joint(j).id] for j in prof["arm_joints"]]
    site = model.site(prof["tcp_site_full"]).id
    q = np.array(prof.get("home_q", np.zeros(len(arm))), float)
    out, err_p, err_r = [], [], []
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for p_t, R_t in zip(pos, rot):
        for _ in range(iters):
            data.qpos[arm] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            dp = p_t - data.site_xpos[site]
            R_c = data.site_xmat[site].reshape(3, 3)
            E = R_t @ R_c.T
            dr = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
            if np.linalg.norm(dp) < 1e-4 and np.linalg.norm(dr) < 1e-3:
                break
            mujoco.mj_jacSite(model, data, jacp, jacr, site)
            J = np.vstack([jacp[:, dofs], w_rot * jacr[:, dofs]])
            e = np.r_[dp, w_rot * dr]
            q = q + J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            q = (q + np.pi) % (2 * np.pi) - np.pi  # same pose, no winding (an unwrapped solver drifted to +-50 rad)
        out.append(q.copy())
        err_p.append(float(np.linalg.norm(dp)))
        err_r.append(float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(dr))))))
    Q = np.unwrap(np.array(out), axis=0)  # continuous motion: no 2 pi jumps between frames
    lim = np.array([model.jnt_range[model.joint(j).id] for j in prof["arm_joints"]])
    for k in range(Q.shape[1]):  # whole turns so the trajectory sits inside the joint limits where possible
        shift = -2 * np.pi * np.round(Q[:, k].mean() / (2 * np.pi))
        Q[:, k] += shift
    outside = float(((Q < lim[:, 0] - 1e-6) | (Q > lim[:, 1] + 1e-6)).any(1).mean())
    return Q, np.array(err_p), np.array(err_r), outside


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--robot", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--episodes", default="0-99")
    a = ap.parse_args()
    import glob
    import mujoco
    import pandas as pd
    from scipy.spatial.transform import Rotation
    from .compile_tasks import compile_episode
    from .robots import load
    from .sim_replay import build_model
    prof = load(a.robot)
    lo, hi = (int(x) for x in a.episodes.split("-"))
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(a.src / "data/chunk-*/*.parquet")))])
    tasks_tbl = pd.read_parquet(a.src / "meta/tasks.parquet")
    instr = {int(r.task_index): t for t, r in tasks_tbl.iterrows()}
    model = build_model(MENAGERIE, -2.0, [3.0, 3.0], "block", None, "on_table", None, robot=prof["name"])
    data = mujoco.MjData(model)
    rows, report = [], []
    a.tasks.mkdir(parents=True, exist_ok=True)
    for ep in range(lo, hi + 1):
        e = d[d.episode_index == ep].sort_values("frame_index")
        if not len(e):
            continue
        S = np.stack(e["observation.state"].to_numpy()).astype(float)
        pos, quat, grip = S[:, 0:3], S[:, 3:7], S[:, 7]
        rot = Rotation.from_quat(quat).as_matrix()  # (x, y, z, w): identified from data (tool z down at grasps)
        table_top = float(pos[:, 2].min() - 0.01)  # the same table estimate build_pack uses (lowest TCP - 1 cm)
        q, ep_err, er_err, outside, table_hits = ik_branch(model, prof, pos, rot, table_top)
        euler = Rotation.from_quat(quat).as_euler(prof["cartesian_euler"])
        for i in range(len(e)):
            rows.append({"episode_index": ep, "frame_index": int(e.frame_index.iloc[i]), "robot_id": "berkeley_ur5",
                         "joint_position": q[i].astype(np.float32), "cartesian_position": np.r_[pos[i], euler[i]].astype(np.float32),
                         "gripper_command": np.array([grip[i]], np.float32)})
        text = instr.get(int(e.task_index.iloc[0]), "")
        events = [{"frame": int(i), "event": "close" if grip[i] > 0.5 else "open"} for i in range(1, len(grip)) if (grip[i] > 0.5) != (grip[i - 1] > 0.5)]
        episode = dict(episode=ep, dataset="berkeley_autolab_ur5", task=text, fps=prof["fps"],
                       skeleton=[dict(segments=[dict(id=1, start=0, end=len(grip) - 1, label_me=True)], gripper_events=events)])
        labels_doc = dict(labels=dict(segments={}, task_completed=None, needs_review=None, instruction_mismatch=None))
        task = compile_episode(episode, labels_doc)
        (a.tasks / f"episode_{ep:06d}.task.json").write_text(json.dumps(task, indent=1) + "\n")
        report.append(dict(episode=ep, frames=len(e), instruction=text, steps=len(task["steps"]), scope=task["scope"],
                           ik_pos_err_mm_p95=round(float(np.percentile(ep_err, 95)) * 1000, 2),
                           ik_rot_err_deg_p95=round(float(np.percentile(er_err, 95)), 2), frames_outside_limits=round(outside, 3), arm_table_contact_frames=round(table_hits, 3)))
        print(json.dumps(report[-1]), flush=True)
    out = a.out / "data/chunk-000"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / "file-000.parquet")
    (a.out / "conversion_report.json").write_text(json.dumps(report, indent=1) + "\n")
    pe = [r["ik_pos_err_mm_p95"] for r in report]
    print(json.dumps(dict(episodes=len(report), ik_pos_err_mm_p95_median=float(np.median(pe)), ik_pos_err_mm_p95_max=float(np.max(pe)),
                          episodes_with_frames_outside_limits=sum(r["frames_outside_limits"] > 0 for r in report),
                          episodes_with_arm_table_contact=sum(r["arm_table_contact_frames"] > 0 for r in report),
                          rigid_with_steps=sum(r["scope"] == "rigid_pick_place" and r["steps"] > 0 for r in report))))


if __name__ == "__main__":
    main()
