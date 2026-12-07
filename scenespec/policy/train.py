"""Behavior cloning for the policy test (DECISIONS.md, 2026-12-07): one small network, state in, action out.

    python -m scenespec.policy.train --recordings <folder of chunk_*.npz> --split scenespec/policy/split_v0.json --out <folder> [--sizes 50,200,1000,all --seeds 0,1]

Writes <out>/n<size>_s<seed>.npz (plain arrays the simulator workers load) and <out>/training.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scenespec.policy.env import features

HIDDEN, LAYERS, STEPS, BATCH, RATE = 256, 3, 30000, 512, 1e-3
IDLE_OPENING = 0.002          # an idle frame: the command repeats and the gripper opening did not change


def keep_frames(states, actions):
    """Drop idle frames of one recording: the command (pose and close) is the same as the frame before and the gripper
    opening did not change. In such a frame the scripted controller is waiting out its clock (for the arm to arrive,
    or at the end), which a policy with no clock and no velocity in its state cannot copy; the first frame after a
    wait keeps its label, so the wait's state is labelled with what comes next."""
    keep = np.ones(len(states), bool)
    keep[1:] = ~((np.abs(actions[1:] - actions[:-1]).max(1) < 1e-6) & (np.abs(states[1:, 5] - states[:-1, 5]) < IDLE_OPENING))
    return states[keep], actions[keep]


def load(folder, drop_idle=True):
    """{scene id: (states, actions)} for scenes the scripted controller finished, and the count of recorded scenes."""
    out, scenes = {}, 0
    for path in sorted(Path(folder).glob("chunk_*.npz")):
        part, first = np.load(path), 0
        for scene_id, ok, length in zip(part["ids"], part["ok"], part["lengths"]):
            scenes += 1
            if ok:
                out[str(scene_id)] = keep_frames(part["states"][first: first + length], part["actions"][first: first + length]) if drop_idle else (part["states"][first: first + length], part["actions"][first: first + length])
            first += length
    return out, scenes


def train(states, actions, seed, device):
    torch.manual_seed(seed)
    x, pos, yaw, close = features(states), actions[:, :3] - states[:, :3], actions[:, 3:5], actions[:, 5]
    in_mean, in_std = x.mean(0), x.std(0) + 1e-6
    reg = np.concatenate([pos, yaw], 1)
    out_mean, out_std = reg.mean(0), reg.std(0) + 1e-6
    X = torch.tensor((x - in_mean) / in_std, device=device)
    Y = torch.tensor((reg - out_mean) / out_std, device=device)
    C = torch.tensor(close, device=device)
    sizes = [x.shape[1]] + [HIDDEN] * LAYERS + [6]
    net = torch.nn.Sequential(*[m for k in range(len(sizes) - 1) for m in ([torch.nn.Linear(sizes[k], sizes[k + 1])] + ([torch.nn.ReLU()] if k < len(sizes) - 2 else []))]).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=RATE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(STEPS):
        rows = torch.randint(0, len(X), (BATCH,), generator=generator).to(device)
        out = net(X[rows])
        loss = torch.nn.functional.mse_loss(out[:, :5], Y[rows]) + torch.nn.functional.binary_cross_entropy_with_logits(out[:, 5], C[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    linear = [m for m in net if isinstance(m, torch.nn.Linear)]
    weights = dict(in_mean=in_mean, in_std=in_std, out_mean=np.concatenate([out_mean, [0.0]]).astype(np.float32), out_std=np.concatenate([out_std, [1.0]]).astype(np.float32))
    for k, m in enumerate(linear):
        weights[f"w{k}"], weights[f"b{k}"] = m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()
    return weights, float(loss)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="50,200,1000,all")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--keep_idle", action="store_true", help="train on every recorded frame (the first design; it stalls at the waits)")
    args = ap.parse_args()
    data, recorded = load(args.recordings, drop_idle=not args.keep_idle)
    split = json.loads(Path(args.split).read_text())
    ids = [i for i in split["train"] if i in data]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(recorded_scenes=recorded, controller_finished=len(data), pairs_used=int(sum(len(s) for s, _ in data.values())), idle_frames_dropped=not args.keep_idle, training_scenes_with_a_recording=len(ids),
                  network=f"{features(np.zeros((1, 24), np.float32)).shape[1]} inputs, {LAYERS} hidden layers of {HIDDEN} (ReLU), 6 outputs", steps=STEPS, batch=BATCH, learning_rate=RATE, device=args.device, policies={})
    for size in args.sizes.split(","):
        chosen = ids if size == "all" else ids[: int(size)]
        states, actions = np.concatenate([data[i][0] for i in chosen]), np.concatenate([data[i][1] for i in chosen])
        for seed in (int(s) for s in args.seeds.split(",")):
            start = time.time()
            weights, loss = train(states, actions, seed, args.device)
            np.savez(out / f"n{size}_s{seed}.npz", **weights)
            report["policies"][f"n{size}_s{seed}"] = dict(training_scenes=len(chosen), pairs=len(states), seconds=round(time.time() - start, 1), last_batch_loss=round(loss, 5))
            print(size, seed, report["policies"][f"n{size}_s{seed}"], flush=True)
    (out / "training.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
