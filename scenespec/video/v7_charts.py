"""The fixed images of video v7, drawn from saved results: the failure bar, the size chart (three steps) and the bar of
the 1,000 fresh items. Run on any machine with matplotlib.

    python -m scenespec.video.v7_charts
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402
import matplotlib.ticker      # noqa: E402,F401

HERE = Path(__file__).parent
OUT = HERE / "v7_assets"
BG, FG, DIM, GREY, BLUE, RED, GREEN = "#121418", "#ffffff", "#bdc1c6", "#9aa0a6", "#1a73e8", "#c5221f", "#188038"
WORDS = {"stage2:object_fits_target": "object does not fit the target", "stage2:target_size_plausible": "target size out of range",
         "stage2:not_in_goal_at_start": "object already in the goal at the start", "stage2:object_size_plausible": "object size out of range",
         "stage1:unknown_value": "not a valid output (stage 1)", "stage2:kind_matches_relation": "wrong kind of target"}


def figure():
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    return fig


def failure_bar(shots):
    fig = figure()
    ax = fig.add_axes([0.32, 0.18, 0.6, 0.55], facecolor=BG)
    items = list(shots["failure_bar"].items())[::-1]
    ax.barh([WORDS.get(k, k) for k, _ in items], [v for _, v in items], color=RED)
    for i, (_, v) in enumerate(items):
        ax.text(v + 1, i, str(v), va="center", color=FG, fontsize=22)
    ax.tick_params(colors=FG, labelsize=22)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.set_xticks([])
    fig.text(0.06, 0.86, f"Before fine-tuning: {shots['failures']} of {shots['dev_tasks']} dev tasks fail", color=FG, fontsize=44, weight="bold")
    fig.text(0.06, 0.80, "first failed check of each failing answer (Gemma 4 26B, saved dev answers)", color=DIM, fontsize=24)
    fig.savefig(OUT / "failure_bar.png", facecolor=BG)
    plt.close(fig)


WORDS_V8 = {"stage2:object_fits_target": "object doesn't fit the target", "stage2:target_size_plausible": "target wrong size", "stage2:not_in_goal_at_start": "object already in the goal",
            "stage2:object_size_plausible": "object wrong size", "stage1:unknown_value": "not a valid output", "stage2:kind_matches_relation": "wrong kind of target"}


def failure_bar_v8(shots):
    """Video v8's bar: plain labels with the count in the label."""
    fig = figure()
    ax = fig.add_axes([0.36, 0.14, 0.58, 0.6], facecolor=BG)
    items = list(shots["failure_bar"].items())[::-1]
    ax.barh([f"{WORDS_V8[k]}  {v}" for k, v in items], [v for _, v in items], color=RED)
    ax.tick_params(colors=FG, labelsize=26, length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    fig.text(0.06, 0.86, f"Before fine-tuning: {shots['failures']} of {shots['dev_tasks']} dev tasks fail", color=FG, fontsize=46, weight="bold")
    fig.text(0.06, 0.80, "by first failed check (Gemma 4 26B, saved dev answers)", color=DIM, fontsize=24)
    fig.savefig(OUT / "failure_bar_v8.png", facecolor=BG)
    plt.close(fig)


def size_chart(shots):
    pts = shots["size_points"]
    band = shots["size_band"]
    names = sorted({(p["name"], p["real_low_m"], p["real_high_m"]) for p in pts}, key=lambda x: (x[1] * x[2]) ** 0.5)
    xpos = {n[0]: i for i, n in enumerate(names)}
    for step in (0, 1, 2):
        fig = figure()
        ax = fig.add_axes([0.08, 0.14, 0.86, 0.62], facecolor=BG)
        for name, lo, hi in names:
            ax.plot([xpos[name], xpos[name]], [lo, hi], color="#5f6368", linewidth=7, solid_capstyle="butt", zorder=1)
        if step >= 1:
            b = [p for p in pts if p["who"] == "base"]
            ax.scatter([xpos[p["name"]] for p in b], [p["predicted_longest_m"] for p in b], s=46, color="#f28b82", alpha=0.75 if step == 2 else 0.95, zorder=2, label="Before fine-tuning")
        if step == 2:
            e = [p for p in pts if p["who"] == "entry"]
            ax.scatter([xpos[p["name"]] for p in e], [p["predicted_longest_m"] for p in e], s=46, color="#8ab4f8", zorder=3, label="After fine-tuning")
        ax.set_yscale("log")
        ticks = [0.02, 0.05, 0.1, 0.2, 0.4]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylabel("longest side, metres (log scale)", color=FG, fontsize=22)
        ax.set_xlabel("dev object names, ordered by real size", color=FG, fontsize=22)
        ax.set_xticks([])
        ax.tick_params(colors=FG, labelsize=20)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GREY)
        fig.text(0.06, 0.90, "Predicted size against real size, every dev task", color=FG, fontsize=40, weight="bold")
        fig.text(0.06, 0.85, "grey band: the real range of each object's longest side; in range = every side inside its range", color=DIM, fontsize=22)
        if step >= 1:
            fig.text(0.06, 0.81, f"Before fine-tuning: {band['base']['percent']}% in range ({band['base']['in_range']} of {band['base']['of']})", color="#f28b82", fontsize=24, weight="bold")
        if step == 2:
            fig.text(0.50, 0.81, f"After fine-tuning: {band['entry']['percent']}% in range ({band['entry']['in_range']} of {band['entry']['of']})", color="#8ab4f8", fontsize=24, weight="bold")
        if step >= 1:
            ax.legend(loc="lower right", fontsize=22, facecolor=BG, labelcolor=FG, edgecolor=GREY)
        fig.savefig(OUT / f"size_chart_{step}.png", facecolor=BG)
        plt.close(fig)


def fresh_bar(note="seed 20261208; checker stages 1 to 3; sol and grok with a few-shot prompt", name="fresh_bar.png"):
    rows = [("Before fine-tuning\nGemma 4 26B", 156, GREY), ("After fine-tuning\nGemma 4 26B + our LoRA", 690, BLUE), ("gpt-6.2-sol\nfew-shot", 677, "#f4b400"), ("grok-4.7\nfew-shot", 567, "#34a853")]
    fig = figure()
    ax = fig.add_axes([0.08, 0.16, 0.86, 0.6], facecolor=BG)
    ax.bar(range(4), [v for _, v, _ in rows], color=[c for _, _, c in rows], width=0.6)
    for i, (_, v, _) in enumerate(rows):
        ax.text(i, v + 15, f"{v}", ha="center", color=FG, fontsize=30, weight="bold")
    ax.set_xticks(range(4))
    ax.set_xticklabels([n for n, _, _ in rows], color=FG, fontsize=22)
    ax.set_ylim(0, 1000)
    ax.tick_params(colors=FG, labelsize=20)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    fig.text(0.06, 0.88, "1,000 fresh generated items: tasks that pass", color=FG, fontsize=40, weight="bold")
    fig.text(0.06, 0.83, note, color=DIM, fontsize=22)
    fig.savefig(OUT / name, facecolor=BG)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    shots = json.loads((HERE / "shots_v7.json").read_text())
    failure_bar(shots)
    failure_bar_v8(shots)
    size_chart(shots)
    fresh_bar()
    fresh_bar("generated after training (seed 20261208); the other two models were given worked examples", "fresh_bar_v10.png")
    print(sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
