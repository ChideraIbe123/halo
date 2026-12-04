"""Demo gallery for the writeup, made on this machine from saved answers. No model is run, nothing is published.

For 24 dev tasks, the compiled scene of base Gemma's answer beside v3u's, with the checker's verdict (stages 1 to
3) for both, on one static HTML page with four clips and the dev results table. The clips show the scripted arm in the scene
of the official method (v3u with the self-splice) for the four tasks of scenespec/media.
Rule for the 24: the dev_v0 tasks in order of the SHA-256 of "gallery_v0:<task id>", the first 8 of each bucket
(seen object, unseen object, unseen pair). The outcome plays no part: an answer that cannot be built gets a
"no scene" tile.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.gallery --out scenespec/media/gallery_v3u
"""
import argparse
import hashlib
import html
import json
import os
import warnings
from pathlib import Path

import cv2

from scenespec.analysis.media import WORDS, camera, clip, settled
from scenespec.analysis.variants import DATA, RESULTS, score
from scenespec.spec import SpecError, parse_spec

import mujoco

BUCKETS = {"eval_seen": "Seen object", "eval_unseen_object": "Unseen object", "eval_unseen_pair": "Unseen pair"}
MODELS = (("base", "Base Gemma", "hf/o_base.json"), ("v3u", "Tuned v3u", "hf/d_dev.json"))
WIDTH, HEIGHT = 480, 360
OFFICIAL = "v3u, rule version: splice with chain"
MORE_WORDS = {"stage1": "not a valid spec"}


def render(spec, menagerie, file):
    model, data = settled(spec, menagerie)
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    renderer.update_scene(data, camera())
    frame = renderer.render().copy()
    renderer.close()
    cv2.imwrite(str(file), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])


def verdict(row):
    if row["passed"]:
        return True, "passes stages 1 to 3"
    stage, _, checks = row["reason"].partition(":")
    return False, f"fails {stage.replace('stage', 'stage ')}: " + ", ".join(WORDS.get(c, c.replace("_", " ")) for c in checks.split(","))


def dev_table():
    """The first table under "## Dev results" of the writeup draft, as HTML."""
    lines = (Path(__file__).parents[2] / "competition" / "WRITEUP_DRAFT.md").read_text().split("## Dev results", 1)[1].splitlines()
    rows = []
    for line in lines:
        if line.startswith("|"):
            rows.append([cell.strip().replace("**", "") for cell in line.strip("|").split("|")])
        elif rows:
            break
    head, body = rows[0], rows[2:]
    return "<table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in body) + "</table>"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    out, menagerie = Path(args.out).expanduser(), Path(args.menagerie)
    (out / "pictures").mkdir(parents=True, exist_ok=True)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    tasks = [dict(json.loads(line), which="dev") for line in (DATA / "dev_v0.jsonl").read_text().splitlines() if line.strip()]
    order = sorted(tasks, key=lambda t: hashlib.sha256(f"gallery_v0:{t['id']}".encode()).hexdigest())
    chosen = [t for bucket in BUCKETS for t in [t for t in order if t["bucket"] == bucket][:8]]
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    answers = {key: json.loads((RESULTS / file).read_text())["outputs"] for key, _, file in MODELS}
    rows = {key: score(chosen, {t["id"]: dict(greedy=answers[key][t["id"]]["greedy"], sampled=[]) for t in chosen}, sizes, str(menagerie)) for key, _, _ in MODELS}
    index, cards, pictures = [], {b: [] for b in BUCKETS}, 0
    for task in chosen:
        entry, tiles = dict(id=task["id"], bucket=task["bucket"], text=task["text"]), []
        for key, label, _ in MODELS:
            passed, words = verdict(rows[key][task["id"]])
            file, why = f"pictures/{task['id']}_{key}.jpg", ""
            try:
                render(parse_spec(answers[key][task["id"]]["greedy"]), menagerie, out / file)
                pictures += 1
            except SpecError as error:
                file, why = "", f"the answer is not a valid spec ({error.reason.replace('_', ' ')})"
            except Exception as error:      # a spec the compiler refuses still gets a tile
                file, why = "", f"the scene could not be built ({type(error).__name__})"
            entry[key] = dict(passed=passed, verdict=words, picture=file or None, no_scene=why or None)
            body = f'<img src="{file}" alt="{html.escape(label)} scene" loading="lazy">' if file else f'<div class="none">no scene: {html.escape(why)}</div>'
            tiles.append(f'<figure>{body}<figcaption><b>{html.escape(label)}</b> <span class="{"ok" if passed else "bad"}">{html.escape(words)}</span></figcaption></figure>')
        index.append(entry)
        cards[task["bucket"]].append(f'<div class="card"><p class="task">&ldquo;{html.escape(task["text"])}&rdquo; <span class="id">{task["id"]}</span></p><div class="pair">{"".join(tiles)}</div></div>')
    # The four clips: the same four tasks as scenespec/media, in the scene of the official method (v3u with the self-splice).
    official = json.loads((RESULTS / "self_splice_v3u_picks.json").read_text())[OFFICIAL]
    by_id = {t["id"]: t for t in tasks}
    clips, clip_html = [], []
    for old in json.loads((Path(__file__).parents[1] / "media" / "index.json").read_text())["clips"]:
        task = by_id[old["id"]]
        checks, frames = clip(parse_spec(official[task["id"]]), task["contract"]["relation"], menagerie, out / old["file"])
        clips.append(dict(file=old["file"], id=task["id"], text=task["text"], stage4_checks=checks, frames=frames, same_answer_as_v3u_alone=official[task["id"]] == answers["v3u"][task["id"]]["greedy"]))
        done = "the arm completes the task" if all(checks.values()) else "the arm does not complete the task (" + ", ".join(k.replace("_", " ") for k, v in checks.items() if not v) + ")"
        clip_html.append(f'<figure><video src="{old["file"]}" controls muted loop preload="metadata" width="{WIDTH}"></video><figcaption>&ldquo;{html.escape(task["text"])}&rdquo; '
                         f'<span class="id">{task["id"]}</span><br>the scripted arm in the official method\'s scene (v3u with the self-splice): {done}; <a href="{old["file"]}">open the file</a> if it does not play here</figcaption></figure>')
    counts = {key: sum(rows[key][t["id"]]["passed"] is True for t in chosen) for key, _, _ in MODELS}
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene gallery</title>
<style>
:root {{ --bg: #fafaf7; --fg: #1d1d1b; --muted: #6b6b66; --line: #d9d9d2; --ok: #1f6f3d; --bad: #a3271e; --card: #ffffff; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #17181a; --fg: #ececea; --muted: #a0a09a; --line: #34363a; --ok: #6fcf8f; --bad: #f08a80; --card: #1f2023; }} }}
body {{ background: var(--bg); color: var(--fg); font: 16px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1060px; padding: 24px 16px 48px; }}
h1 {{ font-size: 1.6rem; margin: 0 0 4px; }} h2 {{ font-size: 1.2rem; margin: 36px 0 10px; border-bottom: 1px solid var(--line); padding-bottom: 4px; }}
p.note {{ color: var(--muted); margin: 4px 0 0; }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px; margin: 0 0 14px; }}
.task {{ margin: 0 0 8px; font-weight: 600; }} .id {{ color: var(--muted); font-weight: 400; font-size: .8rem; }}
.pair {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }}
figure {{ margin: 0; }} img, video {{ width: 100%; height: auto; border-radius: 4px; display: block; background: #000; }}
.none {{ aspect-ratio: 4 / 3; display: flex; align-items: center; justify-content: center; text-align: center; padding: 12px; border: 1px dashed var(--line); border-radius: 4px; color: var(--muted); }}
figcaption {{ font-size: .9rem; margin-top: 6px; }} .ok {{ color: var(--ok); }} .bad {{ color: var(--bad); }}
.clips {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
.scroll {{ overflow-x: auto; }} table {{ border-collapse: collapse; font-size: .9rem; }} th, td {{ border: 1px solid var(--line); padding: 4px 8px; text-align: left; white-space: nowrap; }}
</style></head><body>
<h1>Scenes from robot task labels: base Gemma beside tuned v3u</h1>
<p class="note">Private draft. Dev tasks only; the frozen test set has not been scored. Each scene is built by the fixed compiler from the model's one greedy answer.
The verdict is the checker's, stages 1 to 3, size tolerance zero.</p>
<p class="note">How the 24 tasks were picked: the 182 dev tasks in order of the SHA-256 of &ldquo;gallery_v0:&lt;task id&gt;&rdquo;, the first 8 of each bucket. The outcome played no part.
Of these 24, base Gemma passes {counts["base"]} and v3u passes {counts["v3u"]}.</p>
{"".join(f"<h2>{label} (8 tasks)</h2>" + "".join(cards[bucket]) for bucket, label in BUCKETS.items())}
<h2>Clips</h2>
<div class="clips">{"".join(clip_html)}</div>
<h2>Dev results</h2>
<p class="note">Tasks passed, one greedy answer, stages 1 to 3. Dev numbers only; test numbers are blank until the test set is scored once, at the end.</p>
<div class="scroll">{dev_table()}</div>
</body></html>
"""
    (out / "index.html").write_text(page)
    (out / "index.json").write_text(json.dumps(dict(rule='dev_v0 tasks in order of the SHA-256 of "gallery_v0:<task id>", the first 8 of each bucket; the outcome plays no part',
                                                      answers={key: file for key, _, file in MODELS}, passed_of_24=counts, tiles_with_a_picture=pictures, tasks=index, clips=clips), indent=1) + "\n")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(json.dumps(dict(tasks=len(chosen), tiles_with_a_picture=pictures, passed_of_24=counts, bytes=size, largest=max((f.stat().st_size, f.name) for f in out.rglob("*") if f.is_file()))))


if __name__ == "__main__":
    main()
