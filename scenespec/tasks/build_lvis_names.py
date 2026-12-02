"""Build the LVIS name list for training by the logged rule (project_logs/DECISIONS.md, 2026-12-02, "Rule for LVIS
names"). Paid: one OpenAI call per 25 names. Standard library only besides the name-pool module; key in OPENAI_API_KEY.

    python -m scenespec.tasks.build_lvis_names --lvis <lvis_v1_categories.py> --model gpt-6.2-sol --out scenespec/data/name_pool_v3_lvis.json
"""
import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.geometry import GRIPPER_MAX_WIDTH_M
from scenespec.sizes.read_pages import ask
from scenespec.tasks.build_name_pool import DATA, blocked_names, why_dropped

BATCH = 25
CATEGORY = re.compile(r"\{'frequency': '(\w)', 'synset': '[^']*', 'synonyms': \[[^\]]*\], 'id': (\d+), 'def': (?:'((?:[^'\\]|\\.)*)'|\"([^\"]*)\"), 'name': '([^']*)'")
PROMPT = """For each named thing below, with its dictionary definition, say whether a typical one is a single solid object that keeps its shape (not a liquid, a powder, a pile, a living animal or person, a piece of clothing or cloth, a building or vehicle part fixed in place), and guess the size of a typical one.

Answer with one JSON object: {{"items": [{{"name": "...", "single_solid_object": true or false, "smallest_cm": [low, high], "middle_cm": [low, high], "largest_cm": [low, high]}}]}}
with one entry per name, in the same order. The three sizes are the extents of the box that encloses a typical one, sorted smallest to largest, each as a low-to-high range in centimetres. These are your best guesses.

{names}"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lvis", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    key = os.environ["OPENAI_API_KEY"]
    referenced, blocked = set(json.loads((DATA / "sizes_v3_reviewed.json").read_text())["objects"]), blocked_names()
    taken = {p["name"] for p in json.loads((DATA / "name_pool_v3.json").read_text())["names"]}
    order = {"f": 0, "c": 1, "r": 2}
    candidates, dropped = [], {}
    for frequency, number, d1, d2, name in CATEGORY.findall(Path(args.lvis).read_text()):
        if "_" in name or "(" in name:
            continue
        reason = "in name_pool_v3" if name in taken else why_dropped(name, blocked, referenced)
        if reason:
            dropped[name] = reason
        else:
            candidates.append(dict(name=name, frequency=frequency, id=int(number), definition=d1 or d2))
    candidates.sort(key=lambda c: (order[c["frequency"]], c["id"]))
    batches = [candidates[k: k + BATCH] for k in range(0, len(candidates), BATCH)]
    usage_total = dict(prompt_tokens=0, completion_tokens=0)

    def judge(batch):
        answer, usage = ask(key, args.model, PROMPT.format(names="\n".join(f"- {c['name']}: {c['definition']}" for c in batch)))
        for k in usage_total:
            usage_total[k] += usage[k]
        return {item["name"]: item for item in json.loads(answer)["items"]}

    with ThreadPoolExecutor(6) as pool:
        judged = {}
        for result in pool.map(judge, batches):
            judged.update(result)
    kept = []
    for c in candidates:
        guess = judged.get(c["name"])
        c["sol"] = guess
        ok = bool(guess) and guess.get("single_solid_object") is True and isinstance(guess.get("middle_cm"), list) and sum(guess["middle_cm"]) / 2 / 100 <= GRIPPER_MAX_WIDTH_M
        c["kept"] = ok
        kept += [c] if ok else []
    out = dict(name="name_pool_v3_lvis", rule="project_logs/DECISIONS.md, 2026-12-02, Rule for LVIS names", model=f"openai: {args.model}",
               counts=dict(single_word_categories=len(candidates) + len(dropped), dropped_by_exclusion_rule=len(dropped), judged=len(candidates), not_answered=sum(c["sol"] is None for c in candidates),
                           kept=len(kept)), usage=usage_total, names=candidates, dropped=dropped)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["counts"]), json.dumps(usage_total))
    print([c["name"] for c in kept])


if __name__ == "__main__":
    main()
