"""Held-out set v1, step 2: size references made without Gemma. Paid (OpenAI); answers are cached outside the repo.

For each name the frontier model (gpt-6.2-astra, reasoning effort xhigh) is asked five separate times, one name per
call, for a low and a high on each of the three sorted extents of one typical household item of that name, with a
one line reason. A name is kept when at least four of the five ranges overlap on every extent: some group of four
or five estimates has, on each extent, a value inside all of the group's ranges. The group is all five when they
agree, else the group of four with the narrowest proposed range. The proposed range per extent runs from the
second lowest low to the second highest high among the group's estimates. Nothing is scored here.

    python -m scenespec.sizes.heldout_refs_v1 --names scenespec/data/heldout_v1_names.json --cache ~/Documents/Halo-Competition/heldout_v1/estimates.jsonl --cap 60 [--limit 10] --out scenespec/data/heldout_v1_estimates.json
"""
import argparse
import itertools
import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.teacher.paid import OverCap, chat, spent

MODEL, EFFORT, BUDGET, ASKS = "gpt-6.2-astra", "xhigh", "heldout_v1", 5
KEYS = ("smallest_cm", "middle_cm", "largest_cm")
PROMPT = """Object: {phrase}
Meaning: {definition}

Think of one typical household item of this name, in this meaning, the kind a person would have at home. Give the size of the box that just encloses it: its three extents sorted from smallest to largest. For each extent give a low and a high in centimetres that cover typical items of this kind, not unusual ones. Add a one line reason.

Answer with one JSON object: {{"smallest_cm": [low, high], "middle_cm": [low, high], "largest_cm": [low, high], "reason": "..."}}"""


def readable(answer):
    try:
        spans = [[float(v) for v in answer[k]] for k in KEYS]
    except (KeyError, TypeError, ValueError):
        return None
    if any(len(s) != 2 or not 0 < s[0] <= s[1] for s in spans):
        return None
    return dict(spans=spans, reason=str(answer.get("reason", ""))[:300])


def agree(group):
    return all(max(e["spans"][k][0] for e in group) <= min(e["spans"][k][1] for e in group) for k in range(3))


def proposed(group):
    return [[sorted(e["spans"][k][0] for e in group)[1], sorted(e["spans"][k][1] for e in group)[-2]] for k in range(3)]


def decide(estimates):
    """(indices of the agreeing group, proposed range) or (None, None)."""
    if len(estimates) == ASKS and agree(estimates):
        return list(range(ASKS)), proposed(estimates)
    best = None
    for idx in itertools.combinations(range(len(estimates)), ASKS - 1):
        group = [estimates[i] for i in idx]
        if agree(group):
            span = proposed(group)
            width = sum(math.log(hi / lo) for lo, hi in span)
            if best is None or width < best[0]:
                best = (width, list(idx), span)
    return (best[1], best[2]) if best else (None, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("names", "cache", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    names = json.loads(Path(args.names).read_text())["names"]
    names = names[: args.limit] if args.limit else names
    cache = Path(args.cache).expanduser()
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            row = json.loads(line)
            done[(row["name"], row["ask"])] = row
    lock = threading.Lock()

    def one(job):
        c, k = job
        if (c["name"], k) in done:
            return
        try:
            text, usd = chat(MODEL, PROMPT.format(phrase=c["phrase"], definition=c["definition"] or "the everyday object of this name"), BUDGET, args.cap, max_tokens=32000, effort=EFFORT)
            answer = json.loads(text)
        except OverCap as error:
            print("cap:", error, flush=True)
            return
        except (RuntimeError, ValueError) as error:
            print("failed:", c["name"], k, str(error)[:160], flush=True)
            return
        row = dict(name=c["name"], ask=k, answer=answer, usd=round(usd, 5))
        with lock:
            done[(c["name"], k)] = row
            with cache.open("a") as f:
                f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(one, [(c, k) for c in names for k in range(ASKS)]))
    rows = []
    for c in names:
        got = [done[(c["name"], k)] for k in range(ASKS) if (c["name"], k) in done]
        estimates = [e for e in (readable(r["answer"]) for r in got) if e]
        group, span = decide(estimates) if len(estimates) >= ASKS - 1 else (None, None)
        rows.append(dict(name=c["name"], phrase=c["phrase"], definition=c["definition"], asked=len(got), readable=len(estimates), estimates_cm=[e["spans"] for e in estimates], reasons=[e["reason"] for e in estimates],
                         agreeing=group, kept=group is not None, proposed_cm=span))
    usd = sum(r["usd"] for r in done.values() if r["name"] in {c["name"] for c in names})
    out = dict(name="heldout_v1_estimates", model=f"openai: {MODEL}", reasoning_effort=EFFORT, asks_per_name=ASKS, prompt=PROMPT, rule="scenespec/sizes/heldout_refs_v1.py",
               counts=dict(names=len(rows), fully_asked=sum(r["asked"] == ASKS for r in rows), kept=sum(r["kept"] for r in rows), kept_with_all_five=sum(r["kept"] and len(r["agreeing"]) == ASKS for r in rows),
                           calls=sum(r["asked"] for r in rows), usd=round(usd, 2), usd_budget_line=round(spent(BUDGET), 2)), names=rows)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["counts"]))


if __name__ == "__main__":
    main()
