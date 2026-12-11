"""First test of the orchestrator idea: how varied are a frontier model's expansions of one robot task?

Mode A, enumerate: the model writes 500 scene-variation prompts itself. A cheaper model then tags each prompt with
the conditions it sets, so the two modes can be counted the same way.
Mode B, plan: the model writes the factors and their values; code samples 500 cases from them.

    cd sim-probes && OPENAI_API_KEY=... python3 orchestrator/expand_test.py

Writes orchestrator/results/expand_test.json. The key is read from the environment and never printed.
"""
import collections
import json
import math
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.llm import ask  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE, LEDGER, CAP = HERE / "cache", HERE / "results" / "ledger.json", 3.5
N = 500
TASKS = {"marker_in_mug": "put the marker in the mug", "spoon_on_plate": "place the spoon on the plate"}
CONTEXT = """A robot arm (a Franka Panda with a parallel gripper) works at a table in a physics simulator. The task is:

"{task}"

We want to test a robot policy on this one task under many different scene conditions."""
ENUMERATE = CONTEXT + """ Write {n} variations of the scene setup. Each variation keeps the task the same and changes the conditions: for example where the objects start, how they are turned, the lighting, other objects on the table, the size or look of the objects, the table surface, the camera. Make the {n} as different from one another as is useful for testing.

Answer with one JSON array of exactly {n} strings and nothing else. Each string is one sentence: the task instruction together with this variation's conditions, written for a model that will build the scene."""
PLAN = CONTEXT + """ Several hundred scenes will be built that all differ from one another. Do not write the scenes. Write the plan that code will sample them from: the factors that should vary and the values each can take.

Answer with one JSON object and nothing else, in this form:
{{"factors": [{{"name": "short_name", "what_it_changes": "one phrase", "type": "choice", "values": ["...", "..."]}},
             {{"name": "short_name", "what_it_changes": "one phrase", "type": "range", "low": 0.0, "high": 1.0, "unit": "..."}}],
 "rules": ["a constraint the sampling must respect, in plain words"]}}
Give every factor that is useful for testing a policy on this task, with enough values or a wide enough range that several hundred sampled scenes are all different."""
TAG = """Below are numbered scene descriptions for one robot task ("{task}"). For each one, list the conditions it sets as short factor and value pairs.

Use these factor names where they apply, and "other" for anything else: object_position, object_orientation, target_position, target_orientation, lighting, distractors, object_size, object_appearance, target_size, target_appearance, table_surface, camera, robot_start, physics.
Write each value as a short lowercase phrase, and write the same condition the same way every time it appears.

Answer with one JSON array and nothing else: one object per description, in order, each of the form {{"n": number, "f": {{"factor": "value"}}}}.

{lines}"""
STOP = set("a an the of to in on at and or with is are its it this that for from by as be near next beside while which under over into onto".split())


def call(prompt, model="gpt-6.2-astra", effort="xhigh", max_tokens=32000):
    return ask([{"role": "user", "content": prompt}], cache_dir=str(CACHE), ledger=str(LEDGER), cap_dollars=CAP, model=model, effort=effort, max_tokens=max_tokens, timeout=900)


def read_items(text, opener):
    """Every complete JSON value inside the first array of the reply, even when the reply was cut off."""
    start = text.find("[")
    if start < 0:
        return []
    decoder, items, pos = json.JSONDecoder(), [], start + 1
    while True:
        while pos < len(text) and text[pos] in " \n\r\t,":
            pos += 1
        if pos >= len(text) or text[pos] != opener:
            return items
        try:
            value, pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            return items
        items.append(value)


def words(text, drop):
    return [w for w in re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split() if w not in STOP and w not in drop]


def entropy_share(counter):
    """Entropy of a value distribution as a share of the most it could be for that many values (1.0 = even)."""
    total, k = sum(counter.values()), len(counter)
    if k < 2:
        return 0.0
    return -sum(c / total * math.log(c / total) for c in counter.values()) / math.log(k)


def text_stats(prompts, task):
    drop = set(words(task, set()))
    bags = [set(words(p, drop)) for p in prompts]
    exact = len(prompts) - len({" ".join(sorted(b)) for b in bags})
    near, seen, new_words = 0, set(), []
    for i, bag in enumerate(bags):
        if any(len(bag | other) and len(bag & other) / len(bag | other) >= 0.8 for other in bags[:i]):
            near += 1
    for first in range(0, len(bags), 100):
        block = set().union(*bags[first: first + 100]) if bags[first: first + 100] else set()
        new_words.append(len(block - seen))
        seen |= block
    return dict(prompts=len(prompts), same_words_as_an_earlier_one=exact, near_copy_of_an_earlier_one=near, distinct_words=len(seen), new_words_per_100=new_words,
                words_per_prompt=round(sum(len(p.split()) for p in prompts) / max(len(prompts), 1), 1))


def factor_stats(rows):
    """rows: one {factor: value} per case."""
    per, signatures, pairs_seen, new_pairs = collections.defaultdict(collections.Counter), collections.Counter(), set(), []
    for row in rows:
        clean = {str(k).strip().lower(): str(v).strip().lower() for k, v in row.items()}
        for factor, value in clean.items():
            per[factor][value] += 1
        signatures[tuple(sorted(clean.items()))] += 1
    for first in range(0, len(rows), 100):
        block = {(str(k).strip().lower(), str(v).strip().lower()) for row in rows[first: first + 100] for k, v in row.items()}
        new_pairs.append(len(block - pairs_seen))
        pairs_seen |= block
    table = {f: dict(cases=sum(c.values()), distinct_values=len(c), top_value=c.most_common(1)[0][0], top_share=round(c.most_common(1)[0][1] / sum(c.values()), 2),
                     evenness=round(entropy_share(c), 2)) for f, c in sorted(per.items(), key=lambda kv: -sum(kv[1].values()))}
    return dict(cases=len(rows), factors_per_case=round(sum(len(r) for r in rows) / max(len(rows), 1), 2), distinct_settings=len(signatures),
                repeated_settings=len(rows) - len(signatures), new_factor_value_pairs_per_100=new_pairs, factors=table)


def sample_plan(plan, n, seed):
    rng, rows = random.Random(seed), []
    for _ in range(n):
        row = {}
        for factor in plan.get("factors", []):
            if factor.get("type") == "range" and isinstance(factor.get("low"), (int, float)) and isinstance(factor.get("high"), (int, float)):
                row[factor["name"]] = f"{rng.uniform(factor['low'], factor['high']):.3g} {factor.get('unit', '')}".strip()
            elif factor.get("values"):
                row[factor["name"]] = str(rng.choice(factor["values"]))
        rows.append(row)
    return rows


def run_task(key, task):
    out = dict(task=task)
    a = call(ENUMERATE.format(task=task, n=N), max_tokens=40000)
    prompts = [p for p in read_items(a["text"], '"') if isinstance(p, str)]
    out["enumerate"] = dict(seconds=a["seconds"], dollars=a["dollars"], usage=a["usage"], asked=N, returned=len(prompts), reply_ends_cleanly=a["text"].rstrip().endswith("]"),
                            text=text_stats(prompts, task), prompts=prompts)
    tags = []
    for first in range(0, len(prompts), 250):          # two tagging calls of 250, so no reply runs out of room
        lines = "\n".join(f"{first + k + 1}. {p}" for k, p in enumerate(prompts[first: first + 250]))
        t = call(TAG.format(task=task, lines=lines), model="gpt-6.2-sol", effort="default", max_tokens=32000)
        tags += [row.get("f", {}) for row in read_items(t["text"], "{") if isinstance(row, dict) and isinstance(row.get("f"), dict)]
        out["enumerate"].setdefault("tag_dollars", 0.0)
        out["enumerate"]["tag_dollars"] = round(out["enumerate"]["tag_dollars"] + t["dollars"], 4)
    out["enumerate"]["tagged"] = len(tags)
    out["enumerate"]["factors"] = factor_stats(tags)
    out["enumerate"]["tags"] = tags
    b = call(PLAN.format(task=task))
    try:
        plan = json.loads(b["text"][b["text"].find("{"): b["text"].rfind("}") + 1])
    except json.JSONDecodeError:
        plan = {}
    choices = [len(f.get("values", [])) for f in plan.get("factors", []) if f.get("type") != "range" and f.get("values")]
    rows = sample_plan(plan, N, seed=20261209)
    out["plan"] = dict(seconds=b["seconds"], dollars=b["dollars"], usage=b["usage"], factors_listed=len(plan.get("factors", [])), choice_factors=len(choices),
                       range_factors=sum(f.get("type") == "range" for f in plan.get("factors", [])), choice_combinations=math.prod(choices) if choices else 0,
                       rules=plan.get("rules", []), plan=plan, sampled=factor_stats(rows), example_cases=rows[:3])
    return key, out


def main():
    with ThreadPoolExecutor(len(TASKS)) as pool:
        results = dict(pool.map(lambda kv: run_task(*kv), TASKS.items()))
    (HERE / "results" / "expand_test.json").write_text(json.dumps(results, indent=1) + "\n")
    for key, r in results.items():
        e, p = r["enumerate"], r["plan"]
        print(f"\n=== {r['task']} ===")
        print(f"A enumerate: returned {e['returned']} of {e['asked']} (clean end: {e['reply_ends_cleanly']}) | {e['seconds']} s | ${e['dollars']:.2f} + ${e['tag_dollars']:.2f} tagging | reasoning tokens {e['usage'].get('reasoning_tokens')}")
        print("   text:", {k: v for k, v in e["text"].items()})
        f = e["factors"]
        print(f"   tagged {e['tagged']} | factors per case {f['factors_per_case']} | distinct settings {f['distinct_settings']} | new factor-value pairs per 100: {f['new_factor_value_pairs_per_100']}")
        for name, s in list(f["factors"].items())[:14]:
            print(f"      {name:20} cases {s['cases']:3} | distinct values {s['distinct_values']:3} | top '{s['top_value'][:34]}' {s['top_share']:.2f} | evenness {s['evenness']}")
        print(f"B plan: {p['factors_listed']} factors ({p['choice_factors']} choice, {p['range_factors']} range) | choice combinations {p['choice_combinations']:,} | {p['seconds']} s | ${p['dollars']:.2f} | rules {len(p['rules'])}")
        s = p["sampled"]
        print(f"   sampled {s['cases']} | distinct settings {s['distinct_settings']} | factors per case {s['factors_per_case']}")
        for name, st in list(s["factors"].items())[:30]:
            print(f"      {name:28} distinct values {st['distinct_values']:3} | evenness {st['evenness']}")
    print("\nledger:", json.loads(LEDGER.read_text()))


if __name__ == "__main__":
    main()
