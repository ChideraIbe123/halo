"""Wording check: two new sentences for each dev task, written by the teacher, same object phrase, target phrase and
relation, another sentence form. Paid: one OpenAI call per 10 tasks; answers are cached.

A rewording is kept only if a rule accepts it: the object phrase and the target phrase appear word for word, the
target phrase follows a word of the task's relation ("in": in, into, inside, within; "on": on, onto, on top of,
atop), and the sentence differs from the original. Failures are asked again, up to four rounds.
The new tasks keep the original contract and names; `original_text` holds the dev sentence, which the scorer uses
for its support test, so only the wording the model reads changes.

    python -m scenespec.tasks.build_rewordings --model gpt-6.2-sol --cache <file outside the repo> --out scenespec/data/dev_reworded_v0.jsonl
"""
import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.sizes.read_pages import ask

DATA = Path(__file__).parents[1] / "data"
RELATION = {"in": r"(?:in|into|inside|within)", "on": r"(?:on|onto|on top of|atop)"}
PROMPT = """Rewrite robot task sentences. For each task below, write 2 new sentences that ask for the same thing in a different sentence form: a question, a polite request, a passive sentence, or another verb. The two must differ from each other and from the original.

Rules for every new sentence:
- Keep the object phrase and the target phrase exactly as given, word for word.
- Keep the relation: for "in" the object goes in, into or inside the target; for "on" it goes on, onto or on top of the target. The relation word must come directly before the target phrase (an article in between is fine).
- One sentence, nothing else about the scene, no sizes, no extra objects.

Answer with one JSON object: {{"items": [{{"id": "...", "sentences": ["...", "..."]}}]}} with one entry per task, in the same order.

{tasks}"""


def accepted(sentence, task):
    text, c = " ".join(sentence.lower().split()), task["contract"]
    target = re.escape(c["target"].lower())
    return (re.search(rf"\b{re.escape(c['object'].lower())}\b", text) is not None and re.search(rf"\b{RELATION[c['relation']]} (?:the |a |an |that |this )?{target}\b", text) is not None
            and text.rstrip("?.! ") != " ".join(task["text"].lower().split()).rstrip("?.! "))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("model", "cache", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    key = os.environ["OPENAI_API_KEY"]
    tasks = [json.loads(line) for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    cache = Path(args.cache).expanduser()
    kept = json.loads(cache.read_text()) if cache.exists() else {}
    usd, rounds = 0.0, []
    for round_number in range(4):
        todo = [t for t in tasks if len(kept.get(t["id"], [])) < 2]
        if not todo:
            break

        def write(batch):
            answer, usage = ask(key, args.model, PROMPT.format(tasks="\n".join(
                f'- id: {t["id"]} | original: "{t["text"]}" | object phrase: "{t["contract"]["object"]}" | target phrase: "{t["contract"]["target"]}" | relation: {t["contract"]["relation"]}' for t in batch)))
            try:
                items = {item["id"]: item["sentences"] for item in json.loads(answer)["items"]}
            except (ValueError, KeyError, TypeError):
                items = {}
            return items, (usage["prompt_tokens"] * 2 + usage["completion_tokens"] * 10) / 1e6

        with ThreadPoolExecutor(6) as pool:
            results = list(pool.map(write, [todo[k: k + 10] for k in range(0, len(todo), 10)]))
        by_id, offered, good = {t["id"]: t for t in todo}, 0, 0
        for items, cost in results:
            usd += cost
            for task_id, sentences in items.items():
                if task_id not in by_id or not isinstance(sentences, list):
                    continue
                for sentence in sentences:
                    offered += 1
                    have = kept.setdefault(task_id, [])
                    if isinstance(sentence, str) and len(have) < 2 and accepted(sentence, by_id[task_id]) and sentence.strip() not in have:
                        have.append(sentence.strip())
                        good += 1
        rounds.append(dict(round=round_number + 1, tasks_asked=len(todo), sentences_offered=offered, accepted=good))
        cache.write_text(json.dumps(kept))
    rows = [dict(t, id=f'{t["id"]}__r{k + 1}', text=sentence, original_text=t["text"], original_id=t["id"]) for t in tasks for k, sentence in enumerate(kept.get(t["id"], [])[:2])]
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(dict(tasks=len(tasks), rewordings=len(rows), tasks_with_two=sum(len(kept.get(t["id"], [])) >= 2 for t in tasks), rounds=rounds, usd_this_run=round(usd, 2))))
    for r in rows[:6]:
        print(r["original_text"], "->", r["text"])


if __name__ == "__main__":
    main()
