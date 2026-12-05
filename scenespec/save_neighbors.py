"""Generation only: the neighbors donor (scenespec/neighbors.py) for the tasks of a task file whose object name is not
in the training list. Base Gemma, thinking off, the direct donor's token limit and batch size. No size reference of
an eval set is read; the size table holds no eval name.

    python -m scenespec.save_neighbors --data <tasks.jsonl> --out <answers.json>
"""
import argparse
import json
import time
from pathlib import Path

from scenespec.eval import DATA, DONOR_BATCH, DONOR_DIRECT_TOKENS, MODEL, REVISION
from scenespec.neighbors import build_neighbors_question, load_table, nearest, neighbors_median


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch      # noqa: PLC0415
    from huggingface_hub import snapshot_download      # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer      # noqa: PLC0415

    names = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    todo = [t for t in (json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()) if t["object_name"] not in names]
    clock, seconds = time.time(), {}
    near = nearest([t["contract"]["object"] for t in todo], load_table())
    seconds["neighbors"], clock = round(time.time() - clock, 1), time.time()
    path = snapshot_download(MODEL, revision=REVISION)
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa").eval()
    seconds["load"], clock = round(time.time() - clock, 1), time.time()
    chats = [[{"role": "user", "content": build_neighbors_question(t["contract"]["object"], near[t["contract"]["object"]])}] for t in todo]
    texts = []
    for first in range(0, len(chats), DONOR_BATCH):
        encoded = tokenizer.apply_chat_template(chats[first: first + DONOR_BATCH], add_generation_prompt=True, enable_thinking=False, padding=True, return_tensors="pt", return_dict=True).to(model.device)
        width = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            rows = model.generate(**encoded, max_new_tokens=DONOR_DIRECT_TOKENS, do_sample=False)
        texts += [tokenizer.decode(row[width:], skip_special_tokens=True).strip() for row in rows]
    seconds["answers"] = round(time.time() - clock, 1)
    out = {t["id"]: dict(size_neighbors=text, neighbors=[[name, size] for name, size in near[t["contract"]["object"]]], neighbors_median_m=neighbors_median(near[t["contract"]["object"]])) for t, text in zip(todo, texts)}
    Path(args.out).write_text(json.dumps(dict(data=args.data, tasks=len(todo), seconds=seconds, prompt_example=chats[0][0]["content"] if chats else None, outputs=out), indent=1) + "\n")
    print(json.dumps(dict(tasks=len(todo), seconds=seconds)))


if __name__ == "__main__":
    main()
