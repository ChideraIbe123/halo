"""The neighbors donor of the five donor vote (DECISIONS.md, 2026-12-05): for an object name that is not in the
training list, the 8 nearest names of the size table by a small public embedding model on CPU, and the size
question with those names and their typical sizes in front. The table holds no eval name and is not a size
reference of any eval set. Written once on 2026-12-05, before any score of it existed; not tuned.
"""
import json
import statistics
from pathlib import Path

from scenespec.prompt import SIZE_QUESTION

TABLE = Path(__file__).parent / "data" / "size_table_v1.json"
EMBEDDER, EMBEDDER_REVISION = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
NEIGHBORS = 8
NEIGHBORS_QUESTION = """Typical real-life sizes of some other objects, for comparison (length x width x height in centimetres):
{lines}

""" + SIZE_QUESTION


def load_table(path=TABLE):
    """{name: typical size in cm, three extents sorted smallest to largest}."""
    return {name: entry["typical_cm"] for name, entry in json.loads(Path(path).read_text())["names"].items()}


def embed(texts, batch=256):
    """Unit vectors (a float32 tensor on CPU) of the texts: mean pooling over the embedding model's last layer."""
    import torch      # noqa: PLC0415 - only the generation path needs torch
    from huggingface_hub import snapshot_download      # noqa: PLC0415
    from transformers import AutoModel, AutoTokenizer      # noqa: PLC0415

    path = snapshot_download(EMBEDDER, revision=EMBEDDER_REVISION, allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"])
    tokenizer, model = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path, dtype=torch.float32).eval()
    out = []
    for first in range(0, len(texts), batch):
        encoded = tokenizer(texts[first: first + batch], padding=True, truncation=True, max_length=32, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        out.append(torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1))
    return torch.cat(out)


def nearest(phrases, table, k=NEIGHBORS):
    """{phrase: [(table name, typical size in cm)] nearest first} for object phrases as the task's contract writes them."""
    names, unique = sorted(table), sorted(set(phrases))
    vectors = embed(names + unique)
    scores = vectors[len(names):] @ vectors[: len(names)].T
    order = scores.argsort(dim=1, descending=True, stable=True)[:, :k].tolist()
    return {phrase: [(names[j], table[names[j]]) for j in row] for phrase, row in zip(unique, order)}


def build_neighbors_question(object_phrase, neighbors):
    lines = "\n".join(f"- {name}: {' x '.join(f'{round(v, 1):g}' for v in sorted(size, reverse=True))} cm" for name, size in neighbors)
    return NEIGHBORS_QUESTION.format(lines=lines, object=object_phrase)


def neighbors_median(neighbors):
    """The reference row with no model: per rank, the median of the neighbors' typical sizes, in metres, sorted."""
    return [round(statistics.median(size[k] for _, size in neighbors) / 100.0, 4) for k in range(3)]
