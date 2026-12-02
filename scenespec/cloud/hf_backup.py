"""Back up a trained adapter (from the Modal volume) and its training set to PRIVATE HuggingFace repos.

It uploads to HuggingFace: run it only when the participant says so. Repos are created private.

    modal run scenespec/cloud/hf_backup.py --adapter /mnt/halo/checkpoints/gemma-sft-v1/checkpoint-1209 --model-repo scenespec-gemma4-26b-a4b-lora-v1 \
        --data scenespec/data/sft_v1.jsonl scenespec/data/sft_v1_verified.jsonl --dataset-repo scenespec-sft-v1 --card scenespec/results/gemma_sft_v1_backup_card.json
"""
import json
from pathlib import Path

import modal

APP_NAME = "hf-backup"
MOUNT = "/mnt/halo"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "chat_template.jinja", "tokenizer_config.json", "trainer_state.json")

app = modal.App(APP_NAME)
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(image=image, cpu=2, volumes={MOUNT: volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=15 * 60, retries=0)
def backup(adapter: str, model_repo: str, dataset_repo: str, files: dict[str, str], card: str) -> dict:
    from huggingface_hub import HfApi      # noqa: PLC0415 - exists only inside the image

    api = HfApi()
    user = api.whoami()["name"]
    out = {}
    model_id, dataset_id = f"{user}/{model_repo}", f"{user}/{dataset_repo}"
    api.create_repo(model_id, private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="training_record.json", repo_id=model_id)
    for name in ADAPTER_FILES:
        if (Path(adapter) / name).exists():
            out[name] = api.upload_file(path_or_fileobj=str(Path(adapter) / name), path_in_repo=name, repo_id=model_id).oid
    api.create_repo(dataset_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="training_record.json", repo_id=dataset_id, repo_type="dataset")
    for name, text in files.items():
        out[name] = api.upload_file(path_or_fileobj=text.encode(), path_in_repo=name, repo_id=dataset_id, repo_type="dataset").oid
    return dict(model_repo=model_id, model_private=api.model_info(model_id).private, model_commit=api.model_info(model_id).sha,
                dataset_repo=dataset_id, dataset_private=api.dataset_info(dataset_id).private, dataset_commit=api.dataset_info(dataset_id).sha, uploads=out)


@app.local_entrypoint()
def main(adapter: str, model_repo: str, dataset_repo: str, data: str, card: str, out: str):
    files = {Path(p).name: Path(p).read_text() for p in data.split(",")}
    # a deadline on our side as well: a container that cannot start is otherwise restarted for as long as we wait
    result = backup.spawn(adapter, model_repo, dataset_repo, files, Path(card).read_text()).get(timeout=10 * 60)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
