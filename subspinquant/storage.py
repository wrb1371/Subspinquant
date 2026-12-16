import hashlib
import os

import torch


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_id(model):
    weights = sorted(model.glob("model*.safetensors")) or sorted(model.glob("pytorch_model*.bin"))
    if not weights:
        raise FileNotFoundError(f"Missing local model weights in {model}")
    files = [model / "config.json", *weights]
    return {p.name: digest(p) for p in files}
