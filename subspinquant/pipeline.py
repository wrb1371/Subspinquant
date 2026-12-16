import gc
import json

import torch

from .data import calibration
from .storage import digest, model_id, save


def release():
    gc.collect()
    torch.cuda.empty_cache()


def prepare(args):
    from .alignment import collect_moments, fit
    from .deployment import load_deployment
    from .export import export
    from .train import train_stage

    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        k: getattr(args, k)
        for k in ("seed", "steps", "accum", "length", "k", "bits", "gptq_samples")
    }
    config.update(
        model=model_id(args.model),
        train=digest(args.train),
        tokenizer={p.name: digest(p) for p in args.model.glob("tokenizer*") if p.is_file()},
    )
    lock = args.output / "config.json"
    if lock.is_file():
        if json.loads(lock.read_text()) != config:
            raise ValueError("Configuration changed. Use a new output directory.")
    else:
        if any(args.output.iterdir()):
            raise FileExistsError("Expected an empty output directory")
        lock.write_text(json.dumps(config, indent=2))
    folder = args.output / "deployment"
    if (folder / "r3.pt").is_file():
        return
    samples, order, gptq = calibration(args)
    if not (folder / "spec.pt").exists():
        parent = train_stage(args, samples, order)
        release()
        nodes = train_stage(args, samples, order, parent)
        release()
        export(args, gptq, parent, nodes)
        del parent, nodes
        release()
    with torch.no_grad():
        graph = load_deployment(args.model, folder, grouped=False)
        moments = collect_moments(graph, samples[:32, :512])
        save(folder / "r3.pt", fit(moments))


def restore(args):
    from .deployment import load_deployment

    config = json.loads((args.output / "config.json").read_text())
    if config["model"] != model_id(args.model):
        raise ValueError("The base model differs from the one used during calibration")
    return load_deployment(args.model, args.output / "deployment")
