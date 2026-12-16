import random

import torch


def tokens(model, parquet, default=True):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    text = "\n\n".join(pq.read_table(parquet, columns=["text"]).column("text").to_pylist())
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, use_fast=False)
    return torch.tensor(
        tokenizer(text, **({} if default else {"add_special_tokens": False}))["input_ids"],
        dtype=torch.long,
    )


def windows(ids, size, count, seed):
    if len(ids) <= size:
        raise ValueError("Text is shorter than the requested calibration window")
    rng = random.Random(seed)
    starts = [rng.randint(0, len(ids) - size - 1) for _ in range(count)]
    return torch.stack([ids[i : i + size] for i in starts])


def calibration(args):
    seed = 17 + args.seed
    count = args.steps * args.accum
    train = windows(tokens(args.model, args.train, False), args.length, count, seed)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    gptq = windows(tokens(args.model, args.train), args.length, args.gptq_samples, 0)
    return train, order, gptq
