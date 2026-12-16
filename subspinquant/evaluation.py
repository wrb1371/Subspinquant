import math

import torch

from .data import tokens


@torch.inference_mode()
def perplexity(graph, ids, length=2048):
    count = ids.numel() // length
    if not count:
        raise ValueError("Expected at least one complete window")
    total = 0.0
    for window in ids[: count * length].view(count, length):
        x = window[None].cuda()
        h = graph.hidden(x)
        for start in range(0, length - 1, 128):
            stop = min(start + 128, length - 1)
            logits = graph.lm_head(h[:, start:stop]).float()
            total += float(
                torch.nn.functional.cross_entropy(
                    logits[0], x[0, start + 1 : stop + 1], reduction="sum"
                )
            )
    return math.exp(total / (count * (length - 1)))


def tokenizer_for(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model), local_files_only=True, use_fast=False)


def evaluate(graph, args):
    if args.test:
        print("WikiText-2 PPL", perplexity(graph, tokens(args.model, args.test)))
    if args.tasks:
        from .tasks import score_tasks

        score_tasks(graph, tokenizer_for(args.model), args.tasks, args.batch_size)


@torch.inference_mode()
def generate(graph, args):
    tokenizer = tokenizer_for(args.model)
    ids = tokenizer(args.prompt, return_tensors="pt").input_ids.cuda()
    cache = None
    generated = []
    for _ in range(args.tokens):
        output = graph(input_ids=ids, past_key_values=cache, use_cache=True, num_logits_to_keep=1)
        cache = output.past_key_values
        ids = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        if ids.item() == tokenizer.eos_token_id:
            break
        generated.append(ids.item())
    print(tokenizer.decode(generated, skip_special_tokens=True))
