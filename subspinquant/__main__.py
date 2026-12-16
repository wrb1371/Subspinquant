import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(prog="python -m subspinquant")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    evaluate = commands.add_parser("evaluate")
    generate = commands.add_parser("generate")
    for command in (prepare, evaluate, generate):
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--train", type=Path, required=True)
    prepare.add_argument("--bits", type=int, choices=(3, 4), default=3)
    prepare.add_argument("--seed", type=int, default=0)
    prepare.add_argument("--k", type=int, default=16)
    prepare.add_argument("--steps", type=int, default=100)
    prepare.add_argument("--accum", type=int, default=8)
    prepare.add_argument("--length", type=int, default=2048)
    prepare.add_argument("--gptq-samples", type=int, default=128)
    evaluate.add_argument("--test", type=Path)
    evaluate.add_argument("--tasks", type=Path, metavar="PARQUET_DIRECTORY")
    evaluate.add_argument("--batch-size", type=int, default=4)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()
    if args.command == "prepare" and (
        min(args.steps, args.accum, args.gptq_samples, args.k) < 1 or args.length < 2
    ):
        parser.error("Expected positive counts and at least two tokens per window")
    if args.command == "evaluate" and not (args.test or args.tasks):
        parser.error("Provide --test or --tasks")
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    from . import pipeline

    if args.command == "prepare":
        pipeline.prepare(args)
    else:
        from .evaluation import evaluate, generate

        graph = pipeline.restore(args)
        if args.command == "evaluate":
            evaluate(graph, args)
        else:
            generate(graph, args)


if __name__ == "__main__":
    main()
