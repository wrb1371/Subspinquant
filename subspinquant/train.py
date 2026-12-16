import copy
import math
import random

import torch

from .geometry import apply_subspace
from .model import build_model
from .storage import save
from .upstream import SGDG


class MemorySGDG(SGDG):
    def __init__(self, params, lr):
        super().__init__(params, lr=lr, stiefel=True, momentum=0)

        for group in self.param_groups:
            assert group["momentum"] == 0
            for p in group["params"]:
                self.state[p]["momentum_buffer"] = torch.zeros((), device=p.device, dtype=p.dtype)


@torch.no_grad()
def snapshot(path):
    return {n: p.detach().clone() for n, p in path.named_parameters()}


@torch.no_grad()
def interpolated(path, before, candidate, alpha):
    for n, p in path.named_parameters():
        p.copy_(before[n] + alpha * (candidate[n] - before[n]))


@torch.no_grad()
def iter_bases(path):
    for u, s in path.factors():
        yield apply_subspace(path.anchor, u, s)


@torch.no_grad()
def step_size(path, old):
    values = []
    for a, b in zip(iter_bases(path), iter_bases(old)):
        values.append(float(torch.linalg.vector_norm(a - b) / math.sqrt(a.shape[0])))
    return dict(
        node_relative_F_steps=values,
        basis_RMS=math.sqrt(sum(x * x for x in values) / len(values)),
        basis_max=max(values),
    )


def bounded_update(path, old, optimizer):
    before = snapshot(path)
    old.load_state_dict(path.state_dict())
    optimizer.step()
    candidate = snapshot(path)
    alpha = 1.0
    for _ in range(8):
        actual = step_size(path, old)
        ratio = min(
            1.0, 1e-4 / max(actual["basis_RMS"], 1e-30), 1e-3 / max(actual["basis_max"], 1e-30)
        )
        if ratio >= 0.999:
            return
        alpha *= ratio * 0.99
        interpolated(path, before, candidate, alpha)
    raise RuntimeError("Unable to enforce the node step bound")


def train_stage(args, samples, order, parent=None):
    from .storage import read

    stage = "anchor" if parent is None else "nodes"
    checkpoint = args.output / f"{stage}.pt"
    state = read(checkpoint) if checkpoint.exists() else None
    if state and state["step"] == args.steps:
        return state["parameters"]
    random.seed(args.seed)
    model = build_model(args.model, args.bits, args.seed, args.k, parent)
    named = {n: p for n, p in model.named_parameters() if p.requires_grad}
    params = list(named.values())
    if parent is None:
        lr = 1.5
        optimizer = MemorySGDG(model.rotation_parameters(), lr)
    else:
        lr = 0.001
        optimizer = torch.optim.Adam(params, lr=lr)
        old = copy.deepcopy(model.path).requires_grad_(False)
    start = 0
    if state:
        with torch.no_grad():
            for name, p in named.items():
                p.copy_(state["parameters"][name])
        optimizer.load_state_dict(state["optimizer"])
        random.setstate(state["python"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda"])
        start = state["step"]
        del state
    for step in range(start, args.steps):
        model.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        total = 0.0
        for index in order[step * args.accum : (step + 1) * args.accum]:
            x = samples[index].unsqueeze(0).cuda()
            loss = model(x, labels=x).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite cross entropy")
            (loss / args.accum).backward()
            total += float(loss.detach()) / args.accum
            model.clear_context()
        if any(p.grad is None for p in params):
            raise RuntimeError("A trainable rotation is disconnected")
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if parent is None:
            optimizer.step()
        else:
            bounded_update(model.path, old, optimizer)
        print(f"{stage} {step + 1}/{args.steps} CE {total:.6f}", flush=True)
        if (step + 1) % 10 == 0 or step + 1 == args.steps:
            parameters = {n: p.detach().cpu() for n, p in named.items()}
            save(
                checkpoint,
                dict(
                    step=step + 1,
                    parameters=parameters,
                    optimizer=optimizer.state_dict(),
                    python=random.getstate(),
                    rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),
                ),
            )
    return parameters
