import math
from functools import partial
from types import MethodType

import torch


@torch.no_grad()
def plane(second_moment):
    values, directions = torch.linalg.eigh(second_moment)
    first = directions[:, -1].contiguous()
    constant = torch.ones_like(first) / len(first) ** 0.5
    if first.dot(constant) < 0:
        first = -first
    cosine = first.dot(constant).clamp(-1, 1)
    orthogonal = constant - cosine * first
    sine = orthogonal.norm()
    if sine < 1e-9:
        unit = torch.zeros_like(first)
        unit[first.abs().argmin()] = 1
        orthogonal = unit - unit.dot(first) * first
        columns = torch.stack((first, orthogonal / orthogonal.norm()), dim=-1)
    else:
        columns = torch.stack((first, orthogonal / sine), dim=-1)
    angle = 0.0 if sine < 1e-9 else torch.atan2(sine, cosine)
    return (
        columns,
        angle,
        (values[-1] / values.sum().clamp_min(torch.finfo(values.dtype).tiny)).item(),
    )


def factor(columns, angle, _energy):
    cosine, sine = math.cos(angle), math.sin(angle)
    core = torch.tensor([[cosine, sine], [-sine, cosine]], dtype=torch.float32)
    columns = columns.float()
    return columns @ (core - torch.eye(2)), columns


def fit(gram):

    grouped = [[plane(m) for m in layer] for layer in gram]

    grouped_factors = [
        tuple(torch.stack(items) for items in zip(*(factor(*p) for p in layer), strict=True))
        for layer in grouped
    ]
    return grouped_factors


def grouped_qk(q, k, left, right):
    from .kernels.fast_hadamard_transform import hadamard_transform

    width = q.shape[-1]

    def hadamard(value):
        return (hadamard_transform(value.contiguous().float()) / math.sqrt(width)).to(value.dtype)

    return grouped_update(hadamard(q), hadamard(k), left, right)


def grouped_update(q, k, left, right):
    b, nq, length, width = q.shape
    nk = k.shape[1]
    assert k.shape == (b, nk, length, width) and nq % nk == 0
    assert left.shape[:2] == (nk, width) and left.shape == right.shape

    def update(value):
        values = value.float().reshape(b, nk, -1, length, width).flatten(2, 3)
        moved = values + (values @ left) @ right.transpose(-1, -2)
        return moved.reshape_as(value).to(value.dtype)

    return update(q), update(k)


def collect_moments(model, windows):
    from .backbone import head_width

    width = head_width(model.config)
    groups = model.config.num_key_value_heads
    grams, handles = [], []
    for wrapper, quantizer in zip(wrappers(model), qk_quantizers(model), strict=True):
        assert wrapper.k_groupsize == width and quantizer.groupsize == -1 and not quantizer.sym
        gram = torch.zeros(groups, width, width, device="cuda")
        grams.append(gram)

        def collect(module, args, gram=gram):
            rows = args[0].reshape(groups, -1, width)[:, ::4].float()
            gram.add_(rows.transpose(1, 2) @ rows)

        handles.append(quantizer.register_forward_pre_hook(collect))
    try:
        for ids in windows:
            model.hidden(ids[None].cuda())
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(grams).double().cpu()


def quantize(quantizer, value):
    if quantizer.bits == 16:
        return value
    with torch.no_grad():
        quantizer.find_params(value)
    output = quantizer(value).to(value.dtype)
    quantizer.free()
    return output


def wrappers(model):
    return [
        layer.self_attn.apply_rotary_pos_emb_qk_rotation_wrapper for layer in model.model.layers
    ]


def qk_quantizers(model):
    return [w.k_quantizer for w in wrappers(model)]


def paired_forward(self, *args, **kwargs):
    q, k = self.func(*args, **kwargs)
    q, k = self.compiled_qk(q, k)
    k = quantize(self.k_quantizer, k.reshape(-1, k.shape[-1])).reshape_as(k)
    return q, k


def install_grouped(model, factors):
    from .backbone import head_width
    from .kernels.grouped import apply_grouped

    width = head_width(model.config)
    calc = apply_grouped if width == 128 else grouped_qk
    for w, (left, right) in zip(wrappers(model), factors, strict=True):
        assert w.k_groupsize == width
        assert left.shape == right.shape == (model.config.num_key_value_heads, width, 2)
        w.compiled_qk = partial(
            calc, left=left.cuda().contiguous(), right=right.cuda().contiguous()
        )
        w.forward = MethodType(paired_forward, w)
