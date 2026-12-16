import torch
import triton
import triton.language as tl


@triton.jit
def _had(X, Y, B: tl.constexpr, STAGES: tl.constexpr, SCALE: tl.constexpr):
    i = tl.arange(0, B)
    offset = tl.program_id(0) * B + i
    v = tl.load(X + offset).to(tl.float32)
    for j in tl.static_range(STAGES):
        partner = tl.gather(v, i ^ (1 << j), 0)
        v = tl.where((i & (1 << j)) == 0, v + partner, partner - v)
    tl.store(Y + offset, v * SCALE)


def hadamard_transform(x, scale=1.0):
    n = x.shape[-1]
    assert n > 0 and n & (n - 1) == 0
    if x.is_cuda and x.dtype in [torch.float16, torch.bfloat16, torch.float32]:
        source = x.contiguous()
        out = torch.empty_like(source)
        _had[(source.numel() // n,)](
            source, out, n, n.bit_length() - 1, float(scale), num_warps=4 if n <= 128 else 8
        )
        return out
    dtype = x.dtype
    v = x if dtype == torch.float64 else x.float()
    step = 1
    while step < n:
        shape = v.shape
        v = v.reshape(*shape[:-1], -1, 2, step)
        a, b = v.unbind(-2)
        v = torch.stack((a + b, a - b), dim=-2).reshape(shape)
        step *= 2
    return (v * scale).to(dtype)
