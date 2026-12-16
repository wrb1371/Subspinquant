import torch
import triton
import triton.language as tl


def _check(values, branch, left, right):
    if (
        values.dtype != torch.float16
        or branch.dtype != values.dtype
        or values.shape != branch.shape
    ):
        raise ValueError("Expected two FP16 inputs with identical shapes")
    if values.shape[-1] % 64 or left.shape != right.shape or left.shape != (values.shape[-1], 32):
        raise ValueError("Expected a multiple of 64 channels and two width-32 factors")
    if left.dtype != torch.float32 or right.dtype != torch.float32:
        raise ValueError("Expected FP32 factors")
    if not all(
        t.is_cuda and t.device == values.device and t.is_contiguous()
        for t in (values, branch, left, right)
    ):
        raise ValueError("Expected contiguous tensors on one GPU")


def runtime_factors(u, s):
    eye = torch.eye(s.shape[0], device=s.device, dtype=torch.float32)
    return (u.float() @ (s.float() - eye)).contiguous(), u.float().contiguous()


@triton.jit
def _edge_epilogue(values, delta, branch, output, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(values + index, index < TOTAL, 0).to(tl.float32)
    v = tl.load(delta + index, index < TOTAL, 0)
    y = tl.load(branch + index, index < TOTAL, 0).to(tl.float32)
    rotated = (x + v).to(tl.float16).to(tl.float32)
    tl.store(output + index, rotated + y, index < TOTAL)


def exact_edge_add(values, branch, left, right):
    if left is None:
        return values + branch
    _check(values, branch, left, right)
    delta = (values.float() @ left) @ right.T
    output = torch.empty_like(values)
    _edge_epilogue[(triton.cdiv(values.numel(), 1024),)](
        values,
        delta,
        branch,
        output,
        values.numel(),
        1024,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _edge_add(
    x,
    projected,
    right,
    branch,
    out,
    M: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    r = tl.arange(0, R)
    p = tl.load(projected + m[:, None] * R + r[None, :], m[:, None] < M, 0)
    u = tl.load(right + n[None, :] * R + r[:, None])
    delta = tl.dot(p, u, input_precision="tf32x3")
    addr = m[:, None] * D + n[None, :]
    base = tl.load(x + addr, m[:, None] < M, 0).to(tl.float32)
    added = tl.load(branch + addr, m[:, None] < M, 0).to(tl.float32)
    rotated = (base + delta).to(tl.float16).to(tl.float32)
    tl.store(out + addr, rotated + added, m[:, None] < M)


def edge_add(values, branch, left, right):
    if left is None:
        return values + branch
    _check(values, branch, left, right)
    rows, width = values.numel() // values.shape[-1], values.shape[-1]

    projected = values.float() @ left
    output = torch.empty_like(values)
    _edge_add[(triton.cdiv(rows, 16), triton.cdiv(width, 64))](
        values,
        projected,
        right,
        branch,
        output,
        rows,
        width,
        right.shape[1],
        16,
        64,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
