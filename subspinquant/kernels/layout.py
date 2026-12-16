import torch
import triton
import triton.language as tl

from .grouped import _hadamard_128


@triton.jit
def _head_major(row, heads: tl.constexpr, tokens):
    token = row // heads
    return (token // tokens * heads + row % heads) * tokens + token % tokens


@triton.jit
def _prep(q, key, q_work, key_work, Q_ROWS, TOKENS, Q_HEADS: tl.constexpr):
    row = tl.program_id(0)
    dim = tl.arange(0, 128)
    if row < Q_ROWS:
        value = tl.load(q + row * 128 + dim).to(tl.float32)
    else:
        value = tl.load(key + (row - Q_ROWS) * 128 + dim).to(tl.float32)
    value = (_hadamard_128(value, dim) * 0.08838834764831845).to(q.dtype.element_ty).to(tl.float32)
    if row < Q_ROWS:
        tl.store(q_work + _head_major(row, Q_HEADS, TOKENS) * 128 + dim, value)
    else:
        tl.store(key_work + (row - Q_ROWS) * 128 + dim, value)


@triton.jit
def _finish(
    q_work,
    key_work,
    q_update,
    key_update,
    out_q,
    out_key,
    Q_ROWS,
    TOKENS,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, dim = idx // 128, idx % 128
    if tl.program_id(1) == 0:
        major = _head_major(row, Q_HEADS, TOKENS) * 128 + dim
        mask = row < Q_ROWS
        value = tl.load(q_work + major, mask, 0)
        update = tl.load(q_update + major, mask, 0)
        tl.store(out_q + idx, value + update, mask)
    else:
        major = _head_major(row, KV_HEADS, TOKENS) * 128 + dim
        mask = row < Q_ROWS // Q_HEADS * KV_HEADS
        value = tl.load(key_work + idx, mask, 0)
        update = tl.load(key_update + major, mask, 0)
        tl.store(out_key + idx, value + update, mask)


def apply(q, key, left, right):
    batch, tokens, q_heads, width = q.shape
    kv_heads = key.shape[2]
    assert width == 128 and key.shape == (batch, tokens, kv_heads, width)
    assert q_heads % kv_heads == 0 and q.dtype == key.dtype
    assert left.shape[:2] == (kv_heads, width) and left.shape == right.shape
    q, key = q.contiguous(), key.contiguous()
    q_fp32 = torch.empty((batch, q_heads, tokens, width), device=q.device, dtype=torch.float32)
    key_fp32 = torch.empty_like(key, dtype=torch.float32)
    rows = q.numel() // width
    _prep[(rows + key.numel() // width,)](
        q, key, q_fp32, key_fp32, rows, tokens, q_heads, num_warps=4, enable_fp_fusion=False
    )

    q_grouped = q_fp32.reshape(batch, kv_heads, -1, width)
    key_grouped = key_fp32.transpose(1, 2)
    q_update = (q_grouped @ left) @ right.transpose(-1, -2)
    key_update = (key_grouped @ left) @ right.transpose(-1, -2)
    assert q_update.is_contiguous() and key_update.is_contiguous()
    out_q, out_key = torch.empty_like(q), torch.empty_like(key)
    block = 256
    _finish[(triton.cdiv(q.numel(), block), 2)](
        q_fp32,
        key_fp32,
        q_update,
        key_update,
        out_q,
        out_key,
        rows,
        tokens,
        q_heads,
        kv_heads,
        block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out_q, out_key
