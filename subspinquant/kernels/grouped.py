import torch
import triton
import triton.language as tl

if hasattr(tl, "gather"):

    @triton.jit
    def _hadamard_128(value, coordinate):
        for step in tl.static_range(7):
            partner = tl.gather(value, coordinate ^ (1 << step), 0)
            value = tl.where((coordinate & (1 << step)) == 0, value + partner, partner - value)
        return value
else:

    @triton.jit
    def _hadamard_128(value, coordinate):

        for step in tl.static_range(7):
            pairs = tl.reshape(value, (128 >> (step + 1), 2, 1 << step))
            low, high = tl.split(tl.permute(pairs, (0, 2, 1)))
            both = tl.join(low + high, low - high)
            value = tl.reshape(tl.permute(both, (0, 2, 1)), (128,))
        return value


@triton.jit
def _r3(
    q,
    key,
    left,
    right,
    out_q,
    out_k,
    Q_ROWS,
    TOKENS,
    RANK: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    GROUPED: tl.constexpr,
    TOKEN_MAJOR: tl.constexpr = False,
):
    row = tl.program_id(0)
    coordinate = tl.arange(0, 128)
    if row < Q_ROWS:
        value = tl.load(q + row * 128 + coordinate).to(tl.float32)
    else:
        value = tl.load(key + (row - Q_ROWS) * 128 + coordinate).to(tl.float32)
    value = _hadamard_128(value, coordinate)

    value = (value * 0.08838834764831845).to(q.dtype.element_ty).to(tl.float32)
    if RANK:
        rank = tl.arange(0, RANK)
        offset = coordinate[:, None] * RANK + rank[None, :]
        if GROUPED:
            if TOKEN_MAJOR:
                if row < Q_ROWS:
                    group = (row % Q_HEADS) // (Q_HEADS // KV_HEADS)
                else:
                    group = (row - Q_ROWS) % KV_HEADS
            else:
                if row < Q_ROWS:
                    group = ((row // TOKENS) % Q_HEADS) // (Q_HEADS // KV_HEADS)
                else:
                    group = ((row - Q_ROWS) // TOKENS) % KV_HEADS
            offset += group * 128 * RANK
        a = tl.load(left + offset)
        b = tl.load(right + offset)
        coefficient = tl.sum(value[:, None] * a, axis=0)
        value += tl.sum(b * coefficient[None, :], axis=1)
    if row < Q_ROWS:
        tl.store(out_q + row * 128 + coordinate, value)
    else:
        tl.store(out_k + (row - Q_ROWS) * 128 + coordinate, value)


def apply_grouped(q, key, left, right):

    b, nq, t, d = q.shape
    nk = key.shape[1]
    rank = left.shape[-1]
    assert d == 128 and key.shape == (b, nk, t, d) and q.dtype == key.dtype
    assert nq % nk == 0 and left.shape == right.shape == (nk, d, rank)
    assert left.is_contiguous() and right.is_contiguous()
    q, key = q.contiguous(), key.contiguous()
    out_q, out_k = torch.empty_like(q), torch.empty_like(key)
    _r3[((q.numel() + key.numel()) // d,)](
        q,
        key,
        left,
        right,
        out_q,
        out_k,
        q.numel() // d,
        t,
        rank,
        nq,
        nk,
        True,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out_q, out_k


def apply_grouped_token_major(q, key, left, right):

    batch, tokens, q_heads, width = q.shape
    kv_heads = key.shape[2]
    rank = left.shape[-1]
    assert width == 128 and key.shape == (batch, tokens, kv_heads, width)
    assert q.dtype == key.dtype and q_heads % kv_heads == 0
    assert left.shape == right.shape == (kv_heads, width, rank)
    assert (
        left.dtype == right.dtype == torch.float32
        and left.is_contiguous()
        and right.is_contiguous()
    )
    q, key = q.contiguous(), key.contiguous()
    out_q, out_k = torch.empty_like(q), torch.empty_like(key)
    _r3[((q.numel() + key.numel()) // width,)](
        q,
        key,
        left,
        right,
        out_q,
        out_k,
        q.numel() // width,
        tokens,
        rank,
        q_heads,
        kv_heads,
        True,
        True,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out_q, out_k
