import torch
from torch import nn


def orthonormal_columns(x):
    q, r = torch.linalg.qr(x, mode="reduced")
    sign = torch.where(r.diagonal() >= 0, 1.0, -1.0).to(q)
    return q * sign


def small_rotation(raw):
    a = (raw - raw.T) / 2
    eye = torch.eye(a.shape[0], dtype=a.dtype, device=a.device)
    return torch.linalg.solve(eye - a / 2, eye + a / 2)


def apply_subspace(x, u, s):
    eye = torch.eye(s.shape[-1], dtype=s.dtype, device=s.device)
    return x + ((x @ u) @ (s - eye)) @ u.T


class NodeBases(nn.Module):
    def __init__(self, anchor, edges=64, k=16, seed=1, columns=None, initial_s=None):
        super().__init__()
        self.register_buffer("anchor", anchor.detach().clone())
        if k < 1 or 2 * k > anchor.shape[0]:
            raise ValueError("Expected 1 <= k <= hidden_size / 2")
        self.edges = edges
        self.k = k
        gen = torch.Generator(device="cpu").manual_seed(seed)
        if columns is None:
            columns = [
                orthonormal_columns(
                    torch.randn(anchor.shape[0], k, generator=gen, dtype=anchor.dtype)
                )
                for _ in range(edges + 1)
            ]
        assert len(columns) == edges + 1
        self.columns = nn.ParameterList([nn.Parameter(u.to(anchor).clone()) for u in columns])
        self.skew = nn.ParameterList(
            [
                nn.Parameter(torch.zeros(k, k, device=anchor.device, dtype=anchor.dtype))
                for _ in range(edges + 1)
            ]
        )
        if initial_s is None:
            initial_s = torch.eye(k, dtype=anchor.dtype).repeat(edges + 1, 1, 1)
        self.register_buffer("initial_s", initial_s.to(anchor).clone())

    def factors(self):
        return [
            (orthonormal_columns(u), self.initial_s[i] @ small_rotation(a))
            for i, (u, a) in enumerate(zip(self.columns, self.skew))
        ]

    def materialize(self):
        factors = self.factors()
        return [apply_subspace(self.anchor, u, s) for u, s in factors], factors


def apply_node_edge(x, left, right):
    ul, sl = left
    ur, sr = right
    return apply_subspace(apply_subspace(x, ul, sl.T), ur, sr)


@torch.no_grad()
def compile_edge(left, right, output_dtype=torch.float32):

    ul, sl = left
    ur, sr = right
    ul = ul.double()
    ur = ur.double()
    sl = sl.double()
    sr = sr.double()
    v, _ = torch.linalg.qr(torch.cat([ul, ur], dim=1), mode="reduced")
    pl = v.T @ ul
    pr = v.T @ ur
    eye = torch.eye(v.shape[1], dtype=v.dtype, device=v.device)
    ik = torch.eye(sl.shape[0], dtype=sl.dtype, device=sl.device)
    cl = eye + pl @ (sl - ik) @ pl.T
    cr = eye + pr @ (sr - ik) @ pr.T
    g = cl.T @ cr
    info = dict(
        executed_rank=v.shape[1],
        node_k=ul.shape[1],
        support_truncated=False,
        span_residual_l=float(torch.linalg.norm(ul - v @ pl)),
        span_residual_r=float(torch.linalg.norm(ur - v @ pr)),
        V_Gram_error_F=float(torch.linalg.norm(v.T @ v - eye)),
        G_Gram_error_F=float(torch.linalg.norm(g.T @ g - eye)),
        det_G=float(torch.linalg.det(g)),
        layout="row contiguous",
        compute="FP64 compiler; factors cast to recorded output dtype",
        output_dtype=str(output_dtype),
    )
    return dict(u=v.to(output_dtype).contiguous(), s=g.to(output_dtype).contiguous()), info


@torch.no_grad()
def compile_nodes(factors, output_dtype=torch.float32):
    out = []
    info = []
    for left, right in zip(factors[:-1], factors[1:]):
        f, row = compile_edge(left, right, output_dtype)
        out.append(f)
        info.append(row)
    return out, info
