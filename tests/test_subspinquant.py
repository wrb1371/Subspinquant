import unittest

import torch

from subspinquant.alignment import fit, grouped_qk, grouped_update
from subspinquant.data import windows
from subspinquant.geometry import (
    NodeBases,
    apply_node_edge,
    apply_subspace,
    compile_edge,
    small_rotation,
)
from subspinquant.packing import pack_weight, unpack_weight


class TransformTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)

    def test_compiler(self):
        path = NodeBases(torch.eye(32, dtype=torch.float64), edges=2, k=4)
        bases, params = path.materialize()
        for base in bases:
            torch.testing.assert_close(base, path.anchor)
        with torch.no_grad():
            for skew in path.skew:
                skew.normal_()
            path.columns[2].copy_(path.columns[1])
        bases, params = path.materialize()
        x = torch.randn(7, 32, dtype=torch.float64)
        for i in range(2):
            expected = x @ bases[i].T @ bases[i + 1]
            edge, info = compile_edge(params[i], params[i + 1], torch.float64)
            self.assertEqual(info["executed_rank"], 8)
            torch.testing.assert_close(apply_subspace(x, **edge), expected)
            torch.testing.assert_close(apply_node_edge(x, params[i], params[i + 1]), expected)
            torch.testing.assert_close(expected.norm(dim=-1), x.norm(dim=-1))

    def test_gradient(self):
        path = NodeBases(torch.eye(16, dtype=torch.float64), edges=1, k=4)
        probe = torch.randn(16, 16, dtype=torch.float64)
        for active in (False, True):
            if active:
                with torch.no_grad():
                    path.skew[0].normal_()
            path.zero_grad(set_to_none=True)
            (path.materialize()[0][0] * probe).sum().backward()
            self.assertGreater(path.skew[0].grad.norm(), 0.0)
            self.assertEqual(bool(path.columns[0].grad.norm() > 0), active)

    def test_head_alignment(self):
        keys = torch.randn(2, 24, 16, dtype=torch.float64)
        moments = keys.transpose(1, 2) @ keys
        left, right = fit(moments[None])[0]
        e = torch.ones(16) / 4
        axes = (torch.eye(16) + left @ right.transpose(1, 2)) @ e
        energy = torch.einsum("bi,bij,bj->b", axes.double(), moments, axes.double())
        torch.testing.assert_close(
            energy, torch.linalg.eigvalsh(moments)[:, -1], atol=1e-5, rtol=1e-6
        )
        for per_key in (1, 4):
            q = torch.randn(2, 2 * per_key, 7, 16)
            k = torch.randn(2, 2, 7, 16)
            new_q, new_k = grouped_update(q, k, left, right)

            def scores(a, b):
                return a @ b.repeat_interleave(per_key, dim=1).transpose(-1, -2)

            torch.testing.assert_close(scores(new_q, new_k), scores(q, k), rtol=1e-5, atol=5e-6)
        a, b = fit(torch.ones(1, 1, 16, 16, dtype=torch.float64))[0]
        self.assertEqual(a.abs().max(), 0.0)

    def test_packed_weights(self):
        for bits in (3, 4):
            scale = torch.rand(11, 1) + 0.01
            weight = (
                scale * torch.randint(-(2 ** (bits - 1)), 2 ** (bits - 1), (11, 32))
            ).bfloat16()
            record = pack_weight(weight, scale, bits)
            self.assertTrue(torch.equal(weight, unpack_weight(record)))

    def test_calibration_draws(self):
        ids = torch.arange(300)
        sample = windows(ids, 16, 8, 17)
        self.assertTrue(torch.equal(sample, windows(ids, 16, 8, 17)))
        self.assertFalse(torch.equal(sample, windows(ids, 16, 8, 18)))
        self.assertTrue(torch.all(sample.diff() == 1))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class KernelTests(unittest.TestCase):
    def test_grouped_layouts(self):
        from subspinquant.kernels.grouped import (
            apply_grouped,
            apply_grouped_token_major,
        )
        from subspinquant.kernels.layout import apply

        torch.manual_seed(17)
        x = torch.randn(2, 160, 128, dtype=torch.float64)
        a, b = fit((x.transpose(1, 2) @ x)[None])[0]
        a, b = a.contiguous().cuda(), b.contiguous().cuda()
        for n, t in ((8, 17), (2, 1)):
            q = torch.randn(2, n, t, 128, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(2, 2, t, 128, device="cuda", dtype=torch.bfloat16)
            ref = grouped_qk(q, k, a, b)
            fused = apply_grouped(q, k, a, b)
            for expected, actual in zip(ref, fused, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.001)
            for op in (apply_grouped_token_major, apply):
                out = op(q.transpose(1, 2), k.transpose(1, 2), a, b)
                for expected, actual in zip(ref, out, strict=True):
                    torch.testing.assert_close(
                        actual.transpose(1, 2), expected, rtol=0.01, atol=0.001
                    )

    def test_residual(self):
        from subspinquant.kernels.residual import (
            edge_add,
            exact_edge_add,
            runtime_factors,
        )

        torch.manual_seed(11)
        x = torch.randn(2, 17, 256, device="cuda", dtype=torch.float16)
        branch = torch.randn_like(x)
        u = torch.linalg.qr(torch.randn(256, 32, device="cuda"))[0]
        s = small_rotation(torch.randn(32, 32, device="cuda"))
        left, right = runtime_factors(u, s)
        expected = (x.float() + (x.float() @ left) @ right.T).half() + branch
        self.assertTrue(torch.equal(exact_edge_add(x, branch, left, right), expected))
        torch.testing.assert_close(
            edge_add(x, branch, left, right), expected, atol=0.002, rtol=0.002
        )


if __name__ == "__main__":
    unittest.main()
