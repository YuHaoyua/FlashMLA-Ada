"""Boundary cases for the optional BF16 192/128 Ada MHA kernel."""

import unittest

import torch

from flash_mla import flash_attn_varlen_func
from flash_mla.sm89_mha import _native


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9)
                     and _native is not None, "requires the native SM89 MHA extension")
class AsymmetricMHA(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(55)

    def inputs(self, qlens, klens, h=4, hk=2):
        def tensor(n, heads, dim):
            return (torch.randn(n, heads, dim, device="cuda", dtype=torch.bfloat16) * .1).requires_grad_()
        def offsets(lengths):
            x = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32)
            return x.cumsum(0, dtype=torch.int32)
        return (tensor(sum(qlens), h, 192), tensor(sum(klens), hk, 192), tensor(sum(klens), hk, 128),
                offsets(qlens), offsets(klens))

    def test_zero_length_segments(self):
        q, k, v, cq, ck = self.inputs([0, 133, 0, 1], [13, 0, 0, 139])
        for causal in (False, True):
            out, lse = flash_attn_varlen_func(q, k, v, cq, ck, 133, 139, causal=causal)
            self.assertTrue(torch.isposinf(lse[:133]).all())
            self.assertEqual(out[:133].count_nonzero().item(), 0)
            grad = torch.randn_like(out)
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad)
            self.assertEqual(dq[:133].count_nonzero().item(), 0)
            self.assertEqual(dk[:13].count_nonzero().item(), 0)
            self.assertEqual(dv[:13].count_nonzero().item(), 0)
            query = q[-1:].float().transpose(0, 1)
            key, value = (x[13:].float().repeat_interleave(2, 1).transpose(0, 1) for x in (k, v))
            logits = (query @ key.mT) * (192 ** -0.5)
            ref = (logits.softmax(-1) @ value).transpose(0, 1)
            torch.testing.assert_close(out[-1:].float(), ref, atol=.001, rtol=.025)
            torch.testing.assert_close(lse[-1:], logits.logsumexp(-1).T, atol=3e-5, rtol=1e-5)
            for actual, expected in zip((dq, dk, dv), torch.autograd.grad(ref, (q, k, v), grad[-1:].float())):
                torch.testing.assert_close(actual, expected, atol=.001, rtol=.025)

    def test_non_aligned_views(self):
        q, k, v, cq, ck = self.inputs([139], [157], 4, 4)
        def displaced(t):
            buf = torch.empty(t.numel() + 1, device=t.device, dtype=t.dtype)
            return buf[1:].view_as(t).copy_(t.detach())

        foreign = torch.from_dlpack(displaced(q)).requires_grad_()
        self.assertEqual(foreign.storage_offset(), 0)
        self.assertNotEqual(foreign.data_ptr() % 16, 0)
        grad = displaced(torch.randn(139, 4, 128, device=q.device, dtype=q.dtype))
        native, _ = flash_attn_varlen_func(q, k, v, cq, ck, 139, 157)
        out, _ = flash_attn_varlen_func(foreign, k, v, cq, ck, 139, 157)
        torch.testing.assert_close(out, native, atol=.001, rtol=.025)
        for x, y in zip(torch.autograd.grad(out, (foreign, k, v), grad),
                        torch.autograd.grad(native, (q, k, v), grad)):
            torch.testing.assert_close(x, y, atol=.001, rtol=.025)

    def test_determinism_enabled_after_forward(self):
        prior = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, prior, warn_only=warn)
        torch.use_deterministic_algorithms(False)
        args = self.inputs([512], [512], 8, 8)
        out, _ = flash_attn_varlen_func(*args, 512, 512)
        torch.use_deterministic_algorithms(True)
        grad = torch.randn_like(out)
        first = torch.autograd.grad(out, args[:3], grad, retain_graph=True)
        for _ in range(3):
            actual = torch.autograd.grad(out, args[:3], grad, retain_graph=True)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, actual)))

    def test_grid_limits(self):
        # Upper bounds can exceed actual lengths. Keep the grid large and tensors small.
        q, k, v, cq, ck = self.inputs([1], [1], 65536, 1)
        with torch.no_grad():
            out, _ = flash_attn_varlen_func(q, k, v, cq, ck, 128, 128)
        self.assertTrue(torch.equal(out, v.expand_as(out)))
        lengths = [1] + [0] * 65534 + [1]
        args = self.inputs(lengths, lengths, 1, 1)
        out, _ = flash_attn_varlen_func(*args, 128, 128)
        self.assertTrue(torch.equal(out, args[2]))
        dq, dk, dv = torch.autograd.grad(out, args[:3], torch.ones_like(out))
        self.assertEqual(dq.count_nonzero().item(), 0)
        self.assertEqual(dk.count_nonzero().item(), 0)
        self.assertTrue(torch.equal(dv, torch.ones_like(dv)))
