"""Run on Ada with python -m unittest discover -s tests -p test_sm89.py -v."""

import itertools
import unittest

import torch

import flash_mla
import lib
import ref
from quant import KVCacheLayout as Layout


def decode(q, kv, table, lengths, **kwargs):
    return flash_mla.flash_mla_with_kvcache(q, kv, table, lengths, 512,
                                            *flash_mla.get_mla_metadata(), **kwargs)


def close(actual, expected, *, stats=False):
    torch.testing.assert_close(actual.float(), expected.float(),
                               atol=2e-5 if stats else 8e-4, rtol=2e-5 if stats else 0.015)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9),
                     "requires an SM89 GPU")
class AdaAttention(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_default_device, torch.get_default_device())
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_default_device("cuda")
        torch.set_default_dtype(torch.bfloat16)
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(89)

    def test_dense_paged_decode(self):
        for dtype, dim, (sq, hq, hk, page, length, causal) in itertools.product(
            (torch.float16, torch.bfloat16), (512, 576),
            [(1, 1, 1, 64, 1, False), (4, 9, 3, 7, 2, True),
             (3, 126, 2, 64, 131, False), (2, 64, 1, 61, 769, True),
             (1, 128, 1, 64, 4097, False)],
        ):
            with self.subTest(dtype=dtype, dim=dim, sq=sq, hq=hq, page=page):
                b = 2
                pages = (length + page - 1) // page
                lengths = torch.tensor([length, 0], dtype=torch.int32)
                table = torch.randperm(b * pages, dtype=torch.int32).view(b, pages)
                q = (torch.randn(b, sq, hq, dim + 8, dtype=dtype) * 0.25)[..., :dim]
                kv = (torch.randn(b * pages, page, hk, dim + 8, dtype=dtype) * 0.25)[..., :dim]
                kv[table[1].long()] = float("nan")
                table[1] = 2**31 - 1
                if length % page:
                    kv[table[0, -1].long(), length % page:] = float("nan")
                scale = 0.17
                o, lse = decode(q, kv, table, lengths, causal=causal, softmax_scale=scale)
                self.assertEqual(o.shape, (b, sq, hq, 512))
                self.assertEqual(lse.shape, (b, hq, sq))
                self.assertTrue((o[1] == 0).all() and lse[1].isposinf().all())
                logical = kv[table[0].long()].reshape(-1, hk, dim)[:length].float()
                for s in range(sq):
                    n = max(0, length - (sq - s - 1)) if causal else length
                    if not n:
                        self.assertTrue((o[0, s] == 0).all() and lse[0, :, s].isposinf().all())
                        continue
                    for kh in range(hk):
                        heads = slice(kh * (hq // hk), (kh + 1) * (hq // hk))
                        k = logical[:n, kh]
                        logits = (q[0, s, heads].float() @ k.T) * scale
                        close(lse[0, heads, s], logits.logsumexp(-1), stats=True)
                        close(o[0, s, heads], logits.softmax(-1) @ k[:, :512])

    def test_sparse_prefill(self):
        for dim, (sq, hq, k, topk, lengths, sink) in itertools.product(
            (512, 576), [(1, 64, 79, 31, False, False), (5, 17, 47, 65, True, True),
                         (9, 128, 160, 257, True, False), (1, 64, 1536, 1024, False, True)],
        ):
            with self.subTest(dim=dim, sq=sq, hq=hq, topk=topk):
                p = lib.TestParam(sq, k, topk, h_q=hq, d_qk=dim, seed=42,
                                  have_topk_length=lengths, have_attn_sink=sink,
                                  k_amplifier_portion=0.07, k_amplifier_ratio=30.)
                t = lib.generate_testcase(p)
                if lengths:
                    t.topk_length[0] = 0
                out, m, lse = lib.run_flash_mla_sparse_fwd(p, t)
                _, expected, max_ref, lse_ref = ref.ref_sparse_attn_fwd(p, t)
                close(out, expected)
                close(m, max_ref, stats=True)
                close(lse, lse_ref, stats=True)

    def test_tiled_prefill_grouped_strides(self):
        for rows in (64, 128):
            with self.subTest(rows=rows):
                hk, group, dim = 2, 33, 576
                q = (torch.randn(rows, hk * group, dim + 8) * .2)[..., :dim]
                kv = (torch.randn(59, hk, dim + 8) * .2)[..., :dim]
                indices = torch.full((rows, hk, 520), -1, dtype=torch.int32)[..., 1:514]
                indices[..., :17] = torch.randint(59, (rows, hk, 17), dtype=torch.int32)
                lengths = torch.tensor([513, 8, 0, 3] * (rows // 4), dtype=torch.int32)
                sink = torch.linspace(-2., 2., hk * group, dtype=torch.float32)
                # Last-dimension padding and the two index head strides are observable.
                out, maxima, lse = flash_mla.flash_mla_sparse_fwd(q, kv, indices, .125, attn_sink=sink,
                                                                  topk_length=lengths)
                for row, count in enumerate((17, 8, 0, 3)):
                    for head in range(hk):
                        h = slice(head * group, (head + 1) * group)
                        if not count:
                            self.assertTrue((out[row, h] == 0).all() and maxima[row, h].isneginf().all()
                                            and lse[row, h].isposinf().all())
                            continue
                        values = kv[indices[row, head, :count].long(), head].float()
                        scores = q[row, h].float() @ values.T * .125
                        ref_lse = scores.logsumexp(-1)
                        weights = scores.softmax(-1) * (1. / (1. + (sink[h] - ref_lse).exp()))[:, None]
                        close(out[row, h], weights @ values[:, :512])
                        close(maxima[row, h], scores.max(-1).values, stats=True)
                        close(lse[row, h], ref_lse, stats=True)

    def test_prefill_wide_query_tile(self):
        # Broadcast Q across rows; each row still has its own mutable length.
        rows, heads = 1024, 64
        q = (torch.randn(1, heads, 512) * .1).expand(rows, -1, -1)
        kv = torch.randn(17, 1, 512) * .1
        idx = torch.full((1, 1, 512), -1, dtype=torch.int32)
        idx[..., :5] = torch.tensor([16, 8, 99, 8, 11], dtype=torch.int32)
        idx = idx.expand(rows, -1, -1)
        lengths = torch.tensor([512, 4, 2, 0] * (rows // 4), dtype=torch.int32)
        sink = torch.linspace(-2, 2, heads, dtype=torch.float32)
        out, maxima, lse = flash_mla.flash_mla_sparse_fwd(q, kv, idx, .25, attn_sink=sink, topk_length=lengths)
        for i, tokens in enumerate(((16, 8, 8, 11), (16, 8, 8), (16, 8), ())):
            if not tokens:
                self.assertTrue((out[i::4] == 0).all() and lse[i::4].isposinf().all()
                                and maxima[i::4].isneginf().all())
                continue
            vals = kv[list(tokens), 0].float()
            scores = q[0].float() @ vals.T * .25
            l = scores.logsumexp(-1)
            p = scores.softmax(-1) * torch.sigmoid(l - sink)[:, None]
            close(out[i::4], (p @ vals).expand_as(out[i::4]))
            close(maxima[i::4], scores.amax(-1).expand_as(maxima[i::4]), stats=True)
            close(lse[i::4], l.expand_as(lse[i::4]), stats=True)

    def test_long_context_and_repeated_indices(self):
        # The table deliberately overprovisions capacity. Only live pages may be read.
        length, page, dim = 32771, 64, 576
        pages = (length + page - 1) // page
        q = torch.randn(1, 1, 8, dim)
        kv = torch.randn(pages, page, 1, dim) * 0.25
        table = torch.full((1, 4096), -1, dtype=torch.int32)
        table[0, :pages] = torch.randperm(pages, dtype=torch.int32)
        lengths = torch.tensor([length], dtype=torch.int32)
        out, lse = decode(q, kv, table, lengths)
        tokens = kv[table[0, :pages].long()].view(-1, dim)[:length].float()
        logits = (q[0, 0].float() @ tokens.T) * dim ** -0.5
        close(out[0, 0], logits.softmax(-1) @ tokens[:, :512])
        close(lse[0, :, 0], logits.logsumexp(-1), stats=True)

        q = torch.randn(1, 18, 512)
        kv = torch.randn(4, 2, 512)
        idx = torch.tensor([[[0, 1, 1, 1, 3], [3, 3, 1, 0, 0]]], dtype=torch.int32)
        out, m, lse = flash_mla.flash_mla_sparse_fwd(q, kv, idx, 0.1)
        for i in range(2):
            k = kv[idx[0, i].long(), i].float()
            h = slice(i * 9, (i + 1) * 9)
            logits = (q[0, h].float() @ k.T) * 0.1
            p = logits.softmax(-1)
            expected = p @ k
            # Signed values can almost cancel. Bound the absolute error by
            # BF16 rounding of the MMA weights and of the final output.
            error_bound = ((p @ k.abs()) + expected.abs()) * (2**-8 + 1e-5)
            self.assertTrue(((out[0, h].float() - expected).abs() <= error_bound + 1e-5).all())
            close(m[0, h], logits.amax(-1), stats=True)
            close(lse[0, h], logits.logsumexp(-1), stats=True)

    def test_quantized_sparse_decode(self):
        layouts = [(Layout.V32_FP8Sparse, None), (Layout.V32_FP8Sparse, Layout.V32_FP8Sparse),
                   (Layout.V4_FP8Sparse, None), (Layout.V4_FP8Sparse, Layout.V4_FP8Sparse),
                   (Layout.V41_FP8Sparse, None), (Layout.V41_FP8Sparse, Layout.V41_FP8Sparse),
                   (Layout.V41_FP8Sparse, Layout.V41_FP4)]
        for (layout, extra), topk in itertools.product(layouts, (31, 193)):
            with self.subTest(layout=layout, extra=extra, topk=topk):
                d = layout.get_meta()[0]
                multi = topk > 32
                opt = lib.ExtraTestParamForDecode(2, True, False, block_size=61,
                                                  kvcache_layout=layout)
                if extra:
                    opt.extra_s_k, opt.extra_topk, opt.extra_block_size = 327, 97, 53
                    opt.extra_kvcache_layout, opt.have_extra_topk_length = extra, multi
                p = lib.TestParam(3 if multi else 1, 297, topk, h_q=128 if multi else 64,
                                  d_qk=d, seed=446, have_topk_length=multi,
                                  have_attn_sink=multi, decode=opt)
                t = lib.generate_testcase_for_decode(p)
                for scope in (t.kv_scope, t.extra_kv_scope):
                    if scope is not None:
                        scope.indices_in_kvcache[0, 0] = -1
                        if multi:
                            scope.blocked_k_quantized = scope.blocked_k_quantized.view(torch.int8)
                meta = flash_mla.get_mla_metadata()
                o, lse = lib.run_flash_mla_decode(p, t, *meta)
                expected, lse_ref = ref.ref_sparse_attn_decode(p, t)
                close(o, expected)
                close(lse, lse_ref, stats=True)
                again = lib.run_flash_mla_decode(p, t, *meta)
                self.assertTrue(torch.equal(o, again[0]) and torch.equal(lse, again[1]))

    def test_empty_and_masked_indices(self):
        q, kv = torch.randn(3, 64, 512), torch.randn(8, 1, 512)
        for width in (0, 7, 144):
            index = torch.full((3, 1, width), 2**31 - 1, dtype=torch.int32)
            index[1] = -2**31
            for cache in (kv, kv[:0]):
                o, m, lse = flash_mla.flash_mla_sparse_fwd(q, cache, index, 0.125,
                                                         attn_sink=torch.full((64,), float("inf"), dtype=torch.float32))
                self.assertTrue((o == 0).all() and m.isneginf().all() and lse.isposinf().all())
        o, lse = decode(q.unsqueeze(1), kv[:0, None], torch.empty(3, 0, dtype=torch.int32),
                        torch.zeros(3, dtype=torch.int32))
        self.assertTrue((o == 0).all() and lse.isposinf().all())

    def test_fp4_nibbles(self):
        q = torch.zeros(1, 1, 16, 512)
        main = torch.zeros(1, 3, 1, 528, dtype=torch.uint8)
        # Odd base address, odd page stride, and three rows per page.
        extra = torch.zeros(2, 3 * 288 + 3, dtype=torch.uint8)[:, 1:1 + 3 * 288]
        raw = torch.arange(256, dtype=torch.uint8)
        extra[1, 2 * 256:3 * 256] = raw
        scales = torch.tensor([1., 0.5, 2., 3.] * 8, dtype=torch.float8_e4m3fn)
        extra[1, 3 * 256 + 2 * 32:] = scales.view(torch.uint8)
        index = torch.tensor([[[5]]], dtype=torch.int32)
        out, lse = decode(q, main, None, None, indices=index * 0 - 1, is_fp8_kvcache=True,
                          extra_indices_in_kvcache=index, extra_k_cache=extra.view(2, 3, 1, 288))
        codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten()
        mag = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])[(codes.long() & 7)]
        values = torch.where((codes & 8) != 0, -mag, mag) * scales.to(q.dtype).repeat_interleave(16)
        self.assertTrue(torch.equal(out, values.expand_as(out)) and (lse == 0).all())

    def test_cuda_graph_stream_and_device(self):
        device = torch.device("cuda", torch.cuda.device_count() - 1)
        if torch.cuda.get_device_capability(device) != (8, 9):
            self.skipTest("last device is not Ada")
        q = torch.randn(1, 1, 16, 512, device=device)
        kv = torch.randn(16, 64, 1, 512, device=device)
        table = torch.arange(16, dtype=torch.int32, device=device)[None]
        length = torch.tensor([1000], dtype=torch.int32, device=device)
        meta = flash_mla.get_mla_metadata()
        def run():
            return flash_mla.flash_mla_with_kvcache(q, kv, table, length, 512, *meta)
        original = torch.cuda.current_device()
        run()
        self.assertEqual(torch.cuda.current_device(), original)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.device(device), torch.cuda.stream(stream):
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual, lse = run()
            length.fill_(1)
            graph.replay()
            close(actual, kv[0, 0].expand_as(actual))
            close(lse.flatten(), (q.float() * kv[0, 0].float()).sum(-1).flatten() / 512**0.5, stats=True)
        self.assertEqual(torch.cuda.current_device(), original)

    def test_packed_mha(self):
        for dim, causal, fixed in itertools.product((128, 192), (False, True), (False, True)):
            with self.subTest(dim=dim, causal=causal, fixed=fixed):
                qlens, klens = ([3, 3], [5, 5]) if fixed else ([3, 4], [6, 2])
                cuq = torch.tensor([0, qlens[0], sum(qlens)], dtype=torch.int32)
                cuk = torch.tensor([0, klens[0], sum(klens)], dtype=torch.int32)
                q = (torch.randn(sum(qlens), 4, dim) * 0.2).requires_grad_()
                kv = (torch.randn(sum(klens), 2, dim + 128) * 0.2).requires_grad_()
                out, lse = flash_mla.flash_attn_varlen_kvpacked_func(
                    q, kv, cuq, cuk, max(qlens), max(klens), dim, causal=causal, is_varlen=not fixed)
                expected_o, expected_l, probabilities = [], [], []
                for qi, kvi in zip(q.split(qlens), kv.split(klens)):
                    query = qi.float().transpose(0, 1)
                    k, v = kvi.float().repeat_interleave(2, dim=1).transpose(0, 1).split((dim, 128), -1)
                    scores = query @ k.mT * dim ** -0.5
                    mask = torch.ones(qi.size(0), kvi.size(0), dtype=torch.bool)
                    if causal:
                        mask = mask.tril(kvi.size(0) - qi.size(0))
                    scores = scores.masked_fill(~mask, -float("inf"))
                    # Avoid differentiating logsumexp of an all-masked row.
                    live = mask.any(-1)
                    l = torch.where(live[:, None], scores, 0.).logsumexp(-1)
                    l = torch.where(live, l, float("inf"))
                    p = torch.exp(scores - l.unsqueeze(-1))
                    probabilities.append(p.detach())
                    expected_o.append((p @ v).transpose(0, 1))
                    expected_l.append(l.T)
                expected = torch.cat(expected_o)
                close(out, expected)
                close(lse, torch.cat(expected_l), stats=True)
                grad = torch.randn_like(out) * 0.1
                dq, dkv = torch.autograd.grad(out, (q, kv), grad)
                dq_ref, dkv_ref = torch.autograd.grad(expected, (q, kv), grad.float())
                close(dq, dq_ref)
                close(dkv[..., :dim], dkv_ref[..., :dim])
                # GQA sums signed dV contributions from several query heads.
                # Bound BF16 rounding by their absolute sum before cancellation.
                bounds = []
                for p, g in zip(probabilities, grad.split(qlens)):
                    absolute = p.mT @ g.float().abs().transpose(0, 1)
                    absolute = absolute.reshape(2, 2, *absolute.shape[1:]).sum(1)
                    bounds.append(absolute.transpose(0, 1))
                err = (dkv[..., dim:].float() - dkv_ref[..., dim:].float()).abs()
                self.assertTrue((err <= torch.cat(bounds) * (3 * 2**-8) + 1e-5).all())

    def test_validation(self):
        q = torch.randn(1, 1, 16, 512)
        idx = torch.zeros(1, 1, 5, dtype=torch.int32)
        kv = torch.zeros(2, 16, 1, 528, dtype=torch.uint8)
        for bad in (kv[..., :288], kv[..., :512], kv.float()):
            with self.assertRaises(ValueError):
                decode(q, bad, None, None, indices=idx, is_fp8_kvcache=True)
        with self.assertRaises(ValueError):
            decode(q, kv, None, None, indices=idx, is_fp8_kvcache=True, extra_k_cache=kv)
        with self.assertRaises(ValueError):
            decode(q, kv, None, None, indices=idx.cpu(), is_fp8_kvcache=True)
        meta = flash_mla.get_mla_metadata()
        with self.assertRaises(ValueError):
            flash_mla.flash_mla_with_kvcache(q, kv[..., :288], None, None, 512, *meta,
                                             indices=idx, is_fp8_kvcache=True)
        self.assertFalse(meta[0].have_initialized)
        flash_mla.flash_mla_with_kvcache(q, kv, None, None, 512, *meta,
                                         indices=idx[..., :1], is_fp8_kvcache=True)
        self.assertTrue(meta[0].have_initialized)

    def test_q8_672_sparse_decode(self):
        # Q8_0 + FP16 RoPE (672 bytes/token): 512 int8 + 16 FP16 scales (group 32) + 64 FP16 RoPE.
        for page, hq, sq, topk, with_sink, with_lengths in [
            (1, 16, 1, 31, False, False),
            (1, 16, 4, 512, True, True),
            (1, 32, 64, 2052, True, True),
            (64, 32, 2, 193, True, True),
            (64, 64, 1, 1024, False, True),
            (64, 64, 64, 512, True, True),
        ]:
            with self.subTest(page=page, hq=hq, sq=sq, topk=topk, sink=with_sink):
                b = 1 if sq >= 64 else 2
                n_pages = max(4, (topk + 128 + page - 1) // page)
                n_tokens = n_pages * page
                kv_f = torch.randn(n_tokens, 576, dtype=torch.float32) * 0.25
                nope = kv_f[:, :512].view(n_tokens, 16, 32)
                amax = nope.abs().amax(dim=-1).clamp_min(1e-6)
                scales = (amax / 127.0).to(torch.float16)
                codes = torch.round(nope / scales.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
                rope = kv_f[:, 512:].to(torch.float16)
                raw = torch.empty((n_tokens, 672), dtype=torch.uint8)
                raw[:, :512] = codes.view(n_tokens, 512).view(torch.uint8)
                raw[:, 512:544] = scales.view(torch.uint8)
                raw[:, 544:672] = rope.view(torch.uint8)
                cache = raw.view(n_pages, page, 1, 672)
                deq = torch.cat([
                    (codes.float() * scales.float().unsqueeze(-1)).view(n_tokens, 512),
                    rope.float(),
                ], dim=-1)
                q = torch.randn(b, sq, hq, 576, dtype=torch.float16) * 0.25
                idx = torch.randint(0, n_tokens, (b, sq, topk), dtype=torch.int32)
                idx[0, 0, -1] = -1
                lengths = torch.tensor([max(1, topk - 5), topk][:b], dtype=torch.int32) if with_lengths else None
                sink = torch.linspace(-2.0, 2.0, hq, dtype=torch.float32) if with_sink else None
                scale = 576 ** -0.5
                o, lse = decode(q, cache, None, None, indices=idx, is_fp8_kvcache=True,
                                softmax_scale=scale, attn_sink=sink, topk_length=lengths)
                self.assertEqual(o.shape, (b, sq, hq, 512))
                self.assertEqual(o.dtype, torch.float16)
                for bi in range(b):
                    lim = int(lengths[bi]) if lengths is not None else topk
                    for si in range(min(sq, 4)):
                        row_idx = idx[bi, si, :lim]
                        valid = row_idx >= 0
                        k_sel = deq[row_idx[valid].long()]
                        logits = (q[bi, si].float() @ k_sel.T) * scale
                        ref_lse = logits.logsumexp(-1)
                        p = logits.softmax(-1)
                        if sink is not None:
                            p = p * torch.sigmoid(ref_lse - sink).unsqueeze(-1)
                        ref_o = p @ k_sel[:, :512]
                        close(o[bi, si], ref_o)
                        close(lse[bi, :, si], ref_lse, stats=True)

    def test_qkvpacked_and_empty_mha(self):
        cu = torch.tensor([0, 2, 2, 5], dtype=torch.int32)
        qkv = torch.randn(5, 3, 384, dtype=torch.float16)
        out, lse = flash_mla.flash_attn_varlen_qkvpacked_func(qkv, cu, 3, 128, causal=True)
        q, k, v = qkv.split(128, -1)
        expected = flash_mla.flash_attn_varlen_func(q, k, v, cu, cu, 3, 3, causal=True)
        self.assertTrue(torch.equal(out, expected[0]) and torch.equal(lse, expected[1]))
        for empty_q in (False, True):
            query = (q[:0] if empty_q else q).detach().requires_grad_()
            key = k[:0].detach().requires_grad_()
            value = v[:0].detach().requires_grad_()
            zero = torch.zeros_like(cu)
            out, lse = flash_mla.flash_attn_varlen_func(
                query, key, value, zero if empty_q else cu, zero, 0 if empty_q else 3, 0)
            self.assertTrue((out == 0).all() and lse.isposinf().all())
            grads = torch.autograd.grad(out.sum(), (query, key, value))
            self.assertTrue(all((g == 0).all() for g in grads))


if __name__ == "__main__":
    unittest.main()
