"""Sparse V4.1 cache conversion and CUDA graph replay on Ada."""

import unittest

import torch

from flash_mla import flash_mla_with_kvcache, get_mla_metadata
from flash_mla.sm89 import try_quantized
from quant import KVCacheLayout, dequantize_k_cache, quantize_k_cache


if try_quantized is not None:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout
    from flash_mla.sm89_quantized import _unpack_tile

    @gluon.jit
    def _read_first_pair(Cache, Out, FORMAT: gl.constexpr):
        ld: gl.constexpr = BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
        token = gl.program_id(0) * 32 + gl.arange(0, 32, layout=gl.constexpr(SliceLayout(1, ld)))
        d = gl.arange(0, 512, layout=gl.constexpr(SliceLayout(0, ld)))
        data = _unpack_tile(Cache, token, token >= 0, d, FORMAT, 1, FORMAT, ld, 32)
        gl.store(Out + token[:, None] * 2 + d[None, :], data, d[None, :] < 2)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9),
                     "requires an SM89 GPU")
class QuantizedMLA(unittest.TestCase):
    @unittest.skipUnless(try_quantized is not None, "requires Triton Gluon")
    def test_all_packed_bytes_and_scales(self):
        pair = torch.arange(65536, device="cuda", dtype=torch.int32)
        data, scale = (pair % 256).byte(), (pair // 256).byte()
        for fmt, payload in ((528, 512), (288, 256)):
            cache = torch.empty((65536, fmt), device="cuda", dtype=torch.uint8)
            cache[:, :payload] = data[:, None]
            cache[:, payload:] = scale[:, None]
            out = torch.empty((65536, 2), device="cuda", dtype=torch.bfloat16)
            _read_first_pair[(2048,)](cache, out, fmt, num_warps=8)
            if fmt == 528:
                values = data.view(torch.float8_e4m3fn).float()[:, None].expand(-1, 2)
                # Construct the E8M0 power of two exactly, including 2^-127.
                bits = torch.where(scale == 0, 0x00400000, scale.int() << 23)
                scales = torch.where(scale == 255, float("nan"), bits.view(torch.float32))
            else:
                code = torch.stack((data & 15, data >> 4), dim=1)
                mags = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device="cuda")
                values = torch.where(code >= 8, -1., 1.) * mags[(code & 7).long()]
                scales = scale.view(torch.float8_e4m3fn).float()
            expected = (values * scales[:, None]).bfloat16()
            same_bits = out.view(torch.int16) == expected.view(torch.int16)
            self.assertTrue((same_bits | (out.isnan() & expected.isnan())).all(), fmt)

    def test_mixed_cache_graph(self):
        self._check_mixed_cache_graph(13)

    def test_mixed_cache_small_graph(self):
        self._check_mixed_cache_graph(7)

    def _check_mixed_cache_graph(self, sq):
        torch.manual_seed(89)
        b, h = 5, 97
        q = torch.randn(b, 2 * sq, h, 514, device="cuda", dtype=torch.bfloat16)[:, ::2, :, 1:513]
        q.mul_(.2)
        sink = torch.randn(h, device="cuda")
        sink[0], sink[1] = float("inf"), -float("inf")
        scale = .08

        def make_scope(pages, page, width, fmt):
            raw = torch.randn(pages, page, 1, 512, device="cuda", dtype=q.dtype) * .3
            kv = quantize_k_cache(raw, fmt)
            ref = dequantize_k_cache(kv, fmt).reshape(-1, 512)
            stride = page * kv.size(-1)
            storage = torch.empty((pages, stride + 3), device="cuda", dtype=torch.uint8)
            padded = storage[:, 1:1 + stride].view(kv.shape)
            padded.copy_(kv.view(torch.uint8))
            index = torch.randint(-2, pages * page + 2, (b, sq * 2, width + 1),
                                  device="cuda", dtype=torch.int32)[:, ::2, 1:]
            index[:, :, 1] = index[:, :, 0]
            index[:, :, 2] = 2**31 - 1
            lengths = torch.full((b,), width, device="cuda", dtype=torch.int32)
            return padded, index, lengths, ref

        k0, i0, l0, ref0 = make_scope(9, 5, 39, KVCacheLayout.V41_FP8Sparse)
        k1, i1, l1, ref1 = make_scope(11, 13, 102, KVCacheLayout.V41_FP4)
        meta = get_mla_metadata()

        def decode():
            return flash_mla_with_kvcache(q, k0, None, None, 512, *meta, indices=i0, topk_length=l0,
                                          attn_sink=sink, is_fp8_kvcache=True, extra_k_cache=k1,
                                          extra_indices_in_kvcache=i1, extra_topk_length=l1, softmax_scale=scale)

        decode()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, lse = decode()
        for replay in range(3):
            if replay == 1:
                l0.copy_(torch.tensor([0, -1, 8, 2**31 - 1, 1], device="cuda"))
                l1.copy_(torch.tensor([-5, 91, 0, 31, 2**31 - 1], device="cuda"))
            if replay == 2:
                i0.fill_(-1)
                i1.fill_(2**31 - 1)
            graph.replay()
            chunks, masks = [], []
            for ref, idx, lengths in ((ref0, i0, l0), (ref1, i1, l1)):
                valid = (idx >= 0) & (idx < len(ref)) & (
                    torch.arange(idx.size(-1), device="cuda")[None, None, :] < lengths[:, None, None])
                chunks.append(ref[idx.long().clamp(0, len(ref) - 1)].flatten(0, 1).float())
                masks.append(valid.flatten(0, 1))
            values, valid = torch.cat(chunks, dim=1), torch.cat(masks, dim=1)
            scores = torch.bmm(q.flatten(0, 1).float(), values.mT) * scale
            scores.masked_fill_(~valid[:, None, :], -float("inf"))
            logs = scores.logsumexp(dim=-1)
            p = (scores - torch.logaddexp(logs, sink)[..., None]).exp().nan_to_num()
            expected = torch.bmm(p, values).view(b, sq, h, 512)
            logs = torch.where(valid.any(1)[:, None], logs, float("inf")).view(b, sq, h).transpose(1, 2)
            torch.testing.assert_close(out.float(), expected, atol=.001, rtol=.016)
            torch.testing.assert_close(lse, logs, atol=2e-5, rtol=2e-5)
