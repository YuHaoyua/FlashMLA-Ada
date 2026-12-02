"""Dual-cache sparse attention on Ada."""

import torch
import triton
import triton.language as tl

from .sm89 import _finish, _load_kv, _merge, _mla_kernel


@triton.jit
def _accumulate_scope(q_lo, q_hi, kv, index, length, npages, stride, scale, d, m, z, acc_lo, acc_hi,
                      page_size: tl.constexpr, fmt: tl.constexpr, BN: tl.constexpr):
    for i in range(tl.cdiv(length, BN)):
        n = i * BN + tl.arange(0, BN)
        token = tl.load(index + n, n < length, -1)
        page = tl.maximum(token, 0) // page_size
        slot = tl.maximum(token, 0) % page_size
        valid = (token >= 0) & (page < npages)
        v_lo = _load_kv(kv, page, slot, 0, valid, d, stride, 0, 0, page_size, fmt, False)
        v_hi = _load_kv(kv, page, slot, 0, valid, d + 256, stride, 0, 0, page_size, fmt, False)
        scores = tl.dot(q_lo, tl.trans(v_lo))
        scores = tl.dot(q_hi, tl.trans(v_hi), scores)
        scores = tl.where(valid[None, :], scores * (scale * 1.4426950408889634), -float("inf"))

        new_m = tl.maximum(m, tl.max(scores, 1))
        safe_m = tl.where(new_m == -float("inf"), 0., new_m)
        alpha = tl.exp2(m - safe_m)
        p = tl.exp2(scores - safe_m[:, None])
        p_mma = p.to(v_lo.dtype)
        acc_lo = tl.dot(p_mma, v_lo, acc_lo * alpha[:, None])
        acc_hi = tl.dot(p_mma, v_hi, acc_hi * alpha[:, None])
        z = z * alpha + tl.sum(p, 1)
        m = new_m
    return m, z, acc_lo, acc_hi


@triton.jit
def _dual_mla_kernel(Q, K0, I0, L0, K1, I1, L1, Sink, Out, Lse,
                     QS0, QS1, QS2, KS0, KS1, IS00, IS01, IS10, IS11,
                     NP0, NP1, scale, SQ: tl.constexpr, HQ: tl.constexpr,
                     P0: tl.constexpr, P1: tl.constexpr, F0: tl.constexpr, F1: tl.constexpr,
                     CAP0: tl.constexpr, CAP1: tl.constexpr,
                     BH: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(2).to(tl.int64) * tl.num_programs(0) + tl.program_id(0)
    b, s = row // SQ, row % SQ
    heads = tl.program_id(1) * BH + tl.arange(0, BH)
    hmask = heads < HQ
    d = tl.arange(0, 256)
    q = Q + b * QS0 + s * QS1 + heads[:, None].to(tl.int64) * QS2
    q_lo = tl.load(q + d[None, :], hmask[:, None], 0)
    q_hi = tl.load(q + 256 + d[None, :], hmask[:, None], 0)
    m = tl.full((BH,), -float("inf"), tl.float32)
    z = tl.full((BH,), 0., tl.float32)
    acc_lo = tl.full((BH, 256), 0., tl.float32)
    acc_hi = tl.full((BH, 256), 0., tl.float32)
    # Keep a single softmax state across the two differently packed KV caches.
    length = CAP0
    if L0 is not None:
        length = tl.maximum(0, tl.minimum(CAP0, tl.load(L0 + b)))
    m, z, acc_lo, acc_hi = _accumulate_scope(
        q_lo, q_hi, K0, I0 + b * IS00 + s * IS01, length, NP0, KS0, scale, d,
        m, z, acc_lo, acc_hi, P0, F0, BN)
    length = CAP1
    if L1 is not None:
        length = tl.maximum(0, tl.minimum(CAP1, tl.load(L1 + b)))
    m, z, acc_lo, acc_hi = _accumulate_scope(
        q_lo, q_hi, K1, I1 + b * IS10 + s * IS11, length, NP1, KS1, scale, d,
        m, z, acc_lo, acc_hi, P1, F1, BN)
    gain, lse = _finish(m * 0.6931471805599453, z, Sink, heads, hmask)
    offset = row * HQ + heads
    dest = Out + offset[:, None] * 512 + d[None, :]
    tl.store(dest, acc_lo * gain[:, None], hmask[:, None])
    tl.store(dest + 256, acc_hi * gain[:, None], hmask[:, None])
    tl.store(Lse + offset, lse, hmask)


@triton.jit
def _dual_split_kernel(Q, K0, I0, L0, K1, I1, L1, Acc, Max, Sum,
                       QS0, QS1, QS2, KS0, KS1, IS00, IS01, IS10, IS11, rows, NP0, NP1, scale,
                       SQ: tl.constexpr, HQ: tl.constexpr, P0: tl.constexpr, P1: tl.constexpr,
                       F0: tl.constexpr, F1: tl.constexpr, C0: tl.constexpr, C1: tl.constexpr,
                       S0: tl.constexpr, S1: tl.constexpr, BH: tl.constexpr, BN: tl.constexpr):
    # Give both scopes independent splits while scheduling their CTAs in one grid.
    if tl.program_id(2) < S0:
        _mla_kernel(Q, K0, I0, L0, None, Acc, Max, Sum, QS0, QS1, QS2, KS0, 0, 0, IS00, IS01, 0,
                    rows, NP0, C0, scale, SQ, HQ, HQ, 512, P0, F0, False, False, S0, True, BH, BN,
                    (C0 > 0) & (C0 <= S0 * BN))
    else:
        _mla_kernel(Q, K1, I1, L1, None, Acc, Max, Sum, QS0, QS1, QS2, KS1, 0, 0, IS10, IS11, 0,
                    rows, NP1, C1, scale, SQ, HQ, HQ, 512, P1, F1, False, False, S1, True, BH, BN,
                    (C1 > 0) & (C1 <= S1 * BN), S0)


@triton.jit
def _dequant_cache_src(K, Buf, stride, ntokens, bias, PAGE: tl.constexpr, FORMAT: tl.constexpr,
                      BT: tl.constexpr, BD: tl.constexpr):
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    valid = token < ntokens
    x = _load_kv(K, token // PAGE, token % PAGE, 0, valid, d, stride, 0, 0, PAGE, FORMAT, False)
    offset = (token + bias).to(tl.int64) * 512
    tl.store(Buf + offset[:, None] + d[None, :], x, valid[:, None])


@triton.jit
def _remap(I0, I1, L0, L1, Out, IS00, IS01, IS10, IS11, NP0, NP1, SQ: tl.constexpr,
           N0: tl.constexpr, N1: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    b, s = row // SQ, row % SQ
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    l0, l1 = N0, N1
    if L0 is not None:
        l0 = tl.minimum(l0, tl.load(L0 + b))
    if L1 is not None:
        l1 = tl.minimum(l1, tl.load(L1 + b))
    first = tl.load(I0 + b * IS00 + s * IS01 + n, n < l0, -1)
    second = tl.load(I1 + b * IS10 + s * IS11 + (n - N0), (n >= N0) & (n - N0 < l1), -1)
    first = tl.where((first >= 0) & (first < NP0), first, -1)
    second = tl.where((second >= 0) & (second < NP1), second + NP0, -1)
    tl.store(Out + row * (N0 + N1) + n, tl.where(n < N0, first, second), n < N0 + N1)


def dual_decode(q, primary, extra, scale, sink):
    k0, i0, l0, f0 = primary
    k1, i1, l1, f1 = extra
    b, sq, h, _ = q.shape
    rows = b * sq
    out = torch.empty((b, sq, h, 512), dtype=q.dtype, device=q.device)
    lse = torch.empty((b, sq, h), dtype=torch.float32, device=q.device)
    # Adjacent head tiles consume the same indexed KV. Limit the number of
    # intervening query rows so their second read can still hit L2.
    group_rows = 16 if h >= 128 else 32
    if rows % group_rows or rows // group_rows > 65535:
        group_rows = rows
    _dual_mla_kernel[(group_rows, triton.cdiv(h, 32), rows // group_rows)](
        q, k0, i0, l0, k1, i1, l1, sink, out, lse, *q.stride()[:3],
        k0.stride(0), k1.stride(0), *i0.stride()[:2], *i1.stride()[:2],
        k0.size(0), k1.size(0), scale, sq, h, k0.size(1), k1.size(1),
        f0, f1, i0.size(-1), i1.size(-1), 32, 64, num_warps=8, num_stages=1)
    return out, lse.transpose(1, 2), None, None


def split_decode(q, primary, extra, scale, sink):
    k0, i0, l0, f0 = primary
    k1, i1, l1, f1 = extra
    b, sq, h, _ = q.shape
    rows = b * sq
    bh, bn = (16 if rows == 1 and h <= 16 * 65535 else 32), 64
    tiles = triton.cdiv(h, bh)
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    target = min(64, triton.cdiv(2 * sms, rows * tiles))
    s0, s1 = (max(1, min(target, triton.cdiv(i.size(-1), bn))) for i in (i0, i1))
    splits = s0 + s1
    acc = torch.empty((splits, rows, h, 512), dtype=torch.float32, device=q.device)
    maxima = torch.empty((splits, rows, h), dtype=torch.float32, device=q.device)
    sums = torch.empty_like(maxima)
    out = torch.empty((b, sq, h, 512), dtype=q.dtype, device=q.device)
    lse = torch.empty((b, sq, h), dtype=torch.float32, device=q.device)
    _dual_split_kernel[(rows, tiles, splits)](
        q, k0, i0, l0, k1, i1, l1, acc, maxima, sums, *q.stride()[:3],
        k0.stride(0), k1.stride(0), *i0.stride()[:2], *i1.stride()[:2],
        rows, k0.size(0), k1.size(0), scale, sq, h, k0.size(1), k1.size(1),
        f0, f1, i0.size(-1), i1.size(-1), s0, s1, bh, bn, num_warps=8, num_stages=1)
    bd = 512 if splits <= 32 else 128
    _merge[(rows * h, 512 // bd)](acc, maxima, sums, sink, out, None, lse, rows * h, h,
                                  splits, triton.next_power_of_2(splits), bd, num_warps=4)
    return out, lse.transpose(1, 2), None, None


def expanded_decode(q, primary, extra, scale, sink):
    """Decode each physical token once when many queries reuse the same small cache."""
    from .sm89 import sparse_prefill_fwd

    k0, i0, l0, f0 = primary
    k1, i1, l1, f1 = extra
    sq = q.size(1)
    n0 = k0.size(0) * k0.size(1)
    n1 = k1.size(0) * k1.size(1)
    buf = torch.empty((n0 + n1, 1, 512), dtype=q.dtype, device=q.device)
    for k, n, bias, fmt in ((k0, n0, 0, f0), (k1, n1, n0, f1)):
        if n:
            _dequant_cache_src[(triton.cdiv(n, 16), 4)](
                k, buf, k.stride(0), n, bias, k.size(1), fmt, 16, 128, num_warps=4)
    width = i0.size(-1) + i1.size(-1)
    indices = torch.empty((sq, 1, width), dtype=i0.dtype, device=q.device)
    _remap[(sq, triton.cdiv(width, 256))](
        i0, i1, l0, l1, indices, *i0.stride()[:2], *i1.stride()[:2], n0, n1,
        sq, i0.size(-1), i1.size(-1), 256)
    out, _, lse = sparse_prefill_fwd(q[0], buf, indices, scale, 512, sink, None)
    return out[None], lse.T[None], None, None
