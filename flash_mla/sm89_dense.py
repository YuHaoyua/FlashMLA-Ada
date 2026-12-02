"""Ada MLA with an explicit shared-memory KV tile for both tensor-core products."""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout, DotOperandLayout, NVMMADistributedLayout, SliceLayout, SwizzledSharedLayout,
)
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2


@gluon.jit
def _prefetch(K, I, buf, rot, stage, block, live_block, length, num_pages, b, kh,
              KS0: gl.constexpr, KS1: gl.constexpr, KS2: gl.constexpr, IS0: gl.constexpr,
              BN: gl.constexpr, PAGE: gl.constexpr, DIM: gl.constexpr, BL: gl.constexpr,
              INDEXED: gl.constexpr, ISH: gl.constexpr):
    token = block * BN
    n = gl.arange(0, BN, layout=gl.constexpr(SliceLayout(1, BL)))
    d = gl.arange(0, 512, layout=gl.constexpr(SliceLayout(0, BL)))
    index = I + b.to(gl.int64) * IS0
    if INDEXED:
        page = gl.load(index + kh * ISH + token + n, live_block & (token + n < length), -1)
        live_page = (page >= 0) & (page < num_pages)
        row = K + page.to(gl.int64) * KS0 + kh.to(gl.int64) * KS2
        valid = live_page
    else:
        page = gl.load(index + token // PAGE, live_block, -1)
        live_page = (page >= 0) & (page < num_pages)
        row = K + page.to(gl.int64) * KS0 + (token % PAGE + n) * KS1 + kh * KS2
        valid = (token + n < length) & live_page
    async_copy.async_copy_global_to_shared(buf.index(stage), row[:, None] + d[None, :], valid[:, None])
    if DIM == 576:
        tail = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, BL)))
        async_copy.async_copy_global_to_shared(rot.index(stage), row[:, None] + 512 + tail[None, :], valid[:, None])
    async_copy.commit_group()
    return live_page


@gluon.jit
def _tiled_mla(Q, K, I, Len, O, M, Z, Scale, NUM_PAGES,
           QS0: gl.constexpr, QS1: gl.constexpr, QS2: gl.constexpr,
           KS0: gl.constexpr, KS1: gl.constexpr, KS2: gl.constexpr,
           IS0: gl.constexpr, BATCH: gl.constexpr, SQ: gl.constexpr,
           HQ: gl.constexpr, HK: gl.constexpr, DIM: gl.constexpr,
           CAP: gl.constexpr, PAGE: gl.constexpr, CAUSAL: gl.constexpr,
           BH: gl.constexpr, BN: gl.constexpr, SPLITS: gl.constexpr, WM: gl.constexpr, STAGES: gl.constexpr,
           Sink=None, INDEXED: gl.constexpr = False, ISH: gl.constexpr = 0,
           STAGE_Q: gl.constexpr = False):
    b = gl.program_id(0)
    htile = gl.program_id(1)
    s = htile % SQ
    tile = htile // SQ
    split = gl.program_id(2)
    GROUP: gl.constexpr = HQ // HK
    kh = tile // gl.cdiv(GROUP, BH)
    h0 = tile % gl.cdiv(GROUP, BH) * BH
    NW: gl.constexpr = gl.num_warps()
    BL: gl.constexpr = BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    SM: gl.constexpr = SwizzledSharedLayout(8, 1, 8, [1, 0])
    MMA: gl.constexpr = NVMMADistributedLayout([2, 0], [WM, NW // WM], [16, 8])
    A: gl.constexpr = DotOperandLayout(0, MMA, 2)
    B: gl.constexpr = DotOperandLayout(1, MMA, 2)
    dtype: gl.constexpr = K.dtype.element_ty

    local_h = h0 + gl.arange(0, BH, layout=gl.constexpr(SliceLayout(1, BL)))
    h = kh * GROUP + local_h
    d = gl.arange(0, 512, layout=gl.constexpr(SliceLayout(0, BL)))
    qptr = Q + b.to(gl.int64) * QS0 + s.to(gl.int64) * QS1 + h[:, None].to(gl.int64) * QS2
    if STAGE_Q:
        # Keep half of Q in shared memory while the FP32 output occupies the
        # register file. Both 256-channel halves contribute to the same logits.
        half = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, BL)))
        q_high = gl.convert_layout(gl.load(qptr + 256 + half[None, :], local_h[:, None] < GROUP, 0), A)
        q_low = gl.allocate_shared_memory(dtype, [BH, 256], layout=gl.constexpr(SM))
        async_copy.async_copy_global_to_shared(q_low, qptr + half[None, :], local_h[:, None] < GROUP)
        async_copy.commit_group()
        async_copy.wait_group(0)
    else:
        q = gl.convert_layout(gl.load(qptr + d[None, :], local_h[:, None] < GROUP, 0), A)
    if DIM == 576:
        tail = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, BL)))
        qr = gl.convert_layout(gl.load(qptr + 512 + tail[None, :], local_h[:, None] < GROUP, 0), A)

    length = CAP if Len is None else gl.minimum(gl.maximum(gl.load(Len + b), 0), CAP)
    if CAUSAL:
        length = gl.maximum(0, length - (SQ - 1 - s))
    blocks = gl.cdiv(length, BN)
    per_split = gl.cdiv(blocks, SPLITS)
    begin = per_split * split
    end = gl.minimum(begin + per_split, blocks)
    acc = gl.full((BH, 512), 0, gl.float32, layout=gl.constexpr(MMA))
    m = gl.full((BH,), -float("inf"), gl.float32, layout=gl.constexpr(SliceLayout(1, MMA)))
    z = gl.full((BH,), 0, gl.float32, layout=gl.constexpr(SliceLayout(1, MMA)))
    lanes = gl.arange(0, BN, layout=gl.constexpr(SliceLayout(0, MMA)))
    buffers = gl.allocate_shared_memory(dtype, [STAGES, BN, 512], layout=gl.constexpr(SM))
    if DIM == 576:
        tails = gl.allocate_shared_memory(dtype, [STAGES, BN, 64], layout=gl.constexpr(SM))
    else:
        tails = None
    if STAGES == 2:
        next_live = _prefetch(K, I, buffers, tails, 0, begin, begin < end, length, NUM_PAGES, b, kh,
                              KS0, KS1, KS2, IS0, BN, PAGE, DIM, BL, INDEXED, ISH)
    for block in range(begin, end):
        token = block * BN
        if STAGES == 2:
            stage = (block - begin) % 2
            live_page = next_live
            next_live = _prefetch(K, I, buffers, tails, 1 - stage, block + 1, block + 1 < end, length,
                                  NUM_PAGES, b, kh, KS0, KS1, KS2, IS0, BN, PAGE, DIM, BL, INDEXED, ISH)
            async_copy.wait_group(1)
        else:
            stage = 0
            live_page = _prefetch(K, I, buffers, tails, stage, block, True, length, NUM_PAGES, b, kh,
                                  KS0, KS1, KS2, IS0, BN, PAGE, DIM, BL, INDEXED, ISH)
            async_copy.wait_group(0)
        buf = buffers.index(stage)
        if DIM == 576:
            rot = tails.index(stage)
        scores = gl.full((BH, BN), 0, gl.float32, layout=gl.constexpr(MMA))
        if STAGE_Q:
            k_low = buf.slice(0, 256, 1).permute((1, 0)).load(layout=gl.constexpr(B))
            scores = mma_v2(q_low.load(layout=gl.constexpr(A)), k_low, scores)
            k_high = buf.slice(256, 256, 1).permute((1, 0)).load(layout=gl.constexpr(B))
            scores = mma_v2(q_high, k_high, scores)
        else:
            scores = mma_v2(q, buf.permute((1, 0)).load(layout=gl.constexpr(B)), scores)
        if DIM == 576:
            scores = mma_v2(qr, rot.permute((1, 0)).load(layout=gl.constexpr(B)), scores)
        if INDEXED:
            valid = gl.convert_layout(live_page, gl.constexpr(SliceLayout(0, MMA)))
        else:
            valid = (token + lanes < length) & live_page
        scores = gl.where(valid[None, :],
                          scores * (Scale * 1.4426950408889634), -float("inf"))
        nm = gl.maximum(m, gl.max(scores, 1))
        safe = gl.where(nm == -float("inf"), 0., nm)
        rescale = gl.exp2(m - safe)
        weights = gl.exp2(scores - safe[:, None])
        ap = gl.convert_layout(weights.to(dtype), A)
        acc = mma_v2(ap, buf.load(layout=gl.constexpr(B)), acc * rescale[:, None])
        z = z * rescale + gl.sum(weights, 1)
        m = nm

    if STAGES == 2:
        async_copy.wait_group(0)
    h_out = kh * GROUP + h0 + gl.arange(0, BH, layout=gl.constexpr(SliceLayout(1, MMA)))
    hmask = h_out < (kh + 1) * GROUP
    idx = ((split.to(gl.int64) * BATCH + b) * SQ + s) * HQ + h_out
    if SPLITS > 1:
        gl.store(M + idx, m * 0.6931471805599453, hmask)
        gl.store(Z + idx, z, hmask)
    else:
        lse = gl.where(z > 0., (m + gl.log2(z)) * 0.6931471805599453, float("inf"))
        gain = 1. / gl.where(z > 0., z, 1.)
        if Sink is not None:
            sink = gl.load(Sink + h_out, hmask, 0.)
            gain = gl.where(z > 0., gain / (1. + gl.exp(sink - lse)), 0.)
        acc *= gain[:, None]
        gl.store(Z + idx, lse, hmask)
        if INDEXED:
            gl.store(M + idx, m * 0.6931471805599453, hmask)
    d_out = gl.arange(0, 512, layout=gl.constexpr(SliceLayout(0, MMA)))
    gl.store(O + idx[:, None] * 512 + d_out[None, :], acc, hmask[:, None])


def _run(q, cache, indices, lengths, scale, causal, bh, bn, warps, wm, parts, stages=1):
    from .sm89 import _merge

    b, sq, h, dim = q.shape
    hk = cache.size(2)
    rows = b * sq
    capacity = indices.shape[-1] * cache.size(1)
    out = torch.empty((b, sq, h, 512), device=q.device, dtype=q.dtype)
    lse = torch.empty((b, sq, h), device=q.device, dtype=torch.float32)
    if parts > 1:
        acc = torch.empty((parts, b, sq, h, 512), device=q.device, dtype=torch.float32)
        m = torch.empty((parts, b, sq, h), device=q.device, dtype=torch.float32)
        z = torch.empty_like(m)
    else:
        acc, m, z = out, None, lse
    grid = (b, triton.cdiv(h // hk, bh) * hk * sq, parts)
    _tiled_mla[grid](q, cache, indices, lengths, acc, m, z, scale, cache.size(0),
                 *q.stride()[:3], *cache.stride()[:3], indices.stride(0), b, sq, h, hk, dim, capacity,
                 cache.size(1), causal, bh, bn, parts, wm, stages, num_warps=warps)
    if parts > 1:
        bd = 512 if parts <= 16 and rows * h >= 80 else 128
        _merge[(rows * h, 512 // bd)](acc, m, z, None, out, None, lse, rows * h, h, parts,
                                      triton.next_power_of_2(parts), bd, num_warps=4)
    return out, lse.transpose(1, 2)


def try_dense(q, cache, table, lengths, scale, causal):
    """Return None for shapes, strides and alignments handled by the general Ada kernel."""
    b, sq, h, _ = q.shape
    hk, page = cache.size(2), cache.size(1)
    capacity = table.size(1) * page
    group = h // hk
    if (not b or not sq or group < 16 or page % 32 or table.stride(1) != 1 or capacity < 128
            or cache.data_ptr() % 16 or any(s % 8 for s in cache.stride()[:3])):
        return None

    # A 16-head tile uses one warp along M. Four warps span the 512-wide
    # output, leaving enough registers for its FP32 online accumulation.
    # Larger tiles reuse each KV load across more query heads. Double-buffer
    # them when there are enough tokens or concurrent requests to overlap
    # copies with tensor-core work.
    wide = group >= 32 and capacity >= 2048 and (b * sq > 1 or capacity > 2048)
    bh, warps, wm = (32, 8, 2) if wide else (16, 4, 1)
    stages = 2 if wide or capacity >= 8192 else 1
    head_tiles = hk * triton.cdiv(group, bh)
    # The generic paged kernel places all query positions on grid X and uses
    # 64-bit offsets for unusually large page/head strides.
    if (sq * head_tiles > 65535 or (page - 1) * cache.stride(1) >= 2**31
            or (hk - 1) * cache.stride(2) >= 2**31):
        return None
    grid = b * sq * head_tiles
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    if sq == 1 and grid * 5 >= sms * 4:
        # A nearly full wave is faster than writing and merging partials.
        parts = 1
    elif sq > 1 and grid * 5 <= 2 * sms and 512 <= capacity <= 8192 and group >= 32:
        # Low-concurrency multi-token decode can spend more time writing and
        # merging splits than it gains from extra CTAs. Prefer the first wave,
        # or a second when it fills a larger fraction of the available SMs.
        first_wave = sms // grid
        two_waves = (2 * sms) // grid
        parts = two_waves if two_waves > 2 * first_wave else first_wave
        parts = min(64, parts, triton.cdiv(capacity, 32))
    else:
        waves = 4 if sq > 1 else 2 if b > 1 and capacity <= 2048 else 1
        parts = max(1, min(64, triton.cdiv(waves * sms, grid), triton.cdiv(capacity, 32)))
    with torch.cuda.device(q.device):
        return _run(q, cache, table, lengths, scale, causal, bh, 32, warps, wm, parts, stages)


def try_prefill(q, kv, indices, scale, sink, lengths):
    rows, heads, dim = q.shape
    group = heads // kv.size(1)
    # The gather and both matrix products share 32-token tiles. Short windows
    # and low parallelism benefit from the general split-K kernel.
    if (rows * kv.size(1) * triton.cdiv(group, 32) < 80 or group < 32 or indices.size(-1) < 512
            or kv.data_ptr() % 16 or any(s % 8 for s in kv.stride()[:2])):
        return None
    if (kv.size(1) - 1) * indices.stride(1) >= 2**31:
        return None
    out = torch.empty((rows, heads, 512), dtype=q.dtype, device=q.device)
    maxima = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(maxima)
    bh = 64 if dim == 512 and group >= 64 and rows >= 1024 else 32
    stage_q = bh == 64 and q.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in q.stride()[:2])
    # With 32 query heads per tile the KV double buffer fits in Ada shared
    # memory. Gather the next set of token rows while MMA consumes this one.
    stages = 2 if bh == 32 else 1
    grid = (rows, kv.size(1) * triton.cdiv(group, bh))
    with torch.cuda.device(q.device):
        _tiled_mla[grid](q, kv, indices, lengths, out, maxima, lse, scale, kv.size(0),
                         q.stride(0), 0, q.stride(1), kv.stride(0), 0, kv.stride(1),
                         indices.stride(0), rows, 1, heads, kv.size(1), dim, indices.size(-1),
                         1, False, bh, 32, 1, bh // 16, stages, sink, True, indices.stride(1), stage_q, num_warps=8)
    return out, maxima, lse
