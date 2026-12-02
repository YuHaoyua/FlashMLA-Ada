"""Mixed- and single-format quantized MLA on Ada. A CTA shares each dequantized tile across query heads and both products."""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout, DotOperandLayout, NVMMADistributedLayout, SliceLayout, SwizzledSharedLayout,
)
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@gluon.jit
def _repeat8(x, LAYOUT: gl.constexpr, BN: gl.constexpr):
    x2 = gl.reshape(gl.join(x, x), (BN, 128))
    x4 = gl.reshape(gl.join(x2, x2), (BN, 256))
    return gl.convert_layout(gl.reshape(gl.join(x4, x4), (BN, 512)), LAYOUT)


@gluon.jit
def _unpack_tile(K, token, valid, d, page_stride, PAGE: gl.constexpr, FORMAT: gl.constexpr,
                 LAYOUT: gl.constexpr, BN: gl.constexpr):
    t = gl.maximum(token, 0)
    page = K + (t // PAGE).to(gl.int64) * page_stride
    slot = (t % PAGE).to(gl.int64)
    if FORMAT == 0:
        return gl.load((page + slot * 512)[:, None] + d[None, :], valid[:, None], 0)
    elif FORMAT == 528:
        W: gl.constexpr = gl.num_warps()
        SLD: gl.constexpr = BlockedLayout([1, 1], [4, 8], [W, 1], [1, 0])
        SLD_ROW: gl.constexpr = SliceLayout(1, SLD)
        data = gl.load((page + slot * 512)[:, None] + d[None, :], valid[:, None], 0)
        g = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, SLD)))
        ep = gl.convert_layout(page + PAGE * 512 + slot * 16, SLD_ROW)
        ev = gl.convert_layout(valid, SLD_ROW)
        exp64 = gl.load(ep[:, None] + (g // 4)[None, :], ev[:, None], 127)
        bits = gl.where(exp64 == 0, 0x00400000, exp64.to(gl.uint32) << 23)
        sc64 = gl.where(exp64 == 255, float("nan"), bits.to(gl.float32, bitcast=True))
        scale = _repeat8(sc64, LAYOUT, BN)
        return (data.to(gl.float8e4nv, bitcast=True).to(gl.float16).to(gl.float32) * scale).to(gl.bfloat16)
    elif FORMAT == 656:
        W: gl.constexpr = gl.num_warps()
        SLD: gl.constexpr = BlockedLayout([1, 1], [4, 8], [W, 1], [1, 0])
        SLD_ROW: gl.constexpr = SliceLayout(1, SLD)
        row = page + slot * 656
        data = gl.load(row[:, None] + d[None, :], valid[:, None], 0)
        g = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, SLD)))
        sf = gl.convert_layout((row + 512).to(gl.pointer_type(gl.float32)), SLD_ROW)
        sv = gl.convert_layout(valid, SLD_ROW)
        sc64 = gl.load(sf[:, None] + (g // 16)[None, :], sv[:, None], 0.)
        scale = _repeat8(sc64, LAYOUT, BN)
        return (data.to(gl.float8e4nv, bitcast=True).to(gl.float16).to(gl.float32) * scale).to(gl.bfloat16)
    elif FORMAT == 672:
        W: gl.constexpr = gl.num_warps()
        SLD: gl.constexpr = BlockedLayout([1, 1], [4, 8], [W, 1], [1, 0])
        SLD_ROW: gl.constexpr = SliceLayout(1, SLD)
        row = page + slot * 672
        data = gl.load(row[:, None] + d[None, :], valid[:, None], 0).to(gl.int8, bitcast=True)
        g = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, SLD)))
        sf = gl.convert_layout((row + 512).to(gl.pointer_type(gl.float16)), SLD_ROW)
        sv = gl.convert_layout(valid, SLD_ROW)
        sc64 = gl.load(sf[:, None] + (g // 4)[None, :], sv[:, None], 0)
        scale = _repeat8(sc64, LAYOUT, BN)
        return data.to(gl.float16) * scale
    else:
        gl.static_assert(FORMAT == 288)
        byte = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, LAYOUT)))
        data = gl.load((page + slot * 256)[:, None] + byte[None, :], valid[:, None], 0)
        scale = gl.load((page + PAGE * 256 + slot * 32)[:, None] + byte[None, :] // 8, valid[:, None], 0)
        scale_bits = scale.to(gl.float8e4nv, bitcast=True).to(gl.float16).to(gl.uint16, bitcast=True).to(gl.uint32)
        # E2M1 magnitudes occupy only the high byte of a binary16. The first
        # PRMT looks up both magnitudes, the second applies their source signs.
        # Every finite E2M1 * E4M3 product is exactly representable in binary16.
        packed = gl.inline_asm_elementwise(
            asm="""{
                .reg .b32 sel,mag,sign,pair;
                and.b32 sel,$1,0x77;
                prmt.b32 mag,0x3e3c3800,0x46444240,sel;
                prmt.b32 sign,0x80808080,0x80808080,$1;
                shl.b32 sign,sign,7;
                lop3.b32 mag,mag,sign,0x80808080,0xf8;
                prmt.b32 pair,0,mag,0x5040;
                mul.rn.f16x2 $0,pair,$2;
            }""",
            constraints="=r,r,r", args=[data.to(gl.uint32), scale_bits | (scale_bits << 16)],
            dtype=gl.uint32, is_pure=True, pack=1,
        )
        lo = packed.to(gl.uint16).to(gl.float16, bitcast=True).to(gl.bfloat16)
        hi = (packed >> 16).to(gl.uint16).to(gl.float16, bitcast=True).to(gl.bfloat16)
        return gl.convert_layout(gl.reshape(gl.join(lo, hi), (BN, 512)), LAYOUT)


@gluon.jit
def _unpack_rope(K, token, valid, td, page_stride, PAGE: gl.constexpr, FORMAT: gl.constexpr):
    t = gl.maximum(token, 0)
    page = K + (t // PAGE).to(gl.int64) * page_stride
    slot = (t % PAGE).to(gl.int64)
    if FORMAT == 656:
        rope = (page + slot * 656 + 528).to(gl.pointer_type(gl.bfloat16))
        return gl.load(rope[:, None] + td[None, :], valid[:, None], 0)
    else:
        gl.static_assert(FORMAT == 672)
        rope = (page + slot * 672 + 544).to(gl.pointer_type(gl.float16))
        return gl.load(rope[:, None] + td[None, :], valid[:, None], 0)


@gluon.jit
def _accumulate_cache(q_low, q_high, q_rope, tile, rot, K, I, L, b, acc, m, z, d, td, scale, pages, page_stride,
                      PAGE: gl.constexpr, FORMAT: gl.constexpr, CAP, DIM: gl.constexpr,
                      BH: gl.constexpr, BN: gl.constexpr, LD: gl.constexpr, MMA: gl.constexpr,
                      A: gl.constexpr, B: gl.constexpr, OUT_DTYPE: gl.constexpr):
    n = gl.arange(0, BN, layout=gl.constexpr(SliceLayout(1, LD)))
    length = CAP if L is None else gl.minimum(CAP, gl.maximum(0, gl.load(L + b)))
    for block in range(gl.cdiv(length, BN)):
        off = block * BN + n
        token = gl.load(I + off, off < length, -1)
        valid = (token >= 0) & (token // PAGE < pages)
        tile.store(_unpack_tile(K, token, valid, d, page_stride, PAGE, FORMAT, LD, BN))
        scores = gl.full((BH, BN), 0., gl.float32, layout=MMA)
        scores = mma_v2(q_low.load(layout=A), tile.slice(0, 256, 1).permute((1, 0)).load(layout=B), scores)
        scores = mma_v2(q_high, tile.slice(256, 256, 1).permute((1, 0)).load(layout=B), scores)
        if DIM == 576:
            rot.store(_unpack_rope(K, token, valid, td, page_stride, PAGE, FORMAT))
            scores = mma_v2(q_rope, rot.permute((1, 0)).load(layout=B), scores)
        keep = gl.convert_layout(valid, gl.constexpr(SliceLayout(0, MMA)))
        scores = gl.where(keep[None, :], scores * (scale * 1.4426950408889634), -float("inf"))
        new_m = gl.maximum(m, gl.max(scores, 1))
        safe_m = gl.where(new_m == -float("inf"), 0., new_m)
        alpha = gl.exp2(m - safe_m)
        p = gl.exp2(scores - safe_m[:, None])
        p_mma = gl.convert_layout(p.to(OUT_DTYPE), A)
        acc = mma_v2(p_mma, tile.load(layout=B), acc * alpha[:, None])
        z = z * alpha + gl.sum(p, 1)
        m = new_m
    return acc, m, z


@gluon.jit
def _quantized_mla_kernel(Q, K0, I0, L0, K1, I1, L1, Sink, Out, Lse,
                          QS0, QS1, QS2, KS0, KS1, IS00, IS01, IS10, IS11, NP0, NP1, scale,
                          ROWS, SQ: gl.constexpr, H: gl.constexpr, DIM: gl.constexpr,
                          P0: gl.constexpr, P1: gl.constexpr, F0: gl.constexpr, F1: gl.constexpr,
                          N0, N1, BH: gl.constexpr, BN: gl.constexpr,
                          ROW_GROUP: gl.constexpr):
    W: gl.constexpr = gl.num_warps()
    WM: gl.constexpr = BH // 16
    LD: gl.constexpr = BlockedLayout([1, 8], [4, 8], [W, 1], [1, 0])
    SM: gl.constexpr = SwizzledSharedLayout(8, 1, 8, [1, 0])
    MMA: gl.constexpr = NVMMADistributedLayout([2, 0], [WM, W // WM], [16, 8])
    A: gl.constexpr = DotOperandLayout(0, MMA, 2)
    B: gl.constexpr = DotOperandLayout(1, MMA, 2)
    DTYPE: gl.constexpr = gl.float16 if F0 == 672 else gl.bfloat16
    row = gl.program_id(0).to(gl.int64)
    if ROW_GROUP:
        row += gl.program_id(2).to(gl.int64) * ROW_GROUP
        if row >= ROWS:
            return
    b, s = row // SQ, row % SQ
    ht = gl.program_id(1)
    h = ht * BH + gl.arange(0, BH, layout=gl.constexpr(SliceLayout(1, LD)))
    half = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, LD)))
    q = Q + b * QS0 + s * QS1 + h[:, None].to(gl.int64) * QS2 + half[None, :]
    q_high = gl.convert_layout(gl.load(q + 256, h[:, None] < H, 0), A)
    # Keep half of Q in shared memory to make room for up to 64 heads of FP32 accumulators.
    q_low = gl.allocate_shared_memory(DTYPE, [BH, 256], layout=SM)
    q_low.store(gl.load(q, h[:, None] < H, 0))
    if DIM == 576:
        td = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, LD)))
        q_rope_ptr = Q + b * QS0 + s * QS1 + h[:, None].to(gl.int64) * QS2 + 512 + td[None, :]
        q_rope = gl.convert_layout(gl.load(q_rope_ptr, h[:, None] < H, 0), A)
        rot = gl.allocate_shared_memory(DTYPE, [BN, 64], layout=SM)
    else:
        td = None
        q_rope = None
        rot = None
    tile = gl.allocate_shared_memory(DTYPE, [BN, 512], layout=SM)
    acc = gl.full((BH, 512), 0., gl.float32, layout=MMA)
    m = gl.full((BH,), -float("inf"), gl.float32, layout=gl.constexpr(SliceLayout(1, MMA)))
    z = gl.full((BH,), 0., gl.float32, layout=gl.constexpr(SliceLayout(1, MMA)))
    d = gl.arange(0, 512, layout=gl.constexpr(SliceLayout(0, LD)))
    acc, m, z = _accumulate_cache(q_low, q_high, q_rope, tile, rot, K0, I0 + b * IS00 + s * IS01, L0, b,
                                   acc, m, z, d, td, scale, NP0, KS0, P0, F0, N0, DIM, BH, BN, LD, MMA, A, B, DTYPE)
    if K1 is not None:
        acc, m, z = _accumulate_cache(q_low, q_high, q_rope, tile, rot, K1, I1 + b * IS10 + s * IS11, L1, b,
                                       acc, m, z, d, td, scale, NP1, KS1, P1, F1, N1, DIM, BH, BN, LD, MMA, A, B, DTYPE)
    lse = gl.where(z > 0., (m + gl.log2(z)) * 0.6931471805599453, float("inf"))
    gain = 1. / gl.where(z > 0., z, 1.)
    ho = ht * BH + gl.arange(0, BH, layout=gl.constexpr(SliceLayout(1, MMA)))
    if Sink is not None:
        sink = gl.load(Sink + ho, ho < H, 0.)
        gain = gl.where(z > 0., gain / (1. + gl.exp(sink - lse)), 0.)
    dv = gl.arange(0, 512, layout=gl.constexpr(SliceLayout(0, MMA)))
    offset = row * H + ho
    gl.store(Out + offset[:, None] * 512 + dv[None, :], acc * gain[:, None], ho[:, None] < H)
    gl.store(Lse + offset, lse, ho < H)


def try_quantized(q, primary, extra, scale, sink):
    k0, i0, l0, f0 = primary
    b, sq, h, dim = q.shape
    rows = b * sq
    if f0 not in (528, 656, 672):
        return None
    if extra is not None:
        k1, i1, l1, f1 = extra
        if f1 not in (528, 288, 656, 672) or min(i0.size(-1), i1.size(-1)) < 32:
            return None
        ks1, is10, is11, np1, p1, n1 = k1.stride(0), i1.stride(0), i1.stride(1), k1.size(0), k1.size(1), i1.size(-1)
    else:
        if i0.size(-1) < 32:
            return None
        k1 = i1 = l1 = None
        ks1 = is10 = is11 = np1 = f1 = n1 = 0
        p1 = 1
    bh = 64 if h >= 64 else 32 if h >= 32 else 0
    if bh == 0 or triton.cdiv(h, bh) > 65535:
        return None
    bn = 32
    out = torch.empty((b, sq, h, 512), dtype=q.dtype, device=q.device)
    lse = torch.empty((b, sq, h), dtype=torch.float32, device=q.device)
    group = 32 if h > bh and triton.cdiv(rows, 32) <= 65535 else 0
    grid = (group, triton.cdiv(h, bh), triton.cdiv(rows, group)) if group else (rows, triton.cdiv(h, bh))
    with torch.cuda.device(q.device):
        _quantized_mla_kernel[grid](
            q, k0, i0, l0, k1, i1, l1, sink, out, lse, *q.stride()[:3],
            k0.stride(0), ks1, *i0.stride()[:2], is10, is11, k0.size(0), np1, scale,
            rows, sq, h, dim, k0.size(1), p1, f0, f1, i0.size(-1), n1, bh, bn, group, num_warps=8,
        )
    return out, lse.transpose(1, 2), None, None
