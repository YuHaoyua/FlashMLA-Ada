"""Ada tensor-core MLA. One CTA shares a tile of paged/gathered KV across query heads."""

import torch
import triton
import triton.language as tl


try:
    from .sm89_dense import try_dense, try_prefill
    from .sm89_quantized import try_quantized
except ImportError:
    try_dense = try_prefill = try_quantized = None  # Older Triton releases lack the Gluon Ada primitives.


@triton.jit
def _ue8m0(x):
    bits = x.to(tl.uint32) << 23
    bits = tl.where(x == 0, 0x00400000, bits)
    return tl.where(x == 255, float("nan"), bits.to(tl.float32, bitcast=True))


@triton.jit
def _load_e4m3(ptr, mask):
    return tl.load(ptr, mask, 0).to(tl.float8e4nv, bitcast=True).to(tl.float16)


@triton.jit
def _apply_scales(x, scales, GROUP: tl.constexpr):
    rows: tl.constexpr = x.shape[0]
    width: tl.constexpr = x.shape[1]
    grouped = x.to(tl.float32).reshape(rows, width // GROUP, GROUP)
    return (grouped * scales[:, :, None]).to(tl.bfloat16).reshape(rows, width)


@triton.jit
def _unpack_fp4(packed):
    rows: tl.constexpr = packed.shape[0]
    bytes_per_row: tl.constexpr = packed.shape[1]
    lo, hi = tl.split(packed.reshape(rows, bytes_per_row // 2, 2))
    codes = lo.to(tl.uint32) | (hi.to(tl.uint32) << 8)
    # Each PRMT selector nibble addresses one of eight E4M3 bytes encoding
    # the E2M1 magnitudes [0, .5, 1, 1.5, 2, 3, 4, 6]. PRMT sign extension
    # yields 0xff for a negative nibble and 0x80 for a positive nibble.
    values = tl.inline_asm_elementwise(
        asm="""{
            .reg .b32 sel, mag, sign;
            and.b32 sel, $1, 0x7777;
            prmt.b32 mag, 0x3c383000, 0x4c484440, sel;
            prmt.b32 sign, 0x80808080, 0x80808080, $1;
            shl.b32 sign, sign, 7;
            and.b32 sign, sign, 0x80808080;
            or.b32 $0, mag, sign;
        }""",
        constraints="=r,r", args=[codes], dtype=tl.uint32, is_pure=True, pack=1,
    )
    pairs = tl.join(values.to(tl.uint16), (values >> 16).to(tl.uint16)).reshape(rows, bytes_per_row)
    e4m3 = tl.join(pairs.to(tl.uint8), (pairs >> 8).to(tl.uint8)).reshape(rows, bytes_per_row * 2)
    return e4m3.to(tl.float8e4nv, bitcast=True).to(tl.float16)


@triton.jit
def _load_kv(KV, page, slot, kh, valid, d, KS0, KS1, KS2,
             PAGE: tl.constexpr, FORMAT: tl.constexpr, TAIL: tl.constexpr):
    base = KV + page.to(tl.int64) * KS0
    slot = slot.to(tl.int64)
    if FORMAT == 0:  # Unquantized dense decode or sparse prefill
        ptr = base + slot * KS1 + kh.to(tl.int64) * KS2
        return tl.load(ptr[:, None] + d[None, :], valid[:, None], 0)
    elif FORMAT == 672:  # Q8_0 + FP16 RoPE: 512 int8, 16 FP16 scales (group 32), 64 FP16 RoPE
        row = base + slot * 672
        if TAIL:
            rope = (row + 544).to(tl.pointer_type(tl.float16))
            return tl.load(rope[:, None] + (d - 512)[None, :], valid[:, None], 0)
        else:
            # Load 8 scales once per 256-channel panel and dequantize in FP16
            # (exact for int8 [-128..127] since FP16 represents integers up to 2048 losslessly).
            codes = tl.load(row[:, None] + d[None, :], valid[:, None], 0).to(tl.int8, bitcast=True)
            scales = (row + 512).to(tl.pointer_type(tl.float16))
            groups = (tl.min(d, 0) // 32) + tl.arange(0, 8)
            scale = tl.load(scales[:, None] + groups[None, :], valid[:, None], 0)
            rows_n: tl.constexpr = codes.shape[0]
            return (codes.to(tl.float16).reshape(rows_n, 8, 32) * scale[:, :, None]).reshape(rows_n, 256)
    elif FORMAT == 656:  # V3.2: FP8, four FP32 scales, then BF16 RoPE within the token
        row = base + slot * 656
        if TAIL:
            rope = (row + 528).to(tl.pointer_type(tl.bfloat16))
            return tl.load(rope[:, None] + (d - 512)[None, :], valid[:, None], 0)
        else:
            x = _load_e4m3(row[:, None] + d[None, :], valid[:, None])
            sf = (row + 512).to(tl.pointer_type(tl.float32))
            groups = tl.min(d, 0) // 128 + tl.arange(0, d.shape[0] // 128)
            scale = tl.load(sf[:, None] + groups[None, :], valid[:, None], 0.)
            return _apply_scales(x, scale, 128)
    elif FORMAT == 584:  # V4: 448 FP8 + 64 BF16, separate page-local scale rows
        row = base + slot * 576
        mask = valid[:, None] & (d < 448)[None, :]
        x = _load_e4m3(row[:, None] + d[None, :], mask)
        sf = base + PAGE * 576 + slot * 8
        groups = tl.min(d, 0) // 64 + tl.arange(0, d.shape[0] // 64)
        scale = _ue8m0(tl.load(sf[:, None] + groups[None, :], valid[:, None] & (groups < 7)[None, :], 127))
        rope = (row + 448).to(tl.pointer_type(tl.bfloat16))
        r = tl.load(rope[:, None] + (d - 448)[None, :], valid[:, None] & (d >= 448)[None, :], 0)
        return tl.where(d[None, :] < 448, _apply_scales(x, scale, 64), r)
    elif FORMAT == 528:  # V4.1 FP8, page-local scales per 32 channels
        data = base + slot * 512
        x = _load_e4m3(data[:, None] + d[None, :], valid[:, None])
        sf = base + PAGE * 512 + slot * 16
        groups = tl.min(d, 0) // 32 + tl.arange(0, d.shape[0] // 32)
        scale = _ue8m0(tl.load(sf[:, None] + groups[None, :], valid[:, None], 127))
        return _apply_scales(x, scale, 32)
    else:  # V4.1 FP4 extra cache: low nibble first, E4M3 scale per 16 channels
        tl.static_assert(FORMAT == 288)
        data = base + slot * 256
        byte = tl.min(d, 0) // 2 + tl.arange(0, d.shape[0] // 2)
        x = _unpack_fp4(tl.load(data[:, None] + byte[None, :], valid[:, None], 0))
        sf = base + PAGE * 256 + slot * 32
        groups = tl.min(d, 0) // 16 + tl.arange(0, d.shape[0] // 16)
        scale = _load_e4m3(sf[:, None] + groups[None, :], valid[:, None])
        return _apply_scales(x, scale, 16)


@triton.jit
def _finish(m, z, Sink, heads, head_mask):
    empty = z == 0
    safe_z = tl.where(empty, 1., z)
    lse = tl.where(empty, float("inf"), m + tl.log(safe_z))
    gain = 1. / safe_z
    if Sink is not None:
        sink = tl.load(Sink + heads, head_mask, 0)
        gain = tl.where(empty, 0., gain / (1. + tl.exp(sink - lse)))
    return gain, lse


@triton.jit
def _mla_kernel(Q, KV, Index, Lengths, Sink, Out, Max, Sum,
                QS0, QS1, QS2, KS0, KS1, KS2, IS0, IS1, IS2,
                rows, num_pages, capacity, scale,
                SQ: tl.constexpr, HQ: tl.constexpr, GROUP: tl.constexpr,
                DIM: tl.constexpr, PAGE: tl.constexpr, FORMAT: tl.constexpr,
                DENSE: tl.constexpr, CAUSAL: tl.constexpr, SPLITS: tl.constexpr,
                PARTIAL: tl.constexpr, BH: tl.constexpr, BN: tl.constexpr, ONE_TILE: tl.constexpr,
                SPLIT_BASE: tl.constexpr = 0):
    row = tl.program_id(0).to(tl.int64)
    head_tile = tl.program_id(1)
    split = tl.program_id(2) - SPLIT_BASE
    b, s = row // SQ, row % SQ
    tiles_per_group: tl.constexpr = tl.cdiv(GROUP, BH)
    kh = head_tile // tiles_per_group
    local_h = head_tile % tiles_per_group * BH + tl.arange(0, BH)
    heads = kh * GROUP + local_h
    hmask = local_h < GROUP
    q_ptr = Q + b * QS0 + s * QS1 + heads[:, None].to(tl.int64) * QS2
    # Two 256-channel panels keep both MMA layout conversions within Ada's
    # per-CTA shared memory budget with a 32-head, 32-token tile.
    d = tl.arange(0, 256)
    q_lo = tl.load(q_ptr + d[None, :], hmask[:, None], 0)
    q_hi = tl.load(q_ptr + 256 + d[None, :], hmask[:, None], 0)
    if DIM == 576:
        tail = 512 + tl.arange(0, 64)
        q_rope = tl.load(q_ptr + tail[None, :], hmask[:, None], 0)

    length = capacity
    if Lengths is not None:
        length = tl.minimum(capacity, tl.maximum(0, tl.load(Lengths + b)))
    if CAUSAL:
        length = tl.maximum(0, length - (SQ - 1 - s).to(tl.int32))
    if ONE_TILE:
        start, count = split, 1
    else:
        blocks = tl.cdiv(length, BN)
        blocks_per_split = tl.cdiv(blocks, SPLITS)
        start = split * blocks_per_split
        count = tl.minimum(blocks_per_split, blocks - start)
    index_ptr = Index + b * IS0
    if not DENSE:
        index_ptr += s * IS1 + kh.to(tl.int64) * IS2

    m = tl.full((BH,), -float("inf"), tl.float32)
    z = tl.full((BH,), 0., tl.float32)
    acc_lo = tl.full((BH, 256), 0., tl.float32)
    acc_hi = tl.full((BH, 256), 0., tl.float32)
    scale_log2 = scale * 1.4426950408889634
    for i in range(count):
        n = (start + i) * BN + tl.arange(0, BN)
        if DENSE:
            page = tl.load(index_ptr + n // PAGE, n < length, -1)
            slot = n % PAGE
            valid = (n < length) & (page >= 0) & (page < num_pages)
        else:
            token = tl.load(index_ptr + n, n < length, -1)
            page = tl.maximum(token, 0) // PAGE
            slot = tl.maximum(token, 0) % PAGE
            valid = (token >= 0) & (page < num_pages)

        v_lo = _load_kv(KV, page, slot, kh, valid, d, KS0, KS1, KS2, PAGE, FORMAT, False)
        v_hi = _load_kv(KV, page, slot, kh, valid, d + 256, KS0, KS1, KS2, PAGE, FORMAT, False)
        scores = tl.dot(q_lo, tl.trans(v_lo))
        scores = tl.dot(q_hi, tl.trans(v_hi), scores)
        if DIM == 576:
            k_rope = _load_kv(KV, page, slot, kh, valid, tail, KS0, KS1, KS2, PAGE, FORMAT, True)
            scores = tl.dot(q_rope, tl.trans(k_rope), scores)
        scores = tl.where(valid[None, :], scores * scale_log2, -float("inf"))

        new_m = tl.maximum(m, tl.max(scores, 1))
        safe_m = tl.where(new_m == -float("inf"), 0., new_m)
        alpha = tl.exp2(m - safe_m)
        p = tl.exp2(scores - safe_m[:, None])
        p_mma = p.to(v_lo.dtype)
        acc_lo = tl.dot(p_mma, v_lo, acc_lo * alpha[:, None])
        acc_hi = tl.dot(p_mma, v_hi, acc_hi * alpha[:, None])
        z = z * alpha + tl.sum(p, 1)
        m = new_m

    m = m * 0.6931471805599453
    offset = row * HQ + heads
    if PARTIAL:
        offset += tl.program_id(2).to(tl.int64) * rows * HQ
        tl.store(Sum + offset, z, hmask)
    else:
        gain, lse = _finish(m, z, Sink, heads, hmask)
        acc_lo *= gain[:, None]
        acc_hi *= gain[:, None]
        tl.store(Sum + offset, lse, hmask)
    if Max is not None:
        tl.store(Max + offset, m, hmask)
    dest = Out + offset[:, None] * 512 + d[None, :]
    tl.store(dest, acc_lo, hmask[:, None])
    tl.store(dest + 256, acc_hi, hmask[:, None])


@triton.jit
def _merge(Acc, Max, Sum, Sink, Out, MaxOut, Lse, nheads, HQ: tl.constexpr,
           SPLITS: tl.constexpr, BS: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    part = tl.arange(0, BS)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    idx = part.to(tl.int64) * nheads + row
    m = tl.load(Max + idx, part < SPLITS, -float("inf"))
    z = tl.load(Sum + idx, part < SPLITS, 0.)
    global_m = tl.max(m, 0)
    weight = tl.exp(m - tl.where(global_m == -float("inf"), 0., global_m))
    gain, lse = _finish(global_m, tl.sum(weight * z, 0), Sink, row % HQ, True)
    a = tl.load(Acc + idx[:, None] * 512 + d[None, :], (part < SPLITS)[:, None], 0.)
    tl.store(Out + row * 512 + d, tl.sum(a * weight[:, None], 0) * gain)
    if tl.program_id(1) == 0:
        tl.store(Lse + row, lse)
        if MaxOut is not None:
            tl.store(MaxOut + row, global_m)


def _check(tensor, name, device, shape, dtypes):
    if tensor.device != device or tensor.dtype not in dtypes:
        raise ValueError(f"{name} must be on {device} with dtype in {dtypes}")
    if tensor.ndim != len(shape) or any(n is not None and n != s for n, s in zip(shape, tensor.shape)):
        raise ValueError(f"Expected {name} shape {shape}, got {tuple(tensor.shape)}")
    if tensor.stride(-1) != 1:
        raise ValueError(f"{name} must have a contiguous last dimension")


def _check_query(q, ndim, dv, dtypes):
    _check(q, "q", q.device, (None,) * ndim, dtypes)
    if q.size(-1) not in (512, 576) or dv != 512 or q.size(-2) == 0:
        raise ValueError("MLA requires positive head count, QK dimension 512 or 576, and V dimension 512")


def _check_optional(tensor, name, q, size, dtype):
    if tensor is not None:
        _check(tensor, name, q.device, (size,), (dtype,))


def _quantized_scope(q, cache, indices, lengths, formats):
    b, sq = q.shape[:2]
    _check(cache, "KV cache", q.device, (None, None, 1, None),
           (torch.float8_e4m3fn, torch.int8, torch.uint8))
    _check(indices, "indices", q.device, (b, sq, None), (torch.int32,))
    _check_optional(lengths, "topk_length", q, b, torch.int32)
    fmt = cache.size(-1)
    if fmt not in formats:
        raise ValueError(f"Expected a KV cache with bytes per token in {formats}, got {fmt}")
    if cache.size(1) == 0 or cache.stride(1) != fmt:
        raise ValueError("Quantized KV pages must have a positive size and contiguous token rows")
    alignment = {656: 4, 584: 2, 672: 2}.get(fmt, 1)
    if cache.storage_offset() % alignment or cache.stride(0) % alignment:
        raise ValueError(f"This KV format requires {alignment}-byte aligned pages")
    return cache.view(torch.uint8), indices.unsqueeze(2), lengths, fmt


def _attention(q, scopes, scale, sink=None, *, dense=False, causal=False, return_max=False):
    b, sq, hq, dim = q.shape
    rows = b * sq
    hkv = scopes[0][0].size(2)
    group = hq // hkv
    capacities = [idx.size(-1) * (kv.size(1) if dense else 1) for kv, idx, _, _ in scopes]
    bh = 16 if group < 32 or (return_max and capacities[0] <= 256) else 32
    head_tiles = triton.cdiv(group, bh) * hkv
    out = torch.empty((b, sq, hq, 512), device=q.device, dtype=q.dtype)
    lse = torch.empty((b, sq, hq), device=q.device, dtype=torch.float32)
    max_out = torch.empty_like(lse) if return_max else None
    if not rows:
        return out, max_out, lse

    # Select the partition count from shapes only. The actual loop bounds come
    # from device lengths on every launch, including during CUDA graph replay.
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    grid_size = rows * head_tiles
    target = min(64, triton.cdiv(2 * sms, grid_size))
    # A short attention window already spread over enough CTAs finishes faster
    # in one pass than by writing and rereading a split output for every head.
    if grid_size >= triton.cdiv(sms, 2) and max(capacities) <= 256:
        target = 1
    partitions = []
    for scope, capacity in zip(scopes, capacities):
        # FP4 expands four values per lookup. A wider tile and eight warps
        # share its conversion work and amortize the partial-output traffic.
        # Q8_0 (672B) and long-window FP8 (656B/528B) also benefit from BN=64 + 8 warps.
        fmt = scope[-1]
        wide_tile = (fmt == 288
                     or (fmt == 672 and capacity > 512)
                     or (fmt == 656 and rows == 1 and capacity >= 1024))
        bn = 64 if wide_tile else 32
        min_tokens = 2 * bn if fmt == 288 and capacity > 256 else bn
        partitions.append((bn, max(1, min(target, triton.cdiv(capacity, min_tokens)))))
    total = sum(parts for _, parts in partitions)
    if total > 1:
        acc = torch.empty((total, rows, hq, 512), device=q.device, dtype=torch.float32)
        maxima = torch.empty((total, rows, hq), device=q.device, dtype=torch.float32)
        sums = torch.empty_like(maxima)

    offset = 0
    with torch.cuda.device(q.device):
        for (kv, idx, lengths, fmt), n, (bn, parts) in zip(scopes, capacities, partitions):
            dest, m, z = (acc[offset], maxima[offset], sums[offset]) if total > 1 else (out, max_out, lse)
            warps = 8 if (fmt in (288, 672) or (fmt == 656 and bn == 64)) else 4
            _mla_kernel[(rows, head_tiles, parts)](
                q, kv, idx, lengths, sink, dest, m, z, *q.stride()[:3], *kv.stride()[:3],
                *idx.stride()[:3], rows, kv.size(0), n, scale, sq, hq, group, dim, kv.size(1),
                fmt, dense, causal, parts, total > 1, bh, bn, 0 < n <= parts * bn,
                num_warps=warps, num_stages=1,
            )
            offset += parts
        if total > 1:
            bd = 512 if total <= 16 and rows * hq >= sms else 128
            _merge[(rows * hq, 512 // bd)](acc, maxima, sums, sink, out, max_out, lse, rows * hq, hq,
                                           total, triton.next_power_of_2(total), bd, num_warps=4)
    return out, max_out, lse


def dense_decode_fwd(q, cache, dv, lengths, block_table, scale, causal, _metadata, _splits):
    _check_query(q, 4, dv, (torch.bfloat16, torch.float16))
    b, _, hq, dim = q.shape
    _check(cache, "KV cache", q.device, (None, None, None, dim), (q.dtype,))
    _check(lengths, "cache_seqlens", q.device, (b,), (torch.int32,))
    _check(block_table, "block_table", q.device, (b, None), (torch.int32,))
    if not cache.size(1) or not cache.size(2) or hq % cache.size(2):
        raise ValueError("Expected positive page size and a whole number of query heads per KV head")
    if try_dense is not None:
        result = try_dense(q, cache, block_table, lengths, scale, causal)
        if result is not None:
            return result[0], result[1], None, None
    scope = (cache, block_table[:, None, None, :], lengths, 0)
    out, _, lse = _attention(q, [scope], scale, dense=True, causal=causal)
    return out, lse.transpose(1, 2), None, None


def sparse_prefill_fwd(q, kv, indices, scale, dv, sink, lengths):
    _check_query(q, 3, dv, (torch.bfloat16,))
    sq, hq, dim = q.shape
    _check(kv, "kv", q.device, (None, None, dim), (q.dtype,))
    hkv = kv.size(1)
    if not hkv or hq % hkv:
        raise ValueError("KV heads must divide query heads")
    _check(indices, "indices", q.device, (sq, hkv, None), (torch.int32,))
    _check_optional(lengths, "topk_length", q, sq, torch.int32)
    _check_optional(sink, "attn_sink", q, hq, torch.float32)
    if try_prefill is not None:
        result = try_prefill(q, kv, indices, scale, sink, lengths)
        if result is not None:
            return result
    scope = (kv.unsqueeze(1), indices.unsqueeze(1), lengths, 0)
    out, m, lse = _attention(q.unsqueeze(1), [scope], scale, sink, return_max=True)
    return out[:, 0], m[:, 0], lse[:, 0]


def sparse_decode_fwd(q, cache, indices, lengths, sink, _metadata, _splits,
                      extra_cache, extra_indices, extra_lengths, dv, scale):
    is_q8 = cache.ndim == 4 and cache.size(-1) == 672
    _check_query(q, 4, dv, (torch.float16,) if is_q8 else (torch.bfloat16,))
    _check_optional(sink, "attn_sink", q, q.size(2), torch.float32)
    formats = (656, 672) if q.size(-1) == 576 else (584, 528)
    primary = _quantized_scope(q, cache, indices, lengths, formats)
    scopes = [primary]
    if (extra_cache is None) != (extra_indices is None) or (extra_cache is None and extra_lengths is not None):
        raise ValueError("Extra indices and lengths require a matching extra KV cache and indices")
    rows = q.size(0) * q.size(1)
    fmt = primary[-1]
    if extra_cache is not None:
        scopes.append(_quantized_scope(q, extra_cache, extra_indices, extra_lengths,
                                       (528, 288) if fmt == 528 else (fmt,)))
        if fmt == 528 and rows and q.size(2) >= 32:
            from .sm89_sparse_decode import dual_decode, expanded_decode, split_decode

            with torch.cuda.device(q.device):
                if rows <= 16:
                    return split_decode(q, *scopes, scale, sink)
                if rows >= 64:
                    tokens = sum(scope[0].size(0) * scope[0].size(1) for scope in scopes)
                    width = indices.size(-1) + extra_indices.size(-1)
                    if (q.size(0) == 1 and 0 < tokens <= min(65536, q.size(1) * width // 32)
                            and triton.cdiv(width, 256) <= 65535):
                        return expanded_decode(q, *scopes, scale, sink)

                # A small batch can launch enough 64-head blocks to fuse both KV caches.
                head_tiles = rows * (q.size(2) // 64)
                if try_quantized is not None and head_tiles >= 32:
                    result = try_quantized(q, *scopes, scale, sink)
                    if result is not None:
                        return result
                if rows >= 64:
                    return dual_decode(q, *scopes, scale, sink)
    elif try_quantized is not None and fmt in (528, 656, 672) and rows and q.size(2) >= 32:
        # Single-cache quantized decode/prefill: when enough CTAs exist to fill SMs,
        # Gluon shared-memory KV tile reuse across QK^T and PV beats split-K Triton.
        bh = 64 if q.size(2) >= 64 else 32
        head_tiles = rows * triton.cdiv(q.size(2), bh)
        if head_tiles >= 64 and indices.size(-1) >= 256:
            result = try_quantized(q, primary, None, scale, sink)
            if result is not None:
                return result
    out, _, lse = _attention(q, scopes, scale, sink)
    return out, lse.transpose(1, 2), None, None
