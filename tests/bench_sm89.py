"""Warm CUDA graph timings for paged dense decode, indexed prefill and FP8 decode."""

import argparse
import statistics
import time

import torch

import flash_mla
from quant import KVCacheLayout, dequantize_k_cache, quantize_k_cache


def timing_samples(functions, rounds, repeats, eager, *, evict_bytes=0, prime_after_evict=False, capture_stream=None):
    calls, live_outputs = [], []
    eviction = torch.zeros(evict_bytes, dtype=torch.uint8, device="cuda") if evict_bytes else None
    for fn in functions:
        for _ in range(3):
            fn()
        if eager:
            calls.append(fn)
        else:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                live_outputs.append(fn())
            calls.append(graph.replay)
    torch.cuda.synchronize()
    samples = [[] for _ in calls]
    # Rotate measurement order across rounds to reduce clock/load bias.
    for r in range(rounds):
        for j in range(len(calls)):
            i = (r + j) % len(calls)
            if eager:
                for _ in range(repeats):
                    start_ns = time.perf_counter_ns()
                    calls[i]()
                    torch.cuda.synchronize()
                    samples[i].append((time.perf_counter_ns() - start_ns) / 1000)
                continue
            if eviction is not None:
                # Queue a read/write pass before each start event, outside the timed interval.
                for _ in range(repeats):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    eviction.add_(1)
                    if prime_after_evict:
                        calls[i]()
                    start.record()
                    calls[i]()
                    end.record()
                    end.synchronize()
                    samples[i].append(start.elapsed_time(end) * 1000)
                continue
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                calls[i]()
            end.record()
            end.synchronize()
            samples[i].append(start.elapsed_time(end) * 1000 / repeats)
    return samples


def prepare_mla(mode, rows, heads, length, *, dtype=torch.bfloat16, dim=576, cache_tokens=None,
                verify_fp32=False, compare_unpacked=False, compare_flashinfer=False, first_call_ms=None):
    layouts = {"v32-fp8": KVCacheLayout.V32_FP8Sparse, "v4-fp8": KVCacheLayout.V4_FP8Sparse,
               "v41-fp8": KVCacheLayout.V41_FP8Sparse, "v41+fp4": KVCacheLayout.V41_FP8Sparse}
    dim = 576 if mode == "q8-672" else (layouts[mode].get_meta()[0] if mode in layouts else dim)
    dtype = torch.float16 if mode == "q8-672" else dtype
    q = torch.randn(rows, heads, dim, dtype=dtype, device="cuda") * 0.25
    scale = dim ** -0.5
    page = 64
    if length % page or (cache_tokens is not None and cache_tokens % page):
        raise ValueError("Benchmark lengths must be whole pages")
    pages = cache_tokens // page if cache_tokens else (length // page) * (rows if mode == "dense" else 4)
    kv = torch.randn(pages, page, 1, dim, dtype=q.dtype, device=q.device) * 0.25
    meta = flash_mla.get_mla_metadata()
    if mode == "dense":
        indices = torch.randperm(pages, dtype=torch.int32, device=q.device).view(rows, -1)
        lens = torch.full((rows,), length, dtype=torch.int32, device=q.device)
        def mla():
            return flash_mla.flash_mla_with_kvcache(q[:, None], kv, indices, lens, 512, *meta)
        def gather():
            return kv.index_select(0, indices.flatten()).view(rows, length, dim)
        def gather_row(i):
            return kv.index_select(0, indices[i]).view(length, dim)
    else:
        indices = torch.randint(pages * page, (rows, 1, length), dtype=torch.int32, device=q.device)
        if mode == "q8-672":
            n = pages * page
            kv_f = kv.view(n, dim).float()
            nope = kv_f[:, :512].view(n, 16, 32)
            scales = (nope.abs().amax(-1).clamp_min(1e-6) / 127.0).to(torch.float16)
            codes = torch.round(nope / scales.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
            rope = kv_f[:, 512:].to(torch.float16)
            raw = torch.empty((n, 672), dtype=torch.uint8, device=q.device)
            raw[:, :512] = codes.view(n, 512).view(torch.uint8)
            raw[:, 512:544] = scales.view(torch.uint8)
            raw[:, 544:672] = rope.view(torch.uint8)
            packed = raw.view(pages, page, 1, 672)
            kv = torch.cat([(codes.float() * scales.float().unsqueeze(-1)).view(n, 512), rope.float()], dim=-1).to(torch.float16).view(pages, page, 1, dim)
            def mla():
                return flash_mla.flash_mla_with_kvcache(q[:, None], packed, None, None, 512, *meta,
                                                        indices=indices, is_fp8_kvcache=True)
        elif mode in layouts:
            layout = layouts[mode]
            packed = quantize_k_cache(kv, layout)
            primary = indices
            extra = {}
            if mode == "v41+fp4":
                primary, extra_idx = indices.split((128, length - 128), -1)
                extra_kv = quantize_k_cache(kv, KVCacheLayout.V41_FP4)
                extra = dict(extra_k_cache=extra_kv, extra_indices_in_kvcache=extra_idx)
            kv = dequantize_k_cache(packed, layout)
            if compare_unpacked:
                raw_scopes = [(kv, primary.unsqueeze(2), None, 0)]
            if extra:
                indices = torch.cat((primary, extra_idx + pages * page), -1)
                raw_extra = dequantize_k_cache(extra_kv, KVCacheLayout.V41_FP4)
                if compare_unpacked:
                    raw_scopes.append((raw_extra, extra_idx.unsqueeze(2), None, 0))
                kv = torch.cat((kv, raw_extra))
            def mla():
                return flash_mla.flash_mla_with_kvcache(q[:, None], packed, None, None, 512, *meta,
                                                        indices=primary, is_fp8_kvcache=True, **extra)
        else:
            def mla():
                return flash_mla.flash_mla_sparse_fwd(q, kv.view(-1, 1, dim), indices, scale)
        def gather():
            return kv.view(-1, dim).index_select(0, indices.flatten()).view(rows, length, dim)
        def gather_row(i):
            return kv.view(-1, dim).index_select(0, indices[i].flatten())

    # Both baselines gather exactly the same tokens. For FP8 they start from
    # pre-dequantized BF16 KV, giving them the cost of dequantization for free.
    def efficient():
        k = gather().unsqueeze(2)
        o, lse, *_ = torch.ops.aten._efficient_attention_forward(
            q.unsqueeze(2), k, k[..., :512], None, None, None, None, None, 0., 0, True, scale=scale)
        return o, lse

    def bmm():
        k = gather()
        logits = torch.bmm(q, k.transpose(1, 2)).float() * scale
        return torch.bmm(logits.softmax(-1).to(q.dtype), k[..., :512]), logits.logsumexp(-1)

    if first_call_ms is not None:
        torch.cuda.synchronize()
        start_ns = time.perf_counter_ns()
    o, *_, l = mla()
    if first_call_ms is not None:
        torch.cuda.synchronize()
        first_call_ms.append((time.perf_counter_ns() - start_ns) / 1e6)
    ref_o, ref_l = efficient()
    torch.testing.assert_close(o.reshape(rows, heads, 512), ref_o[:, :, 0], rtol=.02, atol=.001)
    torch.testing.assert_close(l.reshape(rows, heads), ref_l[:, 0, :heads], rtol=3e-5, atol=2e-5)
    functions = {"mla": mla, "efficient": efficient, "bmm": bmm}
    if compare_unpacked:
        from flash_mla.sm89 import _attention

        def unpacked():
            out, _, lse = _attention(q[:, None], raw_scopes, scale)
            return out, lse.transpose(1, 2)
        raw_o, raw_l = unpacked()
        torch.testing.assert_close(raw_o, o, rtol=.02, atol=.001)
        torch.testing.assert_close(raw_l, l, rtol=3e-5, atol=2e-5)
        functions = {"mla": mla, "unpacked": unpacked}
    if compare_flashinfer:
        import flashinfer

        # FA2 MLA uses separate 512-channel latent and 64-channel RoPE views.
        # For indexed attention, a one-token page denotes exactly one selected index.
        assert dim == 576
        fi_page = page if mode == "dense" else 1
        fi_kv = kv.view(-1, fi_page, dim)
        q_latent, q_rope = q.split((512, 64), dim=-1)
        latent, rope = fi_kv.split((512, 64), dim=-1)
        qo_indptr = torch.arange(rows + 1, dtype=torch.int32, device=q.device)
        lengths = torch.full((rows,), length, dtype=torch.int32, device=q.device)
        workspace = torch.empty(128 * 1024**2, dtype=torch.uint8, device=q.device)
        wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(workspace, backend="fa2")
        wrapper.plan(qo_indptr, qo_indptr * (length // fi_page), indices.flatten(), lengths,
                     heads, 512, 64, fi_page, False, scale, q.dtype, kv.dtype)
        def flashinfer_call(ql, qr, cl, cr):
            return wrapper.run(ql, qr, cl, cr, return_lse=True, return_lse_base_on_e=True)
        packed_views = (q_latent, q_rope, latent, rope)
        split_views = tuple(t.contiguous() for t in packed_views)
        functions = {"mla": mla, "flashinfer_packed": lambda: flashinfer_call(*packed_views),
                     "flashinfer_split": lambda: flashinfer_call(*split_views)}
        for fn in (functions["flashinfer_packed"], functions["flashinfer_split"]):
            fi_o, fi_l = fn()
            torch.testing.assert_close(fi_o, o.reshape(rows, heads, 512), rtol=.02, atol=.001)
            torch.testing.assert_close(fi_l, l.reshape(rows, heads), rtol=5e-5, atol=.0002)
    errors = {}
    if verify_fp32:
        # Select widely separated rows and heads without allocating a full FP32 score tensor.
        hs = [0, heads // 2, heads - 1]
        out = o.reshape(rows, heads, 512)
        lse = l.reshape(rows, heads)
        for i in sorted({0, rows // 2, rows - 1}):
            k = gather_row(i).float()
            scores = (q[i, hs].float() @ k.T) * scale
            expected = scores.softmax(-1) @ k[:, :512]
            pairs = {"out": (out[i, hs], expected), "lse": (lse[i, hs], scores.logsumexp(-1))}
            for name, (actual, ref) in pairs.items():
                atol, rtol = (8e-4, .015) if name == "out" else (2e-5, 2e-5)
                torch.testing.assert_close(actual.float(), ref, atol=atol, rtol=rtol)
                errors[name] = max(errors.get(name, 0.), (actual.float() - ref).abs().max().item())
    return functions, errors


def measure(mode, rows, heads, length, rounds, repeats, eager):
    functions, _ = prepare_mla(mode, rows, heads, length)
    samples = timing_samples(functions.values(), rounds, repeats, eager)
    ours, cutlass, matmul = map(statistics.median, samples)
    print(f"{mode:8} {rows:4} {heads:4} {length:6} {ours:10.1f} {cutlass:11.1f} {matmul:9.1f} "
          f"{min(cutlass, matmul) / ours:8.2f}x", flush=True)


CORE_CASES = [
    ("dense", 1, 64, 128), ("dense", 1, 128, 2048), ("dense", 1, 128, 8192),
    ("dense", 8, 128, 2048), ("dense", 8, 64, 8192), ("v41-fp8", 1, 64, 128),
    ("v41-fp8", 1, 64, 512), ("v41-fp8", 4, 128, 2048), ("v41-fp8", 64, 128, 2048),
    ("v32-fp8", 1, 128, 2048), ("v32-fp8", 4, 128, 2048), ("v32-fp8", 64, 128, 2048),
    ("v4-fp8", 4, 64, 512), ("v41+fp4", 4, 64, 1024),
    ("q8-672", 4, 32, 2048), ("q8-672", 64, 64, 2048),
    ("prefill", 16, 64, 128), ("prefill", 64, 128, 512), ("prefill", 64, 64, 2048),
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--eager", action="store_true",
                        help="Measure synchronized Python call latency instead of CUDA graph replay")
    args = parser.parse_args()
    if min(args.rounds, args.repeats) <= 0:
        parser.error("--rounds and --repeats must be positive")
    if torch.cuda.get_device_capability() != (8, 9):
        parser.error("Select an SM89 device")
    torch.manual_seed(89)
    print(torch.cuda.get_device_name(), torch.__version__, "eager" if args.eager else "CUDA graph")
    print("mode     rows    H      K     MLA us efficient us    bmm us  speedup")
    for case in CORE_CASES:
        measure(*case, args.rounds, args.repeats, args.eager)
