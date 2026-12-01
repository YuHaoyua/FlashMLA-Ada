"""Measure FlashMLA operators on a single Ada device and save individual timing samples."""

import argparse
import json
import os
import statistics
import time
from itertools import accumulate
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

import flash_mla
from bench_sm89 import CORE_CASES, prepare_mla, timing_samples


# Each sparse query selects K random tokens from the given physical cache.
# For the mixed layout, the first 128 indices use FP8 and the rest use FP4.
EXTENDED_CASES = [
    ("dense", 1, 128, 2048, {"dtype": torch.float16}),
    ("dense", 1, 128, 8192, {"dim": 512}),
    ("dense", 1, 128, 32768, {}),
    ("dense", 1, 128, 131072, {}),
    ("dense", 32, 128, 2048, {}),
    ("dense", 32, 64, 8192, {}),
    ("v32-fp8", 8, 128, 2048, {"cache_tokens": 131072}),
    ("v4-fp8", 16, 64, 512, {"cache_tokens": 131072}),
    ("v41-fp8", 1, 128, 2048, {"cache_tokens": 131072}),
    ("v41-fp8", 16, 128, 2048, {"cache_tokens": 131072}),
    ("v41+fp4", 1, 64, 2048, {"cache_tokens": 131072}),
    ("v41+fp4", 16, 64, 2048, {"cache_tokens": 131072}),
    ("prefill", 128, 64, 1024, {"dim": 512, "cache_tokens": 32768}),
    ("prefill", 256, 128, 2048, {"cache_tokens": 32768}),
]


def mla_cases(suite):
    cases = [(*case, {}) for case in CORE_CASES] if suite == "core" else EXTENDED_CASES
    if suite == "formats":
        cases = [c for c in EXTENDED_CASES if c[0].startswith("v")]
    if suite == "flashinfer":
        all_cases = [(*c, {}) for c in CORE_CASES] + EXTENDED_CASES
        cases = [c for c in all_cases if c[0] in ("dense", "v32-fp8", "prefill") and c[-1].get("dim", 576) == 576]
    for mode, rows, heads, length, opts in cases:
        dtype = opts.get("dtype", torch.bfloat16)
        dim = opts.get("dim", 512 if mode.startswith("v4") else 576)
        cache = opts.get("cache_tokens", length * (rows if mode == "dense" else 4))
        spec = dict(mode=mode, rows=rows, hq=heads, hkv=1, attended=length, dq=dim, dv=512,
                    dtype=str(dtype).removeprefix("torch."), cache_tokens_per_scope=cache, sq=1)
        case = f"{mode}-r{rows}-h{heads}-k{length}-d{dim}-{spec['dtype']}"
        yield case, spec, (mode, rows, heads, length), opts


def peak_allocation(function):
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = function()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - resident
    del output
    return peak


def prepare_mtp(b, sq, hq, hk, dim, length, dtype):
    page, group = 64, hq // hk
    q = torch.randn(b, sq, hq, dim, dtype=dtype, device="cuda") * .25
    kv = torch.randn(b * length // page, page, hk, dim, dtype=dtype, device="cuda") * .25
    table = torch.randperm(kv.size(0), device="cuda", dtype=torch.int32).reshape(b, -1)
    lens = torch.linspace(length // 2, length, b, device="cuda").int()
    meta = flash_mla.get_mla_metadata()
    scale = dim ** -.5

    def mla():
        return flash_mla.flash_mla_with_kvcache(q, kv, table, lens, 512, *meta, causal=True)

    # Flatten the query group, retaining the bottom-right causal boundary for each query.
    q_grouped = q.reshape(b, sq, hk, group, dim).transpose(1, 2).reshape(b * hk, sq * group, dim)
    last = lens[:, None] - sq + torch.arange(sq, device="cuda")
    invalid = torch.arange(length, device="cuda") > last[..., None]
    bias = torch.zeros(b, sq, length, device="cuda", dtype=dtype).masked_fill_(invalid, -float("inf"))
    bias = bias[:, None, :, None].expand(b, hk, sq, group, length).reshape(b * hk, 1, sq * group, length).contiguous()

    def gather():
        k = kv.index_select(0, table.flatten()).reshape(b, length, hk, dim)
        return k.transpose(1, 2).reshape(b * hk, length, dim)

    def efficient():
        k = gather().unsqueeze(2)
        o, lse, *_ = torch.ops.aten._efficient_attention_forward(
            q_grouped.unsqueeze(2), k, k[..., :512], bias, None, None, None, None, 0., 0, True, scale=scale)
        return o[:, :, 0], lse[:, 0, :sq * group]

    def bmm():
        k = gather()
        scores = torch.bmm(q_grouped, k.mT).float() * scale + bias[:, 0]
        return torch.bmm(scores.softmax(-1).to(dtype), k[..., :512]), scores.logsumexp(-1)

    o, lse = mla()
    actual = (o.reshape(b, sq, hk, group, 512).transpose(1, 2).reshape(b * hk, sq * group, 512),
              lse.transpose(1, 2).reshape(b, sq, hk, group).transpose(1, 2).reshape(b * hk, sq * group))
    k = gather().float()
    scores = (q_grouped.float() @ k.mT) * scale + bias[:, 0]
    expected = (scores.softmax(-1) @ k[..., :512], scores.logsumexp(-1))
    errors = {}
    for name, x, y in zip(("out", "lse"), actual, expected):
        atol, rtol = (8e-4, .015) if name == "out" else (2e-5, 2e-5)
        torch.testing.assert_close(x.float(), y, atol=atol, rtol=rtol)
        errors[name] = (x.float() - y).abs().max().item()
    for base in (efficient, bmm):
        for x, y in zip(base(), expected):
            torch.testing.assert_close(x.float(), y, atol=.001, rtol=.02)
    return {"mla": mla, "efficient": efficient, "bmm": bmm}, errors


MHA_CASES = [
    ([128], [128], 16, 16, 128, torch.bfloat16, True),
    ([97, 223, 769, 1024], [112, 256, 800, 1152], 32, 8, 192, torch.bfloat16, True),
    ([1024, 1024], [1024, 1024], 32, 8, 128, torch.float16, False),
    ([4096], [4096], 32, 32, 192, torch.bfloat16, True),
]


def prepare_mha(qlens, klens, hq, hk, dim, dtype, causal):
    def tensor(n, h, d):
        return (torch.randn(n, h, d, device="cuda", dtype=dtype) * .25).requires_grad_()

    q, k, v = tensor(sum(qlens), hq, dim), tensor(sum(klens), hk, dim), tensor(sum(klens), hk, 128)
    cuq, cuk = [torch.tensor([0, *accumulate(ls)], dtype=torch.int32, device="cuda") for ls in (qlens, klens)]
    args = (cuq, cuk, max(qlens), max(klens))
    scale = dim ** -.5
    inference_inputs = tuple(t.detach() for t in (q, k, v))

    def public():
        return flash_mla.flash_attn_varlen_func(*inference_inputs, *args, softmax_scale=scale, causal=causal)

    def pad(t):
        return F.pad(t, (0, dim - 128)) if dim != 128 else t

    def native_forward():
        qi, ki, vi = inference_inputs
        return torch.ops.aten._flash_attention_forward(qi, ki, pad(vi), *args, 0., causal, False, scale=scale)

    def native():
        out, lse, *_ = native_forward()
        return out[..., :128], lse.T

    out, lse = public()
    native_out, native_lse = native()
    # Independently tiled attention can differ by one rounding step. Check all
    # positions against ATen, then sample rows and heads against FP32 below.
    if dtype == torch.bfloat16 and dim == 192:
        torch.testing.assert_close(out, native_out, rtol=.015, atol=8e-4)
        torch.testing.assert_close(lse, native_lse, rtol=2e-5, atol=2e-5)
    else:
        torch.testing.assert_close(out, native_out, rtol=0, atol=0)
        torch.testing.assert_close(lse, native_lse, rtol=0, atol=0)
    errors = {"out": 0., "lse": 0.}
    qi = ki = 0
    heads = [0, hq // 2, hq - 1]
    kv_heads = [h // (hq // hk) for h in heads]
    for nq, nk in zip(qlens, klens):
        rows = torch.tensor([0, nq // 2, nq - 1], device="cuda")
        qs = q[qi + rows][:, heads].transpose(0, 1).float()
        ks, vs = [t[ki:ki+nk, kv_heads].transpose(0, 1).float() for t in (k, v)]
        scores = (qs @ ks.mT) * scale
        if causal:
            scores = scores.masked_fill(torch.arange(nk, device="cuda") > (rows + nk - nq)[:, None], -float("inf"))
        for name, x, y in (("out", out[qi + rows][:, heads].transpose(0, 1), scores.softmax(-1) @ vs),
                           ("lse", lse[qi + rows][:, heads].T, scores.logsumexp(-1))):
            atol, rtol = (8e-4, .015) if name == "out" else (2e-5, 2e-5)
            torch.testing.assert_close(x.float(), y, atol=atol, rtol=rtol)
            errors[name] = max(errors[name], (x.float() - y).abs().max().item())
        qi += nq
        ki += nk

    grad = torch.randn_like(out) * .125
    grad_out, _ = flash_mla.flash_attn_varlen_func(q, k, v, *args, softmax_scale=scale, causal=causal)
    padded_v = pad(inference_inputs[2])
    full_out, full_lse, rng, unused, _ = native_forward()

    def public_backward():
        return torch.autograd.grad(grad_out, (q, k, v), grad, retain_graph=True)

    def native_backward():
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            pad(grad).contiguous(), inference_inputs[0], inference_inputs[1], padded_v, full_out, full_lse,
            *args, 0., causal, rng, unused, scale=scale)
        return dq, dk, dv[..., :128]

    grad_errors = {}
    for name, x, y in zip(("dq", "dk", "dv"), public_backward(), native_backward()):
        torch.testing.assert_close(x, y, atol=5e-4, rtol=.015)
        grad_errors[name] = (x.float() - y.float()).abs().max().item()
    return [("fwd", {"mla": public, "aten_flash": native}, errors),
            ("bwd", {"mla": public_backward, "aten_flash": native_backward}, grad_errors)]


def record(args, file, case, spec, functions, errors):
    peaks = {name: peak_allocation(fn) for name, fn in functions.items()}
    start = time.time()
    samples = timing_samples(functions.values(), args.rounds, args.repeats, args.timing == "eager",
                             evict_bytes=256 * 1024**2 if args.timing in ("l2", "primed") else 0,
                             prime_after_evict=args.timing == "primed",
                             capture_stream=torch.cuda.current_stream() if args.suite == "mha" else None)
    row = dict(case=case, spec=spec, suite=args.suite, timing=args.timing, rounds=args.rounds,
               repeats=args.repeats, start=start, end=time.time(), pid=os.getpid(),
               device=str(torch.cuda.get_device_properties(0).uuid), torch=torch.__version__,
               triton=triton.__version__, peak_bytes=peaks, max_abs_error=errors,
               samples_us=dict(zip(functions, samples)))
    if args.suite == "flashinfer":
        row["flashinfer"] = version("flashinfer-python")
    print(json.dumps(row, allow_nan=False), file=file, flush=True)
    medians = "  ".join(f"{name} {statistics.median(values):.1f}" for name, values in row["samples_us"].items())
    print(f"{case}  {medians} us", flush=True)


def sustained(args, file, case, spec, functions, errors):
    fn = functions["mla"]
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    torch.cuda.synchronize()
    start = time.time()
    windows = []
    while time.time() - start < args.seconds:
        begin = time.perf_counter()
        count = 0
        first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        first.record()
        while time.perf_counter() - begin < 1:
            for _ in range(128):
                graph.replay()
            torch.cuda.synchronize()
            count += 128
        last.record()
        last.synchronize()
        windows.append(dict(end=time.time(), replays=count, us=first.elapsed_time(last) * 1000 / count))
    print(json.dumps(dict(case=case, spec=spec, suite="sustained", device=str(torch.cuda.get_device_properties(0).uuid),
                          pid=os.getpid(), start=start, end=time.time(), windows=windows, max_abs_error=errors)),
          file=file, flush=True)
    print(f"{case}  {len(windows)} windows, {sum(w['replays'] for w in windows)} replays", flush=True)
    del output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("core", "extended", "formats", "flashinfer", "mtp", "mha", "sustained", "startup"),
                        default="core")
    parser.add_argument("--timing", choices=("graph", "eager", "l2", "primed"), default="graph")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--seconds", type=int, default=60, help="Continuous replay duration for each sustained case")
    parser.add_argument("--only", help="Run case IDs containing this substring")
    parser.add_argument("--output", required=True, help="Append one JSON line per case")
    args = parser.parse_args()
    if min(args.rounds, args.repeats, args.seconds) <= 0:
        parser.error("rounds, repeats and seconds must be positive")
    if torch.cuda.get_device_capability() != (8, 9):
        parser.error("Select an Ada GPU with CUDA_VISIBLE_DEVICES")
    torch.manual_seed(89)
    torch.set_float32_matmul_precision("highest")
    with open(args.output, "a") as file:
        matched = 0
        if args.suite == "mtp":
            for b, sq, hq, hk, dim, length, dtype in [(4, 4, 64, 4, 576, 2048, torch.bfloat16),
                                                     (8, 3, 96, 3, 512, 4096, torch.float16)]:
                case = f"mtp-b{b}-s{sq}-h{hq}g{hk}-k{length}-d{dim}"
                if args.only and args.only not in case:
                    continue
                spec = dict(mode="mtp", rows=b, sq=sq, hq=hq, hkv=hk, attended=length, dq=dim, dv=512,
                            dtype=str(dtype).removeprefix("torch."), causal=True, min_k=length // 2)
                functions, errors = prepare_mtp(b, sq, hq, hk, dim, length, dtype)
                record(args, file, case, spec, functions, errors)
                matched += 1
        if args.suite == "mha":
            for qlens, klens, hq, hk, dim, dtype, causal in MHA_CASES:
                name = f"mha-b{len(qlens)}-q{sum(qlens)}-h{hq}g{hk}-d{dim}"
                if args.only and all(args.only not in name + "-" + op for op in ("fwd", "bwd")):
                    continue
                # Autograd schedules backward on the stream that produced its saved forward.
                with torch.cuda.stream(torch.cuda.Stream()):
                    for op, functions, errors in prepare_mha(qlens, klens, hq, hk, dim, dtype, causal):
                        case = name + "-" + op
                        if args.only and args.only not in case:
                            continue
                        spec = dict(mode="mha-" + op, q_lengths=qlens, kv_lengths=klens, hq=hq, hkv=hk,
                                    dq=dim, dv=128, dtype=str(dtype).removeprefix("torch."), causal=causal)
                        record(args, file, case, spec, functions, errors)
                        matched += 1
        if args.suite in ("mtp", "mha"):
            if not matched:
                parser.error("No matching case")
            return
        if args.suite == "startup":
            cases = [c for c in mla_cases("core") if args.only == c[0]]
            if len(cases) != 1 or not os.environ.get("TRITON_CACHE_DIR"):
                parser.error("startup requires TRITON_CACHE_DIR and one exact core case ID via --only")
            case, spec, shape, opts = cases[0]
            populated = any(Path(os.environ["TRITON_CACHE_DIR"]).rglob("*.cubin"))
            first_ms = []
            functions, errors = prepare_mla(*shape, **opts, verify_fp32=True, first_call_ms=first_ms)
            samples, = timing_samples([functions["mla"]], args.rounds, args.repeats, True)
            print(json.dumps(dict(case=case, spec=spec, suite="startup", cache_populated=populated,
                                  first_ms=first_ms[0], warm_us=samples, max_abs_error=errors, pid=os.getpid(),
                                  device=str(torch.cuda.get_device_properties(0).uuid))), file=file, flush=True)
            return
        if args.suite == "sustained":
            cases = [c for s in ("core", "extended") for c in mla_cases(s)
                     if (c[2] == ("dense", 8, 64, 8192) or c[2] == ("v41+fp4", 16, 64, 2048))]
        else:
            cases = mla_cases(args.suite)
        for case, spec, shape, opts in cases:
            if args.only and args.only not in case:
                continue
            functions, errors = prepare_mla(*shape, **opts, verify_fp32=True, compare_unpacked=args.suite == "formats",
                                            compare_flashinfer=args.suite == "flashinfer")
            if args.suite == "sustained":
                sustained(args, file, case, spec, functions, errors)
            else:
                record(args, file, case, spec, functions, errors)
            del functions
            matched += 1
        if not matched:
            parser.error("No matching case")


if __name__ == "__main__":
    main()
