import argparse
import json
import random

import torch
import triton

from flash_mla import flash_attn_varlen_func
from kernelkit import check_is_allclose

def get_window_size(causal, window):
    if window > 0:
        window_size = (window - 1, 0) if causal else (window - 1, window - 1)
    else:
        window_size = (-1, -1)
    return window_size


def get_attn_bias(s_q, s_k, causal, window):
    attn_bias = torch.zeros(s_q, s_k, dtype=torch.float32)
    if causal:
        temp_mask = torch.ones(s_q, s_k, dtype=torch.bool).tril(diagonal=s_k - s_q)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
    if window > 0:
        temp_mask = torch.ones(s_q, s_k, dtype=torch.bool).tril(diagonal=s_k - s_q - window)
        attn_bias.masked_fill_(temp_mask, float("-inf"))
        temp_mask = torch.ones(s_q, s_k, dtype=torch.bool).tril(diagonal=s_k - s_q + window - 1)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
    return attn_bias


def sdpa(query, key, value, attn_bias, softmax_scale=None):
    query = query.float().transpose(-3, -2)
    key = key.float().transpose(-3, -2)
    value = value.float().transpose(-3, -2)
    group = query.size(0) // key.size(0)
    key = key.repeat_interleave(group, dim=-3)
    value = value.repeat_interleave(group, dim=-3)
    if softmax_scale is None:
        softmax_scale = query.shape[-1] ** (-0.5)
    attn_weight = (query @ key.transpose(-2, -1)) * softmax_scale
    attn_weight += attn_bias
    lse = attn_weight.logsumexp(dim=-1)
    attn_weight = torch.softmax(attn_weight, dim=-1, dtype=torch.float32)
    return attn_weight.to(query.dtype) @ value, lse


def count_pairs(sq, sk, causal, window):
    if not causal and window <= 0:
        return sq * sk
    total = 0
    for i in range(sq):
        center = i + sk - sq
        left = max(0, center - window + 1) if window > 0 else 0
        right = center if causal else center + window - 1
        total += max(0, min(sk, right + 1) - left)
    return total


def check_reference(q, k, v, grad_out, out, lse, cu_q, cu_k, causal, window, scale, has_bwd):
    # Reference each independent KV head group with FP32 scores. Keep the full
    # sequence for gradient checks so BF16 gradients are rounded only once.
    heads, kv_heads = q.size(1), k.size(1)
    group = heads // kv_heads
    def check(name, actual, expected):
        if name == "lse":
            assert check_is_allclose(name, actual, expected, abs_tol=1e-6, rel_tol=2.01 / 65536)
        else:
            assert check_is_allclose(name, actual, expected, abs_tol=1e-3, rel_tol=8.01 / 128, cos_diff_tol=7e-6)
    for qs, qe, ks, ke in zip(cu_q, cu_q[1:], cu_k, cu_k[1:]):
        sq, sk = qe - qs, ke - ks
        bias = get_attn_bias(sq, sk, causal, window)
        kv_step = max(1, (1 << 25) // (sq * sk * group))
        for hk in range(0, kv_heads, kv_step):
            nk = min(kv_step, kv_heads - hk)
            hslice = slice(hk * group, (hk + nk) * group)
            kslice = slice(hk, hk + nk)
            step = sq if has_bwd else max(1, (1 << 25) // (sk * nk * group))
            for start in range(0, sq, step):
                stop = min(start + step, sq)
                rows = slice(qs + start, qs + stop)
                qr, kr, vr = (x.detach().requires_grad_(has_bwd) for x in
                              (q[rows, hslice], k[ks:ke, kslice], v[ks:ke, kslice]))
                ro, rl = sdpa(qr, kr, vr, bias[start:stop], scale)
                check("out", out[rows, hslice].detach().float(), ro.detach().transpose(0, 1))
                check("lse", lse[rows, hslice], rl.detach().T)
                if has_bwd:
                    grads = torch.autograd.grad(ro, (qr, kr, vr), grad_out[rows, hslice].transpose(0, 1))
                    for name, actual, expected in zip(("dq", "dk", "dv"), (
                        q.grad[rows, hslice], k.grad[ks:ke, kslice], v.grad[ks:ke, kslice]), grads):
                        check(name, actual, expected)


def test_flash_attention(b, mean_sq, mean_sk, varlen, h, h_k, d, dv, causal, window, has_bwd, check_correctness: bool = True):
    print(f"{b=}, {mean_sq=}, {mean_sk=}, {varlen=}, {h=}, {h_k=}, {d=}, {dv=}, {causal=}, {has_bwd=}, {check_correctness=}")
    torch.manual_seed(0)
    random.seed(0)

    seqlens_q = torch.full((b,), mean_sq, dtype=torch.int32)
    seqlens_k = torch.full((b,), mean_sk, dtype=torch.int32)

    if varlen:
        for i in range(b):
            seqlens_q[i] = max(random.normalvariate(mean_sq, mean_sq / 2), 1)
        for i in range(b):
            seqlens_k[i] = max(random.normalvariate(mean_sk, mean_sk / 2), seqlens_q[i].item())
    cu_seqlens_q = torch.cumsum(torch.nn.functional.pad(seqlens_q, (1, 0)), 0, dtype=torch.int32)
    cu_seqlens_k = torch.cumsum(torch.nn.functional.pad(seqlens_k, (1, 0)), 0, dtype=torch.int32)
    total_q = seqlens_q.sum().item()
    total_k = seqlens_k.sum().item()
    max_seqlen_q = seqlens_q.max().item()
    max_seqlen_k = seqlens_k.max().item()
    cu_q, cu_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    total_attn_compute = sum(count_pairs(sq, sk, causal, window)
                             for sq, sk in zip(seqlens_q.tolist(), seqlens_k.tolist()))

    q1 = (torch.randn(total_q, h, d) / 10).requires_grad_()
    k1 = (torch.randn(total_k, h_k, d) / 10).requires_grad_()
    v1 = (torch.randn(total_k, h_k, dv) / 10).requires_grad_()
    grad_out = torch.randn(total_q, h, dv) / 10
    softmax_scale = (d + 100) ** (-0.5)

    def flash_attn():
        q1.grad = k1.grad = v1.grad = None
        kwargs = {}
        if causal:
            kwargs["causal"] = causal
        if window != 0:
            kwargs["window_size"] = get_window_size(causal, window)
        return flash_attn_varlen_func(q1, k1, v1, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                                      max_seqlen_k, softmax_scale=softmax_scale, is_varlen=varlen, **kwargs)

    out_flash, lse_flash = flash_attn()
    if has_bwd:
        out_flash.backward(grad_out, retain_graph=True)
        dk1 = k1.grad.clone()
        dv1 = v1.grad.clone()

    if check_correctness:
        check_reference(q1, k1, v1, grad_out, out_flash, lse_flash,
                        cu_q, cu_k, causal, window, softmax_scale, has_bwd)

    def forward():
        return flash_attn()

    def backward():
        q1.grad = k1.grad = v1.grad = None
        out_flash.backward(grad_out, retain_graph=True)

    for _ in range(5):
        out, lse = forward()
        assert torch.equal(out, out_flash), "out deterministic check failed!"
        assert torch.equal(lse, lse_flash), "lse deterministic check failed!"
        if has_bwd:
            backward()
            assert torch.equal(k1.grad, dk1), "dk deterministic check failed!"
            assert torch.equal(v1.grad, dv1), "dv deterministic check failed!"

    def timer(func, name):
        t = triton.testing.do_bench(func, warmup=2, rep=3)
        FLOPS = total_attn_compute * h * 2 * ((d + dv) if name == "fwd" else ((d * 3 + dv * 2)))
        print(f"{t:.3f} ms, {FLOPS / 10 ** 9 / t:.0f} TFLOP/s, name: {name}")
        # The upstream 3-ms timing budget can yield one sample on Ada. Also
        # record ten individual calls with the same Triton cache clear.
        cache = triton.runtime.driver.active.get_empty_cache_for_benchmark()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(10)]
        for begin, end in events:
            triton.runtime.driver.active.clear_cache(cache)
            begin.record()
            func()
            end.record()
        torch.cuda.synchronize()
        samples = [begin.elapsed_time(end) for begin, end in events]
        print("MHA_RESULT", json.dumps(dict(b=b, sq=mean_sq, sk=mean_sk, cu_q=cu_q, cu_k=cu_k,
              varlen=varlen, h=h, hk=h_k, d=d, dv=dv, causal=causal, phase=name, checked=check_correctness,
              flops=FLOPS, upstream_ms=t, samples_ms=samples)), flush=True)
        return t

    timer(forward, "fwd")
    if has_bwd:
        timer(backward, "bwd")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the upstream dense MHA matrix")
    parser.add_argument("--check-all", action="store_true", help="Also reference-check the eight 8192-token, 128-head cases")
    args = parser.parse_args()
    dtype = torch.bfloat16
    torch.set_default_dtype(dtype)
    device = torch.device("cuda:0")
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")

    b = 2
    window = 0
    has_bwd = False

    for (mean_sq, mean_sk) in [(4096, 4096), (8192, 8192)]:
        for varlen in [False, True]:
            for (h, h_k) in [(128, 128), (32, 4)]:
                if h != h_k:
                    has_bwd = False
                else:
                    has_bwd = True
                for (d, dv) in [(128, 128), (192, 128)]:
                    for causal in [False, True]:
                        skip_correctness_check = not args.check_all and mean_sq == 8192 and mean_sk == 8192 and h == 128
                        test_flash_attention(b, mean_sq, mean_sk, varlen, h, h_k, d, dv, causal, window, has_bwd, not skip_correctness_check)
