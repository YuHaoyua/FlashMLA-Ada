"""Reproduce the four supported BF16 dense MHA cross-attention measurements.

From the repository root, set CUDA_VISIBLE_DEVICES to a single card and run
PYTHONPATH=.:tests python benchmark/ada_mha_cross.py --proof
"""

import argparse
import json
import statistics

import torch
from flash_mla import flash_attn_varlen_func
from kernelkit import check_is_allclose


def full_reference(q, k, v, grad, output, lse, dq, dk, dv):
    """Keep complete FP32 dK and dV reductions while bounding logits workspace."""
    errors = {}
    scale = q.size(-1) ** -0.5

    def check(name, actual, expected):
        if name == "lse":
            tolerances = dict(abs_tol=1e-6, rel_tol=2.01 / 65536)
        else:
            tolerances = dict(abs_tol=1e-3, rel_tol=8.01 / 128, cos_diff_tol=7e-6)
        if name in ("dq", "dk", "dv"):
            expected = expected.to(q.dtype)
        actual, expected = actual.float(), expected.float()
        assert check_is_allclose(name, actual, expected, **tolerances), name
        errors[name] = max(errors.get(name, 0.0), (actual - expected).abs().amax().item())

    with torch.no_grad():
        for head in range(q.size(1)):
            key = k[:, head].float().contiguous()
            value = v[:, head].float().contiguous()
            ref_dk, ref_dv = torch.zeros_like(key), torch.zeros_like(value)
            for start in range(0, q.size(0), 512):
                rows = slice(start, min(start + 512, q.size(0)))
                query = q[rows, head].float().contiguous()
                grad_output = grad[rows, head].float().contiguous()
                logits = (query @ key.T) * scale
                prob = logits.softmax(dim=-1)
                check("out", output[rows, head], prob @ value)
                check("lse", lse[rows, head], logits.logsumexp(dim=-1))
                grad_prob = grad_output @ value.T
                grad_score = prob * (grad_prob - (prob * grad_prob).sum(-1, keepdim=True))
                check("dq", dq[rows, head], (grad_score @ key) * scale)
                ref_dk.addmm_(grad_score.T, query, alpha=scale)
                ref_dv.addmm_(prob.T, grad_output)
            check("dk", dk[:, head], ref_dk)
            check("dv", dv[:, head], ref_dv)
    return errors


def measure(d, v_dim, heads, seq_q, seq_k, layout, cache, proof):
    torch.manual_seed(421)
    def draw(length, dim):
        result = torch.randn((length, heads, dim), device="cuda", dtype=torch.bfloat16) * 0.125
        if layout == "head":
            result = result.transpose(0, 1).contiguous().transpose(0, 1)
        return result.requires_grad_()

    q, k, v, grad = [draw(n, dim) for n, dim in
                     ((seq_q, d), (seq_k, d), (seq_k, v_dim), (seq_q, v_dim))]
    cu_q, cu_k = (torch.tensor([0, n], dtype=torch.int32, device="cuda")
                  for n in (seq_q, seq_k))
    out, lse = flash_attn_varlen_func(q, k, v, cu_q, cu_k, seq_q, seq_k,
                                      causal=False, is_varlen=False)
    def backward():
        return torch.autograd.grad(out, (q, k, v), grad, retain_graph=True)

    for _ in range(3):
        dq, dk, dv = backward()
    rounds = []
    for _ in range(3):
        events = []
        for _ in range(10):
            cache.zero_()
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            gradients = backward()
            stop.record()
            events.append((start, stop))
        torch.cuda.synchronize()
        rounds.append([start.elapsed_time(stop) for start, stop in events])
        del gradients

    flop = 2 * heads * seq_q * seq_k * (3 * d + 2 * v_dim)
    errors = full_reference(q, k, v, grad, out, lse, dq, dk, dv) if proof else {}
    return dict(gpu=torch.cuda.get_device_name(), d=d, dv=v_dim, h=heads,
                sq=seq_q, sk=seq_k, layout=layout, flop=flop, rounds_ms=rounds,
                round_median_tf=[flop / statistics.median(times) / 1e9 for times in rounds],
                full_fp32_max_abs_by_tensor=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", action="store_true", help="check every output and all gradients")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    cache = torch.empty(96 * 1024 ** 2 // 4, dtype=torch.int32, device="cuda")
    for shape in [(128, 128, 2, 16384, 40960, "head"),
                  (128, 128, 2, 4096, 65536, "seq"),
                  (128, 128, 2, 4096, 81920, "seq"),
                  (192, 128, 2, 4096, 65536, "seq")]:
        print(json.dumps(measure(*shape, cache, args.proof)), flush=True)
