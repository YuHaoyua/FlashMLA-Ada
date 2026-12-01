"""Time sparse BF16 prefill with an independent top-k index list for each query."""

import argparse
import statistics

import torch

from bench_sm89 import timing_samples
from flash_mla import flash_mla_sparse_fwd


def verify(q, kv, indices, sink, result):
    output, maximum, lse = result
    rows, heads, dim = q.shape
    topk = indices.size(-1)
    chunk = max(1, min(16, (16 << 20) // (4 * topk * (dim + heads))))
    for start in range(0, rows, chunk):
        group = slice(start, min(rows, start + chunk))
        keys = kv[indices[group, 0].long(), 0].float()
        scores = torch.bmm(q[group].float(), keys.transpose(1, 2)) * (dim ** -0.5)
        expected_lse = torch.logsumexp(scores, -1)
        expected_output = torch.bmm(scores.softmax(-1), keys[..., :512])
        expected_output *= torch.sigmoid(expected_lse - sink).unsqueeze(-1)
        torch.testing.assert_close(output[group].float(), expected_output, atol=.004, rtol=.018)
        torch.testing.assert_close(maximum[group], scores.amax(-1), atol=2e-4, rtol=3e-4)
        torch.testing.assert_close(lse[group], expected_lse, atol=2e-4, rtol=3e-4)


@torch.inference_mode()
def measure(args, seed):
    torch.manual_seed(seed)
    dims = dict(dtype=torch.bfloat16, device="cuda")
    q = torch.randn(args.queries, args.heads, args.dim, **dims) * .5
    count = max(4096, 2 * args.topk)
    kv = torch.randn(count, 1, args.dim, **dims) * .5
    sink = torch.randn(args.heads, dtype=torch.float32, device="cuda") + 5
    order = torch.rand(args.queries, 1, count, device="cuda", dtype=torch.float32).argsort(-1)
    indices = order[:, :, :args.topk].to(torch.int32).contiguous()
    del order

    def forward():
        return flash_mla_sparse_fwd(q, kv, indices, args.dim ** -0.5, attn_sink=sink)

    verify(q, kv, indices, sink, forward())
    samples, = timing_samples([forward], args.rounds, 1, False, evict_bytes=256 << 20)
    return statistics.median(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=256)
    parser.add_argument("--heads", type=int, default=256)
    parser.add_argument("--dim", type=int, choices=(512, 576), default=512)
    parser.add_argument("--topk", type=int, default=8192)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--seed", type=int, default=820115, help="First input seed (three seeds spaced by 100)")
    args = parser.parse_args()
    if min(args.queries, args.heads, args.topk, args.rounds) < 1:
        parser.error("queries, heads, topk and rounds must all be positive")
    torch.set_float32_matmul_precision("highest")
    medians = [measure(args, seed) for seed in range(args.seed, args.seed + 300, 100)]
    us = statistics.median(medians)
    work = 2 * args.queries * args.heads * args.topk * (args.dim + 512)
    print(f"{us:.2f} us, {work / us / 1e6:.2f} useful TFLOP/s, FP32 reference passed")
