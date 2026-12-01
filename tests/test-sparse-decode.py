"""Run the V4.1 sparse-decode matrix from bfba1fd using this branch's paged KV layout."""

import argparse
import dataclasses
import json
import random
import statistics
import time

import torch
import flash_mla
import kernelkit as kk
import lib
import ref
from lib import RawTestParamForDecode as RawTestParam
from quant import KVCacheLayout as Layout


def gen_testcase() -> list[RawTestParam]:
    kk.set_random_seed(0)

    correctness_cases = []
    corner_cases = []
    for have_extra_k in [False, True]:
        for kvcache_layout, extra_kvcache_layout in [
            (Layout.V41_FP8Sparse, None),
            (Layout.V41_FP8Sparse, Layout.V41_FP4),   # fp4 extra_kv_cache
        ]:
            if extra_kvcache_layout is not None and not have_extra_k:
                continue    # The extra layout is meaningless without an extra cache
            for h_q in [64, 128]:
                have_topk_len = random.choice([False, True])
                have_extra_topk_len = random.choice([False, True, True]) if have_extra_k else False
                cur_correctness_cases = [
                    RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                have_topk_length=have_topk_len,
                                enable_attn_sink=random.randint(0, 1) == 1,
                                extra_s_k=extra_s_k,
                                extra_topk=extra_topk,
                                block_size=block_size,
                                extra_block_size=extra_block_size,
                                have_extra_topk_length=have_extra_topk_len,
                                d_qk=512,
                                kvcache_layout=kvcache_layout,
                                extra_kvcache_layout=extra_kvcache_layout,
                                check_correctness=True,
                                num_runs=0)
                    for (s_k, topk, block_size) in [
                        (512, 64, 5),
                        (512, 64, 69),
                        (1024, 576, 2),
                        (1024, 576, 61),
                        (2046, 2048, 1),
                        (2046, 2048, 64),
                        (2046, 2048, 576)
                    ]
                    for (extra_s_k, extra_topk, extra_block_size) in ([
                        (512, 64, 5),
                        (512, 64, 69),
                        (1024, 576, 2),
                        (1024, 576, 123),
                        (2046, 2048, 1),
                        (2046, 2048, 576)
                    ] if have_extra_k else [(None, None, None)])
                    for b in [4, 74, 321]
                    for s_q in [1, 3]
                    for is_varlen in ([True, False] if (b == 74 and not have_topk_len and not have_extra_topk_len) else [True])    # With b=74 and no varlen/topk_len/extra_topk_len, no request should be split-kv
                ]
                correctness_cases.extend(cur_correctness_cases)

                cur_corner_cases = [
                    RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                is_all_indices_invalid=is_all_indices_invalid,
                                have_zero_seqlen_k=have_zero_seqlen_k,
                                have_topk_length=have_topk_len,
                                enable_attn_sink=enable_attn_sink,
                                extra_s_k=extra_s_k,
                                extra_topk=extra_topk,
                                block_size=block_size,
                                extra_block_size=extra_block_size,
                                have_extra_topk_length=have_extra_topk_len,
                                d_qk=512,
                                kvcache_layout=kvcache_layout,
                                extra_kvcache_layout=extra_kvcache_layout,
                                check_correctness=True,
                                num_runs=0,
                    )
                    for (s_k, topk, block_size) in [
                        (512, 64, 61),
                        (650, 576, 53),
                    ]
                    for (extra_s_k, extra_topk, extra_block_size) in ([
                        (512, 64, 61),
                        (650, 576, 53),
                    ] if have_extra_k else [(None, None, None)])
                    for b in [1, 74, 321]
                    for s_q in [3]
                    for is_varlen in ([True, False] if (b == 74 and not have_topk_len and not have_extra_topk_len) else [True])
                    for is_all_indices_invalid in [True, False]
                    for have_zero_seqlen_k in [True, False]
                    for enable_attn_sink in [True, False]
                    if (is_all_indices_invalid or have_zero_seqlen_k or enable_attn_sink)
                ]
                corner_cases.extend(cur_corner_cases)

    # head128 with extra_topk not a multiple of B_TOPK (64): the partial extra block goes through the ceil + mask
    # scheduling of phase1 (h_q == 64 takes the head64 kernel, which requires the multiple)
    partial_extra_block_cases = [
        RawTestParam(4, 128, 3, 1, 512, True, 128,
                    extra_s_k=512, extra_topk=100, block_size=64, extra_block_size=64,
                    d_qk=512,
                    kvcache_layout=kvcache_layout,
                    extra_kvcache_layout=extra_kvcache_layout,
                    check_correctness=True, num_runs=0)
        for kvcache_layout, extra_kvcache_layout in [
            (Layout.V41_FP8Sparse, None),
            (Layout.V41_FP8Sparse, Layout.V41_FP4),
        ]
    ]

    base_and_bszs = [
        (RawTestParam(0, 64, 4, 1, 256, True, topk=128, d_qk=512, extra_s_k=2048, extra_topk=512, block_size=256, extra_block_size=64, kvcache_layout=Layout.V41_FP8Sparse), [64, 128, 256, 512]),
        (RawTestParam(0, 128, 4, 1, 256, True, topk=128, d_qk=512, extra_s_k=2048, extra_topk=512, block_size=256, extra_block_size=64, kvcache_layout=Layout.V41_FP8Sparse), [64, 128, 256, 512]),
        (RawTestParam(0, 64, 4, 1, 256, True, topk=128, d_qk=512, extra_s_k=2048, extra_topk=512, block_size=256, extra_block_size=64, kvcache_layout=Layout.V41_FP8Sparse, extra_kvcache_layout=Layout.V41_FP4), [64, 128, 256, 512]),
        (RawTestParam(0, 128, 4, 1, 256, True, topk=128, d_qk=512, extra_s_k=2048, extra_topk=512, block_size=256, extra_block_size=64, kvcache_layout=Layout.V41_FP8Sparse, extra_kvcache_layout=Layout.V41_FP4), [64, 128, 256, 512]),
    ]
    performance_cases = [
        # Production cases
        dataclasses.replace(base, b=b)
        for base, bszs in base_and_bszs
        for b in bszs
    ]
    performance_cases_prefill_as_decode = [
        RawTestParam(1, h_q, 4096, 1, 4096, False, 128, extra_s_k=4096, extra_topk=512, extra_block_size=64, d_qk=512, kvcache_layout=kvcache_layout, extra_kvcache_layout=extra_kvcache_layout)
        for h_q in [64, 128]
        for kvcache_layout, extra_kvcache_layout in [
            (Layout.V41_FP8Sparse, Layout.V41_FP8Sparse),
            (Layout.V41_FP8Sparse, Layout.V41_FP4),
        ]
    ]

    return correctness_cases + corner_cases + partial_extra_block_cases + performance_cases + performance_cases_prefill_as_decode


@torch.inference_mode()
def run_case(p):
    torch.cuda.empty_cache()
    t = lib.generate_testcase_for_decode(p, v41_suite=True)
    metadata, splits = flash_mla.get_mla_metadata()

    def decode():
        return lib.run_flash_mla_decode(p, t, metadata, splits)

    out, lse = decode()
    torch.cuda.synchronize()
    if p.num_runs:
        result = kk.bench_kineto(decode, p.num_runs, capture_calls=True)
        if result.is_using_nsys:
            # External profilers collect the NVTX-delimited kernel sequence directly.
            return _check_decode(p, t, out, lse)
        calls = result.calls
        names = [name for name, _, _ in calls[0]]
        assert all([name for name, _, _ in call] == names for call in calls)
        samples = [(max(end for _, _, end in call) - call[0][1]) * 1e6 for call in calls]
        stages = [[(end - begin) * 1e6 for _, begin, end in call] for call in calls]
        work = lib.count_flop_and_mem_vol_for_decode(p, t)
        valid = sum(int((scope.indices_in_kvcache >= 0).sum()) for scope in (t.kv_scope, t.extra_kv_scope)
                    if scope is not None)
        print("DECODE_RESULT", json.dumps(dict(seed=p.seed, b=p.decode.b, sq=p.s_q, h=p.h_q, kv=p.s_kv,
              extra_kv=p.decode.extra_s_k, topk=p.topk, extra_topk=p.decode.extra_topk,
              extra_fp4=p.decode.extra_kvcache_layout == Layout.V41_FP4, flops=work.flop,
              logical_bytes=work.mem_vol, kernel_names=names,
              split_launches=sum(n in ("_mla_kernel", "_dual_split_kernel") for n in names) if "_merge" in names else 0,
              merge_launches=names.count("_merge"),
              samples_us=samples, stages_us=stages, valid_indices=valid, tflops=work.flop / statistics.mean(samples) / 1e6)), flush=True)
    return _check_decode(p, t, out, lse)


def _check_decode(p, t, out, lse):
    out_ref, lse_ref = ref.ref_sparse_attn_decode(p, t)
    # Compare complete rows in chunks to bound the comparator's FP64 workspace.
    for a, b in zip(out.flatten(0, 1).split(32), out_ref.flatten(0, 1).split(32)):
        if not kk.check_is_allclose("out", a, b, abs_tol=1e-3, rel_tol=2.01/128, cos_diff_tol=5e-6):
            return False
    return kk.check_is_allclose("lse", lse, lse_ref, abs_tol=1e-6, rel_tol=8.01/65536)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("-pf", "--perf-only", "--benchmark-only", action="store_true")
    modes.add_argument("--correctness-only", action="store_true", help="Run the untimed reference cases")
    parser.add_argument("--shard", nargs=2, type=int, metavar=("INDEX", "COUNT"), default=(0, 1))
    parser.add_argument("-nc", "--no-cooldown", action="store_true")
    parser.add_argument("-rf", "--run-to-finish", action="store_true")
    args = parser.parse_args()
    index, count = args.shard
    if not 0 <= index < count:
        parser.error("shard indices are zero-based and must be smaller than COUNT")
    torch.set_default_device("cuda:0")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_float32_matmul_precision("high")
    cases = [(i, c.to_test_param()) for i, c in enumerate(gen_testcase()) if i % count == index
             and (not args.perf_only or c.num_runs) and (not args.correctness_only or not c.num_runs)]
    failed = []
    for j, (seed, p) in enumerate(cases, 1):
        p.seed = seed
        print(f"[{j}/{len(cases)}] seed={seed}", flush=True)
        if j > 1 and p.num_runs and not args.no_cooldown:
            time.sleep(.3)
        if not run_case(p):
            failed.append(seed)
            if not args.run_to_finish:
                break
    if failed:
        raise SystemExit(f"Failed seeds {failed}")
    print(f"All {len(cases)} cases passed!")


if __name__ == "__main__":
    main()
