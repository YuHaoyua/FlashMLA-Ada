"""Run the V4.1 sparse-prefill cases from upstream bfba1fd on this CUDA branch."""

import argparse
import time
from itertools import product

import torch

from lib import TestParam
from test_flash_mla_sparse_prefill import run_test


def cases():
    heads = (128, 64)
    flags = (False, True)
    irregular = ((592, 128), (1840, 256), (1592, 384), (1521, 512), (95, 128), (153, 256), (114, 384))
    regular = ((128, 128), (256, 256), (512, 512))
    for hq, (s_kv, topk), s_q in product(heads, regular + irregular, (1, 62, 213)):
        yield TestParam(s_q, s_kv, topk, h_q=hq, num_runs=0)
    for hq, (s_kv, topk), s_q, sink, lengths, amplify in product(heads, irregular, (62, 213), flags, flags, flags):
        yield TestParam(s_q, s_kv, topk, h_q=hq, num_runs=0, have_attn_sink=sink, have_topk_length=lengths,
                        k_amplifier_portion=0.02 if amplify else 0., k_amplifier_ratio=256. if amplify else 1.)

    corners = ((1, 128, 128), (1, 256, 256), (1234, 4321, 4096), (4096, 2048, 2048))
    for hq, (s_q, s_kv, topk), amplify in product(heads, corners, flags):
        yield TestParam(s_q, s_kv, topk, h_q=hq, num_runs=0, have_attn_sink=True, have_topk_length=True,
                        is_all_indices_invalid=True, k_amplifier_portion=0.02 if amplify else 0.,
                        k_amplifier_ratio=256. if amplify else 1.)
    for hq, (s_kv, topk), s_q in product(heads, ((32, 2048), (64, 8192)), (1, 1024)):
        yield TestParam(s_q, s_kv, topk, h_q=hq, num_runs=0, have_attn_sink=True, have_topk_length=True)
    for hq in heads:
        yield TestParam(70000, 256, 256, h_q=hq, check_correctness=False, num_runs=0,
                        have_attn_sink=True, have_topk_length=True)
    for hq, s_kv in product((64, 128), (4096, 8192, 32768)):
        yield TestParam(4096, s_kv, 640, h_q=hq, have_attn_sink=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-only", action="store_true", help="Run and verify only the six timed shapes")
    parser.add_argument("-nc", "--no-cooldown", action="store_true", help="Skip the pause between timed shapes")
    parser.add_argument("-rf", "--run-to-finish", action="store_true", help="Report all numerical failures")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A CUDA device is required")
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_float32_matmul_precision("high")
    completed = 0
    failed = []
    for seed, case in enumerate(cases()):
        if args.benchmark_only and not case.num_runs:
            continue
        case.seed = seed
        if completed and case.num_runs and not args.no_cooldown:
            time.sleep(.3)
        completed += 1
        if not run_test(case, v41_suite=True):
            failed.append(seed)
            if not args.run_to_finish:
                break
    if failed:
        raise SystemExit(f"Failed seeds {failed} in {completed} cases")
    print(f"All {completed} cases passed!")


if __name__ == "__main__":
    main()
