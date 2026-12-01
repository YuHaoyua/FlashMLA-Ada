"""Select one SM89 workload for a device-counter profiler with --profile-from-start off."""

import argparse
import runpy
from pathlib import Path

import torch

import flash_mla
import lib
from bench_sm89 import prepare_mla


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("prefill", "decode", "dense", "mha-fwd", "mha-bwd"))
    parser.add_argument("--seed", type=int, default=1521, help="V4.1 decode matrix case index")
    args = parser.parse_args()
    torch.cuda.set_device(0)
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)
    if args.case == "prefill":
        p = lib.TestParam(4096, 4096, 640, h_q=128, d_qk=512, have_attn_sink=True, seed=313)
        t = lib.generate_testcase(p, with_dout=False)
        def call():
            return lib.run_flash_mla_sparse_fwd(p, t)
    elif args.case == "decode":
        suite = runpy.run_path(str(Path(__file__).with_name("test-sparse-decode.py")))
        p = suite["gen_testcase"]()[args.seed].to_test_param()
        p.seed = args.seed
        t = lib.generate_testcase_for_decode(p, v41_suite=True)
        metadata = flash_mla.get_mla_metadata()
        def call():
            return lib.run_flash_mla_decode(p, t, *metadata)
    elif args.case == "dense":
        functions, _ = prepare_mla("dense", 32, 64, 8192)
        call = functions["mla"]
    else:
        torch.manual_seed(0)
        length, batch, heads = 4096, 2, 128
        q, k, v = [(torch.randn(batch * length, heads, d) * .1).requires_grad_() for d in (192, 192, 128)]
        cu = torch.arange(batch + 1, dtype=torch.int32) * length
        def forward():
            return flash_mla.flash_attn_varlen_func(q, k, v, cu, cu, length, length,
                                                    softmax_scale=292**-.5, is_varlen=False)
        if args.case == "mha-fwd":
            call = forward
        else:
            out, _ = forward()
            grad = torch.randn_like(out) * .1
            def call():
                return torch.autograd.grad(out, (q, k, v), grad, retain_graph=True)
    for _ in range(2):
        call()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        call()
        torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
