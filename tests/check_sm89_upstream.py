"""Run the upstream numerical checks on Ada, with bounded FP32 reference allocations."""

import itertools

import torch

from lib import ExtraTestParamForDecode, TestParam
from quant import KVCacheLayout as Layout
from test_flash_mla_dense_decoding import TestParam as DenseCase, test_flash_mla as check_dense
from test_flash_mla_sparse_decoding import test_flash_mla as check_sparse
from test_flash_mla_sparse_prefill import run_test as check_prefill


def main():
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Select an Ada GPU")
    torch.set_default_device("cuda")
    torch.set_float32_matmul_precision("highest")
    dense = prefill = sparse = 0
    for dtype, dim in itertools.product((torch.float16, torch.bfloat16), (512, 576)):
        torch.set_default_dtype(dtype)
        for (sq, hq, hk), causal, ragged in itertools.product(
            ((1, 1, 1), (3, 9, 3), (2, 64, 1), (4, 128, 2)), (False, True), (False, True)
        ):
            check_dense(DenseCase(3, sq, 173, ragged, causal, False, ragged, 64, hq, hk, dim, 512, 391 + dense))
            dense += 1
        for b, sq, length, hq, hk in ((16, 4, 2048, 64, 2), (2, 2, 16385, 64, 1)):
            check_dense(DenseCase(b, sq, length, True, True, False, False, 64, hq, hk, dim, 512, 1701 + dense))
            dense += 1

    torch.set_default_dtype(torch.bfloat16)
    for dim, hq, (sq, n, k), sink, invalid in itertools.product(
        (512, 576), (64, 128), ((1, 96, 128), (7, 320, 384), (9, 1536, 1024)),
        (False, True), (False, True)
    ):
        case = TestParam(sq, n, k, h_q=hq, d_qk=dim, seed=812 + prefill, num_runs=0,
                         have_topk_length=sink, have_attn_sink=sink, is_all_indices_invalid=invalid)
        assert check_prefill(case), case
        prefill += 1

    layouts = ((Layout.V32_FP8Sparse, None), (Layout.V32_FP8Sparse, Layout.V32_FP8Sparse),
               (Layout.V4_FP8Sparse, Layout.V4_FP8Sparse), (Layout.V41_FP8Sparse, None),
               (Layout.V41_FP8Sparse, Layout.V41_FP8Sparse), (Layout.V41_FP8Sparse, Layout.V41_FP4))
    for (layout, extra), hq, ragged, invalid in itertools.product(layouts, (64, 128), (False, True), (False, True)):
        dec = ExtraTestParamForDecode(b=3, is_varlen=ragged, have_zero_seqlen_k=ragged, block_size=61,
                                      kvcache_layout=layout)
        if extra is not None:
            dec.extra_s_k, dec.extra_topk, dec.extra_block_size = 262, 129, 53
            dec.extra_kvcache_layout, dec.have_extra_topk_length = extra, ragged
        case = TestParam(3, 377, 320, h_q=hq, d_qk=layout.get_meta()[0], seed=301 + sparse, num_runs=0,
                         decode=dec, have_topk_length=ragged, have_attn_sink=True, is_all_indices_invalid=invalid)
        assert check_sparse(case).is_correct, case
        sparse += 1
    print(f"PASSED {dense} dense decode, {prefill} sparse prefill, {sparse} quantized decode")


if __name__ == "__main__":
    main()
