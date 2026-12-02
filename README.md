# FlashMLA-Ada

FlashMLA-Ada brings paged and token-sparse Multi-head Latent Attention (MLA) to NVIDIA Ada GPUs with compute capability 8.9. It keeps DeepSeek's `flash_mla` Python API. A decoder can attend to an FP8 sliding-window cache and an FP4 extra cache in the same call. The kernels read the selected physical KV rows, unpack them on the GPU, and accumulate the online softmax in FP32.

[中文快速入门](README.zh-CN.md)

这是面向 NVIDIA Ada（SM89）的独立社区移植。支持稠密分页解码、稀疏预填充、FP8 与 FP4 双缓存解码，以及稠密 MHA 前向和反向。算子已在两张 RTX 4080 SUPER 上分别验证。[实测形状、吞吐与验证方法](docs/ada-benchmarks.md)

## Ada support

| Operation | Inputs and features | Python entry point |
|---|---|---|
| Dense paged MLA decode | BF16 or FP16, Q/K dimension 512 or 576, V dimension 512. Variable request lengths, grouped query heads and causal multi-token decoding. | `flash_mla_with_kvcache` |
| Sparse MLA prefill, forward | BF16, Q/K dimension 512 or 576, V dimension 512. Per-query token indices, optional top-k lengths and attention sinks. | `flash_mla_sparse_fwd` |
| Sparse MLA decode | BF16 queries with packed V3.2, V4 or V4.1 FP8 KV (V4.1 also accepts an FP4 extra cache with independent pages, indices and lengths), or FP16 queries with Q8_0 (672B) KV. | `flash_mla_with_kvcache` |
| Dense MHA prefill, forward and backward | BF16 or FP16, Q/K dimension 128 or 192, V dimension 128. Packed sequences, grouped heads, full or causal attention. | `flash_attn_varlen_func` |

The Triton kernels specialize on input shapes at first use. The decode path supports CUDA Graph replay. For eligible BF16 dense MHA with 192-wide Q/K and 128-wide V, an optional CUDA extension supplies both forward and backward kernels. Other supported dense MHA configurations use PyTorch's CUDA FlashAttention backend. The fused norm/RoPE/attention/cast entry point inherited from upstream requires SM100/103.

## Measured on RTX 4080 SUPER

Each card ran independently. The test system used two modified 32 GB RTX 4080 SUPER cards with unlocked Tensor Core throughput and a 320 W power limit per card. Both cards ran the same shape in each row. The table reports useful attention throughput. Performance varies with the input shape, cache behavior and board configuration. The results include operator timing, shape details and validation coverage. [Ada benchmark report](docs/ada-benchmarks.md)

| Workload | GPU 0, TFLOP/s | GPU 1, TFLOP/s |
|---|---:|---:|
| BF16 dense paged MLA decode, B1, 128 heads, 131,072-token context | 119.65 | 119.04 |
| BF16 sparse MLA prefill, 256 queries, 256 heads, top-k 8,192 | 119.57 | 116.32 |
| Medium-batch BF16 sparse MLA prefill (Gluon), 64 queries, 64 heads, top-k 2,048 | 92.89 | 89.79 |
| Sparse decode, B512, four queries per request, 128 heads, FP8 + FP4 KV | 88.20 | 85.89 |
| Single-cache sparse decode, B64, 128 heads, top-k 2,048, V4.1 FP8 KV | 86.33 | 83.78 |
| Single-cache sparse decode, B64, 128 heads, top-k 2,048, V3.2 FP8 KV | 77.07 | 67.24\* |
| Single-cache sparse decode, B64, 64 heads, top-k 2,048, Q8_0 (672B) KV | 69.91 | 61.96\* |
| Dense MHA forward, B2, 8,192 tokens, 32 query heads, four KV heads, Q/K 192, V 128 | 178.36 | 172.60 |

<sub>\*Card 0 reflects the 8× Gluon scale-load deduplication (`473.7 µs` V3.2 FP8, `261.1 µs` Q8_0); Card 1 values are from the preceding pre-dedup dual-card pass.</sub>

### End-to-end serving benchmark (`Hy4-Flash-Maya-L`, 1M context)

Measured live on **Project Maya (`maya-hy4` v1.1.78)** running `Hy4-Flash-Maya-L` (`--tp 2 --kv q8 --mtp --max-context 1048576 --kv-streaming on --kv-resident 65536 --chunk 4096`) with cold cache (`cache_n = 0`), replacing only the attention backend with the SM89 Q8_0 AOT plugin in [`csrc/sm89_hy4_q8/`](csrc/sm89_hy4_q8/):

- **Hardware**: 2× modified 32 GB NVIDIA GeForce RTX 4080 SUPER (SM89, 32,760 MiB VRAM each, 320 W limit, PCIe Gen4 ×16, unlocked Tensor Core throughput, TP2) · AMD EPYC 7R13 48-Core Processor (48 cores / 96 threads) · 128 GB RAM (125 GiB visible)

| Workload | Native Maya Attention | FlashMLA Triton (`_mla_kernel`) | **FlashMLA Gluon + 8× Scale Dedup** | Speedup vs Native | Dual-GPU Median Util | Needle Retrieval |
|---|---:|---:|---:|---:|---:|---|
| 64K Prefill (`65,604` tok) | 2,171 tok/s | 2,837 tok/s | **2,967.1 tok/s** (`22.11 s`) | **+36.7%** | 100% / 100% | Pass |
| 131K Prefill (`131,146` tok) | 1,867 tok/s | 2,711 tok/s | **2,848.5 tok/s** (`46.04 s`) | **+52.6%** | 99% / 100% | Pass |
| 64K / 131K Decode (`64` tok) | — | ~71 tok/s | **72.3 / 73.9 tok/s** | Steady at 131K | — | Pass |

On the same host running **`DeepSeek-V4.1-Flash-1017` EXL3 2.25 bpw** (TP2, 1M context, ~96.9 GB experts in system RAM, cold cache `cache_n = 0`), adding `FORMAT=0` (direct BF16 sliding window + 288B FP4 compressed cache) to `_quantized_mla_kernel` enabled zero-unpack Gluon sparse prefill up to 1M context alongside `exp2` dual-cache decode: **64K prefill 2,467.3 tok/s** (decode **59.0 tok/s**), **131K prefill 2,679.1 tok/s** (+3.5% vs prior decode-only FlashMLA `2,589.7 tok/s`, decode **59.1 tok/s**, +5.7%), with 100% needle retrieval across 8K–131K (operator-level `T=4, 128+512` decode **14.06 µs** [4.77× vs native], `T=64..2048` prefill **1.35×–1.59×**).

## Install

Start with a Linux environment containing CUDA-enabled PyTorch and its matching Triton. Tested pairs include PyTorch 2.11.0+cu130 with Triton 3.6.0 and PyTorch 2.7.1+cu128 with Triton 3.3.1. To build the specialized MHA extension, install a CUDA toolkit version 12 or later whose major version matches `torch.version.cuda`. The source checkout pins the CUTLASS headers.

```bash
git clone --recursive https://github.com/YuHaoyua/FlashMLA-Ada.git
cd FlashMLA-Ada
python -c 'import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
FLASH_MLA_SM89_ONLY=1 python -m pip install --no-build-isolation .
```

An Ada device reports `(8, 9)`. On a build host where all visible GPUs are Ada, the installer selects SM89 automatically. Add `FLASH_MLA_BUILD_SM89_MHA=1` to the install command to require the native MHA extension, or set it to `0` for the Triton MLA and PyTorch MHA build. Ada quantized decode uses SM89-supported unpacking and conversion instructions in both tested environments.

## Run a paged decode

This example uses two requests, each with a different context length, one query token and 64 query heads. Each row of the page table maps logical page numbers to physical pages in the KV cache.

```python
import torch
from flash_mla import flash_mla_with_kvcache, get_mla_metadata

device = "cuda"
q = torch.randn(2, 1, 64, 576, device=device, dtype=torch.bfloat16)
kv = torch.randn(4, 64, 1, 576, device=device, dtype=torch.bfloat16)
pages = torch.tensor([[2, 0], [3, 1]], device=device, dtype=torch.int32)
lengths = torch.tensor([128, 91], device=device, dtype=torch.int32)

out, lse = flash_mla_with_kvcache(q, kv, pages, lengths, 512, *get_mla_metadata())
assert out.shape == (2, 1, 64, 512)
assert lse.shape == (2, 64, 1)
```

For sparse prefill, pass BF16 tensors shaped `[queries, query_heads, dim]` and `[kv_tokens, kv_heads, dim]` plus int32 indices shaped `[queries, kv_heads, topk]`. The result includes the output, maximum logit and log-sum-exp per query and head. [Public API](flash_mla/flash_mla_interface.py)

For sparse decode, pass `is_fp8_kvcache=True` and an int32 `indices` tensor. Each index encodes `physical_page * page_size + position_in_page`; use `-1` for padding. To attend to two caches in one softmax, supply `extra_k_cache` and `extra_indices_in_kvcache` as well. [Worked dual-cache examples](tests/test_sm89.py) · [Reference packer](tests/quant.py)

### Packed KV formats

The cache ABI follows DeepSeek FlashMLA commit `ba89a34`. In V4 and V4.1 pages, all token data rows precede the scale rows. Cache producers must match this layout, including scale placement. V4.1 FP4 is supported as the extra cache paired with a V4.1 FP8 main cache. [Upstream base](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7) · [Format definitions](tests/quant.py)

| KV format | Q/K dimension | Bytes per token |
|---|---:|---:|
| V3.2 FP8 | 576 | 656 |
| Q8_0 + FP16 RoPE | 576 | 672 |
| V4 FP8 | 512 | 584 |
| V4.1 FP8 | 512 | 528 |
| V4.1 FP4 | 512 | 288 |

For C/C++ serving engines using the 672-byte Q8_0 + FP16 RoPE KV layout (512 signed `int8` latent values, 16 `float16` group-32 scales, 64 `float16` RoPE values), an AOT SM89 plugin builder importing directly from `flash_mla.sm89` is provided in [`csrc/sm89_hy4_q8/`](csrc/sm89_hy4_q8/).

## Test

The first command exercises paged decode, sparse prefill, quantized caches, CUDA Graphs and MHA against numerical references. The following commands run the larger sparse and dense matrices from the repository root. They include long-context cases and require more device memory than the short example above.

```bash
python -m unittest discover -s tests -p test_sm89.py -v
python tests/test-sparse-prefill.py
python tests/test-sparse-decode.py
python tests/test_fmha_sm100.py --check-all
```

## Acknowledgments and licenses

This community port builds on DeepSeek's FlashMLA under the MIT license. The specialized Ada MHA kernels derive from Tri Dao's FlashAttention 2.8.3 under BSD-3-Clause and use NVIDIA CUTLASS. [FlashMLA license](LICENSE) · [MHA license](csrc/kernels/sm89/mha/LICENSE) · [MHA authors](csrc/kernels/sm89/mha/AUTHORS) · [CUTLASS license](https://github.com/NVIDIA/cutlass/blob/147f5673d0c1c3dcf66f78d677fd647e4a020219/LICENSE.txt)
