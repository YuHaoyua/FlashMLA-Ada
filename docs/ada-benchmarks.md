# Measurements on RTX 4080 SUPER

Two SM89 RTX 4080 SUPER cards ran each workload independently on December 2, 2026. Both were modified 32 GB cards (32,760 MiB visible) with the full 1,024 dense BF16-to-FP32 FLOP per SM per cycle enabled and measured. Each had 80 SMs, 64 MiB L2 and a 320 W power limit. The results below describe these boards and their dynamic boost clocks. The test environment was Linux, PyTorch 2.11.0+cu130, Triton 3.6.0, CUDA Toolkit 13.0.88 and driver 580.178.04.

## Throughput and latency

Each row uses identical dimensions on both cards. Q is the number of queries per request, H is the number of query heads, and S is the KV length. The sparse cases use 512-dimensional queries and values with one KV head. A mixed FP8/FP4 row reads both packed caches and performs dequantization inside the attention operation. [Selected per-card latencies, shapes and FLOP counts](ada-benchmarks.csv)

| Operation | Input | Card 0, TFLOP/s | Card 1, TFLOP/s |
|---|---|---:|---:|
| Sparse BF16 prefill | Q4096, H128, S8192, top-k 640 | 106.05 | 103.20 |
| Sparse BF16 prefill, independent indices | Q512, H128, S4096, top-k 2048 | 114.91 | 111.62 |
| Sparse BF16 prefill, independent indices | Q256, H256, S16384, top-k 8192 | 119.57 | 116.32 |
| V4.1 decode, FP8 + FP8 KV | B512, Q4, H128, top-k 128 + 512 | 93.71 | 91.89 |
| V4.1 decode, FP8 + FP4 KV | B512, Q4, H128, top-k 128 + 512 | 88.20 | 85.89 |
| V4.1 decode interface, FP8 + FP4 KV | B1, Q4096, H128, top-k 128 + 512 | 105.77 | 102.92 |
| Single-cache V4.1 FP8 decode (Gluon) | B64, Q1, H128, top-k 2048, D512/V512 | 86.33 | 83.78 |
| Single-cache V3.2 FP8 decode (Gluon, dedup scales) | B64, Q1, H128, top-k 2048, D576/V512 | 77.07 | 67.24\* |
| Single-cache Q8_0 (672B) decode (Gluon, dedup scales) | B64, Q1, H64, top-k 2048, D576/V512 | 69.91 | 61.96\* |
| Medium-batch sparse BF16 prefill (Gluon) | Q64, H64, top-k 2048, D576/V512 | 92.89 | 89.79 |
| Dense paged BF16 decode | B1, Q1, H128, S131072, D576/V512 | 119.65 | 119.04 |
| Dense BF16 MHA forward | B2, Q=S8192, 32 query / 4 KV heads, D192/V128 | 178.36 | 172.60 |
| Dense BF16 MHA backward | B1, Q16384, S40960, 2 heads, D128/V128 | 151.93 | 149.78 |

For single-request dense paged decode at H128, 2,048 KV tokens took **17.83 / 17.81 µs** across Card 0 / Card 1. At 131,072 tokens, the same operation took **305.12 / 306.69 µs** (down from 309.72 / 310.91 µs after switching online softmax to `exp2`). These are warm CUDA Graph medians with one query per call. With FP8 + FP4 KV, B512/Q4 took **3.70 / 3.80 ms** for the whole batch.

### Single-cache quantized & medium-batch sparse prefill (CUDA Graph)

Measured with `python tests/bench_sm89.py --rounds 15 --repeats 12` (warm CUDA Graph medians against pre-dequantized PyTorch memory-efficient attention / batched matmul):

| Mode | Rows | H | K | Card 0 (µs) | Card 1 (µs) | Speedup vs PyTorch (Card 0) |
|---|---:|---:|---:|---:|---:|---:|
| `v41-fp8` (528B, Gluon) | 64 | 128 | 2,048 | 398.0 | 410.1 | 2.05× |
| `v32-fp8` (656B, BN64/w8) | 1 | 128 | 2,048 | 21.6 | 22.3 | 1.72× |
| `v32-fp8` (656B, Gluon) | 64 | 128 | 2,048 | 473.7 | 542.9\* | 1.84× |
| `q8-672` (672B, FP16 Q) | 4 | 32 | 2,048 | 22.6 | 23.3 | 2.03× |
| `q8-672` (672B, Gluon) | 64 | 64 | 2,048 | 261.1 | 294.6\* | 2.25× |
| `prefill` (BF16, Gluon) | 64 | 128 | 512 | 113.4 | 117.5 | 1.83× |
| `prefill` (BF16, Gluon) | 64 | 64 | 2,048 | 196.5 | 203.3 | 2.98× |

`\*` Card 0 reflects the 8× Gluon scale-load deduplication (`_repeat8` in `flash_mla/sm89_quantized.py`, cutting inner-loop scalar `ld.global` scale loads by 8×); Card 1 values for those two rows are from the preceding pre-dedup dual-card pass. In `csrc/sm89_hy4_q8/`, wiring this Gluon kernel into the `splits=1` path accelerated `T=64, H=32, K=2052` from **205.7 µs** to **136.9 µs** (1.50×) and `T=64, H=16, K=2052` from **151.9 µs** to **117.9 µs** (1.29×).

### End-to-end serving benchmark (`Hy4-Flash-Maya-L`, 1M context)

Measured live over the local HTTP serving endpoint of **Project Maya (`maya-hy4` v1.1.78)** on `Hy4-Flash-Maya-L` (`--tp 2 --kv q8 --mtp --max-context 1048576 --kv-streaming on --kv-resident 65536 --chunk 4096`) with cold KV cache (`cache_n = 0`), changing only the attention backend via [`csrc/sm89_hy4_q8/`](../csrc/sm89_hy4_q8/):

- **Host hardware**: AMD EPYC 7R13 48-Core Processor (1 socket, 48 cores / 96 threads), 128 GB RAM (125 GiB visible), 2× modified 32 GB NVIDIA GeForce RTX 4080 SUPER (SM89, 32,760 MiB VRAM each, 320 W power limit, PCIe Gen4 ×16, unlocked Tensor Core throughput, TP2).

| Workload | Native Maya Attention | FlashMLA Triton (`_mla_kernel`) | **FlashMLA Gluon + 8× Scale Dedup** | Speedup vs Triton / Native | Dual-GPU Median Util | Needle Retrieval |
|---|---:|---:|---:|---:|---:|---|
| 64K Prefill (`65,604` tok) | 2,171 tok/s | 2,837 tok/s | **2,967.1 tok/s** (`22.11 s`) | **+4.6% / +36.7%** | 100% / 100% | Pass |
| 131K Prefill (`131,146` tok) | 1,867 tok/s | 2,711 tok/s | **2,848.5 tok/s** (`46.04 s`) | **+5.1% / +52.6%** | 99% / 100% | Pass |
| 64K / 131K Decode (`64` tok) | — | ~71 tok/s | **72.3 / 73.9 tok/s** | Steady at 131K | — | Pass |

In-engine per-layer decode attention latency dropped from **35.1 µs** (native Maya kernel) to **13.6 µs** (**2.58×**), while the C-ABI AOT plugin prefill microbenchmarks (`T=64, K=2052`) reached **136.9 µs** (`H=32`, 1.50× vs `_mla_kernel`) and **117.9 µs** (`H=16`, 1.29×).

On the same host running **`DeepSeek-V4.1-Flash-1017` EXL3 2.25 bpw** (`--tp 2 --max-context 1048576 --mmap-experts on --dspark on --prefill-chunk 16384`, ~96.9 GB experts in system RAM, cold cache `cache_n = 0`), wiring `FORMAT=0` (direct BF16 sliding window + 288B FP4 compressed cache) into `_quantized_mla_kernel` (`BH=32, BN=64`) eliminated full-cache BF16 unpacking and the 16K pool limit while pairing with `exp2` `_dual_split_kernel` decode:

- **Operator microbenchmarks (Card 0)**: `T=1, 128+512` decode **10.96 µs** (2.66× vs native `29.18 µs`), `T=4, 128+512` decode **14.06 µs** (4.77× vs native `67.10 µs`); `T=64..2048` prefill **43.8–1,511.4 µs** (**1.35×–1.59×** vs native, including 131K `pool=33,024` at **758.6 µs** vs `1,023.7 µs`).
- **End-to-end cold-cache serving (vs prior decode-only `142105e`)**: 8K prefill **1,001.4 tok/s** (decode **47.7 tok/s**, +5.5%), 64K prefill **2,467.3 tok/s** (decode **59.0 tok/s**, +4.2%), 131K prefill **2,679.1 tok/s** (`48.94 s` vs `50.63 s`, **+3.5%**, decode **59.1 tok/s**, **+5.7%**), 100% needle retrieval across 8K–131K.

### Native SM89 FP8 (`m16n8k32.e4m3`) vs BF16-dequantization on V3.2 FP8 (656B)

On these SM89 cards, dense `4096^3` FP8-to-FP32 GEMM reaches **339.1 TFLOP/s** in cuBLAS (1.86× BF16's 182.2 TFLOP/s) and **206.4 TFLOP/s** in Triton (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`). We evaluated replacing V3.2 FP8's BF16 dequantization with native FP8 Tensor Core MMA on Card 0 (CUDA Graph medians, `K = 2,048`):

- **Small-batch warm L2** (`B1, H128` / `B4, H32`): Hybrid FP8 (`QK^T` in native E4M3, `PV` in BF16) reduced latency from **23.3 / 23.6 µs** to **18.5 / 18.4 µs** (+26%–28%). Under cold L2 (128 MiB eviction over a 131K-token cache), single-request `B1, H128` is bandwidth-bound (**32.8 µs** BF16-deq vs **31.7 µs** full FP8, +3.5%).
- **Large-batch** (`B64–128, H128`): V3.2's four independent per-128-channel FP32 scales force four separate scaled `QK^T` products and four per-group `P`-scaling reductions in `PV`, neutralizing most MMA gains (**521.0 µs** Gluon BF16-deq vs **569.9–589.7 µs** FP8 at B64; **1032.4 µs** vs **983.5 µs** [+5%] at B128). By contrast, a single-scale-per-512-dim FP8 upper bound reaches **821.5 µs** (88.9 TFLOP/s, +26% at B128).
- **Numerical accuracy**: BF16-dequantization achieves `max_abs <= 0.00018` (`rmse = 0.00003`), passing all outlier-amplified reference tests. Hybrid FP8 increases error ~5× (`max_abs = 0.00081`, `cos = 0.99993`) and full FP8 `QK+PV` increases error ~10× (`max_abs = 0.00167`, `cos = 0.99964`). FlashMLA-Ada therefore keeps exact BF16 dequantization as the default V3.2 FP8 path.

The dense BF16-to-FP32 reference rate for the two tested cards at 2.55 GHz is 208.896 TFLOP/s per card (80 × 1,024 × 2.55 GHz). At the D192/V128 forward shape above, the measured rates are **85.4% / 82.6%** of this reference. On Card 1, 128 query heads and 128 KV heads at the same dimensions reach 174.05 TFLOP/s (83.3%). The D128 backward measurement goes through the package's PyTorch FlashAttention dispatch. D192/V128 forward uses the native Ada extension.

### What the timings include

- A multiply-add counts as two FLOPs. Forward attention counts the QK and probability-times-V products. The sparse decode count includes valid selected tokens across both caches, all queries and all heads. For MHA backward, the count also includes recomputing attention scores. Softmax, indexing, reduction, dequantization and memory traffic contribute to time.
- The standard sparse prefill and V4.1 decode suites use the GPU time from the start of the first kernel to the end of the last kernel per call. Each run timed ten calls. The table uses the median of three run means. The FP8/FP4 cache is already packed at entry.
- For the two independent-index prefill shapes, each query samples distinct tokens across the cache. A 256 MiB buffer evicts L2 before every timed graph replay. Each run takes the median of 11 replays, followed by the median over three input seeds.
- Dense decode uses randomized physical pages, reusable paging metadata and 15 timed rounds. Each round replays a warmed graph 12 times for S2048 or eight times for S131072. Dense MHA forward uses device events with a cache clear before every call, two runs of ten calls. Long cross-attention backward uses three sets of ten calls and a 96 MiB cache clear before each call.

## Correctness and limits

Each card ran 316 sparse prefill cases. Of those, 314 checked output, maximum logit and log-sum-exp against a reference, and two 70,000-query cases checked execution. All 1,534 sparse decode cases checked output and log-sum-exp. The dense MHA matrix checked 32 forward and 16 backward shapes, with a chunked reference for long sequences. An independent dense decode sweep checked complete outputs and log-sum-exp at 48 configurations per card. Compute Sanitizer's memcheck and synccheck reported zero errors on Card 0 for the tested kernels.

A separate BF16 MHA check covered eight shapes with three seeds, comparing outputs, log-sum-exp and gradients to FP32. All passed with inputs and upstream gradients drawn at standard deviation 0.1. At standard deviation 0.5 in a seven-shape, single-seed stress test, five shapes passed. Two equal-length causal shapes exceeded the pointwise absolute-or-relative tolerance (absolute 0.001 or relative about 6.26%).

| Causal input, heads, QK/V dimensions | Seed | Tensors exceeding the pointwise tolerance | Maximum absolute output error |
|---|---:|---|---:|
| B2, Q=S512, H32, D128/V128 | 120228 | output, dQ, dV | 0.00501 |
| B1, Q=S1024, H16, D192/V128 | 120232 | output, dV | 0.00362 |

## Run the suites

From this checkout with the package installed, select one SM89 card at a time. The full long-sequence reference suites were tested on boards with 32 GB of memory.

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=".:tests${PYTHONPATH:+:$PYTHONPATH}"

python tests/test-sparse-prefill.py
python tests/test-sparse-decode.py
python tests/test_fmha_sm100.py --check-all
```

For only the six timed standard sparse prefill shapes or the 20 timed V4.1 decode shapes, pass `--benchmark-only` to the corresponding sparse script. The decode script emits both per-call time samples and the number of valid indices. To get the effective decode rate in this table, multiply the valid index count by `2 × H × (Dqk + Dv)` and divide by the measured time in seconds.

To run the supplemental independent-index prefill, long cross-attention backward and dense paged decode workloads, use the same environment.

```bash
python benchmark/ada_sparse_prefill.py
python benchmark/ada_sparse_prefill.py --queries 512 --heads 128 --topk 2048 --seed 820110
python benchmark/ada_mha_cross.py --proof
python tests/bench_sm89_eval.py --suite extended --only dense-r1-h128-k131072 \
    --timing graph --rounds 15 --repeats 8 --output dense-128k.jsonl
```
