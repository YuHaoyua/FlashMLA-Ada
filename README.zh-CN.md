# FlashMLA-Ada 中文快速入门

FlashMLA-Ada 是面向 NVIDIA Ada（计算能力 8.9）的 FlashMLA 社区移植，保留 `flash_mla` Python 接口。解码时可以在一次注意力计算中同时读取 FP8 主缓存和 FP4 附加缓存。内核按物理索引读取所需的 KV，在 GPU 上解包，并用 FP32 累加在线 softmax。[English README](README.md) · [逐形状基准与验证方法](docs/ada-benchmarks.md)

## 支持的算子

| 用途 | 输入与功能 | Python 接口 |
|---|---|---|
| 稠密分页 MLA 解码 | BF16 或 FP16，Q/K 维度 512 或 576，V 维度 512，支持变长批次、多查询因果掩码和 CUDA Graph | `flash_mla_with_kvcache` |
| 稀疏 MLA 预填充 | BF16，每个查询可使用独立的 token 索引、有效 top-k 长度和可选 attention sink | `flash_mla_sparse_fwd` |
| 稀疏 MLA 解码 | BF16 查询配合 V3.2、V4 或 V4.1 FP8 KV（V4.1 可再接独立索引的 FP4 缓存），或 FP16 查询配合 Q8_0（672B）KV | `flash_mla_with_kvcache` |
| 稠密 MHA 预填充 | 前向与反向，Q/K 维度 128 或 192，V 维度 128，支持定长、变长和因果注意力 | `flash_attn_varlen_func` |

两张改装的 32 GB RTX 4080 SUPER 已解锁 Tensor Core 吞吐，功耗上限均为 320 W，各自独立计时。BF16 稠密分页 131,072 长上下文解码达到 **119.65 / 119.04 TFLOP/s**；BF16 稀疏预填充在 256 查询、256 头、top-k 8192 时达到 **119.57 / 116.32 TFLOP/s**，中等批次（64 查询、64 头、top-k 2048）达到 **92.89 / 89.79 TFLOP/s**；单缓存 Gluon 量化解码在 B64、top-k 2048 下 V4.1 FP8（128 头）达到 **86.33 / 83.78 TFLOP/s**、V3.2 FP8（128 头，含 8× scale 加载去重）卡 0 达到 **77.07 TFLOP/s**、Q8_0（672B，64 头）卡 0 达到 **69.91 TFLOP/s**；V4.1 FP8＋FP8 / FP8＋FP4 双缓存解码在 batch 512、每请求 4 查询、128 头时分别达到 **93.71 / 91.89** 与 **88.20 / 85.89 TFLOP/s**。两个数字分别对应两张卡。[完整配置、实测时延与精度范围](docs/ada-benchmarks.md)

## 端到端推理实测（`Hy4-Flash-Maya-L`，1M 上下文）

在 **Project Maya（`maya-hy4` v1.1.78）** 线上服务中运行 `Hy4-Flash-Maya-L`（`--tp 2 --kv q8 --mtp --max-context 1048576 --kv-streaming on --kv-resident 65536 --chunk 4096`，冷缓存 `cache_n = 0`），仅将注意力后端替换为 [`csrc/sm89_hy4_q8/`](csrc/sm89_hy4_q8/) SM89 AOT 插件：

- **测试硬件**：2× 改装 32 GB NVIDIA GeForce RTX 4080 SUPER（SM89，每卡 32,760 MiB 显存，320 W 功耗上限，PCIe Gen4 ×16，已解锁 Tensor Core 吞吐，TP2）· AMD EPYC 7R13 48-Core Processor（48 核 / 96 线程）· 128 GB 系统内存（125 GiB 可用）

| 场景 | Maya 原生 Attention | FlashMLA Triton (`_mla_kernel`) | **FlashMLA Gluon + 8× scale 去重** | 相对原生提速 | 双卡 GPU 利用率中位数 | 大海捞针 |
|---|---:|---:|---:|---:|---:|---|
| 64K Prefill（`65,604` tok） | 2,171 tok/s | 2,837 tok/s | **2,967.1 tok/s**（`22.11 s`） | **+36.7%** | 100% / 100% | 通过 |
| 131K Prefill（`131,146` tok） | 1,867 tok/s | 2,711 tok/s | **2,848.5 tok/s**（`46.04 s`） | **+52.6%** | 99% / 100% | 通过 |
| 64K / 131K Decode（`64` tok） | — | ~71 tok/s | **72.3 / 73.9 tok/s** | 长上下文无衰减 | — | 通过 |

同一台主机运行 **`DeepSeek-V4.1-Flash-1017` EXL3 2.25 bpw**（TP2，1M 上下文，~96.9 GB 专家位于系统内存，冷缓存 `cache_n = 0`），通过为 `_quantized_mla_kernel` 增加 `FORMAT=0`（原生 BF16 滑窗 + 288B FP4 压缩缓存直读）消除全量解包与 16K 上下文限制，并配合 `exp2` 双缓存解码：64K 预填充 **2,467.3 tok/s**（解码 **59.0 tok/s**），131K 预填充 **2,679.1 tok/s**（相对此前仅解码接入 `2,589.7 tok/s` 提速 **+3.5%**，解码 **59.1 tok/s**、**+5.7%**），8K–131K 大海捞针全部通过（算子级 `T=4, 128+512` 解码 **14.06 µs** [4.77× vs 原生]，`T=64..2048` 预填充 **1.35×–1.59×**）。

## 安装

在 Linux 环境中预装 CUDA 版 PyTorch 和配套 Triton。已验证的组合包括 PyTorch 2.11.0+cu130 与 Triton 3.6.0，以及 PyTorch 2.7.1+cu128 与 Triton 3.3.1。

```bash
git clone --recursive https://github.com/YuHaoyua/FlashMLA-Ada.git
cd FlashMLA-Ada
python -c 'import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
FLASH_MLA_SM89_ONLY=1 python -m pip install --no-build-isolation .
```

Ada 的计算能力输出为 `(8, 9)`。Triton 首次调用时编译 MLA 内核并写入本地缓存。对于适用的 BF16 Q/K 192、V 128 稠密 MHA，安装程序可编译专用 CUDA 扩展，需要 CUTLASS 子模块和 CUDA 12 或更高版本的 `nvcc`，工具链主版本应与 `torch.version.cuda` 一致。可额外设置 `FLASH_MLA_BUILD_SM89_MHA=1` 强制编译扩展，或设为 `0` 使用 Triton MLA 和 PyTorch MHA。

## 运行稀疏预填充

下面用 16 个查询和 64 个查询头读取同一个 KV 序列。每个查询各自选择 128 个 token，返回注意力输出、每个头的最大 logit 和 log-sum-exp。

```python
import torch
from flash_mla import flash_mla_sparse_fwd

device = "cuda"
q = torch.randn(16, 64, 512, device=device, dtype=torch.bfloat16)
kv = torch.randn(2048, 1, 512, device=device, dtype=torch.bfloat16)
indices = torch.stack([
    torch.randperm(2048, device=device, dtype=torch.int32)[:128]
    for _ in range(16)
]).unsqueeze(1)

out, max_logits, lse = flash_mla_sparse_fwd(q, kv, indices, 512**-0.5)
assert out.shape == (16, 64, 512)
assert max_logits.shape == lse.shape == (16, 64)
```

稀疏解码调用 `flash_mla_with_kvcache`，传入 `is_fp8_kvcache=True`。此时 `indices` 存放物理位置，编码为 `物理页号 × 每页 token 数 + 页内位置`，填充位置写 `-1`。双缓存解码再传 `extra_k_cache` 和 `extra_indices_in_kvcache`，内核对两组有效 KV 一起做 softmax。[稠密分页示例](README.md#run-a-paged-decode) · [双缓存测试用例](tests/test_sm89.py)

## 缓存格式与测试

缓存布局沿用上游提交 `ba89a34`。V3.2 FP8 每 token 656 字节，Q8_0 + FP16 RoPE 为 672 字节（512 个 `int8` + 16 个 FP16 group-32 scale + 64 个 FP16 RoPE，面向 C/C++ 推理引擎的 AOT 插件构建脚本见 [`csrc/sm89_hy4_q8/`](csrc/sm89_hy4_q8/)），V4 FP8 为 584 字节，V4.1 FP8 和 FP4 分别为 528 和 288 字节。V4、V4.1 每页先存放整页的 token 数据，再存放缩放因子。接入推理框架时，写入缓存的一端也必须遵循这个排列。V4.1 的 FP4 附加缓存与 FP8 主缓存配套使用。[格式定义与参考量化器](tests/quant.py)

在仓库根目录运行。第一条是快速正确性测试，后三条覆盖更大形状，对显存的需求也更高。

```bash
python -m unittest discover -s tests -p test_sm89.py -v
python tests/test-sparse-prefill.py
python tests/test-sparse-decode.py
python tests/test_fmha_sm100.py --check-all
```

本项目基于采用 MIT 许可证的 DeepSeek FlashMLA。Ada 稠密 MHA 专用内核源自 Tri Dao 的 FlashAttention 2.8.3，采用 BSD-3-Clause 许可证，并使用 NVIDIA CUTLASS。[项目许可证](LICENSE) · [MHA 许可证](csrc/kernels/sm89/mha/LICENSE) · [MHA 作者](csrc/kernels/sm89/mha/AUTHORS)
