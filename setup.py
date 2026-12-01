import os
from pathlib import Path
from datetime import datetime
import subprocess
import re

from setuptools import setup, find_packages
import torch

from torch.utils.cpp_extension import (
    BuildExtension,
    CUDAExtension,
    IS_WINDOWS,
    CUDA_HOME
)


def is_flag_set(flag: str) -> bool:
    return os.getenv(flag, "FALSE").lower() in ["true", "1", "y", "yes"]

def get_features_args():
    features_args = []
    if is_flag_set("FLASH_MLA_DISABLE_FP16"):
        features_args.append("-DFLASH_MLA_DISABLE_FP16")
    return features_args

def get_arch_flags():
    # Check NVCC Version
    # NOTE The "CUDA_HOME" here is not necessarily from the `CUDA_HOME` environment variable. For more details, see `torch/utils/cpp_extension.py`
    assert CUDA_HOME is not None, "PyTorch must be compiled with CUDA support"
    nvcc_version = subprocess.check_output(
        [os.path.join(CUDA_HOME, "bin", "nvcc"), '--version'], stderr=subprocess.STDOUT
    ).decode('utf-8')
    nvcc_version_number = nvcc_version.split('release ')[1].split(',')[0].strip()
    major, minor = map(int, nvcc_version_number.split('.'))
    print(f'Compiling using NVCC {major}.{minor}')

    DISABLE_SM100 = is_flag_set("FLASH_MLA_DISABLE_SM100")
    DISABLE_SM90 = is_flag_set("FLASH_MLA_DISABLE_SM90")
    if major < 12 or (major == 12 and minor <= 8):
        assert DISABLE_SM100, "sm100 compilation for Flash MLA requires NVCC 12.9 or higher. Please set FLASH_MLA_DISABLE_SM100=1 to disable sm100 compilation, or update your environment."    # TODO Implement this

    arch_flags = []
    if not DISABLE_SM100:
        # We use architecture-specific (sm_100a / sm_103a) targets instead of the family-specific one (sm_100f) for better SASS code generation
        arch_flags.extend(["-gencode", "arch=compute_100a,code=sm_100a"])
        arch_flags.extend(["-gencode", "arch=compute_103a,code=sm_103a"])
    if not DISABLE_SM90:
        arch_flags.extend(["-gencode", "arch=compute_90a,code=sm_90a"])
    return arch_flags

def get_nvcc_thread_args():
    nvcc_threads = os.getenv("NVCC_THREADS") or "32"
    return ["--threads", nvcc_threads]

this_dir = os.path.dirname(os.path.abspath(__file__))

if IS_WINDOWS:
    cxx_args = ["/O2", "/std:c++20", "/DNDEBUG", "/W0"]
else:
    cxx_args = ["-O3", "-std=c++20", "-DNDEBUG", "-Wno-deprecated-declarations"]

def native_extension():
    subprocess.run(["git", "submodule", "update", "--init", "csrc/cutlass"])
    return CUDAExtension(
        name="flash_mla.cuda",
        sources=[
            # API
            "csrc/api/api.cpp",
            "csrc/api/sparse_prefill.cpp",
            "csrc/api/sparse_decode.cpp",
            "csrc/api/dense_fwd.cpp",
            "csrc/api/dense_bwd.cpp",
            "csrc/api/dense_decode.cpp",
            "csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp",

            # Misc kernels for decoding
            "csrc/kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu",
            "csrc/kernels/smxx/decode/combine/combine.cu",

            # sm90 dense decode
            "csrc/kernels/sm90/decode/dense/instantiations/fp16.cu",
            "csrc/kernels/sm90/decode/dense/instantiations/bf16.cu",

            # sm90 sparse decode
            "csrc/kernels/sm90/decode/sparse/instantiations/v4_persistent_h64.cu",
            "csrc/kernels/sm90/decode/sparse/instantiations/v4_persistent_h128.cu",
            "csrc/kernels/sm90/decode/sparse/instantiations/v32_persistent_h64.cu",
            "csrc/kernels/sm90/decode/sparse/instantiations/v32_persistent_h128.cu",

            # sm90 sparse prefill
            "csrc/kernels/sm90/prefill/sparse/instantiations/phase1_k512.cu",
            "csrc/kernels/sm90/prefill/sparse/instantiations/phase1_k512_topklen.cu",
            "csrc/kernels/sm90/prefill/sparse/instantiations/phase1_k576.cu",
            "csrc/kernels/sm90/prefill/sparse/instantiations/phase1_k576_topklen.cu",

            # sm100 dense prefill & backward
            "csrc/kernels/sm100/prefill/dense/fmha_cutlass_fwd_sm100.cu",
            "csrc/kernels/sm100/prefill/dense/fmha_cutlass_bwd_sm100.cu",

            # sm100 sparse prefill
            "csrc/kernels/sm100/prefill/sparse/fwd/head64/instantiations/phase1_h64_k512.cu",
            "csrc/kernels/sm100/prefill/sparse/fwd/head64/instantiations/phase1_h64_k576.cu",
            "csrc/kernels/sm100/prefill/sparse/fwd/head128/instantiations/phase1_k512.cu",
            "csrc/kernels/sm100/prefill/sparse/fwd/head128/instantiations/phase1_k576.cu",
            "csrc/kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/instantiations/phase1_k512.cu",

            # sm100 fused norm + rope + attn + rope + cast
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v4_h64_prefill_norm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v4_h64_prefill_nonorm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v4_h128_prefill_norm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v4_h128_prefill_nonorm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v4_h64_decode_norm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v4_h64_decode_nonorm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v4_h128_decode_norm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v4_h128_decode_nonorm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v41_h64_decode_norm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v41_h64_decode_nonorm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v41_h128_decode_norm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v41_h128_decode_nonorm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v41fp4_h64_decode_norm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v41fp4_h64_decode_nonorm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v41fp4_h128_decode_norm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations/v41fp4_h128_decode_nonorm.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/permute_q_b_proj/kernel.cu",
            "csrc/kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/permute_wv_proj/kernel.cu",

            # sm100 sparse decode
            "csrc/kernels/sm100/decode/sparse/head64/instantiations/v32_h64.cu",
            "csrc/kernels/sm100/decode/sparse/head64/instantiations/v32_h64_no_split.cu",
            "csrc/kernels/sm100/decode/sparse/head64/instantiations/v4_h64.cu",
            "csrc/kernels/sm100/decode/sparse/head64/instantiations/v4_h64_no_split.cu",
            "csrc/kernels/sm100/decode/sparse/head64/instantiations/v41_h64.cu",
            "csrc/kernels/sm100/decode/sparse/head64/instantiations/v41_h64_no_split.cu",
            "csrc/kernels/sm100/decode/sparse/head64/instantiations/v41fp4_h64.cu",
            "csrc/kernels/sm100/decode/sparse/head64/instantiations/v41fp4_h64_no_split.cu",
            "csrc/kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/instantiations/phase1_decode_k512.cu",
            "csrc/kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/instantiations/phase1_decode_k512_splitkv.cu",
            "csrc/kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/instantiations/phase1_decode_k512_v41.cu",
            "csrc/kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/instantiations/phase1_decode_k512_v41_splitkv.cu",
            "csrc/kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/instantiations/phase1_decode_k512_v41fp4.cu",
            "csrc/kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/instantiations/phase1_decode_k512_v41fp4_splitkv.cu",
        ],
        extra_compile_args={
            "cxx": cxx_args + get_features_args(),
            "nvcc": [
                "-O3",
                "-std=c++20",
                "-DNDEBUG",
                "-D_USE_MATH_DEFINES",
                "-Wno-deprecated-declarations",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--use_fast_math",
                "--ptxas-options=-v,--register-usage-level=10,--warn-on-spills,--warn-on-local-memory-usage,--warn-on-double-precision-use",
                "-lineinfo",
                "--source-in-ptx",
            ] + get_features_args() + get_arch_flags() + get_nvcc_thread_args(),
        },
        include_dirs=[
            Path(this_dir) / "csrc",
            Path(this_dir) / "csrc" / "kerutils" / "include",
            Path(this_dir) / "csrc" / "cutlass" / "include",
            Path(this_dir) / "csrc" / "cutlass" / "tools" / "util" / "include",
            Path(CUDA_HOME) / "targets" / "x86_64-linux" / "include" / "cccl",   # for cuda/std headers in CUDA 13+
            Path(CUDA_HOME) / "targets" / "sbsa-linux" / "include" / "cccl",
        ],
    )

# Explicit selection also works on a wheel builder without a visible GPU.
if "FLASH_MLA_SM89_ONLY" in os.environ:
    sm89_only = is_flag_set("FLASH_MLA_SM89_ONLY")
else:
    sm89_only = torch.cuda.is_available() and all(
        torch.cuda.get_device_capability(i) == (8, 9) for i in range(torch.cuda.device_count())
    )

def sm89_mha_extension():
    kernel = Path("csrc/kernels/sm89/mha")
    cutlass = Path(this_dir) / "csrc/cutlass/include"
    return CUDAExtension(
        name="flash_mla._sm89_mha",
        sources=[str(kernel / "bindings.cpp"), str(kernel / "kernel.cu")],
        include_dirs=[str(cutlass)],
        extra_compile_args={
            "cxx": cxx_args,
            "nvcc": ["-O3", "-std=c++17", "--expt-relaxed-constexpr",
                     "-gencode", "arch=compute_89,code=sm_89"],
        },
    )


def can_build_sm89_mha():
    nvcc = Path(CUDA_HOME or "") / "bin/nvcc"
    if not (CUDA_HOME and nvcc.is_file() and torch.version.cuda and
            (Path(this_dir) / "csrc/cutlass/include/cute/tensor.hpp").is_file()):
        return False
    match = re.search(r"release (\d+)\.", subprocess.check_output([str(nvcc), "--version"], text=True))
    return bool(match and int(match[1]) >= 12 and match[1] == torch.version.cuda.split(".")[0])


extensions = [] if sm89_only else [native_extension()]
if is_flag_set("FLASH_MLA_BUILD_SM89_MHA"):
    if not can_build_sm89_mha():
        raise RuntimeError("SM89 MHA requires CUTLASS and CUDA 12+ nvcc matching PyTorch's CUDA major version")
    extensions.append(sm89_mha_extension())
elif sm89_only and "FLASH_MLA_BUILD_SM89_MHA" not in os.environ and can_build_sm89_mha():
    extensions.append(sm89_mha_extension())

try:
    cmd = ['git', 'rev-parse', '--short', 'HEAD']
    rev = '+' + subprocess.check_output(cmd).decode('ascii').rstrip()
except Exception as _:
    now = datetime.now()
    date_time_str = now.strftime("%Y-%m-%d-%H-%M-%S")
    rev = '+' + date_time_str


setup(
    name="flash_mla",
    version="1.0.0" + rev,
    packages=find_packages(include=['flash_mla']),
    install_requires=["torch", "triton>=3.2"] if sm89_only else [],
    license_files=["LICENSE", "csrc/kernels/sm89/mha/LICENSE", "csrc/kernels/sm89/mha/AUTHORS",
                   "csrc/cutlass/LICENSE.txt"],
    ext_modules=extensions,
    cmdclass={"build_ext": BuildExtension},
)
