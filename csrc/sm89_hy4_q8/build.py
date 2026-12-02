"""AOT-compile SM89 FlashMLA Q8_0 (FORMAT=672) cubins from flash_mla.sm89 & sm89_quantized."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

here = Path(__file__).resolve().parent
repo = here.parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, default=here)
args = parser.parse_args()

sys.path.insert(0, str(repo))
from flash_mla.sm89 import _mla_kernel, _merge  # noqa: E402
from flash_mla.sm89_quantized import _quantized_mla_kernel  # noqa: E402

target = GPUTarget("cuda", 89, 32)
out = args.output_dir.resolve() / "cubins"
out.mkdir(parents=True, exist_ok=True)
entries = []
metadata = []
symbols = []


def compile_kernel(fn, label, types, constants, warps, stages, bh=0, gluon=False):
    signature = {arg: "constexpr" if arg in constants else types[arg] for arg in fn.arg_names}
    aligned = {"Q", "KV", "K0", "Acc", "Out", "Max", "Sum", "Lse"}
    attrs = {
        (i,): [("tt.divisibility", 16)]
        for i, arg in enumerate(fn.arg_names)
        if arg in aligned and signature[arg].startswith("*")
    }
    src_cls = GluonASTSource if gluon else ASTSource
    opts = {"num_warps": warps} if gluon else {"num_warps": warps, "num_stages": stages}
    kernel = triton.compile(
        src_cls(fn, signature=signature, constexprs=constants, attrs=attrs),
        target=target,
        options=opts,
    )
    meta = kernel.metadata
    assert meta.global_scratch_size == meta.profile_scratch_size == 0
    data = kernel.asm["cubin"]
    (out / f"{label}.cubin").write_bytes(data)
    entries.append(f"extern const unsigned char {label}_image[];")
    symbols.append(f'{{{label}_image, "{meta.name}", {meta.shared}, {meta.num_warps * 32}, {bh}}}')
    metadata.append(
        dict(
            label=label,
            name=meta.name,
            shared=meta.shared,
            threads=meta.num_warps * 32,
            stages=stages,
            bh=bh,
            bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
        )
    )


# Tuned SM89 Q8_0 (672B) tile schedule per (heads, splits):
#   splits=1  : prefill (T>=16) or tiny cap -> Gluon _quantized_mla_kernel (shared-memory KV reuse,
#               deduplicated scale loads, BH=heads, BN=64 for H<=32 / BN=32 for H=64, 8 warps)
#   splits=4  : medium batch                -> _mla_kernel BH=32 for H>=32, BN=64, 8 warps, st=2
#   splits=16 : SWA (cap<=512) & T=4 H=32   -> _mla_kernel BH=32 for H==32 else 16, BN=32, 8 warps, st=1
#   splits=32 : small-batch indexed decode  -> _mla_kernel BH=16, BN=64, 8 warps, st=1
for heads in (16, 32, 64):
    bh_g = heads
    bn_g = 32 if heads == 64 else 64
    g_constants = dict(
        K1=None, I1=None, L1=None,
        QS0=heads * 576, QS1=0, QS2=576, KS0=672, KS1=0, IS01=0, IS10=0, IS11=0, NP1=0,
        SQ=1, H=heads, DIM=576, P0=1, P1=1, F0=672, F1=0, N1=0, BH=bh_g, BN=bn_g, ROW_GROUP=0,
    )
    g_types = dict(
        Q="*fp16", K0="*u8", I0="*i32", L0="*i32", Sink="*fp32", Out="*fp32", Lse="*fp32",
        IS00="i32", NP0="i32", scale="fp32", ROWS="i32", N0="i32",
    )
    compile_kernel(_quantized_mla_kernel, f"attn{heads}_1", g_types, g_constants, 8, 1, bh=bh_g, gluon=True)
    for splits in (4, 16, 32):
        if splits == 4:
            bh = 32 if heads >= 32 else 16
            bn = 64
            stages = 2
        elif splits == 16:
            bh = 32 if heads == 32 else 16
            bn = 32
            stages = 1
        else:  # splits == 32
            bh = 16
            bn = 64
            stages = 1
        warps = 8
        constants = dict(
            QS0=heads * 576, QS1=0, QS2=576, KS0=672, KS1=0, KS2=0, IS1=0, IS2=0,
            SQ=1, HQ=heads, GROUP=heads, DIM=576, PAGE=1, FORMAT=672,
            DENSE=False, CAUSAL=False, SPLITS=splits, PARTIAL=True,
            BH=bh, BN=bn, ONE_TILE=False, SPLIT_BASE=0, Sink=None,
        )
        types = dict(
            Q="*fp16", KV="*i8", Index="*i32", Lengths="*i32", Out="*fp32",
            Max="*fp32", Sum="*fp32", IS0="i32", rows="i32", num_pages="i32", capacity="i32", scale="fp32",
        )
        compile_kernel(_mla_kernel, f"attn{heads}_{splits}", types, constants, warps, stages, bh=bh)
    for splits in (4, 16, 32):
        compile_kernel(
            _merge,
            f"merge{heads}_{splits}",
            dict(Acc="*fp32", Max="*fp32", Sum="*fp32", Sink="*fp32", Out="*fp32", Lse="*fp32", nheads="i32"),
            dict(MaxOut=None, HQ=heads, SPLITS=splits, BS=splits, BD=128),
            warps=4,
            stages=1,
            bh=0,
        )

(out / "specs.inc").write_text(
    'extern "C" {\n'
    + "\n".join(entries)
    + "\n}\nstatic const Spec specs[] = {\n"
    + ",\n".join(symbols)
    + "\n};\n"
)
(out / "images.S").write_text(
    ".section .rodata\n"
    + "".join(
        f'.balign 16\n.globl {m["label"]}_image\n.hidden {m["label"]}_image\n'
        f'{m["label"]}_image:\n.incbin "{m["label"]}.cubin"\n'
        for m in metadata
    )
    + '.section .note.GNU-stack,"",@progbits\n'
)
(out / "manifest.json").write_text(
    json.dumps(
        dict(
            flashmla=str(repo),
            commit=subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
            source="flash_mla/sm89.py",
            source_sha256=hashlib.sha256((repo / "flash_mla/sm89.py").read_bytes()).hexdigest(),
            triton=triton.__version__,
            kernels=metadata,
        ),
        indent=2,
    )
    + "\n"
)
subprocess.run(["as", "-o", str(out / "images.o"), str(out / "images.S")], cwd=out, check=True)
print(f"Compiled {len(metadata)} SM89 Q8_0 cubins into {out}")
