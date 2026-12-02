"""AOT-compile SM89 FlashMLA Q8_0 (FORMAT=672) cubins directly from flash_mla.sm89."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

here = Path(__file__).resolve().parent
repo = here.parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, default=here)
args = parser.parse_args()

sys.path.insert(0, str(repo))
from flash_mla.sm89 import _mla_kernel, _merge  # noqa: E402

target = GPUTarget("cuda", 89, 32)
out = args.output_dir.resolve() / "cubins"
out.mkdir(parents=True, exist_ok=True)
entries = []
metadata = []
symbols = []


def compile_kernel(fn, label, types, constants, warps, stages, bh=0):
    signature = {arg: "constexpr" if arg in constants else types[arg] for arg in fn.arg_names}
    aligned = {"Q", "KV", "Acc", "Out", "Max", "Sum", "Lse"}
    attrs = {
        (i,): [("tt.divisibility", 16)]
        for i, arg in enumerate(fn.arg_names)
        if arg in aligned and signature[arg].startswith("*")
    }
    kernel = triton.compile(
        ASTSource(fn, signature=signature, constexprs=constants, attrs=attrs),
        target=target,
        options={"num_warps": warps, "num_stages": stages},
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
#   splits=1  : prefill (T>=16) or tiny cap -> BH=32 for H>=32 (2x less KV traffic), BN=64, 8 warps, st=1
#   splits=4  : medium batch                -> BH=32 for H>=32, BN=64, 8 warps, st=2
#   splits=16 : SWA (cap<=512) & T=4 H=32   -> BH=32 for H==32 else 16, BN=32, 8 warps, st=1
#   splits=32 : small-batch indexed decode  -> BH=16, BN=64, 8 warps, st=1
for heads in (16, 32, 64):
    for splits in (1, 4, 16, 32):
        if splits <= 4:
            bh = 32 if heads >= 32 else 16
            bn = 64
            stages = 2 if splits == 4 else 1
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
            DENSE=False, CAUSAL=False, SPLITS=splits, PARTIAL=(splits > 1),
            BH=bh, BN=bn, ONE_TILE=False, SPLIT_BASE=0,
        )
        types = dict(
            Q="*fp16", KV="*i8", Index="*i32", Lengths="*i32", Sink="*fp32", Out="*fp32",
            Max="*fp32", Sum="*fp32", IS0="i32", rows="i32", num_pages="i32", capacity="i32", scale="fp32",
        )
        if splits == 1:
            constants["Max"] = None
        else:
            constants["Sink"] = None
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
