#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath -m "${HY4_FLASHMLA_BUILD_DIR:-$PWD}")
python_bin="${PYTHON:-/home/yuhaoyu/qwen-deploy/venv/bin/python}"
"$python_bin" build.py --output-dir "$out"
lib=$(mktemp "$out/libhy4_flashmla.XXXXXX.so")
trap 'rm -f "$lib"' EXIT
nvcc_bin="${NVCC:-/usr/local/cuda-13.0/bin/nvcc}"
"$nvcc_bin" -std=c++17 -O3 -arch=sm_89 --shared --cudart shared -Xcompiler -fPIC \
    -I"$out/cubins" adapter.cu "$out/cubins/images.o" -lcuda -o "$lib"
chmod 755 "$lib"
mv -f "$lib" "$out/libhy4_flashmla.so"
echo "Built $out/libhy4_flashmla.so"
