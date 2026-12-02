"""Accuracy & latency verification for SM89 FlashMLA Q8_0 (672B) C-ABI plugin."""
import argparse
import ctypes
import math
import time
from pathlib import Path

import torch


def quantize_q8_672(rows_f32):
    n = rows_f32.shape[0]
    nope = rows_f32[:, :512].view(n, 16, 32)
    amax = nope.abs().amax(dim=-1).clamp_min(1e-6)
    scales = (amax / 127.0).to(torch.float16)
    codes = torch.round(nope / scales.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    rope = rows_f32[:, 512:].to(torch.float16)
    raw = torch.empty((n, 672), dtype=torch.uint8, device=rows_f32.device)
    raw[:, :512] = codes.view(n, 512).view(torch.uint8)
    raw[:, 512:544] = scales.view(torch.uint8)
    raw[:, 544:672] = rope.view(torch.uint8)
    deq = torch.cat([(codes.float() * scales.float().unsqueeze(-1)).view(n, 512), rope.float()], dim=-1)
    return raw.view(torch.uint16), deq


def call_plugin(fn, q, kv_u16, keys, lo, nk, sink, out, ldk, ring, rows, cap, first, window, scale, stream):
    rc = fn(
        ctypes.c_void_p(q.data_ptr()),
        ctypes.c_void_p(kv_u16.data_ptr()),
        ctypes.c_void_p(keys.data_ptr() if keys is not None else 0),
        ctypes.c_void_p(lo.data_ptr() if lo is not None else 0),
        ctypes.c_void_p(nk.data_ptr() if nk is not None else 0),
        ctypes.c_void_p(sink.data_ptr() if sink is not None else 0),
        ctypes.c_void_p(out.data_ptr()),
        q.shape[0], q.shape[1], ldk, ring, rows, cap, first, window,
        ctypes.c_float(scale), ctypes.c_void_p(stream.cuda_stream),
    )
    assert rc == 0, f"hy4_flashmla_q8_v1 failed with rc={rc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, default=Path(__file__).resolve().parent / "libhy4_flashmla.so")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    lib = ctypes.CDLL(str(args.lib))
    fn = lib.hy4_flashmla_q8_v1
    fn.restype = ctypes.c_int

    torch.manual_seed(42)
    stream = torch.cuda.current_stream()
    rows = 4096
    kv_f = torch.randn((rows, 576), dtype=torch.float32, device="cuda") * 0.25
    kv_u16, kv_deq = quantize_q8_672(kv_f)
    scale = 1.0 / math.sqrt(576.0)

    cases = [
        # (name, T, H, cap, with_keys, ring, window, with_sink)
        ("prefill_h64_idx", 64, 64, 2052, True, 0, 0, True),
        ("prefill_h32_idx", 64, 32, 2052, True, 0, 0, True),
        ("prefill_h16_idx", 64, 16, 2052, True, 0, 0, True),
        ("prefill_h32_ring", 64, 32, 2052, True, 2048, 0, True),
        ("prefill_h32_swa", 64, 32, 512, False, 512, 512, True),
        ("decode_h32_tiny", 1, 32, 16, True, 0, 0, False),
        ("verify_h32_idx", 4, 32, 2052, True, 0, 0, True),
        ("verify_h16_idx", 4, 16, 2052, True, 0, 0, True),
        ("decode_h32_idx", 1, 32, 2052, True, 0, 0, True),
        ("decode_h16_idx", 1, 16, 2052, True, 0, 0, False),
        ("draft_h64_idx", 1, 64, 2052, True, 0, 0, True),
        ("verify_h32_swa", 4, 32, 512, False, 512, 512, True),
        ("verify_h16_swa", 4, 16, 512, False, 512, 512, True),
        ("decode_h16_swa", 1, 16, 512, False, 512, 512, False),
        ("draft_h64_swa", 1, 64, 512, False, 512, 512, True),
    ]

    for name, T, H, cap, with_keys, ring, window, with_sink in cases:
        q = torch.randn((T, H, 576), dtype=torch.float32, device="cuda") * 0.25
        out = torch.empty((T, H, 512), dtype=torch.float32, device="cuda")
        sink = torch.linspace(-2.0, 2.0, H, dtype=torch.float32, device="cuda") if with_sink else None
        first = 1000
        if with_keys:
            keys = torch.randint(0, rows, (T, cap), dtype=torch.int32, device="cuda")
            nk = torch.full((T,), cap, dtype=torch.int32, device="cuda")
            nk[0] = max(1, cap - 7)
            lo = None
        else:
            keys = None
            lo = torch.tensor([max(0, first + i + 1 - window) for i in range(T)], dtype=torch.int32, device="cuda")
            nk = torch.tensor([min(window, first + i + 1) for i in range(T)], dtype=torch.int32, device="cuda")

        call_plugin(fn, q, kv_u16, keys, lo, nk, sink, out, cap if with_keys else 0,
                    ring, rows, cap, first, window, scale, stream)
        torch.cuda.synchronize()

        # Verify against exact FP32 reference on first min(T, 4) tokens
        max_abs = 0.0
        for ti in range(min(T, 4)):
            cnt = int(nk[ti])
            if with_keys:
                idx = keys[ti, :cnt].long()
            else:
                idx = torch.arange(int(lo[ti]), int(lo[ti]) + cnt, device="cuda", dtype=torch.long)
            if ring > 0:
                idx = idx % ring
            k_sel = kv_deq[idx]
            logits = (q[ti].to(torch.float16).float() @ k_sel.T) * scale
            lse = logits.logsumexp(-1)
            p = logits.softmax(-1)
            if sink is not None:
                p = p * torch.sigmoid(lse - sink).unsqueeze(-1)
            ref = p @ k_sel[:, :512]
            err = (out[ti] - ref).abs().max().item()
            max_abs = max(max_abs, err)
        assert max_abs < 2e-3, f"{name}: max_abs={max_abs}"

        us_str = ""
        if args.bench:
            for _ in range(15):
                call_plugin(fn, q, kv_u16, keys, lo, nk, sink, out, cap if with_keys else 0,
                            ring, rows, cap, first, window, scale, stream)
            torch.cuda.synchronize()
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            iters = 80 if T >= 64 else 200
            s_ev.record()
            for _ in range(iters):
                call_plugin(fn, q, kv_u16, keys, lo, nk, sink, out, cap if with_keys else 0,
                            ring, rows, cap, first, window, scale, stream)
            e_ev.record()
            torch.cuda.synchronize()
            us_str = f"  {s_ev.elapsed_time(e_ev) * 1000.0 / iters:7.1f} us"
        print(f"PASS {name:18s} T={T:2d} H={H:2d} cap={cap:4d} max_abs={max_abs:.6f}{us_str}")


if __name__ == "__main__":
    main()
