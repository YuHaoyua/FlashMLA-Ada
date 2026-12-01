"""Packed MHA on Ada with an optional asymmetric FlashAttention kernel."""

import torch
import torch.nn.functional as F

try:
    from . import _sm89_mha as _native
except ImportError:
    _native = None


def _aligned(t):
    if t.data_ptr() % 16 or t.stride(-1) != 1 or any(s % 8 for s in t.stride()[:-1]):
        return t.clone(memory_format=torch.contiguous_format)
    return t


class _AsymmetricAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q, max_k, causal, scale):
        out, lse = _native.forward(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale)
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k)
        ctx.params = (max_q, max_k, causal, scale)
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, grad_out, _grad_lse):
        if torch.are_deterministic_algorithms_enabled():
            # The caller can enable determinism after the forward pass.
            q, k, v, _, _, cu_q, cu_k = ctx.saved_tensors
            max_q, max_k, causal, scale = ctx.params
            v = F.pad(v, (0, 64))
            out, lse, rng, unused, _ = torch.ops.aten._flash_attention_forward(
                q, k, v, cu_q, cu_k, max_q, max_k, 0., causal, False, scale=scale)
            dq, dk, dv = torch.ops.aten._flash_attention_backward(
                F.pad(grad_out, (0, 64)), q, k, v, out, lse, cu_q, cu_k, max_q, max_k,
                0., causal, rng, unused, scale=scale)
            dv = dv[..., :128]
        else:
            dq, dk, dv = _native.backward(grad_out, *ctx.saved_tensors, *ctx.params)
        return dq, dk, dv, None, None, None, None, None, None


class _VarlenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q, max_k, causal, scale):
        if q.size(0) and k.size(0):
            out, lse, rng, unused, _ = torch.ops.aten._flash_attention_forward(
                q, k, v, cu_q, cu_k, max_q, max_k, 0., causal, False, scale=scale
            )
            ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k, rng, unused)
        else:
            out = torch.zeros_like(q)
            lse = torch.full((q.size(1), q.size(0)), float("inf"), dtype=torch.float32, device=q.device)
            ctx.save_for_backward(q, k, v)
        ctx.params = (max_q, max_k, causal, scale)
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, grad_out, _grad_lse):
        if len(ctx.saved_tensors) == 3:
            dq, dk, dv = (torch.zeros_like(t) for t in ctx.saved_tensors)
        else:
            q, k, v, out, lse, cu_q, cu_k, rng, unused = ctx.saved_tensors
            max_q, max_k, causal, scale = ctx.params
            dq, dk, dv = torch.ops.aten._flash_attention_backward(
                _aligned(grad_out).contiguous(), q, k, v, out, lse, cu_q, cu_k, max_q, max_k,
                0., causal, rng, unused, scale=scale
            )
        return dq, dk, dv, None, None, None, None, None, None


def varlen_attention(q, k, v, cu_q, cu_k, max_q, max_k, causal, scale, is_varlen):
    if any(t.device != q.device for t in (k, v, cu_q, cu_k)):
        raise ValueError("All MHA inputs must be on the same CUDA device")
    if (q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or k.shape[:2] != v.shape[:2]
            or q.size(-1) != k.size(-1) or k.size(1) == 0 or q.size(1) % k.size(1)):
        raise ValueError("Expected packed Q/K/V and a whole number of query heads per KV head")
    if (q.size(-1), v.size(-1)) not in ((128, 128), (192, 128)):
        raise ValueError("SM89 dense MHA supports (QK, V) head dimensions (128, 128) and (192, 128)")
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("MHA requires matching BF16 or FP16 Q/K/V")
    if (cu_q.ndim != 1 or cu_k.shape != cu_q.shape or cu_q.numel() < 2
            or cu_q.dtype != torch.int32 or cu_k.dtype != torch.int32):
        raise ValueError("Expected int32 cumulative lengths of shape [batch_size + 1]")
    if q.size(1) > 65535:
        # CUDA grid.y and grid.z each support up to 65,535 blocks. Split at KV
        # group boundaries, sharing a KV head when its own group exceeds the limit.
        group = q.size(1) // k.size(1)
        outputs, stats = [], []
        start = 0
        while start < q.size(1):
            if group <= 65535:
                stop = min(start + (65535 // group) * group, q.size(1))
            else:
                stop = min(start + 65535, (start // group + 1) * group)
            hs = slice(start // group, (stop + group - 1) // group)
            out, lse = varlen_attention(q[:, start:stop], k[:, hs], v[:, hs], cu_q, cu_k,
                                        max_q, max_k, causal, scale, is_varlen)
            outputs.append(out)
            stats.append(lse)
            start = stop
        return torch.cat(outputs, dim=1), torch.cat(stats, dim=1)
    if not is_varlen:
        batch = cu_q.numel() - 1
        if q.size(0) % batch or k.size(0) % batch:
            raise ValueError("Fixed-length batches must divide both packed sequence dimensions")
        max_q, max_k = q.size(0) // batch, k.size(0) // batch

    if (_native is not None and q.dtype == torch.bfloat16 and q.size(-1) == 192
            and min(max_q, max_k) >= 128 and q.numel() and k.numel()
            and not torch.are_deterministic_algorithms_enabled()
            and all(t.stride(-1) == 1 and t.data_ptr() % 16 == 0
                    and t.stride(0) % 8 == 0 and t.stride(1) % 8 == 0 for t in (q, k, v))):
        if not is_varlen:
            bounds = torch.arange(batch + 1, device=q.device, dtype=torch.int32)
            cu_q, cu_k = bounds * max_q, bounds * max_k
        if scale is None:
            scale = q.size(-1) ** -0.5
        out, lse = _AsymmetricAttention.apply(q, k, v, cu_q.contiguous(), cu_k.contiguous(),
                                              max_q, max_k, causal, scale)
        return out, lse.T

    # PyTorch also uses vector loads and requires aligned input addresses.
    q, k, v = (_aligned(x) for x in (q, k, v))
    # PyTorch's Ada FlashAttention kernel uses the same head dimension for Q, K and V.
    dv = v.size(-1)
    if dv != q.size(-1):
        v = F.pad(v, (0, q.size(-1) - dv))
    if not is_varlen and max_q and max_k:
        # The fixed-length entry point takes [batch, sequence, heads, dimension].
        # It does not need cumulative length tensors on the device.
        q, k, v = (x.unflatten(0, (batch, length)) for x, length in
                   ((q, max_q), (k, max_k), (v, max_k)))
        out, lse = _VarlenAttention.apply(q, k, v, None, None, max_q, max_k, causal, scale)
        out = out.flatten(0, 1)
        lse = lse.transpose(1, 2).flatten(0, 1)
    else:
        out, lse = _VarlenAttention.apply(q, k, v, cu_q.contiguous(), cu_k.contiguous(),
                                          max_q, max_k, causal, scale)
        lse = lse.T
    if dv != out.size(-1):
        out = out[..., :dv]
    return out, lse
