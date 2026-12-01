from importlib import import_module

import torch


def is_sm89(tensor):
    return (
        tensor.is_cuda and torch.version.hip is None
        and torch.cuda.get_device_capability(tensor.device) == (8, 9)
    )


def backend(tensor):
    if is_sm89(tensor):
        return import_module("flash_mla.sm89")
    try:
        return import_module("flash_mla.cuda")
    except ModuleNotFoundError as exc:
        if exc.name != "flash_mla.cuda":
            raise
        raise RuntimeError("This build contains only the SM89 backend. Build with "
                           "FLASH_MLA_SM89_ONLY=0 for Hopper or Blackwell.") from exc


def fused_backend(tensor):
    if is_sm89(tensor):
        raise RuntimeError("The fused norm/RoPE/attention/cast and weight permutations require "
                           "SM100/103. On SM89 use flash_mla_sparse_fwd or flash_mla_with_kvcache.")
    return backend(tensor)
