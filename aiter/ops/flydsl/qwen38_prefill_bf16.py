# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next MoE router gate (bf16, M x 512 x 2560) at prefill sizes on gfx1250.

``AITER_QWEN38_PREFILL_BF16`` (off by default): for M > 256, an untuned unscaled bf16 GEMM of
a shape listed in ``configs/qwen38_prefill_bf16.csv`` runs aiter's Gluon ``gemm_a16w16`` with
the config of the row whose [M_min, M_max] holds M, instead of the generic default config.
An M outside every row keeps the default. The listed configs have no split-K, so every output
is the same fp32 accumulation over K, in K order, as with the default config: bit-equal.
"""

import csv
import functools
import os

import torch

_TRUTHY = ("1", "true", "True", "yes", "YES")

PREFILL_MIN_M = 257
LIBTYPE = "qwen38_prefill_bf16"
_INT_KEYS = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "NUM_BUFFERS", "num_warps", "waves_per_eu")
_BF16 = str(torch.bfloat16)

_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "configs", "qwen38_prefill_bf16.csv"
)


def prefill_bf16_enabled() -> bool:
    return os.environ.get("AITER_QWEN38_PREFILL_BF16", "0") in _TRUTHY


@functools.cache
def _rows() -> tuple:
    with open(_CSV, newline="") as f:
        return tuple(csv.DictReader(f))


def lookup(M: int, N: int, K: int, gfx: str) -> dict | None:
    """The Gluon config of the row holding (gfx, N, K, M), or None."""
    if M < PREFILL_MIN_M:
        return None
    for r in _rows():
        if (
            r["gfx"] == gfx
            and int(r["N"]) == N
            and int(r["K"]) == K
            and int(r["M_min"]) <= M <= int(r["M_max"])
        ):
            cfg = {k: int(r[k]) for k in _INT_KEYS}
            cfg["kernel_type"] = r["kernel_type"]
            return cfg
    return None


def tuned_config(M, N, K, bias, dtype, otype, scaleAB, bpreshuffle, gfx) -> dict | None:
    """The ``get_GEMM_A16W16_config`` entry for this GEMM, or None (keep the default)."""
    if (
        gfx != "gfx1250"
        or bias
        or scaleAB
        or bpreshuffle
        or str(dtype) != _BF16
        or str(otype) != _BF16
    ):
        return None
    cfg = lookup(M, N, K, gfx)
    if cfg is None:
        return None
    from aiter import tuned_gemm

    tuned_gemm.solMap.setdefault(LIBTYPE, gemm)
    name = "_".join(f"{k}{cfg[k]}" for k in _INT_KEYS)
    return {
        "libtype": LIBTYPE,
        "solidx": 0,
        "kernelName": f"{cfg['kernel_type']}_{name}",
        "gluon_config": cfg,
    }


def gemm(
    inp,
    weights,
    solidx,
    bias=None,
    otype=None,
    scale_a=None,
    scale_b=None,
    scale_c=None,
    bpreshuffle=False,
    config=None,
    out=None,
):
    """``tuned_gemm.triton_gemm`` with the row's Gluon config."""
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    assert scale_a is None and scale_b is None and scale_c is None and not bpreshuffle
    return gemm_a16w16(
        inp, weights, bias=bias, dtype=otype, y=out, config=dict(config["gluon_config"])
    )
