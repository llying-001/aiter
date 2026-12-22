# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next FP8 per-token GEMM (gemm_a8w8_bpreshuffle) at prefill sizes on
gfx1250.

``AITER_QWEN38_PREFILL_PTPC_TILES`` (off by default, read at call time): for M > 256,
take the kernel from ``configs/qwen38_prefill_ptpc_tiles.csv`` instead of the tuned
bpreshuffle table, for the projection shapes it lists. A row names either

- a ``flydsl_bpreshuffle_wmma_`` ptpc kernel, typically with cluster multicast
  (cluster_m x cluster_n), which the tuned rows never use; or
- a ``qwen38_ptpc_compute_`` kernel: aiter's compute-bound 256x256 / 128x256 a8w8 kernel
  (MX scales only) run with unit e8m0 block scales and the ptpc scales applied in its
  epilogue (``kernels/qwen38_ptpc_compute_gfx1250.py``).

Lookup: the row of the smallest listed M >= M (the largest listed M beyond it); an empty
kernelName keeps the tuned lookup.
"""

import bisect
import csv
import functools
import os
import re

import torch

from aiter.utility import dtypes
from aiter.utility.graph_alloc import capture_scoped_cache, persistent_alloc

_TRUTHY = ("1", "true", "True", "yes", "YES")

PREFILL_MIN_M = 257
COMPUTE_LIBTYPE = "qwen38_ptpc_compute"
_COMPUTE_PREFIX = "qwen38_ptpc_compute_"
_COMPUTE_RE = re.compile(
    r"^qwen38_ptpc_compute_t(?P<tile_m>\d+)x(?P<tile_n>\d+)x(?P<tile_k>\d+)_"
    r"mw(?P<m_warp>\d+)_nw(?P<n_warp>\d+)_nb(?P<num_buffers>\d+)_"
    r"cm(?P<cluster_m>\d+)_cn(?P<cluster_n>\d+)$"
)
# The profiles the compute-bound kernel is built for (its launcher asserts them).
_COMPUTE_PROFILES = (
    (256, 256, 128, 2, 2, 4),
    (256, 256, 128, 2, 2, 2),
    (128, 128, 128, 2, 2, 4),
    (128, 256, 128, 2, 2, 4),
    (128, 256, 128, 2, 2, 3),
)
_OUT_IS_F16 = {torch.bfloat16: 0, torch.float16: 1}

_TILES_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "configs",
    "qwen38_prefill_ptpc_tiles.csv",
)


def ptpc_tiles_enabled() -> bool:
    return os.environ.get("AITER_QWEN38_PREFILL_PTPC_TILES", "0") in _TRUTHY


@functools.cache
def _table() -> dict:
    """{(N, K): ([M, ...] ascending, [kernelName, ...])}."""
    rows = {}
    with open(_TILES_CSV, newline="") as f:
        for r in csv.DictReader(f):
            rows.setdefault((int(r["N"]), int(r["K"])), []).append(
                (int(r["M"]), r["kernelName"].strip())
            )
    return {
        nk: ([m for m, _ in sorted(v)], [name for _, name in sorted(v)])
        for nk, v in rows.items()
    }


def parse_compute_name(name: str) -> dict | None:
    m = _COMPUTE_RE.fullmatch(name)
    return {k: int(v) for k, v in m.groupdict().items()} if m else None


def _compute_fits(c: dict, n: int, k: int) -> bool:
    """The compute-bound kernel's own limits: a built profile, K >= 512, and whole
    K-pairs (one K-tile per TDM super for 4 buffers of 256 columns, else two)."""
    prof = (c["tile_m"], c["tile_n"], c["tile_k"], c["m_warp"], c["n_warp"])
    if prof + (c["num_buffers"],) not in _COMPUTE_PROFILES:
        return False
    k_tiles = k // c["tile_k"]
    k_pair = 1 if c["num_buffers"] == 4 and c["tile_n"] == 256 else 2
    return (
        k >= 512
        and n % 128 == 0
        and k % 128 == 0
        and k_tiles % k_pair == 0
        and c["cluster_m"] * c["cluster_n"] <= 16
    )


def _fit_clusters(name: str, m: int, n: int, k: int) -> str | None:
    """``name`` with cluster_m halved until it divides the M tile count, or None when
    the tile does not fit (m, n, k). The launchers pad the M grid up to a multiple of
    cluster_m and the padded blocks would join the multicast with no rows of their own;
    the N grid is not padded at all, so cluster_n must divide it exactly."""
    from .bpreshuffle_gemm_gfx1250 import parse_wmma_kernel_name

    if name.startswith(_COMPUTE_PREFIX):
        c = parse_compute_name(name)
        if c is None or not _compute_fits(c, n, k):
            return None
    else:
        c = parse_wmma_kernel_name(name)
        if c is None or c["split_k"] != 1:
            return None
    tm, tn, tk = c["tile_m"], c["tile_n"], c["tile_k"]
    if n % tn or k % tk or k // tk < c["num_buffers"]:
        return None
    if (n // tn) % c["cluster_n"]:
        return None
    cm = c["cluster_m"]
    m_tiles = (m + tm - 1) // tm
    while cm > 1 and m_tiles % cm:
        cm //= 2
    if cm == c["cluster_m"]:
        return name
    head, _, tail = name.rpartition(f"_cm{c['cluster_m']}_")
    return f"{head}_cm{cm}_{tail}"


@functools.lru_cache(maxsize=4096)
def ptpc_kernel_name(m: int, n: int, k: int) -> str | None:
    """The table's kernelName for this (M, N, K), or None (use the tuned lookup)."""
    if m < PREFILL_MIN_M:
        return None
    entry = _table().get((n, k))
    if entry is None:
        return None
    ms, names = entry
    i = min(bisect.bisect_left(ms, m), len(ms) - 1)
    return _fit_clusters(names[i], m, n, k) if names[i] else None


def ptpc_config(m: int, n: int, k: int) -> dict | None:
    """The row ``_bpreshuffle_config`` returns for this (M, N, K), or None."""
    name = ptpc_kernel_name(m, n, k)
    if name is None:
        return None
    libtype = COMPUTE_LIBTYPE if name.startswith(_COMPUTE_PREFIX) else "flydsl"
    return {"libtype": libtype, "splitK": 0, "kernelName": name}


@functools.cache
def _compute_launcher():
    from .kernels.qwen38_ptpc_compute_gfx1250 import launch_qwen38_ptpc_compute

    return launch_qwen38_ptpc_compute


@capture_scoped_cache
def _unit_e8m0_keyed(device: torch.device, stream_id: int, size: int) -> torch.Tensor:
    with persistent_alloc(device):
        return torch.full((size,), 127, dtype=torch.uint8, device=device)


def _unit_e8m0(device: torch.device, numel: int) -> torch.Tensor:
    """At least ``numel`` e8m0 bytes of 127 (2^0), shared by the A and B block scales of
    every launch: any prefix is a valid all-ones scale. One 1 MiB buffer covers every
    M <= 16384 of K <= 8192, so it is built on the first (eager) call."""
    size = max(1 << 20, 1 << max(numel - 1, 1).bit_length())
    stream = torch.cuda.current_stream(device)
    return _unit_e8m0_keyed(device, stream.cuda_stream, size).view(dtypes.fp8_e8m0)


def run_ptpc_compute(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Out: torch.Tensor,
    kernel_name: str,
) -> torch.Tensor:
    """Out = (XQ @ WQ^T) * x_scale * w_scale^T on the compute-bound kernel.

    XQ (M, K) FP8 E4M3 row-major; WQ (N, K) FP8 E4M3 16x16 ``shuffle_weight``; x_scale
    (M,) / (M, 1) and w_scale (N,) / (N, 1) fp32; Out (M, N) bf16/f16, unit column stride.
    """
    import flydsl.expr as fx

    from .kernels.tensor_shim import _run_compiled, ptr_arg

    c = parse_compute_name(kernel_name)
    if c is None:
        raise ValueError(f"[qwen38 ptpc compute] unrecognised kernelName {kernel_name!r}")
    if XQ.dim() != 2 or WQ.dim() != 2 or XQ.element_size() != 1 or WQ.element_size() != 1:
        raise RuntimeError("[qwen38 ptpc compute] A/B must be 2-D 1-byte fp8")
    M, K = XQ.shape
    N = WQ.shape[0]
    tm, tn, tk = c["tile_m"], c["tile_n"], c["tile_k"]
    cm, cn, nb = c["cluster_m"], c["cluster_n"], c["num_buffers"]
    if (
        K != WQ.shape[1]
        or not _compute_fits(c, N, K)
        or N % (tn * cn)
        or K % tk
        or K // tk < nb
        or ((M + tm - 1) // tm) % cm
        or XQ.stride(1) != 1
        or Out.stride(1) != 1
        or tuple(Out.shape) != (M, N)
        or Out.dtype not in _OUT_IS_F16
    ):
        raise RuntimeError(
            f"[qwen38 ptpc compute] {kernel_name} does not fit M={M} N={N} K={K} "
            f"(XQ strides {tuple(XQ.stride())}, Out {tuple(Out.shape)} {Out.dtype} "
            f"strides {tuple(Out.stride())})"
        )
    sa = x_scale.reshape(-1)
    sb = w_scale.reshape(-1)
    if sa.numel() != M or sb.numel() != N:
        raise RuntimeError(
            f"[qwen38 ptpc compute] x_scale / w_scale need {M} / {N} elements, got "
            f"{tuple(x_scale.shape)} / {tuple(w_scale.shape)}"
        )
    sa = sa.to(torch.float32).contiguous()
    sb = sb.to(torch.float32).contiguous()
    k_blocks = K // 128
    unit = _unit_e8m0(XQ.device, max(k_blocks * M, (N // 128) * k_blocks))
    a_scale = unit[: k_blocks * M]  # (K/128, M): the M-contiguous A scale layout
    b_scale = unit[: (N // 128) * k_blocks]  # (N/128, K/128)
    k_tiles = K // tk
    specialization = (
        tm,
        tn,
        tk,
        c["m_warp"],
        c["n_warp"],
        _OUT_IS_F16[Out.dtype],
        nb,
        cm * cn > 1,  # use_cluster
        cn,
        True,  # is_mxscale (unit scales)
        128,  # block_size
        1,  # split_k
        False,  # a_preshuffle
        1,  # persistent_n_tiles
        False,  # fused_splitk
        False,  # a_scale_preshuffled
        0 if k_tiles <= 16 else (1 if k_tiles <= 64 else 2),  # k_tiles_class
        False,  # b_scale_32x32
        False,  # batched
    )
    stream = fx.Stream(torch.cuda.current_stream(device=XQ.device))
    _run_compiled(
        _compute_launcher(),
        ptr_arg(Out),
        ptr_arg(XQ),
        ptr_arg(WQ),
        ptr_arg(a_scale),
        ptr_arg(b_scale),
        M,
        stream,
        N,
        K,
        M,  # stride_ascale_k
        XQ.stride(0),
        Out.stride(0),
        ptr_arg(Out),  # arg_out (fused epilogues only)
        cm,
        ptr_arg(sa),
        ptr_arg(sb),
        *specialization,
        1,  # batch
        False,  # fuse_quant_out
        specialization_key=specialization,
    )
    return Out
