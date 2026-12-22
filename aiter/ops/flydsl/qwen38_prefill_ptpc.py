# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next FP8 per-token GEMM (gemm_a8w8_bpreshuffle) at prefill sizes on
gfx1250.

``AITER_QWEN38_PREFILL_PTPC_TILES`` (off by default, read at call time): for M > 256,
take the WMMA ptpc kernel from ``configs/qwen38_prefill_ptpc_tiles.csv`` instead of the
tuned bpreshuffle table, for the projection shapes it lists. The table's rows use
cluster multicast (cluster_m x cluster_n), which the tuned rows never do, and a
256x256x256 tile with two buffers; same kernel, same K order, bit-equal output.

Lookup: the row of the smallest listed M >= M (the largest listed M beyond it); an empty
kernelName keeps the tuned lookup.
"""

import bisect
import csv
import functools
import os

_TRUTHY = ("1", "true", "True", "yes", "YES")

PREFILL_MIN_M = 257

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


def _fit_clusters(name: str, m: int, n: int, k: int) -> str | None:
    """``name`` with cluster_m halved until it divides the M tile count, or None when
    the tile does not fit (m, n, k). The launcher pads the M grid up to a multiple of
    cluster_m and the padded blocks would join the multicast with no rows of their own;
    the N grid is not padded at all, so cluster_n must divide it exactly."""
    from .bpreshuffle_gemm_gfx1250 import parse_wmma_kernel_name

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
