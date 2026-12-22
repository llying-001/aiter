# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next grouped MoE at prefill sizes (M > 256 rows) on gfx1250.

Two switches, both off by default, read at call time by ``grouped_moe_gfx1250``:

- ``AITER_QWEN38_PREFILL_TOKEN_QUANT``: aiter's compact quant pair for the A1 rows:
  quantize every token's row once, store the payload to all of its routed rows and one
  row-major e8m0 row per token, then rebuild the interleaved scale tiles from the
  row -> token map. With 10 routed experts plus the shared one (topk 11) the generic
  dispatch keeps the per-route kernel (its token paths stop at topk 8), which reads each
  hidden row 11 times and scatters every e8m0 dword to its own cache line. Same quant
  math (``_emit_quant_block_loop``): payload and scales of every routed row are
  bit-equal.
- ``AITER_QWEN38_PREFILL_TILES``: expert-GEMM tiles for M > 256 from
  ``configs/qwen38_prefill_grouped_tiles.csv`` (aiter's grouped table has no FP8-activation
  rows for this shape, so prefill otherwise runs the built-in 64x256x128 tile).
"""

import csv
import functools
import os

import torch

_TRUTHY = ("1", "true", "True", "yes", "YES")

PREFILL_MIN_M = 257
# Below ~350 tokens the per-route kernel is still a little faster than the compact pair.
TOKEN_QUANT_MIN_M = 512

_TILES_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "configs",
    "qwen38_prefill_grouped_tiles.csv",
)


def token_quant_enabled() -> bool:
    return os.environ.get("AITER_QWEN38_PREFILL_TOKEN_QUANT", "0") in _TRUTHY


def tiles_enabled() -> bool:
    return os.environ.get("AITER_QWEN38_PREFILL_TILES", "0") in _TRUTHY


@functools.cache
def _tile_rows():
    if not os.path.exists(_TILES_CSV):
        return ()
    with open(_TILES_CSV, newline="") as f:
        return tuple(csv.DictReader(f))


@functools.lru_cache(maxsize=256)
def tiles_row(token_count: int, keys: tuple) -> dict | None:
    """The table row with the smallest token >= token_count (else the largest token)
    whose key columns equal ``keys`` ((column, value) pairs), or None."""
    best = largest = None
    for row in _tile_rows():
        if any(row.get(k, "").strip() != v for k, v in keys):
            continue
        token = int(row["token"])
        if token >= token_count and (best is None or token < int(best["token"])):
            best = row
        if largest is None or token > int(largest["token"]):
            largest = row
    row = best if best is not None else largest
    return dict(row) if row is not None else None


def token_quant_supported(model_dim: int, wmma_rep: int, quant_mode: str) -> bool:
    from aiter.ops.flydsl.kernels.moe_fused_route_quant_scatter import (
        fused_quant_preshuffle_supported,
    )

    return fused_quant_preshuffle_supported(model_dim, wmma_rep, quant_mode)


def token_quant(
    hidden_states: torch.Tensor,  # (token_num, feat_dim) bf16
    topids_to_rows: torch.Tensor,  # (token_num * topk,) int32 contiguous grouped rows
    *,
    token_num: int,
    topk: int,
    contiguous_m: int,
    wmma_rep: int,
    quant_mode: str,
    tile_k: int,
):
    """MX-quantize every token once into its ``topk`` grouped rows.

    Returns ``(payload (1, contiguous_m, Pb) uint8, scale (1, contiguous_m // wmma_rep,
    Ws * wmma_rep) uint8)`` in the layout gemm1 reads. The two launches are the ones
    ``_grouped_a8w4_tdm_moe`` makes on its compact-scale path for topk <= 8
    (``flydsl_moe_fused_quant_preshuffle`` with ``row_to_token``, then
    ``flydsl_moe_scatter_preshuffle_scale``); only topk differs. Rows no route points at
    get zero scales and an unwritten payload.
    """
    from aiter.ops.flydsl.grouped_moe_gfx1250 import flydsl_moe_scatter_preshuffle_scale
    from aiter.ops.flydsl.kernels.kernels_common import get_warp_size
    from aiter.ops.flydsl.kernels.moe_fused_route_quant_scatter import (
        token_multidest_tdm_chunks,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import (
        _run_compiled,
        current_stream_arg,
        ptr_arg,
    )
    from aiter.ops.flydsl.moe_kernels import (
        _get_compiled_token_multidest_compact_quant,
    )

    feat_dim = int(hidden_states.shape[-1])
    pb = feat_dim if quant_mode == "fp8" else feat_dim // 2
    device = hidden_states.device
    payload = torch.empty((1, contiguous_m, pb), dtype=torch.uint8, device=device)
    token_scale = torch.empty(
        (int(token_num), feat_dim // 32), dtype=torch.uint8, device=device
    )
    # -1 marks the tile padding no route points at.
    row_to_token = torch.full(
        (int(contiguous_m),), -1, dtype=torch.int32, device=device
    )
    launch = _get_compiled_token_multidest_compact_quant(
        feat_dim=feat_dim,
        wmma_rep=int(wmma_rep),
        topk=int(topk),
        quant_mode=quant_mode,
        tdm_hidden_chunks=token_multidest_tdm_chunks(
            feat_dim, int(wmma_rep), quant_mode, 1
        ),
    )
    warps_per_block = 256 // get_warp_size()
    _run_compiled(
        launch,
        ptr_arg(hidden_states.contiguous().view(-1)),
        ptr_arg(payload.view(-1)),
        ptr_arg(token_scale.view(-1)),
        ptr_arg(topids_to_rows.to(dtype=torch.int32).reshape(-1)),
        ptr_arg(row_to_token),
        int(token_num),
        (int(token_num) + warps_per_block - 1) // warps_per_block,
        current_stream_arg(),
    )
    scale = flydsl_moe_scatter_preshuffle_scale(
        token_scale,
        row_to_token,
        1,
        int(contiguous_m),
        wmma_rep=int(wmma_rep),
        scale_k_per_tile=int(tile_k) // 32,
    )
    return payload, scale
