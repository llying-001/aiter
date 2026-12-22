# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next grouped MoE at prefill sizes (M > 256 rows) on gfx1250.

Switches, all off by default, read at call time by ``grouped_moe_gfx1250``:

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
- ``AITER_QWEN38_PREFILL_REDUCE``: the final gather-reduce as one block per token covering
  its whole row (``kernels/qwen38_prefill_gather_reduce.py``); the generic launch splits a
  2560-wide row into a full block and a quarter-busy one. Bit-equal output.
- ``AITER_QWEN38_PREFILL_A4W4``: MXFP4 activations (the checkpoint's own quant scheme) for
  an A8W4 call (``AITER_FORCE_A8W4``) on base gfx1250, which has the FP4 scaled WMMA; the
  A4W4 tiles come from aiter's tuned grouped table of this model, read directly. Not
  bit-equal: changes precision.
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
# aiter's tuned grouped table of this model. sglang sets AITER_CONFIG_GROUPED_FMOE to a
# file of its own on gfx1250 (rocm_muse_spark/mxfp4_moe.py, imported with the model
# registry), which hides this table from the generic lookup in the server.
_A4W4_TILES_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "configs",
    "model_configs",
    "qwen38_flash_next_gfx1250_tuned_grouped_fmoe.csv",
)


def token_quant_enabled() -> bool:
    return os.environ.get("AITER_QWEN38_PREFILL_TOKEN_QUANT", "0") in _TRUTHY


def tiles_enabled() -> bool:
    return os.environ.get("AITER_QWEN38_PREFILL_TILES", "0") in _TRUTHY


def reduce_enabled() -> bool:
    return os.environ.get("AITER_QWEN38_PREFILL_REDUCE", "0") in _TRUTHY


def a4w4_enabled() -> bool:
    return os.environ.get("AITER_QWEN38_PREFILL_A4W4", "0") in _TRUTHY


def tiles_csv(fp4_activations: bool) -> str:
    """The table ``tiles_row`` reads: aiter's tuned one for an A4W4 call under
    ``AITER_QWEN38_PREFILL_A4W4``, else ``AITER_QWEN38_PREFILL_TILES``'s own."""
    return _A4W4_TILES_CSV if fp4_activations and a4w4_enabled() else _TILES_CSV


@functools.cache
def _tile_rows(path: str):
    if not os.path.exists(path):
        return ()
    with open(path, newline="") as f:
        return tuple(csv.DictReader(f))


@functools.lru_cache(maxsize=256)
def tiles_row(token_count: int, keys: tuple, path: str = _TILES_CSV) -> dict | None:
    """The row of ``path`` with the smallest token >= token_count (else the largest token)
    whose key columns equal ``keys`` ((column, value) pairs), or None."""
    best = largest = None
    for row in _tile_rows(path):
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


_REDUCE_OUT_DTYPES = {torch.bfloat16: "bf16", torch.float16: "f16"}
_REDUCE_W_DTYPES = {torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}


def reduce_supported(grouped_out, topids_to_rows, gather_w, out) -> bool:
    from aiter.ops.flydsl.kernels.moe_gather_reduce import MAX_GATHER_TOPK
    from aiter.ops.flydsl.kernels.qwen38_prefill_gather_reduce import row_block_threads

    model_dim = int(grouped_out.shape[-1])
    return (
        grouped_out.dim() == 3
        and grouped_out.dtype in _REDUCE_OUT_DTYPES
        and gather_w.dtype in _REDUCE_W_DTYPES
        and topids_to_rows.dim() == 2
        and topids_to_rows.dtype == torch.int32
        and tuple(gather_w.shape) == tuple(topids_to_rows.shape)
        and 0 < int(topids_to_rows.shape[1]) <= MAX_GATHER_TOPK
        and tuple(out.shape) == (int(topids_to_rows.shape[0]), model_dim)
        and out.dtype == grouped_out.dtype
        and out.is_contiguous()
        and row_block_threads(model_dim) > 0
    )


def gather_reduce(
    grouped_out: torch.Tensor,  # (E, max_m, model_dim) bf16/f16
    topids_to_rows: torch.Tensor,  # (token_num, topk) int32 flat grouped rows
    gather_w: torch.Tensor,  # (token_num, topk) f32/bf16/f16
    out: torch.Tensor,  # (token_num, model_dim), grouped_out's dtype
) -> torch.Tensor:
    """``out[t] = sum_k w[t,k] * grouped[topids_to_rows[t,k]]``, what
    ``flydsl_moe_gather_reduce`` computes without an addend or EP token cut."""
    from aiter.ops.flydsl.kernels.qwen38_prefill_gather_reduce import (
        build_qwen38_prefill_gather_reduce_module,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import (
        _run_compiled,
        current_stream_arg,
        ptr_arg,
    )

    model_dim = int(grouped_out.shape[-1])
    token_num, topk = (int(v) for v in topids_to_rows.shape)
    assert reduce_supported(grouped_out, topids_to_rows, gather_w, out)
    launch = build_qwen38_prefill_gather_reduce_module(
        model_dim,
        topk,
        _REDUCE_OUT_DTYPES[grouped_out.dtype],
        _REDUCE_W_DTYPES[gather_w.dtype],
    )
    rows_flat = grouped_out.contiguous().view(-1, model_dim)
    route_rows = topids_to_rows.contiguous()
    route_w = gather_w.contiguous()
    _run_compiled(
        launch,
        ptr_arg(rows_flat),
        ptr_arg(route_rows),
        ptr_arg(route_w),
        ptr_arg(out),
        token_num,
        current_stream_arg(),
    )
    return out
