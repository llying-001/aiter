# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 FP8 per-token GEMM on the compute-bound kernel.

Above 256 rows, gemm_a8w8_bpreshuffle runs the Qwen3.8-Flash-Next projections on
the compute-bound 256x256 / 128x256 / 128x128 kernel in its ptpc mode
(``flydsl_bpreshuffle_compute_wmma_*`` rows of
configs/model_configs/qwen38_flash_next_gfx1250_a8w8_bpreshuffle_largem.csv). Its
output must be that of a split_k 1 ptpc kernel bit for bit: every profile,
partial M tiles, a cluster_m the runner fits to M, a padded output row stride,
f16 output, and a CUDA graph replay.
"""

import pytest
import torch

import aiter
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops import gemm_op_a8w8
from aiter.ops.flydsl import bpreshuffle_gemm_gfx1250
from aiter.ops.flydsl.bpreshuffle_gemm_gfx1250 import (
    run_gemm_a8w8_bpreshuffle_gfx1250,
)
from aiter.ops.shuffle import shuffle_weight
from aiter.utility.graph_alloc import ROUTES_INSIDE_CAPTURE

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires an AMD GPU"
)

FP8 = torch.float8_e4m3fn
# A split_k 1 ptpc kernel that takes every shape here (N % 128 == 0, K % 256 == 0).
REFERENCE = "flydsl_bpreshuffle_wmma_t128x128x256_mw1_nw4_nb3_sk1_cm1_cn1"
PREFIX = "flydsl_bpreshuffle_compute_wmma_"


def _compute(tile, nb, cm, cn):
    return f"{PREFIX}t{tile}_mw2_nw2_nb{nb}_sk1_cm{cm}_cn{cn}"


def _require_gfx1250():
    if get_gfx_runtime() != "gfx1250":
        pytest.skip("the compute-bound a8w8 kernel is gfx1250 only")


def _operands(m, n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn((m, k), device="cuda", generator=g) * 2).to(FP8)
    w = torch.randn((n, k), device="cuda", generator=g).to(FP8)
    x_scale = torch.rand((m, 1), device="cuda", generator=g) * 1e-2 + 1e-3
    w_scale = torch.rand((n, 1), device="cuda", generator=g) * 1e-2 + 1e-3
    return x, shuffle_weight(w, layout=(16, 16)), x_scale, w_scale


def _gemm(name, x, wq, x_scale, w_scale, out=None, dtype=torch.bfloat16):
    if out is None:
        shape = (x.shape[0], wq.shape[0])
        out = torch.full(shape, float("nan"), dtype=dtype, device="cuda")
    return run_gemm_a8w8_bpreshuffle_gfx1250(x, wq, x_scale, w_scale, out, name)


def _same(a, b):
    return a.dtype == b.dtype and torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize(
    "tile,nb,cm,cn,m,n,k",
    [
        ("256x256x128", 4, 4, 4, 2048, 16384, 2560),
        # 9 rows in the last M tile
        ("256x256x128", 4, 4, 4, 777, 13312, 2560),
        ("256x256x128", 2, 1, 2, 1000, 2560, 6144),
        ("128x128x128", 4, 2, 4, 1000, 2560, 6144),
        # 6 M tiles: cluster_m 4 is fitted to 2
        ("128x128x128", 4, 4, 3, 768, 16512, 2560),
        ("128x128x128", 4, 1, 1, 300, 16512, 2560),
        ("128x256x128", 4, 2, 2, 512, 16384, 2560),
        # 3 M tiles: cluster_m 4 is fitted to 1
        ("128x256x128", 3, 4, 4, 300, 13312, 2560),
        # one row in the last M tile
        ("128x256x128", 3, 1, 1, 257, 2560, 6144),
    ],
)
def test_matches_ptpc_kernel(tile, nb, cm, cn, m, n, k):
    _require_gfx1250()
    args = _operands(m, n, k, seed=m + n)
    ref = _gemm(REFERENCE, *args)
    out = _gemm(_compute(tile, nb, cm, cn), *args)
    assert _same(out, ref)


def test_f16_out():
    _require_gfx1250()
    args = _operands(257, 2560, 6144, seed=7)
    ref = _gemm(REFERENCE, *args, dtype=torch.float16)
    out = _gemm(_compute("128x256x128", 3, 1, 1), *args, dtype=torch.float16)
    assert _same(out, ref)


def test_padded_out_rows():
    """Out is a column window of a wider buffer; the rest of each row is untouched."""
    _require_gfx1250()
    m, n, k = 1000, 2560, 6144
    args = _operands(m, n, k, seed=8)
    ref = _gemm(REFERENCE, *args)
    big = torch.full((m, n + 192), 7.0, dtype=torch.bfloat16, device="cuda")
    out = big[:, 64 : 64 + n]
    _gemm(_compute("128x128x128", 4, 2, 4), *args, out=out)
    assert _same(out, ref)
    assert (big[:, :64] == 7).all() and (big[:, 64 + n :] == 7).all()


def test_rejects_unaligned_rows():
    _require_gfx1250()
    m, n, k = 512, 2560, 6144
    x, wq, xs, ws = _operands(m, n, k, seed=9)
    big = torch.empty((m, n + 8), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        _gemm(_compute("128x128x128", 4, 2, 4), x, wq, xs, ws, out=big[:, 4 : 4 + n])


@pytest.mark.parametrize(
    "m,n,k,hit",
    [
        (300, 13312, 2560, True),
        (2048, 16384, 2560, True),
        (1100, 2560, 6144, True),
        # The tuned rows keep 2560x6144 up to 896 rows and 16384x2560 up to 1024.
        # Up to 1024 rows the packed in_proj is 16512 wide, which only 128-wide
        # tiles divide, and those lose to its tuned rows.
        (896, 2560, 6144, False),
        (1024, 16384, 2560, False),
        (1000, 16512, 2560, False),
        # Decode-size batches and shapes without rows keep the tuned table.
        (256, 13312, 2560, False),
        (1024, 4096, 2560, False),
    ],
)
def test_dispatch(m, n, k, hit):
    _require_gfx1250()
    if hit and get_cu_num() != 256:
        pytest.skip("the rows are tuned for 256 CUs")
    x, wq, xs, ws = _operands(m, n, k, seed=10)
    config = gemm_op_a8w8._bpreshuffle_config(x, wq)
    name = "" if config is None else config["kernelName"]
    assert name.startswith(PREFIX) is hit, name
    if hit:
        out = aiter.gemm_a8w8_bpreshuffle(x, wq, xs, ws, None, torch.bfloat16)
        assert _same(out, _gemm(REFERENCE, x, wq, xs, ws))


def test_dispatch_needs_aligned_rows():
    """An A whose rows are not 16-byte aligned keeps the tuned row."""
    _require_gfx1250()
    m, n, k = 300, 13312, 2560
    x, wq, _, _ = _operands(m, n, k, seed=11)
    wide = torch.empty((m, k + 16), dtype=FP8, device="cuda")
    wide[:, 8 : 8 + k] = x
    config = gemm_op_a8w8._bpreshuffle_config(wide[:, 8 : 8 + k], wq)
    assert config is None or not config["kernelName"].startswith(PREFIX)


@pytest.mark.parametrize(
    "scale_buffer_in_capture",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not ROUTES_INSIDE_CAPTURE,
                reason="needs torch >= 2.10 to allocate in a capture",
            ),
        ),
    ],
)
def test_cuda_graph_replay(scale_buffer_in_capture):
    """A captured GEMM follows new activations on replay, whether its unit scale
    buffer was built before the capture or inside it."""
    _require_gfx1250()
    m, n, k = 1000, 2560, 6144
    name = _compute("128x128x128", 4, 2, 4)
    x, wq, xs, ws = _operands(m, n, k, seed=12)
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _gemm(name, x, wq, xs, ws, out=out)
        if scale_buffer_in_capture:
            bpreshuffle_gemm_gfx1250._unit_e8m0_keyed.cache_clear()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _gemm(name, x, wq, xs, ws, out=out)
    torch.cuda.current_stream().wait_stream(stream)

    for seed in (13, 14):
        nx, _, nxs, _ = _operands(m, n, k, seed=seed)
        x.copy_(nx)
        xs.copy_(nxs)
        out.fill_(float("nan"))
        graph.replay()
        assert _same(out, _gemm(REFERENCE, x, wq, xs, ws))
    # Eager calls after the capture do not use the capture's buffer.
    assert _same(_gemm(name, x, wq, xs, ws), _gemm(REFERENCE, x, wq, xs, ws))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
