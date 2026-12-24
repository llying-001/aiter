# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 FP8 per-token GEMM whose LDS loads run ahead of the WMMAs (``..._la<D>``).

For the few rows of a decode step the plain kernel spends its time on one LDS load ->
wait -> WMMA round trip after the other. The ``_la<D>`` tiles issue the loads D K steps
ahead and keep up to 8 k-tiles in flight. They add the products in the same order, so
the output must be that of any split_k 1 tile bit for bit: partial last M tiles, a padded
output row stride, f16 output and a CUDA graph replay included.
"""

import pytest
import torch

from aiter.ops.flydsl.bpreshuffle_gemm_gfx1250 import (
    parse_wmma_kernel_name,
    run_gemm_a8w8_bpreshuffle_gfx1250,
)

FP8 = torch.float8_e4m3fn
PREFIX = "flydsl_bpreshuffle_wmma_"
# A plain split_k 1 kernel that takes every shape here (N % 128 == 0, K % 256 == 0).
REFERENCE = f"{PREFIX}t128x128x256_mw1_nw4_nb3_sk1_cm1_cn1"
GUARD_ROWS = 64

# tile, loads ahead, N, K: what the Qwen3.8-Flash-Next projections of 17 to 128 rows run,
# and an 8-wave tile
TILES = [
    ("t16x32x512_mw1_nw2_nb5", 3, 640, 2560),
    ("t16x32x1024_mw1_nw2_nb6", 3, 2560, 6144),
    ("t32x32x1024_mw2_nw2_nb4", 3, 2560, 6144),
    ("t32x64x512_mw2_nw2_nb5", 2, 2560, 6144),
    ("t32x64x256_mw2_nw2_nb6", 2, 13312, 2560),
    ("t32x64x256_mw2_nw2_nb6", 2, 16512, 2560),
    ("t64x128x512_mw2_nw4_nb3", 2, 13312, 2560),
    ("t64x128x512_mw2_nw4_nb3", 2, 16512, 2560),
]
ROWS = [1, 5, 16, 17, 20, 33, 48, 52, 64, 65, 100, 128, 129, 1000]


def _name(tile, ahead=0, split_k=1):
    suffix = f"_la{ahead}" if ahead else ""
    return f"{PREFIX}{tile}_sk{split_k}_cm1_cn1{suffix}"


def _require_gfx1250():
    if not torch.cuda.is_available():
        pytest.skip("requires an AMD GPU")
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx1250":
        pytest.skip("the a8w8 WMMA kernel is gfx1250 only")


def _weight(n, k, seed=0):
    from aiter.ops.shuffle import shuffle_weight

    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn((n, k), device="cuda", generator=g).to(FP8)
    w_scale = torch.rand((n, 1), device="cuda", generator=g) * 1e-2 + 1e-3
    return w, shuffle_weight(w, layout=(16, 16)), w_scale


def _activation(m, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn((m, k), device="cuda", generator=g) * 2).to(FP8)
    return x, torch.rand((m, 1), device="cuda", generator=g) * 1e-2 + 1e-3


def _gemm(name, x, wq, x_scale, w_scale, dtype=torch.bfloat16):
    """The output, after a check that the rows behind it are not written."""
    m, n = x.shape[0], wq.shape[0]
    big = torch.full((m + GUARD_ROWS, n), float("nan"), dtype=dtype, device="cuda")
    run_gemm_a8w8_bpreshuffle_gfx1250(x, wq, x_scale, w_scale, big[:m], name)
    assert big[m:].isnan().all(), f"{name} writes behind its {m} rows"
    return big[:m]


def _same(a, b):
    return a.dtype == b.dtype and torch.equal(a.view(torch.int16), b.view(torch.int16))


def _rel_err(out, x, w, x_scale, w_scale):
    ref = (x.double() * x_scale.double()) @ (w.double() * w_scale.double()).t()
    return ((out.double() - ref).norm() / ref.norm()).item()


def test_kernel_name():
    """``_la<D>`` is optional: the old names parse as before, without loads ahead."""
    old = parse_wmma_kernel_name(_name("t32x64x512_mw2_nw2_nb3", split_k=4))
    assert old["loads_ahead"] == 0 and old["split_k"] == 4
    new = parse_wmma_kernel_name(_name("t32x64x512_mw2_nw2_nb3", 2))
    assert new == {**old, "split_k": 1, "loads_ahead": 2}
    for suffix in ("_la", "_la0", "_la10", "_la2_x"):
        assert parse_wmma_kernel_name(_name("t32x64x512_mw2_nw2_nb3") + suffix) is None


@pytest.mark.parametrize("tile,ahead,n,k", TILES)
def test_matches_plain_kernel(tile, ahead, n, k):
    _require_gfx1250()
    w, wq, w_scale = _weight(n, k)
    for m in ROWS:
        x, x_scale = _activation(m, k, seed=m)
        out = _gemm(_name(tile, ahead), x, wq, x_scale, w_scale)
        assert _same(out, _gemm(REFERENCE, x, wq, x_scale, w_scale)), f"M={m}"
        assert _rel_err(out, x, w, x_scale, w_scale) < 5e-3, f"M={m}"


@pytest.mark.parametrize("tile,ahead,n,k", [TILES[3], TILES[7]])
def test_many_rows(tile, ahead, n, k):
    _require_gfx1250()
    _, wq, w_scale = _weight(n, k)
    for m in (4096, 16383, 16384):
        x, x_scale = _activation(m, k, seed=m)
        out = _gemm(_name(tile, ahead), x, wq, x_scale, w_scale)
        assert _same(out, _gemm(REFERENCE, x, wq, x_scale, w_scale)), f"M={m}"


def test_split_k():
    """loads_ahead and split_k together: each chunk has its own k-tiles."""
    _require_gfx1250()
    _, wq, w_scale = _weight(2560, 6144)
    x, x_scale = _activation(52, 6144, seed=1)
    plain = _gemm(_name("t32x64x512_mw2_nw2_nb3", split_k=4), x, wq, x_scale, w_scale)
    out = _gemm(_name("t32x64x512_mw2_nw2_nb3", 2, split_k=4), x, wq, x_scale, w_scale)
    assert _same(out, plain)


def test_f16_and_padded_out_rows():
    """f16 output, and Out as a column window of a wider buffer whose rest stays."""
    _require_gfx1250()
    tile, ahead, n, k = TILES[2]
    _, wq, w_scale = _weight(n, k)
    x, x_scale = _activation(52, k, seed=2)
    args = (x, wq, x_scale, w_scale)
    f16 = _gemm(_name(tile, ahead), *args, dtype=torch.float16)
    assert _same(f16, _gemm(REFERENCE, *args, dtype=torch.float16))
    big = torch.full((52, n + 192), 7.0, dtype=torch.bfloat16, device="cuda")
    run_gemm_a8w8_bpreshuffle_gfx1250(*args, big[:, 64 : 64 + n], _name(tile, ahead))
    assert _same(big[:, 64 : 64 + n].contiguous(), _gemm(REFERENCE, *args))
    assert (big[:, :64] == 7).all() and (big[:, 64 + n :] == 7).all()


@pytest.mark.parametrize("m", [20, 52])
def test_graph_replay(m):
    """300 replays of a graph that runs every tile, each on another input."""
    _require_gfx1250()
    sites = []
    for tile, ahead, n, k in TILES:
        _, wq, w_scale = _weight(n, k)
        x, x_scale = _activation(m, k, seed=n)
        outs = [torch.zeros((m, n), dtype=torch.bfloat16, device="cuda") for _ in "ab"]
        sites.append((_name(tile, ahead), x, wq, x_scale, w_scale, outs))
    wrong = torch.zeros(len(sites), dtype=torch.int64, device="cuda")

    def step():
        for i, (name, x, wq, x_scale, w_scale, (out, ref)) in enumerate(sites):
            args = (x, wq, x_scale, w_scale)
            out.fill_(float("nan"))
            run_gemm_a8w8_bpreshuffle_gfx1250(*args, out, name)
            run_gemm_a8w8_bpreshuffle_gfx1250(*args, ref, REFERENCE)
            wrong[i] += (out.view(torch.int16) != ref.view(torch.int16)).sum()

    step()  # compiles outside of the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    wrong.zero_()
    sums = set()
    for i in range(300):
        for _, x, _, x_scale, _, _ in sites:
            x_bytes = x.view(torch.uint8)  # roll has no FP8 kernel
            x_bytes.copy_(x_bytes.roll(1, dims=1))
            x_scale.copy_(x_scale.roll(1, dims=0))
        graph.replay()
        if i % 100 == 0:
            sums.add(sites[0][-1][0].float().sum().item())
    assert wrong.tolist() == [0] * len(sites)
    assert len(sums) == 3, "the replays did not see their new input"


@pytest.mark.parametrize(
    "tile,ahead,error,match",
    [
        # wave 0 loads A and wave 1 loads B
        ("t16x16x512_mw1_nw1_nb3", 0, ValueError, "2 to 32 waves"),
        ("t16x16x512_mw1_nw1_nb3", 2, ValueError, "2 to 32 waves"),
        ("t16x32x512_mw2_nw2_nb3", 2, ValueError, "no whole"),
        # K = 2560 has 5 k-tiles of 512
        ("t32x64x512_mw2_nw2_nb6", 2, RuntimeError, "K-tiles"),
        ("t32x64x512_mw2_nw2_nb5", 0, RuntimeError, "num_buffers"),
        ("t64x128x512_mw1_nw2_nb3", 3, ValueError, "LDS loads in flight"),
    ],
)
def test_rejects_what_it_cannot_run(tile, ahead, error, match):
    """An error before the launch, never a wrong output."""
    _require_gfx1250()
    _, wq, w_scale = _weight(640, 2560)
    x, x_scale = _activation(20, 2560, seed=3)
    with pytest.raises(error, match=match):
        _gemm(_name(tile, ahead), x, wq, x_scale, w_scale)
