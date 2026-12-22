# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decode MoE GEMM2 with the weighted gather-reduce in its epilogue (gfx1250).

Each workgroup runs one (m-tile, n-tile) of the grouped a8w4 GEMM2 through the
shared TDM tile body, then counts each of its tile rows on a per
(token, n-tile) counter. The workgroup that brings a counter to ``topk`` owns
that token's n-slice: it reads the token's ``topk`` GEMM2 rows back and sums
them in route order with the ops of ``moe_gather_reduce`` (bit-identical
output), then returns the counter to zero for the next launch. No workgroup
ever waits on another, so there is no residency precondition.

Cross-workgroup visibility follows ``fused_compress_attn_hca_gfx1250``: the
GEMM output store, the arrival atomic and the readback loads all use SCOPE_DEV
(L2, the device coherence point). Agent-scope fences are avoided: on gfx1250
they write back the whole L2.

Preconditions (checked by the host wrapper): every route owns exactly one
contiguous row (no dropped routes), experts start on ``tile_m`` boundaries,
``row_route`` holds the route of every row below each expert's psum end, and
``counter`` is zero on entry for the first ``token_num * N / tile_n`` entries.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Constexpr, T

from . import buffer_ops
from . import communication_ops_utils as comm_ops
from .gemm_common_gfx1250 import INST_PREFETCH, prefetch_kernel_code
from .kernels_common import ceildiv
from .moe_gather_reduce import _unpack_pair_to_f32
from .mxfp4_preshuffle_gfx1250_tdm import (
    AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE,
    build_gemm_a8w4_tdm_task,
)
from .tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    ptr_buf_tensor,
)
from .tensor_shim import _to_raw as _raw

#: gfx12 CPol SCOPE field (bits [4:3]); the same encoding for TDM and buffer ops.
SCOPE_DEV = 2 << 3
WAVE = 32
MAX_TOPK = 16
LANE_DW = 4


def _add_pack_pair_bf16(acc_lo, p_lo, acc_hi, p_hi):
    """bf16x2 of ``acc + p``, each rounded once from the exact sum.

    ``moe_gather_reduce`` compiles its last route step plus the bf16 cast to
    ``v_fma_mix{lo,hi}_bf16 acc, 1.0, w*x`` (one rounding, not f32 then bf16);
    the same instructions keep this epilogue bit-identical to it. The hazard
    recognizer does not see VALU writes inside inline asm, so the trailing
    va_vdst wait is what keeps a VMEM store of the result from reading it early.
    """
    return fx.Uint32(
        llvm.inline_asm(
            T.i32,
            [_raw(acc_lo), _raw(p_lo), _raw(acc_hi), _raw(p_hi)],
            "v_fma_mixlo_bf16 $0, $1, 1.0, $2 op_sel_hi:[0,0,0]\n\t"
            "v_fma_mixhi_bf16 $0, $3, 1.0, $4 op_sel_hi:[0,0,0]\n\t"
            "s_wait_alu depctr_va_vdst(0)",
            "=&v,v,v,v,v",
            has_side_effects=False,
        )
    )


@flyc.jit
def launch_moe_gemm2_reduce(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    arg_psum: fx.Pointer,
    arg_row_route: fx.Pointer,
    arg_route_rows: fx.Pointer,
    arg_gather_w: fx.Pointer,
    arg_out: fx.Pointer,
    arg_counter: fx.Pointer,
    i32_m: fx.Int32,
    stream: fx.Stream,
    N: Constexpr[int],
    K: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    num_buffers: Constexpr[int],
    a_is_fp4: Constexpr[int],
    n_experts: Constexpr[int],
    topk: Constexpr[int],
    next_stage_prefetch: Constexpr[int],
    num_waves_per_tensor_tdm: Constexpr[int],
    tdm_as_in_prologue: Constexpr[int],
    tdm_b_th: Constexpr[int],
    lds_soa_load_interleave: Constexpr[int],
    rolled_drain: Constexpr[int],
    ds_first_n: Constexpr[int],
    mma_prio: Constexpr[int],
):
    """``arg_c`` is the (contiguous_m, N) bf16 GEMM2 output, ``arg_psum`` the
    (E,) unpadded expert ends, ``arg_row_route`` contiguous row -> route,
    ``arg_route_rows`` route -> contiguous row, ``arg_gather_w`` the f32 route
    weights, ``arg_out`` the (token_num, N) bf16 result and ``arg_counter``
    the i32 arrival counters. ``i32_m`` is contiguous_m (the launch capacity)."""
    lds_holder = [None]
    meta_holder = [None]
    gemm_task, block, kname, _, layout = build_gemm_a8w4_tdm_task(
        K=K,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        m_warp=m_warp,
        n_warp=n_warp,
        out_is_f16=0,
        num_buffers=num_buffers,
        a_is_fp4=a_is_fp4,
        n_experts=n_experts,
        stage1_act=0,
        has_bias=0,
        stage1_quant_out=0,
        quant_wmma_rep=1,
        cluster_n=1,
        cluster_m=1,
        next_stage_prefetch=next_stage_prefetch,
        num_waves_per_tensor_tdm=num_waves_per_tensor_tdm,
        tdm_as_in_prologue=tdm_as_in_prologue,
        tdm_b_th=tdm_b_th,
        enable_ep_scatter=0,
        ep_arena_handle=0,
        ep_combine_input_offset=0,
        ep_slot_stride_bytes=0,
        ep_destination_stride=0,
        ep_world_size=0,
        ep_quant_bits=0,
        row_major_ascale=0,
        a_row_stride_bytes=0,
        a_scale_row_stride_bytes=0,
        lds_soa_load_interleave=lds_soa_load_interleave,
        persistent_workers=1,
        rolled_drain=rolled_drain,
        a_preshuffled=0,
        m_align=0,
        explicit_tile=1,
        lds_base=lds_holder,
        tile_meta=meta_holder,
        ds_first_n=ds_first_n,
        mma_prio=mma_prio,
        out_store_cpol=SCOPE_DEV,
    )
    num_waves = block // WAVE
    n_tiles = N // tile_n
    assert N % tile_n == 0, "the reduce slices whole n-tiles"
    assert tile_m <= WAVE, "one lane of wave 0 announces each tile row"
    assert topk <= MAX_TOPK
    # Output dwords one (token, n-tile) job covers; a wave moves 4 per lane.
    slice_dw = tile_n // 2
    assert slice_dw % (WAVE * LANE_DW) == 0
    slice_iters = slice_dw // (WAVE * LANE_DW)
    row_dw = N // 2
    entries = tile_m * topk
    entry_iters = ceildiv(entries, block)
    # Epilogue scratch in the GEMM arena (bytes): the last-arriver mask, the
    # tile rows' tokens, the job list (tile rows this workgroup reduces), and
    # each tile row's topk (grouped row, weight bits).
    off_mask = 0
    off_tok = 16
    off_job = off_tok + 4 * tile_m
    off_rows = off_job + 4 * tile_m
    off_w = off_rows + 4 * entries
    assert off_w + 4 * entries <= layout["arena"]

    def set_holders(arena_ptr, meta):
        lds_holder[0] = arena_ptr
        meta_holder[0] = meta

    @flyc.kernel(name=f"moe_g2r_{kname}_tk{topk}", known_block_size=[block, 1, 1])
    def kernel(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_scale_a: fx.Pointer,
        arg_scale_b: fx.Pointer,
        arg_psum: fx.Pointer,
        arg_row_route: fx.Pointer,
        arg_route_rows: fx.Pointer,
        arg_gather_w: fx.Pointer,
        arg_out: fx.Pointer,
        arg_counter: fx.Pointer,
        i32_m: fx.Int32,
    ):
        if const_expr(INST_PREFETCH):
            prefetch_kernel_code(block // WAVE)
        smem = fx.SharedAllocator(static=False)
        arena_ptr = smem.allocate(layout["arena"], 128)._ptr
        # The scratch reuses the arena, so the kernel keeps the GEMM's LDS
        # footprint (occupancy): the body's closing barrier comes after every
        # wave's output-store wait, and nothing reads the arena after it.
        ex = fx.Int64(
            arith.index_cast(T.i32, fx.index_cast(T.index, fx.ptrtoint(arena_ptr)))
        )

        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % WAVE
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // WAVE))
        bid = fx.Int32(fx.block_idx.x)
        # Highest m-tiles first: the shared expert (the last expert) holds a
        # row of every token, and dispatched last it would finish last and own
        # nearly every reduce job; first, the jobs spread over routed tiles.
        m_rev = bid // n_tiles
        n_tile = bid - m_rev * n_tiles
        m_tile = (fx.Int32(i32_m) + (tile_m - 1)) // tile_m - 1 - m_rev
        blk_m = m_tile * tile_m

        psum_t = ptr_buf_tensor(arg_psum)
        valid_rows = fx.Int32(psum_t[n_experts - 1])
        # The grid covers the worst-case contiguous_m; tiles past the last
        # expert's end have no rows. Uniform across the workgroup.
        if blk_m < valid_rows:
            # The owning expert is the count of experts ending at or before
            # blk_m (psum is sorted): one strided round trip, as in the body.
            hits = fx.Int32(0)
            for i in range_constexpr(ceildiv(n_experts, WAVE)):
                e_idx = lane + i * WAVE
                if const_expr((i + 1) * WAVE <= n_experts):
                    end_e = fx.Int32(psum_t[e_idx])
                    hits = hits + (end_e <= blk_m).select(1, 0)
                else:
                    e_ok = e_idx < n_experts
                    end_e = fx.Int32(psum_t[e_ok.select(e_idx, n_experts - 1)])
                    hits = hits + (e_ok & (end_e <= blk_m)).select(1, 0)
            for sh in range_constexpr(int.bit_length(WAVE) - 1):
                hits = hits + hits.shuffle_xor(fx.Int32(1 << sh), fx.Int32(WAVE))
            # blk_m < psum[E-1] keeps expert <= E-1, and its end > blk_m keeps
            # rows >= 1.
            expert = fx.Int32(rocdl.readfirstlane(T.i32, hits))
            rows = fx.Int32(psum_t[expert]) - blk_m
            rows = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, (rows < tile_m).select(rows, fx.Int32(tile_m))
                )
            )

            # Issued before the GEMM so their latency hides under it. Row 0 is
            # always valid, so out-of-range lanes read it instead.
            row_route_t = ptr_buf_tensor(arg_row_route)
            my_row_ok = lane < rows
            my_route = fx.Int32(row_route_t[blk_m + my_row_ok.select(lane, 0)])
            entry_route = []
            for j in range_constexpr(entry_iters):
                e = tid + j * block
                e_row = e // topk
                e_ok = e < rows * topk
                entry_route.append(
                    fx.Int32(row_route_t[blk_m + e_ok.select(e_row, 0)])
                )

            set_holders(arena_ptr, (expert, rows))
            gemm_task(
                arg_c,
                arg_a,
                arg_b,
                arg_scale_a,
                arg_scale_b,
                arg_psum,
                arg_c,
                arg_c,
                arg_c,
                i32_m,
                fx.Int32(N),
                fx.Float32(0.0),
                fx.Float32(1.0),
                fx.Float32(1.0),
                m_tile,
                n_tile,
            )
            # The body ends in a workgroup barrier after every wave's
            # tensor_wait(0), so the whole tile (SCOPE_DEV) is in L2 here.
            counter_base = fx.Int64(fx.ptrtoint(arg_counter))
            old = fx.Int32(-1)
            if (wave == 0) & my_row_ok:
                my_tok = my_route // topk
                old = fx.Int32(
                    comm_ops.atomic_add_agent(
                        counter_base + fx.Int64(my_tok * n_tiles + n_tile) * 4,
                        fx.Int32(1),
                    )
                )

            # Every tile row's topk (row, weight), in flight with the atomics:
            # whichever rows this workgroup ends up reducing, they are local.
            route_rows_t = ptr_buf_tensor(arg_route_rows)
            gw_t = ptr_buf_tensor(arg_gather_w, fx.Float32)
            for j in range_constexpr(entry_iters):
                e = tid + j * block
                e_row = e // topk
                e_k = e - e_row * topk
                src = (entry_route[j] // topk) * topk + e_k
                g_row = fx.Int32(route_rows_t[src])
                g_w = fx.Float32(gw_t[src]).bitcast(fx.Int32)
                if e < rows * topk:
                    comm_ops.store_i32_lds(ex + fx.Int64(off_rows + e * 4), g_row)
                    comm_ops.store_i32_lds(ex + fx.Int64(off_w + e * 4), g_w)

            if wave == 0:
                is_last = old == fx.Int32(topk - 1)
                last_mask = fx.Int32(rocdl.ballot(T.i32, is_last))
                if my_row_ok:
                    comm_ops.store_i32_lds(
                        ex + fx.Int64(off_tok + lane * 4), my_route // topk
                    )
                if is_last:
                    below = last_mask & ((fx.Int32(1) << lane) - 1)
                    comm_ops.store_i32_lds(
                        ex + fx.Int64(off_job + fx.ctpop(below) * 4), lane
                    )
                if lane == 0:
                    comm_ops.store_i32_lds(ex + fx.Int64(off_mask), last_mask)
            gpu.barrier()

            mask = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, comm_ops.load_i32_lds(ex + fx.Int64(off_mask))
                )
            )
            njobs = fx.Int32(fx.ctpop(mask))
            go_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(arg_c))
            )
            out_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(arg_out))
            )
            # One job per wave at a time: a token's n-slice, topk rows deep.
            for jb in range(wave, njobs, num_waves):
                job_off = off_job + fx.Int32(jb) * 4
                job_row = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32, comm_ops.load_i32_lds(ex + fx.Int64(job_off))
                    )
                )
                tok = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        comm_ops.load_i32_lds(ex + fx.Int64(off_tok + job_row * 4)),
                    )
                )
                for s in range_constexpr(slice_iters):
                    col_dw = n_tile * slice_dw + (s * WAVE + lane) * LANE_DW
                    raws = []
                    ws = []
                    for k in range_constexpr(topk):
                        ent = job_row * topk + k
                        g_row = fx.Int32(
                            rocdl.readfirstlane(
                                T.i32,
                                comm_ops.load_i32_lds(ex + fx.Int64(off_rows + ent * 4)),
                            )
                        )
                        ws.append(
                            fx.Int32(
                                comm_ops.load_i32_lds(ex + fx.Int64(off_w + ent * 4))
                            ).bitcast(fx.Float32)
                        )
                        # SCOPE_DEV: the row may be another workgroup's store.
                        raws.append(
                            fx.Vector(
                                buffer_ops.buffer_load(
                                    go_rsrc,
                                    g_row * row_dw + col_dw,
                                    vec_width=LANE_DW,
                                    dtype=T.i32,
                                    cache_modifier=SCOPE_DEV,
                                )
                            )
                        )
                    # Same op sequence as moe_gather_reduce (split_k=1).
                    acc = [fx.Float32(0.0) for _ in range(2 * LANE_DW)]
                    packed = [None] * LANE_DW
                    for k in range_constexpr(topk):
                        for q in range_constexpr(LANE_DW):
                            lo_f32, hi_f32 = _unpack_pair_to_f32(
                                fx.Uint32(raws[k][q]), "bf16"
                            )
                            red_lo = fx.Float32(0.0) + lo_f32
                            red_hi = fx.Float32(0.0) + hi_f32
                            if const_expr(k + 1 < topk):
                                acc[2 * q] = acc[2 * q] + ws[k] * red_lo
                                acc[2 * q + 1] = acc[2 * q + 1] + ws[k] * red_hi
                            else:
                                packed[q] = _add_pack_pair_bf16(
                                    acc[2 * q],
                                    ws[k] * red_lo,
                                    acc[2 * q + 1],
                                    ws[k] * red_hi,
                                )
                    buffer_ops.buffer_store(
                        fx.Vector.from_elements(packed, fx.Uint32),
                        out_rsrc,
                        tok * row_dw + col_dw,
                    )
                # All topk arrivals are in, so nobody touches this counter
                # again in this launch.
                if lane == 0:
                    comm_ops.atomic_add_agent(
                        counter_base + fx.Int64(tok * n_tiles + n_tile) * 4,
                        fx.Int32(-topk),
                    )

    m_tiles = ceildiv(i32_m, tile_m)
    kernel(
        arg_c,
        arg_a,
        arg_b,
        arg_scale_a,
        arg_scale_b,
        arg_psum,
        arg_row_route,
        arg_route_rows,
        arg_gather_w,
        arg_out,
        arg_counter,
        i32_m,
        value_attrs=layout["kernel_attrs"],
    ).launch(grid=(m_tiles * n_tiles, 1, 1), block=(block, 1, 1), stream=stream)


launch_moe_gemm2_reduce.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE,
    "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
    "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
}
