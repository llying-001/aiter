# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next decode MoE front end on gfx1250: routing, plan and FP8 quant in one launch.

Input: the router logits ``(M, 528)`` FP32 of the Gluon router's GEMM-only launch (routed logits
BF16-rounded, the shared-gate logit at column 512) and the BF16 hidden rows. Output: everything
the grouped MoE call takes from the router + the tp_psum quant kernel today:

* ``topk_ids`` int32 / ``topk_weights`` FP32 ``(M, 11)``: the Gluon router's top-10 softmax with
  the same keys, tie rule and op sequence (``exp2((v - lmax) * log2e)``, sequential denominator,
  IEEE ``1 / denom``), slot 10 = shared expert 512 with ``sigmoid(shared) * scale``;
* ``psum`` (513,) and ``rows_out`` (M * 11,) of the contiguous layout, expert starts aligned to
  ``tile_m`` exactly as the tp_psum prefix aligns them;
* the FP8 payload / interleaved e8m0 scales of every routed row, written by the quant kernel's own
  ``_emit_quant_block_loop`` (one quant per token and K group, stored to the token's 11 rows), so
  they are the quant kernel's bytes.

Workgroups of 8 waves in independent clusters (M <= 128; nothing waits across clusters).
Routing: with ``redundant`` (M <= 8) every workgroup is its own cluster, routes all tokens
itself (wave = token) and keeps the ids in LDS; otherwise a cluster has ceil(M / 8) workgroups,
its wave ``8 b + w`` routes token ``8 b + w`` and stores the ids to the cluster's exchange slice,
and one cluster barrier publishes them. Every cluster thus routes all M tokens. Plan, in every
workgroup from all ids (sized for M at build time): a per-expert token bitmask (LDS atomic OR), counts by popcount,
the tile-aligned prefix, and the row of (token, expert) = start + popcount of the expert's bits
below the token. Rows are thus in token order inside an expert and the same in every workgroup,
with no global atomics or counters; a row's GEMM result does not depend on its position, so the
MoE output equals the served path's. Quant: the M x 10 (token, K group) units are spread one
per wave over all clusters' waves; each wave loads its unit's hidden slice at kernel start, so
that HBM latency runs under the routing and the plan.
"""

import functools
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Int32, T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.moe_fused_route_quant_scatter import (
    _SCALE_RSRC_MAX_BYTES,
    BLOCK_THREADS,
    _emit_quant_block_loop,
    _quant_layout,
    _token_multidest_scale_base,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    _run_compiled,
    current_stream_arg,
    ptr_arg,
    ptr_buf_tensor,
)

N_ROUTED = 512
TOPK = 10
SLOTS = TOPK + 1
EXPERTS = N_ROUTED + 1
LOGIT_STRIDE = N_ROUTED + 16
WAVE = 32
WAVES_PER_BLOCK = BLOCK_THREADS // WAVE
# A cluster routes every token (one per wave) and a cluster has at most 16 workgroups.
MAX_BLOCKS = 16
MAX_WAVES = WAVES_PER_BLOCK * MAX_BLOCKS
MAX_TOKENS = MAX_WAVES
# Up to this many tokens every workgroup routes all of them (one per wave): no id exchange,
# no cluster barrier. (Two tokens per wave at M 16 measured slower than the cluster path.)
REDUNDANT_TOKENS = WAVES_PER_BLOCK
MASK_DWORDS = MAX_TOKENS // 32
MASK_WORDS = N_ROUTED * MASK_DWORDS
SCAN_EXPERTS = 4 * BLOCK_THREADS
MAX_ROUTES = MAX_TOKENS * SLOTS
ROUTE_ITERS = -(-MAX_ROUTES // BLOCK_THREADS)
KEY_DEAD = -2147483647
LOG2E = 1.4426950408889634

assert MASK_WORDS % BLOCK_THREADS == 0 and SCAN_EXPERTS >= EXPERTS


@fx.struct
class _FrontendStorage:
    # bit t % 32 of masks[e * mask_dwords + t // 32]: token t routes to routed expert e
    # (mask_dwords = ceil(M / 32) of the build, at most MASK_DWORDS).
    masks: fx.Array[fx.Int32, MASK_WORDS, 16]
    wave_sums: fx.Array[fx.Int32, WAVES_PER_BLOCK, 16]
    starts: fx.Array[fx.Int32, SCAN_EXPERTS, 16]
    ids: fx.Array[fx.Int32, MAX_ROUTES, 16]
    rows: fx.Array[fx.Int32, MAX_ROUTES, 16]


def _lds_atomic_or_i32(ptr, value):
    llvm.AtomicRMWOp(
        llvm.AtomicBinOp._or,
        ptr.llvm_ptr,
        fx.Int32(value).ir_value(),
        llvm.AtomicOrdering.monotonic,
        syncscope="workgroup",
        alignment=4,
    )


def _wave_max_i32(x):
    for dist in (16, 8, 4, 2, 1):
        x = fx.max(x, x.shuffle_xor(fx.Int32(dist), fx.Int32(WAVE)))
    return x


def _load_logits(l_rsrc, token, m_u, lane):
    """Issue the loads of one token's logits (lane: columns 16 lane .. 16 lane + 15, and
    the shared-gate logit). A wave past the last token loads token 0 (stores masked)."""
    valid = token < m_u
    token_eff = valid.select(token, fx.Uint32(0))
    row_dw = fx.Int32(token_eff) * LOGIT_STRIDE
    col0 = fx.Int32(lane) * 16
    raws = [
        buffer_ops.buffer_load(l_rsrc, row_dw + col0 + q * 4, vec_width=4, dtype=T.i32)
        for q in range_constexpr(4)
    ]
    shared_raw = buffer_ops.buffer_load(
        l_rsrc, row_dw + N_ROUTED, vec_width=1, dtype=T.i32
    )
    return raws, shared_raw, valid, token_eff


def _route_topk(raws, shared_raw, lane, shared_scale):
    """The Gluon router's top-10 softmax of one token: lane k < 10 gets (id, weight) of
    slot k, lane 10 the shared expert's (512, sigmoid(shared logit) * scale)."""
    c0_i32 = fx.Int32(0)
    col0 = fx.Int32(lane) * 16
    keys = []
    for q in range_constexpr(4):
        vec = fx.Vector(raws[q])
        for j in range_constexpr(4):
            bits = fx.Int32(vec[j])
            # Order-preserving 16-bit code of the BF16 value, -0.0 tied to +0.0;
            # 65535 - id below it, so the max is the largest logit, lowest id.
            h = (bits >> 16) & 0xFFFF
            h = (h == 0x8000).select(c0_i32, h)
            o = (h >= 0x8000).select(fx.Int32(0xFFFF) - h, h | 0x8000)
            keys.append((o - 0x8000) * 65536 + (fx.Int32(65535 - (q * 4 + j)) - col0))
    shared_logit = fx.Int32(shared_raw).bitcast(fx.Float32)

    ids_k = []
    e_k = []
    denom = fx.Float32(0.0)
    lmax = None
    for k in range_constexpr(TOPK):
        lm = keys[0]
        for j in range_constexpr(1, 16):
            lm = fx.max(lm, keys[j])
        kmax = _wave_max_i32(lm)
        idx = fx.Int32(65535) - (kmax & 0xFFFF)
        ob = (kmax >> 16) + 0x8000
        hb = (ob >= 0x8000).select(ob & 0x7FFF, fx.Int32(0xFFFF) - ob)
        val = (hb << 16).bitcast(fx.Float32)
        if const_expr(k == 0):
            lmax = val
        e = fx.exp2((val - lmax) * fx.Float32(LOG2E))
        denom = denom + e
        ids_k.append(idx)
        e_k.append(e)
        if const_expr(k + 1 < TOPK):
            keys = [(kk == kmax).select(fx.Int32(KEY_DEAD), kk) for kk in keys]
    inv = fx.Float32(1.0) / denom
    sig = (
        fx.Float32(1.0)
        / (fx.Float32(1.0) + fx.exp2(shared_logit * fx.Float32(-LOG2E)))
        * shared_scale
    )
    my_id = fx.Int32(N_ROUTED)
    my_w = sig
    for k in range_constexpr(TOPK):
        is_k = fx.Int32(lane) == k
        my_id = is_k.select(ids_k[k], my_id)
        my_w = is_k.select(e_k[k] * inv, my_w)
    return (my_id, my_w)


def frontend_launch_shape(m: int, block_iters: int = 10, upw: int = 1):
    """Launch and build parameters at m tokens: (units per wave, workgroups per cluster,
    clusters, redundant routing, route_iters, mask_dwords). A unit is one token's K group
    of ``block_iters``, and ``upw`` divides ``block_iters``, so all units of a wave are one
    token's. Up to REDUNDANT_TOKENS every workgroup routes all tokens (one per wave) and is
    its own cluster; above, every cluster of ceil(m / 8)
    workgroups routes all m tokens (one per wave). Either way every cluster plans all m
    tokens itself, and the quant units are spread over all clusters' waves."""
    assert block_iters % upw == 0
    redundant = m <= REDUNDANT_TOKENS
    bpc = 1 if redundant else -(-m // WAVES_PER_BLOCK)
    clusters = -(-(m * block_iters // upw) // (bpc * WAVES_PER_BLOCK))
    route_iters = -(-(m * SLOTS) // BLOCK_THREADS)
    mask_dwords = -(-m // 32)
    return upw, bpc, clusters, redundant, route_iters, mask_dwords


@functools.cache
def build_qwen38_moe_frontend_module(
    feat_dim: int,
    wmma_rep: int,
    quant_mode: str,
    upw: int,
    redundant: bool,
    route_iters: int = ROUTE_ITERS,
    mask_dwords: int = MASK_DWORDS,
):
    """The plan sized for M tokens: ``route_iters`` = ceil(11 M / 256), ``mask_dwords`` =
    ceil(M / 32)."""
    assert 1 <= route_iters <= ROUTE_ITERS and 1 <= mask_dwords <= MASK_DWORDS
    L = _quant_layout(feat_dim, quant_mode, wmma_rep)
    if not L.use_pk8 or L.warps_per_block != WAVES_PER_BLOCK:
        raise NotImplementedError("the Qwen3.8 MoE front end needs gfx1250 pk8, wave32")
    n_groups = L.block_iters
    module_name = (
        f"qwen38_moe_frontend_fd{feat_dim}_r{wmma_rep}_{quant_mode}_{L.native_tag}"
        f"_u{upw}{'_red' if redundant else ''}_ri{route_iters}_md{mask_dwords}"
    )

    @flyc.kernel(name=module_name, known_block_size=[BLOCK_THREADS, 1, 1])
    def frontend_kernel(
        logits: fx.Pointer,  # (M, LOGIT_STRIDE) f32
        hidden: fx.Pointer,  # (M, feat_dim) bf16
        ids_out: fx.Pointer,  # (M * SLOTS,) i32
        wts_out: fx.Pointer,  # (M * SLOTS,) f32
        grouped_payload: fx.Pointer,
        grouped_scale: fx.Pointer,
        psum_out: fx.Pointer,  # (EXPERTS,) i32
        rows_out: fx.Pointer,  # (M * SLOTS,) i32
        ids_scr: fx.Pointer,  # ((clusters - 1) * M * SLOTS,) i32: other clusters' ids
        m: Int32,
        tile_m: Int32,
        shared_scale: fx.Float32,
        bpc: Int32,
    ):
        i32 = T.i32
        f32 = T.f32
        c0_i32 = fx.Int32(0)
        c16_i32 = fx.Int32(16)

        tid = fx.Uint32(fx.thread_idx.x)
        bid = fx.Uint32(fx.block_idx.x)
        # Cluster cid's workgroup lbid; clusters are independent (no cross-cluster sync).
        cid = bid // fx.Uint32(bpc)
        lbid = bid - cid * fx.Uint32(bpc)
        wave = fx.Uint32(rocdl.readfirstlane(i32, fx.Uint32(tid // WAVE)))
        lane = tid - wave * WAVE
        m_u = fx.Uint32(m)
        n_routes = fx.Int32(m) * SLOTS
        block_in_wave = lane // fx.Uint32(L.lanes_per_mx_block)
        lane_in_block = lane - block_in_wave * L.lanes_per_mx_block

        # ---- this wave's quant units: hidden slices loaded first, used last ----
        h_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(hidden)), num_records_bytes=fx.Int32(m) * (feat_dim * 2)
        )
        # upw divides n_groups: the wave's units are groups grp0 .. grp0 + upw - 1 of
        # one token (all dead past the last token).
        u0 = (bid * WAVES_PER_BLOCK + wave) * upw
        q_ok = u0 < m_u * n_groups
        u0_eff = q_ok.select(u0, fx.Uint32(0))
        q_tok = u0_eff // n_groups
        grp0 = u0_eff - q_tok * n_groups
        hidden_data = []
        for j in range_constexpr(upw):
            col = (
                (grp0 + j) * L.mx_blocks_per_wave_iter + block_in_wave
            ) * 32 + lane_in_block * L.elems_per_lane
            hidden_data.append(
                buffer_ops.buffer_load(
                    h_rsrc,
                    fx.Int32(q_tok * (feat_dim // 2) + (col >> 1)),
                    vec_width=4,
                    dtype=i32,
                )
            )

        lds = fx.SharedAllocator().allocate(_FrontendStorage).peek()
        masks = lds.masks.ptr
        wave_sums = lds.wave_sums.ptr
        starts = lds.starts.ptr
        ids_lds = lds.ids.ptr
        rows_lds = lds.rows.ptr
        for j in range_constexpr(N_ROUTED * mask_dwords // BLOCK_THREADS):
            masks[tid + j * BLOCK_THREADS] = c0_i32

        # ---- top-k of one token per wave (the Gluon router's route phase) ----
        l_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(logits)),
            num_records_bytes=fx.Int32(m) * (LOGIT_STRIDE * 4),
        )
        if const_expr(redundant):
            tokens = [wave]
        else:
            tokens = [lbid * WAVES_PER_BLOCK + wave]
        loaded = [_load_logits(l_rsrc, t, m_u, lane) for t in tokens]
        routed_tokens = [
            _route_topk(raws, shared_raw, lane, shared_scale) + (valid, token_eff)
            for raws, shared_raw, valid, token_eff in loaded
        ]
        wts_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(wts_out)), num_records_bytes=n_routes * 4
        )
        if const_expr(redundant):
            # Every workgroup has all ids; workgroup 0 stores them.
            ids_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(ids_out)), num_records_bytes=n_routes * 4
            )
            for my_id, my_w, valid, token_eff in routed_tokens:
                slot_ok = valid & (lane < SLOTS)
                route_off = fx.Int32(token_eff) * SLOTS + fx.Int32(lane)
                store_ok = slot_ok & (bid == 0)
                buffer_ops.buffer_store(my_id, ids_rsrc, route_off, mask=store_ok)
                buffer_ops.buffer_store(my_w, wts_rsrc, route_off, mask=store_ok)
                if slot_ok:
                    ids_lds[route_off] = my_id
            gpu.barrier()
        else:
            my_id, my_w, valid, token_eff = routed_tokens[0]
            slot_ok = valid & (lane < SLOTS)
            route_off = fx.Int32(token_eff) * SLOTS + fx.Int32(lane)
            # Cluster 0 exchanges its ids through ids_out (the output), cluster c > 0
            # through its own slice c - 1 of ids_scr; only cluster 0 stores the weights.
            x_base = (cid == 0).select(
                fx.Int64(ptrtoint(ids_out)),
                fx.Int64(ptrtoint(ids_scr))
                + (fx.Int64(cid) - 1) * fx.Int64(n_routes) * 4,
            )
            ids_rsrc = buffer_ops.create_buffer_resource_from_addr(
                x_base, num_records_bytes=n_routes * 4
            )
            buffer_ops.buffer_store(my_id, ids_rsrc, route_off, mask=slot_ok)
            buffer_ops.buffer_store(
                my_w, wts_rsrc, route_off, mask=slot_ok & (cid == 0)
            )
            # Publish the ids to the cluster and see the other workgroups'.
            fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
            cluster.cluster_barrier()
            fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)

        # ---- plan: per-expert token bitmask over all routed (token, expert) pairs ----
        routes = []
        for it in range_constexpr(route_iters):
            j = fx.Int32(tid) + it * BLOCK_THREADS
            live = j < n_routes
            jc = live.select(j, c0_i32)
            if const_expr(redundant):
                e_j = fx.Int32(ids_lds[jc])
            else:
                e_j = fx.Int32(
                    buffer_ops.buffer_load(ids_rsrc, jc, vec_width=1, dtype=i32)
                )
            t_j = fx.Uint32(jc) // SLOTS
            k_j = fx.Uint32(jc) - t_j * SLOTS
            routed = k_j < TOPK
            if live & routed:
                _lds_atomic_or_i32(
                    masks + (e_j * mask_dwords + fx.Int32(t_j >> 5)),
                    fx.Int32(1) << fx.Int32(t_j & 31),
                )
            routes.append((live, jc, e_j, t_j, routed))
        gpu.barrier()

        # Counts and the tile-aligned exclusive prefix: the tp_psum scan of the
        # quant kernel (thread t owns experts 4t..4t+3), with the counts from the
        # masks; the shared expert takes one row per token.
        tile_v = fx.Uint32(tile_m)
        tile_minus_1 = tile_v - 1
        e_base = tid * 4
        counts = []
        aligned = []
        for q in range_constexpr(4):
            e_q = e_base + q
            is_routed = e_q < N_ROUTED
            ec = is_routed.select(e_q, fx.Uint32(0))
            cnt = fx.Uint32(0)
            for d in range_constexpr(mask_dwords):
                cnt = cnt + fx.Uint32(
                    fx.ctpop(fx.Int32(masks[ec * mask_dwords + d]))
                )
            cnt = is_routed.select(
                cnt, (e_q == N_ROUTED).select(m_u, fx.Uint32(0))
            )
            counts.append(cnt)
            aligned.append(fx.Int32((cnt + tile_minus_1) // tile_v * tile_v))
        t_sum = aligned[0] + aligned[1] + aligned[2] + aligned[3]
        t_wave = tid // WAVE
        t_lane = tid - t_wave * WAVE
        inclusive = t_sum
        for offset in range_constexpr(1, WAVE):
            if const_expr((offset & (offset - 1)) != 0):
                continue
            prev = fx.shuffle_up(inclusive, offset, WAVE)
            inclusive = inclusive + (t_lane >= fx.Uint32(offset)).select(
                prev, fx.Int32(0)
            )
        if t_lane == fx.Uint32(WAVE - 1):
            wave_sums[t_wave] = inclusive
        gpu.barrier()
        before = fx.Int32(0)
        if t_lane < t_wave:
            before = wave_sums[t_lane]
        for offset in range_constexpr(1, WAVE):
            if const_expr((offset & (offset - 1)) != 0):
                continue
            before = before + fx.shuffle_xor(before, offset, WAVE)
        start = before + inclusive - t_sum
        e_start = [
            start,
            start + aligned[0],
            start + aligned[0] + aligned[1],
            start + aligned[0] + aligned[1] + aligned[2],
        ]
        for q in range_constexpr(4):
            starts[e_base + q] = e_start[q]
        if bid == 0:
            p_t = ptr_buf_tensor(psum_out)
            for q in range_constexpr(4):
                if e_base + q < fx.Uint32(EXPERTS):
                    p_t[e_base + q] = e_start[q] + fx.Int32(counts[q])
        gpu.barrier()

        # ---- every route's contiguous row, into LDS (and rows_out from workgroup 0) ----
        r_t = ptr_buf_tensor(rows_out)
        for live, jc, e_j, t_j, routed in routes:
            e_c = routed.select(fx.Uint32(e_j), fx.Uint32(0))
            t_word = t_j >> 5
            below = (fx.Uint32(1) << (t_j & 31)) - 1
            rank = fx.Uint32(0)
            for d in range_constexpr(mask_dwords):
                word = fx.Uint32(masks[e_c * mask_dwords + d])
                part = (fx.Uint32(d) < t_word).select(
                    word, (fx.Uint32(d) == t_word).select(word & below, fx.Uint32(0))
                )
                rank = rank + fx.Uint32(fx.ctpop(fx.Int32(part)))
            row = routed.select(
                fx.Uint32(starts[e_c]) + rank, fx.Uint32(starts[N_ROUTED]) + t_j
            )
            if live:
                rows_lds[jc] = fx.Int32(row)
                if bid == 0:
                    r_t[jc] = fx.Int32(row)
        gpu.barrier()

        # ---- quant: each unit's K group to its token's 11 rows ----
        rows = [
            fx.Uint32(rocdl.readfirstlane(i32, fx.Int32(rows_lds[q_tok * SLOTS + k])))
            for k in range_constexpr(SLOTS)
        ]
        scales = [
            _token_multidest_scale_base(
                row,
                fx.Int32(L.rows_per_tile),
                fx.Int32(L.dst_scale_dwords_per_row),
                c16_i32,
            )
            for row in rows
        ]
        scale_records = q_ok.select(fx.Int32(_SCALE_RSRC_MAX_BYTES), c0_i32)
        # The emitter loads each group's slice once, in group order: hand it the ones
        # loaded at kernel start.
        prefetched = iter(hidden_data)
        qc = SimpleNamespace(
            i32=i32,
            f32=f32,
            block_iters=upw,
            mx_group_base=fx.Int32(grp0),
            payload_base=fx.Int64(ptrtoint(grouped_payload)),
            payload_bytes_per_row=L.payload_bytes_per_row,
            hidden_base=fx.Int64(ptrtoint(hidden)),
            feat_bytes_per_row=feat_dim * 2,
            feat_row_i32=q_tok,
            payload_num_records=q_ok.select(fx.Int32(L.payload_bytes_per_row), c0_i32),
            prequantized=False,
            payload_dwords_per_lane=L.payload_bytes_per_lane // 4,
            src_scale_base=fx.Int64(0),
            src_scale_bytes_per_row=0,
            mx_blocks_per_wave_iter=L.mx_blocks_per_wave_iter,
            mx_blocks_per_row=L.mx_blocks_per_row,
            amax_shuffle_dists=L.amax_shuffle_dists,
            is_fp8=L.is_fp8,
            use_native=L.use_native,
            use_pk8=L.use_pk8,
            mx_dtype=L.mx_dtype,
            c0_i32=c0_i32,
            c1_i32=fx.Int32(1),
            c4_i32=fx.Int32(4),
            c23_i32=fx.Int32(23),
            c254_i32=fx.Int32(254),
            c0_f32=fx.Float32(0.0),
            c_wave=fx.Int32(WAVE),
            c_elems_per_lane=fx.Int32(L.elems_per_lane),
            c_payload_bytes_per_block=fx.Int32(L.payload_bytes_per_block),
            c_payload_bytes_per_lane=fx.Int32(L.payload_bytes_per_lane),
            c_wmma_rep=fx.Int32(wmma_rep),
            block_in_wave=block_in_wave,
            lane_in_block=lane_in_block,
            is_block_lead=lane_in_block == c0_i32,
            payload_dests=[SimpleNamespace(payload_row_i32=row) for row in rows],
            dests=[
                SimpleNamespace(payload_row_i32=row, scale_row_dword_base=sc)
                for row, sc in zip(rows, scales)
            ],
            scale_t=ptr_buf_tensor(
                grouped_scale, fx.Int8, num_records_bytes=scale_records
            ),
            scale_rsrc=buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(grouped_scale)), num_records_bytes=scale_records
            ),
            scale_pack_dwords=L.lanes_per_mx_block == 4,
            hidden_chunks=1,
            chunk_prefetch=None,
            hidden_lds_load=lambda _idx, _off: next(prefetched),
            hidden_lds_idx=None,
            hidden_lds_row_off=c0_i32,
            hidden_slot_bytes=0,
        )
        _emit_quant_block_loop(qc)

    @flyc.jit
    def launch_frontend(
        logits: fx.Pointer,
        hidden: fx.Pointer,
        ids_out: fx.Pointer,
        wts_out: fx.Pointer,
        grouped_payload: fx.Pointer,
        grouped_scale: fx.Pointer,
        psum_out: fx.Pointer,
        rows_out: fx.Pointer,
        ids_scr: fx.Pointer,
        m: fx.Int32,
        tile_m: fx.Int32,
        shared_scale: fx.Float32,
        bpc: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        frontend_kernel(
            logits,
            hidden,
            ids_out,
            wts_out,
            grouped_payload,
            grouped_scale,
            psum_out,
            rows_out,
            ids_scr,
            m,
            tile_m,
            shared_scale,
            bpc,
        ).launch(
            grid=(fx.Int64(blocks), 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            cluster=(bpc, 1, 1),
        )

    launch_frontend.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch_frontend


def qwen38_frontend_geometry(token_num: int, q_dtype_a) -> dict:
    """(wmma_rep, row alignment, contiguous_m) the Qwen3.8-Flash-Next grouped MoE call uses
    at ``token_num`` rows; the grouped call re-derives them and ignores a front end built
    with different ones."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.ops.flydsl import grouped_moe_gfx1250 as agm

    _, tdm_kw = agm.resolve_tdm_tiles(
        csv_token_count=token_num,
        split_m=None,
        model_dim=2560,
        inter_dim=640,
        experts=EXPERTS,
        topk=SLOTS,
        activation=ActivationType.Silu,
        dtype=dtypes.bf16,
        q_dtype_a=q_dtype_a,
        q_dtype_w=dtypes.fp4x2,
        quant_type=QuantType.per_1x32,
        ep_fused=False,
    )
    tile_m = int(tdm_kw.get("tile_m", agm.TDM_TILE_M))
    tile_m2 = int(tdm_kw.get("tile_m2", tile_m))
    wmma_rep = agm.get_wmma_m_rep(
        tile_m,
        int(tdm_kw.get("tile_n", 256)),
        int(tdm_kw.get("m_warp", 1)),
        int(tdm_kw.get("n_warp", agm.TDM_N_WARP)),
        "gemm1",
    )
    align = max(tile_m, tile_m2)
    routes = token_num * SLOTS
    contiguous_m = max(
        align,
        agm._tdm_align_up(
            min(
                routes + EXPERTS * align - SLOTS,
                routes + min(EXPERTS, routes) * (align - 1),
            ),
            align,
        ),
    )
    return dict(wmma_rep=wmma_rep, align=align, contiguous_m=contiguous_m)


def qwen38_moe_frontend(
    logits: torch.Tensor,
    hidden: torch.Tensor,
    shared_scale: float,
    *,
    wmma_rep: int,
    align: int,
    contiguous_m: int,
    quant_mode: str = "fp8",
) -> dict:
    """Route + plan + quant for ``hidden`` (M, 2560) bf16 from the router logits (M, 528).

    Returns topk_ids (M, 11) int32, topk_weights (M, 11) f32, payload (1, contiguous_m, Pb),
    scale (1, contiguous_m // wmma_rep, K // 32 * wmma_rep), psum (513,), rows_out (M * 11,),
    plus the geometry it was built with."""
    m, feat_dim = hidden.shape
    assert 1 <= m <= MAX_TOKENS, f"front end takes 1..{MAX_TOKENS} rows, got {m}"
    assert hidden.dtype == torch.bfloat16 and hidden.is_contiguous()
    assert logits.dtype == torch.float32 and tuple(logits.shape) == (m, LOGIT_STRIDE)
    assert contiguous_m % (16 * wmma_rep) == 0
    dev = hidden.device
    numel = m * SLOTS
    # Padded like the Gluon router's ids, for consumers that read whole 1024 blocks.
    ids = torch.empty(-(-numel // 1024) * 1024, dtype=torch.int32, device=dev)
    wts = torch.empty((m, SLOTS), dtype=torch.float32, device=dev)
    pb = feat_dim if quant_mode == "fp8" else feat_dim // 2
    payload = torch.empty((1, contiguous_m, pb), dtype=torch.uint8, device=dev)
    scale = torch.empty(
        (1, contiguous_m // wmma_rep, feat_dim // 32 * wmma_rep),
        dtype=torch.uint8,
        device=dev,
    )
    psum = torch.empty(EXPERTS, dtype=torch.int32, device=dev)
    rows_out = torch.empty(numel, dtype=torch.int32, device=dev)
    upw, bpc, clusters, redundant, route_iters, mask_dwords = frontend_launch_shape(
        m, _quant_layout(feat_dim, quant_mode, wmma_rep).block_iters
    )
    ids_scr = torch.empty(
        max(clusters - 1, 1) * numel if not redundant else 1,
        dtype=torch.int32,
        device=dev,
    )
    _run_compiled(
        build_qwen38_moe_frontend_module(
            feat_dim, wmma_rep, quant_mode, upw, redundant, route_iters, mask_dwords
        ),
        ptr_arg(logits),
        ptr_arg(hidden),
        ptr_arg(ids),
        ptr_arg(wts),
        ptr_arg(payload),
        ptr_arg(scale),
        ptr_arg(psum),
        ptr_arg(rows_out),
        ptr_arg(ids_scr),
        m,
        align,
        float(shared_scale),
        bpc,
        clusters * bpc,
        current_stream_arg(),
    )
    return dict(
        kind="fe",
        topk_ids=ids[:numel].view(m, SLOTS),
        topk_weights=wts,
        payload=payload,
        scale=scale,
        psum=psum,
        rows_out=rows_out,
        hidden_ptr=hidden.data_ptr(),
        wmma_rep=wmma_rep,
        align=align,
        contiguous_m=contiguous_m,
        experts=EXPERTS,
    )
