# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MoE gather-reduce at prefill sizes: one block per token that covers its whole row.

Same computation, loads and rounding as ``moe_gather_reduce`` (split_k 1, no addend, no
EP token cut)::

    out[t] = sum_k  w(t,k) * grouped_out[topids_to_rows[t,k]]

``moe_gather_reduce`` runs 256-thread blocks and a second grid dimension over the row: at
model_dim 2560 (1280 dwords, 16 B per lane) a token takes one full block and one with 64
of its 256 lanes busy, and both read the token's routes into LDS. Here the block has
``row dwords / VEC`` threads (320 at 2560), so every token is one block and every lane
moves 16 B. The per-element order of the sums is unchanged, so the output is bit-equal.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, ptrtoint, range_constexpr
from flydsl.expr.typing import Int32, T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.kernels_common import format_kernel_name
from aiter.ops.flydsl.kernels.moe_gather_reduce import (
    MAX_GATHER_TOPK,
    _GatherRouteLds,
    _lds_li32,
    _lds_si32,
    _pack_pair_from_f32,
    _unpack_pair_to_f32,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    buf_copy_atom,
    ptr_buf_tensor,
)

VEC = 4
MAX_BLOCK_THREADS = 1024


def row_block_threads(model_dim: int) -> int:
    """Threads of the one block per token, or 0 when the row does not split into whole
    16 B lanes of whole wave32s within one block."""
    out_dwords = model_dim // 2
    if model_dim % 2 or out_dwords % VEC:
        return 0
    threads = out_dwords // VEC
    if threads % 32 or threads > MAX_BLOCK_THREADS:
        return 0
    return threads


@functools.cache
def build_qwen38_prefill_gather_reduce_module(
    model_dim: int, topk: int, out_dtype: str = "bf16", w_dtype: str = "f32"
):
    assert out_dtype in ("bf16", "f16")
    assert w_dtype in ("f32", "bf16", "f16")
    assert 0 < topk <= MAX_GATHER_TOPK
    block_threads = row_block_threads(model_dim)
    assert block_threads > 0, model_dim
    out_dwords = model_dim // 2
    module_name = format_kernel_name(
        f"qwen38_prefill_gather_reduce_{out_dtype}_d{model_dim}_tk{topk}_v{VEC}"
        f"_b{block_threads}_w{w_dtype}"
    )

    @flyc.kernel(name=module_name)
    def qwen38_prefill_gather_reduce_kernel(
        grouped_out_flat: fx.Pointer,
        topids_to_rows: fx.Pointer,
        gather_w: fx.Pointer,
        out: fx.Pointer,
        num_tokens: Int32,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        i32 = T.i32
        w_dt_fx = (
            fx.Float32
            if w_dtype == "f32"
            else (fx.BFloat16 if w_dtype == "bf16" else fx.Float16)
        )
        out_dwords_i32 = fx.Uint32(out_dwords)
        topk_i32 = fx.Uint32(topk)
        vec_i32 = fx.Uint32(VEC)
        bid_i32 = fx.Uint32(bid)
        # The grid is exactly num_tokens blocks; the guard keeps a stray block inert.
        tok_valid = bid_i32 < fx.Uint32(num_tokens)
        if tok_valid:
            rows_t = ptr_buf_tensor(topids_to_rows)
            w_t = ptr_buf_tensor(gather_w, w_dt_fx)
            in_base_i64 = fx.Uint64(ptrtoint(grouped_out_flat))
            map_base = bid_i32 * topk_i32
            out_row_dw_base = bid_i32 * out_dwords_i32

            route_lds = fx.SharedAllocator().allocate(_GatherRouteLds).peek()
            rows_lds = route_lds.rows.ptr
            wbits_lds = route_lds.w_bits.ptr
            tid_u32 = fx.Uint32(tid)
            if tid_u32 < topk_i32:
                map_off = map_base + tid_u32
                # A negative row (no grouped row) gets a zero-length descriptor below.
                row_i32 = fx.Int32(rows_t[map_off])
                _lds_si32(rows_lds, row_i32, tid)
                w_f32 = w_dt_fx(w_t[map_off]).to(fx.Float32)
                _lds_si32(wbits_lds, w_f32.bitcast(fx.Int32), tid)
            gpu.barrier()

            row_bytes_i32 = fx.Int32(out_dwords * 4)

            def _row_weight(k):
                row_i32 = _lds_li32(rows_lds, k)
                w_f32 = _lds_li32(wbits_lds, k).bitcast(fx.Float32)
                return row_i32, w_f32

            # The row is folded into the 64-bit base, so the 32-bit buffer offset
            # stays inside one row however large grouped_out is.
            def _row_rsrc(row_i32):
                mapped = row_i32 >= fx.Int32(0)
                row_u64 = fx.Uint64(mapped.select(row_i32, fx.Int32(0)))
                off_dw = row_u64 * fx.Uint64(out_dwords)
                return buffer_ops.create_buffer_resource_from_addr(
                    in_base_i64 + off_dw * fx.Uint64(4),
                    num_records_bytes=mapped.select(row_bytes_i32, fx.Int32(0)),
                )

            dw_base = tid_u32 * vec_i32
            # Always true for the block size above; kept as the bound of the store.
            dw_valid = dw_base + vec_i32 <= out_dwords_i32
            if dw_valid:
                acc = [fx.Float32(0.0) for _ in range(2 * VEC)]
                vec_atom = buf_copy_atom(VEC * 4)
                out_vec_t = ptr_buf_tensor(out, unit_elems=VEC, unit_stride=1)
                frag = fx.make_fragment_like(fx.slice(out_vec_t, (0, None)))
                for k in range_constexpr(topk):
                    row_i32, w_f32 = _row_weight(k)
                    red = [fx.Float32(0.0) for _ in range(2 * VEC)]
                    raw_vec = fx.Vector(
                        buffer_ops.buffer_load(
                            _row_rsrc(row_i32), dw_base, vec_width=VEC, dtype=i32
                        )
                    )
                    for lane in range_constexpr(VEC):
                        raw_dw = fx.Uint32(raw_vec[lane])
                        lo_f32, hi_f32 = _unpack_pair_to_f32(raw_dw, out_dtype)
                        red[2 * lane] = red[2 * lane] + lo_f32
                        red[2 * lane + 1] = red[2 * lane + 1] + hi_f32
                    for lane in range_constexpr(VEC):
                        acc[2 * lane] = acc[2 * lane] + w_f32 * red[2 * lane]
                        acc[2 * lane + 1] = acc[2 * lane + 1] + w_f32 * red[2 * lane + 1]
                packed = [
                    _pack_pair_from_f32(acc[2 * lane], acc[2 * lane + 1], out_dtype)
                    for lane in range(VEC)
                ]
                fx.memref_store_vec(fx.Vector.from_elements(packed, fx.Uint32), frag)
                fx.copy(
                    vec_atom,
                    frag,
                    fx.slice(out_vec_t, (out_row_dw_base + dw_base, None)),
                )

    @flyc.jit
    def launch_qwen38_prefill_gather_reduce(
        grouped_out_flat: fx.Pointer,
        topids_to_rows: fx.Pointer,
        gather_w: fx.Pointer,
        out: fx.Pointer,
        num_tokens: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        launcher = qwen38_prefill_gather_reduce_kernel(
            grouped_out_flat, topids_to_rows, gather_w, out, num_tokens
        )
        launcher.launch(
            grid=(fx.Int64(num_tokens), 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    launch_qwen38_prefill_gather_reduce.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch_qwen38_prefill_gather_reduce
