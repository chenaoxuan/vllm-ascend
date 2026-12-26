"""Tree-aware GDN RecoverSSM reference kernels.

This module adapts the linear RecoverSSM state update to the draft-tree
metadata used by ``tree261113-rebase``. It reads the committed checkpoint and
materializes every verified node directly into its state page, so the accepted
state is already available when the tree step completes.

The verifier caches the compiled kernel and uses the raw triton-ascend
launcher, with the ordinary Triton launcher as a compatibility fallback.

Layouts
--------
* q/k: ``[T, HK, K]``; v: ``[T, HV, V]``; output: ``[T, HV, V]``
* checkpoint_state: ``[P, HV, V, K]`` (BF16 or FP32)
* query_start_loc: cumulative offsets ``[R + 1]``
* root_state_indices: checkpoint page for each request ``[R]``
* parent_slots: local parent slot table ``[R, S]``; root is ``-1`` and every
  non-root parent is smaller than its child slot

The tree builder may retain its existing ``[base, len_0, ...]`` convention.
Convert it to cumulative offsets before calling this module. Tree node ids are
1-based, with slot 0 as the root.
"""

from __future__ import annotations

import os
import torch
from vllm.triton_utils import tl, triton


_VERIFY_CACHE = {}
_VERIFY_RAW_STATUS = {}
_RAW_STREAM_FN = None
_VERIFY_LOGGED = False


def _raw_stream(device):
    global _RAW_STREAM_FN
    if _RAW_STREAM_FN is None:
        try:
            from torch_npu._C import _npu_getCurrentRawStreamNoWait as fn
        except ImportError:
            from torch_npu._C import _npu_getCurrentRawStream as fn
        _RAW_STREAM_FN = fn
    return _RAW_STREAM_FN(device)


@triton.jit
def _tree_recover_verify_kernel(
    A_log_ptr,
    a_ptr,
    b_ptr,
    dt_bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    state_ptr,
    state_page_ptr,
    query_start_ptr,
    root_index_ptr,
    parent_ptr,
    token_index_ptr,
    output_index_ptr,
    out_ptr,
    scale,
    softplus_beta,
    softplus_threshold,
    stride_a_token,
    stride_a_head,
    stride_b_token,
    stride_b_head,
    stride_q_token,
    stride_q_head,
    stride_k_token,
    stride_k_head,
    stride_v_token,
    stride_v_head,
    stride_state_page,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_state_table_row,
    stride_state_table_slot,
    stride_out_token,
    stride_out_head,
    stride_parent_row,
    stride_token_index,
    stride_output_index,
    num_key_heads: tl.constexpr,
    num_value_heads: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    MAX_S: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    HAS_INDICES: tl.constexpr,
):
    """Verify one request and emit records indexed by local tree slot."""
    pid_v = tl.program_id(0)
    head = tl.program_id(1)
    row = tl.program_id(2)
    start = tl.load(query_start_ptr + row)
    end = tl.load(query_start_ptr + row + 1)
    root_page = tl.load(root_index_ptr + row).to(tl.int64)

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_state = mask_v[:, None] & mask_k[None, :]
    state_offsets = (
        head * stride_state_head
        + offs_v[:, None] * stride_state_v
        + offs_k[None, :] * stride_state_k
    )
    page_base = state_ptr + root_page * stride_state_page
    state = tl.load(
        page_base + state_offsets,
        mask=mask_state,
        other=0.0,
    ).to(tl.float32)
    # A continuation consumes the previous output state. For a sibling or a
    # deeper branch, reload the materialized parent page.
    prev_output_page = root_page
    key_head = head // (num_value_heads // num_key_heads)

    # Match the d354 tree kernel's dynamic row loop. Short rows avoid masked
    # work for the unused tail of the captured tree width.
    for local_slot in range(0, end - start):
        live = local_slot < (end - start)
        token_cell = start + local_slot
        if HAS_INDICES:
            src = tl.load(token_index_ptr + token_cell * stride_token_index).to(tl.int64)
            dst = tl.load(output_index_ptr + token_cell * stride_output_index).to(tl.int64)
        else:
            src = token_cell.to(tl.int64)
            dst = token_cell.to(tl.int64)
        # parent_ptr carries graph-stable parent page IDs from the normal GDN metadata.
        # The metadata tables are packed token-major.  ``query_start_ptr``
        # gives the global token offset of this row, so index both tables by
        # that offset instead of by the padded row stride.  The latter aliases
        # the next row whenever a request verifies fewer than ``MAX_S`` tokens.
        table_offset = token_cell * stride_state_table_slot
        parent_page = tl.load(parent_ptr + table_offset).to(tl.int64)
        continuation = parent_page == prev_output_page
        if live & (~continuation):
            parent_base = state_ptr + parent_page * stride_state_page
            state = tl.load(
                parent_base + state_offsets,
                mask=mask_state,
                other=0.0,
            ).to(tl.float32)

        q = tl.load(
            q_ptr + src * stride_q_token + key_head * stride_q_head + offs_k,
            mask=mask_k & live,
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + src * stride_k_token + key_head * stride_k_head + offs_k,
            mask=mask_k & live,
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            v_ptr + src * stride_v_token + head * stride_v_head + offs_v,
            mask=mask_v & live,
            other=0.0,
        ).to(tl.float32)
        if USE_QK_L2NORM:
            # Match the ordinary GDN path: l2norm_fwd writes the normalized
            # vectors back in the input (BF16) dtype before recurrent math.
            q = (q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)).to(q_ptr.dtype.element_ty).to(tl.float32)
            k = (k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)).to(k_ptr.dtype.element_ty).to(tl.float32)
        # ``g`` and ``beta`` are produced once by fused_gdn_gating before the
        # speculative split. Reuse those tensors here.
        decay = tl.exp(tl.load(a_ptr + src * stride_a_token + head * stride_a_head).to(tl.float32))
        beta = tl.load(b_ptr + src * stride_b_token + head * stride_b_head).to(tl.float32)
        decayed_state = state * decay
        correction = (v - tl.sum(decayed_state * k[None, :], axis=1)) * beta
        state = decayed_state + correction[:, None] * k[None, :]
        output = tl.sum(state * (q * scale)[None, :], axis=1)
        tl.store(
            out_ptr + dst * stride_out_token + head * stride_out_head + offs_v,
            output,
            mask=mask_v & live,
        )

        state_page = tl.load(state_page_ptr + table_offset).to(tl.int64)
        state_base = state_ptr + state_page * stride_state_page
        tl.store(state_base + state_offsets, state, mask=mask_state & live)
        prev_output_page = tl.where(live, state_page, prev_output_page)


def tree_recoverssm_verify(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    state_pages: torch.Tensor,
    query_start_loc: torch.Tensor,
    root_state_indices: torch.Tensor,
    parent_slots: torch.Tensor,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    token_indices: torch.Tensor | None = None,
    out_indices: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Tree verification; checkpoint pages are read-only and records are per slot."""
    global _VERIFY_LOGGED
    if not _VERIFY_LOGGED:
        _VERIFY_LOGGED = True
        import logging

        logging.getLogger("vllm.recover_ssm").info(
            "tree_recoverssm_verify first call: rows=%d slots=%d tokens=%d",
            parent_slots.shape[0],
            parent_slots.shape[1],
            q.shape[0],
        )
    if q.ndim != 3 or k.shape != q.shape or v.ndim != 3:
        raise ValueError("q/k/v must be [T,HK,K], [T,HK,K], [T,HV,V]")
    tokens, hk, dk = q.shape
    _, hv, dv = v.shape
    rows, max_s = parent_slots.shape
    if query_start_loc.shape != (rows + 1,) or root_state_indices.numel() != rows:
        raise ValueError("tree row metadata has incompatible shape")
    if state_pages.shape != (rows, max_s):
        raise ValueError("state_pages must be [R,S]")
    if checkpoint_state.shape[1:] != (hv, dv, dk):
        raise ValueError("checkpoint_state must be [P,HV,V,K]")
    if scale is None:
        scale = dk**-0.5
    if out is None:
        out = torch.empty((tokens, hv, dv), dtype=v.dtype, device=v.device)
    has_indices = token_indices is not None or out_indices is not None
    if has_indices and (token_indices is None or out_indices is None):
        raise ValueError("token_indices and out_indices must be provided together")
    # A single state tile fits the full captured graph at the wider tile size.
    block_v_limit = int(os.getenv("RECOVERSSM_BLOCK_V", "64"))
    block_v = min(triton.next_power_of_2(dv), block_v_limit)
    grid = (triton.cdiv(dv, block_v), hv, rows)
    dummy = query_start_loc
    args = (
        A_log,
        a.reshape(tokens, hv),
        b.reshape(tokens, hv),
        dt_bias,
        q,
        k,
        v,
        checkpoint_state,
        state_pages,
        query_start_loc,
        root_state_indices,
        parent_slots,
        token_indices if has_indices else dummy,
        out_indices if has_indices else dummy,
        out,
        float(scale),
        softplus_beta,
        softplus_threshold,
        a.stride(-2),
        a.stride(-1),
        b.stride(-2),
        b.stride(-1),
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        checkpoint_state.stride(0),
        checkpoint_state.stride(1),
        checkpoint_state.stride(2),
        checkpoint_state.stride(3),
        state_pages.stride(0),
        state_pages.stride(1),
        out.stride(0),
        out.stride(1),
        parent_slots.stride(0),
        token_indices.stride(0) if has_indices else 1,
        out_indices.stride(0) if has_indices else 1,
    )
    constexpr = dict(
        num_key_heads=hk,
        num_value_heads=hv,
        K=dk,
        V=dv,
        MAX_S=max_s,
        BK=triton.next_power_of_2(dk),
        BV=block_v,
        USE_QK_L2NORM=use_qk_l2norm_in_kernel,
        HAS_INDICES=has_indices,
    )
    cache_key = (
        tuple(q.shape),
        tuple(v.shape),
        tuple(state_pages.shape),
        q.dtype,
        checkpoint_state.dtype,
        has_indices,
        block_v,
    )
    kernel = _VERIFY_CACHE.get(cache_key)
    if kernel is None:
        kernel = _tree_recover_verify_kernel.warmup(
            *args, grid=grid, num_warps=4, **constexpr
        )
        _VERIFY_CACHE[cache_key] = kernel

    if _VERIFY_RAW_STATUS.get(cache_key, True):
        try:
            kernel.run(
                grid[0],
                grid[1],
                grid[2],
                _raw_stream(torch.npu.current_device()),
                kernel.function,
                kernel.packed_metadata,
                None,
                None,
                None,
                *args,
                *constexpr.values(),
            )
            _VERIFY_RAW_STATUS[cache_key] = True
            return out
        except (TypeError, RuntimeError, AttributeError) as exc:
            print(
                f"[recoverssm] raw launcher fallback: {type(exc).__name__}: {exc}",
                flush=True,
            )
            _VERIFY_RAW_STATUS[cache_key] = False

    _tree_recover_verify_kernel[grid](*args, num_warps=4, **constexpr)
    return out
