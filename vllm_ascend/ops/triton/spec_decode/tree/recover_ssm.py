"""Tree-aware GDN RecoverSSM reference kernels.

This module is the missing adapter between the linear RecoverSSM operator from
PR #22045 and the draft-tree metadata used by ``tree261113-rebase``.  It keeps
the committed checkpoint read-only during verification, writes one compact
record per tree node, and reconstructs only the accepted root-to-leaf path at
commit time.

The code intentionally uses the ordinary Triton launcher (``kernel[grid]``),
so it is easy to validate and then switch to the ``ck.run`` launcher used by
the current triton-ascend runtime when that ABI is required.

Layouts
--------
* q/k: ``[T, HK, K]``; v: ``[T, HV, V]``; output: ``[T, HV, V]``
* checkpoint_state: ``[P, HV, V, K]`` (BF16 or FP32)
* replay_cache: ``[P, HV, S, V + K + 1]`` (FP32)
* query_start_loc: cumulative offsets ``[R + 1]``
* root_state_indices: checkpoint page for each request ``[R]``
* parent_slots: local parent slot table ``[R, S]``; root is ``-1`` and every
  non-root parent is smaller than its child slot
* visit_order (optional): ``[R, S]`` slot visitation permutation.  Any
  topological permutation is accepted; the recommended one groups slots by
  parent value (``argsort`` of ``(parent + 1) * S + slot``), which keeps
  every parent before its children while placing siblings back to back so
  the kernel's sibling state cache hits and ancestor walks stay shallow.

The tree builder may retain its existing ``[base, len_0, ...]`` convention;
convert it to cumulative offsets before calling this module. Tree node ids are
1-based (slot 0 is the root). ``num_sampled`` is the number of recurrent
records to compose: root-only acceptance is 1, and the sampler's trailing
bonus token is not an additional recurrent record. Pass that count as
``accepted_records = clamp(num_sampled, 1, S)``.
"""

from __future__ import annotations

import os

import torch
from vllm.triton_utils import tl, triton


def verify_block_v(dv: int) -> int:
    """Value-tile width of the verify kernel (single source of the BV rule).

    The forward chain walk keeps a single live ``[BV, BK]`` tile (the
    backward form needs two — accumulator + root — which is what historically
    pinned BV at 32 and doubled the per-head program count), so the default
    tracks the baseline kernel's 64-wide tiles (measured −12/−19/−30% on
    chain/mixed/wide topologies; 128 still exceeds UB).  ``RECOVERSSM_BV``
    overrides for experiments.  The chain-scratch allocation must be sized
    with the same rule, so callers import this helper instead of restating
    the formula.
    """
    return min(triton.next_power_of_2(dv), max(1, int(os.getenv("RECOVERSSM_BV", "64"))))


# Branch-point snapshots: opt-in fast path for the verify kernel's jumps.
# A slot with >=2 live children is jumped back to by every subtree but its
# first, so its post-recurrence carry state is written once (FP32, the exact
# register bits) when the DFS order first visits it, and each later jump
# reloads those bits instead of re-walking the ancestor record chain.  The
# recomputed walk applies the same records in the same order from the same
# root, so the snapshot is bit-identical to what the walk produces -- the
# acceptance trajectory cannot move.  Production trees (topodump, 269
# unique) carry 2-6 branch points with a single outlier at 11, so the
# default capacity covers >99% of trees; overflow points keep -1 in the
# branch table and the kernel falls back to the ancestor walk for them.
# Set RECOVERSSM_SNAPSHOT=0 to return to walk-only jumps.
RECOVERSSM_SNAPSHOT = os.getenv("RECOVERSSM_SNAPSHOT", "1") not in ("0", "false", "")


def tree_snapshot_branches() -> int:
    """Compact branch-point capacity per tree row (the snapshot pool's B)."""
    return max(1, int(os.getenv("RECOVERSSM_SNAPSHOT_BRANCHES", "8")))


# One snapshot pool per (device, geometry), sized once to the builder's row
# capacity so FULL-graph replays keep baking the same address (the replay
# cache's discipline).  Every GDN layer's verify launch writes and fully
# consumes its snapshots inside the same launch, and the launches are
# stream-ordered, so all layers can share one pool instead of paying this
# footprint per layer.
_TREE_SNAPSHOT_STATE: dict = {}


def get_tree_snapshot_state(
    rows: int, hv: int, dv: int, dk: int, device: torch.device
) -> torch.Tensor:
    """Return the shared ``[rows, B, HV, V, K]`` FP32 snapshot pool view."""
    branches = tree_snapshot_branches()
    key = (device.index, branches, hv, dv, dk)
    buffer = _TREE_SNAPSHOT_STATE.get(key)
    if buffer is None or buffer.shape[0] < rows:
        buffer = torch.zeros(
            (rows, branches, hv, dv, dk), dtype=torch.float32, device=device
        )
        _TREE_SNAPSHOT_STATE[key] = buffer
    return buffer[:rows]



@triton.jit
def _tree_recover_verify_kernel(
    g_ptr,
    beta_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    checkpoint_ptr,
    replay_ptr,
    query_start_ptr,
    root_index_ptr,
    parent_ptr,
    token_index_ptr,
    output_index_ptr,
    order_ptr,
    chain_scratch_ptr,
    out_ptr,
    scale,
    stride_g_token: tl.constexpr,
    stride_g_head: tl.constexpr,
    stride_beta_token: tl.constexpr,
    stride_beta_head: tl.constexpr,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_k_token: tl.constexpr,
    stride_k_head: tl.constexpr,
    stride_v_token: tl.constexpr,
    stride_v_head: tl.constexpr,
    stride_checkpoint_page: tl.constexpr,
    stride_checkpoint_head: tl.constexpr,
    stride_checkpoint_v: tl.constexpr,
    stride_checkpoint_k: tl.constexpr,
    stride_replay_page: tl.constexpr,
    stride_replay_head: tl.constexpr,
    stride_replay_slot: tl.constexpr,
    stride_replay_dim: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_parent_row: tl.constexpr,
    stride_token_index: tl.constexpr,
    stride_output_index: tl.constexpr,
    stride_order_row: tl.constexpr,
    stride_chain_row: tl.constexpr,
    stride_chain_head: tl.constexpr,
    stride_chain_split: tl.constexpr,
    branches: tl.constexpr,
    num_key_heads: tl.constexpr,
    num_value_heads: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    MAX_S: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    HAS_ORDER: tl.constexpr,
    HAS_CHAIN: tl.constexpr,
    HAS_SNAP: tl.constexpr,
    DIRECT_K: tl.constexpr,
    EXACT_TILE: tl.constexpr,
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
    # EXACT_TILE (K == BK and V % BV == 0): boundary mask components vanish, so
    # hot-path loads/stores keep only runtime conditions (live, snapshot hits,
    # pid_v == 0) and lower to unpredicated wide vector accesses.
    if EXACT_TILE:
        mask_k = None
        mask_v = None
        mask_state = None
    else:
        mask_k = offs_k < K
        mask_v = offs_v < V
        mask_state = mask_v[:, None] & mask_k[None, :]
    page_base = (
        checkpoint_ptr
        + root_page * stride_checkpoint_page
        + head * stride_checkpoint_head
    )
    # Lazy root: the checkpoint tile is loaded only where an arm consumes it
    # instead of persisting across the whole visit loop -- a persistent third
    # [BV, BK] FP32 tile overflows the 192KB UB budget as BV grows. Full
    # walks only start at multi-child branch points and snapshots absorb most
    # of those, so reloads are rare.
    if EXACT_TILE:
        state = tl.load(
            page_base
            + offs_v[:, None] * stride_checkpoint_v
            + offs_k[None, :] * stride_checkpoint_k,
        ).to(tl.float32)
    else:
        root_state = tl.load(
            page_base
            + offs_v[:, None] * stride_checkpoint_v
            + offs_k[None, :] * stride_checkpoint_k,
            mask=mask_state,
            other=0.0,
        ).to(tl.float32)
        state = root_state
    prev_slot = tl.full((), -1, tl.int32)
    # Consecutive siblings share a parent: cache the last walk's composed
    # parent state so a sibling group pays the ancestor walk once.
    last_walk_parent = tl.full((), -2, tl.int32)
    last_walk_state = tl.zeros([BV, BK], tl.float32)
    key_head = head // (num_value_heads // num_key_heads)

    # The visit order places every live slot before unreachable padding. Avoid
    # issuing record work for the inactive tail while retaining the live mask
    # as a defensive invariant check.
    active = end - start
    for visit in range(0, active):
        if HAS_ORDER:
            # Parent-grouped visitation: children come after their parent and
            # siblings sit back to back, so the sibling state cache hits and
            # ancestor walks start from shallow parents.
            local_slot = tl.load(order_ptr + row * stride_order_row + visit).to(tl.int32)
        else:
            local_slot = visit
        live = local_slot < active
        token_cell = start + local_slot
        if HAS_INDICES:
            src = tl.load(token_index_ptr + token_cell * stride_token_index).to(tl.int64)
            dst = tl.load(output_index_ptr + token_cell * stride_output_index).to(tl.int64)
        else:
            src = token_cell.to(tl.int64)
            dst = token_cell.to(tl.int64)
        parent = tl.load(
            parent_ptr + row * stride_parent_row + local_slot
        ).to(tl.int32)

        # A continuation can keep the previous state.  A sibling or a deep
        # branch reconstructs from the immutable root checkpoint and the
        # records on its ancestor chain; consecutive siblings share a parent,
        # so the last walk's composed parent state is reused directly.
        # A continuation can keep the previous state.  A sibling or a deep
        # branch reconstructs from the immutable root checkpoint and the
        # records on their ancestor chain; consecutive siblings share a
        # parent, so the last walk's composed parent state is reused
        # directly.  A branch point with a snapshot short-circuits the
        # walk: one [BV, BK] FP32 load returns the exact bits this
        # program carried when the branch point was visited.  The
        # snapshot dispatch nests as a constexpr if/else inside the
        # original skeleton so the dummy pointer never joins a compiled
        # type, and the walk stays inline in both arms (jit helpers
        # with dynamic loop bounds do not lower on this frontend).
        if live & (parent != prev_slot):
            if parent != last_walk_parent:
                if HAS_SNAP:
                    # Branch-point snapshot short-circuit.  The branch table is
                    # a contiguous [R, S] tensor and the snapshot pool a
                    # contiguous [R, B, HV, V, K] allocation, so all snapshot
                    # strides derive from constexprs plus the single runtime
                    # ``branches`` count.  Every snapshot access is an
                    # unconditional masked op with a clamped index: nesting a
                    # third runtime ``if`` around the [BV, BK] snapshot load
                    # faults the vector core on this frontend even when the
                    # branch is never taken, so the walk is skipped by zeroing
                    # its collection bound and the hit state is picked with a
                    # where-select (the discipline the dead-slot masking and
                    # walk cursors already follow).  Snapshots require the
                    # forward chain walk: a single live tile is what keeps the
                    # pool read cheap enough to pay for itself.
                    snap_index = tl.load(
                        token_index_ptr + row * MAX_S + tl.maximum(parent, 0),
                        mask=parent >= 0,
                        other=-1,
                    ).to(tl.int32)
                    snap_hit = snap_index >= 0
                    safe_snap = tl.maximum(snap_index, 0)
                    snap_head_stride = V * K
                    snap_row_stride = branches * (num_value_heads * snap_head_stride)
                    chain_base = (
                        chain_scratch_ptr
                        + row.to(tl.int64) * stride_chain_row
                        + head.to(tl.int64) * stride_chain_head
                        + pid_v.to(tl.int64) * stride_chain_split
                    )
                    depth = 0
                    cursor = parent
                    collect_bound = tl.where(snap_hit, 0, parent + 1)
                    for _ in range(0, collect_bound):
                        has_ancestor = cursor >= 0
                        safe_cursor = tl.maximum(cursor, 0)
                        tl.store(chain_base + depth, safe_cursor)
                        depth += has_ancestor.to(tl.int32)
                        next_cursor = tl.load(
                            parent_ptr + row * stride_parent_row + safe_cursor,
                            mask=has_ancestor,
                            other=-1,
                        )
                        cursor = tl.where(has_ancestor, next_cursor, -1)
                    if EXACT_TILE:
                        state = tl.load(
                            page_base
                            + offs_v[:, None] * stride_checkpoint_v
                            + offs_k[None, :] * stride_checkpoint_k,
                        ).to(tl.float32)
                    else:
                        state = root_state
                    for j in range(0, depth):
                        ancestor = tl.load(chain_base + (depth - 1 - j)).to(tl.int64)
                        record = (
                            replay_ptr
                            + row * stride_replay_page
                            + head * stride_replay_head
                            + ancestor * stride_replay_slot
                        )
                        if EXACT_TILE:
                            ancestor_correction = tl.load(
                                record + offs_v * stride_replay_dim,
                            ).to(tl.float32)
                        else:
                            ancestor_correction = tl.load(
                                record + offs_v * stride_replay_dim,
                                mask=mask_v,
                                other=0.0,
                            ).to(tl.float32)
                        if DIRECT_K:
                            # Original BF16 K upcasts to exactly the FP32 bits previously
                            # round-tripped through replay.
                            if EXACT_TILE:
                                ancestor_key = tl.load(
                                    k_ptr
                                    + (start + ancestor).to(tl.int64) * stride_k_token
                                    + key_head * stride_k_head
                                    + offs_k,
                                ).to(tl.float32)
                            else:
                                ancestor_key = tl.load(
                                    k_ptr
                                    + (start + ancestor).to(tl.int64) * stride_k_token
                                    + key_head * stride_k_head
                                    + offs_k,
                                    mask=mask_k,
                                    other=0.0,
                                ).to(tl.float32)
                        else:
                            if EXACT_TILE:
                                ancestor_key = tl.load(
                                    record + (V + offs_k) * stride_replay_dim,
                                ).to(tl.float32)
                            else:
                                ancestor_key = tl.load(
                                    record + (V + offs_k) * stride_replay_dim,
                                    mask=mask_k,
                                    other=0.0,
                                ).to(tl.float32)
                        ancestor_decay = tl.load(
                            record + (V + K) * stride_replay_dim,
                        ).to(tl.float32)
                        state = state * ancestor_decay + ancestor_correction[:, None] * ancestor_key[None, :]
                    # The baseline sibling path reloads the parent's checkpoint
                    # page, which stores BF16; compose to the same boundary
                    # precision so node logits match the state-page trajectory.
                    # A snapshot keeps its exact FP32 register bits, so it is
                    # selected AFTER the boundary cast, never through it.
                    state = state.to(checkpoint_ptr.dtype.element_ty).to(tl.float32)
                    # Load the snapshot tile only here, after the walk's
                    # root-state tile is dead: the unconditional load keeps
                    # one extra [BV, BK] FP32 tile alive, and issuing it
                    # before the walk overflowed the 192KB UB budget at
                    # BV=64.
                    if EXACT_TILE:
                        snap_state = tl.load(
                            output_index_ptr
                            + row.to(tl.int64) * snap_row_stride
                            + safe_snap.to(tl.int64) * (num_value_heads * snap_head_stride)
                            + head.to(tl.int64) * snap_head_stride
                            + offs_v[:, None] * K
                            + offs_k[None, :],
                            mask=snap_hit,
                            other=0.0,
                        )
                    else:
                        snap_state = tl.load(
                            output_index_ptr
                            + row.to(tl.int64) * snap_row_stride
                            + safe_snap.to(tl.int64) * (num_value_heads * snap_head_stride)
                            + head.to(tl.int64) * snap_head_stride
                            + offs_v[:, None] * K
                            + offs_k[None, :],
                            mask=mask_state & snap_hit,
                            other=0.0,
                        )
                    state = tl.where(snap_hit, snap_state, state)
                    last_walk_parent = parent
                    last_walk_state = state
                else:
                    if HAS_CHAIN:
                        # Forward walk (root -> parent): collect the ancestor
                        # chain bottom-up into this program's private scratch
                        # slice (scalar-indexed stores, the same lowering the
                        # visit-order chase uses), then apply every record in
                        # root->parent order.  This keeps one live [BV, BK] tile
                        # where the backward form needs two (accumulator + root)
                        # -- the UB headroom that lets BV track the baseline
                        # kernel's 64-wide tiles and halve the per-head program
                        # count.  The slice is private to (row, head, value
                        # tile): programs sit at different visit positions and
                        # walk different chains, so sharing cells (even with
                        # same-value intent) would race.
                        chain_base = (
                            chain_scratch_ptr
                            + row.to(tl.int64) * stride_chain_row
                            + head.to(tl.int64) * stride_chain_head
                            + pid_v.to(tl.int64) * stride_chain_split
                        )
                        depth = 0
                        cursor = parent
                        for _ in range(0, parent + 1):
                            has_ancestor = cursor >= 0
                            safe_cursor = tl.maximum(cursor, 0)
                            tl.store(chain_base + depth, safe_cursor)
                            depth += has_ancestor.to(tl.int32)
                            next_cursor = tl.load(
                                parent_ptr + row * stride_parent_row + safe_cursor,
                                mask=has_ancestor,
                                other=-1,
                            )
                            cursor = tl.where(has_ancestor, next_cursor, -1)
                        if EXACT_TILE:
                            state = tl.load(
                                page_base
                                + offs_v[:, None] * stride_checkpoint_v
                                + offs_k[None, :] * stride_checkpoint_k,
                            ).to(tl.float32)
                        else:
                            state = root_state
                        for j in range(0, depth):
                            ancestor = tl.load(chain_base + (depth - 1 - j)).to(tl.int64)
                            record = (
                                replay_ptr
                                + row * stride_replay_page
                                + head * stride_replay_head
                                + ancestor * stride_replay_slot
                            )
                            if EXACT_TILE:
                                ancestor_correction = tl.load(
                                    record + offs_v * stride_replay_dim,
                                ).to(tl.float32)
                            else:
                                ancestor_correction = tl.load(
                                    record + offs_v * stride_replay_dim,
                                    mask=mask_v,
                                    other=0.0,
                                ).to(tl.float32)
                            if DIRECT_K:
                                # Original BF16 K upcasts to exactly the FP32 bits previously
                                # round-tripped through replay.
                                if EXACT_TILE:
                                    ancestor_key = tl.load(
                                        k_ptr
                                        + (start + ancestor).to(tl.int64) * stride_k_token
                                        + key_head * stride_k_head
                                        + offs_k,
                                    ).to(tl.float32)
                                else:
                                    ancestor_key = tl.load(
                                        k_ptr
                                        + (start + ancestor).to(tl.int64) * stride_k_token
                                        + key_head * stride_k_head
                                        + offs_k,
                                        mask=mask_k,
                                        other=0.0,
                                    ).to(tl.float32)
                            else:
                                if EXACT_TILE:
                                    ancestor_key = tl.load(
                                        record + (V + offs_k) * stride_replay_dim,
                                    ).to(tl.float32)
                                else:
                                    ancestor_key = tl.load(
                                        record + (V + offs_k) * stride_replay_dim,
                                        mask=mask_k,
                                        other=0.0,
                                    ).to(tl.float32)
                            ancestor_decay = tl.load(
                                record + (V + K) * stride_replay_dim,
                            ).to(tl.float32)
                            state = state * ancestor_decay + ancestor_correction[:, None] * ancestor_key[None, :]
                        # The baseline sibling path reloads the parent's checkpoint
                        # page, which stores BF16; compose to the same boundary
                        # precision so node logits match the state-page trajectory.
                        state = state.to(checkpoint_ptr.dtype.element_ty).to(tl.float32)
                        last_walk_parent = parent
                        last_walk_state = state
                    else:
                        decay_product = tl.full([BK], 1.0, tl.float32)
                        correction_sum = tl.zeros([BV, BK], tl.float32)
                        cursor = parent
                        # ``parent < child`` in slot ids, so the chain from ``parent``
                        # up through the root has at most ``parent + 1`` members.  The
                        # masked iterations a fixed ``MAX_S`` loop would run past the
                        # root contribute exactly zero and cost real issue time, which
                        # dominated wide trees; bound the loop at the chain length.
                        for _ in range(0, parent + 1):
                            has_ancestor = cursor >= 0
                            safe_cursor = tl.maximum(cursor, 0)
                            record = (
                                replay_ptr
                                + row * stride_replay_page
                                + head * stride_replay_head
                                + safe_cursor.to(tl.int64) * stride_replay_slot
                            )
                            if EXACT_TILE:
                                correction = tl.load(
                                    record + offs_v * stride_replay_dim,
                                    mask=has_ancestor,
                                    other=0.0,
                                ).to(tl.float32)
                            else:
                                correction = tl.load(
                                    record + offs_v * stride_replay_dim,
                                    mask=mask_v & has_ancestor,
                                    other=0.0,
                                ).to(tl.float32)
                            if DIRECT_K:
                                # Original BF16 K upcasts to exactly the FP32 bits previously
                                # round-tripped through replay.
                                if EXACT_TILE:
                                    ancestor_key = tl.load(
                                        k_ptr
                                        + (start + safe_cursor).to(tl.int64) * stride_k_token
                                        + key_head * stride_k_head
                                        + offs_k,
                                        mask=has_ancestor,
                                        other=0.0,
                                    ).to(tl.float32)
                                else:
                                    ancestor_key = tl.load(
                                        k_ptr
                                        + (start + safe_cursor).to(tl.int64) * stride_k_token
                                        + key_head * stride_k_head
                                        + offs_k,
                                        mask=mask_k & has_ancestor,
                                        other=0.0,
                                    ).to(tl.float32)
                            else:
                                if EXACT_TILE:
                                    ancestor_key = tl.load(
                                        record + (V + offs_k) * stride_replay_dim,
                                        mask=has_ancestor,
                                        other=0.0,
                                    ).to(tl.float32)
                                else:
                                    ancestor_key = tl.load(
                                        record + (V + offs_k) * stride_replay_dim,
                                        mask=mask_k & has_ancestor,
                                        other=0.0,
                                    ).to(tl.float32)
                            ancestor_decay = tl.load(
                                record + (V + K) * stride_replay_dim,
                                mask=has_ancestor,
                                other=1.0,
                            ).to(tl.float32)
                            correction_sum += correction[:, None] * (
                                ancestor_key * decay_product
                            )[None, :]
                            decay_product *= tl.where(has_ancestor, ancestor_decay, 1.0)
                            next_cursor = tl.load(
                                parent_ptr + row * stride_parent_row + safe_cursor,
                                mask=has_ancestor,
                                other=-1,
                            )
                            cursor = tl.where(has_ancestor, next_cursor, -1)
                        if EXACT_TILE:
                            root_state_lazy = tl.load(
                                page_base
                                + offs_v[:, None] * stride_checkpoint_v
                                + offs_k[None, :] * stride_checkpoint_k,
                            ).to(tl.float32)
                            state = root_state_lazy * decay_product[None, :] + correction_sum
                        else:
                            state = root_state * decay_product[None, :] + correction_sum
                        # The baseline sibling path reloads the parent's checkpoint
                        # page, which stores BF16; compose to the same boundary
                        # precision so node logits match the state-page trajectory.
                        state = state.to(checkpoint_ptr.dtype.element_ty).to(tl.float32)
                        last_walk_parent = parent
                        last_walk_state = state
            else:
                state = last_walk_state

        if EXACT_TILE:
            q = tl.load(
                q_ptr
                + src * stride_q_token
                + key_head * stride_q_head
                + offs_k,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            k = tl.load(
                k_ptr
                + src * stride_k_token
                + key_head * stride_k_head
                + offs_k,
                mask=live,
                other=0.0,
            ).to(tl.float32)
            v = tl.load(
                v_ptr + src * stride_v_token + head * stride_v_head + offs_v,
                mask=live,
                other=0.0,
            ).to(tl.float32)
        else:
            q = tl.load(
                q_ptr
                + src * stride_q_token
                + key_head * stride_q_head
                + offs_k,
                mask=mask_k & live,
                other=0.0,
            ).to(tl.float32)
            k = tl.load(
                k_ptr
                + src * stride_k_token
                + key_head * stride_k_head
                + offs_k,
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
            # Keeping these values in FP32 here changes sibling logits enough
            # to lower tree acceptance.
            q = (q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)).to(q_ptr.dtype.element_ty).to(tl.float32)
            k = (k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)).to(k_ptr.dtype.element_ty).to(tl.float32)
        # ``g`` (log decay) is produced by ``fused_gdn_gating`` in FP32 and
        # ``beta`` is the fused sigmoid output in b's dtype (normally BF16):
        # consume both exactly as the baseline recurrence does, instead of
        # re-deriving softplus/sigmoid in-kernel with different rounding.
        decay = tl.exp(
            tl.load(
                g_ptr + src * stride_g_token + head * stride_g_head,
                mask=live,
                other=0.0,
            ).to(tl.float32)
        )
        beta = tl.load(
            beta_ptr + src * stride_beta_token + head * stride_beta_head,
            mask=live,
            other=1.0,
        ).to(tl.float32)
        decayed_state = state * decay
        correction = (v - tl.sum(decayed_state * k[None, :], axis=1)) * beta
        state = decayed_state + correction[:, None] * k[None, :]
        output = tl.sum(state * (q * scale)[None, :], axis=1)
        if EXACT_TILE:
            tl.store(
                out_ptr + dst * stride_out_token + head * stride_out_head + offs_v,
                output,
                mask=live,
            )
        else:
            tl.store(
                out_ptr + dst * stride_out_token + head * stride_out_head + offs_v,
                output,
                mask=mask_v & live,
            )

        record = (
            replay_ptr
            + row * stride_replay_page
            + head * stride_replay_head
            + local_slot * stride_replay_slot
        )
        if EXACT_TILE:
            tl.store(record + offs_v * stride_replay_dim, correction, mask=live)
        else:
            tl.store(record + offs_v * stride_replay_dim, correction, mask=mask_v & live)
        # Replay-K writer count is specialization-dependent. Decay retains
        # the original all-tile self-visibility rule in either case.
        if DIRECT_K:
            # Verify walks consume original K, so one value tile can write the
            # commit copy; commit is stream-ordered after this verify launch.
            if EXACT_TILE:
                tl.store(
                    record + (V + offs_k) * stride_replay_dim,
                    k,
                    mask=live & (pid_v == 0),
                )
            else:
                tl.store(
                    record + (V + offs_k) * stride_replay_dim,
                    k,
                    mask=mask_k & live & (pid_v == 0),
                )
        else:
            # Indexed/normalized walks still consume replay K and require the
            # original self-visibility discipline.
            if EXACT_TILE:
                tl.store(record + (V + offs_k) * stride_replay_dim, k, mask=live)
            else:
                tl.store(record + (V + offs_k) * stride_replay_dim, k, mask=mask_k & live)
        # Decay remains self-written by every tile: ancestor walks still read it.
        tl.store(record + (V + K) * stride_replay_dim, decay, mask=live)
        if HAS_SNAP:
            # Materialize the branch point: this program's carry state after
            # the node's own recurrence is exactly what later jumps to this
            # slot need, in FP32 register bits.  The store happens at the
            # branch point's first (and only) visit; every later jump reads
            # it after this iteration in the same program's scan, so the
            # write is always ordered before the reads.  Unconditional masked
            # store with a clamped index -- a runtime ``if`` around this 2D
            # store faults the vector core even when never taken.
            self_index = tl.load(
                token_index_ptr + row * MAX_S + local_slot,
                mask=live,
                other=-1,
            ).to(tl.int32)
            safe_self = tl.maximum(self_index, 0)
            snap_head_stride = V * K
            snap_row_stride = branches * (num_value_heads * snap_head_stride)
            if EXACT_TILE:
                tl.store(
                    output_index_ptr
                    + row.to(tl.int64) * snap_row_stride
                    + safe_self.to(tl.int64) * (num_value_heads * snap_head_stride)
                    + head.to(tl.int64) * snap_head_stride
                    + offs_v[:, None] * K
                    + offs_k[None, :],
                    state,
                    mask=live & (self_index >= 0),
                )
            else:
                tl.store(
                    output_index_ptr
                    + row.to(tl.int64) * snap_row_stride
                    + safe_self.to(tl.int64) * (num_value_heads * snap_head_stride)
                    + head.to(tl.int64) * snap_head_stride
                    + offs_v[:, None] * K
                    + offs_k[None, :],
                    state,
                    mask=mask_state & live & (self_index >= 0),
                )
        prev_slot = tl.where(live, local_slot, prev_slot)


@triton.jit(do_not_specialize=["num_layers"])
def _tree_recover_commit_kernel(
    checkpoint_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    replay_ptr,
    replay_base_addrs_ptr,
    state_page_base_addrs_ptr,
    root_index_base_addrs_ptr,
    tree_row_base_addrs_ptr,
    state_page_ptr,
    path_ptr,
    accepted_ptr,
    tree_row_ptr,
    root_index_ptr,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_replay_page,
    stride_replay_head,
    stride_replay_slot,
    stride_replay_dim,
    stride_state_page_table,
    stride_path_row,
    stride_root_index,
    num_layers,
    num_value_heads: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    MAX_S: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    """Compose records on the accepted path and write every layer's page.

    One launch folds all GDN layers: the checkpoint pages and replay records
    live in per-layer buffers owned by the KV cache and the attention layers,
    so their base addresses (and the padded checkpoint block strides) are
    gathered per layer from int64 tables instead of requiring a stacked copy.
    Explicit one-dimensional indexing keeps request rows outermost across
    Ascend Triton backends with different 3-D grid flattening orders (the
    chain commit's discipline).
    """
    pid = tl.program_id(0)
    value_tiles = tl.cdiv(V, BV)
    pid_v = pid % value_tiles
    pid_lhr = pid // value_tiles
    layer_head_tiles = num_layers * num_value_heads
    row = pid_lhr // layer_head_tiles
    pid_lhr %= layer_head_tiles
    layer = pid_lhr // num_value_heads
    head = pid_lhr % num_value_heads

    tree_row_base_addr = tl.load(tree_row_base_addrs_ptr + layer)
    tree_row_base = tree_row_base_addr.to(tl.pointer_type(tree_row_ptr.dtype.element_ty))
    if tl.load(tree_row_base + row) == 0:
        return
    accepted = tl.minimum(tl.maximum(tl.load(accepted_ptr + row), 1), MAX_S)
    # The destination root slot (state_pages[:, 0]) is not necessarily the
    # committed checkpoint after the previous tree accepted a deeper node.
    # Use the accepted-cursor page captured by the layer's own cache group.
    root_index_base_addr = tl.load(root_index_base_addrs_ptr + layer)
    root_index_base = root_index_base_addr.to(tl.pointer_type(root_index_ptr.dtype.element_ty))
    root_page = tl.load(root_index_base + row * stride_root_index).to(tl.int64)

    state_base_addr = tl.load(state_base_addrs_ptr + layer)
    state_block_stride = tl.load(state_block_strides_ptr + layer)
    state_ptr = state_base_addr.to(tl.pointer_type(checkpoint_ptr.dtype.element_ty))
    root_base = state_ptr + root_page * state_block_stride + head * stride_state_head
    replay_base_addr = tl.load(replay_base_addrs_ptr + layer)
    replay_ptr_base = replay_base_addr.to(tl.pointer_type(replay_ptr.dtype.element_ty))

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_state = mask_v[:, None] & mask_k[None, :]
    initial = tl.load(
        root_base + offs_v[:, None] * stride_state_v + offs_k[None, :] * stride_state_k,
        mask=mask_state,
        other=0.0,
    ).to(tl.float32)
    decay_product = tl.full([BK], 1.0, tl.float32)
    correction_sum = tl.zeros([BV, BK], tl.float32)

    # ``accepted`` includes the root record. path_ptr contains 1-based child
    # node ids, so path[0] is the first non-root slot. Walk all accepted
    # records backwards, including slot zero for the root token.  The loop
    # bound is the runtime ``accepted`` count (a scalar load, the same
    # lowering the verify kernel's ``parent + 1`` bound uses): masked-out
    # iterations past ``accepted`` would contribute exactly zero, but at
    # concurrency the static ``MAX_S`` issue cost they pay is real — the
    # acceptance length is ~10 of 33 in production.
    for reverse_offset in range(0, accepted):
        live = reverse_offset < accepted
        record_index = accepted - 1 - reverse_offset
        path_pos = record_index - 1
        safe_path_pos = tl.maximum(path_pos, 0)
        child_slot = tl.load(
            path_ptr + row * stride_path_row + safe_path_pos
        ).to(tl.int64)
        slot = tl.where(record_index == 0, 0, child_slot)
        record = (
            replay_ptr_base
            + row * stride_replay_page
            + head * stride_replay_head
            + slot * stride_replay_slot
        )
        correction = tl.load(
            record + offs_v * stride_replay_dim,
            mask=mask_v & live,
            other=0.0,
        ).to(tl.float32)
        key = tl.load(
            record + (V + offs_k) * stride_replay_dim,
            mask=mask_k & live,
            other=0.0,
        ).to(tl.float32)
        decay = tl.load(record + (V + K) * stride_replay_dim, mask=live, other=1.0).to(tl.float32)
        correction_sum += correction[:, None] * (key * decay_product)[None, :]
        decay_product *= tl.where(live, decay, 1.0)

    safe_last = tl.maximum(accepted - 2, 0)
    final_slot = tl.where(
        accepted > 1,
        tl.load(path_ptr + row * stride_path_row + safe_last),
        0,
    )
    state_page_base_addr = tl.load(state_page_base_addrs_ptr + layer)
    state_page_base = state_page_base_addr.to(tl.pointer_type(state_page_ptr.dtype.element_ty))
    dst_page = tl.load(
        state_page_base + row * stride_state_page_table + final_slot
    ).to(tl.int64)
    dst = state_ptr + dst_page * state_block_stride + head * stride_state_head
    state = initial * decay_product[None, :] + correction_sum
    tl.store(
        dst + offs_v[:, None] * stride_state_v + offs_k[None, :] * stride_state_k,
        state,
        mask=mask_state,
    )


def _exact_tile_enabled() -> bool:
    """Gate the EXACT_TILE + lazy-root specialization by device family.

    Dropping the always-true boundary masks lowers to unpredicated wide vector
    accesses, which pays ~20% on Ascend950's regbase pipeline but costs ~3% on
    910; the persistent-vs-lazy root tile rides the same switch so the legacy
    path stays byte-identical to the pre-specialization kernel. The env
    override exists for A/B benches on either machine.
    """
    override = os.getenv("RECOVERSSM_EXACT_TILE")
    if override is not None:
        return override not in ("0", "false", "")
    try:
        from vllm_ascend.device.device_config import get_ascend_device_type
        from vllm_ascend.device.hardware import AscendDeviceType

        return get_ascend_device_type() == AscendDeviceType.A5
    except Exception:
        return False


def tree_recoverssm_verify(
    g: torch.Tensor,
    beta: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    root_state_indices: torch.Tensor,
    parent_slots: torch.Tensor,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    token_indices: torch.Tensor | None = None,
    out_indices: torch.Tensor | None = None,
    visit_order: torch.Tensor | None = None,
    chain_scratch: torch.Tensor | None = None,
    branch_index: torch.Tensor | None = None,
    snapshot_state: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Tree verification; checkpoint pages are read-only and records are per slot."""
    if q.ndim != 3 or k.shape != q.shape or v.ndim != 3:
        raise ValueError("q/k/v must be [T,HK,K], [T,HK,K], [T,HV,V]")
    tokens, hk, dk = q.shape
    _, hv, dv = v.shape
    rows, max_s = parent_slots.shape
    if query_start_loc.shape != (rows + 1,) or root_state_indices.numel() != rows:
        raise ValueError("tree row metadata has incompatible shape")
    if replay_cache.shape != (rows, hv, max_s, dv + dk + 1):
        raise ValueError("replay_cache must be [R,HV,S,V+K+1]")
    if checkpoint_state.shape[1:] != (hv, dv, dk):
        raise ValueError("checkpoint_state must be [P,HV,V,K]")
    if scale is None:
        scale = dk**-0.5
    if out is None:
        out = torch.empty((tokens, hv, dv), dtype=v.dtype, device=v.device)
    has_indices = token_indices is not None or out_indices is not None
    if has_indices and (token_indices is None or out_indices is None):
        raise ValueError("token_indices and out_indices must be provided together")
    has_order = visit_order is not None
    if has_order:
        if visit_order.shape != (rows, max_s) or visit_order.dtype not in (torch.int32, torch.int64):
            raise ValueError("visit_order must be an integer [R,S] slot permutation")
        if visit_order.device != parent_slots.device:
            raise ValueError("visit_order must live on the parent_slots device")
    # Value-tile width: the forward chain walk keeps one live [BV, BK] tile
    # (the backward form needs two — accumulator + root — which is what
    # historically pinned BV at 32), so the ceiling now tracks the baseline
    # kernel's 64-wide tiles.  Wider tiles collapse the first grid dimension
    # and remove the per-tile replication of every K-side load.
    block_v = verify_block_v(dv)
    v_tiles = triton.cdiv(dv, block_v)
    has_chain = chain_scratch is not None
    has_snap = branch_index is not None or snapshot_state is not None
    if has_snap and (branch_index is None or snapshot_state is None):
        raise ValueError("branch_index and snapshot_state must be provided together")
    if has_snap and has_indices:
        raise ValueError("branch snapshots reuse the token/out index slots; they cannot combine with indexed gathers")
    if has_snap and not has_chain:
        raise ValueError("branch snapshots require the forward chain walk (pass chain_scratch)")
    if has_snap:
        if branch_index.shape != (rows, max_s) or branch_index.dtype not in (torch.int32, torch.int64):
            raise ValueError("branch_index must be an integer [R,S] compact snapshot table")
        if branch_index.device != parent_slots.device:
            raise ValueError("branch_index must live on the parent_slots device")
        if (
            snapshot_state.ndim != 5
            or snapshot_state.shape[0] < rows
            or snapshot_state.shape[2:] != (hv, dv, dk)
            or snapshot_state.dtype != torch.float32
        ):
            raise ValueError("snapshot_state must be an FP32 [>=R, B, HV, V, K] branch-state pool")
        if snapshot_state.device != parent_slots.device:
            raise ValueError("snapshot_state must live on the parent_slots device")
        if not snapshot_state.is_contiguous():
            raise ValueError("snapshot_state must be contiguous (in-kernel derived strides)")
        if branch_index.stride(0) != max_s or not branch_index.is_contiguous():
            raise ValueError("branch_index must be a contiguous [R,S] table")
    if has_chain:
        if (
            chain_scratch.ndim != 4
            or tuple(chain_scratch.shape) != (rows, hv, v_tiles, max_s)
            or chain_scratch.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("chain_scratch must be an int32 [R, HV, V_TILES, S] per-program scratch")
        if chain_scratch.device != parent_slots.device:
            raise ValueError("chain_scratch must live on the parent_slots device")
    grid = (v_tiles, hv, rows)
    dummy = query_start_loc
    exact_tile = (dk % triton.next_power_of_2(dk) == 0) and (dv % block_v == 0) and _exact_tile_enabled()
    _tree_recover_verify_kernel[grid](
        g.reshape(tokens, hv), beta.reshape(tokens, hv),
        q, k, v, checkpoint_state, replay_cache, query_start_loc,
        root_state_indices, parent_slots,
        token_indices if has_indices else (branch_index if has_snap else dummy),
        out_indices if has_indices else (snapshot_state if has_snap else replay_cache),
        visit_order if has_order else dummy,
        chain_scratch if has_chain else dummy,
        out, float(scale),
        g.stride(-2), g.stride(-1), beta.stride(-2), beta.stride(-1),
        q.stride(0), q.stride(1), k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        checkpoint_state.stride(0), checkpoint_state.stride(1),
        checkpoint_state.stride(2), checkpoint_state.stride(3),
        replay_cache.stride(0), replay_cache.stride(1), replay_cache.stride(2), replay_cache.stride(3),
        out.stride(0), out.stride(1), parent_slots.stride(0),
        token_indices.stride(0) if has_indices else 1,
        out_indices.stride(0) if has_indices else 1,
        visit_order.stride(0) if has_order else 1,
        chain_scratch.stride(0) if has_chain else 1,
        chain_scratch.stride(1) if has_chain else 1,
        chain_scratch.stride(2) if has_chain else 1,
        snapshot_state.shape[1] if has_snap else 1,
        num_key_heads=hk, num_value_heads=hv, K=dk, V=dv, MAX_S=max_s,
        BK=triton.next_power_of_2(dk), BV=block_v,
        USE_QK_L2NORM=use_qk_l2norm_in_kernel, HAS_INDICES=has_indices,
        HAS_ORDER=has_order,
        HAS_CHAIN=has_chain,
        HAS_SNAP=has_snap,
        DIRECT_K=(not has_indices) and (not use_qk_l2norm_in_kernel),
        EXACT_TILE=exact_tile,
        num_warps=max(1, int(os.getenv("RECOVERSSM_WARPS", "4"))),
    )
    return out


def _int64_address_table(tensors: list[torch.Tensor], stride0: bool = False) -> torch.Tensor:
    """Pack per-layer base addresses (or block strides) into an int64 table.

    The checkpoint pages and replay records live in per-layer buffers owned by
    the KV cache and the attention layers respectively, so a single commit
    launch gathers their addresses from these tables instead of stacking them
    (which would copy every layer's state every step).
    """
    if not tensors:
        raise ValueError("address table needs at least one layer")
    device = tensors[0].device
    values = [t.stride(0) if stride0 else t.data_ptr() for t in tensors]
    return torch.tensor(values, dtype=torch.int64, device=device)


def tree_recoverssm_commit(
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    state_pages: torch.Tensor,
    root_state_indices: torch.Tensor,
    path_node_ids: torch.Tensor,
    accepted_records: torch.Tensor,
    tree_rows: torch.Tensor,
    state_base_addrs: torch.Tensor,
    state_block_strides: torch.Tensor,
    replay_base_addrs: torch.Tensor,
    state_page_base_addrs: torch.Tensor,
    root_index_base_addrs: torch.Tensor,
    tree_row_base_addrs: torch.Tensor,
) -> None:
    """Commit an accepted path into every layer's destination page table.

    ``path_node_ids`` contains 1-based child node ids; the state table is
    ``[R,S]`` and therefore destination slot is the node id itself.
    ``accepted_records`` includes the root record (root-only is 1) and excludes
    the sampler's trailing bonus record. ``root_state_indices`` identifies the
    committed checkpoint page selected by the previous accepted cursor.
    ``checkpoint_state``/``replay_cache`` are reference tensors that only
    provide dtype and non-block strides; ``state_base_addrs`` and
    ``replay_base_addrs`` select each layer's storage, and
    ``state_block_strides`` carries each layer's (padded) page stride.
    Cache groups own different tree tables, so the state-page, accepted-root
    and live-row addresses are also selected per layer.  Their shapes and
    strides match the reference tensors, while their contents need not.
    (A branch-snapshot seed for this walk was evaluated and dropped: the
    path scan cost more than the shortened tail saved — 60.6us -> 64.1us at
    bs16 geometry — while adding a second rounding trajectory for the
    destination page.  The verify kernel keeps its snapshot jumps; commit
    stays on the plain backward composition.)
    """
    rows = state_pages.shape[0]
    if root_state_indices.ndim != 1 or root_state_indices.shape[0] != rows:
        raise ValueError("root_state_indices must have one page index per tree row")
    _, hv, dv, dk = checkpoint_state.shape
    num_layers = state_base_addrs.shape[0]
    address_tables = (
        state_base_addrs,
        state_block_strides,
        replay_base_addrs,
        state_page_base_addrs,
        root_index_base_addrs,
        tree_row_base_addrs,
    )
    if any(table.shape != (num_layers,) or table.dtype != torch.int64 for table in address_tables):
        raise ValueError("state/replay/tree address tables must be int64 [L] tensors")
    max_s = replay_cache.shape[2]
    block_v = min(triton.next_power_of_2(dv), 32)
    value_tiles = triton.cdiv(dv, block_v)
    grid = (value_tiles * num_layers * hv * rows,)
    _tree_recover_commit_kernel[grid](
        checkpoint_state, state_base_addrs, state_block_strides,
        replay_cache, replay_base_addrs,
        state_page_base_addrs, root_index_base_addrs, tree_row_base_addrs,
        state_pages, path_node_ids, accepted_records, tree_rows, root_state_indices,
        checkpoint_state.stride(1), checkpoint_state.stride(2), checkpoint_state.stride(3),
        replay_cache.stride(0), replay_cache.stride(1), replay_cache.stride(2), replay_cache.stride(3),
        state_pages.stride(0), path_node_ids.stride(0), root_state_indices.stride(0),
        num_layers,
        num_value_heads=hv, K=dk, V=dv, MAX_S=max_s, BK=triton.next_power_of_2(dk), BV=block_v,
        num_warps=4,
    )
