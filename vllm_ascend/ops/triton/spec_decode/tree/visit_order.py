# SPDX-License-Identifier: Apache-2.0
"""Chain-first (preorder DFS) slot visitation order for RecoverSSM verify.

The record kernel's slot scan pays a walk whenever the next slot's parent is
neither the previous slot (register carry) nor the cached walk parent.  A
preorder DFS order maximizes carries: it follows parent-child chains to the
leaf before moving to the next sibling subtree, so the few remaining jumps
land on shallow branch points.  Production traces put the slot-order scan at
~156 walk iterations per launch versus ~44 under this order (-72%).

Everything derives from the ``[R, S]`` parent-slot table alone, in one launch
per step (grid = one program per row, one warp):

* ``first_child``/``next_sibling`` are rebuilt with two ``[BS, BS]`` masked
  min-reductions over the parent table (children ranked by slot id, matching
  the host reference);
* the preorder sequence is then chased scalar-style (``[1]``-shaped tiles):
  descend to the first child, else take the next sibling, else climb
  ancestors until one has a next sibling.  The bisheng frontend will not
  lower vector-indexed gathers inside loops, but scalar-indexed loads in
  static loops lower fine (same pattern as the verify kernel's walk), and the
  whole traversal touches memory only O(S) times;
* slots unreachable from the root (second roots in padded tables) are
  appended at the tail, where the verify kernel's live mask ignores them.
"""

from __future__ import annotations

import os

import torch
from vllm.triton_utils import tl, triton

# Single read of the knob shared by the producer (metadata builder, which
# computes the order) and the consumer (forward pass, which passes it to the
# verify kernel), so the two can never disagree within a process.  The
# chain-first order is the default inside the opt-in RecoverSSM path (it beat
# slot order on every measured end-to-end metric); set the variable to "0" to
# fall back to slot order.
RECOVERSSM_VISIT_ORDER = os.getenv("RECOVERSSM_VISIT_ORDER", "1") not in ("0", "false", "")


@triton.jit
def _tree_visit_order_kernel(
    parent_ptr,
    order_ptr,
    scratch_ptr,
    stride_parent_row,
    stride_order_row,
    stride_scratch_row,
    S: tl.constexpr,
    BS: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BS)
    live = offs < S
    par = tl.load(
        parent_ptr + row * stride_parent_row + offs, mask=live, other=-1
    ).to(tl.int32)

    # first_child[p] = smallest slot c>0 with parent[c] == p; scratch[:S]
    # holds first_child, scratch[S:2S] holds next_sibling.
    is_child = (par[None, :] == offs[:, None]) & live[None, :] & (offs[None, :] > 0)
    first_child = tl.min(tl.where(is_child, offs[None, :], BS), axis=1)
    # Sibling matching compares parent VALUES, so nodes without a parent
    # (the root and unreachable second roots) must be excluded explicitly or
    # they pair up as phantom siblings.
    same_parent = (
        (par[None, :] == par[:, None])
        & (par[:, None] >= 0)
        & (offs[None, :] > offs[:, None])
        & live[None, :]
        & live[:, None]
    )
    next_sibling = tl.min(tl.where(same_parent, offs[None, :], BS), axis=1)
    fc_base = scratch_ptr + row * stride_scratch_row
    tl.store(fc_base + offs, first_child, mask=live)
    tl.store(fc_base + S + offs, next_sibling, mask=live)

    # Scalar preorder chase in [1]-shaped tiles (vector gathers in loops do
    # not lower on this frontend; scalar loads in static loops do).
    # "None" sentinels: -1 in registers, BS in the stored fc/ns tables.
    lane1 = tl.arange(0, 1)
    par_row = parent_ptr + row * stride_parent_row
    ns_base = fc_base + S
    visited = offs[None, :] == 0
    tl.store(order_ptr + row * stride_order_row + lane1, tl.full([1], 0, tl.int32))
    current = tl.zeros([1], tl.int32)
    chase_ok = tl.full([1], 1, tl.int1)
    for position in range(1, S):
        fc_cur = tl.load(fc_base + current).to(tl.int32)
        ns_cur = tl.load(ns_base + current).to(tl.int32)
        nxt = tl.where(fc_cur < S, fc_cur, tl.where(ns_cur < S, ns_cur, -1))
        # Climb ancestors until one has a next sibling.  The loop bound is
        # dynamic: parents sit at strictly smaller slot ids, so a climb from
        # slot `current` can take at most current+1 steps — masked-out
        # iterations contribute exactly zero (climb, once False, stays
        # False), so truncating them is bit-identical while skipping the
        # static S-step issue cost that dominates single-launch latency
        # (this kernel sits on the verify-kernel dependency chain).
        climb = (fc_cur >= S) & (ns_cur >= S)
        cursor = tl.load(par_row + current, mask=climb, other=-1).to(tl.int32)
        # 0-d scalar loop bound (the frontend only accepts scalar range
        # bounds; a [1]-tile bound trips an MLIR assertion).
        climb_bound = tl.sum(current) + 1
        for _ in range(0, climb_bound):
            # Both bounds: parents are slot ids in [-1, S), so a corrupt
            # out-of-range entry must fail to step rather than read OOB
            # (mirrors the fc/ns < S sentinels below).
            stepping = climb & (cursor >= 0) & (cursor < S)
            ns_up = tl.load(ns_base + cursor, mask=stepping, other=-1).to(tl.int32)
            resolved = stepping & (ns_up < S) & (ns_up >= 0)
            nxt = tl.where(resolved, ns_up, nxt)
            climb = stepping & (~resolved)
            cursor = tl.load(par_row + cursor, mask=climb, other=-1).to(tl.int32)
        # Tail fallback for slots unreachable from the root; once the chase
        # ends it stays ended, so later positions only fall back.
        nxt = tl.where(chase_ok, nxt, tl.full([1], -1, tl.int32))
        take_chase = nxt >= 0
        fallback = tl.min(tl.where(~visited, offs[None, :], BS), axis=1)
        slot = tl.where(take_chase, nxt, fallback)
        slot = tl.minimum(slot, S - 1)
        tl.store(order_ptr + row * stride_order_row + position + lane1, slot)
        visited = visited | (offs[None, :] == slot)
        chase_ok = chase_ok & take_chase
        current = tl.where(take_chase, slot, current)


def build_tree_visit_order(parent_slots: torch.Tensor) -> torch.Tensor:
    """Compute the chain-first visitation order for ``[R, S]`` parent slots.

    Returns an int32 ``[R, S]`` tensor whose rows list the slots in preorder.
    Production wiring should launch the kernel directly against graph-stable
    order/scratch buffers; this helper allocates fresh tensors for tests and
    benchmarks.
    """
    if parent_slots.ndim != 2:
        raise ValueError("parent_slots must be [R, S]")
    rows, slots = parent_slots.shape
    device = parent_slots.device
    order = torch.empty((rows, slots), dtype=torch.int32, device=device)
    scratch = torch.empty((rows, 2 * slots), dtype=torch.int32, device=device)
    _tree_visit_order_kernel[(rows,)](
        parent_slots,
        order,
        scratch,
        parent_slots.stride(0),
        order.stride(0),
        scratch.stride(0),
        S=slots,
        BS=triton.next_power_of_2(slots),
        num_warps=1,
    )
    return order
