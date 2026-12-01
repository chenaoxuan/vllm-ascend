# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cumulative-confidence pruning of a MegaTree layout (``tau``).

The best-first tree builder selects nodes in non-increasing order of their
cumulative log-probability and publishes that score for every selected node.
A node is admitted when its cumulative probability (the product of the draft
probabilities along its path) reaches ``tau``. Thanks to the selection order
the admitted nodes are exactly the first ``k`` slots of the layout, so pruning
is a truncation and nothing is re-packed:

* ``num_nodes`` becomes ``k``. The verifier bounds every walk by it through
  ``TreeLayout.verifiable_draft_node_counts`` and skips any node id above the
  bound, which is the upstream contract for a truncated verification. A parent
  never scores below its child, so the admitted prefix is ancestor-closed and
  any shorter bound still exposes a valid subtree;
* ``visibility`` is cleared for every cut node (row and column), so the rows
  the fixed-width target forward still runs see nothing beyond the root.

The link tables are left untouched on purpose: two siblings may straddle the
threshold, and severing a ``first_child`` that names a cut sibling would orphan
the admitted siblings behind it. The verifier's bound skips cut nodes wherever
they sit in a sibling chain.

Every step is a pure tensor op on the device: the pass is captured inside the
tree ACLGraph and never synchronizes with the host.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch


class ConfidencePrune(NamedTuple):
    """Device-side outcome of one pruning pass.

    admitted_count: ``[R]`` int32, admitted nodes per request (copied into
        ``num_nodes``).
    keep: ``[R, B]`` bool, the admitted slot prefix of every request.
    """

    admitted_count: torch.Tensor
    keep: torch.Tensor


def admitted_prefix(num_nodes: torch.Tensor, node_scores: torch.Tensor, tau: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Nodes whose cumulative probability reaches ``tau``.

    Args:
        num_nodes: ``[R]`` int32 valid nodes per request.
        node_scores: ``[R, B]`` float32 cumulative log-probabilities in the
            builder's selection order (non-increasing).
        tau: cumulative probability threshold in ``(0, 1]``.

    Returns:
        ``(count[R] int32, keep[R, B] bool)``. ``keep`` is the slot prefix of
        length ``count``: the nodes passing the threshold are exactly the first
        ``count`` slots. Deriving the mask from the count instead of the score
        compare keeps ``num_nodes`` and the admitted set consistent even if a
        builder ever broke the selection order.
    """
    if node_scores.ndim != 2 or node_scores.dtype != torch.float32 or num_nodes.shape != node_scores.shape[:1]:
        raise ValueError("float32 node_scores [R, B] and num_nodes [R] must agree on the request count")
    budget = node_scores.shape[1]
    device = node_scores.device
    slots = torch.arange(1, budget + 1, device=device).unsqueeze(0)
    valid = slots <= num_nodes.unsqueeze(1)
    # Compare in log space so the host never rounds tau itself.
    passing = valid & (node_scores >= math.log(tau))
    count = passing.sum(dim=1, dtype=torch.int32)
    keep = valid & (slots <= count.unsqueeze(1))
    return count, keep


def apply_confidence_prune(tree, *, tau: float) -> ConfidencePrune:
    """Truncate ``tree`` to the nodes whose cumulative probability reaches ``tau``.

    ``tree.node_scores`` must be populated by the builder. ``num_nodes`` becomes
    the admitted count and the visibility of cut nodes is cleared in place;
    tokens, depths, parents and the link tables are never modified.
    """
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"tau must lie in (0, 1], got {tau}")
    if tree.node_scores is None:
        raise ValueError("confidence pruning requires tree.node_scores from the builder")
    count, keep = admitted_prefix(tree.num_nodes, tree.node_scores, tau)

    # Cut nodes see nothing beyond the root and are seen by nobody.
    tree.visibility.logical_and_(keep.unsqueeze(2) & keep.unsqueeze(1))
    tree.num_nodes.copy_(count)
    return ConfidencePrune(admitted_count=count, keep=keep)
