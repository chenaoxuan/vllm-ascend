# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Branch-local indexer views for GLM DSA.

Only the index keys and scales need private pages. QLI sees ordinary causal
sequences containing exactly the history and the root-to-query path. Convert
the selected logical offsets back to original node positions before IndexShare
and SFA. MLA payloads never leave the scheduler-owned pages.
"""

from collections.abc import Iterable
from typing import NamedTuple

import torch

from vllm_ascend.attention.tree_attention.common_tree import max_decode_width

PAGE = 128
# Two private pages hold a partial prefix (at most PAGE - 1 keys) and the entire path.
MAX_WIDTH = PAGE + 1
MAX_PAGE_COUNT = (1 << 31) // PAGE
IndexerCacheTensors = tuple[torch.Tensor, torch.Tensor]


def indexer_scratch_blocks(vllm_config) -> int:
    """Two private pages per target row cover the prefix tail and its branch."""
    return 2 * max_decode_width(vllm_config) * vllm_config.scheduler_config.max_num_seqs


def index_rows(
    widths: Iterable[int],
    prefills: Iterable[bool],
    padded_rows: int,
    device: torch.device,
    *,
    tree_width: int = MAX_WIDTH,
) -> torch.Tensor:
    """One TND sequence per tree query, one unexpanded sequence per prefill.

    Columns are request index, node (-1 for an ordinary sequence), cumulative
    query end and number of new positions in the original request.
    """
    if not 2 <= tree_width <= MAX_WIDTH or padded_rows < 0:
        raise ValueError("Invalid GLM tree width or capture row count")
    entries = []
    cursor = 0
    for request, (width, prefill) in enumerate(zip(widths, prefills, strict=True)):
        if width < 0 or (not prefill and width > tree_width):
            raise ValueError(f"Invalid GLM tree verification width {width}")
        if not prefill and width > 1:
            entries.extend((request, i, cursor + i + 1, width) for i in range(width))
        elif width:
            entries.append((request, -1, cursor + width, width))
        cursor += width
    if padded_rows:
        if padded_rows < len(entries):
            raise ValueError("GLM tree capture has fewer slots than active QLI sequences")
        entries.extend([(0, -1, cursor, 0)] * (padded_rows - len(entries)))
    return torch.tensor(entries, device=device, dtype=torch.int32).view(-1, 4)


class TreeIndexPlan(NamedTuple):
    """All tensors have stable addresses for a fixed target graph size."""

    ends: torch.Tensor
    lengths: torch.Tensor
    block_table: torch.Tensor
    sources: torch.Tensor
    prefix: torch.Tensor
    path: torch.Tensor
