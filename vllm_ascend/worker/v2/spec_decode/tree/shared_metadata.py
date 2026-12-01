# SPDX-License-Identifier: Apache-2.0
"""One verification step's logical GDN metadata, shared across cache groups."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
    TreeVerifyPlan,
    compute_tree_conv_rows,
    compute_tree_prefix_source,
)

if TYPE_CHECKING:
    from vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_pages import GDNTreePageBatch


@dataclass(frozen=True)
class SharedGDNTreeMetadata:
    """Logical metadata for complete uniform verification rows, before physical page binding.

    A model state's prepare_attn owns this object for one step. Builders bind
    their own page tables, then retain their existing graph-stable copy targets.
    """

    slots: int
    conv_width: int
    init_state_columns: torch.Tensor
    conv_window_rows: torch.Tensor
    conv_prefix_src: torch.Tensor
    request_id: str | tuple[str, ...] | None = None
    # Token rows the target graph of this step reads. The topology tables keep
    # the full ``slots`` capacity (shared by every gear graph), while a gear
    # graph narrower than ``slots`` only visits its first ``width`` cells.
    query_width: int | None = None
    page_batch: "GDNTreePageBatch | None" = field(default=None, repr=False, compare=False)
    _written_graph_inputs: set[int] = field(default_factory=set, init=False, repr=False, compare=False)

    @classmethod
    def create(
        cls,
        parents: torch.Tensor,
        num_nodes: torch.Tensor,
        depths: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        prev_path_node_ids: torch.Tensor,
        prev_num_sampled: torch.Tensor,
        conv_width: int,
        *,
        request_id: str | tuple[str, ...] | None = None,
        use_fused_topology: bool = False,
        page_batch: "GDNTreePageBatch | None" = None,
        query_width: int | None = None,
    ) -> "SharedGDNTreeMetadata":
        if parents.ndim != 2 or not parents.shape[0] or not parents.shape[1]:
            raise ValueError("Shared GDN tree metadata requires rootless parents [rows, budget].")
        rows = parents.shape[0]
        if depths.shape != parents.shape:
            raise ValueError("TreeLayout depths must have the same shape as parents.")
        if any(tensor.shape != (rows,) for tensor in (num_nodes, num_accepted_tokens, prev_num_sampled)):
            raise ValueError("Shared GDN tree counts must have shape [rows].")
        if prev_path_node_ids.ndim != 2 or prev_path_node_ids.shape[0] != rows:
            raise ValueError("The previous accepted path must have shape [rows, path_capacity].")
        if conv_width < 1:
            raise ValueError("The GDN convolution width must be positive.")

        slots = parents.shape[1] + 1
        if query_width is not None and not 1 <= query_width <= slots:
            raise ValueError(f"The tree query width {query_width} must be within [1, {slots}].")
        device = parents.device
        if (
            use_fused_topology
            and device.type == "npu"
            # 65-slot trees (the 64-candidate budget) and 129-slot trees take the fused kernel too: the
            # parity suite covers 17/33/65/129 slots bitwise.
            and slots <= 128
            and 2 <= conv_width <= 5
            and prev_path_node_ids.shape[1] >= slots - 1
            and all(
                t.device == device and t.dtype in (torch.int32, torch.int64)
                for t in (parents, num_nodes, depths, num_accepted_tokens, prev_path_node_ids, prev_num_sampled)
            )
        ):
            from vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_topology import build_gdn_tree_state_and_conv_indices

            init_state_columns, conv_window_rows, conv_prefix_source_rows = build_gdn_tree_state_and_conv_indices(
                parents, num_nodes, depths, num_accepted_tokens, prev_path_node_ids, prev_num_sampled, conv_width
            )
            return cls(
                slots,
                conv_width,
                init_state_columns,
                conv_window_rows,
                conv_prefix_source_rows,
                request_id=request_id,
                query_width=query_width,
                page_batch=page_batch,
            )
        chain_parents = torch.arange(slots - 1, device=device, dtype=torch.long)
        parent_columns = torch.where(num_nodes[:, None] > 0, parents.to(torch.long), chain_parents[None, :])
        root_column = (num_accepted_tokens.to(torch.long) - 1).clamp(min=0).unsqueeze(1)
        init_state_columns = torch.cat((root_column, parent_columns), dim=1)
        return cls(
            slots=slots,
            page_batch=page_batch,
            conv_width=conv_width,
            request_id=request_id,
            query_width=query_width,
            init_state_columns=init_state_columns,
            conv_window_rows=compute_tree_conv_rows(
                parents,
                num_nodes,
                conv_width,
                rows * (conv_width - 1),
                tree_depths=depths,
            ),
            conv_prefix_src=compute_tree_prefix_source(prev_path_node_ids, prev_num_sampled, conv_width),
        )

    @property
    def rows(self) -> int:
        return self.init_state_columns.shape[0]

    @property
    def width(self) -> int:
        """Token rows the graph reads; the full capacity unless a gear narrowed it."""
        return self.slots if self.query_width is None else self.query_width

    def _check_state_table(self, state_indices: torch.Tensor) -> None:
        if state_indices.shape != (self.rows, self.slots):
            raise ValueError(
                f"Expected a complete state table [{self.rows}, {self.slots}], got {tuple(state_indices.shape)}."
            )
        if state_indices.device != self.init_state_columns.device:
            raise ValueError("Shared GDN topology and group state pages must be on the same device.")

    def bind_init_state_indices(self, state_indices: torch.Tensor) -> torch.Tensor:
        """Resolve shared logical parents against this group's physical pages."""
        self._check_state_table(state_indices)
        return state_indices.gather(1, self.init_state_columns).to(torch.int32)

    def _verify_geometry(self, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Identity cell mapping over the full capacity, limited to ``width`` cells per row.

        Every admitted node is a best-first slot prefix, so the first ``width``
        cells of the full-width tables already describe the narrowed tree; the
        kernel simply stops at the per-row length.
        """
        device = self.init_state_columns.device
        token_indices = torch.arange(self.rows * self.slots, dtype=torch.long, device=device)
        actual_seq_lengths = torch.zeros(self.rows + 1, dtype=torch.int32, device=device)
        actual_seq_lengths[1:].fill_(width)
        return token_indices, actual_seq_lengths

    def bind_plan(
        self,
        state_indices: torch.Tensor,
        init_state_indices: torch.Tensor,
        row_width: int | None = None,
    ) -> TreeVerifyPlan:
        """Bind complete rows in token order to this group's physical pages.

        ``row_width`` defaults to the step's graph width; the state tables keep
        their full ``slots`` capacity so every gear graph shares one layout.
        """
        self._check_state_table(state_indices)
        self._check_state_table(init_state_indices)
        width = self.width if row_width is None else row_width
        if not 1 <= width <= self.slots:
            raise ValueError(f"The bound row width {width} must be within [1, {self.slots}].")
        token_indices, actual_seq_lengths = self._verify_geometry(width)
        return TreeVerifyPlan(
            rows=self.rows,
            slots=self.slots,
            token_indices=token_indices,
            state_indices=state_indices.reshape(-1),
            init_state_indices=init_state_indices.reshape(-1),
            out_indices=token_indices,
            actual_seq_lengths=actual_seq_lengths,
        )
