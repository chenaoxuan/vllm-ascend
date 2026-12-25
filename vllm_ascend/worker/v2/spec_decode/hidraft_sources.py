# SPDX-License-Identifier: Apache-2.0
"""Target-side adapters. All scores use per-request logical 64-token pages."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

import torch
from torch import nn

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_ascend.ascend_config import HiDraftConfig

PAGE = 64
QUERIES = 8


class PageSource(Protocol):
    """Returns global page scores or None on a context-only/short step."""

    def bind(self, spec: Any) -> None: ...
    def unbind(self) -> None: ...
    def update(
        self, batch: "InputBatch", rejected: torch.Tensor, lengths: torch.Tensor, tables: list[torch.Tensor], upper: int
    ) -> torch.Tensor | None: ...


def uses_head_major(impl: Any) -> bool:
    """FIA calls [blocks, heads, tokens, dim] BNSD. FA3 calls it HND."""
    if hasattr(impl, "use_hnd_kv_cache"):
        return impl.use_hnd_kv_cache
    return impl.use_bnsd_kv_cache


def page_mass(q: torch.Tensor, k: torch.Tensor, lengths: torch.Tensor, scale: float) -> torch.Tensor:
    """Sum causal attention over local GQA heads and the last committed queries."""
    batch, nq, heads, dim = q.shape
    _, size, kv_heads, _ = k.shape
    grouped = q.transpose(1, 2).reshape(batch * kv_heads, -1, dim)
    keys = k.transpose(1, 2).reshape(batch * kv_heads, size, dim)
    logits = torch.bmm(grouped, keys.transpose(1, 2)).view(batch, heads, nq, size).float()
    ends = lengths[:, None] + torch.arange(1 - nq, 1, device=q.device)
    # Absent queries in short rows get a finite softmax then zero weight.
    invalid = torch.arange(size, device=q.device) >= ends.clamp_min(1)[:, :, None]
    logits.mul_(scale).masked_fill_(invalid[:, None], -torch.inf)
    weights = logits.softmax(-1).sum(1)
    weights.masked_fill_(ends[:, :, None] <= 0, 0)
    return weights.view(batch, nq, size // PAGE, PAGE).sum((1, 3))


def update_queries(
    staged: torch.Tensor,
    tails: torch.Tensor,
    request_rows: torch.Tensor,
    starts: torch.Tensor,
    rejected: torch.Tensor,
    lengths: torch.Tensor,
    pad: int = 0,
) -> torch.Tensor:
    """Advance per-request query or Indexer state using only the accepted prefix of each row."""
    width = tails.shape[1]
    ends = starts[1:] - rejected
    rows = ends[:, None] + torch.arange(-width, 0, device=staged.device)
    old = (rows - starts[:-1, None] + width).clamp(0, width - 1)
    prev = tails.flatten(0, 1).index_select(0, (request_rows[:, None] * width + old).flatten())
    new = staged.index_select(0, rows.clamp_min(0).flatten())
    tail = torch.where((rows < starts[:-1, None]).view(-1, 1, 1), prev, new).view(-1, width, *staged.shape[1:])
    # Request-state slots are recycled. No old Q survives a fresh prefill.
    tail.masked_fill_((torch.arange(width, device=staged.device) < width - lengths[:, None])[:, :, None, None], pad)
    tails.index_copy_(0, request_rows, tail)
    return tail


def block_geometry(manager_size: int, kernel_size: int, kernel_stride: int) -> tuple[int, int]:
    """Map a manager block to consecutive kernel pages, allowing inter-block padding."""
    if kernel_size <= 0 or manager_size <= 0 or manager_size % kernel_size:
        raise ValueError("HiDraft requires whole kernel blocks per manager block")
    count = manager_size // kernel_size
    if kernel_stride and kernel_stride < count:
        raise ValueError("HiDraft kernel block stride would overlap adjacent manager blocks")
    return count, kernel_stride or count


def kernel_blocks(blocks: torch.Tensor, manager_size: int, kernel_size: int, kernel_stride: int) -> torch.Tensor:
    """Expand a selection of logical block-table entries into physical page IDs."""
    count, step = block_geometry(manager_size, kernel_size, kernel_stride)
    if count == step == 1:
        return blocks
    offsets = torch.arange(count, device=blocks.device, dtype=blocks.dtype)
    return (blocks[:, :, None] * step + offsets).flatten(1)


def read_target_keys(cache: torch.Tensor, blocks: torch.Tensor, hnd: bool) -> torch.Tensor:
    """Gather only requested blocks. Avoid materializing a whole strided layer."""
    b = blocks.shape[0]
    block_elems = cache.shape[1] * cache.stride(1)
    if cache.stride(0) % block_elems == 0:
        stride = cache.stride(0) // block_elems
        extent = (cache.shape[0] - 1) * stride + 1
        view = cache.as_strided((extent, *cache.shape[1:]), (block_elems, *cache.stride()[1:]))
        selected = view.index_select(0, blocks.flatten().long() * stride)
    else:
        selected = cache.index_select(0, blocks.flatten().long())
    if hnd:
        selected = selected.transpose(1, 2)
    return selected.reshape(b, -1, *selected.shape[2:])


class GQAPageSource:
    """Accumulate probability mass over the target's TP-sharded attention heads."""

    def __init__(self, spec: Any, target: nn.Module, layer: int | None, tp: Any):
        self.tp = tp
        language_model = target.get_language_model() if hasattr(target, "get_language_model") else target
        layers = language_model.model.layers
        candidates = [i for i, entry in enumerate(layers) if hasattr(getattr(entry, "self_attn", None), "attn")]
        if not candidates:
            raise ValueError("HiDraft found no target GQA layers")
        if layer is None:
            layer = candidates[len(candidates) // 2]
        if layer not in candidates:
            raise ValueError(f"Layer {layer} is not a target GQA attention layer")
        self.layer = layer
        attention = layers[layer].self_attn
        self.target = attention.attn
        self.scale = self.target.impl.scale
        shape = (self.target.num_heads, self.target.head_size)
        dtype = spec.vllm_config.model_config.dtype
        self.staged = torch.zeros((spec.max_num_tokens, *shape), device=spec.device, dtype=dtype)
        self.tails = torch.zeros((spec.max_num_reqs, QUERIES, *shape), device=spec.device, dtype=dtype)

    def capture(self, q: torch.Tensor) -> None:
        self.staged[: q.shape[0]].copy_(q.view(q.shape[0], *self.staged.shape[1:]))

    def bind(self, spec: Any) -> None:
        self.target_group = next(
            i
            for i, group in enumerate(spec.kv_cache_config.kv_cache_groups)
            if self.target.layer_name in group.layer_names
        )
        self.target_block_size = spec.block_tables.block_sizes[self.target_group]
        self.target_layout = next(
            group for group in spec.target_attn_groups[self.target_group] if self.target.layer_name in group.layer_names
        )
        self.target_hnd = uses_head_major(self.target.impl)
        if self.target_block_size % PAGE or self.target.sliding_window is not None:
            raise ValueError("HiDraft needs a full target layer with a block size divisible by 64")
        self.target.impl.hidraft_queries = self

    def unbind(self) -> None:
        self.target.impl.hidraft_queries = None

    def update(
        self, batch: "InputBatch", rejected: torch.Tensor, lengths: torch.Tensor, tables: list[torch.Tensor], upper: int
    ) -> torch.Tensor | None:
        b = batch.num_reqs
        tail = update_queries(
            self.staged, self.tails, batch.idx_mapping[:b].long(), batch.query_start_loc[: b + 1], rejected, lengths
        )
        if not upper:
            return None
        size = self.target_block_size
        blocks = tables[self.target_group][:b, : (upper + size - 1) // size]
        # Padding columns may still contain another request's block IDs.
        starts = torch.arange(blocks.shape[1], device=blocks.device) * size
        blocks = blocks.masked_fill(starts >= lengths[:, None], 0)
        cache = self.target.kv_cache[0]
        blocks = kernel_blocks(
            blocks, size, cache.shape[2 if self.target_hnd else 1], self.target_layout.kernel_block_stride
        )
        # Bound the temporary logits on long, mixed batches. Keep one TP
        # reduction, even if the local attention is computed in chunks.
        chunk = max(1, 131072 // upper)
        masses = []
        for i in range(0, b, chunk):
            keys = read_target_keys(cache, blocks[i : i + chunk], self.target_hnd)
            masses.append(page_mass(tail[i : i + chunk], keys, lengths[i : i + chunk], self.scale))
        mass = masses[0] if len(masses) == 1 else torch.cat(masses)
        return self.tp.all_reduce(mass)


def indexer_page_scores(
    logical_ids: torch.Tensor,
    lengths: torch.Tensor,
    page_count: int,
    compression: int = 1,
    weights: torch.Tensor | None = None,
    *,
    local_group: Any = None,
    interleave: int = 1,
) -> torch.Tensor:
    """Convert Top-K rows [B,Q,K] to scores in global token coordinates.

    One ID represents a complete aligned group of 'compression' tokens.
    Inputs are distinct per query with negative padding. A replicated
    Indexer already publishes global IDs. Only owner-local Top-K entries
    need an inverse DCP mapping and a reduction of their disjoint votes.
    """
    if compression < 1 or PAGE % compression:
        raise ValueError("Indexer compression must divide the page size")
    if logical_ids.ndim != 3 or (weights is not None and weights.shape != logical_ids.shape):
        raise ValueError("Expected logical [batch, query, topk] IDs and matching weights")
    b, nq, _ = logical_ids.shape
    device = logical_ids.device
    if local_group is not None:
        if compression != 1 or interleave <= 0:
            raise ValueError("Owner-local Indexer IDs require uncompressed tokens and positive DCP interleave")
        rank, world = local_group.rank_in_group, local_group.world_size
        local = logical_ids.long()
        logical_ids = torch.where(
            local < 0, -1, ((local // interleave) * world + rank) * interleave + local % interleave
        )
    end = lengths[:, None] + torch.arange(1 - nq, 1, device=device)
    # A row cannot vote for future or incomplete compressed tokens, even when
    # an IndexCache producer reuses indices between verification positions.
    valid = (logical_ids >= 0) & (logical_ids < (end.clamp_min(0) // compression)[:, :, None])
    pages = (logical_ids.long() // (PAGE // compression)).clamp(0, page_count - 1)
    if weights is None:
        votes = valid.float()
    else:
        votes = torch.where(valid & torch.isfinite(weights) & (weights >= 0), weights.float(), 0.0)
    mass = torch.zeros((b, page_count), dtype=torch.float32, device=device)
    mass.scatter_add_(1, pages.flatten(1), votes.flatten(1))
    if local_group is not None:
        mass = local_group.all_reduce(mass)
    # Unscored pages fall back to most recent first. All-missing rows thus
    # read the same logical positions as a sliding window.
    page = torch.arange(page_count, device=device, dtype=torch.float32)
    if weights is None:
        # Break positive integer ties deterministically in logical page order.
        ranked = mass - page * (0.5 / page_count)
    else:
        ranked = mass
    return torch.where(mass > 0, ranked, page - page_count)


class DSAIndexerSource:
    """Consume logical Top-K before DCP translation. The draft stays replicated.

    A private target can implement register_hidraft_indexer(layer, capture).
    It must return a zero-argument detach callback and call capture on the
    same stream in target input order, including during graph capture.
    """

    def __init__(self, spec: Any, target: nn.Module, config: "HiDraftConfig"):
        assert config.index_topk is not None and config.target_layer is not None
        self.layer = config.target_layer
        self.target = target
        self.compression = config.index_compression
        self.topk = config.index_topk
        self.staged = torch.full((spec.max_num_tokens, 1, self.topk), -1, dtype=torch.int32, device=spec.device)
        self.tails = self.staged.new_full((spec.max_num_reqs, QUERIES, 1, self.topk), -1)
        self.weights = torch.zeros_like(self.staged, dtype=torch.float32) if config.index_weights else None
        self.weight_tails = torch.zeros_like(self.tails, dtype=torch.float32) if config.index_weights else None
        self.detach: Callable[[], None] | None = None
        self.local_group: Any = None
        self.interleave = 1

    def bind(self, spec: Any) -> None:
        self.unbind()
        custom = getattr(self.target, "register_hidraft_indexer", None)
        if custom is not None:
            self.detach = custom(self.layer, self.capture)
            if not callable(self.detach):
                raise TypeError("register_hidraft_indexer must return a detach callback")
            return
        if self.weights is not None:
            raise ValueError("Weighted Indexer scoring requires a model adapter with explicit attention mass")
        # Only bind an unambiguous SFA implementation at the configured layer.
        layers = getattr(getattr(self.target, "model", None), "layers", None)
        if layers is None or self.layer >= len(layers):
            raise ValueError("HiDraft needs an SFA layer or a register_hidraft_indexer adapter on this target")
        candidates = [
            mod.impl for mod in layers[self.layer].modules() if hasattr(getattr(mod, "impl", None), "hidraft_indexer")
        ]
        if len(candidates) != 1:
            raise ValueError("Expected one SFA layer or an explicit register_hidraft_indexer adapter")
        owner = candidates[0]
        if owner.hidraft_indexer is not None:
            raise ValueError("This SFA layer already publishes to a HiDraft consumer")
        if getattr(owner, "_local_topk", False):
            if self.compression != 1 or getattr(owner, "dcp_group", None) is None:
                raise ValueError("Expected an uncompressed sharded Indexer with a DCP group")
            self.local_group = owner.dcp_group
            self.interleave = owner.vllm_config.parallel_config.cp_kv_cache_interleave_size
        owner.hidraft_indexer = self
        self.detach = lambda: setattr(owner, "hidraft_indexer", None)

    def unbind(self) -> None:
        if self.detach is not None:
            self.detach()
            self.detach = None
        self.local_group = None
        self.interleave = 1

    def _view(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(1)
        if tensor.ndim != 3 or tensor.shape[1:] != (1, self.topk) or tensor.shape[0] > self.staged.shape[0]:
            raise ValueError("HiDraft Indexer needs [T,K] or [T,1,K] with configured index_topk")
        if tensor.device != self.staged.device:
            raise ValueError("HiDraft Indexer inputs must be on the target device")
        return tensor

    def capture(self, logical_ids: torch.Tensor, weights: torch.Tensor | None = None) -> None:
        if logical_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("HiDraft requires integer logical Indexer positions")
        ids = self._view(logical_ids)
        if (weights is None) != (self.weights is None):
            raise ValueError("HiDraft Indexer weights must match the configured input contract")
        if weights is not None and self.weights is not None:
            values = self._view(weights)
            if values.shape != ids.shape:
                raise ValueError("Mismatched Indexer weight rows")
            self.weights[: values.shape[0]].copy_(values)
        self.staged[: ids.shape[0]].copy_(ids)

    def update(
        self, batch: "InputBatch", rejected: torch.Tensor, lengths: torch.Tensor, tables: list[torch.Tensor], upper: int
    ) -> torch.Tensor | None:
        b = batch.num_reqs
        args = (batch.idx_mapping[:b].long(), batch.query_start_loc[: b + 1], rejected, lengths)
        ids = update_queries(self.staged, self.tails, *args, pad=-1).squeeze(2)
        # Do not replay a previous batch if a publisher skips a prefill.
        self.staged[: batch.num_tokens].fill_(-1)
        weights = None
        if self.weights is not None and self.weight_tails is not None:
            weights = update_queries(self.weights, self.weight_tails, *args).squeeze(2)
        if not upper:
            return None
        return indexer_page_scores(
            ids,
            lengths,
            (upper + PAGE - 1) // PAGE,
            self.compression,
            weights,
            local_group=self.local_group,
            interleave=self.interleave,
        )
