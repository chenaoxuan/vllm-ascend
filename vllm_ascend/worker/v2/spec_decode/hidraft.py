# SPDX-License-Identifier: Apache-2.0
"""HiDraft for a paged GQA draft. All aligned page IDs are logical per request.

A target-side adapter publishes logical page scores. The draft owns an
independent paged cache of normalized pre-RoPE K and scaled V. Only the
attention input is compacted. Query-block KV never enters the history.
"""

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from .hidraft_sources import PAGE, DSAIndexerSource, GQAPageSource, PageSource, block_geometry, uses_head_major

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_ascend.ascend_config import HiDraftConfig

RECENT = 512
BUDGET = 2047
FAR_PAGES = (BUDGET - RECENT + PAGE - 1) // PAGE


def rank_pages(scores: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    boundary = (lengths[:, None] - RECENT).clamp_min(0) // PAGE
    pages = torch.arange(scores.shape[1], device=scores.device)
    return scores.masked_fill(pages >= boundary, -torch.inf).topk(FAR_PAGES, dim=1).indices


def expand_pages(top: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Return a time-ordered [batch, 2047] selection, -1 for unused slots.

    For n > 2047, keep the aligned tail (512..575 tokens). From the 24
    top pages, drop 1..64 leading tokens of the weakest page. Compute its
    position in sorted order before expanding pages to individual tokens.
    """
    ends = lengths[:, None]
    boundary = (ends - RECENT).clamp_min(0) // PAGE
    weakest = top[:, -1:]
    cut = (top < weakest).sum(1, keepdim=True) * PAGE
    ordered = top.sort(dim=1).values
    space = BUDGET - (ends - boundary * PAGE)
    drop = FAR_PAGES * PAGE - space
    offsets = torch.arange(BUDGET, device=top.device)
    expanded = offsets + (offsets >= cut) * drop
    page_ids = ordered.gather(1, (expanded // PAGE).clamp(0, FAR_PAGES - 1))
    far = page_ids * PAGE + expanded % PAGE
    ids = torch.where(offsets < space, far, ends - BUDGET + offsets)
    dense = torch.where(offsets < ends, offsets, -1)
    return torch.where(ends > BUDGET, ids, dense)


def token_stride(cache: torch.Tensor, hnd: bool = False) -> int:
    """Block stride in contiguous NHD token rows or HND single-head vectors."""
    unit = cache.stride(2 if hnd else 1)
    if (
        cache.stride(0) % unit
        or cache.stride(1) != cache.shape[2] * cache.shape[3]
        or cache.stride(2) != cache.shape[3]
    ):
        raise ValueError("HiDraft requires dense KV rows within each physical block")
    return cache.stride(0) // unit


def token_view(cache: torch.Tensor, hnd: bool = False) -> torch.Tensor:
    """Address interleaved cache planes without copying unused blocks."""
    first = 2 if hnd else 1
    rows = (cache.shape[0] - 1) * token_stride(cache, hnd) + cache.shape[1] * (cache.shape[2] if hnd else 1)
    return cache.as_strided((rows, *cache.shape[first + 1 :]), cache.stride()[first:])


def map_slots(
    ids: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
    stride: int | None = None,
    *,
    kernel_size: int | None = None,
    kernel_stride: int = 0,
) -> torch.Tensor:
    """Translate logical draft positions with the draft group's own page table."""
    valid = ids.clamp_min(0)
    physical = blocks.gather(1, valid // block_size)
    size = block_size if kernel_size is None else kernel_size
    count, step = block_geometry(block_size, size, kernel_stride)
    offset = valid % block_size
    if count == step == 1:
        return physical.long() * (stride or size) + offset
    page = physical.long() * step + offset // size
    return page * (stride or size) + offset % size


def window_mask(lengths: torch.Tensor, offsets: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    """Non-causal W=2048 band in compact space. The whole query block is visible."""
    ends = lengths.clamp_max(BUDGET)[:, None, None]
    first = ends + offsets[:, None] - BUDGET
    return ((history >= ends) | (history < first))[:, None]


class HiDraft:
    """Page selection and compact attention, independent of the target architecture."""

    def __init__(self, spec: Any, target: nn.Module, config: "HiDraftConfig", tp: Any):
        self.tp = tp
        self.source: PageSource | None = None
        if config.source == "gqa":
            self.source = GQAPageSource(spec, target, config.target_layer, tp)
        elif config.source == "dsa":
            self.source = DSAIndexerSource(spec, target, config)
        self.width = spec.num_query_per_req
        count = spec.max_num_reqs
        device = spec.device
        self.indices = torch.full((count, BUDGET), -1, device=device, dtype=torch.long)
        self.ranked = torch.zeros((count, FAR_PAGES), device=device, dtype=torch.long)
        self.lengths = torch.zeros(count, device=device, dtype=torch.int32)
        self.slots = torch.zeros_like(self.indices)
        self.positions = torch.zeros((count, self.width), device=device, dtype=torch.long)
        self.query_offsets = torch.arange(self.width, device=device)
        self.history_positions = torch.arange(BUDGET, device=device).repeat(count)
        self.mask = torch.zeros((count, 1, self.width, BUDGET + self.width), device=device, dtype=torch.bool)
        self.mask[..., :BUDGET] = True

    @staticmethod
    def retain_history(model: nn.Module) -> None:
        """Plan full local storage before the cache manager can recycle distant SWA pages."""
        for layer in model.model.layers:
            a = layer.self_attn
            if a.sliding_window not in (None, BUDGET + 1) or a.causal or a.attention_sink_bias is not None:
                raise ValueError("HiDraft requires a non-causal 2048-window or full GQA draft without sinks")
            if not hasattr(a.attn.impl, "hidraft"):
                raise ValueError("HiDraft needs an Ascend GQA attention backend")
            if a.sliding_window is not None:
                # Keep a.sliding_window as the checkpoint's mask contract.
                # Only storage uses the full history. attend() enforces the band.
                a.attn.sliding_window = None
                a.attn.impl.sliding_window = None

    def bind(self, spec: Any) -> None:
        if len(spec.draft_kv_cache_group_ids) != 1:
            raise ValueError("HiDraft requires one local draft KV group")
        self.draft_group = spec.draft_kv_cache_group_id
        self.block_size = spec.block_tables.block_sizes[self.draft_group]
        self.draft_layout = spec.attn_groups[self.draft_group][0]
        self.draft_blocks = spec.block_tables.input_block_tables[self.draft_group]
        draft = spec.model.model
        self.first_draft = draft.layers[0].self_attn.attn
        self.rotary = draft.layers[0].self_attn.rotary_emb
        self.hnd = uses_head_major(self.first_draft.impl)
        if self.hnd:
            heads = self.first_draft.num_kv_heads
            self.slots = self.indices.new_zeros(self.indices.shape[0], BUDGET * heads)
            self.heads = torch.arange(heads, device=self.slots.device)
        for layer in draft.layers:
            a = layer.self_attn
            if (
                uses_head_major(a.attn.impl) != self.hnd
                or a.fuse_qknorm_rope_kv_insert
                or a.attn.num_kv_heads != self.first_draft.num_kv_heads
                or a.attn.kv_cache_dtype not in ("auto", "bfloat16", "float16")
            ):
                raise ValueError("HiDraft requires uniformly laid out, unquantized draft KV")
        if self.source is not None:
            self.source.bind(spec)
        for layer in draft.layers:
            layer.self_attn.attn.impl.hidraft = self
        draft.hidraft_raw_keys = True
        spec.model.hidraft = self

    def unbind(self, spec: Any) -> None:
        if self.source is not None:
            self.source.unbind()
        for layer in spec.model.model.layers:
            layer.self_attn.attn.impl.hidraft = None
        spec.model.model.hidraft_raw_keys = False
        spec.model.hidraft = None

    def idle(self, num_tokens: int) -> None:
        """A DP peer may run a dummy step. Do not select stale pages or advance request state."""
        self.lengths.zero_()
        if isinstance(self.source, DSAIndexerSource):
            self.source.staged[:num_tokens].fill_(-1)

    def prepare(self, batch: "InputBatch", rejected: torch.Tensor, tables: list[torch.Tensor], *, query: bool) -> None:
        b = batch.num_reqs
        rejected = rejected[:b]
        lengths = batch.seq_lens[:b] - rejected
        # The upper bound lives on the CPU. Reject counts and true lengths stay on device.
        upper = int(batch.seq_lens_cpu_upper_bound[:b].max()) if query else 0
        if self.source is not None:
            scores = self.source.update(batch, rejected, lengths, tables, upper if upper > BUDGET else 0)
            if scores is not None:
                top = self.tp.broadcast(rank_pages(scores, lengths).contiguous(), src=0)
                self.ranked[:b].copy_(top)
        if query:
            self.lengths[:b].copy_(lengths)
            self.lengths[b:].zero_()

    def prepare_query(self, num_tokens: int) -> torch.Tensor:
        if num_tokens % self.width:
            raise ValueError("HiDraft requires complete draft query blocks")
        b = num_tokens // self.width
        lengths = self.lengths[:b]
        history = self.history_positions[:BUDGET]
        if self.source is None:
            # Matched-cost control: only the same recent positions as SWA.
            local = (lengths[:, None] - BUDGET).clamp_min(0) + history
            ids = local.masked_fill(local >= lengths[:, None], -1)
        else:
            ids = expand_pages(self.ranked[:b], lengths)
        self.indices[:b].copy_(ids)
        cache = self.first_draft.kv_cache[0]
        size = cache.shape[2 if self.hnd else 1]
        slots = map_slots(
            ids,
            self.draft_blocks[:b],
            self.block_size,
            token_stride(cache, self.hnd),
            kernel_size=size,
            kernel_stride=self.draft_layout.kernel_block_stride,
        )
        slots.masked_fill_(lengths[:, None] == 0, 0)
        if self.hnd:
            slots = (slots[:, :, None] + self.heads * size).flatten(1)
        self.slots[:b].copy_(slots)
        self.positions[:b].copy_(lengths[:, None].clamp_max(BUDGET) + self.query_offsets)
        self.mask[:b, :, :, :BUDGET].copy_(window_mask(lengths, self.query_offsets, history))
        return self.positions[:b].flatten()

    def attend(self, layer: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Use the registered layer's paged context, with private query-block KV."""
        import torch_npu

        batch = q.shape[0] // self.width
        slots = self.slots[:batch].flatten()
        keys, values = layer.kv_cache[0], layer.kv_cache[1]
        hnd = self.hnd
        if keys.shape[1:] != self.first_draft.kv_cache[0].shape[1:] or values.shape[1:] != keys.shape[1:]:
            raise ValueError("HiDraft requires matching physical KV block shapes")
        stride = token_stride(self.first_draft.kv_cache[0], hnd)
        if token_stride(keys, hnd) != stride or token_stride(values, hnd) != stride:
            raise ValueError("HiDraft requires a common token stride across draft cache planes")
        rows = BUDGET * batch
        history_k = token_view(keys, hnd).index_select(0, slots).view(rows, -1)
        history_v = token_view(values, hnd).index_select(0, slots)
        history_k, _ = self.rotary(self.history_positions[:rows], history_k, None)
        width = self.width
        heads, kv_heads, dim = layer.num_heads, layer.num_kv_heads, layer.head_size
        k = torch.cat((history_k.view(batch, BUDGET, -1), k.view(batch, width, -1)), dim=1)
        v = torch.cat((history_v.view(batch, BUDGET, -1), v.view(batch, width, -1)), dim=1)
        output, _ = torch_npu.npu_fused_infer_attention_score(
            q.view(batch, width, heads, dim).contiguous(),
            k.view(batch, -1, kv_heads, dim),
            v.view(batch, -1, kv_heads, dim),
            input_layout="BSND",
            num_heads=heads,
            num_key_value_heads=kv_heads,
            scale=layer.impl.scale,
            atten_mask=self.mask[:batch],
            sparse_mode=0,
        )
        return output.view_as(q)


class HiDraftModelMixin:
    """Use compact RoPE indices only inside the draft backbone."""

    hidraft: HiDraft | None = None

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, inputs_embeds: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.hidraft is not None:
            positions = self.hidraft.prepare_query(input_ids.shape[0])
        return super().forward(input_ids, positions, inputs_embeds)  # type: ignore[misc]
