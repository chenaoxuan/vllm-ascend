# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host side of the admitted verification width (``tree_spec_config.tau``).

The pruning pass leaves ``tree.num_nodes`` = the admitted count ``k`` of every
request on the device, inside the tree ACLGraph. This module is the host side
of that value and never touches the device on its own:

* ``AdmittedCountReadback`` copies ``k`` of a batch into pinned memory on the
  handler's D2H stream right after the tree is sealed, and resolves it at the
  next ``execute_model`` entry. The copy overlaps the whole engine round trip;
  by the time the event is waited on it is normally already signalled.
* ``resolve_narrowed_width`` / ``narrow_scheduler_output`` turn the resolved
  counts into a narrower verification width for the step that verifies the
  tree. The scheduler always schedules the full budget (``1 + B`` placeholder
  rows per request, so KV accounting is unchanged); the model runner may run
  fewer rows when a captured graph exists for that width (a "gear"). The
  admitted nodes are the first ``k`` slots of the layout, so a gear ``w`` with
  ``w >= 1 + k`` verifies exactly the admitted tree. Requests whose draft the
  scheduler already truncated are never narrowed, and a batch mixing them with
  full-budget requests keeps the full width so the batch stays uniform.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import groupby
from typing import Any

import torch


def gear_for(width: int, gears: Sequence[int]) -> int | None:
    """Smallest captured width that holds ``width`` rows, else ``None``.

    ``gears`` is ascending. A gear is a token count of a FULL graph captured
    for one request; the graph runs that many rows whatever ``k`` is.
    """
    for gear in gears:
        if gear >= width:
            return gear
    return None


def gear_widths(sizes: Sequence[int], query_len: int) -> tuple[int, ...]:
    """Tree widths the graphs captured at ``sizes`` can verify with, ascending.

    Every capture size up to the full ``query_len`` is a per-request width of
    the tree layout (``1 + 16 j``). The 1-row graph is left out: it has no
    draft row, so it is the plain decode path rather than a tree verification,
    and a step that admitted nothing takes the smallest tree gear instead.
    """
    return tuple(sorted({int(s) for s in sizes if 1 < s <= query_len}))


def gear_layouts(sizes: Sequence[int], gears: Sequence[int], max_num_reqs: int) -> list[tuple[int, int, int]]:
    """``(num_tokens, num_reqs, uniform_token_count)`` of every graph to capture.

    A graph of ``s`` tokens captured for gear ``w`` runs ``s // w`` requests of
    ``w`` rows each, so every size is captured once per gear that splits it
    into at most ``max_num_reqs`` requests. A batch of ``r`` requests at gear
    ``w`` then takes the smallest captured graph with ``r * w <= s``.
    """
    layouts: list[tuple[int, int, int]] = []
    for s in sorted({int(n) for n in sizes}):
        for w in gears:
            num_reqs, remainder = divmod(s, w)
            if not remainder and 0 < num_reqs <= max_num_reqs:
                layouts.append((s, num_reqs, w))
    return layouts


def full_width_remap(descs: Sequence[Any], query_len: int, max_num_reqs: int) -> list[tuple[Any, Any]]:
    """``(core descriptor, full-width tree descriptor)`` of the core FULL graphs.

    This is the tree remap of the graph manager: a core descriptor that is
    already uniform at the tree width is kept as is, a token counted one is
    re-issued for ``num_tokens // query_len`` requests of the tree width, and
    any other one has no tree-shaped twin and is left out.
    """
    pairs: list[tuple[Any, Any]] = []
    for desc in descs:
        if desc.uniform_token_count == query_len:
            pairs.append((desc, desc))
        elif desc.uniform_token_count is None and desc.num_tokens % query_len == 0:
            num_reqs = desc.num_tokens // query_len
            if 0 < num_reqs <= max_num_reqs:
                pairs.append((desc, replace(desc, num_reqs=num_reqs, uniform_token_count=query_len)))
    return pairs


def gear_capture_descs(descs: Sequence[Any], sizes: Sequence[int], query_len: int, max_num_reqs: int) -> list[Any]:
    """Capture descriptors of every tree graph, full width and gears, largest first.

    ``descs`` are the FULL descriptors the core built and ``sizes`` the raw
    ``cudagraph_capture_sizes``. The gears cannot be read off ``descs``: under
    a decode-only graph mode the core rounds every capture size up to the
    decode query length, so ``1/17/33/49/65`` all collapse into the single
    ``(65, 1, 65)`` descriptor. Every core descriptor of a single microbatch
    is therefore taken as the template of the gear graphs and re-issued once
    per ``(size, gear)`` layout with that layout's token count, request count
    and uniform width, so the tree mask of the graph is the one of the gear.
    The full-width graphs come first; the 1-row graph has no draft row and is
    dropped, as the tree remap does.
    """
    out = [tree for _, tree in full_width_remap(descs, query_len, max_num_reqs)]
    templates: dict[tuple[int, int | None], Any] = {}
    for desc in descs:
        if desc.num_ubatches == 1:
            templates.setdefault((desc.num_active_loras, desc.max_query_len), desc)
    layouts = gear_layouts(sizes, gear_widths(sizes, query_len), max_num_reqs)
    out.extend(
        replace(template, num_tokens=num_tokens, num_reqs=num_reqs, uniform_token_count=gear)
        for template in templates.values()
        for num_tokens, num_reqs, gear in layouts
    )
    return sorted(dict.fromkeys(out), key=lambda d: d.num_tokens, reverse=True)


def served_gears(descs: Sequence[Any], query_len: int, max_num_reqs: int) -> tuple[int, ...]:
    """Gear widths the captured graphs can serve for every batch size.

    A batch of ``r`` requests at gear ``w`` needs a graph that splits into
    ``n >= r`` requests of ``w`` rows, so the gear is served as long as the
    graph for ``max_num_reqs`` requests exists. A gear without it is left out:
    narrowing to it would run the batch eagerly, slower than the full graph.
    """
    return tuple(
        sorted(
            {
                int(d.uniform_token_count)
                for d in descs
                if d.uniform_token_count is not None
                and d.uniform_token_count < query_len
                and d.num_reqs == max_num_reqs
            }
        )
    )


def token_keyed_candidates(descs: Sequence[Any], lora_cases: Sequence[int]) -> dict[tuple[int, int], list[Any]]:
    """Dispatch table of token-keyed graphs: ``(num_tokens, lora)`` -> graphs.

    Mirrors ``CudaGraphManager._init_candidates``: a batch of ``t`` tokens
    takes the graphs of the smallest captured token count that is at least
    ``t``, tried by request count, and the compatibility check keeps the first
    one whose uniform width and request capacity match the batch. A batch
    whose own token count is not a captured size therefore only fits when the
    next larger size has a graph of its width, which is why narrowed batches
    always run at a captured gear.
    """
    table: dict[tuple[int, int], list[Any]] = {}
    for lora in lora_cases:
        start = 0
        sorted_descs = sorted(
            (d for d in descs if d.num_active_loras == lora),
            key=lambda d: (d.num_tokens, d.num_reqs),
        )
        for num_tokens, group in groupby(sorted_descs, key=lambda d: d.num_tokens):
            matching = list(group)
            for i in range(start, num_tokens + 1):
                table.setdefault((i, lora), []).extend(matching)
            start = num_tokens + 1
    return table


def resolve_narrowed_width(
    scheduler_output: Any,
    admitted: Mapping[str, int],
    *,
    budget: int,
    gears: Sequence[int],
) -> int | None:
    """Uniform width every request of ``scheduler_output`` can be narrowed to.

    Returns ``None`` when the batch must keep its scheduled width: a request
    without a full-budget draft (prefill, a draft the scheduler truncated near
    ``max_model_len``), a request whose admitted count is unknown, a batch
    needing a gear that was not captured, or a batch that would not shrink.
    Every request takes the widest gear its own ``k`` needs, so the batch is
    uniform and each request still verifies its whole admitted tree.
    """
    num_tokens = scheduler_output.num_scheduled_tokens
    drafts = scheduler_output.scheduled_spec_decode_tokens
    if not num_tokens or not drafts:
        return None
    full = budget + 1
    width = 0
    for req_id, scheduled in num_tokens.items():
        if scheduled != full or len(drafts.get(req_id, ())) != budget:
            return None
        if req_id not in admitted:
            return None
        gear = gear_for(1 + admitted[req_id], gears)
        if gear is None:
            return None
        width = max(width, gear)
    return None if width >= full else width


def narrow_scheduler_output(scheduler_output: Any, width: int, *, budget: int) -> Any:
    """Shallow copy of ``scheduler_output`` with every request at ``width`` rows.

    ``width - 1`` placeholder drafts per request; ``width == 1`` verifies the
    root alone. The scheduler's object is never modified: the engine core
    still owns the full-budget schedule for its KV and output bookkeeping.
    """
    if not 1 <= width <= budget:
        raise ValueError(f"narrowed width must lie in [1, budget], got {width}")
    narrowed = copy.copy(scheduler_output)
    narrowed.num_scheduled_tokens = dict.fromkeys(scheduler_output.num_scheduled_tokens, width)
    narrowed.total_num_scheduled_tokens = width * len(narrowed.num_scheduled_tokens)
    narrowed.scheduled_spec_decode_tokens = {
        req_id: [-1] * (width - 1) for req_id in scheduler_output.scheduled_spec_decode_tokens
    }
    return narrowed


def _pinned_int32(n: int) -> torch.Tensor:
    return torch.empty(n, dtype=torch.int32, device="cpu", pin_memory=True)


class AdmittedCountReadback:
    """Asynchronous D2H of the admitted node count of one batch.

    ``record`` is called once the tree is sealed (``set_draft_tokens``), on the
    stream that produced it; ``take`` is called at the next ``execute_model``
    entry. One buffer is enough: ``take`` always precedes the next ``record``
    of the same request set, and the tree buffer it reads is only rewritten by
    the next proposal, which is enqueued after ``take`` has waited.
    """

    def __init__(self, max_reqs: int, copy_stream, *, event_factory=None, stream_api=None) -> None:
        self.cpu = _pinned_int32(max_reqs)
        self.stream = copy_stream
        self.event = (event_factory or torch.npu.Event)()
        self._cuda = stream_api or torch.cuda
        self.pending = False
        self.req_ids: tuple[str, ...] = ()

    def record(self, num_nodes: torch.Tensor, req_ids: Sequence[str]) -> None:
        n = len(req_ids)
        if n == 0 or n > self.cpu.shape[0]:
            return
        self.stream.wait_stream(self._cuda.current_stream(num_nodes.device))
        with self._cuda.stream(self.stream):
            self.cpu[:n].copy_(num_nodes[:n], non_blocking=True)
            self.event.record()
        self.req_ids = tuple(req_ids)
        self.pending = True

    def _collect(self) -> dict[str, int]:
        self.pending = False
        return dict(zip(self.req_ids, self.cpu[: len(self.req_ids)].tolist(), strict=True))

    def take(self) -> dict[str, int] | None:
        """Admitted count per request id of the last recorded batch, or ``None``.

        Blocks until the copy has landed.
        """
        if not self.pending:
            return None
        self.event.synchronize()
        return self._collect()

    def poll(self) -> dict[str, int] | None:
        """Like ``take`` but never blocks.

        Returns the counts once the copy has landed (and clears the
        pending state exactly like ``take``), ``None`` while it is still in
        flight or when nothing is pending.
        """
        if not self.pending or not self.event.query():
            return None
        return self._collect()


def _width_key(item: tuple[int | None, int]) -> tuple[bool, int]:
    """Sort resolved widths ascending, with the full width (``None``) last."""
    width, _ = item
    return (width is None, width or 0)


class AdmittedWidthStats:
    """Running histogram of admitted counts and of the widths they resolved to."""

    def __init__(self) -> None:
        self.counts: Counter[int] = Counter()
        self.widths: Counter[int] = Counter()
        self.steps = 0
        self.narrowed_steps = 0

    def record(self, admitted: Mapping[str, int], width: int | None) -> None:
        self.steps += 1
        self.narrowed_steps += width is not None
        self.counts.update(admitted.values())
        self.widths[width] += 1

    def summary(self) -> str:
        total = sum(self.counts.values())
        if total == 0:
            return "no samples"
        mean = sum(k * c for k, c in self.counts.items()) / total
        ordered = sorted(self.counts.items())
        acc = 0
        median = ordered[-1][0]
        for k, c in ordered:
            acc += c
            if acc >= total / 2:
                median = k
                break
        le = lambda bound: sum(c for k, c in ordered if k <= bound)  # noqa: E731
        widths = ",".join(
            f"{'full' if width is None else width}:{count}"
            for width, count in sorted(self.widths.items(), key=_width_key)
        )
        return (
            f"steps={self.steps} narrowed={self.narrowed_steps} reqs={total} "
            f"mean={mean:.1f} median={median} min={ordered[0][0]} max={ordered[-1][0]} "
            f"k<=16:{le(16)} k<=32:{le(32)} k<=48:{le(48)} widths={widths}"
        )
