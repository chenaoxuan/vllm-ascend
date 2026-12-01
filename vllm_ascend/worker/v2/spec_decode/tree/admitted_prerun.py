# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side bookkeeping of the verification step's capacity pre-run.

With ``tree_spec_config.tau`` the tree of every request is pruned to the nodes
whose path confidence clears ``tau``; the admitted count ``k`` is copied back to
the host asynchronously and read at the entry of the step that verifies the
tree. That read normally waits for the draft forward that is still running on
the device, and the request bookkeeping plus input preparation of the step only
start once the width is known.

The pre-run moves that host work ahead of the wait: the request bookkeeping
(the runner's step prologue) and the inputs at the full tree capacity are
prepared while ``k`` is still in flight. Once ``k`` is known the batch either
runs at capacity (nothing to do) or at a narrower "gear"; the narrow inputs are
derived from the capacity ones by slicing, because the fused preparation kernel
writes the first ``w`` rows of a ``w``-row batch exactly like a wider batch,
except for ``seq_lens``. Anything that does not fit that shape falls back to
the regular from-scratch preparation, so the pre-run only changes when host
work happens, never what is computed.

The speculative step goes one step further: while ``k`` is still in flight
the step is prepared for the *predicted* width (the previous step's width
was the capacity, or the narrowest gear), including the attention metadata.
If ``k`` then agrees with the prediction the step runs as prepared; otherwise
everything the prediction wrote is restored and the regular path runs. The
attention metadata builders call ``speculative_checkpoint()`` between their
sub-steps so a prediction that turned out wrong is abandoned early.

This module holds the pure host-side pieces (state, descriptor prediction,
comparison); the runner hooks live in ``worker/v2/model_runner.py``.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
import torch

PRERUN_ENV = "DV_PRERUN"
VERIFY_ENV = "DV_VERIFY_PRERUN"
SPEC_ENV = "DV_SPECULATE"


def prerun_enabled() -> bool:
    """``DV_PRERUN=0`` switches the capacity pre-run off."""
    return os.environ.get(PRERUN_ENV, "1") != "0"


def verify_prerun_enabled() -> bool:
    """``DV_VERIFY_PRERUN=1`` recomputes every derived batch and compares."""
    return os.environ.get(VERIFY_ENV, "0") == "1"


def speculation_enabled() -> bool:
    """``DV_SPECULATE=0`` prepares only once ``k`` is known (no prediction)."""
    return os.environ.get(SPEC_ENV, "1") != "0"


def predict_width(previous: int | None, gears) -> int | None:
    """The width this step is prepared for while ``k`` is still in flight.

    ``None`` means the full tree capacity. A step that verified at capacity
    is followed by another one at capacity often enough that the capacity is
    the cheapest prediction; any other width predicts the narrowest gear,
    which is the most frequent outcome.
    """
    if previous is None or not gears:
        return None
    return min(gears)


class SpeculationAborted(Exception):
    """``k`` arrived during the speculative preparation and disagrees with it."""

    def __init__(self, predicted: int | None, admitted: int | None) -> None:
        super().__init__(f"predicted width {predicted}, admitted width {admitted}")
        self.predicted = predicted
        self.admitted_width = admitted


_speculative_checkpoint: Callable[[], None] | None = None


def set_speculative_checkpoint(checkpoint: Callable[[], None] | None) -> None:
    """Install (or clear, with ``None``) the hook the metadata builders poll."""
    global _speculative_checkpoint
    _speculative_checkpoint = checkpoint


def speculative_checkpoint() -> None:
    """Give the speculative preparation a chance to stop; a no-op otherwise.

    Called by the attention metadata builders between sub-steps. Outside a
    speculative preparation this returns immediately.
    """
    checkpoint = _speculative_checkpoint
    if checkpoint is not None:
        checkpoint()


def predict_descriptor(
    cudagraph_manager: Any,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    max_query_len: int | None,
) -> Any | None:
    """The descriptor the core dispatch will pick for this batch.

    Mirrors ``dispatch_cg_and_sync_dp`` on the path the pre-run supports: a
    single DP rank, no LoRA, no microbatching, no forced eager mode. The
    core's own dispatch still runs later; the runner compares the two and only
    reuses a pre-run when they agree, so a mismatch costs time, not correctness.
    """
    if cudagraph_manager is None:
        return None
    return cudagraph_manager.dispatch(num_reqs, num_tokens, uniform_token_count, 0, max_query_len=max_query_len)


def capacity_slot_prefix(step: PrerunStep, input_batch: Any, block_tables: Any) -> Any | None:
    """The slot mappings of a derived narrow batch, read off the capacity ones.

    The slot kernel writes row ``i`` from the position of that row and the block
    table of its request, into the persistent slot buffer. A derived batch is a
    row prefix of the capacity batch over the same requests and block tables,
    so its rows already hold the capacity result and the kernel is skipped.
    ``None`` whenever that does not hold; the caller then recomputes.

    The slot kernel fills every row beyond the batch with the padding id, so
    a computation for a narrower batch replaces the capacity rows beyond
    that width. ``narrow_slots_written`` records that; the runner puts the
    capacity rows back before deriving a wider batch, and until then the
    prefix is not trusted.
    """
    if not step.derived or step.slot_mappings is None or block_tables is None:
        return None
    if step.narrow_slots_written:
        return None
    if block_tables is not step.block_tables:
        return None
    num_tokens = input_batch.num_tokens_after_padding
    if step.slot_mappings.shape[1] < num_tokens:
        return None
    return step.slot_mappings[:, :num_tokens]


@dataclass
class PrerunStep:
    """Everything one ``execute_model`` pre-ran, keyed by scheduler output identity."""

    # The scheduler output the prologue ran on (the object the engine sent).
    scheduler_output: Any
    prologue_done: bool = False
    # Capacity results, valid once ``input_batch`` is set.
    batch_req_state: Any = None
    uniform: int | None = None
    desc: Any = None
    input_batch: Any = None
    block_tables: Any = None
    slot_mappings: Any = None
    # Narrow (gear) results, valid once ``narrow_input_batch`` is set.
    narrowed: Any = None
    narrow_batch_req_state: Any = None
    narrow_uniform: int | None = None
    narrow_desc: Any = None
    narrow_input_batch: Any = None
    narrow_block_tables: Any = None
    narrow_slot_mappings: Any = None
    derived: bool = False
    # The slot mappings of a narrow batch were computed into the persistent
    # slot buffer: its rows beyond that width now hold the padding id, so the
    # capacity rows are gone until they are computed again.
    narrow_slots_written: bool = False
    # The speculative preparation for the predicted width, if any.
    spec: SpeculativeState | None = None

    def clear_capacity_inputs(self) -> None:
        self.batch_req_state = None
        self.uniform = None
        self.desc = None
        self.input_batch = None
        self.block_tables = None
        self.slot_mappings = None
        self.narrow_slots_written = False

    def clear_narrow(self) -> None:
        self.narrowed = None
        self.narrow_batch_req_state = None
        self.narrow_uniform = None
        self.narrow_desc = None
        self.narrow_input_batch = None
        self.narrow_block_tables = None
        self.narrow_slot_mappings = None
        self.derived = False


@dataclass
class SpeculativeState:
    """The preparation of one step for a predicted width, before ``k`` is known.

    Everything here is bookkeeping for the runner: what was prepared for which
    inputs, how far the preparation got, and what has to be restored if the
    admitted width disagrees with ``hint``.
    """

    # The predicted width: ``None`` is the full tree capacity.
    hint: int | None
    scheduler_output: Any
    # The inputs the preparation ran on.
    input_batch: Any = None
    block_tables: Any = None
    slot_mappings: Any = None
    desc: Any = None
    attn_groups: Any = None
    kv_cache_config: Any = None
    cg_mode: Any = None
    # Progress.
    preprocess_done: bool = False
    preprocess_consumed: bool = False
    build_started: bool = False
    build_retired: bool = False
    complete: bool = False
    prepared_attn: Any = None
    # ``k`` once it arrived during the preparation; the step then owns it.
    admitted: dict[str, int] | None = None
    # The narrow inputs are a derivation of the capacity ones (buffers touched).
    derived: bool = False
    # Device / host values the derivation or the preprocess kernel overwrote.
    snapshot: dict[str, Any] = field(default_factory=dict)

    def consume_preprocess(self, input_batch: Any, block_tables: Any, kv_cache_config: Any) -> bool:
        """Whether the step's ``preprocess_state`` was already done by this preparation.

        True only when the call is for exactly the inputs the preparation ran
        on and the result has not been consumed yet; the result is then marked
        consumed so a second call runs the real thing.
        """
        if not (self.preprocess_done and not self.preprocess_consumed):
            return False
        if input_batch is not self.input_batch or block_tables is not self.block_tables:
            return False
        if kv_cache_config is not self.kv_cache_config:
            return False
        self.preprocess_consumed = True
        return True

    def consume_prepare_attn(
        self,
        input_batch: Any,
        cudagraph_mode: Any,
        block_tables: Any,
        slot_mappings: Any,
        attn_groups: Any,
        kv_cache_config: Any,
        for_capture: bool,
        ubatch_idx: int,
        model_specific_attn_metadata: Any,
    ) -> bool:
        """Whether the step's ``prepare_attn`` was already done by this preparation.

        The prepared metadata is only handed out for the exact inputs it was
        built with, in the graph mode it was built for, and after the matching
        ``preprocess_state`` was consumed.
        """
        if not (self.complete and self.prepared_attn is not None and self.preprocess_consumed):
            return False
        if input_batch is not self.input_batch or block_tables is not self.block_tables:
            return False
        if slot_mappings is not self.slot_mappings or attn_groups is not self.attn_groups:
            return False
        if kv_cache_config is not self.kv_cache_config or cudagraph_mode != self.cg_mode:
            return False
        return not (for_capture or ubatch_idx != 0 or model_specific_attn_metadata is not None)


class PrerunStats:
    """Counters of the pre-run outcomes, printed next to the width histogram."""

    def __init__(self) -> None:
        self.prologue = 0
        self.capacity = 0
        self.derived = 0
        self.from_scratch = 0
        self.reused_capacity = 0
        self.slot_reused = 0
        self.slot_restored = 0
        self.fallback = 0
        self.verify_fail = 0
        self.spec_attempt = 0
        self.spec_hit = 0
        self.spec_miss = 0
        self.spec_abort = 0
        # Steps whose regular path handed out the prepared state instead of
        # building it again, and steps where it was dropped at that point.
        self.state_reused = 0
        self.state_drop = 0

    def summary(self) -> str:
        return (
            f"prologue={self.prologue} capacity={self.capacity} derived={self.derived} "
            f"from_scratch={self.from_scratch} reused_capacity={self.reused_capacity} "
            f"slot_reused={self.slot_reused} slot_restored={self.slot_restored} "
            f"fallback={self.fallback} verify_fail={self.verify_fail} "
            f"spec_attempt={self.spec_attempt} spec_hit={self.spec_hit} "
            f"spec_miss={self.spec_miss} spec_abort={self.spec_abort} "
            f"state_reused={self.state_reused} state_drop={self.state_drop}"
        )


def values_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(values_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(values_equal(x, y) for x, y in zip(a, b, strict=True))
    try:
        return bool(a == b)
    except Exception:  # pragma: no cover - exotic field types
        return False


def describe_mismatch(a: Any, b: Any, limit: int = 8) -> str:
    """Where two tensors differ, for the log: count plus the first entries.

    ``"none"`` when they are equal, ``"<non-tensor>"`` when either side is not
    a tensor. Reads the device; only meant for the failure path.
    """
    if not (torch.is_tensor(a) and torch.is_tensor(b)):
        return "<non-tensor>"
    if a.shape != b.shape:
        return f"shapes {tuple(a.shape)} vs {tuple(b.shape)}"
    bad = (a != b).nonzero()
    total = int(bad.shape[0])
    if total == 0:
        return "none"
    head = bad[:limit]
    idx = tuple(head.unbind(-1))
    parts = [f"{tuple(i)}: {x} vs {y}" for i, x, y in zip(head.tolist(), a[idx].tolist(), b[idx].tolist(), strict=True)]
    suffix = f" (+{total - len(parts)} more)" if total > len(parts) else ""
    return f"{total} differing entries: " + ", ".join(parts) + suffix


def compare_input_batches(a: Any, b: Any) -> list[str]:
    """Names of the dataclass fields whose values differ between ``a`` and ``b``."""
    return [f.name for f in fields(a) if not values_equal(getattr(a, f.name), getattr(b, f.name))]


def _value_diffs(a: Any, b: Any, path: str) -> list[str]:
    """Paths of the leaves that differ between ``a`` and ``b``.

    Recurses into dataclasses, mappings and sequences so that a nested
    dataclass holding tensors is compared leaf by leaf (a plain ``==`` on
    it would either compare tensors element-wise or fail outright).
    """
    if a is b:
        return []
    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b) and type(a) is type(b):
        diffs: list[str] = []
        for f in fields(a):
            diffs.extend(_value_diffs(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}" if path else f.name))
        return diffs
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [path or "<keys>"]
        diffs = []
        for key in a:
            # A top-level mapping (an attention metadata dict) names its
            # entries by key; a nested one keeps the dotted path.
            child = f"{path}[{key!r}]" if path else str(key)
            diffs.extend(_value_diffs(a[key], b[key], child))
        return diffs
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and type(a) is type(b):
        if len(a) != len(b):
            return [path or "<len>"]
        diffs = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            diffs.extend(_value_diffs(x, y, f"{path}[{i}]"))
        return diffs
    if (
        hasattr(a, "__dict__")
        and hasattr(b, "__dict__")
        and type(a) is type(b)
        and not torch.is_tensor(a)
        and not isinstance(a, np.ndarray)
    ):
        # Plain object (not a dataclass): compare its attributes.
        attrs_a, attrs_b = vars(a), vars(b)
        if attrs_a.keys() != attrs_b.keys():
            return [path or "<attrs>"]
        diffs = []
        for key, value in attrs_a.items():
            diffs.extend(_value_diffs(value, attrs_b[key], f"{path}.{key}" if path else key))
        return diffs
    return [] if values_equal(a, b) else [path or "<value>"]


def compare_attn_metadata(a: Any, b: Any) -> list[str]:
    """Paths of the entries that differ between two attention metadata dicts.

    Used by ``DV_VERIFY_PRERUN`` to check a speculatively built metadata
    against a from-scratch rebuild. Values that are the same object (shared
    per-group metadata) compare equal without touching the device.
    """
    return _value_diffs(a, b, "")
