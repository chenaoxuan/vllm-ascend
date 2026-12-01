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

This module holds the pure host-side pieces (state, descriptor prediction,
comparison); the runner hooks live in ``worker/v2/model_runner.py``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch

PRERUN_ENV = "DV_PRERUN"
VERIFY_ENV = "DV_VERIFY_PRERUN"


def prerun_enabled() -> bool:
    """``DV_PRERUN=0`` switches the capacity pre-run off."""
    return os.environ.get(PRERUN_ENV, "1") != "0"


def verify_prerun_enabled() -> bool:
    """``DV_VERIFY_PRERUN=1`` recomputes every derived batch and compares."""
    return os.environ.get(VERIFY_ENV, "0") == "1"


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

    def clear_capacity_inputs(self) -> None:
        self.batch_req_state = None
        self.uniform = None
        self.desc = None
        self.input_batch = None
        self.block_tables = None
        self.slot_mappings = None

    def clear_narrow(self) -> None:
        self.narrowed = None
        self.narrow_batch_req_state = None
        self.narrow_uniform = None
        self.narrow_desc = None
        self.narrow_input_batch = None
        self.narrow_block_tables = None
        self.narrow_slot_mappings = None
        self.derived = False


class PrerunStats:
    """Counters of the pre-run outcomes, printed next to the width histogram."""

    def __init__(self) -> None:
        self.prologue = 0
        self.capacity = 0
        self.derived = 0
        self.from_scratch = 0
        self.reused_capacity = 0
        self.fallback = 0
        self.verify_fail = 0

    def summary(self) -> str:
        return (
            f"prologue={self.prologue} capacity={self.capacity} derived={self.derived} "
            f"from_scratch={self.from_scratch} reused_capacity={self.reused_capacity} "
            f"fallback={self.fallback} verify_fail={self.verify_fail}"
        )


def _values_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b, strict=True))
    try:
        return bool(a == b)
    except Exception:  # pragma: no cover - exotic field types
        return False


def compare_input_batches(a: Any, b: Any) -> list[str]:
    """Names of the dataclass fields whose values differ between ``a`` and ``b``."""
    return [f.name for f in fields(a) if not _values_equal(getattr(a, f.name), getattr(b, f.name))]
