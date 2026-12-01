# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the host side of the verification step's capacity pre-run."""

import importlib.util
import sys
import unittest
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[3]


def _load():
    path = _REPO / "vllm_ascend/worker/v2/spec_decode/tree/admitted_prerun.py"
    spec = importlib.util.spec_from_file_location("_tree_admitted_prerun_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_tree_admitted_prerun_test"] = module
    spec.loader.exec_module(module)
    return module


prerun = _load()


class _Mode(Enum):
    FULL = 2
    NONE = 0


@dataclass(frozen=True)
class _Descriptor:
    cg_mode: _Mode
    num_tokens: int
    num_reqs: int | None = None
    uniform_token_count: int | None = None


@dataclass
class _Batch:
    req_ids: list[str]
    positions: torch.Tensor
    seq_lens_np: np.ndarray
    attn_state: _Mode
    prompt_lens: torch.Tensor | None = None
    cu: tuple[int, ...] = field(default=(0, 1))


class _RecordingManager:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len=None, num_ubatches=1):
        self.calls.append((num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len, num_ubatches))
        return self.result


class EnvSwitchesTest(unittest.TestCase):
    def setUp(self):
        self._saved = {k: v for k, v in __import__("os").environ.items() if k in (prerun.PRERUN_ENV, prerun.VERIFY_ENV)}
        for k in self._saved:
            del __import__("os").environ[k]

    def tearDown(self):
        import os

        for k in (prerun.PRERUN_ENV, prerun.VERIFY_ENV):
            os.environ.pop(k, None)
        os.environ.update(self._saved)

    def test_prerun_is_on_by_default_and_off_only_for_zero(self):
        self.assertTrue(prerun.prerun_enabled())
        __import__("os").environ[prerun.PRERUN_ENV] = "0"
        self.assertFalse(prerun.prerun_enabled())
        __import__("os").environ[prerun.PRERUN_ENV] = "off"
        self.assertTrue(prerun.prerun_enabled())

    def test_verification_is_off_unless_exactly_one(self):
        self.assertFalse(prerun.verify_prerun_enabled())
        __import__("os").environ[prerun.VERIFY_ENV] = "true"
        self.assertFalse(prerun.verify_prerun_enabled())
        __import__("os").environ[prerun.VERIFY_ENV] = "1"
        self.assertTrue(prerun.verify_prerun_enabled())


class PredictDescriptorTest(unittest.TestCase):
    def test_none_manager_predicts_nothing(self):
        self.assertIsNone(prerun.predict_descriptor(None, 1, 65, 65, 65))

    def test_mirrors_the_manager_dispatch(self):
        desc = _Descriptor(_Mode.FULL, 65, 1, 65)
        mgr = _RecordingManager(desc)
        self.assertIs(prerun.predict_descriptor(mgr, 1, 65, 65, 65), desc)
        self.assertEqual(mgr.calls, [(1, 65, 65, 0, 65, 1)])
        # A prefill batch carries no query-length bound.
        prerun.predict_descriptor(mgr, 2, 300, None, None)
        self.assertEqual(mgr.calls[-1], (2, 300, None, 0, None, 1))


class PrerunStepTest(unittest.TestCase):
    def _full_step(self):
        so, narrowed = object(), object()
        step = prerun.PrerunStep(
            scheduler_output=so,
            prologue_done=True,
            batch_req_state="brs",
            uniform=65,
            desc="desc",
            input_batch="ib",
            block_tables="bt",
            slot_mappings="sm",
            narrowed=narrowed,
            narrow_batch_req_state="nbrs",
            narrow_uniform=17,
            narrow_desc="ndesc",
            narrow_input_batch="nib",
            narrow_block_tables="nbt",
            narrow_slot_mappings="nsm",
            derived=True,
        )
        return step, so, narrowed

    def test_clear_capacity_inputs_keeps_the_prologue_and_narrow_results(self):
        step, so, narrowed = self._full_step()
        step.clear_capacity_inputs()
        self.assertIs(step.scheduler_output, so)
        self.assertTrue(step.prologue_done)
        for name in ("batch_req_state", "uniform", "desc", "input_batch", "block_tables", "slot_mappings"):
            self.assertIsNone(getattr(step, name), name)
        self.assertIs(step.narrowed, narrowed)
        self.assertEqual(step.narrow_input_batch, "nib")
        self.assertTrue(step.derived)

    def test_clear_narrow_keeps_the_capacity_results(self):
        step, so, _ = self._full_step()
        step.clear_narrow()
        self.assertIs(step.scheduler_output, so)
        self.assertEqual(step.input_batch, "ib")
        self.assertEqual(step.block_tables, "bt")
        self.assertEqual(step.desc, "desc")
        for name in (
            "narrowed",
            "narrow_batch_req_state",
            "narrow_uniform",
            "narrow_desc",
            "narrow_input_batch",
            "narrow_block_tables",
            "narrow_slot_mappings",
        ):
            self.assertIsNone(getattr(step, name), name)
        self.assertFalse(step.derived)

    def test_fresh_step_has_no_results(self):
        step = prerun.PrerunStep(scheduler_output="so")
        self.assertFalse(step.prologue_done)
        self.assertIsNone(step.input_batch)
        self.assertIsNone(step.narrow_input_batch)
        self.assertFalse(step.derived)


class PrerunStatsTest(unittest.TestCase):
    def test_summary_lists_every_counter(self):
        stats = prerun.PrerunStats()
        stats.prologue = 3
        stats.capacity = 2
        stats.derived = 1
        stats.from_scratch = 1
        stats.reused_capacity = 0
        stats.fallback = 0
        stats.verify_fail = 0
        summary = stats.summary()
        for name in ("prologue", "capacity", "derived", "from_scratch", "reused_capacity", "fallback", "verify_fail"):
            self.assertIn(f"{name}={getattr(stats, name)}", summary)


def _batch(values=(1, 2, 3), *, req_ids=("a",), mode=_Mode.FULL, dtype=np.int32):
    return _Batch(
        req_ids=list(req_ids),
        positions=torch.arange(3, dtype=torch.int64),
        seq_lens_np=np.array(values, dtype=dtype),
        attn_state=mode,
    )


class CompareInputBatchesTest(unittest.TestCase):
    def test_equal_fields_compare_empty(self):
        self.assertEqual(prerun.compare_input_batches(_batch(), _batch()), [])

    def test_reports_every_differing_field(self):
        a, b = _batch(), _batch(values=(1, 2, 4), req_ids=("b",), mode=_Mode.NONE)
        b.positions = torch.arange(3, dtype=torch.int64) + 1
        b.cu = (0, 2)
        # Field order follows the dataclass definition.
        self.assertEqual(
            prerun.compare_input_batches(a, b),
            ["req_ids", "positions", "seq_lens_np", "attn_state", "cu"],
        )

    def test_numpy_dtype_and_shape_matter(self):
        a = _batch()
        self.assertEqual(prerun.compare_input_batches(a, _batch(dtype=np.int64)), ["seq_lens_np"])
        b = _batch(values=(1, 2))
        self.assertEqual(prerun.compare_input_batches(a, b), ["seq_lens_np"])
        self.assertEqual(prerun.compare_input_batches(a, _batch(values=(1.0, 2.0, 3.0))), [])

    def test_tensor_dtype_and_shape_matter(self):
        a = _batch()
        b = _batch()
        b.positions = torch.arange(3, dtype=torch.int32)
        self.assertEqual(prerun.compare_input_batches(a, b), ["positions"])
        b = _batch()
        b.positions = torch.arange(4, dtype=torch.int64)
        self.assertEqual(prerun.compare_input_batches(a, b), ["positions"])
        b = _batch()
        b.positions = torch.arange(3, dtype=torch.int64).clone()
        self.assertEqual(prerun.compare_input_batches(a, b), [])

    def test_none_tuples_and_identity(self):
        a = _batch()
        b = _batch()
        b.prompt_lens = torch.zeros(1)
        self.assertEqual(prerun.compare_input_batches(a, b), ["prompt_lens"])
        self.assertEqual(prerun.compare_input_batches(b, a), ["prompt_lens"])
        # Tuples recurse element-wise; same tensor object is equal by identity.
        a.prompt_lens = b.prompt_lens = torch.zeros(1)
        self.assertEqual(prerun.compare_input_batches(a, b), [])
        a.cu = (0, torch.zeros(1))
        b.cu = (0, torch.zeros(1))
        self.assertEqual(prerun.compare_input_batches(a, b), [])
        b.cu = (0, torch.ones(1))
        self.assertEqual(prerun.compare_input_batches(a, b), ["cu"])

    def test_uncomparable_values_never_match(self):
        @dataclass
        class _Odd:
            x: object

            def __eq__(self, other):
                raise ValueError("no comparison")

        self.assertEqual(prerun.compare_input_batches(_Odd(_Odd(1)), _Odd(_Odd(1))), ["x"])
        same = _Odd(1)
        self.assertEqual(prerun.compare_input_batches(_Odd(same), _Odd(same)), [])


if __name__ == "__main__":
    unittest.main()
