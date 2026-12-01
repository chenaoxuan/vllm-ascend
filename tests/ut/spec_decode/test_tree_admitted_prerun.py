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
        self._saved = {
            k: v
            for k, v in __import__("os").environ.items()
            if k in (prerun.PRERUN_ENV, prerun.VERIFY_ENV, prerun.SPEC_ENV)
        }
        for k in self._saved:
            del __import__("os").environ[k]

    def tearDown(self):
        import os

        for k in (prerun.PRERUN_ENV, prerun.VERIFY_ENV, prerun.SPEC_ENV):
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

    def test_speculation_is_on_by_default_and_off_only_for_zero(self):
        self.assertTrue(prerun.speculation_enabled())
        __import__("os").environ[prerun.SPEC_ENV] = "0"
        self.assertFalse(prerun.speculation_enabled())
        __import__("os").environ[prerun.SPEC_ENV] = "no"
        self.assertTrue(prerun.speculation_enabled())


class PredictWidthTest(unittest.TestCase):
    def test_a_capacity_step_predicts_the_capacity(self):
        self.assertIsNone(prerun.predict_width(None, (17, 33)))
        self.assertIsNone(prerun.predict_width(None, ()))

    def test_any_other_step_predicts_the_narrowest_gear(self):
        self.assertEqual(prerun.predict_width(17, (17, 33)), 17)
        self.assertEqual(prerun.predict_width(33, (33, 17)), 17)
        self.assertEqual(prerun.predict_width(17, (33,)), 33)

    def test_no_gear_means_no_prediction(self):
        self.assertIsNone(prerun.predict_width(17, ()))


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
        step.narrow_slots_written = True
        step.clear_capacity_inputs()
        self.assertFalse(step.narrow_slots_written)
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
        self.assertFalse(step.narrow_slots_written)


class PrerunStatsTest(unittest.TestCase):
    def test_summary_lists_every_counter(self):
        stats = prerun.PrerunStats()
        stats.prologue = 3
        stats.capacity = 2
        stats.derived = 1
        stats.from_scratch = 1
        stats.reused_capacity = 0
        stats.slot_reused = 1
        stats.fallback = 0
        stats.verify_fail = 0
        stats.spec_attempt = 4
        stats.spec_hit = 2
        stats.spec_miss = 1
        stats.spec_abort = 1
        summary = stats.summary()
        for name in (
            "prologue",
            "capacity",
            "derived",
            "from_scratch",
            "reused_capacity",
            "slot_reused",
            "fallback",
            "verify_fail",
            "spec_attempt",
            "spec_hit",
            "spec_miss",
            "spec_abort",
        ):
            self.assertIn(f"{name}={getattr(stats, name)}", summary)
        # Every counter of the stats class appears in its summary.
        for name, value in vars(stats).items():
            self.assertIn(f"{name}={value}", summary)


class SpeculativeStateTest(unittest.TestCase):
    def _inputs(self):
        return {name: object() for name in ("ib", "bt", "slot", "groups", "kv")}

    def _call_prepare(self, spec, inputs, **overrides):
        args = dict(
            input_batch=inputs["ib"],
            cudagraph_mode=_Mode.FULL,
            block_tables=inputs["bt"],
            slot_mappings=inputs["slot"],
            attn_groups=inputs["groups"],
            kv_cache_config=inputs["kv"],
            for_capture=False,
            ubatch_idx=0,
            model_specific_attn_metadata=None,
        )
        args.update(overrides)
        return spec.consume_prepare_attn(**args)

    def test_preprocess_is_consumed_once_for_the_same_inputs(self):
        inputs = self._inputs()
        spec = prerun.SpeculativeState(
            17, object(), inputs["ib"], inputs["bt"], inputs["slot"], kv_cache_config=inputs["kv"]
        )
        self.assertFalse(spec.consume_preprocess(inputs["ib"], inputs["bt"], inputs["kv"]))
        spec.preprocess_done = True
        self.assertTrue(spec.consume_preprocess(inputs["ib"], inputs["bt"], inputs["kv"]))
        self.assertFalse(spec.consume_preprocess(inputs["ib"], inputs["bt"], inputs["kv"]))

    def test_preprocess_for_other_inputs_is_not_consumed(self):
        inputs = self._inputs()
        spec = prerun.SpeculativeState(
            17, object(), inputs["ib"], inputs["bt"], inputs["slot"], kv_cache_config=inputs["kv"]
        )
        spec.preprocess_done = True
        other = object()
        self.assertFalse(spec.consume_preprocess(other, inputs["bt"], inputs["kv"]))
        self.assertFalse(spec.consume_preprocess(inputs["ib"], other, inputs["kv"]))
        self.assertFalse(spec.consume_preprocess(inputs["ib"], inputs["bt"], other))
        self.assertFalse(spec.preprocess_consumed)

    def test_prepare_attn_hands_out_the_prepared_metadata_once_everything_matches(self):
        inputs = self._inputs()
        spec = prerun.SpeculativeState(
            17,
            object(),
            inputs["ib"],
            inputs["bt"],
            inputs["slot"],
            attn_groups=inputs["groups"],
            kv_cache_config=inputs["kv"],
            cg_mode=_Mode.FULL,
        )
        prepared = object()
        spec.prepared_attn = prepared
        self.assertFalse(self._call_prepare(spec, inputs))  # not complete
        spec.complete = True
        self.assertFalse(self._call_prepare(spec, inputs))  # preprocess not consumed
        spec.preprocess_consumed = True
        self.assertTrue(self._call_prepare(spec, inputs))

    def test_prepare_attn_refuses_any_other_call(self):
        inputs = self._inputs()
        spec = prerun.SpeculativeState(
            17,
            object(),
            inputs["ib"],
            inputs["bt"],
            inputs["slot"],
            attn_groups=inputs["groups"],
            kv_cache_config=inputs["kv"],
            cg_mode=_Mode.FULL,
        )
        spec.prepared_attn = object()
        spec.complete = True
        spec.preprocess_consumed = True
        other = object()
        for overrides in (
            {"input_batch": other},
            {"block_tables": other},
            {"slot_mappings": other},
            {"attn_groups": other},
            {"kv_cache_config": other},
            {"cudagraph_mode": _Mode.NONE},
            {"for_capture": True},
            {"ubatch_idx": 1},
            {"model_specific_attn_metadata": other},
        ):
            self.assertFalse(self._call_prepare(spec, inputs, **overrides), overrides)
        self.assertTrue(self._call_prepare(spec, inputs))


class _Plain:
    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class CompareAttnMetadataTest(unittest.TestCase):
    def test_same_object_compares_empty_without_touching_the_device(self):
        shared = _Plain(x=torch.zeros(2))
        self.assertEqual(prerun.compare_attn_metadata({"a": shared}, {"a": shared}), [])

    def test_plain_objects_compare_attribute_by_attribute(self):
        a = {"g": _Plain(n=1, t=torch.arange(3), nested=_Plain(flag=True))}
        b = {"g": _Plain(n=1, t=torch.arange(3), nested=_Plain(flag=True))}
        self.assertEqual(prerun.compare_attn_metadata(a, b), [])
        b["g"].t = torch.tensor([0, 1, 2], dtype=torch.float32)
        b["g"].nested.flag = False
        self.assertEqual(prerun.compare_attn_metadata(a, b), ["g.t", "g.nested.flag"])

    def test_plain_objects_of_different_types_or_attrs_differ(self):
        class _Other(_Plain):
            pass

        self.assertEqual(prerun.compare_attn_metadata(_Plain(n=1), _Other(n=1)), ["<value>"])
        self.assertEqual(prerun.compare_attn_metadata({"g": _Plain(n=1)}, {"g": _Plain(m=1)}), ["g"])

    def test_tensors_are_compared_by_value_not_by_attributes(self):
        a = torch.zeros(2)
        b = torch.zeros(2)
        self.assertEqual(prerun.compare_attn_metadata({"t": a}, {"t": b}), [])
        b[1] = 1
        self.assertEqual(prerun.compare_attn_metadata({"t": a}, {"t": b}), ["t"])


@dataclass
class _NarrowBatch:
    num_tokens_after_padding: int


class CapacitySlotPrefixTest(unittest.TestCase):
    """A derived narrow batch reads its slot mappings off the capacity ones."""

    def _step(self, width=65):
        step = prerun.PrerunStep(scheduler_output=object())
        step.block_tables = ("bt",)
        step.slot_mappings = torch.arange(2 * width, dtype=torch.int32).view(2, width)
        step.derived = True
        return step

    def test_derived_prefix_of_the_same_block_tables_is_a_view(self):
        step = self._step()
        out = prerun.capacity_slot_prefix(step, _NarrowBatch(17), step.block_tables)
        self.assertEqual(tuple(out.shape), (2, 17))
        self.assertTrue(torch.equal(out, step.slot_mappings[:, :17]))
        # A view of the capacity rows, not a copy.
        self.assertEqual(out.data_ptr(), step.slot_mappings.data_ptr())

    def test_full_width_reads_every_capacity_row(self):
        step = self._step()
        out = prerun.capacity_slot_prefix(step, _NarrowBatch(65), step.block_tables)
        self.assertTrue(torch.equal(out, step.slot_mappings))

    def test_every_other_case_recomputes(self):
        step = self._step()
        self.assertIsNone(prerun.capacity_slot_prefix(step, _NarrowBatch(17), None))
        self.assertIsNone(prerun.capacity_slot_prefix(step, _NarrowBatch(17), ("other",)))
        # More rows than the capacity batch holds.
        self.assertIsNone(prerun.capacity_slot_prefix(step, _NarrowBatch(66), step.block_tables))
        # From-scratch narrow inputs are not a capacity prefix.
        step.derived = False
        self.assertIsNone(prerun.capacity_slot_prefix(step, _NarrowBatch(17), step.block_tables))
        step.derived = True
        step.slot_mappings = None
        self.assertIsNone(prerun.capacity_slot_prefix(step, _NarrowBatch(17), step.block_tables))

    def test_narrow_slot_computation_invalidates_the_capacity_rows(self):
        # The slot kernel pads every row beyond the batch it computed, so the
        # capacity rows are gone once a narrow batch was written into them.
        step = self._step()
        step.narrow_slots_written = True
        self.assertIsNone(prerun.capacity_slot_prefix(step, _NarrowBatch(17), step.block_tables))
        self.assertIsNone(prerun.capacity_slot_prefix(step, _NarrowBatch(65), step.block_tables))
        step.narrow_slots_written = False
        out = prerun.capacity_slot_prefix(step, _NarrowBatch(17), step.block_tables)
        self.assertTrue(torch.equal(out, step.slot_mappings[:, :17]))


class DescribeMismatchTest(unittest.TestCase):
    def test_equal_tensors_have_no_mismatch(self):
        a = torch.arange(12, dtype=torch.int32).view(2, 6)
        self.assertEqual(prerun.describe_mismatch(a, a.clone()), "none")

    def test_non_tensors_are_reported_as_such(self):
        self.assertEqual(prerun.describe_mismatch(None, torch.zeros(3)), "<non-tensor>")
        self.assertEqual(prerun.describe_mismatch("sm", "sm"), "<non-tensor>")

    def test_different_shapes_are_reported_without_a_device_read(self):
        out = prerun.describe_mismatch(torch.zeros(2, 6), torch.zeros(2, 5))
        self.assertEqual(out, "shapes (2, 6) vs (2, 5)")

    def test_lists_the_first_differing_entries_with_their_index(self):
        a = torch.tensor([[10, 11, 12], [13, 14, 15]], dtype=torch.int32)
        b = a.clone()
        b[0, 2] = -1
        b[1, 0] = -1
        out = prerun.describe_mismatch(a, b)
        self.assertEqual(out, "2 differing entries: (0, 2): 12 vs -1, (1, 0): 13 vs -1")

    def test_the_list_is_capped_and_the_rest_counted(self):
        a = torch.zeros(20, dtype=torch.int32)
        b = torch.ones(20, dtype=torch.int32)
        out = prerun.describe_mismatch(a, b, limit=3)
        self.assertTrue(out.startswith("20 differing entries: (0,): 0 vs 1, (1,): 0 vs 1, (2,): 0 vs 1"))
        self.assertTrue(out.endswith("(+17 more)"))
        self.assertEqual(out.count(" vs "), 3)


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

    def test_values_equal_handles_tuple_block_tables(self):
        z32, o32 = torch.zeros(2, 3, dtype=torch.int32), torch.ones(2, 3, dtype=torch.int32)
        a = (z32, o32)
        self.assertTrue(prerun.values_equal(a, (z32.clone(), o32.clone())))
        self.assertFalse(prerun.values_equal(a, (z32, z32)))
        self.assertFalse(prerun.values_equal(a, (z32,)))
        self.assertFalse(prerun.values_equal(a, (z32.to(torch.int64), o32)))
        self.assertTrue(prerun.values_equal(a, a))
        self.assertFalse(prerun.values_equal(None, a))
        self.assertFalse(prerun.values_equal(a, None))
        self.assertTrue(prerun.values_equal(None, None))
        self.assertTrue(prerun.values_equal(z32, z32.clone()))
        self.assertFalse(prerun.values_equal(z32, (z32,)))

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
