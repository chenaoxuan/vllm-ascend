# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the host side of the admitted (tau-pruned) verification width."""

import importlib.util
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

_REPO = Path(__file__).resolve().parents[3]
_TREE_DIR = _REPO / "vllm_ascend/worker/v2/spec_decode/tree"


def _load_path(name: str, path: Path):
    # Load the module directly so the test never imports the NPU worker package.
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load(name: str, filename: str):
    return _load_path(name, _TREE_DIR / filename)


admitted = _load("_tree_admitted_width_test", "admitted_width.py")

_TREE_CONFIG = [SimpleNamespace(budget=64, tau=0.2)]


def _fake_vllm_modules():
    """Stubs for the two imports ``attention/tree_spec.py`` makes at module level."""
    vllm = ModuleType("vllm")
    vllm.config = ModuleType("vllm.config")
    vllm.config.VllmConfig = object
    ascend = ModuleType("vllm_ascend")
    ascend_config = ModuleType("vllm_ascend.ascend_config")
    ascend_config.get_tree_spec_config = lambda vllm_config=None: _TREE_CONFIG[0]
    forward_context = ModuleType("vllm_ascend.ascend_forward_context")
    forward_context._EXTRA_CTX = SimpleNamespace(is_draft_model=False, capturing=False)
    ascend.ascend_config = ascend_config
    ascend.ascend_forward_context = forward_context
    return {
        "vllm": vllm,
        "vllm.config": vllm.config,
        "vllm_ascend": ascend,
        "vllm_ascend.ascend_config": ascend_config,
        "vllm_ascend.ascend_forward_context": forward_context,
    }


with mock.patch.dict(sys.modules, _fake_vllm_modules()):
    tree_spec = _load_path("_tree_spec_widths_test", _REPO / "vllm_ascend/attention/tree_spec.py")

BUDGET = 64
FULL = BUDGET + 1
GEARS = (1, 17, 33, 49)


def make_scheduler_output(tokens, drafts):
    return type(
        "SchedulerOutput",
        (),
        {
            "num_scheduled_tokens": dict(tokens),
            "total_num_scheduled_tokens": sum(tokens.values()),
            "scheduled_spec_decode_tokens": {k: list(v) for k, v in drafts.items()},
            "finished_req_ids": ["done"],
        },
    )()


class _FakeStream:
    def __init__(self):
        self.waited = []
        self.entered = 0

    def wait_stream(self, other):
        self.waited.append(other)

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        return False


class _FakeEvent:
    def __init__(self):
        self.records = 0
        self.syncs = 0
        self.queries = 0
        self.done = False

    def record(self):
        self.records += 1
        self.done = False

    def synchronize(self):
        self.syncs += 1
        self.done = True

    def query(self):
        self.queries += 1
        return self.done


class _FakeCuda:
    """Stand-in for ``torch.cuda``: one current stream and a context manager."""

    def __init__(self, current):
        self.current = current

    def current_stream(self, device):
        return self.current

    def stream(self, stream):
        return stream


def make_readback(max_reqs=4, num_nodes=(3, 5)):
    cpu = torch.zeros(max_reqs, dtype=torch.int32)
    copy_stream = _FakeStream()
    event = _FakeEvent()
    main = object()
    with mock.patch.object(admitted, "_pinned_int32", lambda n: cpu):
        readback = admitted.AdmittedCountReadback(
            max_reqs,
            copy_stream,
            event_factory=lambda: event,
            stream_api=_FakeCuda(main),
        )
    return readback, cpu, copy_stream, event, main, torch.tensor(num_nodes, dtype=torch.int32)


class TestGear(unittest.TestCase):
    def test_smallest_gear_that_holds_width(self):
        self.assertEqual(admitted.gear_for(1, GEARS), 1)
        self.assertEqual(admitted.gear_for(2, GEARS), 17)
        self.assertEqual(admitted.gear_for(17, GEARS), 17)
        self.assertEqual(admitted.gear_for(18, GEARS), 33)
        self.assertEqual(admitted.gear_for(49, GEARS), 49)

    def test_no_gear_holds_width(self):
        self.assertIsNone(admitted.gear_for(50, GEARS))
        self.assertIsNone(admitted.gear_for(FULL, GEARS))

    def test_no_gears(self):
        self.assertIsNone(admitted.gear_for(1, ()))


class TestResolveNarrowedWidth(unittest.TestCase):
    def test_single_request_takes_its_own_gear(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        self.assertEqual(admitted.resolve_narrowed_width(out, {"a": 3}, budget=BUDGET, gears=GEARS), 17)
        self.assertEqual(admitted.resolve_narrowed_width(out, {"a": 16}, budget=BUDGET, gears=GEARS), 17)
        self.assertEqual(admitted.resolve_narrowed_width(out, {"a": 17}, budget=BUDGET, gears=GEARS), 33)
        self.assertEqual(admitted.resolve_narrowed_width(out, {"a": 0}, budget=BUDGET, gears=GEARS), 1)

    def test_batch_is_uniform_on_the_widest_gear(self):
        out = make_scheduler_output({"a": FULL, "b": FULL, "c": FULL}, {k: [-1] * BUDGET for k in "abc"})
        admitted_k = {"a": 2, "b": 40, "c": 20}
        self.assertEqual(admitted.resolve_narrowed_width(out, admitted_k, budget=BUDGET, gears=GEARS), 49)

    def test_full_budget_admission_does_not_narrow(self):
        out = make_scheduler_output({"a": FULL, "b": FULL}, {k: [-1] * BUDGET for k in "ab"})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2, "b": BUDGET}, budget=BUDGET, gears=GEARS))
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2, "b": 49}, budget=BUDGET, gears=GEARS))

    def test_prefill_request_keeps_full_width(self):
        out = make_scheduler_output({"a": FULL, "b": 7}, {"a": [-1] * BUDGET, "b": []})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2, "b": 1}, budget=BUDGET, gears=GEARS))

    def test_truncated_draft_keeps_full_width(self):
        out = make_scheduler_output({"a": 1 + 10}, {"a": [-1] * 10})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2}, budget=BUDGET, gears=GEARS))

    def test_unknown_admission_keeps_full_width(self):
        out = make_scheduler_output({"a": FULL, "b": FULL}, {k: [-1] * BUDGET for k in "ab"})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2}, budget=BUDGET, gears=GEARS))

    def test_missing_gear_keeps_full_width(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 50}, budget=BUDGET, gears=GEARS))
        self.assertIsNone(admitted.resolve_narrowed_width(out, {"a": 2}, budget=BUDGET, gears=()))

    def test_empty_batch(self):
        out = make_scheduler_output({}, {})
        self.assertIsNone(admitted.resolve_narrowed_width(out, {}, budget=BUDGET, gears=GEARS))

    def test_finished_request_not_in_batch_is_ignored(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        self.assertEqual(admitted.resolve_narrowed_width(out, {"a": 2, "gone": BUDGET}, budget=BUDGET, gears=GEARS), 17)


class TestNarrowSchedulerOutput(unittest.TestCase):
    def test_placeholders_follow_width(self):
        out = make_scheduler_output({"a": FULL, "b": FULL}, {k: [-1] * BUDGET for k in "ab"})
        narrowed = admitted.narrow_scheduler_output(out, 17, budget=BUDGET)
        self.assertEqual(narrowed.num_scheduled_tokens, {"a": 17, "b": 17})
        self.assertEqual(narrowed.total_num_scheduled_tokens, 34)
        self.assertEqual(narrowed.scheduled_spec_decode_tokens, {"a": [-1] * 16, "b": [-1] * 16})

    def test_root_only_has_no_drafts(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        narrowed = admitted.narrow_scheduler_output(out, 1, budget=BUDGET)
        self.assertEqual(narrowed.num_scheduled_tokens, {"a": 1})
        self.assertEqual(narrowed.total_num_scheduled_tokens, 1)
        self.assertEqual(narrowed.scheduled_spec_decode_tokens, {"a": []})

    def test_original_is_untouched_and_other_fields_survive(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        drafts = out.scheduled_spec_decode_tokens["a"]
        narrowed = admitted.narrow_scheduler_output(out, 33, budget=BUDGET)
        self.assertIsNot(narrowed, out)
        self.assertEqual(out.num_scheduled_tokens, {"a": FULL})
        self.assertEqual(out.total_num_scheduled_tokens, FULL)
        self.assertIs(out.scheduled_spec_decode_tokens["a"], drafts)
        self.assertEqual(len(drafts), BUDGET)
        self.assertEqual(narrowed.finished_req_ids, ["done"])

    def test_width_out_of_range(self):
        out = make_scheduler_output({"a": FULL}, {"a": [-1] * BUDGET})
        for width in (0, -1, FULL, BUDGET + 2):
            with self.assertRaises(ValueError):
                admitted.narrow_scheduler_output(out, width, budget=BUDGET)


class TestAdmittedCountReadback(unittest.TestCase):
    def test_take_without_record_is_none(self):
        readback, *_ = make_readback()
        self.assertIsNone(readback.take())

    def test_record_then_take_maps_request_ids_to_counts(self):
        readback, cpu, copy_stream, event, main, num_nodes = make_readback(num_nodes=(3, 5))
        readback.record(num_nodes, ["a", "b"])
        self.assertTrue(readback.pending)
        self.assertEqual(copy_stream.waited, [main])
        self.assertEqual(copy_stream.entered, 1)
        self.assertEqual(event.records, 1)
        self.assertEqual(event.syncs, 0)
        self.assertEqual(cpu.tolist(), [3, 5, 0, 0])
        self.assertEqual(readback.take(), {"a": 3, "b": 5})
        self.assertEqual(event.syncs, 1)
        self.assertFalse(readback.pending)
        self.assertIsNone(readback.take())
        self.assertEqual(event.syncs, 1)

    def test_record_ignores_empty_batch(self):
        readback, cpu, copy_stream, event, main, num_nodes = make_readback()
        readback.record(num_nodes[:0], [])
        self.assertFalse(readback.pending)
        self.assertEqual(copy_stream.entered, 0)
        self.assertIsNone(readback.take())

    def test_record_ignores_batch_larger_than_buffer(self):
        readback, cpu, copy_stream, event, main, num_nodes = make_readback(max_reqs=1)
        readback.record(num_nodes, ["a", "b"])
        self.assertFalse(readback.pending)

    def test_latest_batch_wins(self):
        readback, cpu, copy_stream, event, main, num_nodes = make_readback()
        readback.record(num_nodes, ["a", "b"])
        self.assertEqual(readback.take(), {"a": 3, "b": 5})
        readback.record(torch.tensor([7], dtype=torch.int32), ["c"])
        self.assertEqual(readback.take(), {"c": 7})

    def test_poll_without_record_is_none(self):
        readback, *_ = make_readback()
        self.assertIsNone(readback.poll())

    def test_poll_does_not_block_and_leaves_the_batch_pending(self):
        readback, cpu, copy_stream, event, main, num_nodes = make_readback(num_nodes=(3, 5))
        readback.record(num_nodes, ["a", "b"])
        self.assertIsNone(readback.poll())
        self.assertIsNone(readback.poll())
        self.assertEqual(event.queries, 2)
        self.assertEqual(event.syncs, 0)
        self.assertTrue(readback.pending)

    def test_poll_returns_once_the_copy_landed_and_consumes_it(self):
        readback, cpu, copy_stream, event, main, num_nodes = make_readback(num_nodes=(3, 5))
        readback.record(num_nodes, ["a", "b"])
        self.assertIsNone(readback.poll())
        event.done = True  # the copy landed
        self.assertEqual(readback.poll(), {"a": 3, "b": 5})
        self.assertEqual(event.syncs, 0)
        self.assertFalse(readback.pending)
        self.assertIsNone(readback.poll())
        self.assertIsNone(readback.take())

    def test_take_after_in_flight_poll_still_returns_the_batch(self):
        readback, cpu, copy_stream, event, main, num_nodes = make_readback(num_nodes=(3, 5))
        readback.record(num_nodes, ["a", "b"])
        self.assertIsNone(readback.poll())
        self.assertEqual(readback.take(), {"a": 3, "b": 5})
        self.assertEqual(event.syncs, 1)
        self.assertFalse(readback.pending)


class TestAdmittedWidthStats(unittest.TestCase):
    def test_summary_histogram(self):
        stats = admitted.AdmittedWidthStats()
        self.assertEqual(stats.summary(), "no samples")
        stats.record({"a": 3, "b": 40}, None)
        stats.record({"c": 20, "d": 2}, 33)
        summary = stats.summary()
        self.assertIn("steps=2 narrowed=1 reqs=4", summary)
        self.assertIn("mean=16.2", summary)
        self.assertIn("median=3", summary)
        self.assertIn("min=2 max=40", summary)
        self.assertIn("k<=16:2 k<=32:3 k<=48:4", summary)

    def test_summary_widths(self):
        stats = admitted.AdmittedWidthStats()
        stats.record({"a": 3}, 17)
        stats.record({"b": 3}, None)
        stats.record({"c": 40}, 49)
        self.assertIn("widths=17:1,49:1,full:1", stats.summary())


@dataclass(frozen=True)
class _Desc:
    """Stand-in for the frozen ``BatchExecutionDescriptor`` of the core."""

    num_tokens: int
    num_reqs: int | None
    uniform_token_count: int | None
    num_active_loras: int = 0
    num_ubatches: int = 1
    max_query_len: int | None = None


def _desc(num_tokens, num_reqs, uniform_token_count, num_active_loras=0, **fields):
    return _Desc(num_tokens, num_reqs, uniform_token_count, num_active_loras, **fields)


def _dispatch(table, num_reqs, num_tokens, uniform_token_count):
    """Mirror of the core dispatch over a token-keyed table."""
    for desc in table.get((num_tokens, 0), []):
        if (
            desc.uniform_token_count == uniform_token_count
            and desc.num_reqs >= num_reqs
            and desc.num_tokens >= num_tokens
        ):
            return desc
    return None


class TestGearLayouts(unittest.TestCase):
    def test_capture_sizes_are_gears_without_the_plain_decode_row(self):
        self.assertEqual(admitted.gear_widths([1, 17, 33, 49, 65], 65), (17, 33, 49, 65))
        self.assertEqual(admitted.gear_widths([1, 17, 33, 49, 65], 33), (17, 33))
        self.assertEqual(admitted.gear_widths([1], 65), ())

    def test_single_request_captures_one_graph_per_gear(self):
        layouts = admitted.gear_layouts([1, 17, 33, 49, 65], (17, 33, 49, 65), 1)
        self.assertEqual(layouts, [(17, 1, 17), (33, 1, 33), (49, 1, 49), (65, 1, 65)])

    def test_gear_must_split_the_size_within_the_request_limit(self):
        layouts = admitted.gear_layouts([1, 17, 33, 49, 65, 130], (17, 33, 49, 65), 2)
        self.assertIn((130, 2, 65), layouts)
        self.assertIn((65, 1, 65), layouts)
        # 130 rows do not split into 17/33/49-row requests.
        self.assertFalse(any(n == 2 and w in (17, 33, 49) for _, n, w in layouts))
        self.assertIn((66, 2, 33), admitted.gear_layouts([66], (33,), 2))
        self.assertEqual(admitted.gear_layouts([34], (33,), 2), [])


class TestServedGears(unittest.TestCase):
    def test_single_request_serves_every_narrower_gear(self):
        descs = [_desc(17, 1, 17), _desc(33, 1, 33), _desc(49, 1, 49), _desc(65, 1, 65)]
        self.assertEqual(admitted.served_gears(descs, 65, 1), (17, 33, 49))

    def test_gear_without_a_full_batch_graph_is_not_served(self):
        descs = [_desc(17, 1, 17), _desc(130, 2, 65), _desc(130, 1, 65)]
        self.assertEqual(admitted.served_gears(descs, 65, 2), ())
        descs.append(_desc(34, 2, 17))
        self.assertEqual(admitted.served_gears(descs, 65, 2), (17,))

    def test_piecewise_and_full_width_are_ignored(self):
        self.assertEqual(admitted.served_gears([_desc(17, None, None), _desc(65, 1, 65)], 65, 1), ())


class TestTokenKeyedCandidates(unittest.TestCase):
    def test_every_token_count_lists_the_smallest_graphs_that_hold_it(self):
        descs = [_desc(17, 1, 17), _desc(33, 1, 33), _desc(65, 1, 65)]
        table = admitted.token_keyed_candidates(descs, [0])
        for tokens in range(0, 18):
            self.assertEqual(table[(tokens, 0)], [descs[0]])
        for tokens in range(18, 34):
            self.assertEqual(table[(tokens, 0)], [descs[1]])
        for tokens in range(34, 66):
            self.assertEqual(table[(tokens, 0)], [descs[2]])
        self.assertNotIn((66, 0), table)

    def test_same_token_count_orders_by_request_count(self):
        descs = [_desc(34, 2, 17), _desc(34, 1, 34)]
        table = admitted.token_keyed_candidates(descs, [0])
        self.assertEqual(table[(34, 0)], [descs[1], descs[0]])

    def test_lora_cases_are_kept_apart(self):
        descs = [_desc(17, 1, 17, 0), _desc(17, 1, 17, 1)]
        table = admitted.token_keyed_candidates(descs, [0, 1])
        self.assertEqual(table[(17, 0)], [descs[0]])
        self.assertEqual(table[(17, 1)], [descs[1]])


class TestGearDispatch(unittest.TestCase):
    def _table(self, sizes, max_num_reqs):
        gears = admitted.gear_widths(sizes, FULL)
        descs = [_desc(*layout) for layout in admitted.gear_layouts(sizes, gears, max_num_reqs)]
        return gears, admitted.token_keyed_candidates(descs, [0])

    def test_narrowed_batch_takes_the_graph_of_its_gear(self):
        gears, table = self._table([1, 17, 33, 49, 65], 1)
        for width in gears:
            self.assertEqual(_dispatch(table, 1, width, width).num_tokens, width)

    def test_nothing_admitted_takes_the_smallest_tree_gear(self):
        gears, table = self._table([1, 17, 33, 49, 65], 1)
        width = admitted.gear_for(1, gears)
        self.assertEqual(width, 17)
        self.assertEqual(_dispatch(table, 1, width, width).num_tokens, 17)

    def test_batch_without_a_graph_for_its_gear_stays_on_the_full_width(self):
        sizes = [1, 17, 33, 49, 65, 130]
        gears, table = self._table(sizes, 2)
        self.assertEqual(gears, (17, 33, 49, 65))
        # Two requests at gear 17 would need a 34-row graph, which is not captured.
        self.assertIsNone(_dispatch(table, 2, 34, 17))
        self.assertEqual(_dispatch(table, 2, 130, 65).num_tokens, 130)
        # So the model runner must not narrow such a batch at all.
        descs = [_desc(*layout) for layout in admitted.gear_layouts(sizes, gears, 2)]
        self.assertEqual(admitted.served_gears(descs, FULL, 2), ())


def _core_descs(sizes, max_num_reqs=1):
    """What the core builds under a decode-only graph mode: every capture size
    is rounded up to the decode query length and collapses into one descriptor
    per request count."""
    descs = []
    for size in sizes:
        rounded = -(-size // FULL) * FULL
        num_reqs = rounded // FULL
        if num_reqs > max_num_reqs:
            continue
        desc = _desc(rounded, num_reqs, FULL)
        if desc not in descs:
            descs.append(desc)
    return descs


class TestFullWidthRemap(unittest.TestCase):
    def test_uniform_core_descriptor_is_kept(self):
        desc = _desc(65, 1, 65)
        self.assertEqual(admitted.full_width_remap([desc], FULL, 1), [(desc, desc)])

    def test_token_counted_descriptor_becomes_uniform(self):
        desc = _desc(130, 2, None)
        self.assertEqual(admitted.full_width_remap([desc], FULL, 2), [(desc, _desc(130, 2, 65))])

    def test_other_widths_and_request_counts_are_left_out(self):
        self.assertEqual(admitted.full_width_remap([_desc(17, 1, None), _desc(130, 2, None)], FULL, 1), [])
        self.assertEqual(admitted.full_width_remap([_desc(16, 1, 16)], FULL, 1), [])


class TestGearCaptureDescs(unittest.TestCase):
    SIZES = [1, 17, 33, 49, 65]

    def test_rounded_core_descriptors_still_yield_one_graph_per_size(self):
        core = _core_descs(self.SIZES)
        self.assertEqual([(d.num_tokens, d.num_reqs, d.uniform_token_count) for d in core], [(65, 1, 65)])
        descs = admitted.gear_capture_descs(core, self.SIZES, FULL, 1)
        self.assertEqual(
            [(d.num_tokens, d.num_reqs, d.uniform_token_count) for d in descs],
            [(65, 1, 65), (49, 1, 49), (33, 1, 33), (17, 1, 17)],
        )

    def test_token_counted_core_descriptors_template_the_same_graphs(self):
        # Cores that keep one descriptor per size template the same graphs.
        per_size = [_desc(size, 1, None) for size in self.SIZES]
        self.assertEqual(
            admitted.gear_capture_descs(per_size, self.SIZES, FULL, 1),
            admitted.gear_capture_descs(_core_descs(self.SIZES), self.SIZES, FULL, 1),
        )

    def test_draft_depth_size_joins_the_gears(self):
        # The platform merges 1 + draft_depth (16) into the capture sizes.
        sizes = [1, 16, 17, 33, 49, 65]
        descs = admitted.gear_capture_descs(_core_descs(sizes), sizes, FULL, 1)
        self.assertEqual([d.uniform_token_count for d in descs], [65, 49, 33, 17, 16])

    def test_microbatch_graphs_are_left_out(self):
        core = _core_descs([17, 33])
        core.append(_desc(34, 2, None, num_ubatches=2))
        descs = admitted.gear_capture_descs(core, [17, 33], FULL, 2)
        self.assertEqual(
            [(d.num_tokens, d.num_reqs, d.num_ubatches) for d in descs], [(65, 1, 1), (33, 1, 1), (17, 1, 1)]
        )

    def test_sizes_beyond_the_full_width_split_by_request_count(self):
        sizes = [1, 17, 33, 49, 65, 130]
        descs = admitted.gear_capture_descs(_core_descs(sizes, 2), sizes, FULL, 2)
        self.assertEqual(
            [(d.num_tokens, d.num_reqs, d.uniform_token_count) for d in descs],
            [(130, 2, 65), (65, 1, 65), (49, 1, 49), (33, 1, 33), (17, 1, 17)],
        )

    def test_full_width_survives_without_a_full_width_size(self):
        sizes = [1, 17, 33, 49]
        descs = admitted.gear_capture_descs(_core_descs(sizes), sizes, FULL, 1)
        self.assertEqual(
            [(d.num_tokens, d.uniform_token_count) for d in descs], [(65, 65), (49, 49), (33, 33), (17, 17)]
        )

    def test_no_full_graphs_yields_nothing(self):
        self.assertEqual(admitted.gear_capture_descs([], self.SIZES, FULL, 1), [])
        self.assertEqual(
            admitted.served_gears(admitted.gear_capture_descs(_core_descs([1]), [1], FULL, 1), FULL, 1), ()
        )


class TestTreeQueryWidths(unittest.TestCase):
    def setUp(self):
        tree_spec._CAPTURED_TREE_WIDTHS = None
        _TREE_CONFIG[0] = SimpleNamespace(budget=BUDGET, tau=0.2)

    def test_without_tau_only_the_full_width_is_tree_shaped(self):
        _TREE_CONFIG[0] = SimpleNamespace(budget=BUDGET, tau=0.0)
        self.assertEqual(tree_spec.tree_query_widths(), frozenset({FULL}))
        self.assertEqual(tree_spec.tree_batch_width(FULL, 1), FULL)
        self.assertEqual(tree_spec.tree_batch_width(2 * FULL, 2), FULL)
        self.assertIsNone(tree_spec.tree_batch_width(17, 1))
        self.assertIsNone(tree_spec.tree_batch_width(34, 2))
        self.assertIsNone(tree_spec.tree_verify_shape(34))
        self.assertFalse(tree_spec.is_tree_verification_capture_shape(17, 1))
        self.assertFalse(tree_spec.seq_lens_are_tree_query(torch.tensor([17]), 1))
        self.assertTrue(tree_spec.seq_lens_are_tree_query(torch.tensor([FULL]), 1))

    def test_tau_without_captured_gears_keeps_the_full_width(self):
        self.assertEqual(tree_spec.tree_query_widths(), frozenset({FULL}))
        self.assertIsNone(tree_spec.tree_batch_width(17, 1))

    def test_registered_widths_are_pinned_and_always_include_the_full_width(self):
        tree_spec.register_tree_query_widths([16, 17, 33, 49])
        self.assertEqual(tree_spec.tree_query_widths(), frozenset({16, 17, 33, 49, FULL}))

    def test_narrowed_batches_resolve_to_their_gear(self):
        tree_spec.register_tree_query_widths([FULL, 49, 33, 17, 16])
        for width in (16, 17, 33, 49, FULL):
            self.assertEqual(tree_spec.tree_batch_width(width, 1), width)
            self.assertEqual(tree_spec.tree_verify_shape(2 * width), (2, width))
            self.assertTrue(tree_spec.is_tree_verification_capture_shape(width, 1))
            self.assertTrue(tree_spec.seq_lens_are_tree_query(torch.tensor([width]), 1))
        self.assertEqual(tree_spec.tree_batch_width(34, 2), 17)
        self.assertIsNone(tree_spec.tree_batch_width(18, 1))
        self.assertIsNone(tree_spec.tree_batch_width(33, 2))
        self.assertIsNone(tree_spec.tree_batch_width(0, 1))
        self.assertIsNone(tree_spec.tree_batch_width(17, 0))
        self.assertFalse(tree_spec.seq_lens_are_tree_query(torch.tensor([17, 18]), 2))
        self.assertTrue(tree_spec.seq_lens_are_tree_query(torch.tensor([17, 33]), 2))

    def test_no_tree_config_shapes_nothing(self):
        _TREE_CONFIG[0] = None
        self.assertEqual(tree_spec.tree_query_widths(), frozenset())
        self.assertIsNone(tree_spec.tree_batch_width(FULL, 1))


if __name__ == "__main__":
    unittest.main()
