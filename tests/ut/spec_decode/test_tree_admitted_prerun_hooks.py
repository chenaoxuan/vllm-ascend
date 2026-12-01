# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The regular path of a step hands out the state its pre-run built for the predicted width.

Needs ``vllm`` (the NPU container): the runner is the real ``NPUModelRunner``
and the model state a stand-in with the real signatures that counts how often
its own ``preprocess_state`` / ``prepare_attn`` bodies ran. The pre-run must
record the inputs it ran on, otherwise the hooks never recognise the call of
the regular path and the whole state preparation runs twice per step.
"""

import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.spec_decode.tree import admitted_prerun as prerun


class _State:
    """Model state stand-in: the real signatures, counting the real runs."""

    _align_mode = False

    def __init__(self) -> None:
        self.preprocess_runs = 0
        self.prepare_runs = 0
        self.attn_metadata = None
        self._mamba_state_idx_gpu = torch.zeros(4, dtype=torch.int32)
        self.num_accepted_tokens_gpu = torch.zeros(4, dtype=torch.int32)

    def preprocess_state(self, input_batch, block_tables, kv_cache_config, num_computed_tokens):
        self.preprocess_runs += 1
        if self._align_mode:
            idx = input_batch.idx_mapping[: input_batch.num_reqs]
            # The real kernel advances the state slot of every request.
            self._mamba_state_idx_gpu[idx] += 1
            self.num_accepted_tokens_gpu[idx] += 1

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        # The real builders poll the read-back between their sub-steps.
        prerun.speculative_checkpoint()
        self.prepare_runs += 1
        self.attn_metadata = {"built_for": input_batch, "run": self.prepare_runs}
        return self.attn_metadata


class _Readback:
    """``k`` still in flight for the whole test."""

    def __init__(self) -> None:
        self.polls = 0

    def poll(self):
        self.polls += 1
        return None


class _Harness:
    def __init__(self, align_mode: bool = False) -> None:
        self.state = _State()
        self.state._align_mode = align_mode
        self.readback = _Readback()
        self.groups = object()
        self.kv = object()
        self.num_computed = object()
        self.runner = NPUModelRunner.__new__(NPUModelRunner)
        self.runner.model_state = self.state
        self.runner.attn_groups = self.groups
        self.runner.kv_cache_config = self.kv
        self.runner.req_states = SimpleNamespace(num_computed_tokens=SimpleNamespace(gpu=self.num_computed))
        self.runner.tree_shape = SimpleNamespace(draft_node_budget=64)
        self.runner.cudagraph_manager = None
        self.runner.draft_tokens_handler = SimpleNamespace(admitted=self.readback)
        self.runner._prerun_stats = prerun.PrerunStats()
        self.runner._install_speculative_state_hooks()
        self.ib = SimpleNamespace(idx_mapping=torch.zeros(1, dtype=torch.long), num_reqs=1)
        self.bt, self.slot = (object(),), object()
        self.desc = SimpleNamespace(cg_mode="FULL")
        self.step = prerun.PrerunStep(scheduler_output=object())
        self.spec = prerun.SpeculativeState(17, self.step.scheduler_output)
        self.step.spec = self.spec
        self.runner._prerun_step = self.step
        self.runner._prerun_state(self.step, self.spec, self.ib, self.bt, self.slot, self.desc)

    def regular_preprocess(self, input_batch=None, block_tables=None):
        return self.state.preprocess_state(
            input_batch if input_batch is not None else self.ib,
            block_tables if block_tables is not None else self.bt,
            self.kv,
            self.num_computed,
        )

    def regular_prepare(self, input_batch=None, block_tables=None, slot_mappings=None, cudagraph_mode="FULL"):
        return self.state.prepare_attn(
            input_batch if input_batch is not None else self.ib,
            cudagraph_mode,
            block_tables if block_tables is not None else self.bt,
            slot_mappings if slot_mappings is not None else self.slot,
            self.groups,
            self.kv,
            for_capture=False,
        )


class PrerunStateHandoverTest(unittest.TestCase):
    def test_the_pre_run_records_the_inputs_it_ran_on(self):
        h = _Harness()
        self.assertIs(h.spec.input_batch, h.ib)
        self.assertIs(h.spec.block_tables, h.bt)
        self.assertIs(h.spec.slot_mappings, h.slot)
        self.assertIs(h.spec.desc, h.desc)
        self.assertIs(h.spec.attn_groups, h.groups)
        self.assertIs(h.spec.kv_cache_config, h.kv)
        self.assertEqual(h.spec.cg_mode, "FULL")
        self.assertTrue(h.spec.complete)
        self.assertEqual((h.state.preprocess_runs, h.state.prepare_runs), (1, 1))

    def test_the_regular_path_hands_out_the_pre_run_without_building_again(self):
        h = _Harness()
        prepared = h.spec.prepared_attn
        self.assertIsNone(h.regular_preprocess())
        self.assertIs(h.regular_prepare(), prepared)
        self.assertIs(h.state.attn_metadata, prepared)
        self.assertEqual((h.state.preprocess_runs, h.state.prepare_runs), (1, 1))
        self.assertEqual((h.runner._prerun_stats.state_reused, h.runner._prerun_stats.state_drop), (1, 0))
        self.assertTrue(h.spec.preprocess_consumed)
        # The next step has no preparation: the real method runs.
        h.runner._prerun_step = None
        built = h.regular_prepare()
        self.assertIsNot(built, prepared)
        self.assertEqual(built["run"], 2)
        self.assertEqual((h.state.preprocess_runs, h.state.prepare_runs), (1, 2))

    def test_other_inputs_drop_the_pre_run_and_run_the_real_thing(self):
        h = _Harness()
        other = object()
        prepared = h.spec.prepared_attn
        h.regular_preprocess(input_batch=other)
        self.assertEqual(h.state.preprocess_runs, 2)
        self.assertIsNone(h.step.spec)
        self.assertIsNone(h.spec.prepared_attn)
        self.assertFalse(h.spec.complete)
        built = h.regular_prepare(input_batch=other)
        self.assertEqual(h.state.prepare_runs, 2)
        self.assertIsNot(built, prepared)
        self.assertEqual((h.runner._prerun_stats.state_reused, h.runner._prerun_stats.state_drop), (0, 1))

    def test_a_drop_after_the_preprocess_was_consumed_does_not_run_it_again(self):
        h = _Harness()
        self.assertIsNone(h.regular_preprocess())
        built = h.regular_prepare(cudagraph_mode="NONE")
        self.assertEqual(h.state.prepare_runs, 2)
        self.assertEqual(h.state.preprocess_runs, 1)
        self.assertIs(h.state.attn_metadata, built)
        self.assertEqual((h.runner._prerun_stats.state_reused, h.runner._prerun_stats.state_drop), (0, 1))

    def test_a_dropped_pre_run_puts_the_mamba_state_slots_back(self):
        h = _Harness(align_mode=True)
        self.assertEqual(h.state._mamba_state_idx_gpu.tolist(), [1, 0, 0, 0])
        self.assertEqual(h.state.num_accepted_tokens_gpu.tolist(), [1, 0, 0, 0])
        # Another batch of the same request set: the real preprocess runs on it.
        other = SimpleNamespace(idx_mapping=torch.zeros(1, dtype=torch.long), num_reqs=1)
        self.assertIsNone(h.regular_preprocess(input_batch=other))
        # Put back to the snapshot, then advanced once by the real preprocess.
        self.assertEqual(h.state._mamba_state_idx_gpu.tolist(), [1, 0, 0, 0])
        self.assertEqual(h.state.num_accepted_tokens_gpu.tolist(), [1, 0, 0, 0])
        self.assertEqual(h.runner._prerun_stats.state_drop, 1)

    def test_the_consumed_pre_run_keeps_the_advanced_mamba_state_slots(self):
        h = _Harness(align_mode=True)
        self.assertIsNone(h.regular_preprocess())
        self.assertEqual(h.state._mamba_state_idx_gpu.tolist(), [1, 0, 0, 0])


class PrerunStatsSummaryTest(unittest.TestCase):
    def test_the_handover_counters_are_printed(self):
        stats = prerun.PrerunStats()
        self.assertEqual((stats.state_reused, stats.state_drop), (0, 0))
        self.assertIn("state_reused=0 state_drop=0", stats.summary())


if __name__ == "__main__":
    unittest.main()
