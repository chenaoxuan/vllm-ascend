"""A narrowed (tau) tree step must fill the tree attention mask once per step.

``get_attention_mask`` runs once per attention group. The mask cache behind it
is keyed on the identity of the visibility tensor, so the groups after the
first reuse the filled mask only if they all see the same (narrowed) view.
"""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

_REPO = Path(__file__).resolve().parents[3]
_BUDGET = 64
_FULL = _BUDGET + 1
_GEARS = (17, 33, 49, _FULL)
_TREE_CONFIG = [SimpleNamespace(budget=_BUDGET, tau=0.2)]


class _Fill:
    """Stand-in for the Triton tree mask fill: counts calls, copies the view."""

    def __init__(self):
        self.calls = []

    def __call__(self, attn_mask, visibility, root_kv_positions):
        self.calls.append((tuple(attn_mask.shape), tuple(visibility.shape), int(root_kv_positions[0])))
        width = visibility.shape[-1]
        # Row 0 is the root; the admitted slot rows follow it.
        attn_mask[:, :, 1 : 1 + width, :width].copy_(visibility.unsqueeze(1))


def _load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stub_modules(fill):
    vllm = ModuleType("vllm")
    vllm.config = ModuleType("vllm.config")
    vllm.config.VllmConfig = object
    ascend = ModuleType("vllm_ascend")
    ascend.attention = ModuleType("vllm_ascend.attention")
    ascend_config = ModuleType("vllm_ascend.ascend_config")
    ascend_config.get_tree_spec_config = lambda vllm_config=None: _TREE_CONFIG[0]
    forward_context = ModuleType("vllm_ascend.ascend_forward_context")
    forward_context._EXTRA_CTX = SimpleNamespace(is_draft_model=False, capturing=False)
    ascend.ascend_config = ascend_config
    ascend.ascend_forward_context = forward_context
    ascend.platform = ModuleType("vllm_ascend.platform")
    ascend.platform.ModelConfig = object
    ascend.utils = ModuleType("vllm_ascend.utils")
    ascend.utils.singleton = lambda cls: cls
    ascend.ops = ModuleType("vllm_ascend.ops")
    ascend.ops.triton = ModuleType("vllm_ascend.ops.triton")
    ascend.ops.triton.spec_decode = ModuleType("vllm_ascend.ops.triton.spec_decode")
    ascend.ops.triton.spec_decode.tree = ModuleType("vllm_ascend.ops.triton.spec_decode.tree")
    fill_module = ModuleType("vllm_ascend.ops.triton.spec_decode.tree.attention_mask")
    fill_module.fill_tree_attention_mask_triton = fill
    return {
        "vllm": vllm,
        "vllm.config": vllm.config,
        "vllm_ascend": ascend,
        "vllm_ascend.ascend_config": ascend_config,
        "vllm_ascend.ascend_forward_context": forward_context,
        "vllm_ascend.platform": ascend.platform,
        "vllm_ascend.utils": ascend.utils,
        "vllm_ascend.attention": ascend.attention,
        "vllm_ascend.ops": ascend.ops,
        "vllm_ascend.ops.triton": ascend.ops.triton,
        "vllm_ascend.ops.triton.spec_decode": ascend.ops.triton.spec_decode,
        "vllm_ascend.ops.triton.spec_decode.tree": ascend.ops.triton.spec_decode.tree,
        "vllm_ascend.ops.triton.spec_decode.tree.attention_mask": fill_module,
    }


class TestTreeMaskGroupReuse(unittest.TestCase):
    def setUp(self):
        self.fill = _Fill()
        modules = _stub_modules(self.fill)
        # The stubs stay live for the whole test: the Triton fill is imported
        # lazily on the first cache miss.
        patcher = mock.patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tree_spec = _load_path("vllm_ascend.attention.tree_spec", _REPO / "vllm_ascend/attention/tree_spec.py")
        self.mask_module = _load_path(
            "vllm_ascend.attention.attention_mask", _REPO / "vllm_ascend/attention/attention_mask.py"
        )
        self.tree_spec._CAPTURED_TREE_WIDTHS = None
        self.tree_spec.register_tree_query_widths(list(_GEARS))
        _TREE_CONFIG[0] = SimpleNamespace(budget=_BUDGET, tau=0.2)
        self.builder = self.mask_module.AttentionMaskBuilder(torch.device("cpu"))
        self.builder.configure_tree_mask(1, _FULL, 256)
        self.model_config = SimpleNamespace(runner_type="inferencer")
        gen = torch.Generator().manual_seed(0)
        self.source = torch.rand((1, _BUDGET, _BUDGET), generator=gen) < 0.5

    def step_common(self, width):
        """The per-step metadata every attention group of the batch shares."""
        return SimpleNamespace(
            seq_lens=torch.tensor([100]),
            query_start_loc=torch.tensor([0, width]),
            query_start_loc_cpu=torch.tensor([0, width]),
            max_query_len=width,
        )

    def group(self, visibility, width, common):
        """One attention group asking for the mask of a ``width``-row batch."""
        return self.builder.get_attention_mask(
            True,
            self.model_config,
            tree_visibility=visibility,
            seq_lens=common.seq_lens,
            num_decode=1,
            num_tokens=width,
            for_capture=False,
            common_attn_metadata=common,
        )

    def test_narrowed_step_fills_once_for_all_groups(self):
        common = self.step_common(17)
        masks = [self.group(self.source, 17, common) for _ in range(4)]
        self.assertEqual(len(self.fill.calls), 1)
        self.assertEqual(self.fill.calls[0][1], (1, 16, 16))
        for other in masks[1:]:
            # Same filled rows, viewed through the per-call slice object.
            self.assertEqual((other.shape, other.data_ptr()), (masks[0].shape, masks[0].data_ptr()))
        self.assertTrue(torch.equal(masks[0][0, 0, 1:, :16], self.source[0, :16, :16]))

    def test_full_width_step_fills_once_for_all_groups(self):
        common = self.step_common(_FULL)
        masks = [self.group(self.source, _FULL, common) for _ in range(4)]
        self.assertEqual(len(self.fill.calls), 1)
        self.assertEqual(self.fill.calls[0][1], (1, _BUDGET, _BUDGET))
        for other in masks[1:]:
            # Same filled rows, viewed through the per-call slice object.
            self.assertEqual((other.shape, other.data_ptr()), (masks[0].shape, masks[0].data_ptr()))
        self.assertTrue(torch.equal(masks[0][0, 0, 1:, :_BUDGET], self.source[0]))

    def test_next_step_refills_for_a_new_visibility_object(self):
        first = self.group(self.source, 17, self.step_common(17))
        self.assertEqual(len(self.fill.calls), 1)
        second_source = ~self.source
        second = self.group(second_source, 17, self.step_common(17))
        self.assertEqual(len(self.fill.calls), 2)
        self.assertTrue(torch.equal(second[0, 0, 1:, :16], second_source[0, :16, :16]))
        self.assertFalse(torch.equal(first[0, 0, 1:, :16], self.source[0, :16, :16]))

    def test_width_change_refills(self):
        self.group(self.source, 17, self.step_common(17))
        wider = self.group(self.source, 33, self.step_common(33))
        self.assertEqual(len(self.fill.calls), 2)
        self.assertEqual([c[1] for c in self.fill.calls], [(1, 16, 16), (1, 32, 32)])
        self.assertTrue(torch.equal(wider[0, 0, 1:, :32], self.source[0, :32, :32]))

    def test_view_is_stable_per_source_and_width(self):
        narrow = self.builder._narrowed_tree_visibility
        view = narrow(self.source, 16)
        self.assertIs(narrow(self.source, 16), view)
        self.assertEqual(tuple(view.shape), (1, 16, 16))
        self.assertEqual(view.data_ptr(), self.source.data_ptr())
        self.assertIsNot(narrow(self.source, 32), view)
        other = self.source.clone()
        self.assertIsNot(narrow(other, 16), view)


if __name__ == "__main__":
    unittest.main()
