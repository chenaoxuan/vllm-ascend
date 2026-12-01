# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-device checks: the tree kernel publishes cumulative scores for tau pruning."""

import math
import unittest

import pytest
import torch

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
pytestmark = pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")

if _HAS_NPU:
    from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_tree_from_sorted_child_scores
    from vllm_ascend.worker.v2.spec_decode.tree.confidence_prune import apply_confidence_prune
    from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout

FIELDS = ("tokens", "depths", "parents", "num_nodes", "visibility", "first_child", "next_sibling", "node_scores")


def make_layout(requests, budget, device):
    return TreeLayout(
        tokens=torch.zeros((requests, budget), dtype=torch.int64, device=device),
        depths=torch.zeros((requests, budget), dtype=torch.int32, device=device),
        parents=torch.full((requests, budget), -1, dtype=torch.int32, device=device),
        num_nodes=torch.zeros((requests,), dtype=torch.int32, device=device),
        visibility=torch.zeros((requests, budget, budget), dtype=torch.bool, device=device),
        first_child=torch.full((requests, budget + 1), -1, dtype=torch.int32, device=device),
        next_sibling=torch.full((requests, budget + 1), -1, dtype=torch.int32, device=device),
        node_scores=torch.zeros((requests, budget), dtype=torch.float32, device=device),
    )


def clone_layout(layout):
    return TreeLayout(**{name: getattr(layout, name).clone() for name in FIELDS})


def lattice(requests, depth, candidates, width, device, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, 1000, (requests, depth, candidates), generator=generator).to(device)
    # Emulate ``topk(log_softmax(...), sorted=True)``: descending child rows.
    values = -torch.rand(requests, depth, candidates, width, generator=generator) * 4.0
    values = values.sort(dim=-1, descending=True).values.to(device)
    slots = torch.arange(width).view(1, 1, 1, width).expand(requests, depth, candidates, width).to(device)
    return ids, values, slots.contiguous()


def reachable(tree, r):
    """Mirror the verifier: walk first_child / next_sibling from the root.

    Siblings are always followed; only a node inside the request's verifiable
    bound (``num_nodes``) is ever descended into.
    """
    budget = tree.tokens.shape[1]
    bound = int(tree.num_nodes[r])
    seen, stack = set(), [int(tree.first_child[r, 0])]
    while stack:
        node = stack.pop()
        if node <= 0 or node > budget or node in seen:
            continue
        seen.add(node)
        stack.append(int(tree.next_sibling[r, node]))
        if node <= bound:
            stack.append(int(tree.first_child[r, node]))
    return {node for node in seen if node <= bound}


def check_truncated_prune(test, layout, result, tau):
    """The admitted nodes are a slot prefix and exactly the nodes the verifier reaches."""
    keep, count = result.keep.cpu(), result.admitted_count.cpu()
    scores, parents, depths = (getattr(layout, name).cpu() for name in ("node_scores", "parents", "depths"))
    num_nodes = layout.num_nodes.cpu()
    requests, budget = layout.tokens.shape
    for r in range(requests):
        k = int(count[r])
        test.assertEqual(k, int((scores[r] >= math.log(tau)).sum()), r)
        test.assertEqual(int(num_nodes[r]), k, r)
        test.assertEqual(keep[r].tolist(), [i < k for i in range(budget)], r)
        # A parent is never selected after its child, so the prefix is a tree.
        for slot in range(1, k):
            parent = int(parents[r, slot])
            test.assertTrue(0 <= parent <= slot, (r, slot, parent))
            if parent == 0:
                test.assertEqual(int(depths[r, slot]), 1)
            else:
                test.assertEqual(int(depths[r, slot]), int(depths[r, parent - 1]) + 1)
        test.assertEqual(reachable(layout, r), set(range(1, k + 1)), r)
        test.assertFalse(layout.visibility[r, k:].cpu().any(), r)
        test.assertFalse(layout.visibility[r, :, k:].cpu().any(), r)


class KernelScoresTest(unittest.TestCase):
    def test_scores_follow_best_first_order(self):
        device = torch.device("npu:0")
        requests, depth, candidates, width, budget = 3, 4, 8, 4, 12
        layout = make_layout(requests, budget, device)
        ids, values, slots = lattice(requests, depth, candidates, width, device)
        build_tree_from_sorted_child_scores(ids, values, slots, layout)
        scores, parents, depths = (t.cpu() for t in (layout.node_scores, layout.parents, layout.depths))
        self.assertEqual(layout.num_nodes.cpu().tolist(), [budget] * requests)
        for r in range(requests):
            # First selected node is the root's best child.
            self.assertAlmostEqual(scores[r, 0].item(), values[r, 0, 0, 0].item(), places=5)
            # Best-first selection: cumulative scores never increase.
            self.assertTrue(torch.all(scores[r, 1:] <= scores[r, :-1] + 1e-6), scores[r])
            for slot in range(1, budget):
                # Node ids grow with the selection order: a child is selected
                # after its parent, and a root child has parent id 0.
                parent = int(parents[r, slot])
                self.assertTrue(0 <= parent <= slot, (r, slot, parent))
                if parent == 0:
                    self.assertEqual(int(depths[r, slot]), 1)
                else:
                    self.assertLessEqual(scores[r, slot].item(), scores[r, parent - 1].item() + 1e-6)
                    self.assertEqual(int(depths[r, slot]), int(depths[r, parent - 1]) + 1)

    def test_without_scores_buffer_kernel_matches(self):
        device = torch.device("npu:0")
        requests, depth, candidates, width, budget = 2, 3, 8, 4, 10
        ids, values, slots = lattice(requests, depth, candidates, width, device, seed=7)
        with_scores = make_layout(requests, budget, device)
        without = make_layout(requests, budget, device)
        without.node_scores = None
        build_tree_from_sorted_child_scores(ids, values, slots, with_scores)
        build_tree_from_sorted_child_scores(ids, values, slots, without)
        for name in ("tokens", "depths", "parents", "visibility", "first_child", "next_sibling", "num_nodes"):
            self.assertTrue(torch.equal(getattr(with_scores, name), getattr(without, name)), name)
        self.assertEqual(without.node_scores, None)


class PruneTest(unittest.TestCase):
    def _built(self, requests=4, depth=4, candidates=8, width=4, budget=16, seed=11):
        device = torch.device("npu:0")
        ids, values, slots = lattice(requests, depth, candidates, width, device, seed=seed)
        layout = make_layout(requests, budget, device)
        build_tree_from_sorted_child_scores(ids, values, slots, layout)
        return layout

    def test_pruned_tree_only_reaches_kept_nodes(self):
        layout = self._built()
        before = {name: getattr(layout, name).clone() for name in FIELDS}
        tau = math.exp(-2.0)
        result = apply_confidence_prune(layout, tau=tau)
        check_truncated_prune(self, layout, result, tau)
        counts = result.admitted_count.cpu().tolist()
        self.assertTrue(any(0 < k < layout.tokens.shape[1] for k in counts), counts)
        # Only num_nodes and the visibility of cut nodes change.
        for name in ("tokens", "depths", "parents", "first_child", "next_sibling", "node_scores"):
            self.assertTrue(torch.equal(getattr(layout, name), before[name]), name)
        # Admitted nodes keep exactly the ancestor visibility they had.
        for r, k in enumerate(counts):
            self.assertTrue(torch.equal(layout.visibility[r, :k, :k], before["visibility"][r, :k, :k]), (r, k))

    def test_nothing_admitted_publishes_zero_nodes(self):
        layout = self._built()
        result = apply_confidence_prune(layout, tau=1.0)
        self.assertEqual(result.admitted_count.cpu().tolist(), [0] * layout.tokens.shape[0])
        for r in range(layout.tokens.shape[0]):
            self.assertEqual(reachable(layout, r), set())
        self.assertFalse(layout.visibility.any())

    def test_everything_admitted_only_rewrites_the_count(self):
        layout = self._built()
        before = {name: getattr(layout, name).clone() for name in FIELDS}
        result = apply_confidence_prune(layout, tau=1e-6)
        budget = layout.tokens.shape[1]
        self.assertEqual(result.admitted_count.cpu().tolist(), [budget] * layout.tokens.shape[0])
        for name in FIELDS:
            self.assertTrue(torch.equal(getattr(layout, name), before[name]), name)
        for r in range(layout.tokens.shape[0]):
            self.assertEqual(reachable(layout, r), set(range(1, budget + 1)))

    def test_acl_graph_replay_matches_eager(self):
        # The pruning pass is captured inside the tree ACLGraph; a replay must
        # produce the same truncation as the eager pass on identical inputs.
        graph_layout = self._built()
        eager_layout = clone_layout(graph_layout)
        tau = math.exp(-2.0)
        eager = apply_confidence_prune(eager_layout, tau=tau)

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, capture_error_mode="thread_local"):
            captured = apply_confidence_prune(graph_layout, tau=tau)
        graph.replay()
        torch.npu.synchronize()

        check_truncated_prune(self, graph_layout, captured, tau)
        for name in FIELDS:
            self.assertTrue(torch.equal(getattr(graph_layout, name), getattr(eager_layout, name)), name)
        self.assertTrue(torch.equal(captured.admitted_count, eager.admitted_count))
        self.assertTrue(torch.equal(captured.keep, eager.keep))

        # A second replay on re-filled inputs re-truncates the same buffers.
        refill = self._built()
        for name in ("node_scores", "visibility", "num_nodes"):
            getattr(graph_layout, name).copy_(getattr(refill, name))
        graph.replay()
        torch.npu.synchronize()
        check_truncated_prune(self, graph_layout, captured, tau)


if __name__ == "__main__":
    unittest.main()
