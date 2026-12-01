# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for tau confidence pruning of the MegaTree layout."""

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import torch

_TREE_DIR = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/spec_decode/tree"


def _load(name: str, filename: str):
    # Load the module directly so the test never imports the NPU worker package.
    spec = importlib.util.spec_from_file_location(name, _TREE_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


prune = _load("_tree_confidence_prune_test", "confidence_prune.py")
layout_mod = _load("_tree_layout_prune_test", "layout.py")

FIELDS = ("tokens", "depths", "parents", "num_nodes", "visibility", "first_child", "next_sibling", "node_scores")


def make_tree(depths, parents, scores, num_nodes=None):
    """Build a TreeLayout whose links/visibility match the kernel's convention.

    Links are indexed by node id (root 0, slot s = node s+1). ``first_child`` is
    the highest child id and ``next_sibling`` points to the previous sibling,
    which is how the best-first kernel publishes children.
    """
    depths = torch.tensor(depths, dtype=torch.int32)
    parents = torch.tensor(parents, dtype=torch.int32)
    scores = torch.tensor(scores, dtype=torch.float32)
    requests, budget = depths.shape
    if num_nodes is None:
        num_nodes = torch.full((requests,), budget, dtype=torch.int32)
    else:
        num_nodes = torch.tensor(num_nodes, dtype=torch.int32)
    first_child = torch.full((requests, budget + 1), -1, dtype=torch.int32)
    next_sibling = torch.full((requests, budget + 1), -1, dtype=torch.int32)
    visibility = torch.zeros((requests, budget, budget), dtype=torch.bool)
    for r in range(requests):
        children = {}
        for slot in range(budget):
            p = int(parents[r, slot])
            children.setdefault(p, []).append(slot + 1)
        for p, ch in children.items():
            first_child[r, p] = ch[-1]
            for older, younger in zip(ch, ch[1:]):
                next_sibling[r, younger] = older
        for i in range(budget):
            # A node sees its strict ancestors only (the root is implicit).
            node = int(parents[r, i])
            while node != 0:
                visibility[r, i, node - 1] = True
                node = int(parents[r, node - 1])
    return layout_mod.TreeLayout(
        tokens=torch.arange(requests * budget, dtype=torch.int64).view(requests, budget),
        depths=depths,
        parents=parents,
        num_nodes=num_nodes,
        visibility=visibility,
        first_child=first_child,
        next_sibling=next_sibling,
        node_scores=scores.clone(),
    )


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


LOG = math.log
# Best-first selection order: scores never increase and a parent is always
# selected before its children. Nodes 1, 3 are depth-1 siblings; 2, 6 are
# children of 1; 4 is a child of 2; 5 is a child of 3.
DEPTHS = [[1, 2, 1, 3, 2, 2]]
PARENTS = [[0, 1, 0, 2, 3, 1]]
SCORES = [[LOG(0.9), LOG(0.6), LOG(0.5), LOG(0.4), LOG(0.3), LOG(0.25)]]


class AdmittedPrefixTest(unittest.TestCase):
    def test_count_follows_the_threshold(self):
        tree = make_tree(DEPTHS, PARENTS, SCORES)
        for tau, expected in ((0.95, 0), (0.7, 1), (0.55, 2), (0.45, 3), (0.35, 4), (0.28, 5), (0.2, 6), (0.01, 6)):
            with self.subTest(tau=tau):
                count, keep = prune.admitted_prefix(tree.num_nodes, tree.node_scores, tau)
                self.assertEqual(count.tolist(), [expected])
                self.assertEqual(keep.tolist(), [[i < expected for i in range(6)]])

    def test_passing_nodes_are_exactly_the_slot_prefix(self):
        # For best-first order the threshold set and the published prefix coincide.
        tree = make_tree(DEPTHS, PARENTS, SCORES)
        for tau in (0.26, 0.31, 0.41, 0.51, 0.61, 0.91):
            _, keep = prune.admitted_prefix(tree.num_nodes, tree.node_scores, tau)
            self.assertTrue(torch.equal(keep[0], tree.node_scores[0] >= LOG(tau)), tau)

    def test_invalid_slots_are_never_admitted(self):
        tree = make_tree(DEPTHS, PARENTS, SCORES, num_nodes=[3])
        count, keep = prune.admitted_prefix(tree.num_nodes, tree.node_scores, 0.01)
        self.assertEqual(count.tolist(), [3])
        self.assertEqual(keep.tolist(), [[True, True, True, False, False, False]])

    def test_prefix_stays_consistent_without_selection_order(self):
        # Even a builder that broke the order publishes a prefix whose length is
        # the passing count, so num_nodes and the admitted set can never
        # disagree (slot 1 fails but is kept; the 0.4 node passes but is cut).
        scores = [[LOG(0.9), LOG(0.1), LOG(0.5), LOG(0.4), LOG(0.3), LOG(0.25)]]
        tree = make_tree(DEPTHS, PARENTS, scores)
        tau = 0.35
        passing = sum(1 for s in scores[0] if s >= LOG(tau))
        count, keep = prune.admitted_prefix(tree.num_nodes, tree.node_scores, tau)
        self.assertEqual(passing, 3)
        self.assertEqual(count.tolist(), [passing])
        self.assertEqual(keep.tolist(), [[True, True, True, False, False, False]])
        self.assertTrue(torch.equal(keep[0], torch.arange(6) < count[0]))

    def test_rejects_bad_arguments(self):
        tree = make_tree(DEPTHS, PARENTS, SCORES)
        with self.assertRaises(ValueError):
            prune.admitted_prefix(tree.num_nodes, tree.node_scores.double(), 0.5)
        with self.assertRaises(ValueError):
            prune.admitted_prefix(tree.num_nodes[:0], tree.node_scores, 0.5)


class ApplyPruneTest(unittest.TestCase):
    def test_truncates_to_the_admitted_prefix(self):
        tree = make_tree(DEPTHS, PARENTS, SCORES)
        before = {name: getattr(tree, name).clone() for name in FIELDS}
        result = prune.apply_confidence_prune(tree, tau=0.35)
        self.assertEqual(result.admitted_count.tolist(), [4])
        self.assertEqual(result.keep.tolist(), [[True, True, True, True, False, False]])
        self.assertEqual(tree.num_nodes.tolist(), [4])
        # Tokens, depths, parents, links and scores are untouched.
        for name in ("tokens", "depths", "parents", "first_child", "next_sibling", "node_scores"):
            self.assertTrue(torch.equal(getattr(tree, name), before[name]), name)
        # Cut nodes 5 and 6 lose their visibility row and column; admitted
        # nodes keep seeing exactly their own ancestors.
        self.assertFalse(tree.visibility[0, 4:].any())
        self.assertFalse(tree.visibility[0, :, 4:].any())
        self.assertTrue(torch.equal(tree.visibility[0, :4, :4], before["visibility"][0, :4, :4]))
        # The verifier walks the bound: exactly the admitted nodes are reachable.
        self.assertEqual(reachable(tree, 0), {1, 2, 3, 4})

    def test_sibling_straddling_the_threshold_stays_reachable(self):
        # Node 6 (0.25) is the first child of node 1, but node 2 (0.6) behind it
        # in the sibling chain is admitted: the bound skips 6 and still finds 2,
        # which is why the link tables are never severed.
        tree = make_tree(DEPTHS, PARENTS, SCORES)
        prune.apply_confidence_prune(tree, tau=0.55)
        self.assertEqual(tree.num_nodes.tolist(), [2])
        self.assertEqual(int(tree.first_child[0, 1]), 6)
        self.assertEqual(reachable(tree, 0), {1, 2})

    def test_nothing_admitted_publishes_zero_nodes(self):
        tree = make_tree(DEPTHS, PARENTS, SCORES)
        result = prune.apply_confidence_prune(tree, tau=0.95)
        self.assertEqual(result.admitted_count.tolist(), [0])
        self.assertEqual(tree.num_nodes.tolist(), [0])
        self.assertFalse(tree.visibility.any())
        self.assertEqual(reachable(tree, 0), set())
        self.assertEqual(int(tree.first_child[0, 0]), 3)

    def test_admitting_everything_only_rewrites_the_count(self):
        tree = make_tree(DEPTHS, PARENTS, SCORES)
        before = {name: getattr(tree, name).clone() for name in FIELDS}
        result = prune.apply_confidence_prune(tree, tau=0.2)
        self.assertEqual(result.admitted_count.tolist(), [6])
        for name in FIELDS:
            self.assertTrue(torch.equal(getattr(tree, name), before[name]), name)
        self.assertEqual(reachable(tree, 0), {1, 2, 3, 4, 5, 6})

    def test_batch_rows_are_independent(self):
        depths, parents = DEPTHS * 3, PARENTS * 3
        scores = [SCORES[0], [LOG(0.2)] * 6, [LOG(0.95), LOG(0.3), LOG(0.3), LOG(0.3), LOG(0.3), LOG(0.3)]]
        tree = make_tree(depths, parents, scores)
        before = tree.visibility.clone()
        result = prune.apply_confidence_prune(tree, tau=0.35)
        self.assertEqual(result.admitted_count.tolist(), [4, 0, 1])
        for r, k in enumerate((4, 0, 1)):
            self.assertEqual(reachable(tree, r), set(range(1, k + 1)))
            self.assertFalse(tree.visibility[r, k:].any())
            self.assertFalse(tree.visibility[r, :, k:].any())
            # The admitted block keeps exactly the ancestor visibility it had.
            self.assertTrue(torch.equal(tree.visibility[r, :k, :k], before[r, :k, :k]))

    def test_rejects_invalid_arguments(self):
        tree = make_tree(DEPTHS, PARENTS, SCORES)
        for tau in (0.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                prune.apply_confidence_prune(tree, tau=tau)
        tree.node_scores = None
        with self.assertRaises(ValueError):
            prune.apply_confidence_prune(tree, tau=0.5)


class VerifiableBoundTest(unittest.TestCase):
    def test_bound_is_the_admitted_count(self):
        tree = make_tree(DEPTHS, PARENTS, SCORES)
        prune.apply_confidence_prune(tree, tau=0.35)
        for width in range(1, tree.tokens.shape[1] + 2):
            cu = torch.tensor([0, width], dtype=torch.int32)
            self.assertEqual(tree.verifiable_draft_node_counts(cu, cu).tolist(), [min(4, width - 1)])

    def test_every_shorter_bound_is_an_ancestor_closed_subtree(self):
        # A narrower verification (fewer target rows than admitted nodes) still
        # exposes the highest-scoring ancestor-closed prefix of the tree.
        for tau in (0.7, 0.55, 0.45, 0.35, 0.28):
            tree = make_tree(DEPTHS, PARENTS, SCORES)
            k = int(prune.apply_confidence_prune(tree, tau=tau).admitted_count[0])
            for g in range(1, k + 1):
                parents = [int(p) for p in tree.parents[0, :g]]
                self.assertTrue(all(0 <= p < n + 1 for n, p in enumerate(parents)), (tau, g, parents))
                cu = torch.tensor([0, g + 1], dtype=torch.int32)
                self.assertEqual(tree.verifiable_draft_node_counts(cu, cu).tolist(), [g])


class LayoutTest(unittest.TestCase):
    def test_confidence_field_defaults_to_none(self):
        tree = make_tree(DEPTHS, PARENTS, SCORES)
        plain = layout_mod.TreeLayout(
            tokens=tree.tokens,
            depths=tree.depths,
            parents=tree.parents,
            num_nodes=tree.num_nodes,
            visibility=tree.visibility,
            first_child=tree.first_child,
            next_sibling=tree.next_sibling,
        )
        self.assertIsNone(plain.node_scores)
        self.assertFalse(hasattr(plain, "retained_depth"))


if __name__ == "__main__":
    unittest.main()
