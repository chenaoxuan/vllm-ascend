# SPDX-License-Identifier: Apache-2.0
"""Bitwise parity: the fused GDN tree-topology kernel vs the Torch chain.

``build_gdn_tree_state_and_conv_indices`` produces the three tables the shared
GDN tree metadata needs (initial-state columns, conv window rows and conv
prefix sources) in one launch.  ``SharedGDNTreeMetadata.create`` builds the same
tables with ``compute_tree_conv_rows`` + ``compute_tree_prefix_source`` when the
fused path is off, which costs ~1.8 ms per step at 65 slots on 148.  Every table
is pure integer indexing, so the fused result must be bit-identical.  The cases
cover the slot counts the tree speculator runs (17 / 33 / 65 / 129), conv width
4, random best-first trees with truncated node counts and chain rows
(``num_nodes == 0``), in int32 and int64.
"""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.tree import gdn_tree_topology
from vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_topology import (
    build_gdn_tree_state_and_conv_indices,
)
from vllm_ascend.worker.v2.spec_decode.tree.shared_metadata import (
    SharedGDNTreeMetadata,
)
from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
    compute_tree_conv_rows,
    compute_tree_prefix_source,
)

DEVICE = "npu"


@pytest.fixture(autouse=True, scope="module")
def _init_device_props():
    # Production initializes Triton device properties at worker startup; bare
    # pytest must do the same before the kernel compiles.
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    init_device_properties_triton()
    yield


def _random_trees(rows, budget, seed, dtype, padding="valid"):
    """Random best-first trees: every parent precedes its child, depth = parent + 1."""
    gen = torch.Generator().manual_seed(seed)
    parents = torch.zeros((rows, budget), dtype=torch.long)
    depths = torch.zeros((rows, budget), dtype=torch.long)
    for node in range(1, budget + 1):
        parent = torch.randint(0, node, (rows,), generator=gen)
        parents[:, node - 1] = parent
        parent_depth = depths.gather(1, (parent - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
        depths[:, node - 1] = torch.where(parent > 0, parent_depth, torch.zeros_like(parent_depth)) + 1
    num_nodes = torch.randint(0, budget + 1, (rows,), generator=gen)
    num_nodes[0] = 0  # a chain row (prompt chunk folded into the spec batch)
    num_nodes[-1] = budget  # a full tree
    if padding == "zero":
        # Cells past the node count of a tree row hold what a reused buffer
        # would: zeros.  Both paths must still agree on every cell.
        live = torch.arange(budget)[None, :] < num_nodes[:, None]
        parents = torch.where(live, parents, torch.zeros_like(parents))
        depths = torch.where(live, depths, torch.zeros_like(depths))
    accepted = torch.randint(1, 17, (rows,), generator=gen)
    path_capacity = max(16, budget)
    prev_path = torch.randint(0, budget, (rows, path_capacity), generator=gen)
    sampled = torch.randint(0, 17, (rows,), generator=gen)
    sampled[1] = 0  # a row the sampler left without a path
    return (
        parents.to(DEVICE, dtype),
        num_nodes.to(DEVICE),
        depths.to(DEVICE),
        accepted.to(DEVICE),
        prev_path.to(DEVICE),
        sampled.to(DEVICE),
    )


def _chain(parents, num_nodes, depths, accepted, prev_path, sampled, width):
    rows, budget = parents.shape
    slots = budget + 1
    chain_parents = torch.arange(slots - 1, device=parents.device, dtype=torch.long)
    parent_columns = torch.where(num_nodes[:, None] > 0, parents.to(torch.long), chain_parents[None, :])
    root_column = (accepted.to(torch.long) - 1).clamp(min=0).unsqueeze(1)
    init_state_columns = torch.cat((root_column, parent_columns), dim=1)
    conv_window_rows = compute_tree_conv_rows(
        parents, num_nodes, width, rows * (width - 1), tree_depths=depths
    )
    conv_prefix_src = compute_tree_prefix_source(prev_path, sampled, width)
    return init_state_columns, conv_window_rows, conv_prefix_src


@pytest.mark.parametrize("padding", ["valid", "zero"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
@pytest.mark.parametrize("slots", [17, 33, 65, 129])
def test_fused_topology_matches_chain(slots, dtype, padding):
    rows, width, seed = 6, 4, 1000 + slots + (0 if dtype == torch.int32 else 1)
    tensors = _random_trees(rows, slots - 1, seed, dtype, padding)
    expected = _chain(*tensors, width)
    actual = build_gdn_tree_state_and_conv_indices(*tensors, width)
    names = ("init_state_columns", "conv_window_rows", "conv_prefix_src")
    for name, exp, got in zip(names, expected, actual):
        assert got.dtype == exp.dtype, f"{name}: dtype {got.dtype} != {exp.dtype}"
        assert got.shape == exp.shape, f"{name}: shape {tuple(got.shape)} != {tuple(exp.shape)}"
        if not torch.equal(got, exp):
            bad = (got != exp).nonzero()
            raise AssertionError(f"{name}: {bad.shape[0]} cells differ, first at {bad[:4].tolist()}")


def test_create_dispatches_fused_path_at_65_slots(monkeypatch):
    """The speculator's 65-slot trees must take the fused path, not the chain."""
    calls = []
    real = gdn_tree_topology.build_gdn_tree_state_and_conv_indices

    def spy(*args, **kwargs):
        calls.append(args[0].shape)
        return real(*args, **kwargs)

    monkeypatch.setattr(gdn_tree_topology, "build_gdn_tree_state_and_conv_indices", spy)
    tensors = _random_trees(2, 64, 7, torch.int32)
    meta = SharedGDNTreeMetadata.create(*tensors, 4, use_fused_topology=True)
    assert calls == [(2, 64)], f"fused kernel not used for 65 slots: {calls}"
    expected = _chain(*tensors, 4)
    assert torch.equal(meta.init_state_columns, expected[0])
    assert torch.equal(meta.conv_window_rows, expected[1])
    assert torch.equal(meta.conv_prefix_src, expected[2])