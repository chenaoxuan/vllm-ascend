# GLM tree sparse index selection

## Description

[`fill_index_plan`, `stage_index_keys_` and `restore_topk_`](../spec_decode/tree/dsa_tree.py)
prepare independent causal inputs for the CANN FP8 lightning indexer (QLI).
One plan per cache group serves every index-refresh layer in a target step.
A tree of width `W` produces up to `W` separate queries. Prefills remain intact.

The [indexer builder](../../../attention/indexer.py) keeps request-level write
slots, scatter indices and RoPE positions. For tree verification, a step-local
callback builds QLI metadata directly from the branch lengths once per indexer
group. Each group has independent physical pages and QLI buffers. Graph replay
refreshes the contents at the captured addresses. Ordinary eager prefills use
the original request-level producer.

1. [AscendSpecTreeInputs.apply](../../../worker/v2/spec_decode/tree_utils/tree.py)
   provides the parent table to the shared [ancestor mask](../../../attention/tree_attention/common_tree.py).
   QLI consumes each complete mask row directly. Column zero is the root.
   Packing visible nodes in increasing order preserves the root-to-query path.
   Prefill and padding rows skip the mask. Only complete prefix pages can be shared directly.
2. For prefix length `L`, copy its final `L % 128` keys followed by the path.
   Each query owns two scratch pages outside the scheduler's allocation.
   The plan copies the page table in blocks of up to 128 page IDs so the
   working tile stays bounded as contexts grow. One program per QLI
   sequence copies the contiguous tail in one masked
   block, loads path scales as a vector, and moves one 128-byte key per
   visible path node. A negative prefix skips this program. Only the two
   pages assigned to the current row are writable. The original MLA
   payload is never staged.
3. Run QLI on this view. Translate selected positions `i >= L` back to
   `L + path[i - L]` before storing the Top-2048 for subsequent IndexShare
   layers. Invalid rows retain the sentinel `-1`.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `rows` | Input | Owner, node, query end, original width | INT32 | `[N,4]` |
| `visibility` | Input | Ancestor and self visibility including the root | BOOL | `[B,W,W]` |
| `seq_lens`, `table` | Input | Packed lengths and physical page IDs | INT32 | `[B]`, `[B,P]` |
| `first_page` | Attribute | First private page | Integer | Scalar |
| `plan` | Input/Output | End offsets, lengths, QLI table, source slots, prefixes, paths | INT32 | `[N]`, `[N]`, `[N,P]`, `[N,128+W]`, `[N]`, `[N,W]` |
| `cache` | Input/Output | Per-layer key and scale buffers | FP8 E4M3, FP32 | `[blocks,128,1,128]`, `[blocks,128,1,1]` |
| `indices` | Input/Output | QLI positions translated to packed MLA slots | INT32 | `[tokens,1,2048]` |

## Constraints

Use 128-token pages and branch-local QLI lengths on Ascend 950.
`W` is the root-inclusive verification width from 2 through 129.
`N` includes padded QLI rows. The scheduler's request capacity and
verification width determine the reservation. A prefix tail of 127 keys
and a path of 129 keys fit in two private pages. Tile padding never adds
nodes to the path. Page zero is reserved. Source slots fit in signed INT32.
The staging kernel uses INT64 word offsets to address the FP8 cache.
The writer, block zeroer and accepted-path commit see the scheduler-owned
prefix of the indexer cache. Only tree selection receives the full tensors,
including the private pages. Both views share the same underlying storage.
Preserve plan addresses across ACL graph replay. Staging writes only private
pages. Restoration changes tree rows in place and preserves ordinary prefill rows.

## Origin and Differences

This implementation builds the visible set before Top-K to prevent a sibling
from displacing a valid key. The target keeps the standard packed MLA layout.
The shared [KV commit](../../../worker/v2/spec_decode/tree_utils/commit.py) moves the original records.

In a short context, the number of valid indices for a node is the prefix
length plus its path length. This can be smaller than the linear causal
length. Preserve the contiguous `-1` suffix when mapping slots back.

The [GLM model state](../../../worker/v2/model_states/glm_moe_dsa.py) binds the
KV caches and coordinates each step with the standard model state.
The [SFA tree adapter](../../../attention/tree_attention/sfa_tree.py) prepares
the indexer views and applies the cumulative query ends and visible lengths
from QLI to the standard SFA metadata. It gathers the original MLA page IDs
by request into a stable buffer. Only the indexer reads the private page table. Both BF16 and FP8
attention use one query per tree node and one sequence per ordinary prefill.
The original write slots, positions and rotary embeddings stay in packed order.
All layers sharing a metadata group use the same view.

## Test Cases

Compare plan tensors to the PyTorch reference. Verify staged records bitwise
and check sparse indices for short prefixes, cross-page siblings and graph replay.
Compare BF16 attention outputs with independent, unpadded branch sequences.
Replay the same graph after swapping page owners, padding inactive rows,
and changing path depths across the Top-2048 boundary.

## Example

With 127 history keys and path `[0,2,15]`, the first scratch page contains
the history tail and root. The next page holds nodes 2 and 15. QLI offsets
127, 128 and 129 translate to MLA positions 127, 129 and 142.
The node has 130 valid slots, even though the last one points to position
142. A linear causal length of 143 would include 13 invalid slots.
