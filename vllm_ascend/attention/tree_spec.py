from collections.abc import Iterable

import torch
from vllm.config import VllmConfig

from vllm_ascend.ascend_config import get_tree_spec_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX


def align_up(value: int, alignment: int = 128) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def tree_spec_enabled(vllm_config: VllmConfig | None = None) -> bool:
    """Whether a valid ``additional_config.tree_spec_config`` was supplied."""
    return get_tree_spec_config(vllm_config) is not None


def tree_mask_query_capacity() -> int | None:
    """Storage/visibility capacity B+1, independent of scheduled target rows.

    Target capture and dispatch use TreeShape.target_verification_width. This helper
    sizes root-inclusive visibility storage, including for a truncated tree.
    """
    tree_config = get_tree_spec_config()
    return None if tree_config is None else tree_config.budget + 1


_CAPTURED_TREE_WIDTHS: frozenset[int] | None = None


def register_tree_query_widths(widths: Iterable[int]) -> None:
    """Pin the tree widths the graph manager is about to capture.

    The mask builder runs inside graph capture and replay, where the
    VllmConfig context is not guaranteed to be set, so the manager hands over
    the widths of the graphs it captures instead of the builder re-deriving
    them from the compilation config.
    """
    global _CAPTURED_TREE_WIDTHS
    _CAPTURED_TREE_WIDTHS = frozenset(int(w) for w in widths)


def tree_query_widths() -> frozenset[int]:
    """Root-inclusive widths a tree verification batch may be shaped as.

    ``1 + budget`` always. With ``tree_spec_config.tau`` every captured size
    below it is a gear as well: the graph manager captures it as a uniform
    tree of that width (``admitted_width.gear_capture_descs``), so a batch of
    ``k x w`` rows verifies ``k`` trees of ``w - 1`` admitted slots.
    """
    tree_config = get_tree_spec_config()
    if tree_config is None:
        return frozenset()
    full = tree_config.budget + 1
    if tree_config.tau <= 0 or _CAPTURED_TREE_WIDTHS is None:
        return frozenset((full,))
    return _CAPTURED_TREE_WIDTHS | {full}


def tree_batch_width(num_tokens: int, num_decode: int) -> int | None:
    """Per-request width when ``num_tokens`` is ``num_decode`` equal tree rows.

    ``None`` unless every request runs the same captured tree width; a batch
    of per-request truncated drafts is not tree shaped even when it divides.
    """
    if num_decode <= 0 or num_tokens <= 0 or num_tokens % num_decode:
        return None
    width = num_tokens // num_decode
    return width if width in tree_query_widths() else None


def tree_decode_threshold(vllm_config: VllmConfig | None = None) -> int:
    """Target decode capacity including the root token."""
    if vllm_config is not None:
        from vllm_ascend.worker.v2.spec_decode.tree.shape import TreeShape

        shape = TreeShape.from_config(vllm_config)
        if shape is not None:
            return shape.target_verification_width
        spec = vllm_config.speculative_config
        return 1 + int(spec.num_speculative_tokens) if spec is not None else 1
    query_len = tree_mask_query_capacity()
    return query_len if query_len is not None else 1


def dummy_tree_visibility(
    num_decode: int,
    device: torch.device,
    budget: int | None = None,
) -> torch.Tensor:
    """Identity visibility for FULL capture when the dummy batch has no tree."""
    if budget is None:
        query_len = tree_mask_query_capacity()
        budget = query_len - 1 if query_len is not None else 1
    vis = torch.eye(budget, dtype=torch.bool, device=device)
    return vis.unsqueeze(0).expand(num_decode, -1, -1).contiguous()


def tree_verify_shape(num_tokens: int) -> tuple[int, int] | None:
    """``(num_decode, width)`` of the widest tree width dividing ``num_tokens``."""
    for width in sorted(tree_query_widths(), reverse=True):
        if num_tokens >= width and num_tokens % width == 0:
            return num_tokens // width, width
    return None


def is_tree_verification_capture_shape(num_tokens: int, num_reqs: int) -> bool:
    """Dummy FULL capture only needs the tree layout for ``k × width`` rows."""
    return tree_batch_width(num_tokens, num_reqs) is not None


def seq_lens_are_tree_query(seq_lens: torch.Tensor | None, num_decode: int) -> bool:
    """Dummy FULL capture sets seq_len == query_len, a captured tree width."""
    if seq_lens is None or num_decode <= 0:
        return False
    sl = seq_lens[:num_decode]
    if sl.numel() != num_decode or sl.device.type != "cpu":
        return False
    widths = tree_query_widths()
    return bool(widths) and all(int(v) in widths for v in sl.tolist())


def is_draft_forward() -> bool:
    """True only inside a draft forward that already has a forward context.

    Graph ``prepare_attn`` runs before ``set_forward_context``; treat that as
    target so dummy tree visibility can still be injected.
    """
    from vllm.forward_context import is_forward_context_available

    return is_forward_context_available() and bool(_EXTRA_CTX.is_draft_model)


def need_dummy_tree_visibility_for_capture() -> bool:
    """Target FULL capture only; draft decode must keep its own mask/indices."""
    from vllm.forward_context import is_forward_context_available

    if not is_forward_context_available():
        return False
    if not _EXTRA_CTX.capturing or is_draft_forward():
        return False
    return tree_mask_query_capacity() is not None
