"""Inkling 2's relative logits, sinks and packed-document masks on compiled block-sparse FlexAttention."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.inkling2_flash_rel_attn import (
    FUSE_FLASH_REL_ATTN,
    LowRankRelativeBias,
    flash_rel_attn_bshd,
    supports_flash_rel_attn,
    warm_flash_rel_attn,
)

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1; singleton calls stay singleton, while multi-row calls use one dynamic batch.
_MIN_ROW_LENGTH = _TILE + 1

# Warm-up compiles singleton and dynamic-batch graphs, each for grad and no-grad execution.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor, min_distance: int = 0) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx - min_distance) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _batch_block_mask(first: torch.Tensor, valid: torch.Tensor, min_distance: int = 0) -> BlockMask:
    """One block mask for ``first`` and ``valid`` of shape ``[batch, seq]``."""
    batch, length = first.shape

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx - min_distance) & (kv_idx >= first[b, q_idx]) & (valid[b, kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=batch, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _mask_inputs(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    first = _first_keys(position_ids, window, batch, length)
    valid = (
        torch.ones(batch, length, dtype=torch.int32, device=first.device)
        if padding_mask is None
        else padding_mask.bool().to(torch.int32)
    )
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    return first, valid


def _row_block_masks(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    *,
    min_distance: int = 0,
) -> list[BlockMask]:
    """One mask per row for the singleton path, padded to at least ``_MIN_ROW_LENGTH`` tokens."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = ("rows", window, batch, length, min_distance)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first, valid = _mask_inputs(position_ids, padding_mask, window, batch, length)
    # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
    block_masks = [
        _row_block_mask(row_first.clone(), row_valid.clone(), min_distance)
        for row_first, row_valid in zip(first, valid, strict=True)
    ]
    cache[key] = (padding_mask, block_masks)
    return block_masks


def _batched_block_mask(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    *,
    min_distance: int = 0,
) -> BlockMask:
    """A cached batch-aware sparse mask; no dense per-example attention mask is materialized."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = ("batch", window, batch, length, min_distance)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first, valid = _mask_inputs(position_ids, padding_mask, window, batch, length)
    block_mask = _batch_block_mask(first, valid, min_distance)
    cache[key] = (padding_mask, block_mask)
    return block_mask


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[1, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def _split_full_attention(query: torch.Tensor, window: int | None, extent: int) -> bool:
    return (
        query.device.type == "cuda"
        and query.dtype in (torch.float16, torch.bfloat16)
        and window is None
        and extent > 0
        and query.shape[2] >= 2 * max(extent, _TILE)
    )


def _merge_full_attention(near, near_lse, far, far_lse, sinks):
    pivot = torch.maximum(near_lse, far_lse).detach()
    empty = pivot == -torch.inf
    pivot = pivot.masked_fill(empty, 0.0)
    near_mass = (near_lse - pivot).exp()
    far_mass = (far_lse - pivot).exp()
    total = (near_mass + far_mass).masked_fill(empty, 1.0)
    lse = (total.log() + pivot).masked_fill(empty, -torch.inf)
    share = torch.sigmoid(lse - sinks.squeeze(-1).float()) / total
    return (near.float() * (near_mass * share).unsqueeze(-1) + far.float() * (far_mass * share).unsqueeze(-1)).to(
        near.dtype
    )


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    if q_length == kv_length and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return kwargs.get("attention_mask")
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def _cached_first_key_and_valid(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = ("flash_fk", window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]
    first = _first_keys(position_ids, window, batch, length)
    valid = None if padding_mask is None else padding_mask.bool().to(torch.int32)
    cache[key] = (padding_mask, (first, valid))
    return first, valid


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    Multi-row calls use one batch-indexed block mask and FlexAttention invocation; no dense attention mask is built.
    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    if isinstance(position_bias, LowRankRelativeBias):
        rel_states, proj = position_bias
        if supports_flash_rel_attn(query, key, value, rel_states, proj, sinks):
            if position_ids is None:
                position_ids = torch.arange(length, device=query.device).unsqueeze(0)
            if attention_mask is not None and attention_mask.dim() != 2:
                raise ValueError(
                    f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}."
                )
            first_key, valid = _cached_first_key_and_valid(position_ids, attention_mask, sliding_window, batch, length)
            with torch.autocast(query.device.type, enabled=False):
                out = flash_rel_attn_bshd(
                    query,
                    key,
                    value,
                    rel_states,
                    proj,
                    sinks,
                    first_key,
                    valid,
                    scaling,
                    sliding_window=sliding_window,
                )
            return out, None
        position_bias = position_bias.materialize()
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    split = _split_full_attention(query, sliding_window, extent)
    near_window = extent if split else sliding_window
    if batch == 1:
        near_mask = _row_block_masks(position_ids, attention_mask, near_window, batch, length)[0]
        far_mask = (
            _row_block_masks(position_ids, attention_mask, None, batch, length, min_distance=extent)[0]
            if split
            else None
        )
    else:
        near_mask = _batched_block_mask(position_ids, attention_mask, near_window, batch, length)
        far_mask = (
            _batched_block_mask(position_ids, attention_mask, None, batch, length, min_distance=extent)
            if split
            else None
        )
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    options = {
        "scale": scaling,
        "enable_gqa": key.shape[1] != query.shape[1],
        "return_aux": AuxRequest(lse=True),
        "kernel_options": None if query.dtype == torch.float32 else _KERNEL_OPTIONS,
    }
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out, aux = _compiled_flex(
            query, key, value, score_mod=_relative_score_mod(position_bias), block_mask=near_mask, **options
        )
        out, lse = out[:, :, :length], aux.lse[:, :, :length]
        if split:
            far, far_aux = _compiled_flex(query, key, value, score_mod=None, block_mask=far_mask, **options)
            far, far_lse = far[:, :, :length], far_aux.lse[:, :, :length]
    if split:
        # Merge with the sinks under the caller's grad mode. The FlexAttention calls can run without gradients
        # when only the sink is trainable, but the sink share must still retain its derivative.
        out = _merge_full_attention(out, lse, far, far_lse, sinks)
        return out.transpose(1, 2).contiguous(), None
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> dict[_WarmupCall, bool]:
    calls = {}
    for module in model.modules():
        if not isinstance(module, _ATTENTION_CLASSES) or module.config._attn_implementation != INKLING2_RELATIVE_FLEX:
            continue
        call = _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        is_full = isinstance(
            module, (inkling2_modeling.Inkling2FullAttention, inkling2_loop_modeling.Inkling2LoopFullAttention)
        )
        # Full attention warms the same biased near kernel used by sliding attention, plus the unbiased far kernel.
        calls[call] = calls.get(call, False) or is_full
    return calls


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile singleton and dynamic-batch mask/attention graphs in training and forward-only modes before the run."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    if FUSE_FLASH_REL_ATTN and dtype in (torch.bfloat16, torch.float16):
        d_rel = None
        for module in model.modules():
            if isinstance(module, _ATTENTION_CLASSES) and hasattr(module, "relative_position_bias"):
                proj = getattr(module.relative_position_bias, "proj", None)
                if isinstance(proj, torch.Tensor) and proj.ndim == 2 and not proj.requires_grad:
                    d_rel = proj.shape[0]
                    break
        if d_rel is not None and d_rel >= 16 and (d_rel & (d_rel - 1)) == 0:
            for call, has_full in sorted(calls.items(), key=str):
                if call.head_dim in (64, 128) and call.heads % call.kv_heads == 0:
                    warm_flash_rel_attn(
                        device, dtype, call.heads, call.kv_heads, call.head_dim, d_rel, call.extent, call.scaling, has_full
                    )
            logger.info(
                f"Compiled the {INKLING2_RELATIVE_FLEX} FlashRelAttn kernels of {len(calls)} signature(s)"
            )
            return
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # off the tile edge and past the relative range; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        for batch in (1, 2):
            row_positions = position_ids.expand(batch, -1).clone()
            if batch == 2:
                # A second document boundary verifies the batch-indexed mask path during warm-up.
                row_positions[1] = torch.cat([torch.arange(span // 2), torch.arange(seq - span // 2)]).to(device)
            for records_grad in (True, False):

                def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                    return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                out, _ = inkling2_relative_flex_attention(
                    None,
                    zeros(batch, call.heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    None,
                    call.scaling,
                    sliding_window=None if calls[call] else span,
                    # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                    position_bias=zeros(batch, seq, call.heads, call.extent).transpose(1, 2),
                    sinks=zeros(batch, call.heads, seq, 1),
                    position_ids=row_positions,
                )
                if records_grad:
                    out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} signature(s) for "
        "singleton and batched (training and forward-only)"
    )
