from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import logging
import os
from typing import Literal

import torch
import torch.nn.functional as F
from diffusers import MiniMaxH3Transformer3DModel as DiffusersMiniMaxH3Transformer
from diffusers.models.transformers.transformer_minimax_h3 import (
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3TransformerOutput,
)

from ..distributed.communications import (
    all_gather,
    all_to_all_4d,
    shrink_tensor,
)
from ..distributed.runtime import RUNTIME
from ..models.kv_cache import KVCache

try:
    import flash_attn_interface as FA3
except (ImportError, OSError, RuntimeError) as error:
    FA3 = None
    _FA3_IMPORT_ERROR = error
else:
    _FA3_IMPORT_ERROR = None


@dataclass(frozen=True)
class StreamingAttentionLayout:
    cache: KVCache
    chunk_index: int | None = None
    valid_query_length: int | None = None
    acceleration: set | None = None
    speed_mode: str = "off"


_rope_unavailable = set()
_cudnn_unavailable = set()


def _attention(q, k, v, layout):
    # cuDNN is opt-in: it computes the same dense, unmasked BF16 attention,
    # but reduction order differs. Avoid changing process-wide SDPA flags in
    # ComfyUI, which can have other models executing on another thread.
    if (layout is not None and layout.speed_mode == "turbo" and layout.chunk_index is not None
            and q.is_cuda and q.dtype == torch.bfloat16 and q.shape[-2] >= 512
            and q.shape[-1] == 128 and q.device not in _cudnn_unavailable
            and torch.cuda.get_device_capability(q.device)[0] >= 10
            and torch.backends.cudnn.enabled and not torch.are_deterministic_algorithms_enabled()):
        try:
            op = torch.ops.aten._scaled_dot_product_cudnn_attention.default
            output = op(q, k, v, None, False)[0]
            if layout.acceleration is not None:
                layout.acceleration.add("cudnn-attention")
            return output
        except torch.OutOfMemoryError:
            raise
        except (AttributeError, TypeError, RuntimeError) as error:
            _cudnn_unavailable.add(q.device)
            logging.getLogger(__name__).warning("Using default attention on %s: %s", q.device, error)
    return F.scaled_dot_product_attention(q, k, v)


def _rotate(x, cosine, sine, acceleration):
    if (acceleration is not None and x.is_cuda and x.dtype == torch.bfloat16
            and x.ndim == 4 and x.shape[0] == 1 and x.shape[1] > 0
            and x.shape[2:] == (56, 128) and x.is_contiguous()
            and cosine.shape == sine.shape == (x.shape[1], 96)
            and cosine.dtype == sine.dtype == x.dtype
            and cosine.is_contiguous() and sine.is_contiguous()
            and x.device == cosine.device == sine.device
            and x.device not in _rope_unavailable and os.getenv("REALITA_TRITON", "1") != "0"):
        try:
            from ..quant_kernels import h3_rope
            result = h3_rope(x, cosine, sine)
            acceleration.add("triton-rope")
            return result
        except torch.OutOfMemoryError:
            raise
        except Exception as error:
            _rope_unavailable.add(x.device)
            logging.getLogger(__name__).warning("Using PyTorch RoPE on %s: %s", x.device, error)
    return _apply_rotary_emb(x, cosine, sine)


def _apply_rotary_emb(
    hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    rotary = hidden_states[..., :rotary_dim]
    passthrough = hidden_states[..., rotary_dim:]
    cos = cos.to(hidden_states.dtype)[None, :, None, :]
    sin = sin.to(hidden_states.dtype)[None, :, None, :]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return torch.cat((rotary * cos + rotated * sin, passthrough), dim=-1).contiguous()


class StreamingAttentionProcessor:
    def __init__(self, *, sequence_parallel: bool = False, block_index=None):
        self.sequence_parallel = sequence_parallel
        self.block_index = block_index

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: StreamingAttentionLayout | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None and self.block_index is None:
            raise RuntimeError("streaming attention requires a block index")
        if attention_mask is not None and hidden_states.shape[0] != 1:
            raise ValueError("streaming attention requires batch size one")

        if attn.fused_projections:
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
        value = value.unflatten(-1, (attn.heads, -1))

        use_sp = self.sequence_parallel and RUNTIME.sequence_parallel
        if use_sp:
            query = all_to_all_4d(query, scatter_dim=2, gather_dim=1)
            key = all_to_all_4d(key, scatter_dim=2, gather_dim=1)
            value = all_to_all_4d(value, scatter_dim=2, gather_dim=1)

        padding = 0
        if attention_mask is not None:
            if rotary_emb is None:
                raise RuntimeError("streaming attention requires RoPE")
            valid = attention_mask.valid_query_length or query.shape[1]
            if not 0 < valid <= query.shape[1]:
                raise ValueError("invalid streaming query length")
            padding = query.shape[1] - valid
            if padding:
                query = query[:, :valid]
                key = key[:, :valid]
                value = value[:, :valid]
            query_rope = tuple(component[-query.shape[1] :] for component in rotary_emb)
            query = _rotate(query, *query_rope, attention_mask.acceleration)
            key, value, _, _ = attention_mask.cache.get_and_update_kv_cache(
                key, value, block_idx=self.block_index
            )
            key = _rotate(key, *rotary_emb, attention_mask.acceleration)
        elif rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        output_dtype = query.dtype
        if output_dtype == torch.float32:
            query, key, value = (
                tensor.to(torch.bfloat16) for tensor in (query, key, value)
            )
        # Realita desktop port: the cache has already selected all visible keys.
        # Hopper FA3 and PyTorch SDPA therefore use the same unmasked layout.
        if FA3 is not None and query.is_cuda and torch.cuda.get_device_capability(query.device)[0] == 9:
            output = FA3.flash_attn_func(query, key, value)
        else:
            output = _attention(
                query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attention_mask
            ).transpose(1, 2)
        if padding:
            output = F.pad(output, (0, 0, 0, 0, 0, padding))
        if use_sp:
            output = all_to_all_4d(output, scatter_dim=1, gather_dim=2)
        output = output.flatten(2, 3).to(output_dtype)
        return attn.to_out[1](attn.to_out[0](output))


class CausalTransformer(DiffusersMiniMaxH3Transformer):
    # Diffusers reads the constructor signature to select config.json fields.
    @wraps(DiffusersMiniMaxH3Transformer.__init__)
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        refiners = [block.attn for block in self.token_refiner.refiner_blocks]
        blocks = [block.attn for block in self.transformer_blocks]
        if len(self.attn_processors) != len(refiners) + len(blocks):
            raise RuntimeError("unexpected MiniMax-H3 attention processor count")
        for attention in refiners:
            attention.set_processor(StreamingAttentionProcessor())
        for index, attention in enumerate(blocks):
            attention.set_processor(
                StreamingAttentionProcessor(sequence_parallel=True, block_index=index)
            )

    def get_fsdp_wrap_module_list(self):
        return list(self.token_refiner.refiner_blocks) + list(self.transformer_blocks)

    def forward(
        self,
        hidden_states: torch.Tensor | None,
        audio_hidden_states: torch.Tensor | None,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        *,
        kv_cache: KVCache,
        streaming_mode: Literal["condition", "chunk"],
        chunk_index: int | None = None,
        condition_video_states: torch.Tensor | None = None,
        condition_audio_states: torch.Tensor | None = None,
        return_dict: bool = True,
        **kwargs,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor] | None:
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError("position_ids must have shape [sequence, 3]")
        sequence_length = position_ids.shape[0]

        if streaming_mode == "condition":
            text_embeds = None
            video_embeds = None
            audio_embeds = None
            if text_indices.numel():
                text_embeds = self.context_embedder(
                    encoder_hidden_states.to(self.context_embedder.weight.dtype)
                )
                text_embeds = self.token_refiner(text_embeds)
            if video_indices.numel():
                if condition_video_states is None:
                    raise ValueError("condition video states are missing")
                video_embeds = self.proj_in(
                    condition_video_states.to(self.proj_in.weight.dtype)
                )
            if audio_indices.numel():
                if condition_audio_states is None:
                    raise ValueError("condition audio states are missing")
                audio_embeds = self.audio_proj_in(
                    condition_audio_states.to(self.audio_proj_in.weight.dtype)
                )
            template = next(
                (
                    value
                    for value in (text_embeds, video_embeds, audio_embeds)
                    if value is not None
                ),
                None,
            )
            if template is None:
                raise ValueError("streaming condition block must not be empty")
            packed = template.new_zeros(
                (template.shape[0], sequence_length, template.shape[-1])
            )
            if text_embeds is not None:
                packed = packed.index_copy(1, text_indices, text_embeds)
            if video_embeds is not None:
                packed = packed.index_copy(
                    1, video_indices, video_embeds.to(packed.dtype)
                )
            if audio_embeds is not None:
                packed = packed.index_copy(
                    1, audio_indices, audio_embeds.to(packed.dtype)
                )
            prefix = kv_cache.condition_prefix_position_ids().to(position_ids.device)
            key_position_ids = torch.cat((prefix, position_ids), dim=0)
            kv_cache.begin_condition()
        else:
            if (
                hidden_states is None
                or audio_hidden_states is None
                or chunk_index is None
            ):
                raise ValueError(
                    "chunk inference requires media states and chunk index"
                )
            video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
            audio_embeds = self.audio_proj_in(
                audio_hidden_states.to(self.audio_proj_in.weight.dtype)
            )
            packed = video_embeds.new_zeros(
                (video_embeds.shape[0], sequence_length, video_embeds.shape[-1])
            )
            packed = packed.index_copy(1, video_indices, video_embeds)
            packed = packed.index_copy(
                1, audio_indices, audio_embeds.to(video_embeds.dtype)
            )
            prefix = kv_cache.prefix_position_ids(chunk_index).to(position_ids.device)
            key_position_ids = torch.cat((prefix, position_ids), dim=0)
            kv_cache.begin_chunk(chunk_index)

        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (
            sequence_length,
        ):
            raise ValueError("streaming metadata lengths are inconsistent")
        padding = 0
        if RUNTIME.sequence_parallel:
            if packed.shape[0] != 1:
                raise ValueError("sequence parallel inference requires batch size one")
            if self.config.num_attention_heads % RUNTIME.sp_size:
                raise ValueError("attention heads must be divisible by sp_size")
            padding = (-sequence_length) % RUNTIME.sp_size
        if padding:
            packed = F.pad(packed, (0, 0, 0, padding))
            token_tags = F.pad(token_tags, (0, padding))
            timestep_indices = F.pad(timestep_indices, (0, padding))

        rotary_emb = self.rope(key_position_ids)
        speed_mode = getattr(self, "speed_mode", "off") if not RUNTIME.sequence_parallel else "off"
        acceleration = getattr(self, "acceleration", None) if speed_mode != "off" else None
        if acceleration is not None and packed.dtype == torch.bfloat16:
            # The same position table is consumed by every transformer block.
            rotary_emb = tuple(part.to(packed.dtype) for part in rotary_emb)
        temb = self.time_embedder(
            self.time_proj(timestep).to(self.time_embedder.linear_1.weight.dtype)
        )
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags
        if RUNTIME.sequence_parallel:
            packed = shrink_tensor(packed, dim=1)
            adaln_indices = shrink_tensor(adaln_indices, dim=0)
            timestep_indices = shrink_tensor(timestep_indices, dim=0)
        layout = StreamingAttentionLayout(
            cache=kv_cache,
            chunk_index=chunk_index,
            valid_query_length=sequence_length,
            acceleration=acceleration,
            speed_mode=speed_mode,
        )
        step_key = tuple(timestep.detach().cpu().tolist()) if getattr(self, "cache_modulation", False) else None
        for block in self.transformer_blocks:
            if step_key is not None:
                block.adaln_proj.step_key = step_key
            packed = block(packed, temb, adaln_indices, rotary_emb, layout)
        if streaming_mode == "condition":
            return None

        packed = self.norm_out(packed, temb, timestep_indices).to(
            self.proj_out.weight.dtype
        )
        video_output = self.proj_out(packed)
        audio_output = self.audio_proj_out(packed)
        if RUNTIME.sequence_parallel:
            video_output = all_gather(video_output, dim=1)
            audio_output = all_gather(audio_output, dim=1)
        video_output = video_output[:, :sequence_length].index_select(1, video_indices)
        audio_output = audio_output[:, :sequence_length].index_select(1, audio_indices)
        if not return_dict:
            return video_output, audio_output
        return MiniMaxH3TransformerOutput(
            sample=video_output, audio_sample=audio_output
        )
