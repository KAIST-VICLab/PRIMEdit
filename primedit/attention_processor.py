import torch

from diffusers.models.attention_processor import Attention
from typing import Optional

class OurAttnModulationProcessor:
    r"""
    Default processor for performing attention-related computations.
    """

    def __init__(
            self,
            apply_modulation: bool,
            timesteps: torch.tensor,
            cross_attn_reg_map: dict,
            ipr_steps_ratio: float,
            lambda_warmup: float,
            lambda_r: float,
            lambda_decay_exponent: int,
            local_text_input,
            ddim_steps: int,
            identifier: str,
    ):
        self.apply_modulation = apply_modulation
        self.timesteps = timesteps
        self.cross_attn_reg_map = cross_attn_reg_map

        self.ipr_steps_ratio = ipr_steps_ratio
        self.lambda_warmup_schedule = torch.linspace(start=lambda_warmup, end=0.0, steps=5)
        self.lambda_r = lambda_r
        self.lambda_decay_exponent = lambda_decay_exponent


        self.local_text_input = local_text_input
        self.ddim_steps = ddim_steps
        self.identifier = identifier

        self.iter_count = None
        self.idx_instance = None

    def __call__(
            self,
            attn: Attention,
            hidden_states: torch.FloatTensor,
            encoder_hidden_states: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            temb: Optional[torch.FloatTensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)


        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)  # B H*W C*HEAD
        value = attn.to_v(encoder_hidden_states)  # B H*W C*HEAD

        query = attn.head_to_batch_dim(query)  # B*HEAD H*W C
        key = attn.head_to_batch_dim(key)  # B*HEAD H*W C
        value = attn.head_to_batch_dim(value)  # B*HEAD H*W C
        if not self.apply_modulation:
            attention_probs = attn.get_attention_scores(query, key, attention_mask)
        else:

            if self.iter_count < self.ddim_steps * self.ipr_steps_ratio and self.idx_instance > -1:

                dtype = query.dtype
                if attn.upcast_attention:
                    query = query.float()
                    key = key.float()

                baddbmm_input = torch.empty(query.shape[0], query.shape[1], key.shape[1],
                                            dtype=query.dtype, device=query.device)
                beta = 0
                attention_scores = torch.baddbmm(
                    baddbmm_input,
                    query,
                    key.transpose(-1, -2),
                    beta=beta,
                    alpha=attn.scale
                )
                del baddbmm_input

                if attn.upcast_softmax:
                    attention_scores = attention_scores.float()

                attention_probs = attention_scores.softmax(dim=-1)


                current_flatten_res = attention_probs.size(1)
                phrase_length = self.local_text_input['length'][self.idx_instance]

                mask = self.cross_attn_reg_map[self.idx_instance][current_flatten_res].repeat(2 * attn.heads, 1, 1)


                # Padding Manipulation
                padding_probs = attention_probs[:, :, phrase_length:].sum(dim=-1, keepdim=True)

                masked_tensor = attention_probs[:, :, [0]]
                total_seen = torch.zeros_like(masked_tensor)

                total_seen += padding_probs

                # SOS Manipulation
                if (mask[:, :, [0]] == 0).sum() > 0:
                    if self.iter_count < 5:
                        lambda_warmup = min(masked_tensor[(mask[:, :, [0]] == 0)].min().item(), masked_tensor[(mask[:, :, [0]] == 0)].mean().item())
                        lambda_warmup += self.lambda_warmup_schedule[self.iter_count]
                    else:
                        lambda_warmup = min(masked_tensor[(mask[:, :, [0]] == 0)].min().item(), masked_tensor[(mask[:, :, [0]] == 0)].mean().item())
                else:
                    lambda_warmup = 0.0
                lambda_warmup = lambda_warmup * (self.timesteps[self.iter_count] / 1000) ** self.lambda_decay_exponent
                reduction_sos = torch.ones_like(masked_tensor)
                reduction_sos = reduction_sos * lambda_warmup
                reduction_sos = torch.clamp(reduction_sos, min=torch.zeros_like(masked_tensor),
                                            max=masked_tensor)

                masked_tensor[
                    (mask[:, :, [0]] == 0)] -= reduction_sos[(mask[:, :, [0]] == 0)]
                masked_tensor[(mask[:, :, [0]] > 0)] = 1 - padding_probs[
                    (mask[:, :, [0]] > 0)]  # this will never go to below zero because of softmax
                attention_probs[:, :, [0]] = masked_tensor

                total_seen += masked_tensor

                # MOS Manipulation
                lambda_r = self.lambda_r
                max_increase_mos = 1 - (total_seen + attention_probs[:, :, 1: phrase_length-1].sum(dim=-1).unsqueeze(-1))

                increase_mos = torch.ones_like(masked_tensor) * lambda_r * max_increase_mos
                increase_mos = torch.clamp(increase_mos, torch.zeros_like(max_increase_mos), max_increase_mos)

                for i in range(1, phrase_length - 1):
                    masked_tensor = attention_probs[:, :, [i]]
                    masked_tensor[(mask[:, :, [i]] == 0)] = 0
                    masked_tensor[(mask[:, :, [i]] > 0)] += (increase_mos[(mask[:, :, [i]] > 0)] / (phrase_length - 2))

                    masked_tensor[(mask[:, :, [i]] > 0)] = torch.clamp(masked_tensor[(mask[:, :, [i]] > 0)], 0, 1)
                    attention_probs[:, :, [i]] = masked_tensor
                    total_seen += masked_tensor

                # EOS Manipulation
                total_unseen = (1 - total_seen)

                masked_tensor = attention_probs[:, :, [phrase_length - 1]]
                masked_tensor[(mask[:, :, [phrase_length - 1]] > 0)] = total_unseen[
                    (mask[:, :, [phrase_length - 1]] > 0)]
                masked_tensor[(mask[:, :, [phrase_length - 1]] == 0)] = 0
                masked_tensor[(mask[:, :, [phrase_length - 1]] > 0)] = torch.clamp(
                    masked_tensor[(mask[:, :, [phrase_length - 1]] > 0)], 0, 1)
                attention_probs[:, :, [phrase_length - 1]] = masked_tensor


                attention_probs = attention_probs.to(dtype)
            else:
                dtype = query.dtype
                if attn.upcast_attention:
                    query = query.float()
                    key = key.float()

                if attention_mask is None:
                    baddbmm_input = torch.empty(
                        query.shape[0], query.shape[1], key.shape[1], dtype=query.dtype, device=query.device
                    )
                    beta = 0
                else:
                    baddbmm_input = attention_mask
                    beta = 1

                attention_scores = torch.baddbmm(
                    baddbmm_input,
                    query,
                    key.transpose(-1, -2),
                    beta=beta,
                    alpha=attn.scale,
                )
                del baddbmm_input

                if attn.upcast_softmax:
                    attention_scores = attention_scores.float()

                attention_probs = attention_scores.softmax(dim=-1)

                attention_probs = attention_probs.to(dtype)

        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states