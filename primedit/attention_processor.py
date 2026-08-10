# Final Working Attention Redistribution
import torch

from diffusers.models.attention_processor import Attention
from typing import Optional

def powspace_torch(start, stop, power, steps):
    start = torch.pow(start, 1 / power)
    stop = torch.pow(stop, 1 / power)
    return torch.pow(torch.linspace(start, stop, steps=steps), power)

class OurAttnModulationProcessor:
    r"""
    Default processor for performing attention-related computations.
    """

    def __init__(
            self,
            apply_modulation: bool,
            timesteps: torch.tensor,
            cross_attn_reg_map: dict,
            attn_modulation_steps_percentage: float,
            sos_factor: float,
            mos_factor: float,
            exp_factor: int,
            local_text_input,
            ddim_steps: int,
            identifier: str,
    ):
        self.apply_modulation = apply_modulation
        self.timesteps = timesteps
        self.cross_attn_reg_map = cross_attn_reg_map

        self.attn_modulation_steps_percentage = attn_modulation_steps_percentage
        self.sos_factor_booster = torch.linspace(start=sos_factor, end=0.0, steps=5)
        self.mos_factor = mos_factor
        self.exp_factor = exp_factor

        self.prev = None
        self.count = 0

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
            # idx_instance: int = 0,
            # iter_count: int = 0,
            # *args,
            # **kwargs,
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

        ## DENSE DIFFUSION
        is_self_attn = True if encoder_hidden_states is None else False
        ##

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
            # ####### BEFORE CHANGE
            attention_probs = attn.get_attention_scores(query, key, attention_mask)
            # ######
        else:
            ###### DENSE DIFFUSION ######
            # print("Iter IDX", iter_count, idx_instance)

            if self.iter_count < self.ddim_steps * self.attn_modulation_steps_percentage and self.idx_instance > -1:
                # print(self.count, idx_instance, self.prev, self.ddim_steps, self.attn_modulation_steps_percentage, self.n_objects)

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

                # del attention_scores

                current_flatten_res = attention_probs.size(1)
                phrase_length = self.local_text_input['length'][self.idx_instance]

                mask = self.cross_attn_reg_map[self.idx_instance][current_flatten_res].repeat(2 * attn.heads, 1, 1)

                # !important phrase_length: this still ensure realness of image
                # if we remove, the results will have problems of realness
                # attention_probs[:, :, phrase_length:] = 0  # masked_tensor

                # Padding Manipulation
                padding_probs = attention_probs[:, :, phrase_length:].sum(dim=-1, keepdim=True)

                masked_tensor = attention_probs[:, :, [0]]
                total_seen = torch.zeros_like(masked_tensor)

                total_seen += padding_probs

                # target min
                # 0.5 linear okay, 0.4 exp2 okay, 0.3 exp3 okay, 0.2 exp4 okay, 0.1 exp5 okay, 0.0 exp6 okay
                # SOS Manipulation
                # best: 3 0.3
                if (mask[:, :, [0]] == 0).sum() > 0:
                    if self.iter_count < 5:
                        sos_factor = min(masked_tensor[(mask[:, :, [0]] == 0)].min().item(), masked_tensor[(mask[:, :, [0]] == 0)].mean().item())
                        sos_factor += self.sos_factor_booster[self.iter_count]
                    else:
                        sos_factor = min(masked_tensor[(mask[:, :, [0]] == 0)].min().item(), masked_tensor[(mask[:, :, [0]] == 0)].mean().item())
                        # sos_factor = max(sos_factor, 0.2)
                    # sos_factor = masked_tensor[(mask[:, :, [0]] == 0)].min().item()
                    # sos_factor = masked_tensor[(mask[:, :, [0]] == 0)].mean().item()
                    # sos_factor = max(sos_factor, 0.3)
                    # print(self.identifier, sos_factor, masked_tensor[(mask[:, :, [0]] == 0)].min().item(), masked_tensor[(mask[:, :, [0]] == 0)].mean().item())
                else:
                    sos_factor = 0.0
                sos_factor = sos_factor * (self.timesteps[self.iter_count] / 1000) ** self.exp_factor # 0.5 okay
                # print(iter_count, sos_factor)
                reduction_sos = torch.ones_like(masked_tensor)
                reduction_sos = reduction_sos * sos_factor # * masked_tensor
                reduction_sos = torch.clamp(reduction_sos, min=torch.zeros_like(masked_tensor),
                                            max=masked_tensor)  # maximum is masked tensor

                masked_tensor[
                    (mask[:, :, [0]] == 0)] -= reduction_sos[(mask[:, :, [0]] == 0)]
                masked_tensor[(mask[:, :, [0]] > 0)] = 1 - padding_probs[
                    (mask[:, :, [0]] > 0)]  # this will never go to below zero because of softmax
                attention_probs[:, :, [0]] = masked_tensor

                total_seen += masked_tensor

                # MOS Manipulation
                # mos_factor = (self.mos_factor / (phrase_length - 1)) * (phrase_length - 2) - 0.0 * ((phrase_length - 2) / (phrase_length - 1))
                # mos_factor = 0 / (phrase_length - 2)
                mos_factor = self.mos_factor
                max_increase_mos = 1 - (total_seen + attention_probs[:, :, 1: phrase_length-1].sum(dim=-1).unsqueeze(-1))

                increase_mos = torch.ones_like(masked_tensor) * mos_factor * max_increase_mos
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

                # print("ZERO", attention_probs[:, :, [0]].max(), attention_probs[:, :, [0]].min())
                # print(attention_probs.max(), attention_probs.min())
                # print("BABABANANA", attention_probs.size(), attention_probs.sum(dim=-1).max(), attention_probs.sum(dim=-1).min())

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
                # del attention_scores

                attention_probs = attention_probs.to(dtype)
                #############################

        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states