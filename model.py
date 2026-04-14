"""model.py

DualContextAdapter and FlowToEvidenceGPTNeoXLM.
"""

from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from flow_memory import FlowMemory


class DualContextAdapter(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.flow_gate = nn.Linear(hidden_size * 2, hidden_size)
        self.flow_proj = nn.Linear(hidden_size, hidden_size)

        self.detail_gate = nn.Linear(hidden_size * 2, hidden_size)
        self.detail_proj = nn.Linear(hidden_size, hidden_size)

        self.last_flow_gate_mean = None
        self.last_detail_gate_mean = None
        self.last_flow_ctx_norm = None
        self.last_detail_ctx_norm = None

    def forward(
            self,
            hidden_states: torch.Tensor,
            flow_vec: Optional[torch.Tensor],
            detail_vec: Optional[torch.Tensor],
    ) -> torch.Tensor:
        out = hidden_states

        if flow_vec is None:
            self.last_flow_gate_mean = 0.0
            self.last_flow_ctx_norm = 0.0
        else:
            flow_ctx = flow_vec.unsqueeze(1).expand(-1, hidden_states.size(1), -1)
            flow_gate = torch.sigmoid(self.flow_gate(torch.cat([hidden_states, flow_ctx], dim=-1)))
            flow_trans = self.flow_proj(flow_ctx)
            out = out + flow_gate * flow_trans
            self.last_flow_gate_mean = float(flow_gate.detach().mean().item())
            self.last_flow_ctx_norm = float(flow_trans.detach().norm(dim=-1).mean().item())

        if detail_vec is None:
            self.last_detail_gate_mean = 0.0
            self.last_detail_ctx_norm = 0.0
        else:
            detail_ctx = detail_vec.unsqueeze(1).expand(-1, hidden_states.size(1), -1)
            detail_gate = torch.sigmoid(self.detail_gate(torch.cat([out, detail_ctx], dim=-1)))
            detail_trans = self.detail_proj(detail_ctx)
            out = out + detail_gate * detail_trans
            self.last_detail_gate_mean = float(detail_gate.detach().mean().item())
            self.last_detail_ctx_norm = float(detail_trans.detach().norm(dim=-1).mean().item())

        return out


class FlowToEvidenceGPTNeoXLM(nn.Module):
    def __init__(self, base_model: AutoModelForCausalLM):
        super().__init__()
        self.base_model = base_model
        self.gpt_neox = base_model.gpt_neox
        self.embed_out = base_model.embed_out
        self.config = base_model.config
        self.hidden_size = self.config.hidden_size

        self.memory = FlowMemory(self.hidden_size)
        self.adapters = nn.ModuleList([
            DualContextAdapter(self.hidden_size)
            for _ in range(self.config.num_hidden_layers)
        ])

        self._active_flow_vec: Optional[torch.Tensor] = None
        self._active_detail_vec: Optional[torch.Tensor] = None
        self._hook_handles = []

        for param in self.base_model.parameters():
            param.requires_grad = False

        for p in self.memory.parameters():
            p.requires_grad = True
        for p in self.adapters.parameters():
            p.requires_grad = True

        self.detail_encoder_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.detail_encoder_norm = nn.LayerNorm(self.hidden_size)

        for p in self.detail_encoder_proj.parameters():
            p.requires_grad = True
        for p in self.detail_encoder_norm.parameters():
            p.requires_grad = True

        self._register_hooks()

    def _register_hooks(self):
        for idx, layer in enumerate(self.gpt_neox.layers):
            handle = layer.register_forward_hook(self._make_layer_hook(idx))
            self._hook_handles.append(handle)

    def _make_layer_hook(self, layer_idx: int):
        def hook(module, inputs, output):
            if self._active_flow_vec is None and self._active_detail_vec is None:
                return output

            if isinstance(output, tuple):
                hidden_states = output[0]
                rest = output[1:]
                hidden_states = self.adapters[layer_idx](
                    hidden_states,
                    self._active_flow_vec,
                    self._active_detail_vec,
                )
                return (hidden_states,) + rest

            return self.adapters[layer_idx](
                output,
                self._active_flow_vec,
                self._active_detail_vec,
            )
        return hook

    def trainable_parameters(self):
        for p in self.parameters():
            if p.requires_grad:
                yield p

    @torch.no_grad()
    def encode_text(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        outputs = self.gpt_neox(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = outputs.last_hidden_state
        if attention_mask is None:
            return hidden[:, -1, :]
        last_pos = attention_mask.sum(dim=-1) - 1
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)
        return hidden[batch_idx, last_pos, :]

    def encode_text_str(self, tokenizer, text: str) -> Optional[torch.Tensor]:
        from utils import tokenize_text
        text = (text or '').strip()
        if not text:
            return None
        ids = tokenize_text(tokenizer, text)
        attention_mask = torch.ones_like(ids, device=ids.device)
        with torch.no_grad():
            pooled = self.encode_text(ids, attention_mask=attention_mask)
        return self.detail_encoder_norm(self.detail_encoder_proj(pooled))

    def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            flow_vec: Optional[torch.Tensor] = None,
            detail_vec: Optional[torch.Tensor] = None,
            labels: Optional[torch.Tensor] = None,
            loss_mask: Optional[torch.Tensor] = None,
    ) -> CausalLMOutputWithPast:
        self._active_flow_vec = flow_vec
        self._active_detail_vec = detail_vec
        try:
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        finally:
            self._active_flow_vec = None
            self._active_detail_vec = None

        logits = outputs.logits
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            token_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction='none',
            ).view_as(shift_labels)

            if loss_mask is not None:
                shift_mask = loss_mask[:, 1:].contiguous().to(token_loss.dtype)
                loss = (token_loss * shift_mask).sum() / shift_mask.sum().clamp_min(1.0)
            else:
                loss = token_loss.mean()

        return CausalLMOutputWithPast(loss=loss, logits=logits)

    def gate_stats(self) -> Dict[str, float]:
        flow_means = [a.last_flow_gate_mean for a in self.adapters if a.last_flow_gate_mean is not None]
        detail_means = [a.last_detail_gate_mean for a in self.adapters if a.last_detail_gate_mean is not None]
        flow_norms = [a.last_flow_ctx_norm for a in self.adapters if a.last_flow_ctx_norm is not None]
        detail_norms = [a.last_detail_ctx_norm for a in self.adapters if a.last_detail_ctx_norm is not None]

        def _avg(xs):
            return float(sum(xs) / len(xs)) if xs else 0.0

        return {
            'flow_gate_mean_all': _avg(flow_means),
            'detail_gate_mean_all': _avg(detail_means),
            'flow_ctx_norm_all': _avg(flow_norms),
            'detail_ctx_norm_all': _avg(detail_norms),
            'gate_mean_all': _avg(flow_means + detail_means),
        }
